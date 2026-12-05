#!/usr/bin/env python3
# train.py — one script for SAGE-UNet, its ablations and every comparison model.
#
#   python train.py --exp_name sage__s0 --model sage --attn se --conv_type ghost --dilated_bottleneck \
#                   --edge_channels 3 --loss ce --class_weights none --seed 0
#
# Validation is the full-volume sliding-window Dice on the nested ET / TC / WT regions; the checkpoint with the best
# validation Dice is saved as best.pth and is what evaluate.py loads.  Training is budgeted in iterations
# (epochs x iters_per_epoch), so every model receives the same number of updates.  Boundary targets are built on the GPU
# after augmentation.  Every run writes config.json (settings, parameter counts, split hashes, environment) and
# status.json (training time, peak GPU memory).

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm

from data.augment import AugConfig
from data.dataset import MeningiomaDataset
from data.ids import assert_no_leakage, read_split, split_hash
from logio import column, truncate_log
from losses import SegLoss, edge_loss
from metrics import fast_region_dice
from models.registry import build_model
from utils import (compute_class_weights, count_macs, count_params, env_info, git_hash, log_row,
                      make_edge_targets, predict_volume, save_json, set_seed, worker_init_fn)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    # paths
    ap.add_argument("--data_dir", default=os.environ.get("SAGE_PRE", "preprocessed"))
    ap.add_argument("--split_train", default=os.path.join(os.environ.get("SAGE_SPL", "splits"), "train.txt"))
    ap.add_argument("--split_val", default=os.path.join(os.environ.get("SAGE_SPL", "splits"), "val.txt"))
    ap.add_argument("--split_test", default=None, help="only used for the leakage assertion")
    ap.add_argument("--exp_root", default=os.environ.get("SAGE_EXP", "experiments"))
    ap.add_argument("--exp_name", default="sage_full__s0")
    # model
    ap.add_argument("--model", default="sage")
    ap.add_argument("--attn", default="none", choices=["none", "se", "eca", "cbam"])
    ap.add_argument("--conv_type", default="plain", choices=["plain", "ghost", "ghost_legacy", "dwsep"])
    ap.add_argument("--dilated_bottleneck", action="store_true")
    ap.add_argument("--edge_channels", type=int, default=0, choices=[0, 1, 3], help="0 none | 1 WT outline | 3 ET/TC/WT outlines")
    ap.add_argument("--model_kwargs", default="{}", help="JSON, e.g. '{\"feature_size\": 24}' for swinunetr")
    # loss
    ap.add_argument("--loss", default="focal_tversky", choices=["ce", "wce", "dice", "dice_ce", "dice_wce", "tversky", "focal_tversky"])
    ap.add_argument("--alpha", type=float, default=0.3, help="Tversky weight of false positives")
    ap.add_argument("--beta", type=float, default=0.7, help="Tversky weight of false negatives")
    ap.add_argument("--gamma", type=float, default=4.0 / 3.0, help="focal exponent")
    ap.add_argument("--class_weights", default="sqrt_inv", choices=["none", "sqrt_inv", "inv"])
    ap.add_argument("--absent", default="skip", choices=["skip", "include"],
                    help="Tversky-type losses: skip classes absent from the batch (default) or include them (penalises their false positives)")
    ap.add_argument("--edge_lambda", type=float, default=0.05)
    ap.add_argument("--edge_thickness", type=int, default=1)
    # data
    ap.add_argument("--patch_size", type=int, default=96)
    ap.add_argument("--fg_prob", type=float, default=0.8)
    ap.add_argument("--fg_sampling", default="class_balanced", choices=["any", "class_balanced"])
    ap.add_argument("--no_aug", action="store_true")
    # small-tumour options (all off by default)
    ap.add_argument("--loss_reduction", default="batch", choices=["batch", "per_sample"],
                    help="per_sample: Tversky/Dice index per patch, so small tumours are not swamped by large ones")
    ap.add_argument("--neg_in_brain", action="store_true", help="random (background) patch centres are drawn inside the brain")
    ap.add_argument("--small_boost", type=float, default=1.0, help="sampling weight of training cases with WT < --small_ml (1 = off)")
    ap.add_argument("--small_ml", type=float, default=2.0)
    ap.add_argument("--copy_paste", type=float, default=0.0, help="probability of pasting a small donor lesion into a patch (0 = off)")
    ap.add_argument("--cp_box", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit_cases", type=int, default=0, help="debug: use only the first N training cases")
    # optimisation
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--iters_per_epoch", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation (use batch_size x accum = 4 for big models)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--scheduler", default="poly", choices=["poly", "cosine", "plateau"])
    ap.add_argument("--grad_clip", type=float, default=12.0)
    ap.add_argument("--amp", default="fp16", choices=["fp16", "none"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true", help="cudnn.deterministic + deterministic algorithms (slower, bit-reproducible)")
    # validation / stopping
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--val_cases", type=int, default=30)
    ap.add_argument("--val_overlap", type=float, default=0.25)
    ap.add_argument("--patience", type=int, default=0, help="early stopping in validation rounds; 0 = off (fixed budget)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args(argv)


def model_spec(a):
    kw = json.loads(a.model_kwargs)
    if a.model == "sage":
        kw.update(attn=a.attn, conv_type=a.conv_type, dilated_bottleneck=a.dilated_bottleneck, edge_channels=a.edge_channels)
    elif a.model in ("unet3d", "resunet3d", "attunet3d", "unet3d_sage", "resunet3d_sage", "attunet3d_sage"):
        kw.update(edge_channels=a.edge_channels)
    return kw


@torch.no_grad()
def validate(model, ds, idx, a, device):
    model.eval()
    per = {"ET": [], "TC": [], "WT": []}
    for i in idx:
        item = ds[i]
        pred = predict_volume(model, item["image"], (a.patch_size,) * 3, a.val_overlap, sw_batch_size=2,
                              tta="none", amp=(a.amp == "fp16"), device=device)
        for k, v in fast_region_dice(pred, item["label"].numpy()).items():
            if not np.isnan(v):
                per[k].append(v)
    model.train()
    means = {k: float(np.mean(v)) if v else float("nan") for k, v in per.items()}
    means["mean"] = float(np.nanmean(list(means.values())))
    return means


def main(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_dir = os.path.join(a.exp_root, a.exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    status_path = os.path.join(exp_dir, "status.json")
    if os.path.exists(status_path) and json.load(open(status_path)).get("finished") and not a.force:
        print(f"[train] {a.exp_name} already finished; use --force to rerun")
        return
    set_seed(a.seed, a.deterministic)

    # ---------------- splits (leakage check) ----------------
    train_ids, val_ids = read_split(a.split_train), read_split(a.split_val)
    splits = {"train": train_ids, "val": val_ids}
    if a.split_test:
        splits["test"] = read_split(a.split_test)
    assert_no_leakage(splits)
    if a.limit_cases:
        train_ids = train_ids[: a.limit_cases]

    # ---------------- data ----------------
    patch = (a.patch_size,) * 3
    aug = AugConfig()
    train_ds = MeningiomaDataset(a.data_dir, None, "train", patch, fg_prob=a.fg_prob, fg_sampling=a.fg_sampling,
                                 augment_data=not a.no_aug, aug_cfg=aug, seed=a.seed, case_ids=train_ids,
                                 neg_in_brain=a.neg_in_brain, small_boost=a.small_boost, small_ml=a.small_ml,
                                 copy_paste=a.copy_paste, cp_box=a.cp_box)
    val_ds = MeningiomaDataset(a.data_dir, None, "full", case_ids=val_ids)
    rng = np.random.default_rng(0)                                  # identical validation subset for every run
    val_idx = sorted(rng.permutation(len(val_ids))[: a.val_cases].tolist())
    n_samples = a.iters_per_epoch * a.batch_size * a.accum
    g = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(train_ds, batch_size=a.batch_size, sampler=RandomSampler(train_ds, replacement=True, num_samples=n_samples, generator=g),
                        num_workers=a.workers, pin_memory=device.type == "cuda", drop_last=True,
                        persistent_workers=a.workers > 0, worker_init_fn=worker_init_fn,
                        prefetch_factor=4 if a.workers > 0 else None)

    # ---------------- model / loss ----------------
    kw = model_spec(a)
    model = build_model(a.model, patch_size=patch, **kw).to(device)
    edge_mode = "regions" if getattr(model, "edge_channels", 0) == 3 else "wt"
    use_edge = getattr(model, "edge_head", None) is not None
    cw = None if a.class_weights == "none" else compute_class_weights(a.data_dir, a.split_train, method=a.class_weights)
    seg_loss = SegLoss(a.loss, a.alpha, a.beta, a.gamma, cw, absent=a.absent, reduction=a.loss_reduction)   # raises if a weighted loss is asked for without class weights

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total_it = a.epochs * a.iters_per_epoch
    if a.scheduler == "poly":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: max(1e-6 / a.lr, (1 - it / total_it) ** 0.9))
    elif a.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: max(1e-6 / a.lr, 0.5 * (1 + math.cos(math.pi * it / total_it))))
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(a.amp == "fp16" and device.type == "cuda"))

    cfg = dict(exp_name=a.exp_name, model_name=a.model, model_kwargs=kw, patch_size=list(patch), args=vars(a),
               augmentation=aug.to_dict() if not a.no_aug else None, edge_mode=edge_mode if use_edge else None,
               params_total=count_params(model, True), params_inference=count_params(model, False),
               n_train_cases=len(train_ids), n_val_cases=len(val_ids), val_subset=len(val_idx),
               split_hash=dict(train=split_hash(a.split_train), val=split_hash(a.split_val)),
               class_weights=None if cw is None else cw.tolist(), env=env_info(), git=git_hash())
    save_json(os.path.join(exp_dir, "config.json"), cfg)
    print(f"[train] {a.exp_name}: {cfg['params_inference'] / 1e6:.3f} M inference params "
          f"({cfg['params_total'] / 1e6:.3f} M incl. boundary head)  device={device}")

    # ---------------- resume ----------------
    start_epoch, best, best_epoch, bad = 0, -1.0, -1, 0
    last_path, best_path = os.path.join(ckpt_dir, "last.pth"), os.path.join(ckpt_dir, "best.pth")
    if a.resume and os.path.exists(last_path):
        st = torch.load(last_path, map_location="cpu")
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start_epoch, best, best_epoch, bad = st["epoch"] + 1, st["best"], st["best_epoch"], st["bad"]
        print(f"[train] resumed from epoch {start_epoch}")
    # logs never contain epochs that are about to be (re-)run; a fresh start removes stale logs
    for lg in ("train_metrics.csv", "val_metrics.csv"):
        truncate_log(os.path.join(exp_dir, lg), start_epoch)
    g.manual_seed(a.seed + 7919 * start_epoch)          # a resumed run must not replay the first epochs' samples

    # ---------------- training loop ----------------
    t_start, epoch_times, val_time = time.time(), [], 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    for epoch in range(start_epoch, a.epochs):
        t0, tot, seg_sum, edge_sum, n_it, micro = time.time(), 0.0, 0.0, 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for batch in tqdm(loader, desc=f"epoch {epoch + 1}/{a.epochs}", leave=False):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(a.amp == "fp16" and device.type == "cuda")):
                seg_logits, edge_logits = model(x)
            l_seg = seg_loss(seg_logits, y)
            l_edge = torch.zeros((), device=device)
            if use_edge and edge_logits is not None and a.edge_lambda > 0:
                l_edge = edge_loss(edge_logits, make_edge_targets(y, edge_mode, a.edge_thickness))
            loss = l_seg + a.edge_lambda * l_edge
            scaler.scale(loss / a.accum).backward()
            micro += 1
            if micro % a.accum == 0:
                scaler.unscale_(opt)
                if a.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                if a.scheduler != "plateau":
                    sched.step()
                n_it += 1
                tot += loss.item(); seg_sum += l_seg.item(); edge_sum += l_edge.item()
        dt = time.time() - t0
        epoch_times.append(dt)
        log_row(os.path.join(exp_dir, "train_metrics.csv"), dict(
            epoch=epoch + 1, loss=tot / max(1, n_it), seg_loss=seg_sum / max(1, n_it), edge_loss=edge_sum / max(1, n_it),
            lr=opt.param_groups[0]["lr"], epoch_time_s=round(dt, 1), it_per_s=round(n_it / dt, 2),
            peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if device.type == "cuda" else 0))

        # ---------------- validation / checkpointing ----------------
        do_val = ((epoch + 1) % a.val_every == 0) or (epoch + 1 == a.epochs)
        stop = False
        if do_val:
            tv = time.time()
            v = validate(model, val_ds, val_idx, a, device)
            val_time += time.time() - tv
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()    # validation memory must not leak into the training peak
            log_row(os.path.join(exp_dir, "val_metrics.csv"), dict(epoch=epoch + 1, dice_ET=v["ET"], dice_TC=v["TC"],
                                                                    dice_WT=v["WT"], dice_mean=v["mean"]))
            print(f"[val] epoch {epoch + 1}: ET {v['ET']:.4f} TC {v['TC']:.4f} WT {v['WT']:.4f} mean {v['mean']:.4f}")
            if a.scheduler == "plateau":
                sched.step(v["mean"])
            score = -1.0 if np.isnan(v["mean"]) else v["mean"]
            if score > best + 1e-4:
                best, best_epoch, bad = score, epoch + 1, 0
                torch.save(dict(model=model.state_dict(), epoch=epoch + 1, val=v), best_path)
            else:
                bad += 1
                stop = a.patience > 0 and bad >= a.patience
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                        epoch=epoch, best=best, best_epoch=best_epoch, bad=bad), last_path)
        if stop:
            print("[train] early stopping")
            break

    tm = os.path.join(exp_dir, "train_metrics.csv")
    ep_t, ep_peak = column(tm, "epoch_time_s"), column(tm, "peak_mem_gb")
    save_json(status_path, dict(
        finished=True, epochs_run=len(ep_t), best_epoch=best_epoch, best_val_dice=best,
        train_time_s=float(sum(ep_t)),                            # TRAINING time only (sum over the logged epochs, all sessions)
        mean_epoch_time_s=float(np.mean(ep_t)) if ep_t else None,
        peak_mem_gb=max(ep_peak) if ep_peak and device.type == "cuda" else None,   # training peak, validation excluded
        wall_time_s_this_session=time.time() - t_start, val_time_s_this_session=val_time))
    print(f"[train] done. best val Dice {best:.4f} @ epoch {best_epoch}")


if __name__ == "__main__":
    main(parse_args())
