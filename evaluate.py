#!/usr/bin/env python3
# evaluate.py — one evaluation path for every model.
#
#   python evaluate.py --exp_name sage__s0 --split_file splits/test.txt --split_name test
#   python evaluate.py --exp_name nnunet_3d_fullres --pred_dir /path/to/preds_raw_labels --split_file splits/test.txt --split_name test
#
# For each case: full-volume sliding-window prediction (Gaussian weighting, overlap 0.5, optional flip-TTA),
# then metrics.region_scores against the RAW ground-truth label map with NESTED regions ET={3}, TC={1,3}, WT={1,2,3}.
# Writes   <exp_dir>/eval/<split_name>[_tag]_per_case.csv   (one row per case: Dice, HD95, ASD, Surface Dice, Boundary Dice,
#          sensitivity, precision, volumes, empty flags, inference time)   and   ..._summary.json.
# The best checkpoint (best.pth, chosen on validation Dice) is loaded by default.  The same settings must be used for
# every model that is compared.

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi
from tqdm import tqdm

from data.dataset import MeningiomaDataset
from data.ids import patient_id_of, read_split, split_hash
from metrics import METRIC_NAMES, REGIONS, region_scores
from utils import load_model_from_exp, predict_volume, save_json
from data.small_lesion import apply_fg_threshold

MODS = ["t1n", "t1c", "t2w", "t2f"]


def remove_small_components(pred, min_size):
    """Optional post-processing: drop connected whole-tumour components < min_size voxels (labels preserved)."""
    if min_size <= 0:
        return pred
    lab, n = ndi.label(pred > 0)
    if n == 0:
        return pred
    sizes = np.bincount(lab.ravel())
    small = np.isin(lab, np.where(sizes < min_size)[0]) & (lab > 0)
    pred = pred.copy()
    pred[small] = 0
    return pred


def summarise(df):
    out = {}
    for r in REGIONS:
        v = df[df[f"{r}_gt_empty"] == 0]
        d = {"n_cases": int(len(df)), "n_gt_empty": int(df[f"{r}_gt_empty"].sum()),
             "n_missed": int(((df[f"{r}_pr_empty"] == 1) & (df[f"{r}_gt_empty"] == 0)).sum()),
             "n_false_alarm": int(((df[f"{r}_pr_empty"] == 0) & (df[f"{r}_gt_empty"] == 1)).sum())}
        for m in ("dice", "hd95", "asd", "nsd", "bdice", "sens", "prec"):
            x = df[f"{r}_{m}"].dropna()
            d[m] = dict(mean=x.mean(), sd=x.std(), median=x.median(), q1=x.quantile(.25), q3=x.quantile(.75), n=int(len(x)))
        d["dice_b_mean"], d["hd95_b_mean"] = df[f"{r}_dice_b"].mean(), df[f"{r}_hd95_b"].mean()
        d["pct_dice_gt_0.8"] = float((v[f"{r}_dice"] > 0.8).mean() * 100) if len(v) else None
        d["pct_dice_gt_0.9"] = float((v[f"{r}_dice"] > 0.9).mean() * 100) if len(v) else None
        out[r] = d
    out["mean_over_regions"] = dict(dice=float(np.mean([out[r]["dice"]["mean"] for r in REGIONS])),
                                    hd95=float(np.mean([out[r]["hd95"]["mean"] for r in REGIONS])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.environ.get("SAGE_PRE", "preprocessed"))
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--split_name", default="test")
    ap.add_argument("--exp_root", default=os.environ.get("SAGE_EXP", "experiments"))
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--sw_batch_size", type=int, default=2)
    ap.add_argument("--tta", default="none", choices=["none", "flip3", "flip8"])
    ap.add_argument("--min_cc", type=int, default=0, help="optional post-processing, same value for all models")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--fg_thresh", type=float, default=None,
                    help="call a voxel tumour when P(tumour) > t (e.g. 0.3) instead of argmax; tune on VALIDATION only")
    ap.add_argument("--drop_modality", default=None, choices=MODS, help="zero one input channel at test time")
    ap.add_argument("--tau", type=float, default=1.0, help="Surface Dice tolerance (mm)")
    ap.add_argument("--bd_width", type=float, default=2.0, help="Boundary Dice band width (mm)")
    ap.add_argument("--pred_dir", default=None, help="score externally produced predictions (raw-label .npy/.nii.gz) instead of a checkpoint")
    ap.add_argument("--save_preds", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    exp_dir = os.path.join(a.exp_root, a.exp_name)
    out_dir = os.path.join(exp_dir, "eval")
    os.makedirs(out_dir, exist_ok=True)
    tag = ("_" + a.tag if a.tag else "") + (f"_drop{a.drop_modality}" if a.drop_modality else "")
    stem = os.path.join(out_dir, f"{a.split_name}{tag}")
    ids = read_split(a.split_file)[: a.limit or None]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    meta = {}
    mp = os.path.join(a.data_dir, "case_meta.csv")
    if os.path.exists(mp):
        m = pd.read_csv(mp, dtype={"patient_id": str})
        meta = {r.case_id: (r.sx, r.sy, r.sz) for r in m.itertuples()}

    model = cfg = None
    if a.pred_dir is None:
        model, cfg = load_model_from_exp(exp_dir, a.ckpt, device)
        roi = tuple(cfg["patch_size"])
    ds = MeningiomaDataset(a.data_dir, None, "full", case_ids=ids)
    rows = []
    if a.save_preds:
        os.makedirs(stem + "_preds", exist_ok=True)
    for i in tqdm(range(len(ids)), desc=f"{a.exp_name} / {a.split_name}"):
        cid = ids[i]
        gt = np.load(os.path.join(a.data_dir, f"{cid}_label.npy"))
        t0 = time.time()
        if a.pred_dir is None:
            img = ds[i]["image"]
            kw = dict(amp=not a.no_amp, device=device, drop_channel=MODS.index(a.drop_modality) if a.drop_modality else None)
            if a.fg_thresh is None:
                pred = predict_volume(model, img, roi, a.overlap, a.sw_batch_size, a.tta, **kw)
            else:
                _, prob = predict_volume(model, img, roi, a.overlap, a.sw_batch_size, a.tta, return_prob=True, **kw)
                pred = apply_fg_threshold(prob, a.fg_thresh)
            if device == "cuda":
                torch.cuda.synchronize()
        else:
            p = os.path.join(a.pred_dir, f"{cid}.npy")
            if os.path.exists(p):
                pred = np.load(p).astype(np.uint8)
            else:
                import nibabel as nib
                pred = np.rint(np.asanyarray(nib.load(os.path.join(a.pred_dir, f"{cid}.nii.gz")).dataobj)).astype(np.uint8)
        dt = time.time() - t0
        pred = remove_small_components(pred, a.min_cc)
        if a.save_preds:
            np.savez_compressed(os.path.join(stem + "_preds", f"{cid}.npz"), pred=pred)
        row = dict(case_id=cid, patient_id=patient_id_of(cid), predict_time_s=dt)
        row.update(region_scores(pred, gt, meta.get(cid, (1.0, 1.0, 1.0)), a.tau, a.bd_width))
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(stem + "_per_case.csv", index=False)
    summ = summarise(df)
    summ["settings"] = dict(exp=a.exp_name, split=a.split_name, split_hash=split_hash(a.split_file), ckpt=a.ckpt if a.pred_dir is None else "external",
                            overlap=a.overlap, tta=a.tta, fg_thresh=a.fg_thresh, min_cc=a.min_cc, tau_mm=a.tau, bd_width_mm=a.bd_width,
                            drop_modality=a.drop_modality, pred_dir=a.pred_dir, roi=None if cfg is None else cfg["patch_size"])
    save_json(stem + "_summary.json", summ)
    print(f"\n{a.exp_name} [{a.split_name}]  n={len(df)}")
    for r in REGIONS:
        s = summ[r]
        print(f"  {r}: Dice {s['dice']['mean']:.4f} (median {s['dice']['median']:.4f})  HD95 {s['hd95']['mean']:.2f}  ASD {s['asd']['mean']:.2f}  "
              f"NSD {s['nsd']['mean']:.3f}  BDice {s['bdice']['mean']:.3f}  >0.8: {s['pct_dice_gt_0.8']:.1f}%  >0.9: {s['pct_dice_gt_0.9']:.1f}%  "
              f"(gt-empty {s['n_gt_empty']}, missed {s['n_missed']})")
    print(f"  saved {stem}_per_case.csv")


if __name__ == "__main__":
    main()
