#!/usr/bin/env python3
# benchmark.py — efficiency table on identical hardware / software for every model.
#
#   python benchmark.py --models sage_full unet3d resunet3d attunet3d segresnet unetr swinunetr --out efficiency.csv
#   python benchmark.py --exp_names sage_full__s0 unet3d__s0 --exp_root experiments_v2      # reads config.json
#
# Reported per model
#   params_inference / params_total   (boundary head excluded / included)
#   macs_g                            conv+linear MACs for one fixed input (default 1x4x128^3), boundary head excluded
#   model_size_mb                     size of the fp32 state_dict WITHOUT the boundary head
#   latency_ms (median, IQR)          forward of the fixed input, fp32 and AMP-fp16, after warm-up, with cuda.synchronize
#   throughput_vox_s                  voxels / second from the median latency
#   infer_peak_mem_gb                 peak allocated GPU memory during that forward
#   volume_s (median, IQR)            full 4x240x240x155 sliding-window inference (overlap 0.5, Gaussian, brain-cropped = as in evaluate.py)
#   volume_peak_mem_gb
#   train_peak_mem_gb, train_it_s     one optimisation step at --train_batch (AMP), if --train
#   train_time_h                      wall-clock training time taken from status.json when --exp_names is used

import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import torch

from models.registry import build_model
from utils import count_macs, count_params, env_info, load_model_from_exp, predict_volume

PRESETS = {
    "sage_full": ("sage", dict(attn="se", conv_type="ghost", dilated_bottleneck=True, edge_channels=3)),
    "sage_s0": ("sage", dict()),
    "unet3d": ("unet3d", {}), "resunet3d": ("resunet3d", {}), "attunet3d": ("attunet3d", {}),
    "unet3d_sage": ("unet3d_sage", {}), "resunet3d_sage": ("resunet3d_sage", {}), "attunet3d_sage": ("attunet3d_sage", {}),
    "segresnet": ("segresnet", {}), "unetr": ("unetr", {}), "swinunetr": ("swinunetr", {"feature_size": 48}),
}


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def time_fn(fn, dev, warmup, repeats):
    for _ in range(warmup):
        fn()
    sync(dev)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); sync(dev); ts.append(time.perf_counter() - t0)
    return np.median(ts), np.percentile(ts, 75) - np.percentile(ts, 25)


def peak(dev):
    return torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else float("nan")


def bench(name, model, patch, dev, a, status=None):
    model = model.to(dev).eval()
    shape = (1, 4) + (a.input,) * 3
    row = dict(model=name, params_inference=count_params(model, False), params_total=count_params(model, True),
               macs_g=count_macs(model, shape, device=dev) / 1e9,
               model_size_mb=sum(p.numel() * 4 for n, p in model.named_parameters() if "edge_head" not in n) / 2 ** 20)
    x = torch.randn(shape, device=dev)
    for amp in (False, True):
        if amp and dev.type != "cuda":
            continue
        if dev.type == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        def f():
            with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                model(x)
        try:
            med, iqr = time_fn(f, dev, a.warmup, a.repeats)
            tag = "amp" if amp else "fp32"
            row.update({f"latency_ms_{tag}": med * 1e3, f"latency_iqr_ms_{tag}": iqr * 1e3,
                        f"throughput_vox_s_{tag}": x.numel() / 4 / med, f"infer_peak_mem_gb_{tag}": peak(dev)})
        except torch.cuda.OutOfMemoryError:
            row[f"latency_ms_{'amp' if amp else 'fp32'}"] = "OOM"; torch.cuda.empty_cache()
    if a.volume:
        vol = torch.zeros(4, 240, 240, 155); vol[:, 40:200, 25:215, 8:148] = torch.randn(4, 160, 190, 140)   # ~typical brain bbox, zero background
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        f = lambda: predict_volume(model, vol, (patch,) * 3, 0.5, 2, "none", amp=dev.type == "cuda", device=dev)
        med, iqr = time_fn(f, dev, 1, max(3, a.repeats // 10))
        row.update(volume_s=med, volume_iqr_s=iqr, volume_peak_mem_gb=peak(dev))
    if a.train:
        model.train()
        opt = torch.optim.AdamW(model.parameters(), 1e-3)
        xb = torch.randn((a.train_batch, 4) + (patch,) * 3, device=dev); yb = torch.randint(0, 4, (a.train_batch,) + (patch,) * 3, device=dev)
        scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
        if dev.type == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        def step():
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                s, e = model(xb)
                loss = torch.nn.functional.cross_entropy(s.float(), yb) + (0.05 * e.float().mean() if e is not None else 0)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        try:
            med, _ = time_fn(step, dev, 2, 5)
            row.update(train_it_s=1 / med, train_peak_mem_gb=peak(dev), train_batch=a.train_batch)
        except torch.cuda.OutOfMemoryError:
            row.update(train_it_s="OOM", train_batch=a.train_batch); torch.cuda.empty_cache()
    if status:
        row["train_time_h"] = status["train_time_s"] / 3600
        row["mean_epoch_time_s"] = status.get("mean_epoch_time_s")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--exp_names", nargs="*", default=[])
    ap.add_argument("--exp_root", default=os.environ.get("SAGE_EXP", "experiments"))
    ap.add_argument("--input", type=int, default=128, help="cubic input edge length for latency / MACs")
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--volume", action="store_true", help="also time full-volume sliding-window inference")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--train_batch", type=int, default=2)
    ap.add_argument("--out", default="efficiency.csv")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for m in a.models:
        name, kw = PRESETS[m]
        rows.append(bench(m, build_model(name, patch_size=(a.patch,) * 3, **kw), a.patch, dev, a))
        print(rows[-1])
    for e in a.exp_names:
        model, cfg = load_model_from_exp(os.path.join(a.exp_root, e), "best", "cpu")
        sp = os.path.join(a.exp_root, e, "status.json")
        rows.append(bench(e, model, cfg["patch_size"][0], dev, a, json.load(open(sp)) if os.path.exists(sp) else None))
        print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    json.dump(dict(env=env_info(), cpu=platform.processor(), device=str(dev), input=a.input, repeats=a.repeats),
              open(a.out.replace(".csv", "_hardware.json"), "w"), indent=2)
    print(f"saved {a.out}")
    if dev.type != "cuda":
        print("WARNING: no GPU found; latency / memory numbers are CPU numbers and must not be reported as GPU results.")


if __name__ == "__main__":
    main()
