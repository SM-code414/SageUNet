#!/usr/bin/env python3
# visualization.py — figures from evaluate.py outputs.
#
#   python visualization.py boxplot --csvs A=path/test_per_case.csv B=path2 --out fig_box.png
#   python visualization.py scatter --csv path/test_per_case.csv --data_dir PRE --out fig_dice_vs_volume.png
#   python visualization.py cases   --exp_dir E --data_dir PRE --split test --n 3 --out fig_cases.png   (needs evaluate.py --save_preds)
#   python visualization.py edges   --exp_dir E --data_dir PRE --case_id BraTS-MEN-00253-000 --out fig_edges.png
#   python visualization.py curves  --exp_dirs E1 E2 --out fig_curves.png

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REGS = ["ET", "TC", "WT"]
MODS = ["T1", "T1c", "T2", "FLAIR"]


def boxplot(csvs, out, metric="dice"):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=(metric == "dice"))
    for ax, r in zip(axes, REGS):
        data = [pd.read_csv(p)[f"{r}_{metric}"].dropna().values for p in csvs.values()]
        ax.boxplot(data, showmeans=True); ax.set_xticklabels(list(csvs), rotation=30, ha="right"); ax.set_title(f"{r} {metric}")
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def scatter(csv, data_dir, out):
    df = pd.read_csv(csv).merge(pd.read_csv(os.path.join(data_dir, "case_meta.csv")), on="case_id", suffixes=("", "_m"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, r in zip(axes, REGS):
        ax.scatter(df["wt_ml"], df[f"{r}_dice"], s=14, alpha=.7); ax.set_xscale("log")
        ax.set_xlabel("whole-tumour volume (mL)"); ax.set_ylabel(f"{r} Dice"); ax.axhline(.8, ls=":", c="grey")
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def _slice_of(gt, pred):
    area = ((gt > 0) | (pred > 0)).sum((1, 2))
    return int(np.argmax(area))


def _row(ax_row, vol, gt, pred, z, title):
    for k, ax in enumerate(ax_row):
        ax.imshow(np.asarray(vol[k, z], dtype=np.float32), cmap="gray", origin="lower"); ax.axis("off")
        for lab, col in ((gt, "lime"), (pred, "red")):
            if (lab[z] > 0).any():
                ax.contour(lab[z] > 0, levels=[.5], colors=col, linewidths=.8)
        if k == 0:
            ax.set_title(title, fontsize=8, loc="left")
    return ax_row


def cases(exp_dir, data_dir, split, n, out):
    pdir = os.path.join(exp_dir, "eval", f"{split}_preds")
    df = pd.read_csv(os.path.join(exp_dir, "eval", f"{split}_per_case.csv")).sort_values("WT_dice")
    sel = [("failure", r) for r in df.head(n).itertuples()] + [("success", r) for r in df.tail(n).itertuples()]
    fig, axes = plt.subplots(len(sel), 4, figsize=(10, 2.4 * len(sel)))
    for (kind, r), row in zip(sel, axes):
        vol = np.load(os.path.join(data_dir, f"{r.case_id}.npy"), mmap_mode="r")
        gt = np.load(os.path.join(data_dir, f"{r.case_id}_label.npy"))
        pred = np.load(os.path.join(pdir, f"{r.case_id}.npz"))["pred"]
        z = _slice_of(gt, pred)
        _row(row, vol, gt, pred, z,
             f"{kind}: {r.case_id}  WT Dice {r.WT_dice:.2f}  (green = GT, red = prediction)")
    for k, ax in enumerate(axes[0]):
        ax.text(.5, 1.25, MODS[k], transform=ax.transAxes, ha="center")
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def edges(exp_dir, data_dir, case_id, out, size=96):
    import torch
    from data.fg_index import compute_fg_index
    from utils import load_model_from_exp, make_edge_targets
    model, cfg = load_model_from_exp(exp_dir, "best", "cpu")
    if getattr(model, "edge_head", None) is None:
        raise SystemExit("this model has no boundary head")
    model.edge_at_inference = True
    vol = np.load(os.path.join(data_dir, f"{case_id}.npy"), mmap_mode="r"); gt = np.load(os.path.join(data_dir, f"{case_id}_label.npy"))
    c = np.argwhere(gt > 0).mean(0).astype(int)
    sl = tuple(slice(int(min(max(0, c[i] - size // 2), gt.shape[i] - size)), int(min(max(0, c[i] - size // 2), gt.shape[i] - size)) + size) for i in range(3))
    x = torch.from_numpy(np.asarray(vol[(slice(None),) + sl], dtype=np.float32))[None]
    with torch.no_grad():
        seg, e = model(x)
    pred = seg.argmax(1)[0].numpy(); ep = torch.sigmoid(e)[0].numpy()
    g = torch.from_numpy(gt[sl].astype(np.int64))[None]
    et = make_edge_targets(g, "regions" if ep.shape[0] == 3 else "wt", cfg["args"]["edge_thickness"])[0].numpy()
    z = _slice_of(gt[sl], pred)
    K = ep.shape[0]
    fig, axes = plt.subplots(2, K + 1, figsize=(3 * (K + 1), 6))
    axes[0, 0].imshow(x[0, 1, z], cmap="gray"); axes[0, 0].contour(gt[sl][z] > 0, levels=[.5], colors="lime"); axes[0, 0].contour(pred[z] > 0, levels=[.5], colors="red")
    axes[0, 0].set_title("T1c, GT (green) / pred (red)", fontsize=8); axes[1, 0].axis("off")
    names = REGS if K == 3 else ["WT"]
    for k in range(K):
        axes[0, k + 1].imshow(et[k, z], cmap="magma"); axes[0, k + 1].set_title(f"GT {names[k]} boundary band", fontsize=8)
        axes[1, k + 1].imshow(ep[k, z], cmap="magma", vmin=0, vmax=1); axes[1, k + 1].set_title(f"predicted {names[k]} boundary prob.", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def curves(exp_dirs, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for e in exp_dirs:
        t = pd.read_csv(os.path.join(e, "train_metrics.csv")); v = pd.read_csv(os.path.join(e, "val_metrics.csv"))
        ax[0].plot(t.epoch, t.loss, label=os.path.basename(e)); ax[1].plot(v.epoch, v.dice_mean, label=os.path.basename(e))
    ax[0].set_title("training loss"); ax[1].set_title("validation Dice (mean ET/TC/WT)"); ax[0].set_xlabel("epoch"); ax[1].set_xlabel("epoch")
    ax[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("boxplot"); p.add_argument("--csvs", nargs="+", required=True); p.add_argument("--metric", default="dice"); p.add_argument("--out", required=True)
    p = sub.add_parser("scatter"); p.add_argument("--csv", required=True); p.add_argument("--data_dir", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("cases"); p.add_argument("--exp_dir", required=True); p.add_argument("--data_dir", required=True); p.add_argument("--split", default="test"); p.add_argument("--n", type=int, default=3); p.add_argument("--out", required=True)
    p = sub.add_parser("edges"); p.add_argument("--exp_dir", required=True); p.add_argument("--data_dir", required=True); p.add_argument("--case_id", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("curves"); p.add_argument("--exp_dirs", nargs="+", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "boxplot":
        boxplot({s.split("=")[0]: s.split("=")[1] for s in a.csvs}, a.out, a.metric)
    elif a.cmd == "scatter":
        scatter(a.csv, a.data_dir, a.out)
    elif a.cmd == "cases":
        cases(a.exp_dir, a.data_dir, a.split, a.n, a.out)
    elif a.cmd == "edges":
        edges(a.exp_dir, a.data_dir, a.case_id, a.out)
    else:
        curves(a.exp_dirs, a.out)
