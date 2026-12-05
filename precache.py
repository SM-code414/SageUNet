#!/usr/bin/env python3
# precache.py
# BraTS-MEN NIfTI  ->  float16 .npy cache + uint8 raw-label .npy + case_meta.csv
#
# What it does
#   * z-score over BRAIN (non-zero) voxels only; background stays exactly 0.
#   * raw labels are validated (subset of {0,1,2,3}); no region renaming happens here.
#   * writes case_meta.csv: shape, spacing, orientation, per-label voxel counts, ET/TC/WT volumes, tumour bbox / centroid /
#     hemisphere (used by make_splits.py, cohort_stats.py and the failure analysis).
#   * writes a per-case foreground index (<case>_fg.npz) for fast patch sampling and preprocessing.json with the exact settings.
#
# BraTS-MEN 2025 raw labels:  1 = NETC (non-enhancing tumour core),  2 = SNFH (edema),  3 = ET.
# Evaluation regions (metrics.py):  ET = {3},  TC = {1,3},  WT = {1,2,3}.

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm

from data.fg_index import compute_fg_index, save_fg_index

MODALITIES = ("t1n", "t1c", "t2w", "t2f")


def normalise(vol, mode="nonzero_zscore", clip=None):
    vol = vol.astype(np.float32)
    mask = (vol != 0) if mode == "nonzero_zscore" else np.ones(vol.shape, dtype=bool)
    if mask.sum() == 0:
        return np.zeros_like(vol)
    if clip is not None:
        lo, hi = np.percentile(vol[mask], clip)
        vol[mask] = np.clip(vol[mask], lo, hi)
    mean, std = vol[mask].mean(), vol[mask].std()
    if std < 1e-7:
        std = 1.0
    out = (vol - mean) / std
    if mode == "nonzero_zscore":
        out[~mask] = 0.0
    return out


def _find(patient_dir, key):
    hits = glob.glob(os.path.join(patient_dir, f"*-{key}.nii.gz")) + \
           glob.glob(os.path.join(patient_dir, f"*_{key}.nii.gz"))
    if not hits:
        raise FileNotFoundError(f"{key} not found in {patient_dir}")
    return sorted(hits)[0]


def process_case(job):
    patient_dir, out_dir, norm, clip, overwrite = job
    seg_path = _find(patient_dir, "seg")
    case_id = os.path.basename(seg_path).replace("-seg.nii.gz", "").replace("_seg.nii.gz", "")
    vol_out = os.path.join(out_dir, f"{case_id}.npy")
    lbl_out = os.path.join(out_dir, f"{case_id}_label.npy")

    seg_img = nib.load(seg_path)
    seg = np.rint(np.asanyarray(seg_img.dataobj)).astype(np.uint8)
    uniq = set(np.unique(seg).tolist())
    if not uniq.issubset({0, 1, 2, 3}):
        raise ValueError(f"{case_id}: unexpected label values {sorted(uniq)}")

    zooms = tuple(float(z) for z in seg_img.header.get_zooms()[:3])
    axcodes = "".join(nib.aff2axcodes(seg_img.affine))

    if overwrite or not (os.path.exists(vol_out) and os.path.exists(lbl_out)):
        chans, brain_vox = [], 0
        for m in MODALITIES:
            arr = np.asanyarray(nib.load(_find(patient_dir, m)).dataobj).astype(np.float32)
            if arr.shape != seg.shape:
                raise ValueError(f"{case_id}: {m} shape {arr.shape} != seg shape {seg.shape}")
            if m == "t1c":
                brain_vox = int((arr != 0).sum())
            chans.append(normalise(arr, norm, clip))
        np.save(vol_out, np.stack(chans, 0).astype(np.float16))
        np.save(lbl_out, seg)
        save_fg_index(os.path.join(out_dir, f"{case_id}_fg.npz"), compute_fg_index(seg))
    else:
        brain_vox = -1

    voxel_ml = float(np.prod(zooms)) / 1000.0
    n = {c: int((seg == c).sum()) for c in (1, 2, 3)}
    wt = seg > 0
    meta = dict(
        case_id=case_id, patient_id=case_id.split("-")[2], exam_id=case_id.split("-")[3],
        D=seg.shape[0], H=seg.shape[1], W=seg.shape[2],
        sx=zooms[0], sy=zooms[1], sz=zooms[2], axcodes=axcodes, brain_vox=brain_vox,
        n_netc=n[1], n_snfh=n[2], n_et=n[3],
        et_ml=n[3] * voxel_ml, tc_ml=(n[1] + n[3]) * voxel_ml, wt_ml=(n[1] + n[2] + n[3]) * voxel_ml,
        et_frac_of_wt=n[3] / max(1, n[1] + n[2] + n[3]),
    )
    if wt.any():
        idx = np.argwhere(wt)
        lo, hi, cen = idx.min(0), idx.max(0), idx.mean(0)
        meta.update(wt_z0=lo[0], wt_y0=lo[1], wt_x0=lo[2], wt_z1=hi[0], wt_y1=hi[1], wt_x1=hi[2],
                    cz=cen[0], cy=cen[1], cx=cen[2])
        # signed left-right offset (mm) from the image centre; images are atlas-registered so the
        # image centre approximates the midline.  Positive = patient right.
        off = (cen[0] - (seg.shape[0] - 1) / 2.0) * zooms[0]
        off = off if axcodes[0] == "R" else -off
        meta["lr_offset_mm"] = float(off)
        meta["hemisphere"] = "midline" if abs(off) < 5 else ("right" if off > 0 else "left")
    return meta


def precache(raw_dir, out_dir, norm="nonzero_zscore", clip=None, workers=4, overwrite=False,
             keep_list=None):
    os.makedirs(out_dir, exist_ok=True)
    pdirs = sorted(d for d in glob.glob(os.path.join(raw_dir, "*")) if os.path.isdir(d))
    if keep_list:
        keep = {l.strip() for l in open(keep_list) if l.strip()}
        pdirs = [d for d in pdirs if os.path.basename(d.rstrip("/")) in keep]
    print(f"[precache] {len(pdirs)} case folders in {raw_dir}  (norm={norm}, clip={clip})")
    jobs = [(d, out_dir, norm, clip, overwrite) for d in pdirs]
    metas = []
    if workers <= 1:
        for j in tqdm(jobs):
            metas.append(process_case(j))
    else:
        with ProcessPoolExecutor(workers) as ex:
            for m in tqdm(ex.map(process_case, jobs), total=len(jobs)):
                metas.append(m)
    df = pd.DataFrame(metas).sort_values("case_id")
    df.to_csv(os.path.join(out_dir, "case_meta.csv"), index=False)
    with open(os.path.join(out_dir, "preprocessing.json"), "w") as f:
        json.dump(dict(modalities=list(MODALITIES), normalisation=norm, clip_percentiles=clip,
                       dtype="float16", resampling="none (BraTS data are 1 mm isotropic, co-registered)",
                       cropping="none (zero-padding only inside sliding-window inference)",
                       label_map={"1": "NETC", "2": "SNFH", "3": "ET"},
                       regions={"ET": [3], "TC": [1, 3], "WT": [1, 2, 3]}), f, indent=2)
    print(f"[precache] done: {len(df)} cases -> {out_dir}")
    print(f"[precache] distinct shapes: {df[['D','H','W']].drop_duplicates().values.tolist()}")
    print(f"[precache] distinct spacings: {df[['sx','sy','sz']].drop_duplicates().values.tolist()}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default=os.environ.get("SAGE_RAW", "BraTS-MEN-Train"))
    ap.add_argument("--out_dir", default=os.environ.get("SAGE_PRE", "preprocessed"))
    ap.add_argument("--norm", default="nonzero_zscore", choices=["nonzero_zscore", "zscore_all"])
    ap.add_argument("--clip", type=float, nargs=2, default=None, help="optional percentile clip, e.g. 0.5 99.5")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--keep_list", default=None, help="text file of case IDs to keep (optional subset)")
    a = ap.parse_args()
    precache(a.raw_dir, a.out_dir, a.norm, a.clip, a.workers, a.overwrite, a.keep_list)
