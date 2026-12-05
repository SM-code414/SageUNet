#!/usr/bin/env python3
# make_splits.py
# Patient-grouped, size-stratified train/val/test split with a hard leakage assertion.
#
#   python make_splits.py --data_dir PREPROCESSED --out_dir SPLITS --ratios 0.8 0.1 0.1 --seed 42
#   python make_splits.py --verify old/train.txt old/val.txt old/test.txt      # audit existing split files
#
# Why: BraTS-MEN case IDs are  BraTS-MEN-<patient>-<exam>.  Several patients have >1 exam, so splitting
# by case ID puts the same patient in train and test.  Here ALL exams of a patient go to the same split.
# Stratification: patients are binned by mean whole-tumour volume (quantile bins) so that every split
# covers small, medium and large tumours.

import argparse
import json
import os

import numpy as np
import pandas as pd

from data.ids import assert_no_leakage, find_leakage, patient_id_of, read_split, write_split


def make_splits(meta, ratios=(0.8, 0.1, 0.1), seed=42, n_bins=4):
    rng = np.random.default_rng(seed)
    pat = meta.groupby("patient_id").agg(wt_ml=("wt_ml", "mean"), n_cases=("case_id", "count")).reset_index()
    pat["bin"] = pd.qcut(pat["wt_ml"].rank(method="first"), n_bins, labels=False)
    names = ["train", "val", "test"]
    assign = {}
    for b, g in pat.groupby("bin"):
        pids = g["patient_id"].tolist()
        rng.shuffle(pids)
        n = len(pids)
        n_val, n_test = int(round(n * ratios[1])), int(round(n * ratios[2]))
        for i, p in enumerate(pids):
            assign[p] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    out = {s: sorted(meta.loc[meta.patient_id.map(assign) == s, "case_id"]) for s in names}
    assert_no_leakage(out)
    return out


def summarise(meta, splits):
    rows = []
    for s, ids in splits.items():
        m = meta[meta.case_id.isin(ids)]
        rows.append(dict(split=s, n_cases=len(m), n_patients=m.patient_id.nunique(),
                         wt_ml_median=m.wt_ml.median(), wt_ml_q1=m.wt_ml.quantile(.25), wt_ml_q3=m.wt_ml.quantile(.75),
                         et_ml_median=m.et_ml.median(), frac_et_present=(m.n_et > 0).mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.environ.get("SAGE_PRE", "preprocessed"))
    ap.add_argument("--out_dir", default=os.environ.get("SAGE_SPL", "splits"))
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep_list", default=None, help="optional text file with the case IDs to use ")
    ap.add_argument("--verify", nargs="+", default=None, help="audit existing split files instead of making new ones")
    a = ap.parse_args()

    if a.verify:
        splits = {os.path.basename(p).replace(".txt", ""): read_split(p) for p in a.verify}
        leaked, dup = find_leakage(splits)
        print(f"patients appearing in >1 split: {len(leaked)}   duplicated case IDs: {len(dup)}")
        for p, d in leaked.items():
            print(f"  patient {p}: " + " | ".join(f"{s}: {c}" for s, c in d.items()))
        raise SystemExit(1 if (leaked or dup) else 0)

    meta = pd.read_csv(os.path.join(a.data_dir, "case_meta.csv"), dtype={"patient_id": str, "exam_id": str})
    if a.keep_list:
        keep = set(read_split(a.keep_list))
        meta = meta[meta.case_id.isin(keep)]
    splits = make_splits(meta, tuple(a.ratios), a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    for s, ids in splits.items():
        write_split(os.path.join(a.out_dir, f"{s}.txt"), ids)
    summ = summarise(meta, splits)
    summ.to_csv(os.path.join(a.out_dir, "split_summary.csv"), index=False)
    json.dump(dict(seed=a.seed, ratios=a.ratios, n_cases={s: len(v) for s, v in splits.items()},
                   n_patients={s: len({patient_id_of(c) for c in v}) for s, v in splits.items()},
                   grouped_by="patient_id", stratified_by="patient mean WT volume (quartiles)",
                   leakage_check="passed"), open(os.path.join(a.out_dir, "splits_manifest.json"), "w"), indent=2)
    print(summ.to_string(index=False))
    print("[make_splits] leakage check passed (0 shared patients).")
