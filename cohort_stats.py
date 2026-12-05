#!/usr/bin/env python3
# cohort_stats.py — dataset description table for Methods / Supplement.
#
#   python cohort_stats.py --data_dir PREPROCESSED --splits SPLITS_DIR [--clinical_csv clinical.csv --id_col BraTSID \
#                          --clinical_cols WHO_grade age sex]
#
# Reports per split: n cases / patients, WT-ET-TC volumes (median [IQR] mL), size bins, ET presence,
# tumour hemisphere (from the registered image centre; approximate), image shape / spacing, and any clinical
# columns you provide (e.g. WHO grade from the Synapse clinical file).  Scanner / field strength are NOT
# stored in the BraTS NIfTI headers; quote the multi-institutional description from the dataset paper instead.

import argparse
import os

import pandas as pd

from data.ids import read_split


def med_iqr(x):
    x = x.dropna()
    return f"{x.median():.2f} [{x.quantile(.25):.2f}-{x.quantile(.75):.2f}]" if len(x) else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--clinical_csv", default=None)
    ap.add_argument("--id_col", default=None, help="column in clinical csv holding case or patient IDs")
    ap.add_argument("--clinical_cols", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.clinical_csv and (not a.id_col or not a.clinical_cols):
        ap.error("--clinical_csv needs --id_col and --clinical_cols")      # checked before any file is read

    meta = pd.read_csv(os.path.join(a.data_dir, "case_meta.csv"), dtype={"patient_id": str, "exam_id": str})
    if a.clinical_csv:
        clin = pd.read_csv(a.clinical_csv, dtype=str)
        key = clin[a.id_col].astype(str)
        meta = meta.merge(clin.assign(_k=key), left_on="case_id", right_on="_k", how="left")
        if meta[a.clinical_cols[0]].isna().all():   # fall back to patient-level matching
            meta = meta.drop(columns=["_k"] + a.clinical_cols, errors="ignore")
            meta = meta.merge(clin.assign(_k=key.str.split("-").str[2]), left_on="patient_id", right_on="_k", how="left")

    rows = {}
    for s in ("train", "val", "test"):
        m = meta[meta.case_id.isin(read_split(os.path.join(a.splits, f"{s}.txt")))]
        r = {"cases": len(m), "patients": m.patient_id.nunique(),
             "WT volume mL, median [IQR]": med_iqr(m.wt_ml), "TC volume mL": med_iqr(m.tc_ml),
             "ET volume mL": med_iqr(m.et_ml),
             "WT < 1 mL": int((m.wt_ml < 1).sum()), "WT 1-10 mL": int(((m.wt_ml >= 1) & (m.wt_ml < 10)).sum()),
             "WT 10-50 mL": int(((m.wt_ml >= 10) & (m.wt_ml < 50)).sum()), "WT >= 50 mL": int((m.wt_ml >= 50).sum()),
             "ET present (%)": f"{100 * (m.n_et > 0).mean():.1f}",
             "ET fraction of WT, median": f"{m.et_frac_of_wt.median():.3f}"}
        if "hemisphere" in m:
            for h, c in m.hemisphere.value_counts().items():
                r[f"hemisphere: {h}"] = int(c)
        for col in a.clinical_cols:
            if col in m:
                for v, c in m[col].fillna("unknown").value_counts().items():
                    r[f"{col}: {v}"] = int(c)
        r["image shapes"] = "; ".join(sorted({f"{d}x{h}x{w}" for d, h, w in m[['D', 'H', 'W']].values}))
        r["voxel spacing (mm)"] = "; ".join(sorted({f"{x:g}x{y:g}x{z:g}" for x, y, z in m[['sx', 'sy', 'sz']].values}))
        rows[s] = r
    table = pd.DataFrame(rows).fillna("-")
    print(table.to_string())
    out = a.out or os.path.join(a.splits, "cohort_table.csv")
    table.to_csv(out)
    print(f"[cohort_stats] saved {out}")


if __name__ == "__main__":
    main()
