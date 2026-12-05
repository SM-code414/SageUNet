#!/usr/bin/env python3
# stats_analysis.py — statistics and failure analysis from the per-case CSVs written by evaluate.py.
#
#   python stats_analysis.py summary --exp_root R --models sage_full unet3d --seeds 0 1 2 --split test --out stats/
#   python stats_analysis.py paired  --exp_root R --ref sage_full --others unet3d resunet3d --seeds 0 1 2 --split test --out stats/
#   python stats_analysis.py failure --exp_root R --models sage_full --seeds 0 1 2 --split test --data_dir PRE --out stats/
#
# Run directories are expected as  <exp_root>/<model>__s<seed>/eval/<split>_per_case.csv.
# Unit of analysis: scores are averaged over seeds for every case, then (default) over the exams of a patient, so each
# test patient is one independent observation.  Seed-to-seed variability is reported separately (mean +- SD over seeds of the
# test-set mean).  Paired tests: two-sided Wilcoxon signed-rank on those patient-wise scores, Holm-corrected within each
# metric family, with the rank-biserial correlation, paired Cohen's dz, mean difference and a bootstrap 95% CI.

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

REGS = ["ET", "TC", "WT"]
METRICS = ["dice", "hd95", "asd", "nsd", "bdice", "dice_b", "hd95_b"]
LOWER_BETTER = {"hd95", "asd", "hd95_b"}


def load_runs(root, model, seeds, split, tag=""):
    dfs = []
    for s in seeds:
        p = os.path.join(root, f"{model}__s{s}", "eval", f"{split}{tag}_per_case.csv")
        d = pd.read_csv(p, dtype={"patient_id": str}); d["seed"] = s; dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def _strict_mean(df, keys, cols):
    """Group mean that stays NaN if ANY member is NaN.  A seed (or exam) that missed
    the tumour is not silently averaged away: such units are excluded from that metric (n is reported) and the *_b metrics
    (which carry the missed-detection penalty) are the ones to use for ranking."""
    m = df.groupby(keys)[cols].mean()
    na = df[cols].isna().groupby([df[k] for k in keys]).any()
    return m.mask(na).reset_index()


def patient_scores(df, unit="patient"):
    """seed-average per case, then (optionally) average over exams of one patient (NaN-strict, see _strict_mean)."""
    num = [c for c in df.columns if c not in ("case_id", "patient_id", "seed") and pd.api.types.is_numeric_dtype(df[c])]
    per_case = _strict_mean(df, ["case_id", "patient_id"], num)
    if unit == "patient":
        return _strict_mean(per_case, ["patient_id"], num).rename(columns={"patient_id": "unit"})
    return per_case.rename(columns={"case_id": "unit"}).drop(columns=["patient_id"])


def boot_ci(x, n_boot=10000, seed=0, stat=np.mean):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    b = stat(x[idx], axis=1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def summary(a):
    rows = []
    for m in a.models:
        raw = load_runs(a.exp_root, m, a.seeds, a.split, a.tag)
        ps = patient_scores(raw, a.unit)
        for r in REGS:
            row = dict(model=m, region=r, n_units=len(ps), n_seeds=len(a.seeds))
            for k in METRICS:
                col = f"{r}_{k}"
                seed_means = raw.groupby("seed")[col].mean()                 # NaN-aware mean per seed
                x = ps[col].dropna()
                lo, hi = boot_ci(ps[col].values)
                row.update({f"{k}_n": len(x), f"{k}_mean": x.mean(), f"{k}_seed_sd": seed_means.std(ddof=1) if len(seed_means) > 1 else np.nan,
                            f"{k}_unit_sd": x.std(ddof=1), f"{k}_median": x.median(), f"{k}_q1": x.quantile(.25),
                            f"{k}_q3": x.quantile(.75), f"{k}_ci_lo": lo, f"{k}_ci_hi": hi})
            v = ps[f"{r}_dice"].dropna()
            row["pct_dice_gt_0.8"], row["pct_dice_gt_0.9"] = (v > .8).mean() * 100, (v > .9).mean() * 100
            row["n_dice_lt_0.1"] = int((v < .1).sum())
            rows.append(row)
    out = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, f"summary_{a.split}.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out[["model", "region", "dice_mean", "dice_seed_sd", "dice_median", "dice_ci_lo", "dice_ci_hi", "hd95_mean", "asd_mean",
                   "nsd_mean", "bdice_mean", "pct_dice_gt_0.8", "pct_dice_gt_0.9"]].round(4).to_string(index=False))


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    wp, wm = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def paired(a):
    ref = patient_scores(load_runs(a.exp_root, a.ref, a.seeds, a.split, a.tag), a.unit).set_index("unit")
    rows = []
    for o in a.others:
        oth = patient_scores(load_runs(a.exp_root, o, a.seeds, a.split, a.tag), a.unit).set_index("unit")
        common = ref.index.intersection(oth.index)
        for k in a.metrics:
            for r in REGS:
                col = f"{r}_{k}"
                x, y = ref.loc[common, col], oth.loc[common, col]
                ok = x.notna() & y.notna()
                d = (x[ok] - y[ok]).values
                sign = -1 if k in LOWER_BETTER else 1                       # >0 means ref is better
                if len(d) < 6 or np.allclose(d, 0):
                    p = np.nan   # too few pairs (or identical scores) for a meaningful Wilcoxon test
                else:
                    p = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue
                lo, hi = boot_ci(d, seed=1)
                rows.append(dict(ref=a.ref, other=o, region=r, metric=k, n=len(d), mean_ref=x[ok].mean(), mean_other=y[ok].mean(),
                                 mean_diff_ref_minus_other=d.mean() if len(d) else np.nan, ci_lo=lo, ci_hi=hi,
                                 p_wilcoxon=p, rank_biserial=sign * rank_biserial(d), cohen_dz=sign * (d.mean() / d.std(ddof=1)) if len(d) > 1 and d.std(ddof=1) > 1e-9 else np.nan,
                                 ref_better=bool(sign * d.mean() > 0) if len(d) else None))
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for (k, r), g in out.groupby(["metric", "region"]):                    # Holm over the compared models, per metric x region
        out.loc[g.index, "p_holm"] = holm(g["p_wilcoxon"].fillna(1.0).values)
    out["significant_0.05"] = out["p_holm"] < 0.05
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, f"paired_{a.ref}_{a.split}.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out[["other", "region", "metric", "n", "mean_diff_ref_minus_other", "p_wilcoxon", "p_holm", "rank_biserial", "cohen_dz", "ref_better"]].round(4).to_string(index=False))


def failure(a):
    meta = pd.read_csv(os.path.join(a.data_dir, "case_meta.csv"), dtype={"patient_id": str})
    for m in a.models:
        raw = load_runs(a.exp_root, m, a.seeds, a.split, a.tag)
        pc = _strict_mean(raw, ["case_id"], [c for c in raw.columns if c not in ("case_id", "patient_id", "seed") and pd.api.types.is_numeric_dtype(raw[c])]).merge(meta, on="case_id", how="left", suffixes=("", "_meta"))
        pc["wt_bin"] = pd.cut(pc["wt_ml"], [0, 1, 5, 20, 50, np.inf], labels=["<1 mL", "1-5", "5-20", "20-50", ">=50"])
        pc["et_frac_bin"] = pd.qcut(pc["et_frac_of_wt"].rank(method="first"), 3, labels=["low ET fraction", "mid", "high"])
        os.makedirs(a.out, exist_ok=True)
        res = []
        for r in REGS:
            rho, p = stats.spearmanr(np.log10(pc["wt_ml"].clip(lower=1e-3)), pc[f"{r}_dice"].fillna(0))
            res.append(f"  {r}: Spearman(log WT volume, Dice) = {rho:.3f} (p = {p:.2g})")
        print(f"\n== {m} ({a.split}) ==\n" + "\n".join(res))
        for by in ["wt_bin", "et_frac_bin", "hemisphere"]:
            t = pc.groupby(by, observed=True).agg(n=("case_id", "count"), WT_dice=("WT_dice", "mean"), TC_dice=("TC_dice", "mean"),
                                                  ET_dice=("ET_dice", "mean"), WT_hd95=("WT_hd95", "mean")).round(3)
            print(t.to_string()); t.to_csv(os.path.join(a.out, f"failure_{m}_{a.split}_by_{by}.csv"))
        bad = pc[(pc["WT_dice"] < a.thr) | (pc["TC_dice"] < a.thr)].sort_values("WT_dice")
        keep = ["case_id", "WT_dice", "TC_dice", "ET_dice", "WT_hd95", "wt_ml", "tc_ml", "et_ml", "et_frac_of_wt", "hemisphere", "cx", "cy", "cz",
                "WT_vol_pr", "WT_sens", "WT_prec"]
        bad[[c for c in keep if c in bad]].to_csv(os.path.join(a.out, f"failure_cases_{m}_{a.split}.csv"), index=False)
        print(f"  {len(bad)} cases with WT or TC Dice < {a.thr}  -> failure_cases_{m}_{a.split}.csv")
        print(bad[[c for c in keep[:9] if c in bad]].head(10).round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("summary", "paired", "failure"):
        p = sub.add_parser(name)
        p.add_argument("--exp_root", required=True); p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
        p.add_argument("--split", default="test"); p.add_argument("--tag", default=""); p.add_argument("--out", default="stats")
        p.add_argument("--unit", default="patient", choices=["patient", "case"])
        if name == "summary":
            p.add_argument("--models", nargs="+", required=True)
        if name == "paired":
            p.add_argument("--ref", required=True); p.add_argument("--others", nargs="+", required=True)
            p.add_argument("--metrics", nargs="+", default=["dice", "hd95", "asd", "nsd", "bdice", "dice_b", "hd95_b"])
        if name == "failure":
            p.add_argument("--models", nargs="+", required=True); p.add_argument("--data_dir", required=True)
            p.add_argument("--thr", type=float, default=0.7)
    a = ap.parse_args()
    {"summary": summary, "paired": paired, "failure": failure}[a.cmd](a)


if __name__ == "__main__":
    main()
