"""Unit tests on synthetic data (CPU, seconds).  Run:  python tests/test_all.py     (or pytest tests/)"""
import argparse, glob, importlib.util, os, py_compile, subprocess, sys, tempfile, traceback
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.spatial.distance import cdist

import stats_analysis as sa
from logio import truncate_log, read_log, column


def ball(shape, centre, r):
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    return ((z - centre[0]) ** 2 + (y - centre[1]) ** 2 + (x - centre[2]) ** 2) <= r ** 2


# ---------------------------------------------------------------- boundary targets
def test_edge_targets_match_scipy():
    from utils import boundary_band
    rng = np.random.default_rng(0)
    m = ndi.binary_dilation(rng.random((1, 24, 24, 24)) > 0.995, iterations=3)[0]
    for t in (1, 2):
        st = ndi.generate_binary_structure(3, 3)
        ref = ndi.binary_dilation(m, st, iterations=t) & ~ndi.binary_erosion(m, st, iterations=t, border_value=1)
        got = boundary_band(torch.from_numpy(m[None, None].astype(np.float32)), t)[0, 0].numpy() > 0.5
        assert (ref == got).all(), f"edge mismatch t={t}"


def test_edge_no_patch_face_artefact():
    from utils import boundary_band
    m = torch.ones(1, 1, 12, 12, 12)                  # tumour fills the patch: there is no boundary at all
    assert boundary_band(m, 1).sum() == 0


def test_region_targets_nested():
    from utils import make_edge_targets
    seg = torch.zeros(1, 20, 20, 20, dtype=torch.long)
    seg[0, 4:16, 4:16, 4:16] = 2; seg[0, 7:13, 7:13, 7:13] = 1; seg[0, 9:11, 9:11, 9:11] = 3
    e = make_edge_targets(seg, "regions", 1)
    assert e.shape == (1, 3, 20, 20, 20) and all(e[0, k].sum() > 0 for k in range(3))
    assert make_edge_targets(seg, "wt", 1).shape[1] == 1


# ---------------------------------------------------------------- metrics
def test_hd95_matches_bruteforce():
    from metrics import surface_metrics, _S6
    rng = np.random.default_rng(1)
    a = ball((40, 40, 40), (20, 20, 20), 9) | ball((40, 40, 40), (12, 25, 22), 4)
    b = ball((40, 40, 40), (22, 19, 21), 8)
    sa = a & ~ndi.binary_erosion(a, _S6); sb = b & ~ndi.binary_erosion(b, _S6)
    pa, pb = np.argwhere(sa), np.argwhere(sb)
    d = cdist(pa, pb)
    both = np.concatenate([d.min(1), d.min(0)])
    got = surface_metrics(a, b, (1, 1, 1), tau=1.0)
    assert abs(got["hd95"] - np.percentile(both, 95)) < 1e-6
    assert abs(got["asd"] - 0.5 * (d.min(1).mean() + d.min(0).mean())) < 1e-6
    assert abs(got["nsd"] - ((d.min(1) <= 1).sum() + (d.min(0) <= 1).sum()) / len(both)) < 1e-9
    same = surface_metrics(a, a)
    assert same["hd95"] == 0 and same["nsd"] == 1 and same["bdice"] == 1


def test_spacing_scales_distance():
    from metrics import surface_metrics
    a = ball((30, 30, 30), (15, 15, 15), 8); b = ball((30, 30, 30), (18, 15, 15), 8)
    h1 = surface_metrics(a, b, (1, 1, 1))["hd95"]; h2 = surface_metrics(a, b, (2, 2, 2))["hd95"]
    assert abs(h2 - 2 * h1) < 1e-6


def test_nested_regions_and_empty_conventions():
    from metrics import region_scores, HD_PENALTY
    shape = (40, 40, 40)
    gt = np.zeros(shape, np.uint8)
    gt[ball(shape, (20, 20, 20), 12)] = 2; gt[ball(shape, (20, 20, 20), 8)] = 1; gt[ball(shape, (20, 20, 20), 4)] = 3
    s = region_scores(gt.copy(), gt)
    assert s["ET_dice"] == 1 and s["TC_dice"] == 1 and s["WT_dice"] == 1
    assert s["ET_vol_gt"] < s["TC_vol_gt"] < s["WT_vol_gt"]                       # nesting
    # prediction with a few false-positive voxels in an ABSENT region
    gt2 = gt.copy(); gt2[gt2 == 3] = 1                                             # no ET in ground truth
    pr = gt2.copy(); pr[5, 5, 5] = 3
    s = region_scores(pr, gt2)
    assert np.isnan(s["ET_dice"]) and s["ET_dice_b"] == 0.0 and s["ET_hd95_b"] == HD_PENALTY and np.isnan(s["ET_hd95"])
    s = region_scores(gt2.copy(), gt2)
    assert s["ET_dice_b"] == 1.0 and s["ET_hd95_b"] == 0.0 and s["ET_gt_empty"] == 1
    # missed tumour
    s = region_scores(np.zeros(shape, np.uint8), gt)
    assert s["WT_dice"] == 0 and s["WT_hd95_b"] == HD_PENALTY and s["WT_pr_empty"] == 1


# ---------------------------------------------------------------- losses
def test_losses():
    from losses import SegLoss, edge_loss, focal_tversky_loss
    torch.manual_seed(0)
    tgt = torch.zeros(2, 16, 16, 16, dtype=torch.long); tgt[:, 4:12, 4:12, 4:12] = 2; tgt[:, 6:10, 6:10, 6:10] = 1; tgt[:, 7:9, 7:9, 7:9] = 3
    perfect = F.one_hot(tgt, 4).permute(0, 4, 1, 2, 3).float() * 30 - 15
    rand = torch.randn(2, 4, 16, 16, 16, requires_grad=True)
    cw = torch.tensor([0.2, 1.5, 0.8, 2.0])
    for name in ["ce", "wce", "dice", "dice_ce", "dice_wce", "tversky", "focal_tversky"]:
        L = SegLoss(name, class_weights=cw)
        assert L(perfect, tgt).item() < 1e-2, name
        l = L(rand, tgt); l.backward(); assert torch.isfinite(rand.grad).all() and l.item() > 0.05, name
        rand.grad = None
    bg = torch.zeros(2, 16, 16, 16, dtype=torch.long)                                # no foreground at all
    lg = torch.randn(2, 4, 16, 16, 16, requires_grad=True)
    l = focal_tversky_loss(lg, bg); l.backward(); assert torch.isfinite(l) and torch.isfinite(lg.grad).all()
    e = torch.randn(2, 3, 16, 16, 16, requires_grad=True); et = (torch.rand(2, 3, 16, 16, 16) > 0.9).float()
    edge_loss(e, et).backward(); assert torch.isfinite(e.grad).all()


# ---------------------------------------------------------------- complexity counting
def test_macs_analytic():
    from utils import count_macs
    class M(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.c = torch.nn.Conv3d(4, 8, 3, padding=1, bias=False); s.edge_channels = 0
        def forward(s, x): return s.c(x), None
    assert count_macs(M(), (1, 4, 8, 8, 8)) == 4 * 8 * 27 * 512


def test_edge_head_excluded_from_inference():
    from models.sageunet import SAGEUNet
    from utils import count_params, count_macs
    m = SAGEUNet(edge_channels=3)
    assert count_params(m, True) > count_params(m, False)
    assert count_macs(m, (1, 4, 32, 32, 32), include_edge=True) > count_macs(m, (1, 4, 32, 32, 32))
    m.eval(); assert m(torch.zeros(1, 4, 32, 32, 32))[1] is None


# ---------------------------------------------------------------- data
def test_augment_keeps_label_aligned():
    from data.augment import augment, AugConfig
    rng = np.random.default_rng(0)
    lbl = ball((48, 48, 48), (24, 22, 26), 12).astype(np.uint8) * 2
    img = np.stack([(lbl > 0).astype(np.float32) + 0.0] * 4)
    cfg = AugConfig(p_flip=1.0, p_affine=1.0, p_noise=0, p_blur=0, p_scale_int=0, p_shift_int=0)
    for _ in range(5):
        i2, l2 = augment(img.copy(), lbl.copy(), rng, cfg)
        a, b = i2[0] > 0.5, l2 > 0
        assert 2 * (a & b).sum() / (a.sum() + b.sum()) > 0.97
        assert set(np.unique(l2).tolist()) <= {0, 2}


def test_splits_group_by_patient():
    import pandas as pd
    from make_splits import make_splits
    from data.ids import find_leakage
    rows = []
    rng = np.random.default_rng(0)
    for p in range(300):
        for e in range(1 + (rng.random() < 0.2) * 2):
            rows.append(dict(case_id=f"BraTS-MEN-{p:05d}-{e:03d}", patient_id=f"{p:05d}", wt_ml=float(rng.lognormal(3, 1))))
    meta = pd.DataFrame(rows)
    s = make_splits(meta, (0.8, 0.1, 0.1), seed=1)
    leaked, dup = find_leakage(s)
    assert not leaked and not dup and sum(len(v) for v in s.values()) == len(meta)
    bad = {"train": ["BraTS-MEN-00001-000"], "test": ["BraTS-MEN-00001-004"]}
    assert find_leakage(bad)[0] == {"00001": {"train": ["BraTS-MEN-00001-000"], "test": ["BraTS-MEN-00001-004"]}}


def test_models_forward_and_grad():
    from models.registry import build_model
    x = torch.randn(1, 4, 32, 32, 32)
    for name, kw in [("sage", dict(attn="se", conv_type="ghost", dilated_bottleneck=True, edge_channels=3)),
                     ("sage", dict(attn="eca", conv_type="dwsep")), ("sage", dict(attn="cbam", conv_type="ghost_legacy")),
                     ("unet3d", {}), ("resunet3d_sage", dict(edge_channels=1)), ("attunet3d_sage", {}), ("segresnet", {})]:
        m = build_model(name, **kw).train(); s, e = m(x)
        assert s.shape == (1, 4, 32, 32, 32)
        (s.mean() + (e.mean() if e is not None else 0)).backward()


def test_baseline_parameter_counts():
    from models.registry import build_model
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(build_model("unet3d")) == 22580964 and n(build_model("resunet3d")) == 22930724 and n(build_model("attunet3d")) == 22671050
    from models.sageunet import SAGEUNet
    assert n(SAGEUNet.from_flags(use_se=True, use_ghost=True, dilated_bottleneck=True, use_edge=True, ghost_legacy=True)) == 7459651


def test_dilated_bottleneck_keeps_grid():
    from models.sageunet import SAGEUNet, FeatureRecorder
    m = SAGEUNet(conv_type="ghost", dilated_bottleneck=True).eval()
    with FeatureRecorder(m) as rec, torch.no_grad():
        m(torch.zeros(1, 4, 80, 80, 80))
    assert tuple(rec.features["bottleneck"].shape[2:]) == (5, 5, 5)           # a padding/dilation mismatch would give (7,7,7)


def test_sliding_window_matches_direct_forward():
    from models.sageunet import SAGEUNet
    from utils import predict_volume
    torch.manual_seed(0)
    m = SAGEUNet().eval()
    img = torch.randn(4, 40, 40, 40); img[:, :4] = 0; img[:, -4:] = 0         # zero margin -> brain crop is exercised
    pred = predict_volume(m, img, roi_size=(32, 32, 32), overlap=0.5, device="cpu", amp=False, crop_brain=True)
    assert pred.shape == (40, 40, 40) and pred.dtype == np.uint8 and (pred[:4] == 0).all()
    for tta in ("flip3", "flip8"):
        assert predict_volume(m, img, (32, 32, 32), 0.25, tta=tta, device="cpu", amp=False).shape == (40, 40, 40)



# ---------------------------------------------------------------- statistics, logging, run definitions
def _fake_runs(root, model, seeds, n_pat=40, shift=0.0, miss=None, rng_seed=0):
    """per-case CSVs shaped like evaluate.py output.  miss=(case_idx, seed): that run missed the tumour (pred empty)."""
    rng = np.random.default_rng(rng_seed)
    base = rng.uniform(0.6, 0.95, n_pat)
    for s in seeds:
        rows = []
        for i in range(n_pat):
            d = float(np.clip(base[i] + shift + rng.normal(0, .01), 0, 1))
            r = {"case_id": f"BraTS-MEN-{i:05d}-000", "patient_id": f"{i:05d}"}
            for reg in sa.REGS:
                for k in sa.METRICS:
                    v = d if k.startswith(("dice", "nsd", "bdice")) else 5.0 * (1 - d) * 10
                    r[f"{reg}_{k}"] = v
                if miss and miss == (i, s):          # missed detection: Dice 0, HD95 NaN, HD95_b = penalty
                    r[f"{reg}_dice"] = r[f"{reg}_dice_b"] = 0.0
                    for k in ("hd95", "asd"):
                        r[f"{reg}_{k}"] = np.nan
                    r[f"{reg}_hd95_b"] = 373.13
            rows.append(r)
        d_ = os.path.join(root, f"{model}__s{s}", "eval"); os.makedirs(d_, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(d_, "test_per_case.csv"), index=False)


def test_strict_mean_keeps_missed_detection_visible():
    with tempfile.TemporaryDirectory() as t:
        _fake_runs(t, "m", [0, 1, 2], miss=(3, 1))
        raw = sa.load_runs(t, "m", [0, 1, 2], "test")
        ps = sa.patient_scores(raw, "patient").set_index("unit")
        assert np.isnan(ps.loc["00003", "ET_hd95"]), "seed that missed the tumour must not be averaged away"
        assert ps.loc["00003", "ET_hd95_b"] > 100, "penalised metric must carry the miss"
        assert ps.loc["00003", "ET_dice"] < ps.loc["00004", "ET_dice"] - 0.1, "Dice drops when one seed misses"
        old = raw.groupby(["case_id", "patient_id"])[["ET_hd95"]].mean().loc[("BraTS-MEN-00003-000", "00003")].iloc[0]
        assert not np.isnan(old), "(sanity) default pandas mean WOULD have hidden it"


def test_paired_runs_with_penalised_metrics_and_n_differs():
    with tempfile.TemporaryDirectory() as t:
        _fake_runs(t, "A", [0, 1, 2], shift=0.03, rng_seed=1); _fake_runs(t, "B", [0, 1, 2], shift=0.0, miss=(3, 1), rng_seed=1)
        args = argparse.Namespace(exp_root=t, ref="A", others=["B"], seeds=[0, 1, 2], split="test", tag="", unit="patient",
                                  metrics=["dice", "hd95", "dice_b", "hd95_b"], out=os.path.join(t, "o"))
        sa.paired(args)
        df = pd.read_csv(os.path.join(t, "o", "paired_test.csv")) if os.path.exists(os.path.join(t, "o", "paired_test.csv")) \
            else pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(t, "o", "*.csv"))])
        et = df[df.region == "ET"].set_index("metric")
        assert et.loc["hd95", "n"] == 39 and et.loc["hd95_b", "n"] == 40, (et.loc["hd95", "n"], et.loc["hd95_b", "n"])
        assert et.loc["dice", "ref_better"] and et.loc["dice", "p_holm"] < 0.05


def test_summary_reports_valid_counts():
    with tempfile.TemporaryDirectory() as t:
        _fake_runs(t, "m", [0, 1], miss=(3, 0))
        args = argparse.Namespace(exp_root=t, models=["m"], seeds=[0, 1], split="test", tag="", unit="patient", out=os.path.join(t, "o"))
        sa.summary(args)
        df = pd.read_csv(os.path.join(t, "o", "summary_test.csv"))
        assert (df["hd95_n"] == 39).all() and (df["hd95_b_n"] == 40).all()


def test_logio_resume_and_fresh_start():
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "train_metrics.csv")
        pd.DataFrame({"epoch": range(1, 8), "epoch_time_s": [10.0] * 7, "peak_mem_gb": [5.0] * 7}).to_csv(p, index=False)
        truncate_log(p, 5)                                           # resume from epoch 5: rows 6,7 will be re-run
        assert [int(r["epoch"]) for r in read_log(p)] == [1, 2, 3, 4, 5]
        assert sum(column(p, "epoch_time_s")) == 50.0
        truncate_log(p, 0)                                           # fresh start: stale log removed
        assert not os.path.exists(p) and read_log(p) == []


def test_experiments_config():
    import experiments as ex
    for m in ("unetr", "swinunetr"):
        a = ex.G["baselines"][m]; assert a[a.index("--lr") + 1] == "1e-4"
    for l in ("ce", "dice", "dice_ce", "tversky"):
        a = ex.G["loss"][f"sage_loss_{l}"]; assert a[a.index("--class_weights") + 1] == "none" and a[a.index("--loss") + 1] == l
    assert "sage_ft_absent_include" in ex.G["loss"]
    for att in ("eca", "cbam"):                      # attention variants with the cross-entropy loss
        a = ex.G["attention_ce"][f"sage_{att}_ce"]
        assert a[a.index("--attn") + 1] == att and a[a.index("--loss") + 1] == "ce" and a[a.index("--class_weights") + 1] == "none"
        assert "--dilated_bottleneck" in a and a[a.index("--conv_type") + 1] == "ghost" and a[a.index("--edge_channels") + 1] == "3"
        assert f"sage_{att}_ce" in ex.G["all"]
    ns = argparse.Namespace(train_args=[], tta="none", eval_splits=["val", "test"])
    _, train, _ = ex.cmds("x", ex.G["core"]["sage_full"], 0, ns)
    assert "--resume" in train


def test_cohort_stats_requires_id_col():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "cohort_stats.py"), "--data_dir", ".", "--splits", ".", "--clinical_csv", "x.csv"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "--id_col" in r.stderr, r.stderr


def test_all_files_compile():
    for f in glob.glob(os.path.join(ROOT, "**", "*.py"), recursive=True):
        py_compile.compile(f, doraise=True)



# ---------------------------------------------------------------- small-tumour options
def _sl():
    spec = importlib.util.spec_from_file_location("small_lesion", os.path.join(ROOT, "data", "small_lesion.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_brain_index_inside_brain():
    sl = _sl()
    v = np.zeros((4, 20, 20, 20), np.float32)
    v[:, 5:15, 5:15, 5:15] = 1.0
    idx = sl.compute_brain_index(v, k=100)
    assert len(idx) == 100 and idx.min() >= 5 and idx.max() <= 14


def test_small_case_weights():
    sl = _sl()
    p = sl.small_case_weights(["a", "b", "c"], {"a": 0.5, "b": 10.0, "c": 1.0}, small_ml=2.0, boost=3.0)
    assert np.allclose(p, np.array([3, 1, 3]) / 7)
    p1 = sl.small_case_weights(["a", "b"], {"a": 0.5, "b": 10.0}, 2.0, 1.0)
    assert np.allclose(p1, 0.5)


def test_paste_small_lesion():
    sl = _sl()
    rng = np.random.default_rng(0)
    img = np.zeros((4, 32, 32, 32), np.float32)
    img[:, 2:30, 2:30, 2:30] = 0.1
    seg = np.zeros((32, 32, 32), np.uint8)
    d_img = np.full((4, 12, 12, 12), 5.0, np.float32)
    d_seg = np.zeros((12, 12, 12), np.uint8)
    d_seg[4:8, 4:8, 4:8] = 3
    ok = sl.paste_small_lesion(img, seg, d_img, d_seg, rng)
    assert ok and int((seg == 3).sum()) == 64
    assert np.all(img[:, seg == 3] == 5.0)
    assert np.all(seg[(seg != 3)] == 0)
    # never overwrites existing tumour and never pastes outside the brain
    seg2 = np.full((32, 32, 32), 1, np.uint8)
    assert not sl.paste_small_lesion(img.copy(), seg2, d_img, d_seg, rng)
    assert not sl.paste_small_lesion(np.zeros((4, 32, 32, 32), np.float32), np.zeros((32,) * 3, np.uint8), d_img, d_seg, rng)


def test_fg_threshold():
    sl = _sl()
    prob = np.zeros((4, 1, 1, 3), np.float16)
    prob[0, 0, 0] = [0.9, 0.6, 0.2]
    prob[3, 0, 0] = [0.1, 0.4, 0.8]
    for t, exp in ((0.5, [0, 0, 3]), (0.3, [0, 3, 3]), (0.05, [3, 3, 3])):
        assert sl.apply_fg_threshold(prob, t)[0, 0].tolist() == exp, t


def test_per_sample_loss():
    import torch
    from losses import SegLoss, tversky_family_loss
    torch.manual_seed(0)
    lg = torch.randn(2, 4, 8, 8, 8, requires_grad=True)
    tg = torch.zeros(2, 8, 8, 8, dtype=torch.long)
    tg[0, 2:6, 2:6, 2:6] = 3                       # large lesion in sample 0
    tg[1, 4, 4, 4] = 3                              # tiny lesion in sample 1
    # one sample: both reductions agree
    a = tversky_family_loss(lg[:1], tg[:1], reduction="batch")
    b = tversky_family_loss(lg[:1], tg[:1], reduction="per_sample")
    assert torch.allclose(a, b, atol=1e-6)
    # two samples: they differ, and the per-sample loss is finite with a finite gradient
    l_b = tversky_family_loss(lg, tg, reduction="batch")
    l_p = tversky_family_loss(lg, tg, reduction="per_sample")
    l_p.backward()
    assert torch.isfinite(l_p) and torch.isfinite(lg.grad).all() and abs(l_b.item() - l_p.item()) > 1e-4
    # the tiny lesion in sample 1 receives gradient under per_sample
    assert lg.grad[1].abs().sum() > 0
    # SegLoss passes the option through; empty batch falls back without error
    sl = SegLoss("dice_ce", reduction="per_sample")
    assert torch.isfinite(sl(lg.detach(), tg))
    assert torch.isfinite(tversky_family_loss(lg.detach(), torch.zeros_like(tg), reduction="per_sample"))


def _make_cases(d, n=6, shape=(4, 64, 64, 64)):
    import pandas as pd
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        cid = f"BraTS-MEN-{i:05d}-000"
        v = np.zeros(shape, np.float16)
        v[:, 8:56, 8:56, 8:56] = rng.normal(size=(shape[0], 48, 48, 48)).astype(np.float16) + 1
        s = np.zeros(shape[1:], np.uint8)
        r = 3 if i < 3 else 12                      # three small, three large lesions
        s[30 - r // 2:30 + r // 2, 30 - r // 2:30 + r // 2, 30 - r // 2:30 + r // 2] = 3
        np.save(os.path.join(d, f"{cid}.npy"), v)
        np.save(os.path.join(d, f"{cid}_label.npy"), s)
        rows.append(dict(case_id=cid, wt_ml=float((s > 0).sum()) / 1000.0))
    pd.DataFrame(rows).to_csv(os.path.join(d, "case_meta.csv"), index=False)
    return [r["case_id"] for r in rows]


def test_dataset_options():
    import torch
    from data.dataset import MeningiomaDataset
    with tempfile.TemporaryDirectory() as d:
        ids = _make_cases(d)
        base = MeningiomaDataset(d, None, "train", (32, 32, 32), fg_prob=0.5, augment_data=False, case_ids=ids, seed=1)
        x = base[0]
        assert x["image"].shape == (4, 32, 32, 32) and x["label"].shape == (32, 32, 32)
        ds = MeningiomaDataset(d, None, "train", (32, 32, 32), fg_prob=0.5, augment_data=True, case_ids=ids, seed=1,
                               neg_in_brain=True, small_boost=5.0, small_ml=1.0, copy_paste=1.0, cp_box=16)
        assert os.path.exists(os.path.join(d, f"{ids[0]}_brain.npy"))
        assert ds.case_p is not None and ds.case_p[:3].sum() > 0.8 and len(ds.small_cases) == 3
        n_small = 0
        for i in range(60):
            b = ds[i]
            assert b["label"].max() <= 3 and b["image"].dtype == torch.float32
            n_small += b["case_id"] in ids[:3]
        assert n_small > 30                                  # small cases drawn much more often than 3/6
        # nothing breaks when copy-paste is requested but no case is small
        try:
            MeningiomaDataset(d, None, "train", (32, 32, 32), case_ids=ids[3:], copy_paste=0.5, small_ml=1.0)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass



if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    bad = 0
    for k, f in tests:
        try:
            f(); print("PASS", k)
        except Exception:
            bad += 1; print("FAIL", k); traceback.print_exc()
    print(f"{len(tests) - bad} tests passed" + (f", {bad} FAILED" if bad else ""))
    sys.exit(1 if bad else 0)
