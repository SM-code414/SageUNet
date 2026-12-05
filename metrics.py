"""Evaluation metrics on label maps (numpy).  Prediction and ground truth use RAW labels (1 NETC, 2 SNFH, 3 ET).

Regions (BraTS-MEN 2025):   ET = {3}     TC = {1, 3}  (ET + NETC)     WT = {1, 2, 3}  (TC + SNFH)

Per region and per case we report
  dice, dice_b     Dice. `dice` is NaN when the ground-truth region is empty (undefined); `dice_b` follows the BraTS
                   convention (both empty -> 1, exactly one empty -> 0).
  hd95, hd95_b     95th percentile Hausdorff distance (mm).  `hd95` is NaN unless both masks are non-empty;
                   `hd95_b` uses BraTS penalties (both empty -> 0, exactly one empty -> 373.13).
  asd              average symmetric surface distance (mm) = 0.5 * (mean d(P->G) + mean d(G->P))
  nsd              Surface Dice (normalised surface distance) at tolerance `tau` mm:
                   (|{p in S_P: d(p,S_G) <= tau}| + |{g in S_G: d(g,S_P) <= tau}|) / (|S_P| + |S_G|)   (voxel-count version)
  bdice            Boundary Dice: Dice between the inner boundary bands {x in mask : d(x, outside) <= w} of P and G (w mm)
  sens, prec       voxel recall / precision
  vol_gt, vol_pr   volumes in mL;   gt_empty, pr_empty   flags
Surfaces use the 6-connected erosion (same convention as medpy); distances are exact Euclidean (EDT) with voxel spacing.
"""
import numpy as np
from scipy import ndimage as ndi

REGIONS = {"ET": (3,), "TC": (1, 3), "WT": (1, 2, 3)}
HD_PENALTY = 373.13
_S6 = ndi.generate_binary_structure(3, 1)


def region_mask(label, labels):
    return np.isin(label, labels)


def _crop(p, g, margin):
    idx = np.argwhere(p | g)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + 1 + margin, p.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    return p[sl], g[sl]


def surface_metrics(p, g, spacing=(1.0, 1.0, 1.0), tau=1.0, bd_width=2.0):
    """p, g: non-empty boolean 3-D arrays."""
    p, g = _crop(p, g, margin=int(np.ceil(bd_width)) + 3)
    sp = p & ~ndi.binary_erosion(p, _S6, border_value=0)
    sg = g & ~ndi.binary_erosion(g, _S6, border_value=0)
    dg = ndi.distance_transform_edt(~sg, sampling=spacing)
    dp = ndi.distance_transform_edt(~sp, sampling=spacing)
    d_pg, d_gp = dg[sp], dp[sg]
    both = np.concatenate([d_pg, d_gp])
    bp = p & (ndi.distance_transform_edt(p, sampling=spacing) <= bd_width)
    bg = g & (ndi.distance_transform_edt(g, sampling=spacing) <= bd_width)
    return dict(hd95=float(np.percentile(both, 95)),
                asd=float(0.5 * (d_pg.mean() + d_gp.mean())),
                nsd=float(((d_pg <= tau).sum() + (d_gp <= tau).sum()) / len(both)),
                bdice=float(2.0 * (bp & bg).sum() / max(1, bp.sum() + bg.sum())))


def region_scores(pred, gt, spacing=(1.0, 1.0, 1.0), tau=1.0, bd_width=2.0, regions=REGIONS, with_surface=True):
    """Returns flat dict {'ET_dice': ..., 'ET_hd95': ..., ...}."""
    vox_ml = float(np.prod(spacing)) / 1000.0
    out = {}
    for name, labels in regions.items():
        p, g = region_mask(pred, labels), region_mask(gt, labels)
        np_, ng = int(p.sum()), int(g.sum())
        tp = int((p & g).sum())
        r = dict(gt_empty=int(ng == 0), pr_empty=int(np_ == 0), vol_gt=ng * vox_ml, vol_pr=np_ * vox_ml,
                 sens=tp / ng if ng else np.nan, prec=tp / np_ if np_ else np.nan,
                 dice=2.0 * tp / (np_ + ng) if ng else np.nan,
                 hd95=np.nan, asd=np.nan, nsd=np.nan, bdice=np.nan)
        if ng == 0 and np_ == 0:
            r["dice_b"], r["hd95_b"] = 1.0, 0.0
        elif ng == 0 or np_ == 0:
            r["dice_b"], r["hd95_b"] = 0.0, HD_PENALTY
        else:
            r["dice_b"] = r["dice"]
            if with_surface:
                r.update(surface_metrics(p, g, spacing, tau, bd_width))
                r["hd95_b"] = r["hd95"]
            else:
                r["hd95_b"] = np.nan
        out.update({f"{name}_{k}": v for k, v in r.items()})
    return out


METRIC_NAMES = ["dice", "dice_b", "hd95", "hd95_b", "asd", "nsd", "bdice", "sens", "prec", "vol_gt", "vol_pr", "gt_empty", "pr_empty"]


def fast_region_dice(pred, gt):
    """Dice only (no surface distances): used for per-epoch validation.  NaN for empty GT regions."""
    return {n: (2.0 * np.logical_and(region_mask(pred, l), region_mask(gt, l)).sum()
                / (region_mask(pred, l).sum() + region_mask(gt, l).sum()) if region_mask(gt, l).any() else np.nan)
            for n, l in REGIONS.items()}
