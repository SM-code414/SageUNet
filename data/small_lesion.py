"""Small-tumour helpers.  numpy/scipy only.  Every feature that uses them is OFF by default.

  compute_brain_index      voxel coordinates inside the brain, for in-brain background patch centres
  small_case_weights       sampling probabilities that favour small-tumour training cases
  paste_small_lesion       copy-paste augmentation: paste a small donor lesion into a patch
  apply_fg_threshold       inference: call a voxel tumour when P(tumour) > t instead of using argmax
"""
import numpy as np
from scipy import ndimage as ndi


def compute_brain_index(vol, k=4096, seed=0):
    """vol: (C,D,H,W) array-like (a memory map is fine).  Brain = any channel non-zero."""
    m = np.zeros(tuple(vol.shape[1:]), bool)
    for c in range(vol.shape[0]):
        m |= np.asarray(vol[c]) != 0
    idx = np.argwhere(m)
    if len(idx) > k:
        idx = idx[np.random.default_rng(seed).choice(len(idx), k, replace=False)]
    return idx.astype(np.int16)


def small_case_weights(case_ids, wt_ml_by_case, small_ml=2.0, boost=1.0):
    """Probability of drawing each case; cases with whole-tumour volume < small_ml get weight `boost`, the rest 1."""
    w = np.array([boost if wt_ml_by_case.get(c, np.inf) < small_ml else 1.0 for c in case_ids], float)
    return w / w.sum()


def paste_small_lesion(img, seg, d_img, d_seg, rng, tries=8, ring=1):
    """Paste a donor lesion into a patch, IN PLACE.  img (C,P,P,P) float32, seg (P,P,P) uint8,
    d_img (C,a,b,c) and d_seg (a,b,c) is a donor crop that contains the lesion.
    Lesion voxels (label > 0) are pasted with their labels; a `ring`-voxel rim keeps the donor's appearance but
    gets label 0.  The target must lie inside the brain (>= 90 % non-zero voxels) and must not overwrite tumour.
    Returns True if a lesion was pasted."""
    les = d_seg > 0
    if not les.any():
        return False
    idx = np.argwhere(les)
    lo, hi = np.maximum(idx.min(0) - ring, 0), np.minimum(idx.max(0) + 1 + ring, les.shape)
    sl = tuple(slice(int(x), int(y)) for x, y in zip(lo, hi))
    les, d_img, d_seg = les[sl], d_img[(slice(None),) + sl], d_seg[sl]
    app = ndi.binary_dilation(les, iterations=ring) if ring > 0 else les
    if any(b >= p for b, p in zip(les.shape, seg.shape)):
        return False
    for _ in range(tries):
        off = [int(rng.integers(0, p - b + 1)) for p, b in zip(seg.shape, les.shape)]
        tgt = tuple(slice(o, o + b) for o, b in zip(off, les.shape))
        if seg[tgt][app].any():
            continue
        sub = img[(slice(None),) + tgt]                       # view
        if (sub != 0).any(axis=0)[app].mean() < 0.9:
            continue
        sub[:, app] = d_img[:, app]
        seg[tgt][les] = d_seg[les]
        return True
    return False


def apply_fg_threshold(prob, thresh):
    """prob (4,D,H,W) softmax output.  Voxel = tumour if 1 - P(background) > thresh; its class is the most
    probable tumour class.  (thresh = 0.5 is close to, but not identical with, argmax.)"""
    fg = 1.0 - prob[0].astype(np.float32)
    lab = (np.argmax(prob[1:], axis=0) + 1).astype(np.uint8)
    lab[fg <= thresh] = 0
    return lab
