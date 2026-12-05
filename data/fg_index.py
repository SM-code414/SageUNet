"""Foreground-voxel index used for tumour-centred / class-balanced patch sampling.

For every case we store up to K random voxel coordinates of each foreground label
(1 = NETC, 2 = SNFH, 3 = ET).  Sampling a patch centre from this index is O(1),
whereas np.argwhere on a 240x240x155 label would be run for every patch otherwise.
"""
import numpy as np

FG_CLASSES = (1, 2, 3)


def compute_fg_index(label, k=2048, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for c in FG_CLASSES:
        idx = np.argwhere(label == c)
        if len(idx) > k:
            idx = idx[rng.choice(len(idx), k, replace=False)]
        out[f"c{c}"] = idx.astype(np.int16)
    return out


def save_fg_index(path, index):
    np.savez(path, **index)


def load_fg_index(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}
