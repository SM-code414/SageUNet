"""MeningiomaDataset.

mode='train' : random 3-D patches (image, label).  Boundary targets are generated on the GPU inside
               train.py (utils.make_edge_targets) so that they are computed AFTER augmentation and
               without extra dataloader cost.
mode='full'  : one full volume per case (validation / test / inference); each case appears ONCE.

Details
  * volumes are opened with np.load(mmap_mode='r'): only the patch is read from disk;
  * patch centres come from a per-case foreground index; centres are class-balanced (NETC / SNFH / ET with equal
    probability among the classes present) with probability `fg_prob`, otherwise uniform random;
  * the centre is jittered so the tumour is not always at the patch centre;
  * augmentation is label-safe (data/augment.py) and the RNG is seeded per worker/epoch;
  * in full mode every case appears once.
"""
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import AugConfig, augment
from .fg_index import FG_CLASSES, compute_fg_index, load_fg_index, save_fg_index
from .ids import read_split
from .small_lesion import compute_brain_index, paste_small_lesion, small_case_weights


class MeningiomaDataset(Dataset):
    def __init__(self, data_dir, split_file, mode="train", patch_size=(96, 96, 96), n_patches_per_volume=16,
                 fg_prob=0.8, fg_sampling="class_balanced", jitter=0.33, augment_data=True, aug_cfg=None,
                 seed=0, case_ids=None, neg_in_brain=False, small_boost=1.0, small_ml=2.0, copy_paste=0.0, cp_box=32):
        super().__init__()
        assert mode in ("train", "full")
        assert fg_sampling in ("any", "class_balanced")
        self.data_dir, self.mode = data_dir, mode
        self.patch_size = tuple(patch_size)
        self.n_patches = n_patches_per_volume
        self.fg_prob, self.fg_sampling, self.jitter = fg_prob, fg_sampling, jitter
        self.do_aug = bool(augment_data) and mode == "train"
        self.aug_cfg = aug_cfg or AugConfig()
        self.seed = seed
        self.cases = list(case_ids) if case_ids is not None else read_split(split_file)
        self._rng, self._rng_key = None, None
        self.fg = {}
        # optional small-tumour sampling (off by default)
        self.neg_in_brain, self.copy_paste, self.cp_box = bool(neg_in_brain), float(copy_paste), int(cp_box)
        self.brain, self.case_p, self.small_cases = {}, None, []
        if mode == "train":
            for cid in self.cases:
                self.fg[cid] = self._get_fg(cid)
            if self.neg_in_brain:
                for cid in self.cases:
                    self.brain[cid] = self._get_brain(cid)
            if small_boost != 1.0 or self.copy_paste > 0:
                mp = os.path.join(data_dir, "case_meta.csv")
                if not os.path.exists(mp):
                    raise FileNotFoundError(f"{mp} is needed for small_boost / copy_paste")
                import pandas as pd
                m = pd.read_csv(mp)
                wt = dict(zip(m["case_id"], m["wt_ml"]))
                if small_boost != 1.0:
                    self.case_p = small_case_weights(self.cases, wt, small_ml, small_boost)
                self.small_cases = [c for c in self.cases if wt.get(c, np.inf) < small_ml
                                    and sum(len(self.fg[c][f"c{k}"]) for k in FG_CLASSES) > 0]
                if self.copy_paste > 0 and not self.small_cases:
                    raise ValueError(f"copy_paste needs training cases with WT < {small_ml} mL")

    # ------------------------------------------------------------------ helpers
    def _path(self, cid, suffix):
        return os.path.join(self.data_dir, f"{cid}{suffix}")

    def _get_fg(self, cid):
        p = self._path(cid, "_fg.npz")
        if os.path.exists(p):
            return load_fg_index(p)
        idx = compute_fg_index(np.load(self._path(cid, "_label.npy"), mmap_mode="r")[:])
        try:
            save_fg_index(p, idx)
        except OSError:
            pass
        return idx

    def _get_brain(self, cid):
        p = self._path(cid, "_brain.npy")
        if os.path.exists(p):
            return np.load(p)
        idx = compute_brain_index(np.load(self._path(cid, ".npy"), mmap_mode="r"))
        try:
            np.save(p, idx)
        except OSError:
            pass
        return idx

    def _donor_crop(self, rng):
        """(image crop, label crop) of a random small-tumour training case, cp_box^3 around a lesion voxel."""
        cid = self.small_cases[rng.integers(len(self.small_cases))]
        idx = self.fg[cid]
        pts = np.concatenate([idx[f"c{c}"] for c in FG_CLASSES if len(idx[f"c{c}"]) > 0])
        c = pts[rng.integers(len(pts))].astype(int)
        vol = np.load(self._path(cid, ".npy"), mmap_mode="r")
        lbl = np.load(self._path(cid, "_label.npy"), mmap_mode="r")
        sl = tuple(slice(max(0, int(c[a]) - self.cp_box // 2), min(lbl.shape[a], int(c[a]) + self.cp_box // 2)) for a in range(3))
        return np.asarray(vol[(slice(None),) + sl], dtype=np.float32), np.asarray(lbl[sl], dtype=np.uint8)

    def _get_rng(self):
        key = torch.initial_seed()          # differs per worker and per epoch, controlled by the main seed
        if self._rng is None or self._rng_key != key:
            self._rng, self._rng_key = np.random.default_rng([self.seed, key % (2 ** 32)]), key
        return self._rng

    def __len__(self):
        return len(self.cases) * (self.n_patches if self.mode == "train" else 1)

    # ------------------------------------------------------------------ patch sampling
    def _centre(self, cid, shape, rng):
        idx = self.fg[cid]
        present = [c for c in FG_CLASSES if len(idx[f"c{c}"]) > 0]
        if present and rng.random() < self.fg_prob:
            if self.fg_sampling == "class_balanced":
                c = present[rng.integers(len(present))]
                pts = idx[f"c{c}"]
            else:
                allp = np.concatenate([idx[f"c{c}"] for c in present])
                pts = allp
            centre = pts[rng.integers(len(pts))].astype(int)
            jit = [int(self.jitter * p) for p in self.patch_size]
            centre = centre + np.array([rng.integers(-j, j + 1) if j > 0 else 0 for j in jit])
            return centre
        if self.neg_in_brain and len(self.brain.get(cid, ())) > 0:            # background patch centred inside the brain
            return self.brain[cid][rng.integers(len(self.brain[cid]))].astype(int)
        return np.array([rng.integers(0, max(1, s)) for s in shape])

    def _patch(self, cid, rng):
        vol = np.load(self._path(cid, ".npy"), mmap_mode="r")        # (C,D,H,W)
        lbl = np.load(self._path(cid, "_label.npy"), mmap_mode="r")  # (D,H,W)
        shape = lbl.shape
        centre = self._centre(cid, shape, rng)
        starts = []
        for ax in range(3):
            s = int(centre[ax]) - self.patch_size[ax] // 2
            starts.append(int(min(max(0, s), max(0, shape[ax] - self.patch_size[ax]))))
        sl = tuple(slice(s, s + p) for s, p in zip(starts, self.patch_size))
        img = np.asarray(vol[(slice(None),) + sl], dtype=np.float32)
        seg = np.asarray(lbl[sl], dtype=np.uint8)
        pad = [(0, p - s) for p, s in zip(self.patch_size, seg.shape)]
        if any(b for _, b in pad):                                   # only if volume < patch
            img, seg = np.pad(img, [(0, 0)] + pad), np.pad(seg, pad)
        return img, seg

    # ------------------------------------------------------------------ __getitem__
    def __getitem__(self, i):
        if self.mode == "train":
            rng = self._get_rng()
            cid = self.cases[int(rng.choice(len(self.cases), p=self.case_p))] if self.case_p is not None \
                else self.cases[i % len(self.cases)]
            img, seg = self._patch(cid, rng)
            if self.copy_paste > 0 and rng.random() < self.copy_paste:
                img, seg = np.array(img, dtype=np.float32), np.array(seg, dtype=np.uint8)   # writable copies (patches may be read-only memmap views)
                d_img, d_seg = self._donor_crop(rng)
                paste_small_lesion(img, seg, d_img, d_seg, rng)
            if self.do_aug:
                img, seg = augment(img, seg, rng, self.aug_cfg)
            return {"image": torch.from_numpy(np.ascontiguousarray(img)),
                    "label": torch.from_numpy(np.ascontiguousarray(seg)).long(), "case_id": cid}
        cid = self.cases[i]
        img = torch.from_numpy(np.load(self._path(cid, ".npy")).astype(np.float32))
        seg = torch.from_numpy(np.load(self._path(cid, "_label.npy")).astype(np.int64))
        return {"image": img, "label": seg, "case_id": cid}
