"""Patch-level augmentation (numpy / scipy).  All parameters are listed in AugConfig so that the
values in the Methods section are exactly the values used.

image: float32 (C,D,H,W) z-scored, background == 0.      label: uint8 (D,H,W).
Spatial ops are applied identically to image and label (nearest-neighbour for the label).
Intensity ops touch only non-zero (brain) voxels so that background stays 0.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage


@dataclass
class AugConfig:
    p_flip: float = 0.5            # per axis
    p_affine: float = 0.2          # random rotation + isotropic scaling
    rot_deg: float = 15.0          # uniform in [-rot, rot] about each axis
    scale: tuple = (0.9, 1.1)
    p_noise: float = 0.15
    noise_std: float = 0.05        # additive Gaussian noise, in z-score units
    p_blur: float = 0.10
    blur_sigma: tuple = (0.5, 1.0)
    p_scale_int: float = 0.30      # per-channel multiplicative intensity scaling
    scale_int: tuple = (0.9, 1.1)
    p_shift_int: float = 0.30      # per-channel additive intensity shift
    shift_int: float = 0.10

    def to_dict(self):
        return asdict(self)


def _rotation_matrix(rng, deg):
    ax, ay, az = np.deg2rad(rng.uniform(-deg, deg, size=3))
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def augment(image, label, rng, cfg=None):
    cfg = cfg or AugConfig()
    # ---- flips (anatomy is roughly symmetric; applied per axis) ----
    for ax in range(3):
        if rng.random() < cfg.p_flip:
            image = np.flip(image, axis=ax + 1)
            label = np.flip(label, axis=ax)
    image, label = np.ascontiguousarray(image), np.ascontiguousarray(label)

    # ---- rotation + scaling ----
    if rng.random() < cfg.p_affine:
        mat = _rotation_matrix(rng, cfg.rot_deg) / rng.uniform(*cfg.scale)
        centre = (np.array(label.shape) - 1) / 2.0
        offset = centre - mat @ centre
        image = np.stack([ndimage.affine_transform(c, mat, offset=offset, order=1, mode="constant", cval=0.0)
                          for c in image]).astype(np.float32)
        label = ndimage.affine_transform(label, mat, offset=offset, order=0, mode="constant", cval=0).astype(np.uint8)

    # ---- intensity (brain voxels only) ----
    brain = image != 0
    if rng.random() < cfg.p_blur:
        s = rng.uniform(*cfg.blur_sigma)
        image = np.stack([ndimage.gaussian_filter(c, s) for c in image]) * brain
    for c in range(image.shape[0]):
        if rng.random() < cfg.p_scale_int:
            image[c] = np.where(brain[c], image[c] * rng.uniform(*cfg.scale_int), 0.0)
        if rng.random() < cfg.p_shift_int:
            image[c] = np.where(brain[c], image[c] + rng.uniform(-cfg.shift_int, cfg.shift_int), 0.0)
    if rng.random() < cfg.p_noise:
        image = np.where(brain, image + rng.normal(0, cfg.noise_std, image.shape), 0.0)
    return image.astype(np.float32), label
