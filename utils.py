"""Shared utilities: seeding, logging, class weights, boundary targets, complexity counting, inference.

Everything that touches full-volume inference lives here so that train.py (validation), evaluate.py and
benchmark.py use exactly the same code path.
"""
import csv
import json
import os
import platform
import random
import subprocess
from itertools import product

import numpy as np
import torch
import torch.nn.functional as F

from data.ids import read_split, split_hash


# ------------------------------------------------------------------ reproducibility / logging
def set_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def worker_init_fn(worker_id):
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed(s)
    random.seed(s)


def log_row(csv_path, row):
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "n/a"


def env_info():
    info = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), platform=platform.platform())
    try:
        import monai
        info["monai"] = monai.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
    return info


# ------------------------------------------------------------------ class weights (TRAIN labels only)
def compute_class_weights(data_dir, split_file, num_classes=4, method="sqrt_inv", eps=1e-8):
    cache = os.path.join(data_dir, f"_class_weights_{split_hash(split_file)}_{method}.json")
    if os.path.exists(cache):
        return torch.tensor(json.load(open(cache))["weights"], dtype=torch.float32)
    counts = np.zeros(num_classes, dtype=np.float64)
    for cid in read_split(split_file):
        lbl = np.load(os.path.join(data_dir, f"{cid}_label.npy"), mmap_mode="r")
        counts += np.bincount(np.asarray(lbl).ravel(), minlength=num_classes)[:num_classes]
    freq = counts / counts.sum()
    inv = {"inv": 1.0 / (freq + eps), "sqrt_inv": 1.0 / np.sqrt(freq + eps)}[method]
    w = inv / inv.mean()
    try:
        json.dump(dict(weights=w.tolist(), freq=freq.tolist(), method=method, split=split_file), open(cache, "w"))
    except OSError:
        pass
    print(f"[class weights] freq={np.round(freq, 5).tolist()}  weights({method})={np.round(w, 3).tolist()}")
    return torch.tensor(w, dtype=torch.float32)


# ------------------------------------------------------------------ boundary targets (GPU, after augmentation)
def region_onehot(seg):
    """seg (B,D,H,W) raw labels -> (B,3,D,H,W) float masks of ET, TC, WT."""
    et = (seg == 3)
    tc = (seg == 1) | et
    wt = seg > 0
    return torch.stack([et, tc, wt], dim=1).float()


def boundary_band(mask, thickness=1):
    """Morphological gradient with a cubic (26-connected) structuring element:
         E = dilate_t(M) - erode_t(M),   band width 2t+1 voxels centred on the contour.
    Out-of-patch voxels are ignored for dilation and treated as foreground for erosion, so patch faces do not
    create spurious edges."""
    k = 2 * thickness + 1
    dil = F.max_pool3d(mask, k, 1, thickness)
    ero = 1.0 - F.max_pool3d(1.0 - mask, k, 1, thickness)
    return (dil - ero).clamp(0, 1)


def make_edge_targets(seg, mode="regions", thickness=1):
    reg = region_onehot(seg)
    if mode == "wt":
        reg = reg[:, 2:3]
    return boundary_band(reg, thickness)


# ------------------------------------------------------------------ complexity
def count_params(model, include_edge=False):
    return sum(p.numel() for n, p in model.named_parameters() if include_edge or "edge_head" not in n)


@torch.no_grad()
def count_macs(model, input_shape=(1, 4, 96, 96, 96), device="cpu", include_edge=False):
    """Multiply-accumulates of conv / linear / matmul layers (torch FlopCounterMode / 2).  Eval mode: the boundary
    head is skipped unless include_edge=True."""
    from torch.utils.flop_counter import FlopCounterMode
    was_training = model.training
    old = getattr(model, "edge_at_inference", None)
    model.eval()
    if include_edge and old is not None:
        model.edge_at_inference = True
    x = torch.zeros(input_shape, device=device)
    model.to(device)
    with FlopCounterMode(display=False) as fc:
        model(x)
    if old is not None:
        model.edge_at_inference = old
    model.train(was_training)
    return fc.get_total_flops() / 2.0


# ------------------------------------------------------------------ inference
def brain_bbox(image, margin=8):
    nz = (image.abs().sum(0) > 0).cpu().numpy()
    if not nz.any():
        return tuple(slice(0, s) for s in nz.shape)
    idx = np.argwhere(nz)
    lo, hi = np.maximum(idx.min(0) - margin, 0), np.minimum(idx.max(0) + 1 + margin, nz.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


_TTA = {"none": [()], "flip3": [(), (2,), (3,), (4,)],
        "flip8": [tuple(d for d, on in zip((2, 3, 4), bits) if on) for bits in product((0, 1), repeat=3)]}


@torch.no_grad()
def predict_volume(model, image, roi_size=(96, 96, 96), overlap=0.5, sw_batch_size=2, tta="none", amp=True,
                   device="cuda", crop_brain=True, drop_channel=None, return_prob=False):
    """Sliding-window inference on one full volume.
    image: float32 tensor (C,D,H,W) on CPU.  Returns uint8 label map (D,H,W) in raw-label convention
    (and optionally the (4,D,H,W) float16 probability map).
    Gaussian importance weighting; softmax probabilities are averaged over TTA flips."""
    from monai.inferers import sliding_window_inference
    model.eval()
    img = image.clone() if drop_channel is not None else image
    if drop_channel is not None:
        img[drop_channel] = 0
    full_shape = tuple(img.shape[1:])
    sl = brain_bbox(img) if crop_brain else tuple(slice(0, s) for s in full_shape)
    x = img[(slice(None),) + sl][None].to(device)
    dev_type = "cuda" if "cuda" in str(device) else "cpu"

    def predictor(z):
        with torch.autocast(device_type=dev_type, dtype=torch.float16, enabled=(amp and dev_type == "cuda")):
            return model(z)[0].float()

    acc = None
    for fl in _TTA[tta]:
        xi = torch.flip(x, fl) if fl else x
        lg = sliding_window_inference(xi, roi_size, sw_batch_size, predictor, overlap=overlap, mode="gaussian",
                                      sigma_scale=0.125, padding_mode="constant", progress=False)
        pr = torch.softmax(lg, 1)
        pr = torch.flip(pr, fl) if fl else pr
        acc = pr if acc is None else acc + pr
    acc = acc / len(_TTA[tta])
    pred = np.zeros(full_shape, np.uint8)
    pred[sl] = acc.argmax(1)[0].to(torch.uint8).cpu().numpy()
    if not return_prob:
        return pred
    prob = np.zeros((acc.shape[1],) + full_shape, np.float16)
    prob[(slice(None),) + sl] = acc[0].half().cpu().numpy()
    return pred, prob


def load_model_from_exp(exp_dir, ckpt="best", device="cuda"):
    from models.registry import build_model
    cfg = json.load(open(os.path.join(exp_dir, "config.json")))
    model = build_model(cfg["model_name"], patch_size=tuple(cfg["patch_size"]), **cfg["model_kwargs"])
    state = torch.load(os.path.join(exp_dir, "checkpoints", f"{ckpt}.pth"), map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state)
    return model.to(device).eval(), cfg
