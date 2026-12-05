#!/usr/bin/env python3
# nnunet_prepare.py — run nnU-Net v2 on the same split and score it with evaluate.py.
#
# Used with nnunetv2 2.8.1 (trainer nnUNetTrainer_100epochs).  The full pipeline is scripts/nnunet_baseline.sh.
#
#   python nnunet_prepare.py prepare --raw_dir BraTS-MEN-Train --splits SPLITS --nnunet_raw $nnUNet_raw --dataset_id 501
#   (then, as printed)  nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
#                       nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_100epochs   # fold 0 == our train/val split; 100 epochs x 250 iterations
#                       nnUNetv2_predict -i <nnunet_raw>/Dataset501_MENSAGE/imagesTs -o preds_nn -d 501 -c 3d_fullres -f 0 -tr nnUNetTrainer_100epochs
#   python nnunet_prepare.py convert --pred_dir preds_nn --out_dir preds_raw        # nnU-Net region labels -> raw labels
#   python evaluate.py --exp_name nnunet_3d_fullres --pred_dir preds_raw --split_file SPLITS/test.txt --split_name test
#
# nnU-Net is trained region-based (WT / TC / ET, sigmoid) with its own preprocessing and 5-fold-style training schedule;
# say so in the paper: it is a framework baseline, not an architecture-only comparison.  Train and val cases go to imagesTr,
# test cases to imagesTs, and splits_final.json holds ONE fold with exactly our train/val partition.

import argparse
import glob
import json
import os

import numpy as np

MODS = ["t1n", "t1c", "t2w", "t2f"]


def _link(src, dst):
    if not os.path.exists(dst):
        os.symlink(os.path.abspath(src), dst)


def prepare(a):
    from data.ids import read_split
    name = f"Dataset{a.dataset_id}_MENSAGE"
    root = os.path.join(a.nnunet_raw, name)
    for d in ("imagesTr", "labelsTr", "imagesTs"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    tr, va, te = [read_split(os.path.join(a.splits, f"{s}.txt")) for s in ("train", "val", "test")]
    for cid in tr + va + te:
        pdir = os.path.join(a.raw_dir, cid)
        tgt = "imagesTs" if cid in te else "imagesTr"
        for k, m in enumerate(MODS):
            _link(glob.glob(os.path.join(pdir, f"*-{m}.nii.gz"))[0], os.path.join(root, tgt, f"{cid}_{k:04d}.nii.gz"))
        if cid not in te:
            _link(glob.glob(os.path.join(pdir, "*-seg.nii.gz"))[0], os.path.join(root, "labelsTr", f"{cid}.nii.gz"))
    json.dump({"channel_names": {str(k): m for k, m in enumerate(MODS)},
               "labels": {"background": 0, "WT": [1, 2, 3], "TC": [1, 3], "ET": [3]}, "regions_class_order": [1, 2, 3],
               "numTraining": len(tr) + len(va), "file_ending": ".nii.gz"}, open(os.path.join(root, "dataset.json"), "w"), indent=2)
    pre = os.path.join(os.environ.get("nnUNet_preprocessed", a.nnunet_raw.replace("raw", "preprocessed")), name)
    os.makedirs(pre, exist_ok=True)
    json.dump([{"train": tr, "val": va}], open(os.path.join(pre, "splits_final.json"), "w"), indent=2)
    print(f"dataset written to {root}\nsplits_final.json written to {pre}  (1 fold = our train/val)")
    print(f"next:\n  nnUNetv2_plan_and_preprocess -d {a.dataset_id} --verify_dataset_integrity\n"
          f"  nnUNetv2_train {a.dataset_id} 3d_fullres 0 -tr nnUNetTrainer_100epochs\n"
          f"  nnUNetv2_predict -i {root}/imagesTs -o preds_nn -d {a.dataset_id} -c 3d_fullres -f 0 -tr nnUNetTrainer_100epochs")
    print("NOTE: if nnU-Net re-creates splits_final.json, copy the file above over it BEFORE training.")


def convert(a):
    """nnU-Net region output (1 = WT only i.e. SNFH, 2 = TC without ET i.e. NETC, 3 = ET) -> raw labels (1 NETC, 2 SNFH, 3 ET)."""
    import nibabel as nib
    os.makedirs(a.out_dir, exist_ok=True)
    lut = np.array([0, 2, 1, 3], dtype=np.uint8)
    for f in sorted(glob.glob(os.path.join(a.pred_dir, "*.nii.gz"))):
        p = np.rint(np.asanyarray(nib.load(f).dataobj)).astype(np.uint8)
        np.save(os.path.join(a.out_dir, os.path.basename(f).replace(".nii.gz", ".npy")), lut[p])
    print(f"converted to {a.out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--raw_dir", required=True); p.add_argument("--splits", required=True)
    p.add_argument("--nnunet_raw", required=True); p.add_argument("--dataset_id", default="501")
    p = sub.add_parser("convert"); p.add_argument("--pred_dir", required=True); p.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else convert(a)
