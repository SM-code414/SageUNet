#!/bin/bash
# nnU-Net v2 reference run (3d_fullres, fold 0 = our train/val split, 100 epochs) and scoring with this repo's evaluate.py.
# Needs the variables SAGE_RAW (raw BraTS-MEN), SAGE_PRE, SAGE_SPL, SAGE_EXP exported.  Finished steps are skipped on a re-run.
#   bash scripts/nnunet_baseline.sh            (environment variable BASE = working folder, default ./nnunet_work)
CODE=$(cd "$(dirname "$0")/.." && pwd)
BASE=${BASE:-$PWD/nnunet_work}
ENV=$BASE/nnunet_env
export nnUNet_raw=$BASE/raw nnUNet_preprocessed=$BASE/preprocessed nnUNet_results=$BASE/results
export nnUNet_compile=false nnUNet_n_proc_DA=${NNUNET_NPROC:-5}      # torch.compile off: avoids a Triton/gcc build step at start-up
DS=Dataset501_MENSAGE
TR=nnUNetTrainer_100epochs
RD=$nnUNet_results/$DS/${TR}__nnUNetPlans__3d_fullres/fold_0
PY=${PY:-python}                                                     # environment with nibabel and this repo's requirements
fail() { echo "FAILED: $*"; exit 1; }
step() { echo; echo "=== $(date '+%F %T')  $* ==="; }
for v in SAGE_RAW SAGE_PRE SAGE_SPL SAGE_EXP; do [ -n "${!v}" ] || fail "export $v first"; done
mkdir -p $nnUNet_raw $nnUNet_preprocessed $nnUNet_results

step "1. environment (separate venv; torch 2.6.0 = the CUDA 12.4 build; use the build that matches your driver)"
if [ ! -x $ENV/bin/nnUNetv2_train ]; then
  rm -rf $ENV
  python3 -m venv $ENV                  || fail "venv"
  $ENV/bin/pip install --upgrade pip    || fail "pip upgrade"
  $ENV/bin/pip install torch==2.6.0 torchvision==0.21.0 || fail "torch install"
  $ENV/bin/pip install nnunetv2         || fail "nnunetv2 install"
fi
$ENV/bin/python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" || fail "torch cannot see the GPU"

step "2. convert the dataset (our train/val/test split)"
[ -f $nnUNet_raw/$DS/dataset.json ] || $PY $CODE/nnunet_prepare.py prepare --raw_dir $SAGE_RAW --splits $SAGE_SPL --nnunet_raw $nnUNet_raw --dataset_id 501 || fail "prepare"

step "3. plan and preprocess (3d_fullres only)"
[ -d $nnUNet_preprocessed/$DS/nnUNetPlans_3d_fullres ] || $ENV/bin/nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity -c 3d_fullres -np 4 -npfp 4 || fail "plan_and_preprocess"

step "4. our split as fold 0"
$PY - <<PYEOF || fail "splits"
import json, os
spl = os.environ["SAGE_SPL"]
rd = lambda f: [l.strip() for l in open(os.path.join(spl, f)) if l.strip()]
json.dump([{"train": rd("train.txt"), "val": rd("val.txt")}], open(os.path.join(os.environ["nnUNet_preprocessed"], "$DS", "splits_final.json"), "w"), indent=1)
PYEOF

step "5. training, 100 epochs (resumes if interrupted)"
if [ ! -f $RD/checkpoint_final.pth ]; then
  C=""; [ -f $RD/checkpoint_latest.pth ] && C="--c"
  $ENV/bin/nnUNetv2_train 501 3d_fullres 0 -tr $TR $C -device cuda || fail "training"
fi

step "6. predict the test cases (no mirroring test-time augmentation, as for the other models)"
[ "$(ls $BASE/preds_nn/*.nii.gz 2>/dev/null | wc -l)" -ge "$(wc -l < $SAGE_SPL/test.txt)" ] || \
  $ENV/bin/nnUNetv2_predict -i $nnUNet_raw/$DS/imagesTs -o $BASE/preds_nn -d 501 -c 3d_fullres -f 0 -tr $TR --disable_tta -device cuda || fail "predict"

step "7. convert the labels back and score with evaluate.py"
if [ ! -f $SAGE_EXP/nnunet_3d_fullres/eval/test_per_case.csv ]; then
  $PY $CODE/nnunet_prepare.py convert --pred_dir $BASE/preds_nn --out_dir $BASE/preds_raw || fail "convert"
  $PY $CODE/evaluate.py --data_dir $SAGE_PRE --split_file $SAGE_SPL/test.txt --split_name test --exp_root $SAGE_EXP \
      --exp_name nnunet_3d_fullres --pred_dir $BASE/preds_raw || fail "evaluate"
fi
step "DONE  ->  $SAGE_EXP/nnunet_3d_fullres/eval/test_per_case.csv"
