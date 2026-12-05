# SAGE-UNet

Lightweight, boundary-aware 3D U-Net for multimodal MRI segmentation of meningioma (BraTS-MEN).
**S**queeze-and-excitation attention, **A**trous (dilated) bottleneck, **G**host convolutions and **E**dge supervision
on a compact 3D U-Net. The boundary head is a training-time auxiliary branch; it is not executed at inference.

## Requirements
Python 3.10, PyTorch ≥ 2.1 (tested with 2.6, CUDA 12.4), MONAI ≥ 1.3. `pip install -r requirements.txt`

## Data
BraTS-MEN training data (T1n, T1c, T2w, T2-FLAIR and segmentation per case) from the challenge website; it is not included.
Raw labels: 1 = NETC, 2 = SNFH, 3 = ET. Evaluation regions are nested: ET = {3}, TC = {1, 3}, WT = {1, 2, 3}.

```bash
export SAGE_RAW=/data/BraTS-MEN-Train  SAGE_PRE=/data/preprocessed  SAGE_SPL=/data/splits  SAGE_EXP=/data/experiments
python precache.py    --raw_dir $SAGE_RAW --out_dir $SAGE_PRE      # brain z-score, .npy cache, case_meta.csv
python make_splits.py --data_dir $SAGE_PRE --out_dir $SAGE_SPL     # patient-grouped train / val / test (80/10/10), overlap asserted zero
python cohort_stats.py --data_dir $SAGE_PRE --splits $SAGE_SPL     # dataset description table
```

## Train and evaluate
Every run is named `<model>__s<seed>` and written to `$SAGE_EXP/<name>/` (`best.pth`, `config.json`, `status.json`, logs, `eval/`).

```bash
python experiments.py --list                                       # all defined runs
python experiments.py --names sage_loss_ce --seeds 0 1 2 --run \
    --train_args --epochs 100 --val_every 10 --val_cases 104 --neg_in_brain --small_boost 3
```
Attention variants in place of SE (cross-entropy loss): `--group attention_ce` (`sage_eca_ce`, `sage_cbam_ce`; the SE and no-attention references are `sage_loss_ce` and `sage_wo_se_ce`).
`--print` shows the commands instead of running them. Finished runs are skipped. `train.py` and `evaluate.py` can also be called directly
(`python evaluate.py --exp_name <run> --split_file $SAGE_SPL/test.txt --split_name test`); evaluation writes one row per case
(Dice, HD95, ASD, surface Dice, boundary Dice, sensitivity, precision, volumes) to `eval/test_per_case.csv`.

## Efficiency and statistics
```bash
python benchmark.py --exp_names sage_loss_ce__s0 resunet3d_ce__s0 --exp_root $SAGE_EXP --input 96 --volume --out efficiency.csv
python stats_analysis.py paired --exp_root $SAGE_EXP --ref sage_loss_ce --others resunet3d_ce unet3d_ce --seeds 0 1 2 --out stats
```
`benchmark.py` reports parameters, MACs, latency, throughput, peak memory and full-volume inference time. `stats_analysis.py` runs paired
Wilcoxon tests with Holm correction, bootstrap confidence intervals and effect sizes.

## Comparison models
UNet3D, ResUNet3D, AttU-Net3D, SegResNet, UNETR and SwinUNETR are built in. SegFormer3D and MedNeXt use the authors' official code, downloaded
(not redistributed) by `bash scripts/get_third_party.sh`. The nnU-Net v2 baseline on the same split is `bash scripts/nnunet_baseline.sh`.

## Layout
| Path | Content |
|---|---|
| `models/` | SAGE-UNet (`sageunet.py`), baselines, model registry |
| `data/` | dataset, patch sampling, augmentation |
| `train.py`, `evaluate.py`, `experiments.py` | training, evaluation, run definitions |
| `metrics.py`, `losses.py`, `utils.py` | metrics (nested regions), losses, inference / boundary-target helpers |
| `benchmark.py`, `stats_analysis.py`, `visualization.py` | efficiency, statistics, figures |
| `tests/` | unit tests on synthetic data: `python tests/test_all.py` |

## Citation
Johnson SM, Anantharajan S. *SAGE-UNet: a compact boundary-aware 3D convolutional neural network for meningioma segmentation from multimodal MRI.* Frontiers in Neuroinformatics (under-review). Machine-readable: `CITATION.cff`.

## License
MIT (see `LICENSE`).
