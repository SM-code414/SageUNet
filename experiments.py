#!/usr/bin/env python3
# experiments.py — the experiment matrix plus a resumable queue runner.
#
#   python experiments.py --list
#   python experiments.py --group core --seeds 0 1 2 --print            # show train + evaluate commands
#   python experiments.py --group core --seeds 0 1 2 --run             # run sequentially, skipping finished runs
#
# Run names are  <name>__s<seed>.  A run counts as finished when status.json says so; evaluation is skipped when
# eval/<split>_per_case.csv exists.  Paths come from SAGE_PRE / SAGE_SPL / SAGE_EXP or the defaults in PATHS.

import argparse
import shlex
import json
import os
import subprocess
import sys

PATHS = dict(data_dir=os.environ.get("SAGE_PRE", "preprocessed"),
             splits=os.environ.get("SAGE_SPL", "splits").rstrip("/") + "/",
             exp_root=os.environ.get("SAGE_EXP", "experiments"))

FULL = ["--model", "sage", "--attn", "se", "--conv_type", "ghost", "--dilated_bottleneck", "--edge_channels", "3"]


def sage(attn="none", conv="plain", dil=False, edge=0, **extra):
    a = ["--model", "sage", "--attn", attn, "--conv_type", conv, "--edge_channels", str(edge)]
    return a + (["--dilated_bottleneck"] if dil else []) + [x for kv in extra.items() for x in (f"--{kv[0]}", str(kv[1]))]


def extra_args(**kw):
    return [x for kv in kw.items() for x in (f"--{kv[0]}", str(kv[1]))]


# group -> {name: train args}
G = {}
# ---- comparison models (same split, preprocessing, loss, schedule, evaluation) ----
G["baselines"] = {
    "unet3d": ["--model", "unet3d"], "resunet3d": ["--model", "resunet3d"], "attunet3d": ["--model", "attunet3d"],
    "segresnet": ["--model", "segresnet"],
    "unetr": ["--model", "unetr", "--batch_size", "2", "--accum", "2", "--lr", "1e-4"],   # transformer: 1e-3 under-trains it
    "swinunetr": ["--model", "swinunetr", "--model_kwargs", json.dumps({"feature_size": 48}), "--batch_size", "1", "--accum", "4", "--lr", "1e-4"],
}
# controls: baselines combined with the SAGE skeleton / the boundary head
G["baselines"]["segformer3d"] = ["--model", "segformer3d", "--lr", "1e-4"]    # light transformer; official lr 1e-4
G["controls"] = {
    "unet3d_sage": ["--model", "unet3d_sage"], "resunet3d_sage": ["--model", "resunet3d_sage"], "attunet3d_sage": ["--model", "attunet3d_sage"],
    "unet3d_edge": ["--model", "unet3d", "--edge_channels", "3"], "resunet3d_edge": ["--model", "resunet3d", "--edge_channels", "3"],
    "attunet3d_edge": ["--model", "attunet3d", "--edge_channels", "3"],
    "unet3d_sage_edge": ["--model", "unet3d_sage", "--edge_channels", "3"], "resunet3d_sage_edge": ["--model", "resunet3d_sage", "--edge_channels", "3"],
    "attunet3d_sage_edge": ["--model", "attunet3d_sage", "--edge_channels", "3"],
}
# ---- component ablation.  S0 = SAGE skeleton with every component off ----
G["core"] = {"sage_full": FULL, "sage_s0": sage()}
G["ablation_add"] = {"sage_se": sage("se"), "sage_ghost": sage(conv="ghost"), "sage_dil": sage(dil=True), "sage_edge": sage(edge=3)}
G["ablation_loo"] = {"sage_wo_se": sage(conv="ghost", dil=True, edge=3), "sage_wo_ghost": sage("se", dil=True, edge=3),
                     "sage_wo_dil": sage("se", "ghost", edge=3), "sage_wo_edge": sage("se", "ghost", dil=True)}
G["ablation_alt"] = {                                                   # alternative attention / lightweight convolutions
    "sage_eca": sage("eca", "ghost", True, 3), "sage_cbam": sage("cbam", "ghost", True, 3), "sage_noattn": sage("none", "ghost", True, 3),
    "sage_dwsep": sage("se", "dwsep", True, 3), "sage_ghostlegacy": sage("se", "ghost_legacy", True, 3), "sage_plainconv": sage("se", "plain", True, 3)}
# ---- boundary supervision ----
G["edge"] = {"sage_edge_wt": sage("se", "ghost", True, 1), "sage_edge_lam0.01": FULL + extra_args(edge_lambda=0.01),
             "sage_edge_lam0.1": FULL + extra_args(edge_lambda=0.1), "sage_edge_lam0.2": FULL + extra_args(edge_lambda=0.2),
             "sage_edge_thick2": FULL + extra_args(edge_thickness=2)}
# ---- loss function ----
# The four conventional losses run WITHOUT class weights; the matched Focal-Tversky rows are sage_ft_ref (weighted) and sage_ft_nocw (unweighted).
G["loss"] = {f"sage_loss_{l}": FULL + extra_args(loss=l, class_weights="none") for l in ("ce", "dice", "dice_ce", "tversky")}
G["loss"].update({"sage_ft_a0.5b0.5": FULL + extra_args(alpha=0.5, beta=0.5), "sage_ft_a0.2b0.8": FULL + extra_args(alpha=0.2, beta=0.8),
                  "sage_ft_nocw": FULL + extra_args(class_weights="none"),
                  "sage_ft_absent_include": FULL + extra_args(absent="include")})   # penalises false positives of labels absent from the batch
G["loss"]["sage_ft_ref"] = FULL       # focal Tversky with class weights (reference row)
CE = extra_args(loss="ce", class_weights="none")
G["cecheck"] = {     # one run of every comparison model with the cross-entropy loss (seed 0)
    "sage_s0_ce": G["core"]["sage_s0"] + CE,
    "resunet3d_ce": G["baselines"]["resunet3d"] + CE,
    "unet3d_ce": G["baselines"]["unet3d"] + extra_args(lr="3e-4") + CE,       # unet3d / attunet3d diverged at 1e-3
    "attunet3d_ce": G["baselines"]["attunet3d"] + extra_args(lr="3e-4") + CE,
    "segresnet_ce": G["baselines"]["segresnet"] + CE,
    "segformer3d_ce": G["baselines"]["segformer3d"] + CE,
    "unetr_ce": G["baselines"]["unetr"] + CE,
    "swinunetr_ce": G["baselines"]["swinunetr"] + CE,
}
G["ablation_ce"] = {k + "_ce": v + CE for g in ("ablation_add", "ablation_loo") for k, v in G[g].items()}   # component ablation with the cross-entropy loss
G["attention_ce"] = {k + "_ce": G["ablation_alt"][k] + CE for k in ("sage_eca", "sage_cbam")}   # ECA / CBAM instead of SE in the full model, cross-entropy loss (SE = sage_loss_ce, none = sage_wo_se_ce)
G["edge_ce"] = {f"sage_edge_lam{v}_ce": FULL + extra_args(edge_lambda=v) + CE for v in ("0.01", "0.1", "0.2", "0.5")}   # edge-loss weight study with the cross-entropy loss (default 0.05)
G["edge_ce"]["sage_edge_wt_ce"] = G["edge"]["sage_edge_wt"] + CE                                                          # whole-tumour outline only
G["controls_ce"] = {k + "_ce": v + (extra_args(lr="3e-4") if k.startswith(("unet3d", "attunet3d")) else []) + CE for k, v in G["controls"].items()}   # baselines with SAGE parts, cross-entropy loss
G["mednext_ce"] = {"mednext_ce": ["--model", "mednext", "--model_kwargs", json.dumps({"model_id": "S", "kernel_size": 3}),
                                 "--batch_size", "2", "--accum", "2"] + CE}      # MedNeXt-S (k=3), effective batch 4, cross-entropy loss
G["all"] = {k: v for g in ("core", "baselines", "controls", "ablation_add", "ablation_loo", "ablation_alt", "edge", "loss", "cecheck", "ablation_ce", "attention_ce", "edge_ce", "controls_ce", "mednext_ce") for k, v in G[g].items()}
# suggested priority when GPU time is limited (3 seeds for the first two lines, 1 seed for the rest):
PRIORITY = ["core", "baselines", "ablation_add", "ablation_loo", "controls", "edge", "loss", "ablation_alt"]


def cmds(name, args, seed, a):
    run = f"{name}__s{seed}"
    common = ["--data_dir", PATHS["data_dir"], "--exp_root", PATHS["exp_root"], "--seed", str(seed)]
    train = [sys.executable, "train.py", "--exp_name", run, "--split_train", PATHS["splits"] + "train.txt",
             "--split_val", PATHS["splits"] + "val.txt", "--split_test", PATHS["splits"] + "test.txt", "--resume"] + common + args + a.train_args
    evals = [[sys.executable, "evaluate.py", "--exp_name", run, "--split_file", PATHS["splits"] + f"{s}.txt", "--split_name", s,
              "--data_dir", PATHS["data_dir"], "--exp_root", PATHS["exp_root"], "--tta", a.tta] for s in a.eval_splits]
    return run, train, evals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--group", default=None, choices=sorted(G))
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--eval_splits", nargs="*", default=["val", "test"])
    ap.add_argument("--tta", default="none")
    ap.add_argument("--train_args", nargs=argparse.REMAINDER, default=[], help="extra args appended to every train.py call (put last)")
    a = ap.parse_args()
    if a.list:
        for g, d in G.items():
            if g != "all":
                print(f"[{g}]"); [print("   ", n, " ".join(v)) for n, v in d.items()]
        print("suggested order:", PRIORITY); return
    sel = {n: G["all"][n] for n in a.names} if a.names else G[a.group]
    for seed in a.seeds:
        for name, args in sel.items():
            run, train, evals = cmds(name, args, seed, a)
            done = os.path.exists(os.path.join(PATHS["exp_root"], run, "status.json"))
            if a.print:
                print(("# done " if done else "") + shlex.join(train)); [print(shlex.join(e)) for e in evals]
            if a.run:
                if not done:
                    subprocess.run(train, check=True)
                for s, e in zip(a.eval_splits, evals):
                    if not os.path.exists(os.path.join(PATHS["exp_root"], run, "eval", f"{s}_per_case.csv")):
                        subprocess.run(e, check=True)


if __name__ == "__main__":
    main()
