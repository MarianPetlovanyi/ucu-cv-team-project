"""E6 driver: learning-rate sweep at k=60 (seed 0), lr picked on VAL, then more seeds and few-shot runs.

Every run is a separate `04_finetune.py` process, so each one logs its own history/summary.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FT = ROOT / "results" / "dtd" / "finetune"

GRID = {
    "clip_b16_openai": {"lrs": [3e-6, 1e-5, 3e-5], "wd": 0.1},
    "convnext_b_in22k": {"lrs": [3e-5, 1e-4, 3e-4], "wd": 0.05},
    # E9, added later: same grid as CLIP B/16; 3e-6 won on val at the edge of the grid, so 1e-6 was added (val only)
    "siglip_b16_webli": {"lrs": [1e-6, 3e-6, 1e-5, 3e-5], "wd": 0.1},
}
FEW_SHOT = {4: 60, 16: 30}   # k -> epochs (~300 and ~700 optimiser steps at batch 32)
EXTRA_SEEDS = [1, 2]


def run(model, k, seed, lr, wd, epochs, save=False):
    tag = f"{model}_k{k}_s{seed}_lr{lr:g}"
    if (FT / tag / "summary.json").exists():
        print("skip (done)", tag, flush=True)
        return tag
    cmd = [sys.executable, str(ROOT / "scripts" / "04_finetune.py"), "--model", model, "--k", str(k), "--seed", str(seed),
           "--lr", str(lr), "--wd", str(wd), "--epochs", str(epochs), "--tag", tag] + (["--save_ckpt"] if save else [])
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return tag


def val_acc(tag):
    return json.load(open(FT / tag / "summary.json"))["val_acc"]


def main():
    models = sys.argv[1:] or list(GRID)
    for model in models:
        g = GRID[model]
        tags = {lr: run(model, 60, 0, lr, g["wd"], 15, save=True) for lr in g["lrs"]}
        best_lr = max(tags, key=lambda lr: val_acc(tags[lr]))
        print(f"== {model}: val acc by lr", {lr: round(val_acc(t), 4) for lr, t in tags.items()}, "-> lr", best_lr, flush=True)
        (FT / f"_chosen_lr_{model}.json").write_text(json.dumps({"lr": best_lr, "val": {str(k): val_acc(t) for k, t in tags.items()}}))
        for s in EXTRA_SEEDS:
            run(model, 60, s, best_lr, g["wd"], 15)
        if model == "clip_b16_openai":   # few-shot fine-tuning only for CLIP B/16
            for k, ep in FEW_SHOT.items():
                for s in [0] + EXTRA_SEEDS:
                    run(model, k, s, best_lr, g["wd"], ep)


if __name__ == "__main__":
    main()
