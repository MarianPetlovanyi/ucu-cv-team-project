"""E3 (labels vs zero-shot), E4 (zero-shot prior), E5 (CLIP vs supervised features): linear probes on cached features.

For every model, k in FEW_SHOT_KS and seed:
  probe  : L2 logistic regression, lam picked on val                       (all models)
  mix    : (1-beta) log p_probe + beta log p_zeroshot, beta picked on val     (VLMs)
  prior  : logistic regression pulled towards the zero-shot classifier       (VLMs)
Writes results/dtd/probes.csv and test logits of the k=60 models (for error analysis).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cvhw.data import FEW_SHOT_KS, few_shot_indices
from cvhw.models import FEATURE_MODELS, VLMS
from cvhw.probe import accuracy, mix_logprobs, select_and_fit, select_beta
from cvhw.utils import CACHE, RESULTS, device, load_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=FEATURE_MODELS)
    ap.add_argument("--ks", nargs="+", type=int, default=FEW_SHOT_KS)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="probes.csv")
    args = ap.parse_args()

    dev = device()
    choice = load_json(RESULTS / "dtd" / "zero_shot_choice.json")
    rows = []
    logit_dir = CACHE / "logits" / "dtd"
    logit_dir.mkdir(parents=True, exist_ok=True)

    for key in args.models:
        d = torch.load(CACHE / "features" / "dtd" / f"{key}.pt")
        X = {s: F.normalize(d[s]["X"], dim=-1).to(dev) for s in ("train", "val", "test")}
        Y = {s: d[s]["y"].to(dev) for s in ("train", "val", "test")}
        C = len(d["classnames"])
        vlm = key in VLMS
        if vlm:
            ps = choice[key]["prompt_set"]
            s = d["logit_scale"]
            Wt = d["text"][ps].to(dev)
            zs = {sp: s * X[sp] @ Wt.T for sp in ("val", "test")}
            rows.append({"model": key, "k": 0, "seed": 0, "method": "zero-shot", "hp": ps,
                         "val_acc": accuracy(zs["val"], Y["val"]), "test_acc": accuracy(zs["test"], Y["test"]),
                         "fit_s": 0.0})
        ytr_np = Y["train"].cpu().numpy()
        for k in args.ks:
            for seed in ([0] if k >= 60 else range(args.seeds)):
                pos = torch.as_tensor(few_shot_indices(ytr_np, k, seed), device=dev)
                Xk, yk = X["train"][pos], Y["train"][pos]
                base = {"model": key, "k": k, "seed": seed}

                t0 = time.perf_counter()
                r = select_and_fit(Xk, yk, X["val"], Y["val"], C)
                fit_s = time.perf_counter() - t0
                lg_te = X["test"] @ r["W"].T + r["b"]
                rows.append({**base, "method": "probe", "hp": r["lam"], "val_acc": r["val_acc"],
                             "test_acc": accuracy(lg_te, Y["test"]), "fit_s": fit_s})
                logits = {"probe": lg_te}

                if vlm:
                    lg_va = X["val"] @ r["W"].T + r["b"]
                    beta, va = select_beta(lg_va, zs["val"], Y["val"])
                    lg_mix = mix_logprobs(lg_te, zs["test"], beta)
                    rows.append({**base, "method": "mix", "hp": beta, "val_acc": va,
                                 "test_acc": accuracy(lg_mix, Y["test"]), "fit_s": fit_s})
                    t0 = time.perf_counter()
                    r2 = select_and_fit(Xk, yk, X["val"], Y["val"], C, W_ref=s * Wt)
                    fit2 = time.perf_counter() - t0
                    lg_pr = X["test"] @ r2["W"].T + r2["b"]
                    rows.append({**base, "method": "prior", "hp": r2["lam"], "val_acc": r2["val_acc"],
                                 "test_acc": accuracy(lg_pr, Y["test"]), "fit_s": fit2})
                    logits.update(mix=lg_mix, prior=lg_pr)
                if k >= 60:
                    torch.save({m: v.cpu() for m, v in logits.items()} | {"y": Y["test"].cpu(), "idx": d["test"]["idx"]},
                               logit_dir / f"{key}_k60.pt")
            last = [r for r in rows if r["model"] == key and r["k"] == k]
            msg = "  ".join(f"{m}={np.mean([r['test_acc'] for r in last if r['method'] == m]):.3f}"
                            for m in ("probe", "mix", "prior") if any(r["method"] == m for r in last))
            print(f"{key:18s} k={k:3d}  {msg}", flush=True)
        save_rows(rows, RESULTS / "dtd" / args.out)


def save_rows(rows, path):
    """Replace only the rows of the models run now; the other models' rows are kept as they are (E10 added DINOv2
    later: re-running the other probes could flip lambda ties, see E4, and change numbers already reported)."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        old = old[~old.model.isin(set(new.model))]
        new = pd.concat([old, new.astype(str)], ignore_index=True)
    new.to_csv(path, index=False)


if __name__ == "__main__":
    main()
