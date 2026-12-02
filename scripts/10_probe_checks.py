"""Robustness check for E3/E4 (cached features, CPU, ~2 min).

The lam picked on val often sits at the bottom of the grid (1e-6). With k=1 the data are linearly separable, so at tiny
lam the optimum is far away and L-BFGS (200 iterations, warm-started along the lam path) may stop before reaching it:
the result would then depend on the optimiser budget and the warm start (implicit regularisation), not just on lam.
Here we refit at the chosen lam from scratch with 200 vs 2000 iterations, and extend the grid down to 1e-8.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cvhw.data import few_shot_indices
from cvhw.probe import LAMBDAS, accuracy, fit_logreg, select_and_fit
from cvhw.utils import CACHE, RESULTS, load_json


def main(key="clip_b16_openai", ks=(1, 4, 60), seeds=3):
    d = torch.load(CACHE / "features" / "dtd" / f"{key}.pt")
    X = {s: F.normalize(d[s]["X"], dim=-1) for s in ("train", "val", "test")}
    Y = {s: d[s]["y"] for s in ("train", "val", "test")}
    ps = load_json(RESULTS / "dtd" / "zero_shot_choice.json")[key]["prompt_set"]
    Wref = d["logit_scale"] * d["text"][ps]
    rows = []
    for k in ks:
        for seed in ([0] if k >= 60 else range(seeds)):
            pos = torch.as_tensor(few_shot_indices(Y["train"].numpy(), k, seed))
            Xk, yk = X["train"][pos], Y["train"][pos]
            for method, ref in (("probe", None), ("prior", Wref)):
                r = select_and_fit(Xk, yk, X["val"], Y["val"], 47, W_ref=ref)
                lam = r["lam"]
                row = {"k": k, "seed": seed, "method": method, "lam": lam,
                       "path_200": accuracy(X["test"] @ r["W"].T + r["b"], Y["test"]),
                       "Wnorm_path": float(r["W"].norm())}
                for it in (200, 2000):
                    W, b = fit_logreg(Xk, yk, 47, lam, W_ref=ref, max_iter=it)
                    row[f"cold_{it}"] = accuracy(X["test"] @ W.T + b, Y["test"])
                    row[f"Wnorm_cold_{it}"] = float(W.norm())
                r8 = select_and_fit(Xk, yk, X["val"], Y["val"], 47, W_ref=ref, lambdas=LAMBDAS + [1e-7, 1e-8])
                row["wide_grid_lam"], row["wide_grid_acc"] = r8["lam"], accuracy(X["test"] @ r8["W"].T + r8["b"], Y["test"])
                rows.append(row)
                print({k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in row.items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "dtd" / f"probe_checks_{key}.csv", index=False)
    print(df.groupby(["method", "k"])[["path_200", "cold_200", "cold_2000", "wide_grid_acc"]].mean().round(3))


if __name__ == "__main__":
    main()
