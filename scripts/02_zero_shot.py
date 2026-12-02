"""E1 (prompt sets) and E2 (which VLM): zero-shot accuracy from cached features.

Writes results/dtd/zero_shot.csv (model x prompt set, val and test accuracy), results/dtd/zero_shot_choice.json
(the prompt set picked on val for each model) and per-class test accuracy of the chosen prompt set.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cvhw.models import VLMS
from cvhw.prompts import PROMPT_SETS
from cvhw.utils import CACHE, RESULTS, save_json


def zs_logits(feat, text, scale):
    return scale * F.normalize(feat["X"], dim=-1) @ text.T


def main():
    rows, choice, per_class = [], {}, {}
    for key in VLMS:
        f = CACHE / "features" / "dtd" / f"{key}.pt"
        if not f.exists():
            print("missing", f)
            continue
        d = torch.load(f)
        for ps in PROMPT_SETS:
            r = {"model": key, "prompt_set": ps}
            for split in ("val", "test"):
                pred = zs_logits(d[split], d["text"][ps], d["logit_scale"]).argmax(1)
                r[f"{split}_acc"] = float((pred == d[split]["y"]).float().mean())
            rows.append(r)
        df_m = pd.DataFrame([r for r in rows if r["model"] == key])
        best = df_m.sort_values("val_acc", ascending=False, kind="stable").iloc[0]
        choice[key] = {"prompt_set": best.prompt_set, "val_acc": best.val_acc, "test_acc": best.test_acc}
        pred = zs_logits(d["test"], d["text"][best.prompt_set], d["logit_scale"]).argmax(1)
        y = d["test"]["y"]
        per_class[key] = {c: float((pred[y == i] == i).float().mean()) for i, c in enumerate(d["classnames"])}

    df = pd.DataFrame(rows)
    out = RESULTS / "dtd"
    df.to_csv(out / "zero_shot.csv", index=False)
    save_json(choice, out / "zero_shot_choice.json")
    pd.DataFrame(per_class).to_csv(out / "zero_shot_per_class_test.csv")
    print(df.pivot(index="model", columns="prompt_set", values="test_acc").round(3)[PROMPT_SETS])
    print(choice)


if __name__ == "__main__":
    main()
