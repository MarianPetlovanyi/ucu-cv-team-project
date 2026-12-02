"""E1 follow-up (cached features, CPU): per class, what do descriptions change, and where do zero-shot errors go?

Writes results/dtd/zs_per_class_<model>.csv: accuracy with the 8 templates vs 8 templates + description,
and the most frequent wrong prediction for each class under both prompt sets.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cvhw.models import VLMS
from cvhw.utils import CACHE, RESULTS


def main(models=("clip_b16_openai", "siglip_b16_webli")):
    for key in models:
        d = torch.load(CACHE / "features" / "dtd" / f"{key}.pt")
        names = d["classnames"]
        X = F.normalize(d["test"]["X"], dim=-1)
        y = d["test"]["y"].numpy()
        rows = {c: {} for c in names}
        for ps in ("name", "ensemble8", "describe8"):
            pred = (X @ d["text"][ps].T).argmax(1).numpy()
            for i, c in enumerate(names):
                m = y == i
                rows[c][f"acc_{ps}"] = float(np.mean(pred[m] == i))
                wrong = pred[m][pred[m] != i]
                if len(wrong):
                    j, n = np.unique(wrong, return_counts=True)
                    rows[c][f"top_wrong_{ps}"] = f"{names[j[n.argmax()]]} ({n.max()}/{m.sum()})"
            # how many classes are never predicted / absorb many images
            counts = np.bincount(pred, minlength=len(names))
            print(f"{key} {ps}: acc {np.mean(pred == y):.3f}; never predicted: {[names[i] for i in np.flatnonzero(counts == 0)]}; "
                  f"most predicted: {[(names[i], int(counts[i])) for i in np.argsort(-counts)[:4]]}")
        df = pd.DataFrame(rows).T
        df["gain_desc"] = df.acc_describe8 - df.acc_ensemble8
        df.sort_values("gain_desc").to_csv(RESULTS / "dtd" / f"zs_per_class_{key}.csv")
        print(df.sort_values("gain_desc")[["acc_ensemble8", "acc_describe8", "gain_desc", "top_wrong_ensemble8", "top_wrong_describe8"]].to_string())


def class_examples(classes=("interlaced", "sprinkled"), n=8):
    """What the classes hurt most by the LLM-written descriptions actually look like (LLM appendix figure)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cvhw.data import HFImages, get_dtd
    from cvhw.prompts import DTD_DESCRIPTIONS

    splits, names = get_dtd()
    tr = HFImages(*splits["train"])
    fig, axes = plt.subplots(len(classes), n, figsize=(1.6 * n, 1.95 * len(classes)))
    for r, c in enumerate(classes):
        for a, i in zip(axes[r], np.flatnonzero(tr.labels == names.index(c))[::7][:n]):
            a.imshow(tr.image(i).resize((200, 200)))
            a.set_xticks([]), a.set_yticks([])
        axes[r, 0].set_ylabel(c, fontsize=10)
        axes[r, 0].set_title(f'{c}: "{DTD_DESCRIPTIONS[c]}"', fontsize=9, loc="left")
    fig.tight_layout()
    out = RESULTS.parent / "report" / "figures"
    fig.savefig(out / "desc_check.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
    class_examples()
