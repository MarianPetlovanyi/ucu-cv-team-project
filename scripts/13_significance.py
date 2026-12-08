"""Which differences could be noise? Paired bootstrap over the 1,880 test images (same images for both models).

For each comparison: accuracy of A and B, the difference, and a 95% CI of the difference from 10,000 bootstrap
resamples of the test set. Seed-to-seed variation (sampling of the support set, training randomness) is a separate
source of noise and is reported in probes.csv / finetune_runs.csv; this only measures test-set sampling noise.
Writes results/dtd/significance.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cvhw.utils import CACHE, RESULTS, load_json


def zero_shot_pred(key):
    d = torch.load(CACHE / "features" / "dtd" / f"{key}.pt")
    ps = load_json(RESULTS / "dtd" / "zero_shot_choice.json")[key]["prompt_set"]
    return (F.normalize(d["test"]["X"].float(), dim=-1) @ d["text"][ps].float().T).argmax(1).numpy(), d["test"]["y"].numpy()


def probe_pred(key, method):
    d = torch.load(CACHE / "logits" / "dtd" / f"{key}_k60.pt")
    return d[method].argmax(1).numpy(), d["y"].numpy()


def ft_pred(tag):
    d = torch.load(RESULTS / "dtd" / "finetune" / tag / "test_logits.pt")
    return d["logits"].argmax(1).numpy(), d["y"].numpy()


def chosen_tag(model, seed=0):
    p = RESULTS / "dtd" / "finetune" / f"_chosen_lr_{model}.json"
    if not p.exists():
        return None
    lr = load_json(p)["lr"]
    tag = f"{model}_k60_s{seed}_lr{lr:g}"
    return tag if (RESULTS / "dtd" / "finetune" / tag / "test_logits.pt").exists() else None


def main(B=10_000):
    preds = {}
    for key in ("clip_b16_openai", "siglip_b16_webli", "clip_l14_openai"):
        preds[f"{key} zero-shot"] = zero_shot_pred(key)
    for key in ("clip_b16_openai", "siglip_b16_webli", "clip_l14_openai", "convnext_b_in22k", "dinov2_b14_lvd142m"):
        if (CACHE / "logits" / "dtd" / f"{key}_k60.pt").exists():
            preds[f"{key} probe"] = probe_pred(key, "probe")
    for key in ("clip_b16_openai", "siglip_b16_webli"):
        preds[f"{key} prior"] = probe_pred(key, "prior")
    for model in ("clip_b16_openai", "convnext_b_in22k", "siglip_b16_webli"):
        for seed in (0, 1, 2):
            t = chosen_tag(model, seed)
            if t:
                preds[f"{model} fine-tune s{seed}"] = ft_pred(t)
    ys = {k: v[1] for k, v in preds.items()}
    y = ys["clip_b16_openai zero-shot"]
    assert all(np.array_equal(v, y) for v in ys.values()), "test order differs between sources"
    comps = [
        ("siglip_b16_webli probe", "siglip_b16_webli zero-shot"),
        ("siglip_b16_webli prior", "siglip_b16_webli probe"),
        ("clip_b16_openai prior", "clip_b16_openai probe"),
        ("convnext_b_in22k probe", "clip_b16_openai probe"),
        ("convnext_b_in22k probe", "clip_l14_openai probe"),
        ("siglip_b16_webli probe", "clip_l14_openai probe"),
        ("clip_b16_openai fine-tune s0", "clip_b16_openai probe"),
        ("convnext_b_in22k fine-tune s0", "convnext_b_in22k probe"),
        ("siglip_b16_webli probe", "convnext_b_in22k fine-tune s0"),
        ("siglip_b16_webli probe", "clip_b16_openai fine-tune s0"),
        # E9 (added 2 Dec): fine-tuning the best backbone
        ("siglip_b16_webli fine-tune s0", "siglip_b16_webli probe"),
        ("siglip_b16_webli fine-tune s0", "siglip_b16_webli prior"),
        ("siglip_b16_webli fine-tune s0", "convnext_b_in22k fine-tune s0"),
        # E10 (added 8 Dec): self-supervised DINOv2 B/14 features (no labels, no language)
        ("dinov2_b14_lvd142m probe", "convnext_b_in22k probe"),
        ("dinov2_b14_lvd142m probe", "siglip_b16_webli probe"),
        ("dinov2_b14_lvd142m probe", "clip_b16_openai probe"),
    ]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), size=(B, len(y)))
    rows = []
    for a, b in comps:
        if a not in preds or b not in preds:
            continue
        ca, cb = (preds[a][0] == y).astype(float), (preds[b][0] == y).astype(float)
        d = (ca - cb)[idx].mean(1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"A": a, "B": b, "acc_A": ca.mean(), "acc_B": cb.mean(), "diff": ca.mean() - cb.mean(),
                     "ci_lo": lo, "ci_hi": hi, "significant": bool(lo > 0 or hi < 0),
                     "A_only_right": int(((ca == 1) & (cb == 0)).sum()), "B_only_right": int(((ca == 0) & (cb == 1)).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "dtd" / "significance.csv", index=False)
    with pd.option_context("display.width", 200):
        print(df.round(4).to_string(index=False))
    error_overlap(y)


def error_overlap(y):
    """Are the errors of the best models the same images? (error analysis: model- or dataset-specific errors)"""
    import json

    out = {}
    logits = {"siglip probe": torch.load(CACHE / "logits" / "dtd" / "siglip_b16_webli_k60.pt")["probe"].float()}
    for model in ("convnext_b_in22k", "clip_b16_openai", "siglip_b16_webli"):
        t = chosen_tag(model, 0)
        if t:
            logits[f"{model} fine-tune s0"] = torch.load(RESULTS / "dtd" / "finetune" / t / "test_logits.pt")["logits"].float()
    pred = {k: v.argmax(1).numpy() for k, v in logits.items()}
    conf = {k: v.softmax(1).max(1).values.numpy() for k, v in logits.items()}
    err = {k: p != y for k, p in pred.items()}
    for k in err:
        out[k] = {"errors": int(err[k].sum()), "median_conf_on_errors": float(np.median(conf[k][err[k]])),
                  "share_of_errors_with_conf_gt_0.9": float((conf[k][err[k]] > 0.9).mean())}
    a = "siglip probe"
    for k in err:
        if k != a:
            both = err[a] & err[k]
            out[f"{a} & {k}"] = {"both_wrong": int(both.sum()), "same_wrong_label": int((both & (pred[a] == pred[k])).sum()),
                                 "expected_if_independent": float(err[a].mean() * err[k].mean() * len(y))}
    first3 = [k for k in err if not k.startswith("siglip_b16_webli")]  # the three models of the original analysis
    out["all_wrong"] = int(np.logical_and.reduce([err[k] for k in first3]).sum())
    out["all_wrong_incl_siglip_fine-tune"] = int(np.logical_and.reduce(list(err.values())).sum())
    (RESULTS / "dtd" / "error_overlap.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
