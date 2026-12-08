"""E11: does training make the model overconfident? Calibration of zero-shot, probe and fine-tuned models on DTD test.

Confidence = max softmax probability. ECE = sum over 15 equal-width confidence bins of |accuracy - mean confidence|
weighted by the share of test images in the bin (in points of %), with a 95% bootstrap interval over test images.
Temperature scaling: one T per model (logits / T), fitted on VAL by minimising the NLL; reported on test before/after.
Accuracy is unchanged by T (the argmax does not move).

Where the val logits come from:
  zero-shot      : cached features x the model's logit scale x text classifier (exactly the zero-shot model)
  probe / prior  : the k = 60 probe refitted at the lam chosen on val (probes.csv); its test predictions are checked
                   against the cached ones (cache/logits), which are used for the test numbers
  fine-tune      : fine-tuning saved only test logits. Val logits are recomputed from the checkpoint where it exists
                   locally (cache/ckpt: seed 0 of ConvNeXt-B and SigLIP; CLIP B/16's stayed on Colab), with
                   --ft_logits (GPU; also recomputes test logits to check them against the saved ones).
                   Seeds 1 and 2 have no checkpoint: they get the temperature fitted on seed 0's val ("T from s0").

  python scripts/15_calibration.py --ft_logits     # GPU, once: val logits of the fine-tuned checkpoints
  python scripts/15_calibration.py                 # CPU, seconds: results/dtd/calibration.csv, calibration_bins.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

from cvhw.models import VLMS
from cvhw.probe import fit_logreg
from cvhw.utils import CACHE, RESULTS, load_json

RES = RESULTS / "dtd"
OUT = RES / "calibration"
N_BINS = 15
FT_MODELS = ("clip_b16_openai", "convnext_b_in22k", "siglip_b16_webli")


def chosen_tag(model, seed=0):
    lr = load_json(RES / "finetune" / f"_chosen_lr_{model}.json")["lr"]
    return f"{model}_k60_s{seed}_lr{lr:g}"


# ----------------------------------------------------------------------------------------------- metrics
def bin_stats(logits, y, n_bins=N_BINS):
    p = F.softmax(logits.double(), 1)
    conf, pred = p.max(1)
    correct = (pred == y).double()
    b = torch.clamp((conf * n_bins).long(), max=n_bins - 1)   # equal-width bins on [0, 1]
    return conf.numpy(), correct.numpy(), b.numpy()


def ece_from(conf, correct, b, n_bins=N_BINS):
    n = np.bincount(b, minlength=n_bins)
    s_conf = np.bincount(b, weights=conf, minlength=n_bins)
    s_acc = np.bincount(b, weights=correct, minlength=n_bins)
    return float(np.abs(s_acc - s_conf).sum() / len(conf))


def ece(logits, y, n_boot=2000, seed=0):
    conf, correct, b = bin_stats(logits, y)
    e = ece_from(conf, correct, b)
    rng = np.random.default_rng(seed)
    boot = [ece_from(conf[i], correct[i], b[i]) for i in rng.integers(0, len(y), size=(n_boot, len(y)))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return e, lo, hi, float(conf.mean()), float(correct.mean())


def ece_floor(logits, n_sim=500, seed=0):
    """ECE that a perfectly calibrated model with the same confidences would get on n test images (the estimator is
    biased upwards): draw 'correct' ~ Bernoulli(confidence) and average the ECE over simulations."""
    conf, _, b = bin_stats(logits, torch.zeros(len(logits), dtype=torch.long))
    rng = np.random.default_rng(seed)
    return float(np.mean([ece_from(conf, (rng.random(len(conf)) < conf).astype(float), b) for _ in range(n_sim)]))


def nll(logits, y):
    return float(F.cross_entropy(logits.double(), y))


def fit_temperature(logits_val, y_val):
    """argmin_T NLL(logits / T) on val. The NLL is convex in 1/T, so a bounded 1-D search finds the optimum."""
    lv = logits_val.double()
    r = minimize_scalar(lambda lt: float(F.cross_entropy(lv / np.exp(lt), y_val)), bounds=(np.log(0.02), np.log(50)),
                        method="bounded", options={"xatol": 1e-6})
    return float(np.exp(r.x))


# ----------------------------------------------------------------------------------------------- sources
def zero_shot(key):
    d = torch.load(CACHE / "features" / "dtd" / f"{key}.pt")
    ps = load_json(RES / "zero_shot_choice.json")[key]["prompt_set"]
    W = d["text"][ps].float()
    lg = {s: d["logit_scale"] * F.normalize(d[s]["X"].float(), dim=-1) @ W.T for s in ("val", "test")}
    return lg["val"], d["val"]["y"], [lg["test"]], d["test"]["y"], {"logit_scale": d["logit_scale"]}


def probe(key, method):
    """Refit the k=60 probe at the lam chosen on val (as 06_error_analysis.probe_head) to get its val logits."""
    df = pd.read_csv(RES / "probes.csv")
    lam = float(df[(df.model == key) & (df.k == 60) & (df.method == method)].hp.iloc[0])
    d = torch.load(CACHE / "features" / "dtd" / f"{key}.pt")
    X = {s: F.normalize(d[s]["X"].float(), dim=-1) for s in ("train", "val", "test")}
    ref = None
    if method == "prior":
        ps = load_json(RES / "zero_shot_choice.json")[key]["prompt_set"]
        ref = d["logit_scale"] * d["text"][ps].float()
    W, b = fit_logreg(X["train"], d["train"]["y"], len(d["classnames"]), lam, W_ref=ref)
    saved = torch.load(CACHE / "logits" / "dtd" / f"{key}_k60.pt")
    te = saved[method].float()
    refit = X["test"] @ W.T + b
    check = {"lam": lam, "refit_test_agreement": float((refit.argmax(1) == te.argmax(1)).float().mean()),
             "refit_test_max_abs_logit_diff": float((refit - te).abs().max())}
    assert torch.equal(saved["y"], d["test"]["y"])
    return X["val"] @ W.T + b, d["val"]["y"], [te], d["test"]["y"], check


def finetuned(model):
    tests, info = [], {}
    for seed in (0, 1, 2):
        p = RES / "finetune" / chosen_tag(model, seed) / "test_logits.pt"
        if p.exists():
            d = torch.load(p)
            tests.append(d["logits"].float())
            y_te = d["y"]
    f = OUT / "ft_logits" / f"{chosen_tag(model, 0)}.pt"
    if not f.exists():
        return None, None, tests, y_te, {"val_logits": "none (checkpoint not available locally)"}
    v = torch.load(f)
    info = {"val_logits": "recomputed from the seed-0 checkpoint (fp16 weights)",
            "ckpt_test_agreement": float((v["test_logits"].argmax(1) == tests[0].argmax(1)).float().mean()),
            "ckpt_test_acc": float((v["test_logits"].argmax(1) == y_te).float().mean()),
            "ckpt_val_acc": float((v["val_logits"].argmax(1) == v["val_y"]).float().mean())}
    return v["val_logits"].float(), v["val_y"], tests, y_te, info


# ----------------------------------------------------------------------------------------------- GPU part
@torch.no_grad()
def ft_logits():
    """Val + test logits of the fine-tuned seed-0 checkpoints that exist in cache/ckpt (same eval path as 04)."""
    import os

    from torch.utils.data import DataLoader

    from cvhw.data import HFImages, decoded_cache, get_dtd
    from cvhw.models import VLM, CLIPClassifier, eval_transform, load_backbone
    from cvhw.utils import amp_dtype, device

    dev = device()
    splits, names = get_dtd()
    c_tr = decoded_cache("dtd", "train", splits["train"][0])
    c_te = decoded_cache("dtd", "test", splits["test"][0])
    workers = int(os.environ.get("CVHW_WORKERS", 0))
    (OUT / "ft_logits").mkdir(parents=True, exist_ok=True)
    for model in FT_MODELS:
        tag = chosen_tag(model, 0)
        ck = CACHE / "ckpt" / f"{tag}.pt"
        if not ck.exists():
            print(f"{tag}: no checkpoint in cache/ckpt, skipped", flush=True)
            continue
        sd = {k: v.float() for k, v in torch.load(ck).items()}
        if model in VLMS:
            net = CLIPClassifier(VLM(model), torch.zeros(sd["head.weight"].shape))
        else:
            net = load_backbone(model, num_classes=len(names))
        net.load_state_dict(sd)
        net = net.to(dev).eval()
        tf = eval_transform(model)
        out = {}
        for split, cache in (("val", c_tr), ("test", c_te)):
            dl = DataLoader(HFImages(*splits[split], tf, cache=cache), batch_size=128, num_workers=workers)
            lg, ys = [], []
            for x, y, _ in dl:
                with torch.autocast(dev.type, dtype=amp_dtype(), enabled=dev.type == "cuda"):
                    lg.append(net(x.to(dev)).float().cpu())
                ys.append(y)
            out[f"{split}_logits"], out[f"{split}_y"] = torch.cat(lg), torch.cat(ys)
            print(f"{tag} {split}: acc {float((out[f'{split}_logits'].argmax(1) == out[f'{split}_y']).float().mean()):.4f}",
                  flush=True)
        torch.save(out, OUT / "ft_logits" / f"{tag}.pt")
        del net
        torch.cuda.empty_cache() if dev.type == "cuda" else None


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft_logits", action="store_true", help="GPU: recompute fine-tuned val logits from checkpoints")
    args = ap.parse_args()
    if args.ft_logits:
        ft_logits()
        return

    sources = [("clip_b16_openai", "zero-shot"), ("siglip_b16_webli", "zero-shot"),
               ("clip_b16_openai", "probe"), ("clip_b16_openai", "prior"),
               ("siglip_b16_webli", "probe"), ("siglip_b16_webli", "prior"),
               ("convnext_b_in22k", "probe"), ("dinov2_b14_lvd142m", "probe")]
    sources += [(m, "fine-tune") for m in FT_MODELS]
    rows, bins = [], []
    for key, method in sources:
        if method == "zero-shot":
            lv, yv, tests, yt, info = zero_shot(key)
        elif method == "fine-tune":
            lv, yv, tests, yt, info = finetuned(key)
        else:
            lv, yv, tests, yt, info = probe(key, method)
        T = fit_temperature(lv, yv) if lv is not None else float("nan")
        for seed, lt in enumerate(tests):
            r = {"model": key, "method": method, "seed": seed, "n_test": len(yt)}
            r["test_acc"] = float((lt.argmax(1) == yt).float().mean())
            r["ece"], r["ece_lo"], r["ece_hi"], r["mean_conf"], _ = ece(lt, yt)
            r["nll"] = nll(lt, yt)
            r["ece_floor"] = ece_floor(lt)
            r["T"] = T
            r["T_source"] = "" if lv is None else ("own val" if seed == 0 or method != "fine-tune" else "seed-0 val")
            if lv is not None:
                r["val_nll"], r["val_nll_ts"] = nll(lv, yv), nll(lv / T, yv)
                r["ece_ts"], r["ece_ts_lo"], r["ece_ts_hi"], r["mean_conf_ts"], _ = ece(lt / T, yt)
                r["nll_ts"] = nll(lt / T, yt)
                r["ece_floor_ts"] = ece_floor(lt / T)
                c_ts = (lt / T).softmax(1).max(1).values.numpy()
                r["share_err_conf_gt_0.9_ts"] = float((c_ts[(lt.argmax(1) != yt).numpy()] > 0.9).mean())
            conf, correct = (lt.softmax(1).max(1).values.numpy(), (lt.argmax(1) == yt).numpy())
            err = ~correct
            r["share_err_conf_gt_0.9"] = float((conf[err] > 0.9).mean())
            r["acc_at_conf_ge_0.9"] = float(correct[conf >= 0.9].mean()) if (conf >= 0.9).any() else float("nan")
            r["share_conf_ge_0.9"] = float((conf >= 0.9).mean())
            r.update({k: v for k, v in info.items() if k != "logit_scale"})
            rows.append(r)
            for scaled, lg in ((False, lt), (True, lt / T)) if lv is not None else ((False, lt),):
                c, k, b = bin_stats(lg, yt)
                for i in range(N_BINS):
                    m = b == i
                    if m.any():
                        bins.append({"model": key, "method": method, "seed": seed, "scaled": scaled, "bin": i,
                                     "n": int(m.sum()), "conf": float(c[m].mean()), "acc": float(k[m].mean())})
            print(f"{key:20s} {method:9s} s{seed}  acc {100 * r['test_acc']:5.1f}  conf {100 * r['mean_conf']:5.1f}  "
                  f"ECE {100 * r['ece']:5.1f} [{100 * r['ece_lo']:.1f}, {100 * r['ece_hi']:.1f}] (floor {100 * r['ece_floor']:.1f})  "
                  f"T {T:6.3f}  "
                  f"ECE after {100 * r.get('ece_ts', np.nan):5.1f}  NLL {r['nll']:.3f} -> {r.get('nll_ts', np.nan):.3f}",
                  flush=True)
        if info:
            print("   ", info, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "calibration.csv", index=False)
    pd.DataFrame(bins).to_csv(RES / "calibration_bins.csv", index=False)


if __name__ == "__main__":
    main()
