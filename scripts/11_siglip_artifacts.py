"""Unexpected result follow-up: SigLIP's pooling attention sits on a few high-norm "artifact" tokens.

SigLIP has no CLS token; the image embedding is a multi-head attention pooling (MAP) of the last-layer tokens with
one learned probe query. The attention maps (06_error_analysis.py) put almost all of the probe's attention on 1-2
patches, often background / image-border patches, which are also the tokens with the largest norm.
Hypothesis (Darcet et al., 2024, "Vision Transformers Need Registers"): these tokens hold global image information,
so the attention map shows where information is *stored*, not where the texture is.

Test: re-pool the same last-layer tokens with some tokens masked out of the MAP attention:
  top-n by norm vs n random tokens (n = 1, 2, 4), and "keep only" the top-4 / 4 random tokens.
For every variant: zero-shot accuracy (unchanged text classifier) and a linear probe refit on the variant's features
(lam chosen on val). Also statistics of the attention itself on all test images.
CPU is enough (~5k images, one forward pass each).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cvhw.data import HFImages, get_dtd
from cvhw.models import VLM, eval_transform
from cvhw.probe import accuracy, select_and_fit
from cvhw.utils import CACHE, RESULTS, device, load_json, save_json

KEY = "siglip_b16_webli"
VARIANTS = ["none", "att1", "att2", "att4", "top1", "top2", "top4", "rand1", "rand2", "rand4",
            "only_att4", "only_top4", "only_rand4"]


def masks(norms, attn, gen):
    """key_padding_mask (True = token ignored) for every variant.

    att<n>: the n tokens with the highest MAP-probe attention (unmasked pooling); top<n>: highest pre-LayerNorm norm;
    rand<n>: random tokens; only_*: keep just those 4 tokens.
    """
    B, N = norms.shape
    order = norms.argsort(1, descending=True)
    aorder = attn.argsort(1, descending=True)
    rand = torch.rand(B, N, generator=gen).argsort(1)
    out = {}
    for n in (1, 2, 4):
        for name, idx in ((f"att{n}", aorder[:, :n]), (f"top{n}", order[:, :n]), (f"rand{n}", rand[:, :n])):
            m = torch.zeros(B, N, dtype=torch.bool)
            m.scatter_(1, idx, True)
            out[name] = m
    for name, idx in (("only_att4", aorder[:, :4]), ("only_top4", order[:, :4]), ("only_rand4", rand[:, :4])):
        m = torch.ones(B, N, dtype=torch.bool)
        m.scatter_(1, idx, False)
        out[name] = m
    return out


def map_pool(head, H, mask):
    probe = head.probe.repeat(H.shape[0], 1, 1)
    a, w = head.attention(probe, H, H, key_padding_mask=mask, need_weights=True)
    a = a + head.mlp(head.layernorm(a))
    return a[:, 0], w[:, 0]


@torch.no_grad()
def extract(vm, ds, gen, workers=8):
    feats = {v: [] for v in VARIANTS}
    stats, h_att, h_rand = [], [], []
    for x, y, _ in DataLoader(ds, batch_size=64, num_workers=workers):
        out = vm(pixel_values=x.to(vm.device if hasattr(vm, "device") else "cpu"), output_hidden_states=True)
        H = out.last_hidden_state                               # post-LayerNorm tokens, what the MAP head sees
        norms = out.hidden_states[-1].norm(dim=-1).float().cpu()  # pre-LayerNorm token norms
        z0, w0 = map_pool(vm.head, H, None)
        assert torch.allclose(z0, out.pooler_output, atol=1e-4)
        w0 = w0.float().cpu()
        # the token the probe attends to most vs a random token: how much do they vary across images?
        ar = torch.arange(len(y))
        h_att.append(H[ar, w0.argmax(1).to(H.device)].float().cpu())
        h_rand.append(H[ar, torch.randint(0, H.shape[1], (len(y),), generator=gen).to(H.device)].float().cpu())
        for v, m in {"none": None, **masks(norms, w0, gen)}.items():
            z, w = (z0, w0) if m is None else map_pool(vm.head, H, m.to(H.device))
            if v == "none":
                w = w.float().cpu()
                top = norms.argsort(1, descending=True)
                stats.append(pd.DataFrame({
                    "y": y.numpy(),
                    "attn_argmax": w.argmax(1).numpy(), "norm_argmax": top[:, 0].numpy(),
                    "attn_top1_mass": w.max(1).values.numpy(),
                    "attn_mass_on_top1_norm": w.gather(1, top[:, :1]).sum(1).numpy(),
                    "attn_mass_on_top4_norm": w.gather(1, top[:, :4]).sum(1).numpy(),
                    "attn_entropy_bits": (-(w.clamp_min(1e-12).log2() * w).sum(1)).numpy(),
                    "norm_ratio_top1_median": (norms.max(1).values / norms.median(1).values).numpy(),
                }))
            feats[v].append(z.float().cpu())
    return ({v: torch.cat(f) for v, f in feats.items()}, pd.concat(stats, ignore_index=True),
            {"h_att": torch.cat(h_att), "h_rand": torch.cat(h_rand)})


def main():
    dev = device()
    vlm = VLM(KEY)
    vm = vlm.model.vision_model.to(dev).eval()
    splits, names = get_dtd()
    tf = eval_transform(KEY)
    gen = torch.Generator().manual_seed(0)
    F_, Y, S, Hs = {}, {}, {}, {}
    for s in ("train", "val", "test"):
        ds = HFImages(*splits[s], transform=tf)
        F_[s], S[s], Hs[s] = extract(vm, ds, gen)
        Y[s] = torch.as_tensor(ds.labels)
        print(s, len(ds), flush=True)
    cached = torch.load(CACHE / "features" / "dtd" / f"{KEY}.pt")
    if len(F_["test"]["none"]) == len(cached["test"]["X"]):  # cached features were extracted on GPU (bf16)
        diff = (F_["test"]["none"] - cached["test"]["X"].float()).norm(dim=-1) / cached["test"]["X"].float().norm(dim=-1)
        print(f"relative difference to the cached features (test): median {diff.median():.4f}, max {diff.max():.4f}")

    ps = load_json(RESULTS / "dtd" / "zero_shot_choice.json")[KEY]["prompt_set"]
    Wt = cached["text"][ps].float()
    rows = []
    for v in VARIANTS:
        X = {s: F.normalize(F_[s][v], dim=-1) for s in F_}
        zs = accuracy(X["test"] @ Wt.T, Y["test"])
        r = select_and_fit(X["train"], Y["train"], X["val"], Y["val"], len(names))
        pr = accuracy(X["test"] @ r["W"].T + r["b"], Y["test"])
        cos = float(F.cosine_similarity(F_["test"][v], F_["test"]["none"]).mean())
        rows.append({"variant": v, "zero_shot_test": zs, "probe_val": r["val_acc"], "probe_test": pr,
                     "probe_lam": r["lam"], "cos_to_unmasked": cos})
        print(rows[-1], flush=True)
    out = RESULTS / "dtd" / "siglip_artifacts"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "masking.csv", index=False)
    st = S["test"]
    st.to_csv(out / "attention_stats_test.csv", index=False)
    g = 14
    pos = st.attn_argmax.value_counts()
    summary = {
        "n_test": len(st),
        "attn_argmax_is_max_norm_token": float((st.attn_argmax == st.norm_argmax).mean()),
        "median_attn_top1_mass": float(st.attn_top1_mass.median()),
        "median_attn_mass_on_top4_norm_tokens": float(st.attn_mass_on_top4_norm.median()),
        "median_attn_entropy_bits": float(st.attn_entropy_bits.median()),
        "uniform_entropy_bits": float(np.log2(g * g)),
        "attn_argmax_on_border": float(st.attn_argmax.map(lambda i: i // g in (0, g - 1) or i % g in (0, g - 1)).mean()),
        "border_fraction_of_tokens": float((4 * g - 4) / g ** 2),
        "most_common_argmax_positions": {f"r{i // g}c{i % g}": int(n) for i, n in pos.head(5).items()},
        "median_norm_ratio_top1_vs_median": float(st.norm_ratio_top1_median.median()),
    }
    for name in ("h_att", "h_rand"):  # mean pairwise cosine across test images
        h = F.normalize(Hs["test"][name], dim=-1)
        c = h @ h.T
        summary[f"mean_pairwise_cos_{name}"] = float((c.sum() - c.diag().sum()) / (len(h) * (len(h) - 1)))
    save_json(summary, out / "summary.json")
    print(summary)


if __name__ == "__main__":
    main()
