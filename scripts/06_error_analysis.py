"""Error analysis of the best model (chosen on val).

--source ft:<tag>              fine-tuned model (logits from results/dtd/finetune/<tag>/test_logits.pt)
--source probe:<model>:<meth>  linear probe on cached features (logits from cache/logits/dtd/<model>_k60.pt)
--gradcam_tag <tag>            a fine-tuned ConvNeXt run for Grad-CAM (CNN counterpart)

Writes to results/dtd/error_analysis/: confusion matrix, top confusions, typical-error grid, a random sample of
>= 50 errors as contact sheets + CSV to label, class gallery (reference for labelling), attention maps / Grad-CAM.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cvhw.data import HFImages, get_dtd, labels_of
from cvhw.models import BACKBONES, VLMS, VLM, CLIPClassifier, eval_transform, load_backbone, norm_stats
from cvhw.utils import CACHE, RESULTS, device

OUT = RESULTS / "dtd" / "error_analysis"


def load_logits(source):
    kind, *rest = source.split(":")
    if kind == "ft":
        d = torch.load(RESULTS / "dtd" / "finetune" / rest[0] / "test_logits.pt")
        return d["logits"], d["y"], d["idx"]
    model, method = rest
    d = torch.load(CACHE / "logits" / "dtd" / f"{model}_k60.pt")
    return d[method], d["y"], d["idx"]


def thumb(ax, img, title=None, color="k", size=9):
    ax.imshow(img)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(color), s.set_linewidth(2)
    if title:
        ax.set_title(title, fontsize=size, color=color)


def square(img, size=224):
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size))


def example(ds, c):
    j = np.flatnonzero(ds.labels == c)
    return square(ds.image(j[0])) if len(j) else np.ones((224, 224, 3))


def confusion(pred, y, names):
    C = len(names)
    cm = np.zeros((C, C), int)
    np.add.at(cm, (y, pred), 1)
    pd.DataFrame(cm, index=names, columns=names).to_csv(OUT / "confusion_counts.csv")
    fig, ax = plt.subplots(figsize=(13, 12))
    cmn = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(C), names, rotation=90, fontsize=7)
    ax.set_yticks(range(C), names, fontsize=7)
    ax.set_xlabel("predicted"), ax.set_ylabel("true")
    for i, j in zip(*np.nonzero(cm)):
        if i != j:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=5.5, color="crimson")
    fig.colorbar(im, ax=ax, fraction=0.03, label="fraction of true class")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    pairs = [(names[i], names[j], cm[i, j]) for i in range(C) for j in range(C) if i != j and cm[i, j] > 0]
    df = pd.DataFrame(pairs, columns=["true", "pred", "count"]).sort_values("count", ascending=False)
    df.to_csv(OUT / "top_confusions.csv", index=False)
    return cm, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--gradcam_tag", default=None)
    ap.add_argument("--n_sample", type=int, default=60)
    ap.add_argument("--attn_source", default=None, help="ViT for attention maps if --source is not one")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "source.txt").write_text(args.source + "\n")

    splits, names = get_dtd()
    test = HFImages(*splits["test"])
    train = HFImages(*splits["train"])
    logits, y, idx = load_logits(args.source)
    assert torch.equal(torch.as_tensor(idx), torch.as_tensor(test.idx)), "logits not aligned with test split"
    p = logits.float().softmax(1)
    conf, pred = p.max(1)
    y, pred = y.numpy(), pred.numpy()
    top3 = p.topk(3, dim=1).indices.numpy()
    print(f"test acc {np.mean(pred == y):.4f}, errors {np.sum(pred != y)}")

    cm, pairs = confusion(pred, y, names)
    acc_c = pd.Series(np.diag(cm) / cm.sum(1), index=names).sort_values()
    acc_c.to_csv(OUT / "per_class_acc.csv", header=["acc"])

    # --- typical errors: the most frequent confusions, with a training example of each class for comparison
    rows = []
    for t, pr, _ in pairs.head(8).itertuples(index=False):
        ti, pi = names.index(t), names.index(pr)
        e = np.flatnonzero((y == ti) & (pred == pi))
        rows.append((e[np.argmax(conf.numpy()[e])], ti, pi))
    fig, axes = plt.subplots(3, len(rows), figsize=(1.75 * len(rows), 6.0))  # columns = confusions
    for c, (i, ti, pi) in enumerate(rows):
        thumb(axes[0, c], square(test.image(i)), f"{names[ti]} → {names[pi]}\n({conf[i]:.2f})", "crimson", 8)
        thumb(axes[1, c], example(train, ti), f"train: {names[ti]}", "green", 8)
        thumb(axes[2, c], example(train, pi), f"train: {names[pi]}", "gray", 8)
    axes[0, 0].set_ylabel("test error", fontsize=9)
    axes[1, 0].set_ylabel("true class", fontsize=9)
    axes[2, 0].set_ylabel("predicted class", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "typical_errors.png", dpi=130)
    plt.close(fig)

    # --- random sample of errors for the taxonomy (labelled by hand in errors_sample.csv)
    err = np.flatnonzero(pred != y)
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(err, size=min(args.n_sample, len(err)), replace=False))
    pd.DataFrame({"sheet_pos": range(len(sample)), "test_pos": sample, "hf_idx": test.idx[sample],
                  "true": [names[y[i]] for i in sample], "pred": [names[pred[i]] for i in sample],
                  "conf": conf.numpy()[sample].round(3),
                  "top3": [", ".join(names[j] for j in top3[i]) for i in sample],
                  "category": "", "note": ""}).to_csv(OUT / "errors_sample.csv", index=False)
    per = 12
    for s in range(math.ceil(len(sample) / per)):
        chunk = sample[s * per:(s + 1) * per]
        fig, axes = plt.subplots(3, 4, figsize=(12, 10))
        for a, (j, i) in zip(axes.flat, enumerate(chunk)):
            thumb(a, square(test.image(i), 256), f"#{s * per + j}  {names[y[i]]} → {names[pred[i]]} ({conf[i]:.2f})", "crimson", 10)
        for a in axes.flat[len(chunk):]:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(OUT / f"errors_sheet_{s}.png", dpi=90)
        plt.close(fig)

    # --- class gallery (4 training images per class), reference for labelling the errors
    for g, cls in enumerate([range(0, 24), range(24, len(names))]):
        fig, axes = plt.subplots(len(cls), 4, figsize=(5, 1.3 * len(cls)))
        for r, c in enumerate(cls):
            for j, i in enumerate(np.flatnonzero(train.labels == c)[:4]):
                thumb(axes[r, j], square(train.image(i), 96))
            axes[r, 0].set_ylabel(names[c], rotation=0, ha="right", va="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(OUT / f"class_gallery_{g}.png", dpi=80)
        plt.close(fig)

    # --- visual explanations on a fixed set: 6 confident correct + 6 confident wrong
    correct = np.flatnonzero(pred == y)
    pick_c = correct[np.argsort(-conf.numpy()[correct])][::max(1, len(correct) // 60)][:6]
    wrong = err[np.argsort(-conf.numpy()[err])][:6]
    chosen = [(i, True) for i in pick_c] + [(i, False) for i in wrong]
    explain(args.attn_source or args.source, chosen, test, y, pred, conf, names)
    if args.gradcam_tag:
        gradcam(args.gradcam_tag, chosen, test, y, names)


def denorm(x, key):
    mean, std = norm_stats(key)
    x = x * torch.tensor(std)[:, None, None] + torch.tensor(mean)[:, None, None]
    return x.clamp(0, 1).permute(1, 2, 0).numpy()


def overlay_grid(maps, chosen, imgs, titles, fname, suptitle):
    n = len(chosen)
    fig, axes = plt.subplots(len(maps) + 1, n, figsize=(1.9 * n, 2.1 * (len(maps) + 1)))
    for c, ((i, ok), img) in enumerate(zip(chosen, imgs)):
        thumb(axes[0, c], img, titles[c], "green" if ok else "crimson", 7)
        for r, (mname, m) in enumerate(maps.items(), start=1):
            axes[r, c].imshow(img)
            axes[r, c].imshow(m[c], cmap="jet", alpha=0.45, extent=(0, img.shape[1], img.shape[0], 0))
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([])
            if c == 0:
                axes[r, c].set_ylabel(mname, fontsize=9)
    fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=130)
    plt.close(fig)


def probe_head(key, method, names):
    """Refit the k=60 probe of `key` at the lam chosen on val (probes.csv); return (W, b) on L2-normalised features."""
    from cvhw.probe import accuracy, fit_logreg
    from cvhw.utils import load_json

    df = pd.read_csv(RESULTS / "dtd" / "probes.csv")
    lam = float(df[(df.model == key) & (df.k == 60) & (df.method == method)].hp.iloc[0])
    d = torch.load(CACHE / "features" / "dtd" / f"{key}.pt")
    X, y = F.normalize(d["train"]["X"], dim=-1), d["train"]["y"]
    ref = None
    if method == "prior":
        ps = load_json(RESULTS / "dtd" / "zero_shot_choice.json")[key]["prompt_set"]
        ref = d["logit_scale"] * d["text"][ps]
    W, b = fit_logreg(X, y, len(names), lam, W_ref=ref)
    saved = torch.load(CACHE / "logits" / "dtd" / f"{key}_k60.pt")[method]
    refit = F.normalize(d["test"]["X"], dim=-1) @ W.T + b
    print(f"probe refit at lam={lam:g}: test acc {accuracy(refit, d['test']['y']):.4f}, "
          f"agreement with saved predictions {float((refit.argmax(1) == saved.argmax(1)).float().mean()):.4f}")
    return W, b


def vit_parts(source, names):
    """(key, vision tower, projection or None, head) of a CLIP / SigLIP classifier given as ft:<tag> or probe:<m>:<meth>.

    head maps the L2-normalised image embedding to class logits.
    """
    kind, *rest = source.split(":")
    if kind == "ft":
        from cvhw.utils import load_json

        key = load_json(RESULTS / "dtd" / "finetune" / rest[0] / "summary.json")["model"]
    else:
        key = rest[0]
    if key not in VLMS:
        return None
    vlm = VLM(key, attn_implementation="eager")
    proj = vlm.model.visual_projection if VLMS[key][0] == "clip" else None
    if kind == "ft":
        net = CLIPClassifier(vlm, torch.zeros(len(names), vlm.model.config.projection_dim))
        net.load_state_dict({k: v.float() for k, v in torch.load(CACHE / "ckpt" / f"{rest[0]}.pt").items()})
        return key, net.vision, net.proj, lambda z: net.scale * net.head(z)
    W, b = probe_head(key, rest[1], names)
    return key, vlm.model.vision_model, proj, lambda z: z @ W.T + b


def norm01(m, g):
    m = F.interpolate(m.reshape(m.shape[0], 1, g, g), size=224, mode="bilinear", align_corners=False)[:, 0]
    return ((m - m.amin((1, 2), keepdim=True)) / (m.amax((1, 2), keepdim=True) - m.amin((1, 2), keepdim=True) + 1e-8)).numpy()


@torch.no_grad()
def occlusion(vm, proj, head, xs, target, size=48, stride=16, bs=48):
    """Drop in log p(target) when a size x size patch is set to the dataset mean (0 after normalisation).

    Each pixel gets the mean drop over the patches that cover it; maps are min-max normalised per image like the others.
    """
    def logp(x):
        o = vm(pixel_values=x).pooler_output
        z = o if proj is None else proj(o)
        return head(F.normalize(z, dim=-1)).float().log_softmax(1)

    S = xs.shape[-1]
    pos = [(r, c) for r in range(0, S - size + 1, stride) for c in range(0, S - size + 1, stride)]
    base = logp(xs).gather(1, target[:, None])[:, 0]
    out = []
    for b in range(len(xs)):
        heat, cnt = torch.zeros(S, S), torch.zeros(S, S)
        for k in range(0, len(pos), bs):
            chunk = pos[k:k + bs]
            x = xs[b:b + 1].repeat(len(chunk), 1, 1, 1).clone()
            for j, (r, c) in enumerate(chunk):
                x[j, :, r:r + size, c:c + size] = 0
            drop = (base[b] - logp(x)[:, target[b]]).cpu()
            for j, (r, c) in enumerate(chunk):
                heat[r:r + size, c:c + size] += drop[j]
                cnt[r:r + size, c:c + size] += 1
        out.append(heat / cnt.clamp_min(1))
    m = torch.stack(out)
    return ((m - m.amin((1, 2), keepdim=True)) / (m.amax((1, 2), keepdim=True) - m.amin((1, 2), keepdim=True) + 1e-8)).numpy()


def explain(source, chosen, test, y, pred, conf, names):
    """Attention maps for a ViT (CLIP: CLS token; SigLIP: no CLS token, pooled by a multi-head attention probe).

    * pooling attention: CLIP = last-layer attention of CLS to the patches; SigLIP = attention of the MAP-head probe
    * attention rollout (Abnar & Zuidema 2020) through all layers, read out from CLS (CLIP) or through the MAP probe
    * token Grad-CAM for the predicted and the true class, on the input tokens of the last block (class-specific)
    * last-layer token norms, and an occlusion map for the predicted class (model-agnostic check of the above)
    """
    parts = vit_parts(source, names)
    if parts is None:
        print("source is not a ViT; skipping attention maps")
        return
    key, vm, proj, head = parts
    siglip = VLMS[key][0] == "siglip"
    dev = device()
    vm = vm.to(dev).eval()
    store = {}
    if siglip:
        def keep_map_attention(module, inputs, output):  # returns None, so the output is left unchanged
            store["map"] = output[1]                      # (B, 1, N) weights averaged over heads
        hk = vm.head.attention.register_forward_hook(keep_map_attention)
    tf = eval_transform(key)
    xs = torch.stack([tf(test.image(i)) for i, _ in chosen]).to(dev)
    out = vm(pixel_values=xs, output_attentions=True, output_hidden_states=True)
    z = out.pooler_output if proj is None else proj.to(dev)(out.pooler_output)
    logits = head(F.normalize(z, dim=-1))
    pr = logits.argmax(1).cpu().numpy()
    exp = np.array([pred[i] for i, _ in chosen])
    print(f"explain: predictions agree with the analysed logits on {np.mean(pr == exp):.2f} of the chosen images")

    att = [a.detach().float().cpu() for a in out.attentions]      # L x (B, H, N, N)
    B, _, N, _ = att[0].shape
    R = torch.eye(N).expand(B, N, N)
    for A in att:
        A = 0.5 * A.mean(1) + 0.5 * torch.eye(N)
        R = (A / A.sum(-1, keepdim=True)) @ R
    if siglip:
        hk.remove()
        a_pool = store["map"].detach().float().cpu()[:, 0]          # (B, N), all tokens are patches
        pool, roll, first = a_pool, torch.einsum("bn,bnm->bm", a_pool, R), 0
    else:
        pool, roll, first = att[-1].mean(1)[:, 0, 1:], R[:, 0, 1:], 1
    g = int(math.isqrt(N - first))
    maps = {("MAP-probe attention" if siglip else "last-layer CLS attn"): norm01(pool, g),
            "attention rollout": norm01(roll, g)}
    hs = out.hidden_states[-2]                                      # input of the last block
    for name, target in (("token Grad-CAM (pred)", torch.as_tensor(pr, device=dev)),
                         ("token Grad-CAM (true)", torch.as_tensor(y[[i for i, _ in chosen]], device=dev))):
        grad = torch.autograd.grad(logits.gather(1, target[:, None]).sum(), hs, retain_graph=True)[0]
        tok, gt = hs[:, first:], grad[:, first:]
        cam = F.relu((gt.mean(1, keepdim=True) * tok).sum(-1)).detach().float().cpu()
        maps[name] = norm01(cam, g)
    # token norms: high-norm "artifact" tokens (Darcet et al. 2024) show up as isolated hot patches
    norms = out.hidden_states[-1][:, first:].detach().float().norm(dim=-1).cpu()
    maps["last-layer token norm"] = norm01(norms, g)
    # occlusion (Zeiler & Fergus 2014): model-agnostic, does not read the model's internals
    maps["occlusion (pred)"] = occlusion(vm, proj, head, xs, torch.as_tensor(pr, device=dev))
    imgs = [denorm(x.cpu(), key) for x in xs]
    p_own = logits.detach().float().softmax(1).max(1).values.cpu()  # this model's own prediction and confidence
    ok = [(i, bool(pr[c] == y[i])) for c, (i, _) in enumerate(chosen)]
    titles = [f"{names[y[i]]}" + ("" if o else f"\n→ {names[pr[c]]}") + f" ({p_own[c]:.2f})" for c, (i, o) in enumerate(ok)]
    overlay_grid(maps, ok, imgs, titles, "attention_maps.png", f"{key} ({source}): green = correct, red = wrong")
    torch.save({"chosen": ok, "maps": maps, "token_norms": norms, "imgs": imgs, "titles": titles, "key": key},
               OUT / "attention_maps.pt")


def gradcam(tag, chosen, test, y, names):
    from cvhw.utils import load_json

    s = load_json(RESULTS / "dtd" / "finetune" / tag / "summary.json")
    key = s["model"]
    assert key in BACKBONES
    dev = device()
    net = load_backbone(key, num_classes=len(names))
    net.load_state_dict({k: v.float() for k, v in torch.load(CACHE / "ckpt" / f"{tag}.pt").items()})
    net = net.to(dev).eval()
    store = {}
    layer = net.stages[-1]
    def hook(module, inputs, output):  # must return None: a returned value would replace the layer's output
        store["act"] = output
        if output.requires_grad:      # not during the no_grad prediction pass
            output.register_hook(lambda g: store.update(grad=g))

    h = layer.register_forward_hook(hook)
    tf = eval_transform(key)
    xs = torch.stack([tf(test.image(i)) for i, _ in chosen]).to(dev)
    with torch.no_grad():
        logits = net(xs)
    pred = logits.argmax(1)
    maps = {}
    for name, target in (("Grad-CAM (predicted)", pred), ("Grad-CAM (true class)", torch.as_tensor(y[[i for i, _ in chosen]], device=dev))):
        cams = []
        for b in range(len(xs)):  # one image at a time: a batched backward pass does not fit in a small RAM
            net.zero_grad()
            net(xs[b:b + 1])[0, target[b]].backward()
            w = store["grad"].mean((2, 3), keepdim=True)
            cams.append(F.relu((w * store["act"]).sum(1, keepdim=True)).detach())
            store.clear()
        cam = F.interpolate(torch.cat(cams), size=xs.shape[-1], mode="bilinear", align_corners=False)[:, 0]
        cam = (cam - cam.amin((1, 2), keepdim=True)) / (cam.amax((1, 2), keepdim=True) - cam.amin((1, 2), keepdim=True) + 1e-8)
        maps[name] = cam.cpu().numpy()
    h.remove()
    p = logits.softmax(1).max(1).values.detach().cpu()
    pr = pred.cpu().numpy()
    imgs = [denorm(x.cpu(), key) for x in xs]
    ok = [(i, bool(pr[c] == y[i])) for c, (i, _) in enumerate(chosen)]
    titles = [f"{names[y[i]]}" + ("" if o else f"\n→ {names[pr[c]]}") + f" ({p[c]:.2f})" for c, (i, o) in enumerate(ok)]
    overlay_grid(maps, ok, imgs, titles, "gradcam_convnext.png", f"{tag}: same images as the attention maps")
    torch.save({"chosen": ok, "maps": maps, "imgs": imgs, "titles": titles, "key": key}, OUT / "gradcam_maps.pt")


if __name__ == "__main__":
    main()
