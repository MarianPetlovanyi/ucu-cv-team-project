"""Figures and tables for the report, from results/dtd (runs locally, CPU only).

Colour follows the entity: every model keeps the same colour in every figure (fixed categorical order).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from cvhw.models import PRETTY, VLMS
from cvhw.prompts import PROMPT_SETS
from cvhw.utils import RESULTS, ROOT

RES = RESULTS / "dtd"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLOR = dict(zip(["clip_b32_openai", "clip_b16_openai", "clip_l14_openai", "clip_b32_laion2b",
                        "siglip_b16_webli", "convnext_b_in22k", "convnext_t_in1k", "dinov2_b14_lvd142m"], SLOTS))
METHOD_COLOR = {"probe": SLOTS[0], "prior": SLOTS[1], "mix": SLOTS[2], "fine-tune": SLOTS[6]}
GRAY, TEXT, TEXT2 = "#8a8a8a", "#191919", "#666666"
KS = [1, 2, 4, 8, 16, 32, 60]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 5, "savefig.bbox": "tight",
    "figure.dpi": 150,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def pct(x):
    return 100 * x


def e1_prompts():
    df = pd.read_csv(RES / "zero_shot.csv")
    tab = df.pivot(index="model", columns="prompt_set", values="test_acc")[PROMPT_SETS].loc[list(VLMS)]
    val = df.pivot(index="model", columns="prompt_set", values="val_acc")[PROMPT_SETS].loc[list(VLMS)]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    x = np.arange(len(PROMPT_SETS))
    for key in VLMS:
        ax.plot(x, pct(tab.loc[key]), marker="o", color=MODEL_COLOR[key], label=PRETTY[key])
    ax.set_xticks(x, ['"{c}"', '"a photo\nof a {c}."', '"a photo\nof a {c}\ntexture."', "8 CLIP\ntemplates",
                      "8 templates\n+ descr."], fontsize=8)
    ax.set_ylabel("zero-shot test accuracy (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.25), fontsize=7.5, ncol=2)
    save(fig, "e1_prompts")
    out = (pct(tab).round(1).astype(str) + " (" + pct(val).round(1).astype(str) + ")")
    out.index = [PRETTY[k] for k in out.index]
    out.to_csv(RES / "table_e1_prompts.csv")
    return tab


def e3_curves():
    df = pd.read_csv(RES / "probes.csv")
    zs = df[df.method == "zero-shot"].set_index("model")["test_acc"]
    g = df[df.method == "probe"].groupby(["model", "k"]).test_acc.agg(["mean", "std", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for key, c in MODEL_COLOR.items():
        s = g[g.model == key]
        if s.empty:
            continue
        ax.errorbar(s.k, pct(s["mean"]), yerr=pct(s["std"].fillna(0)), color=c, marker="o", capsize=2,
                    label=PRETTY[key], elinewidth=1)
        if key in zs:
            ax.axhline(pct(zs[key]), color=c, ls=":", lw=1.4)
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.set_xlabel("labelled images per class (k)")
    ax.set_ylabel("test accuracy (%)")
    ax.legend(loc="lower right", fontsize=7)
    save(fig, "e3_label_efficiency")

    # crossover: smallest k where the mean probe beats zero-shot
    rows = []
    for key in VLMS:
        s = g[g.model == key].set_index("k")["mean"]
        beat = [k for k in KS if k in s and s[k] > zs.get(key, np.inf)]
        rows.append({"model": PRETTY[key], "zero-shot": round(pct(zs[key]), 1), "k*": beat[0] if beat else None,
                     **{f"k={k}": round(pct(s[k]), 1) for k in KS if k in s}})
    pd.DataFrame(rows).to_csv(RES / "table_e3_crossover.csv", index=False)


def e4_prior(key="clip_b16_openai"):
    df = pd.read_csv(RES / "probes.csv")
    df = df[df.model == key]
    zs = float(df[df.method == "zero-shot"].test_acc.iloc[0])
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for m, lab in (("probe", "linear probe"), ("mix", "probe ⊕ zero-shot (log-prob mix)"),
                   ("prior", "probe pulled to text classifier")):
        s = df[df.method == m].groupby("k").test_acc.agg(["mean", "std"])
        ax.errorbar(s.index, pct(s["mean"]), yerr=pct(s["std"].fillna(0)), marker="o", capsize=2,
                    color=METHOD_COLOR[m], label=lab, elinewidth=1)
    ax.axhline(pct(zs), color=GRAY, ls=":", lw=1.4, label="zero-shot")
    ft = finetune_table()
    if ft is not None:
        f = ft[(ft.model == key) & (ft.lr_chosen)].groupby("k").test_acc.agg(["mean", "std"])
        if len(f):
            ax.errorbar(f.index, pct(f["mean"]), yerr=pct(f["std"].fillna(0)), marker="D", ls="--", capsize=2,
                        color=METHOD_COLOR["fine-tune"], label="full fine-tune", elinewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.set_xlabel("labelled images per class (k)")
    ax.set_ylabel("test accuracy (%)")
    ax.legend(loc="lower right", fontsize=7)
    save(fig, f"e4_prior_{key}")


def finetune_table():
    runs = sorted((RES / "finetune").glob("*/summary.json"))
    if not runs:
        return None
    df = pd.DataFrame([json.load(open(r)) for r in runs])
    df = df[~df.tag.str.startswith("smoke")]
    # lr chosen on val at k=60 seed 0, per model
    chosen = {}
    for m, s in df[(df.k == 60) & (df.seed == 0)].groupby("model"):
        chosen[m] = s.sort_values("val_acc", ascending=False).iloc[0].lr
    df["lr_chosen"] = [chosen.get(m) == lr for m, lr in zip(df.model, df.lr)]
    df.to_csv(RES / "finetune_runs.csv", index=False)
    return df


def e6_cost():
    """Accuracy vs GPU cost with all labels, and the cost table.

    GPU time is computed from the synthetic benchmark (08_benchmark.py, pure GPU throughput on the T4, fp16), so it
    does not depend on the 2-vCPU VM's JPEG decoding:
      zero-shot  = embed the 1,880 test images
      probe      = embed train + val + test once (5,640 images) + fit the probe (measured)
      fine-tune  = epochs x train images at training throughput + val evaluations + test embedding
    Measured wall time of the fine-tuning runs on the VM (data loading included) is kept as a separate column.
    """
    probes = pd.read_csv(RES / "probes.csv")
    bench = pd.read_csv(RES / "cost" / "gpu_benchmark.csv").set_index("model")
    # E9 (SigLIP fine-tuning) ran on an AMD 7900 XTX, and SigLIP's training step was not benchmarked on the T4:
    # estimate its T4 training throughput as T4(CLIP B/16) x [7900 XTX: SigLIP / CLIP B/16] (same ViT-B/16 size)
    xtx_f = RES / "cost" / "gpu_benchmark_7900xtx.csv"
    estimated = set()
    if xtx_f.exists():
        xtx = pd.read_csv(xtx_f).set_index("model")
        ref = "clip_b16_openai"
        for key in bench.index:
            if pd.isna(bench.loc[key, "train_img_per_s"]) and key in xtx.index and ref in xtx.index:
                bench.loc[key, "train_img_per_s"] = (float(bench.loc[ref, "train_img_per_s"])
                                                     * xtx.loc[key, "train_img_per_s"] / xtx.loc[ref, "train_img_per_s"])
                estimated.add(key)
    params = {p.stem.replace("inference_", ""): json.load(open(p))["image_encoder_params_m"]
              for p in (RES / "cost").glob("inference_*.json")}
    ft = finetune_table()
    n_tr, n_va, n_te = 2820, 940, 1880
    rows = []
    for key in bench.index:
        inf = bench.loc[key, "infer_img_per_s"]
        z = probes[(probes.model == key) & (probes.method == "zero-shot")]
        if len(z):
            rows.append({"model": key, "method": "zero-shot", "labels": 0, "test_acc": z.test_acc.iloc[0],
                         "gpu_s": n_te / inf, "peak_mem_gb": bench.loc[key, "infer_peak_mem_gb"],
                         "trained_params_m": 0.0, "params_m": params.get(key)})
        for m in ("probe", "prior"):
            p = probes[(probes.model == key) & (probes.method == m) & (probes.k == 60)]
            if len(p):
                rows.append({"model": key, "method": m, "labels": n_tr, "test_acc": p.test_acc.iloc[0],
                             "gpu_s": (n_tr + n_va + n_te) / inf + p.fit_s.iloc[0], "fit_s": p.fit_s.iloc[0],
                             "peak_mem_gb": bench.loc[key, "infer_peak_mem_gb"],
                             "params_m": params.get(key)})
    if ft is not None:
        for key, s in ft[(ft.k == 60) & ft.lr_chosen].groupby("model"):
            b = bench.loc[key]
            ep = s.epochs.iloc[0]
            gpu = ep * n_tr / float(b.train_img_per_s) + ep * n_va / b.infer_img_per_s + n_te / b.infer_img_per_s
            rows.append({"model": key, "method": "fine-tune", "labels": n_tr, "test_acc": s.test_acc.mean(),
                         "test_std": s.test_acc.std(), "n_seeds": len(s), "gpu_s": gpu,
                         "wall_train_s": s.train_time_s.mean(), "peak_mem_gb": s.peak_mem_gb.mean(),
                         "trained_params_m": s.trainable_params_m.iloc[0], "params_m": params.get(key),
                         "gpu": s.gpu.iloc[0], "gpu_s_estimated": key in estimated})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "table_e6_cost.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    marker = {"zero-shot": "o", "probe": "s", "prior": "^", "fine-tune": "D"}
    for _, r in df.iterrows():
        ax.scatter(r.gpu_s, pct(r.test_acc), color=MODEL_COLOR[r.model], marker=marker[r.method], s=46,
                   edgecolor="white", linewidth=1.2, zorder=3)
    for m, mk in marker.items():
        ax.scatter([], [], marker=mk, color=GRAY, label=m)
    for key, c in MODEL_COLOR.items():
        if key in set(df.model):
            ax.plot([], [], color=c, lw=6, label=PRETTY[key])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    lo, hi = ax.get_xlim()
    ax.set_xticks([t for t in (1, 3, 10, 30, 100, 300, 1000, 3000) if lo <= t <= hi])
    ax.set_xlabel("GPU seconds on a T4 to get the test predictions (training included)")
    ax.set_ylabel("test accuracy (%)")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "e6_cost_accuracy")
    return df


def e6_curves():
    runs = sorted((RES / "finetune").glob("*/history.jsonl"))
    ft = finetune_table()
    if ft is None:
        return
    keep = ft[(ft.k == 60)]
    keys = [k for k in ("clip_b16_openai", "convnext_b_in22k", "siglip_b16_webli") if k in set(keep.model)]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 2.7), sharey=True)
    for ax, key in zip(axes, keys):
        others = []                                   # labels of the non-chosen lrs, placed below without overlap
        for _, r in keep[keep.model == key].iterrows():
            h = pd.read_json(RES / "finetune" / r.tag / "history.jsonl", lines=True)
            hv = h.dropna(subset=["val_acc"])
            style = "-" if r.lr_chosen else ":"
            extra_seed = r.seed != 0                  # seeds 1-2 of the chosen lr: thin, unlabelled
            ax.plot(hv.epoch, pct(hv.val_acc), style, lw=0.8 if extra_seed else (1.6 if r.lr_chosen else 1.2),
                    color=MODEL_COLOR[key], alpha=0.5 if extra_seed else (1 if r.lr_chosen else 0.8))
            if extra_seed:
                continue
            if r.lr_chosen:
                ax.annotate(f"lr {r.lr:g} (chosen; thin: seeds 1, 2)", (hv.epoch.iloc[-1], pct(hv.val_acc.iloc[-1])),
                            fontsize=6.5, color=TEXT2, xytext=(-2, 5), textcoords="offset points", va="center", ha="right")
            else:
                others.append((pct(hv.val_acc.iloc[-1]), f"lr {r.lr:g}", hv.epoch.iloc[-1]))
        y_prev = None
        for y, label, x in sorted(others, reverse=True):
            y = y - 2.0 if y_prev is None else min(y - 2.0, y_prev - 4.5)
            ax.text(x - 0.15, y, label, fontsize=6.5, color=TEXT2, va="center", ha="right")
            y_prev = y
        ax.set_title(PRETTY[key], loc="left")
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("val accuracy (%)")
    save(fig, "e6_val_curves")


def e7_wiseft():
    p = RES / "wiseft.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    ax = axes[0]
    ax.plot(df.alpha, pct(df.dtd_test_acc), marker="o", color=MODEL_COLOR["clip_b16_openai"], label="DTD test (fine-tuned head)")
    ax.plot(df.alpha, pct(df.dtd_test_texthead_acc), marker="o", ls="--", color=SLOTS[2], label="DTD test (text head)")
    ax.plot(df.alpha, pct(df.pets_test_zeroshot_acc), marker="s", color=SLOTS[6], label="Pets test (zero-shot)")
    ax.set_xlabel("α  (0 = zero-shot CLIP, 1 = fine-tuned)")
    ax.set_ylabel("accuracy (%)")
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    ax.plot(pct(df.dtd_test_acc), pct(df.pets_test_zeroshot_acc), marker="o", color=SLOTS[6])
    for _, r in df.iterrows():
        if r.alpha in (0, 0.3, 0.5, 0.7, 1.0):
            ax.annotate(f"α={r.alpha:g}", (pct(r.dtd_test_acc), pct(r.pets_test_zeroshot_acc)), fontsize=7,
                        xytext=(4, 2), textcoords="offset points", color=TEXT2)
    ax.set_xlabel("DTD test accuracy (%)")
    ax.set_ylabel("Pets zero-shot accuracy (%)")
    fig.tight_layout()
    save(fig, "e7_wiseft")


def per_class_gain(key="clip_b16_openai"):
    """Which classes does training help most? zero-shot vs k=60 probe per class (needs cached logits)."""
    import torch

    from cvhw.utils import CACHE

    f = CACHE / "logits" / "dtd" / f"{key}_k60.pt"
    zsf = RES / "zero_shot_per_class_test.csv"
    if not f.exists() or not zsf.exists():
        return
    d = torch.load(f)
    zs = pd.read_csv(zsf, index_col=0)[key]
    y = d["y"].numpy()
    pr = d["probe"].argmax(1).numpy()
    probe = pd.Series([np.mean(pr[y == i] == i) for i in range(len(zs))], index=zs.index)
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 100], [0, 100], color="#cccccc", lw=1)
    ax.scatter(pct(zs), pct(probe), s=22, color=MODEL_COLOR[key], edgecolor="white", linewidth=0.8, zorder=3)
    gain = (probe - zs).sort_values()
    for c in list(gain.index[-6:]) + list(gain.index[:3]):
        ax.annotate(c, (pct(zs[c]), pct(probe[c])), fontsize=6.5, xytext=(3, -3), textcoords="offset points", color=TEXT2)
    ax.set_xlabel("zero-shot per-class accuracy (%)")
    ax.set_ylabel("linear probe (k=60) per-class accuracy (%)")
    ax.set_title(PRETTY[key], loc="left")
    save(fig, f"per_class_gain_{key}")
    pd.DataFrame({"zero_shot": zs, "probe_k60": probe, "gain": probe - zs}).sort_values("gain").to_csv(
        RES / f"per_class_gain_{key}.csv")


def explain_figure(cols=(1, 2, 4, 6, 9, 11)):
    """Compact visual-explanation figure for the report (maps computed by 06_error_analysis.py).

    Columns: a few of the 6 correct + 6 wrong images explained there. Rows: the image, the SigLIP pooling (MAP-probe)
    attention, SigLIP token Grad-CAM and occlusion map for the predicted class, and Grad-CAM of the
    fine-tuned ConvNeXt-B for its own predicted class (overlaid on its own, centre-cropped input).
    """
    import torch

    ea = RES / "error_analysis"
    a = torch.load(ea / "attention_maps.pt", weights_only=False)
    g = torch.load(ea / "gradcam_maps.pt", weights_only=False) if (ea / "gradcam_maps.pt").exists() else None
    rows = [("MAP-probe attention", a, "MAP-probe attention"),
            ("token Grad-CAM\n(predicted)", a, "token Grad-CAM (pred)"),
            ("occlusion\n(predicted)", a, "occlusion (pred)")]
    if g is not None:
        rows.append(("ConvNeXt-B (FT)\nGrad-CAM (predicted)", g, "Grad-CAM (predicted)"))
    fig, axes = plt.subplots(len(rows) + 1, len(cols), figsize=(1.12 * len(cols), 1.17 * (len(rows) + 1)))
    for c, j in enumerate(cols):
        i, ok = a["chosen"][j]
        ax = axes[0, c]
        ax.imshow(a["imgs"][j])
        ax.set_title(a["titles"][j], fontsize=6.3, color="#008a17" if ok else "#c0392b")
        for r, (lab, src, key) in enumerate(rows, start=1):
            ax = axes[r, c]
            img = src["imgs"][j]
            ax.imshow(img)
            ax.imshow(src["maps"][key][j], cmap="jet", alpha=0.45, extent=(0, img.shape[1], img.shape[0], 0))
            if src is g:
                gi, gok = g["chosen"][j]
                for sp in ax.spines.values():
                    sp.set_visible(True), sp.set_edgecolor("#008a17" if gok else "#c0392b"), sp.set_linewidth(1.5)
            if c == 0:
                ax.set_ylabel(lab, fontsize=6.5)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    axes[0, 0].set_ylabel("SigLIP B/16\nprobe input", fontsize=6.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.12)
    save(fig, "explain_compact")


def copy_error_figures():
    """The error-analysis figures (06_error_analysis.py) are used as-is in the report: copy them next to the others."""
    import shutil

    for name in ("typical_errors", "confusion_matrix", "attention_maps", "gradcam_convnext"):
        src = RES / "error_analysis" / f"{name}.png"
        if src.exists():
            shutil.copy(src, FIG / f"ea_{name}.png")


def e6_fewshot_table(key="clip_b16_openai"):
    """CLIP B/16: probe vs text-prior probe vs full fine-tuning at the k where all three were run (mean ± std, seeds)."""
    ft = finetune_table()
    if ft is None:
        return
    pr = pd.read_csv(RES / "probes.csv")
    f = ft[(ft.model == key) & ft.lr_chosen]
    rows = []
    for k in sorted(f.k.unique()):
        r = {"k": k}
        for m in ("probe", "prior"):
            v = pr[(pr.model == key) & (pr.method == m) & (pr.k == k)].test_acc
            r[m] = f"{pct(v.mean()):.1f} ± {pct(v.std()):.1f}" if len(v) > 1 else f"{pct(v.mean()):.1f}"
        v = f[f.k == k].test_acc
        r["fine-tune"] = f"{pct(v.mean()):.1f} ± {pct(v.std()):.1f}" if len(v) > 1 else f"{pct(v.mean()):.1f}"
        r["ft_seeds"] = len(v)
        r["ft_epochs"] = int(f[f.k == k].epochs.iloc[0])
        r["ft_wall_s"] = round(f[f.k == k].train_time_s.mean())
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "table_e6_fewshot.csv", index=False)
    print(df.to_string(index=False))


def e11_reliability(key="siglip_b16_webli"):
    """E11: reliability diagrams (15 equal-width bins, test) of one backbone's zero-shot, probe, prior probe and
    fine-tuned model (seed 0), before and after temperature scaling (T fitted on val). From 15_calibration.py."""
    bins = pd.read_csv(RES / "calibration_bins.csv")
    cal = pd.read_csv(RES / "calibration.csv").set_index(["model", "method", "seed"])
    methods = [("zero-shot", GRAY, "zero-shot"), ("probe", METHOD_COLOR["probe"], "linear probe"),
               ("prior", METHOD_COLOR["prior"], "probe + text prior"), ("fine-tune", METHOD_COLOR["fine-tune"], "fine-tuned")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.75), sharey=True)
    for ax, scaled in zip(axes, (False, True)):
        ax.plot([0, 100], [0, 100], color="#cccccc", lw=1)
        for m, c, lab in methods:
            b = bins[(bins.model == key) & (bins.method == m) & (bins.seed == 0) & (bins.scaled == scaled) & (bins.n >= 10)]
            r = cal.loc[(key, m, 0)]
            e = r.ece_ts if scaled else r.ece
            ax.plot(pct(b.conf), pct(b.acc), marker="o", ms=3.5, lw=1.5, color=c,
                    label=f"{lab}: {pct(e):.1f}" + ("" if scaled else f", T={r['T']:.2f}"))
        ax.set_xlim(0, 100), ax.set_ylim(0, 100)
        ax.set_xlabel("confidence (%)")
        ax.set_title("after temperature scaling (T on val)" if scaled else f"{PRETTY[key]}, as trained", loc="left",
                     fontsize=9)
        ax.legend(fontsize=6.3, loc="lower right", title="ECE (%)" + ("" if scaled else ", T fitted on val"),
                  title_fontsize=6.3, handlelength=1.2, borderaxespad=0.2)
    axes[0].set_ylabel("test accuracy in bin (%)")
    fig.tight_layout()
    save(fig, "e11_reliability")


if __name__ == "__main__":
    for fn in (e1_prompts, e3_curves, e4_prior, e6_cost, e6_curves, e7_wiseft, per_class_gain,
               explain_figure, copy_error_figures, e6_fewshot_table, e11_reliability):
        try:
            fn()
            print("ok", fn.__name__)
        except (FileNotFoundError, KeyError) as e:
            print("skip", fn.__name__, e)
