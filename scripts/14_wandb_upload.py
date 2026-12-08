"""Upload the already-logged runs to Weights & Biases (optional; nothing is retrained).

* one W&B run per fine-tuning run (results/dtd/finetune/<tag>/): config from args.json, per-epoch curves from
  history.jsonl, final numbers from summary.json; grouped by model and k, so seeds and learning rates overlay;
* one run per backbone for the frozen-feature experiments (E2 to E5): zero-shot, probe, probe + text prior and the
  log-prob mix, mean and std over the 5 seeds, against k (labels per class);
* one run "tables" with the result CSVs (zero-shot, probes, cost, WiSE-FT, significance) as W&B tables and the
  WiSE-FT curves against alpha;
* one run "figures" with the report figures and the error-analysis images and tables.

Run ids are derived from the run tags; runs that already exist in the project are skipped, so the script can be run
again after new runs (e.g. new fine-tuning runs) and uploads only those.
Usage:  wandb login   (once)
        python scripts/14_wandb_upload.py --project ucu-cv-dtd [--entity <team>]
        WANDB_MODE=offline python scripts/14_wandb_upload.py   # dry run, nothing leaves the machine
"""
import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd
import wandb

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "dtd"
FIGURES = {  # report/figures/<name>.png -> caption
    "e1_prompts": "E1: zero-shot accuracy by prompt set (val and test)",
    "e3_label_efficiency": "E3: probe accuracy vs labels per class, zero-shot as horizontal lines",
    "e4_prior_clip_b16_openai": "E4: zero-shot classifier as a prior for few-shot probes (CLIP B/16)",
    "e6_cost_accuracy": "E6: test accuracy vs GPU time of zero-shot, probes and fine-tuning",
    "e6_val_curves": "E6: val accuracy per epoch of the fine-tuning runs (lr chosen on val)",
    "e7_wiseft": "E7: WiSE-FT, DTD accuracy vs zero-shot accuracy on Oxford Pets",
    "per_class_gain_clip_b16_openai": "Per-class gain of the probe over zero-shot (CLIP B/16)",
    "desc_check": "E1 follow-up: training images of classes the LLM descriptions break",
    "explain_compact": "Visual explanations: attention, token Grad-CAM, occlusion, ConvNeXt Grad-CAM",
    "ea_confusion_matrix": "Confusion matrix of the best model (SigLIP probe)",
    "ea_typical_errors": "Typical errors of the best model",
    "ea_attention_maps": "SigLIP pooling attention (attention sink, E8)",
    "ea_gradcam_convnext": "Grad-CAM of the fine-tuned ConvNeXt-B",
}
EXTRA_TABLES = ["error_analysis/taxonomy_counts.csv", "error_analysis/top_confusions.csv",
                "error_analysis/per_class_acc.csv", "siglip_artifacts/masking.csv", "cost/gpu_benchmark.csv"]
TABLES = ["zero_shot.csv", "table_e1_prompts.csv", "table_e3_crossover.csv", "probes.csv", "table_e6_cost.csv",
          "table_e6_fewshot.csv", "finetune_runs.csv", "wiseft.csv", "significance.csv"]


def run_id(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "p", name)


def existing(project, entity):
    """Ids of the runs already in the project (empty when offline or the project does not exist yet)."""
    if os.environ.get("WANDB_MODE") in ("offline", "disabled", "dryrun"):
        return set()
    api = wandb.Api()
    try:
        return {r.id for r in api.runs(f"{entity or api.default_entity}/{project}")}
    except (ValueError, wandb.errors.CommError):
        return set()


def upload_finetune(project, entity, skip):
    for d in sorted(p for p in (RESULTS / "finetune").iterdir() if p.is_dir()):
        if not (d / "summary.json").exists() or run_id(d.name) in skip:
            continue
        args = json.loads((d / "args.json").read_text())
        summary = json.loads((d / "summary.json").read_text())
        chosen = json.loads((RESULTS / "finetune" / f"_chosen_lr_{args['model']}.json").read_text())["lr"]
        run = wandb.init(project=project, entity=entity, id=run_id(d.name), name=d.name, resume="allow",
                         job_type="finetune", group=f"{args['model']}_k{args['k']}",
                         tags=[args["model"], f"k{args['k']}", f"seed{args['seed']}", f"lr{args['lr']:g}"]
                         + (["lr_chosen_on_val"] if args["lr"] == chosen else []),
                         config={**args, "lr_chosen_on_val": args["lr"] == chosen}, reinit="finish_previous")
        run.define_metric("epoch")
        run.define_metric("*", step_metric="epoch")
        for line in (d / "history.jsonl").read_text().splitlines():
            run.log(json.loads(line))
        run.summary.update({k: v for k, v in summary.items() if k not in args})
        run.finish()
        print("uploaded", d.name, flush=True)


def upload_probes(project, entity, skip):
    df = pd.read_csv(RESULTS / "probes.csv")
    for model, g in df.groupby("model", sort=False):
        rid = run_id(f"frozen_{model}")
        if rid in skip:
            continue
        run = wandb.init(project=project, entity=entity, id=rid, name=f"frozen features: {model}", resume="allow",
                         job_type="probe", group="frozen features", tags=[model, "probe"],
                         config={"model": model, "seeds": int(g.seed.nunique()), "ks": sorted(g.k.unique().tolist())},
                         reinit="finish_previous")
        run.define_metric("k")
        run.define_metric("*", step_metric="k")
        zs = g[g.method == "zero-shot"]
        stats = g[g.method != "zero-shot"].groupby(["k", "method"])[["val_acc", "test_acc"]].agg(["mean", "std"])
        for k in sorted(g[g.k > 0].k.unique()):
            rec = {"k": int(k)}
            if len(zs):
                rec["zero_shot/test_acc"] = float(zs.test_acc.iloc[0])
            for m in ("probe", "prior", "mix"):
                if (k, m) in stats.index:
                    r = stats.loc[(k, m)]
                    rec.update({f"{m}/test_acc": r[("test_acc", "mean")], f"{m}/test_acc_std": r[("test_acc", "std")],
                                f"{m}/val_acc": r[("val_acc", "mean")]})
            run.log(rec)
        run.finish()
        print("uploaded frozen-feature run", model, flush=True)


def upload_figures(project, entity, skip):
    if "figures" in skip:
        return
    run = wandb.init(project=project, entity=entity, id="figures", name="figures and error analysis",
                     resume="allow", job_type="figures", reinit="finish_previous")
    for name, caption in FIGURES.items():
        f = ROOT / "report" / "figures" / f"{name}.png"
        if f.exists():
            run.log({f"figures/{name}": wandb.Image(str(f), caption=caption)})
    for name in EXTRA_TABLES:
        run.log({name.removesuffix(".csv").replace("/", "_"): wandb.Table(dataframe=pd.read_csv(RESULTS / name))})
    run.summary.update(json.loads((RESULTS / "error_overlap.json").read_text()) if (RESULTS / "error_overlap.json").exists() else {})
    run.finish()
    print("uploaded figures", flush=True)


def upload_tables(project, entity, skip):
    """The tables change when runs are added, so they are always re-logged (W&B shows the latest version); the
    WiSE-FT curve is logged only once, since logging it again would duplicate its points."""
    exists = "result_tables" in skip
    run = wandb.init(project=project, entity=entity, id="result_tables", name="result tables", resume="allow",
                     job_type="tables", reinit="finish_previous")
    for name in TABLES:
        df = pd.read_csv(RESULTS / name)
        run.log({name.removesuffix(".csv"): wandb.Table(dataframe=df)})
    if exists:
        run.finish()
        print("refreshed result tables", flush=True)
        return
    run.define_metric("wiseft/alpha")
    run.define_metric("wiseft/*", step_metric="wiseft/alpha")
    for _, r in pd.read_csv(RESULTS / "wiseft.csv").iterrows():
        run.log({"wiseft/alpha": r.alpha, "wiseft/dtd_val_acc": r.dtd_val_acc, "wiseft/dtd_test_acc": r.dtd_test_acc,
                 "wiseft/pets_zero_shot_acc": r.pets_test_zeroshot_acc})
    run.finish()
    print("uploaded result tables", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="ucu-cv-dtd")
    ap.add_argument("--entity", default=None, help="W&B team or user; default: the logged-in user's default")
    a = ap.parse_args()
    skip = existing(a.project, a.entity)
    print(f"{len(skip)} runs already in the project (skipped)", flush=True)
    upload_finetune(a.project, a.entity, skip)
    upload_probes(a.project, a.entity, skip)
    upload_tables(a.project, a.entity, skip)
    upload_figures(a.project, a.entity, skip)


if __name__ == "__main__":
    main()
