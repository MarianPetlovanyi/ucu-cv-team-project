# CV home assignment (Module 2): DTD, track (d) "Zero-shot vs trained: do you still need to train?"

**Question.** How far does a zero-shot vision-language model get on DTD (47 texture classes), what does training on
our labels buy, and at what cost?

* Report: `report/report.pdf`, built with LaTeX from `report/report.tex` (`report/report.typ` has the same text for Typst). Experiment journal (hypotheses written before running):
  `report/journal.md`, also in the report appendix.
* All numbers in the report come from the CSV/JSON files in `results/dtd/`, produced by the scripts below.

## Layout

```
src/cvhw/            library code
  data.py            DTD / Oxford-Pet loading, fixed val split, few-shot sampling, decoded-image cache
  models.py          VLMs (HF transformers: CLIP, SigLIP), timm backbones (ConvNeXt, DINOv2), CLIP classifier for fine-tuning
  prompts.py         prompt sets (E1) and class descriptions
  probe.py           L-BFGS logistic-regression probes, text-prior probe, log-prob mixing
scripts/
  01_extract_features.py   cache frozen features of 8 backbones + zero-shot text classifiers       (GPU)
  02_zero_shot.py          E1 prompts, E2 VLM choice                                               (seconds)
  03_probes.py             E3 few-shot probes, E4 zero-shot prior, E5/E10 backbones without language (minutes;
                           --models X replaces only X's rows of probes.csv)
  04_finetune.py           E6 one end-to-end fine-tuning run (CLIP B/16 or ConvNeXt-B)             (GPU, ~7-12 min on a T4)
  run_finetune_grid.py     E6 all runs: lr chosen on val at k=60 seed 0, then seeds 1-2, then CLIP k=4/16
  05_wiseft.py             E7 zero-shot transfer to Pets after fine-tuning, WiSE-FT interpolation (GPU)
  06_error_analysis.py     confusion matrix, error sheets, attention maps (ViT), Grad-CAM (ConvNeXt)
  07_figures.py            figures + tables for the report                                         (CPU)
  08_benchmark.py          pure GPU throughput / memory per model (synthetic input)                (GPU)
  09_zero_shot_analysis.py per-class effect of the class descriptions (E1 follow-up)               (CPU)
  10_probe_checks.py       probe convergence / lambda-grid robustness check                       (CPU)
  11_siglip_artifacts.py   unexpected result: masking high-norm tokens in SigLIP's pooling        (CPU ~1 h / GPU)
  12_error_taxonomy.py     labels of 60 sampled errors (first pass by an LLM: check them!) + counts
  13_significance.py       paired bootstrap CIs for the key test-set differences                  (CPU)
  14_wandb_upload.py       optional: upload the logged runs + result tables to Weights & Biases   (CPU)
  15_calibration.py        E11 calibration: ECE, reliability bins, temperature scaling on val      (CPU; --ft_logits: GPU)
colab/remote.sh      run the scripts on a Colab GPU through the `colab` CLI
splits/dtd_split.json  the fixed train/val split (indices into tanganke/dtd train)
results/dtd/         every run's output (CSV/JSON, per-epoch JSONL + TensorBoard logs for fine-tuning)
report/              report.tex -> report.pdf (report.typ: same text, Typst), journal.md (experiment journal), llm_log.md, figures/
tests/               preprocessing matches the HF processors; probe/few-shot sanity checks
```

## Data and splits

* DTD from the Hugging Face Hub, `tanganke/dtd`: train 3,760 (80/class), test 1,880 (40/class).
* We split HF-train into **train 2,820 (60/class)** and **val 940 (20/class)**, stratified, seed 0
  (`splits/dtd_split.json`). All choices (prompt set, regularisation, mixing weight, learning rate, epoch) are made on
  val. Test is used only for reported numbers.
* Few-shot sets: k ∈ {1, 2, 4, 8, 16, 32, 60} per class from the 60/class train pool, 5 seeds (seed offset 1000).
* Oxford-IIIT Pet test (`timm/oxford-iiit-pet`) is used only in E7, as an unrelated zero-shot task.

## Reproduce

Local environment (analysis, figures, report, tests; CPU is enough):

```bash
uv venv --python 3.12 .venv
# CPU-only torch (note: in uv, --extra-index-url has priority over --index-url, so pass ONLY the CPU index here)
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt pytest
.venv/bin/python -m pytest tests -q
```

GPU part (we used one Colab **T4** through the `colab` CLI, ≈ 1.8 GPU-hours of fine-tuning, ≈ 5.5 hours of VM time in total; any CUDA GPU with ≥ 12 GB works):

```bash
colab/remote.sh new T4 && colab/remote.sh sync
colab/remote.sh start feats  python scripts/01_extract_features.py      # features of all 8 models, cached (we ran DINOv2 later, see E10)
colab/remote.sh start zs     python scripts/02_zero_shot.py             # E1, E2
colab/remote.sh start probes python scripts/03_probes.py                # E3, E4, E5
colab/remote.sh start bench  python scripts/08_benchmark.py             # GPU cost per model
colab/remote.sh start ft     python scripts/run_finetune_grid.py        # E6 (lr on val, 3 seeds, few-shot runs)
colab/remote.sh start wise   python scripts/05_wiseft.py --tag clip_b16_openai_k60_s0_lr1e-05   # E7 (lr chosen on val)
colab/remote.sh log ft                                                  # progress; logs in /content/proj/logs
colab/remote.sh fetch && colab/remote.sh fetch_cache
colab/remote.sh fetch_ckpt convnext_b_in22k_k60_s0_lr0.0001                                 # for Grad-CAM, see results/dtd/finetune/_chosen_lr_*.json
colab/remote.sh stop
```

E9 (fine-tuning SigLIP B/16) ran later on a local AMD Radeon RX 7900 XTX with ROCm. A ROCm build of PyTorch goes in a
separate environment (pass only the ROCm index, as above); `--workers 0` because forked data-loader workers of a ROCm
process cost ≈ 0.75 GB RAM each and got runs OOM-killed on a 16 GB machine:

```bash
uv venv --python 3.12 .venv-rocm
uv pip install --python .venv-rocm/bin/python torch==2.15.0 torchvision --index-url https://download.pytorch.org/whl/rocm10.0
uv pip install --python .venv-rocm/bin/python -r requirements.txt
.venv-rocm/bin/python scripts/08_benchmark.py --models clip_b16_openai siglip_b16_webli --out gpu_benchmark_7900xtx.csv
CVHW_WORKERS=0 .venv-rocm/bin/python scripts/run_finetune_grid.py siglip_b16_webli        # E9: 4 lrs on val + 2 seeds, ~25 min
.venv-rocm/bin/python scripts/01_extract_features.py --models dinov2_b14_lvd142m --workers 0   # E10: DINOv2 B/14 features, ~1 min
.venv/bin/python scripts/03_probes.py --models dinov2_b14_lvd142m                              # E10: probes (CPU, 16 s), other rows kept
CVHW_WORKERS=0 .venv-rocm/bin/python scripts/15_calibration.py --ft_logits                     # E11: val logits of the kept fine-tuned checkpoints
```

(The user must be in the `render` group for `/dev/kfd`; in a session started before joining it, prefix with
`sg render -c "..."`.)

CPU part (local):

```bash
py=.venv/bin/python
$py scripts/06_error_analysis.py --source probe:siglip_b16_webli:probe --gradcam_tag convnext_b_in22k_k60_s0_lr0.0001
$py scripts/09_zero_shot_analysis.py      # per-class effect of descriptions
$py scripts/10_probe_checks.py            # probe convergence check
$py scripts/11_siglip_artifacts.py        # unexpected result (attention sink), ~1 h on CPU
$py scripts/12_error_taxonomy.py          # taxonomy counts from the labels in LABELS (run after 06: it rewrites errors_sample.csv)
$py scripts/13_significance.py            # paired bootstrap CIs
$py scripts/15_calibration.py             # E11: calibration.csv, calibration_bins.csv (after 15 --ft_logits)
$py scripts/07_figures.py                 # all figures and tables
$py scripts/14_wandb_upload.py --project ucu-cv-dtd   # optional: logged runs, tables and figures to W&B (after `wandb login`)
cd report && latexmk -pdf -jobname=report_latex report.tex && cp report_latex.pdf report.pdf   # TeX Live; needs newunicodechar, placeins
# Typst version of the same text: ../.venv/bin/python -c "import typst; typst.compile('report.typ', output='report_typst.pdf')"
```

Not in git (regenerable): `cache/` (frozen features, probe logits and fine-tuned checkpoints, ~280 MB; written by
scripts 01, 03 and 04, or fetched with `colab/remote.sh fetch_cache`) and the `*.pt` maps in
`results/dtd/error_analysis/` (written by 06). The fine-tuning runs' test logits are in git
(`results/dtd/finetune/*/test_logits.pt`), and so are the val + test logits that E11 recomputed from the two
fine-tuned checkpoints kept locally (`results/dtd/calibration/ft_logits/`), so `15_calibration.py` runs without them.

`CVHW_LIMIT=40` runs any script on a tiny subset (smoke test). The best model for the error analysis was chosen on
val (`results/dtd/probes.csv`, `results/dtd/finetune/*/summary.json`).

## Models (none from the hands-on)

| key | model | why |
|---|---|---|
| clip_b32_openai, clip_b16_openai, clip_l14_openai | OpenAI CLIP ViT-B/32, B/16, L/14 | same data, three sizes |
| clip_b32_laion2b | OpenCLIP ViT-B/32, LAION-2B | same architecture as B/32, different data |
| siglip_b16_webli | SigLIP ViT-B/16 | different loss (sigmoid) and data |
| convnext_b_in22k | ConvNeXt-B, ImageNet-22k supervised | label-supervised, no language; size of ViT-B |
| convnext_t_in1k | ConvNeXt-T, ImageNet-1k supervised | smaller, less pretraining data |
| dinov2_b14_lvd142m | DINOv2 ViT-B/14, self-supervised on LVD-142M (E10) | no labels and no language; run at 224 px like the official HF processor (timm's config says 518 px). Not the hands-on's ViT-S/14 |
