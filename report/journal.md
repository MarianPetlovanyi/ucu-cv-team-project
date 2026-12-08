# Experiment journal: DTD, track (d) "Zero-shot vs trained: do you still need to train?"

Format per entry: **hypothesis (written before running) → what we ran → result → conclusion.**
Hypotheses below were written on 2026-11-30, *before* any experiment was run. They are not edited afterwards;
results and conclusions are appended under each entry.

## Data and protocol (fixed for all experiments)

* DTD from `tanganke/dtd`: 47 texture classes, train 3,760 (80/class), test 1,880 (40/class).
* We split the HF train split into **train 2,820 (60/class)** and **val 940 (20/class)**, stratified, seed 0, saved in
  `splits/dtd_split.json`. Every choice (prompt set for later experiments, regularisation strength, mixing weight, epoch)
  is made on **val**. Test is only used for the final numbers.
* Few-shot support sets: k ∈ {1, 2, 4, 8, 16, 32, 60} images per class sampled from the 60/class train pool,
  5 seeds (k = 60 is the full pool, so there is only one set).
* Metric: top-1 accuracy (classes are balanced, so this is also mean per-class accuracy).

## Why these experiments (compute budget)

All VLM and backbone features are computed **once** (a few minutes of GPU time) and cached; every zero-shot and
linear-probe experiment (E1–E5) runs on those cached features and costs seconds. Only E6 and E7 train networks end to end,
so the GPU budget goes where the question actually needs it ("what does full training buy, and at what cost").

Models (none from the hands-on): CLIP ViT-B/32, ViT-B/16, ViT-L/14 (OpenAI, same data, three sizes),
CLIP ViT-B/32 trained on LAION-2B (same architecture, other data), SigLIP ViT-B/16 (other loss, other data),
ConvNeXt-Base (ImageNet-22k supervised) and ConvNeXt-Tiny (ImageNet-1k supervised) as "trained on labels, no language" backbones.

---

## E1. Prompts: how much of zero-shot accuracy is the wording?

**Hypothesis.** DTD class names are adjectives ("bumpy", "lined", "matted", "banded") that almost never caption a
picture on their own. So bare names will be the worst prompt; adding the word *texture* will give the largest single
jump (+5 to +10 points); averaging CLIP's 8 DTD templates adds another +1 to +2; adding a one-line visual description of
each class adds +2 to +4 more, mostly on rare words (frilly, lacelike, cobwebbed). Predicted for CLIP ViT-B/16:
name ≈ 35 %, "a photo of a {c}." ≈ 38 %, "a photo of a {c} texture." ≈ 43 %, 8-template ensemble ≈ 45 %, ensemble +
descriptions ≈ 47 %.

**Ran.** 5 prompt sets × 5 VLMs, zero-shot on val and test. The prompt set used by later experiments is picked on val.

**Result.** Test accuracy (%) [`results/dtd/zero_shot.csv`, `table_e1_prompts.csv`]:

| model | name | photo | texture | 8 templates | 8 templates + description |
|---|---|---|---|---|---|
| CLIP B/32 (OpenAI) | 40.5 | 43.4 | 42.1 | 44.3 | **52.5** |
| CLIP B/16 (OpenAI) | 44.5 | 43.1 | 43.0 | 44.8 | **54.5** |
| CLIP L/14 (OpenAI) | 50.0 | 52.8 | 52.7 | 55.5 | **59.8** |
| CLIP B/32 (LAION-2B) | 51.6 | 50.4 | 54.5 | 55.9 | **59.7** |
| SigLIP B/16 | 62.3 | 63.7 | 62.7 | 64.7 | **66.1** |

Descriptions win on val for every model, so later experiments use them. Per class (CLIP B/16,
`zs_per_class_clip_b16_openai.csv`), the +9.7 mean hides large swings: lacelike 0 → 82.5, potholed 0 → 72.5,
gauzy 5 → 75, stratified 10 → 77.5, zigzagged 7.5 → 67.5, matted 5 → 60; but braided, pleated, sprinkled −22.5 each,
fibrous −15. Some classes stay near 0 with any prompt: all 40 *dotted* test images are predicted *polka-dotted*,
36/40 *banded* → *striped*, *interlaced* → *paisley* (18–20/40), *bumpy*, *pitted*. On SigLIP descriptions *hurt*
interlaced by 60 points (72.5 → 12.5).

**Conclusion.** Mostly **wrong**. The word *texture* did not help the OpenAI models at all (B/16: 44.5 → 43.0); only LAION gained
from it (+2.9). Bare names were not the worst prompt. Descriptions helped far more than predicted (+9.7 for B/16,
+8.2 for B/32) but by fixing a handful of classes with rare names and breaking others. The gain shrinks as the model
gets stronger (SigLIP +1.4). Interpretation: the zero-shot bottleneck on DTD is the text side, i.e. mapping rare
adjectives to visual concepts, plus near-synonyms (dotted / polka-dotted, banded / striped / lined) that no prompt can
separate because the words mean nearly the same thing in captions. Caveat: descriptions are extra human (LLM)
knowledge, and the choice of describe8 was made on val, so the test numbers are fair, but the descriptions were not
tuned per model.

---

## E2. Which VLM? Size, data, loss

**Hypothesis.** Zero-shot accuracy grows with model size: OpenAI B/32 ≈ 44 %, B/16 ≈ 45 %, L/14 ≈ 55 % (the order of
magnitude in the CLIP paper). At the same architecture, LAION-2B B/32 beats OpenAI B/32 by +5 to +10 points, because web
alt-text in LAION contains many stock "pattern/texture" photos. SigLIP B/16 is at about LAION B/32 level. Even the best
zero-shot model stays ≥ 20 points below a linear probe trained on all labels.

**Ran.** Best prompt set from E1 (chosen on val) for all 5 VLMs; also time and memory per image.

**Result.** Zero-shot test accuracy with the val-chosen prompt set (describe8 for all): OpenAI B/32 52.5,
B/16 54.5, L/14 59.8, LAION-2B B/32 59.7, SigLIP B/16 **66.1**. With the plain 8 templates (the setting of the
literature): 44.3 / 44.8 / 55.5 / 55.9 / 64.7. GPU cost per image: see E6.

**Conclusion.** Partly confirmed. Size helps (B/32 → L/14: +7 to +11 depending on prompts) but B/16 ≈ B/32. Data matters as much
as size: LAION B/32 equals OpenAI L/14 (5× the compute per image) and beats OpenAI B/32 by +7 to +12. SigLIP B/16 is
the best zero-shot model by a wide margin (+6 over L/14), more than predicted. The ≥ 20-point gap to a full-label probe
holds for OpenAI CLIP (B/16: 54.5 vs 76.9) but not for SigLIP (66.1 vs 84.5, 18 points).

---

## E3. How many labels does it take to beat zero-shot?

**Hypothesis.** For CLIP B/16, a 1-shot linear probe is *below* zero-shot (one image per class cannot pin down 47
textures); 2 to 4 shots match zero-shot; with all 60 shots/class the probe reaches ≈ 75 % (the CLIP paper reports 79 % with
80/class). The crossover k* is ≈ 2 to 4 for the OpenAI models and later (k* ≈ 4 to 8) for models with a stronger zero-shot
(LAION, L/14). Seed-to-seed standard deviation is large at k ≤ 4 (≥ 2 points).

**Ran.** L2-regularised multinomial logistic regression on frozen, L2-normalised image features; regularisation chosen on
val; 7 values of k × 5 seeds × 7 backbones.

**Result.** Probe test accuracy, mean ± std over 5 seeds [`probes.csv`, `table_e3_crossover.csv`]. CLIP B/16:
k=1 36.7 ± 2.3, k=2 47.5 ± 1.7, k=4 56.6 ± 0.9, k=8 64.6, k=16 69.2, k=32 74.1, k=60 76.9 (zero-shot 54.5).
Crossover k* (first k where the mean probe beats zero-shot): 4 for all four CLIP models, 8 for SigLIP.
At k=60: B/32 76.2, B/16 76.9, L/14 81.3, LAION B/32 79.5, SigLIP 84.5. Seed std: 2.3–3.2 at k=1, 0.5–1.5 at k ≥ 4.

**Conclusion.** Confirmed in shape, off in numbers. One label per class is far worse than zero labels (−18 for B/16): a single
image per class is a much worse classifier than the class name. It takes 4 labelled images per class (188 images) to
beat zero-shot, 8 for SigLIP, whose zero-shot is better. The crossover did not move later for LAION / L-14 as predicted,
because their probes improve as much as their zero-shot. With all labels the probe roughly gains +20 to +24 points over
zero-shot for every VLM. Our k=60 numbers are ≈ 2 points below the CLIP paper's because we train on 60/class, not 80.

---

## E4. Can the zero-shot classifier be used as a prior for few-shot training?

**Hypothesis.** Using the text embeddings as a prior removes the low-shot dip of E3. Two ways: (a) mix zero-shot and
probe log-probabilities, (b) pull the probe weights towards the text classifier instead of towards zero (L2 penalty
‖W − W_text‖²). Both are ≥ max(zero-shot, plain probe) at every k, gain over the plain probe is +5 to +10 points at k = 1
and ≈ 0 at k = 60. (b) ≥ (a), because it changes the classifier per class instead of one global mixing weight.

**Ran.** Same support sets as E3, VLMs only (a supervised CNN has no text classifier). Mixing weight / penalty chosen on val.

**Result.** Test accuracy (mean over seeds), probe / mix / prior:

| | k=1 | k=4 | k=16 | k=60 |
|---|---|---|---|---|
| CLIP B/16 | 36.7 / 57.4 / 57.1 | 56.6 / 62.7 / **64.6** | 69.2 / 70.2 / **70.8** | 76.9 / 76.9 / 77.6 |
| CLIP B/32 | 34.2 / 54.4 / 53.7 | 54.2 / 60.8 / **62.1** | 66.9 / 68.2 / **69.4** | **76.2** / **76.2** / 75.2 |
| SigLIP B/16 | 45.4 / 68.4 / 68.7 | 66.0 / 73.2 / **75.2** | 77.4 / 79.0 / **79.9** | 84.5 / 84.5 / 85.1 |

Same pattern for L/14 and LAION. Check (`scripts/10_probe_checks.py`): cold-start refits with 200 vs 2000 L-BFGS
iterations give identical accuracy and weight norms, and extending the λ grid to 1e-8 changes ≤ 0.5 points, so the
numbers are the true optimum of the regularised objective, not an optimiser artefact.
But: for CLIP B/16 at k=60, λ = 3.2e-5 and λ = 1e-5 tie *exactly* on val (738/940) and give 75.7 vs 77.6 on test.
The GPU run picked one, a CPU re-run the other.

**Conclusion.** Confirmed, with a bigger effect than predicted at low k: the text prior adds **+20 to +23 points at k=1** (predicted
+5 to +10) and is ≥ zero-shot at every k (1-shot with prior > zero-shot by +2.6 for B/16). The pull-to-text prior beats
the global log-prob mix for k ≥ 2 by ≈ 1–2 points, as predicted (per-class vs one global weight); at k=1 they are equal.
At k=60 differences between the three are ≤ 1 point and **not reliable**: λ selection on a 940-image val set has ties,
and one tie flips the test number by 1.9 points. So "the prior also helps with all labels" cannot be claimed; the
hypothesis "≈ 0 gain at k=60" is consistent with the data.

---

## E5. Do you need language at all? CLIP features vs ImageNet-supervised features

**Hypothesis.** For a linear probe with all labels, ConvNeXt-B (ImageNet-22k, supervised) matches or beats CLIP B/16
(within ±2 points): supervised CNNs are known to be texture-biased (Geirhos et al., 2019) and ImageNet-22k contains many
material and texture classes. ConvNeXt-T (ImageNet-1k) is ≈ 5 points lower than ConvNeXt-B. CLIP's advantage on DTD is
that it works at k = 0, not that its features are better.

**Ran.** Same probe protocol as E3 on ConvNeXt-B/22k and ConvNeXt-T/1k features.

**Result.** Linear probe test accuracy (%), mean over seeds:

| k | 1 | 2 | 4 | 8 | 16 | 32 | 60 |
|---|---|---|---|---|---|---|---|
| ConvNeXt-B (IN-22k) | 43.7 | 54.0 | 62.5 | 70.0 | 74.3 | 77.9 | 80.6 |
| ConvNeXt-T (IN-1k) | 33.0 | 42.7 | 51.6 | 59.4 | 64.2 | 69.0 | 73.2 |
| CLIP B/16 (OpenAI) | 36.7 | 47.5 | 56.6 | 64.6 | 69.2 | 74.1 | 76.9 |
| CLIP L/14 (OpenAI) | 39.8 | 50.5 | 59.8 | 68.1 | 73.3 | 77.5 | 81.3 |
| SigLIP B/16 | 45.4 | 57.5 | 66.0 | 73.8 | 77.4 | 81.0 | 84.5 |

**Conclusion.** Confirmed, more strongly than predicted. ConvNeXt-B features beat CLIP B/16 features at **every** k (+3.7 at k=60,
+7 at k=1), and match CLIP L/14 (3.5× the inference compute). ConvNeXt-T/IN-1k is 7.4 points below ConvNeXt-B, more than
the predicted 5: pretraining data and size matter a lot for textures. For OpenAI CLIP the advantage on DTD is only the
k = 0 regime and the text prior at small k (B/16 with prior at k=1: 57.1 vs ConvNeXt-B 43.7). SigLIP is the exception:
its image features are the best at every k, so "language supervision gives worse features" is not true in general.
Caveat: the backbones differ in architecture, data size and resolution handling; this compares available checkpoints,
not supervision types in a controlled way.

*Cross-reference (added 8 Dec):* E10 adds the third corner, DINOv2 B/14 with neither labels nor language: 82.6 at k = 60,
between ConvNeXt-B and SigLIP.

---

## E6. What does end-to-end fine-tuning buy over a linear probe, and at what cost?

**Hypothesis.** Fine-tuning CLIP B/16 end to end (head initialised from the zero-shot text classifier) on all 60/class
gives +3 to +6 points over the linear probe on the same backbone (≈ 80 %); fine-tuning ConvNeXt-B gives a similar gain.
The cost is ≈ 100× more GPU time than a probe on cached features (minutes vs seconds) and ≈ 10× more GPU memory.
With few labels (k = 4) fine-tuning is no better than the probe with a text prior (86 M parameters, 188 images).

**Ran.** CLIP B/16 and ConvNeXt-B fine-tuned with the same augmentation and schedule (AdamW, cosine, epoch picked on
val); k = 60 with 3 seeds, k = 4 and k = 16 for CLIP B/16. Logged wall time, peak GPU memory, throughput.

**Result.** `results/dtd/finetune/`, `results/dtd/table_e6_cost.csv`, `results/dtd/table_e6_fewshot.csv`. Learning rate
chosen on val at k = 60, seed 0: CLIP B/16 {3e-6: 80.7, **1e-5: 82.0**, 3e-5: 75.5}; ConvNeXt-B {3e-5: 80.3,
**1e-4: 82.2**, 3e-4: 78.5} (val %). Test accuracy, mean ± std over 3 seeds:

| | probe | probe + text prior | fine-tune |
|---|---|---|---|
| CLIP B/16, k = 4 | 56.6 ± 0.9 | 64.6 ± 0.7 | 64.9 ± 0.3 |
| CLIP B/16, k = 16 | 69.2 ± 0.7 | 70.8 ± 0.7 | 73.5 ± 0.5 |
| CLIP B/16, k = 60 | 76.9 | 77.6 | 81.5 ± 0.6 |
| ConvNeXt-B, k = 60 | 80.6 | – | 81.8 ± 0.8 |

Paired bootstrap (seed 0): CLIP fine-tune vs probe +4.0 [2.2, 5.8]; ConvNeXt fine-tune vs probe +1.2 [−0.3, 2.8]
(not significant); SigLIP probe (84.5) vs fine-tuned CLIP +3.6 [2.0, 5.1], vs fine-tuned ConvNeXt +2.7 [1.0, 4.3].
Cost of one run on a T4: CLIP 446 GPU-s (probe 20 s), ConvNeXt 672 GPU-s (probe 21 s); peak memory 4.5 / 5.8 GB vs
1.3 / 1.5 GB for inference. Measured training throughput matched the synthetic benchmark (CLIP: 104 vs 106 img/s).

**Conclusion.** **Partly right.** The CLIP gain (+4.6) is inside the predicted +3 to +6, and fine-tuning gives nothing
over the text-prior probe at k = 4. Wrong for ConvNeXt-B: +1.2 and not significant; its ImageNet-22k features are
already close to what 2,820 texture images can teach. Cost: 23 to 32× the GPU time of a probe per run, ≈ 70 to 100×
with the lr search (predicted ≈ 100×); memory 3.6 to 3.9×, not 10×. Most important, neither fine-tuned model reaches
a linear probe on frozen SigLIP features: on DTD the choice of pretrained backbone matters more than end-to-end
training.

---

## E7. The hidden cost of fine-tuning: does the model forget how to do zero-shot?

**Hypothesis.** After fine-tuning on DTD, the CLIP image encoder drifts away from the text space. Zero-shot accuracy on
an unrelated dataset (Oxford-IIIT Pet, with the original text encoder) drops substantially, from ≈ 88 % to < 70 %.
Interpolating weights between the zero-shot and fine-tuned models (WiSE-FT, α = 0.5) recovers most of it (within 3 to 5
points of zero-shot) while keeping DTD accuracy within 1 to 2 points of the fine-tuned model.

**Ran.** α ∈ {0, 0.1, …, 1.0} interpolation of the image encoder and the head; DTD val/test and Pets test (zero-shot) at each α.

**Result.** `results/dtd/wiseft.csv`, fine-tuned run `clip_b16_openai_k60_s0_lr1e-05` (lr chosen on val):

| α | 0 (zero-shot) | 0.3 | 0.5 | 0.7 | 0.8 | 1 (fine-tuned) |
|---|---|---|---|---|---|---|
| DTD test | 54.4 | 69.2 | 76.9 | 81.1 | 81.4 | 81.0 |
| DTD test, original text head | 54.4 | 68.8 | 77.0 | 80.9 | 81.3 | 81.2 |
| Pets test, zero-shot | 89.1 | 88.9 | 88.4 | 87.4 | 86.9 | 85.4 |

On val, accuracy increases monotonically up to α = 1 (82.2), so val would pick the fully fine-tuned model.

**Conclusion.** **Wrong** on the size of the effect. Forgetting is small: −3.6 points on Pets (89.1 → 85.4), not a
drop below 70 %. Fine-tuning here is gentle (lr 1e-5, 1,320 steps on 2,820 images) and starts from the text classifier,
so the image encoder stays in the text space: the *original* text head classifies DTD as well as the fine-tuned head
(81.2 vs 81.0), i.e. almost all adaptation is in the image encoder and is still readable by the text encoder.
WiSE-FT behaves as predicted qualitatively: α = 0.7 keeps the full DTD gain (81.1) and halves the Pets loss (−1.6); α = 0.5
keeps Pets within 0.7 points but loses 4 points on DTD (we predicted 1–2). Caveat: Pets (animal breeds) is far from
textures, and 3.6 points on 3,669 images is still a real effect (SE ≈ 0.6); a closer task could forget more.

---

## E8 (follow-up). What does SigLIP's attention map show? (the unexpected result)

*Not pre-registered with E1 to E7: the hypothesis below was written after seeing the attention maps of the best model
(`results/dtd/error_analysis/attention_maps.png`), but before running the test.*

**Observation.** The attention of SigLIP's pooling head (one learned query attending over the 196 patch tokens) sits on
one or two patches at the image border in almost every image, regardless of the texture; the same patches have the
largest token norms.

**Hypothesis.** These are the "register" tokens of Darcet et al. (2024): a ViT reuses a few uninformative background
patches as global memory. Then they carry the image information that the pooled embedding uses: removing them from
the pooling should hurt clearly more than removing random tokens, and pooling only from them should keep much of the
accuracy (probe ≥ 4 random tokens).

**Ran.** `scripts/11_siglip_artifacts.py`: re-pool the same last-layer tokens with tokens masked out of the pooling
attention: the 1/2/4 most-attended, the 1/2/4 highest-norm, 1/2/4 random; or keep only 4 of them. Zero-shot (same text
classifier) and a probe refit on the masked features (λ on val). Attention statistics on all 1,880 test images.

**Result.** The most-attended patch is one of 2 fixed positions in 99.8 % of test images (row 9 col 13: 86 %); the token
there is nearly constant across images (mean pairwise cosine 0.985 vs 0.17 for random tokens) and takes a median 18 % of
the attention. Masking the 1/2/4 most-attended tokens: zero-shot 66.1 → 65.9/65.4/66.0, probe 84.5 → 84.5/84.6/84.4.
Pooling only from the 4 most-attended: zero-shot 2.6 %, probe 57.5 %; only 4 random tokens: 53.4 % / 71.9 %.

**Conclusion.** **Wrong.** The most-attended tokens carry (almost) no information: an attention sink, not a memory.
They add a near-constant offset to every embedding; the class evidence is spread over the other patches. The attention
map of this model is therefore not an explanation of its decisions. Token Grad-CAM turned out to be dominated by the
same high-norm tokens for confident predictions (activation × gradient), so we added occlusion maps
(`scripts/06_error_analysis.py`, `occlusion()`), which do not read the model's internals.


---

## E9 (added 2 Dec). Does fine-tuning the best backbone change the answer of E6?

*Added after E6 because E6 compares a frozen SigLIP probe with fine-tuned **other** backbones, so "the probe beats
fine-tuning" mixes two factors (backbone and training). Hypothesis written on 2 Dec, before any SigLIP fine-tuning run.*

**Hypothesis.** Fine-tuning SigLIP B/16 end to end with the CLIP B/16 recipe of E6 (head initialised from the zero-shot
text classifier, lr ∈ {3e-6, 1e-5, 3e-5} chosen on val at k = 60 seed 0, then seeds 1 and 2) reaches 86 to 87 % test,
i.e. +1.5 to +2.5 over its own linear probe (84.5): less than CLIP B/16 gained (+4.6), because the better the frozen
features, the less 2,820 images can add (ConvNeXt-B, the strongest fine-tuned backbone in E6, gained only +1.2). The
seed-0 bootstrap interval against the probe will be close to 0 (not clearly significant). The same lr as CLIP
(1e-5) will win on val. If this holds, the answer to "do you still need to train?" becomes: choosing the backbone gives
most of the gain, fine-tuning it adds a small, uncertain extra for ≈ 25× the GPU time.

**Ran.** `scripts/run_finetune_grid.py siglip_b16_webli` (same `04_finetune.py` recipe as CLIP B/16: cosine head from the
zero-shot text classifier, AdamW, wd 0.1, 15 epochs, epoch picked on val). 3e-6 won on val at the lower edge of the
planned grid, so 1e-6 was added before the seeds were run (val only). Hardware: a local AMD Radeon RX 7900 XTX (ROCm,
bf16 instead of fp16 on the T4). On this 16 GB machine two runs were OOM-killed by forked data-loader workers, so the
final runs load data in the main process (`--workers 0`); this changes speed, not results. T4 cost estimated from
`results/dtd/cost/gpu_benchmark_7900xtx.csv` (SigLIP trains at 1.04× the speed of CLIP B/16 on the same GPU).

**Result.** `results/dtd/finetune/siglip_b16_webli_*`. Val by lr (seed 0): {1e-6: 80.1, **3e-6: 85.0**, 1e-5: 84.1,
3e-5: 82.0}. Test, 3 seeds at 3e-6: 84.5, 83.5, 83.9 → **83.9 ± 0.5** (probe 84.5, probe + text prior 85.1). Paired
bootstrap, seed 0: fine-tune − probe 0.0 [−1.4, 1.4] (95 images right only for one, 95 only for the other);
fine-tune − prior −0.6 [−2.0, 0.6]; fine-tuned SigLIP − fine-tuned ConvNeXt-B +2.7 [1.1, 4.2]. Val of the three seeds
85.0 / 83.8 / 85.1 vs 83.6 for the probe. Errors: 292 (as many as the probe), 197 shared with the probe, 134 with the
same wrong label (45 expected if independent); 26 % of the errors have confidence > 0.9 (probe 0.3 %). Cost: 200 to 215 s
of training per run on the 7900 XTX (200 img/s, CPU-bound with `--workers 0`; GPU benchmark 383 img/s); ≈ 430 T4-seconds
estimated, 22× the probe (19 s); peak memory 4.6 GB.

**Conclusion.** **Wrong.** Fine-tuning the best backbone adds nothing: −0.6 on average, 0.0 [−1.4, 1.4] on seed 0, not
the +1.5 to +2.5 we predicted, and the lr is also not the CLIP one (3e-6, not 1e-5). It fits the E6 trend, more
sharply than expected: the better the frozen features, the less end-to-end training adds (CLIP B/16 +4.6, ConvNeXt-B
+1.2, SigLIP −0.6). So the answer of E6 holds on the same backbone too: on DTD a probe on the best frozen backbone is
as accurate as fine-tuning it, at 1/22 of the cost, and far less confident when wrong. A side lesson: the val accuracy
of the fine-tuned model (85.0) was the best of 60 checkpoints on 940 images and overstated it by about a point.

*Cross-reference (added 8 Dec):* E11 shows that "far less confident when wrong" is mostly one global temperature: the
probe is underconfident and the fine-tuned model overconfident, and after temperature scaling on val 10 % vs 8 % of
their errors have confidence > 0.9.

---

## E10 (added 8 Dec). Do you need labels at all? DINOv2 ViT-B/14 frozen features (completes E5)

*Added after E1 to E9. E5 compared language supervision (CLIP, SigLIP) with ImageNet-22k label supervision
(ConvNeXt-B) and found that language is not what makes the features good. DINOv2 is trained with neither language nor
labels (self-supervised, LVD-142M), so it is the third corner. The hands-on used DINOv2 ViT-S/14, which the assignment
excludes; we use ViT-B/14. Hypothesis written on 8 Dec, before extracting any DINOv2 feature.*

**Hypothesis.** A linear probe on frozen DINOv2 ViT-B/14 features (CLS token after the final norm, 224 px input, same
probe protocol as E3/E5: L-BFGS logistic regression, λ on val, 5 seeds) reaches **≈ 82 % at k = 60** (range 80.5 to
83.5): above ConvNeXt-B (80.6, ≈ +1.5, which a paired bootstrap will probably not resolve) and below SigLIP B/16
(84.5, ≈ −2.5, significant). Reason: the DINOv2 paper reports ≈ 83 % for ViT-B/14 on DTD with 80 training images per
class; with 60 per class and only the CLS token we expect ≈ 1 point less. At **k = 1 it reaches ≈ 46 %** (range 43 to 49),
about SigLIP's 45.4 and above ConvNeXt-B (43.7), because self-supervised features are trained to cluster visually
similar images and a 1-shot probe is close to a nearest-prototype classifier. Its advantage over ConvNeXt-B is largest at
small k. If this holds, the answer to "what makes frozen features good on textures" is the scale and diversity of the
pretraining images, not the kind of supervision (labels, captions or none).

*Input size.* timm's default config for `vit_base_patch14_dinov2.lvd142m` is 518 px (the resolution of DINOv2's short
final training phase; its position embeddings are stored at 37 × 37). We use 224 px (resize 256, centre crop 224,
bicubic, ImageNet mean/std), which is the preprocessing of the official Hugging Face processor of `facebook/dinov2-base`
and matches the input size of the other models; position embeddings are interpolated to 16 × 16 once at load time.

**Ran.** `scripts/01_extract_features.py --models dinov2_b14_lvd142m` (timm `vit_base_patch14_dinov2.lvd142m`, 86 M
parameters, on the local 7900 XTX, ≈ 25 s for the 5,640 images), then `scripts/03_probes.py --models dinov2_b14_lvd142m`
(CPU, 16 s; the other models' rows of `probes.csv` are kept byte for byte) and the paired bootstrap of
`scripts/13_significance.py`.

**Result.** Probe test accuracy (%), mean ± std over 5 seeds [`probes.csv`]:

| k | 1 | 2 | 4 | 8 | 16 | 32 | 60 |
|---|---|---|---|---|---|---|---|
| DINOv2 B/14 (no labels, no language) | 46.6 ± 3.8 | 57.9 ± 0.9 | 65.2 ± 1.4 | 72.6 ± 1.1 | 75.6 ± 0.8 | 79.2 ± 0.7 | **82.6** |
| ConvNeXt-B (IN-22k labels) | 43.7 ± 3.1 | 54.0 ± 1.2 | 62.5 ± 0.6 | 70.0 ± 0.5 | 74.3 ± 0.5 | 77.9 ± 0.6 | 80.6 |
| SigLIP B/16 (captions) | 45.4 ± 2.7 | 57.5 ± 0.9 | 66.0 ± 0.8 | 73.8 ± 0.4 | 77.4 ± 1.1 | 81.0 ± 0.5 | 84.5 |

Val at k = 60: 82.4 (λ = 3.2e-6), below the SigLIP probe's 83.6, so the SigLIP probe stays the best model on val and
the error analysis is unchanged. Paired bootstrap at k = 60 (test): DINOv2 − ConvNeXt-B **+2.0 [0.4, 3.7]**,
DINOv2 − SigLIP **−1.9 [−3.5, −0.3]**, DINOv2 − CLIP B/16 +5.7 [3.9, 7.6]. Gap to ConvNeXt-B by k: +2.9, +3.9, +2.7,
+2.6 for k ≤ 8; +1.3, +1.3, +2.0 for k ≥ 16.

*Found while writing the result:* the DINOv2 paper (Oquab et al., TMLR 2024) reports 83.3 % for ViT-B/14 on DTD (Table 8,
the number our hypothesis quoted), and its Table 15 shows that the LVD-142M pretraining set was assembled by retrieving
≈ 1 M web images close to the images of **DTD train split 1** (near-duplicates of benchmark test images were removed).
So DINOv2 never saw a DTD label, but its pretraining data was deliberately enriched with DTD-like images. (The
hypothesis also assumed that the paper's probe trains on 80 images per class; we did not check this.)

**Conclusion.** **Confirmed** in the numbers: 82.6 at k = 60 (predicted 80.5 to 83.5) and 46.6 at k = 1 (predicted 43 to
49), between ConvNeXt-B and SigLIP at k = 60, the best of all backbones at k ≤ 2 (with SigLIP within seed noise). One
detail was wrong: the +2.0 over ConvNeXt-B *is* resolved by the bootstrap, barely. The advantage over ConvNeXt-B is
somewhat larger at small k (≈ +3 for k ≤ 8 vs ≈ +1.5 for k ≥ 16), as predicted. With all three corners measured, the
kind of supervision does not order the backbones on textures: captions give both the worst and the best features (OpenAI
CLIP B/16 76.9, SigLIP 84.5), labels 80.6, no supervision 82.6. What the better backbones share is more and better
curated pretraining images (WebLI, LVD-142M, ImageNet-22k vs OpenAI's 400 M pairs), and in DINOv2's case the curation
targeted DTD itself; this is a comparison of checkpoints, not of supervision types.

---

## E11 (added 8 Dec). Does training make the model overconfident? Calibration

*Added after E1 to E10. E9's error analysis showed that 26 % of the fine-tuned SigLIP's errors (51 % of the fine-tuned
ConvNeXt-B's) have confidence > 0.9, against 0.3 % for its probe; this entry measures it on all predictions. Hypothesis
written on 8 Dec, before computing any calibration number (we knew only the error-confidence shares above).*

**Hypothesis.** Calibration = confidence (max softmax probability) matches accuracy; measured on test with the expected
calibration error (ECE, 15 equal-width confidence bins, in points of %) and reliability diagrams.
* *Zero-shot* models (CLIP B/16, SigLIP B/16; softmax of the model's own logit scale × cosine) are overconfident,
  ECE 5 to 15: their logit scale was learned for image-text retrieval over a whole batch, not for 47 adjectives.
* *Linear probes* at k = 60 (plain and with the text prior) are well calibrated, ECE ≤ 5, if anything underconfident:
  λ is chosen for val accuracy, which favours strong L2 and therefore small logits.
* *Fine-tuned* models (CLIP B/16, ConvNeXt-B, SigLIP B/16, 15 epochs of cross-entropy until train accuracy is near
  100 %, no label smoothing) are overconfident with ECE 2 to 3× the probe's on the same backbone: ≈ 10 for ConvNeXt-B,
  ≈ 5 to 8 for SigLIP and CLIP B/16.
* *Temperature scaling* (one temperature T per model, logits / T, fitted on val by NLL) removes most of it: ECE ≤ 3 for
  every model after scaling, T > 1 (≈ 1.5 to 2.5) for the fine-tuned models, T < 1 for the probes. Accuracy does not
  change (argmax is unchanged). If this holds, "fine-tuned models are confident when wrong" is mostly one global scale
  of the logits, which a val set fixes for free, not a different ranking of the classes.

**Ran.** `scripts/15_calibration.py` (CPU, seconds). Test logits: zero-shot from the cached features × the model's
logit scale (CLIP 100, SigLIP 117); k = 60 probes from `cache/logits`; fine-tuned runs from
`results/dtd/finetune/*/test_logits.pt` (3 seeds each). Val logits for fitting T: zero-shot exactly; probes by refitting
at the λ chosen on val (test predictions agree with the cached ones on ≥ 99.95 % of images); fine-tuned models from the
seed-0 checkpoints that exist locally (ConvNeXt-B, SigLIP; `--ft_logits`, 1 min on the 7900 XTX). The checkpoints are
stored in fp16: the recomputed test predictions agree with the saved ones on 99.9 % (ConvNeXt-B) and 99.7 % (SigLIP) of
the images, and SigLIP's val accuracy comes out 84.5 instead of the logged 85.0. Seeds 1 and 2 have no checkpoint and
reuse seed 0's T; the fine-tuned CLIP B/16 checkpoint stayed on Colab, so it has no T. ECE has a 95 % bootstrap
interval over test images and a *floor*: the ECE a perfectly calibrated model with the same confidences would get on
1,880 images (simulated), 1.2 to 2.8 points here.

**Result.** [`results/dtd/calibration.csv`, `calibration_bins.csv`, `report/figures/e11_reliability.png`]. Test, k = 60
(fine-tuned: mean over 3 seeds); gap = mean confidence − accuracy (> 0 overconfident):

| model | acc | mean conf | gap | ECE | T (val) | ECE after T |
|---|---|---|---|---|---|---|
| CLIP B/16 zero-shot | 54.5 | 62.1 | +7.6 | 7.7 | 1.20 | 3.2 |
| SigLIP zero-shot | 66.1 | 77.4 | +11.4 | 11.4 | 1.47 | 4.6 |
| CLIP B/16 probe | 76.9 | 61.7 | **−15.2** | 15.2 | 0.64 | 2.8 |
| CLIP B/16 probe + text prior | 77.6 | 78.0 | +0.4 | 3.4 | 0.99 | 3.4 |
| SigLIP probe | 84.5 | 70.3 | **−14.1** | 14.2 | 0.67 | 2.9 |
| SigLIP probe + text prior | 85.1 | 88.5 | +3.4 | 3.9 | 1.28 | 2.1 |
| ConvNeXt-B probe | 80.6 | 86.6 | +6.0 | 6.4 | 1.22 | 3.9 |
| DINOv2 B/14 probe (E10) | 82.6 | 84.7 | +2.1 | 3.6 | 1.10 | 2.5 |
| CLIP B/16 fine-tuned | 81.5 | 93.9 | **+12.4** | 12.4 ± 0.7 | – | – |
| ConvNeXt-B fine-tuned | 81.8 | 93.0 | **+11.2** | 11.5 ± 0.7 | 1.44 | 5.2 ± 0.5 |
| SigLIP fine-tuned | 83.9 | 91.2 | **+7.3** | 7.3 ± 0.6 | 1.61 | 2.3 ± 0.6 |

Share of errors with confidence > 0.9, before → after T: SigLIP probe 0.3 → 9.6 %, SigLIP fine-tuned 23.6 → 7.9 %
(mean of seeds), ConvNeXt-B fine-tuned 48.2 → 24.1 %, ConvNeXt-B probe 22.7 → 13.4 %. Test NLL after T: SigLIP probe 0.52,
prior 0.49, fine-tuned 0.54 (before: 0.64, 0.50, 0.63).

**Conclusion.** **Half wrong.** Right: zero-shot models are overconfident (ECE 7.7 and 11.4, inside 5 to 15),
fine-tuning makes models overconfident (ECE 7 to 13: ConvNeXt-B 11.5, predicted ≈ 10; SigLIP 7.3 and CLIP B/16 12.4,
predicted 5 to 8), T > 1 for both fine-tuned models that have a val set, and temperature scaling removes most of the miscalibration (ECE 2 to 5
after it; ≈ 2 is the floor). Wrong: the plain probes of the VLMs are *not* well calibrated, they are as far off as the
fine-tuned models in the other direction (ECE 15.2 and 14.2, underconfident; T = 0.64 and 0.67). λ is chosen for val
*accuracy* (ties go to the stronger penalty, `cvhw/probe.py`), and on unit-norm features the chosen L2 strength (3e-5)
keeps the logits small. The probes that are close
to calibrated are those with a weak penalty (DINOv2 3e-6, ConvNeXt-B 1e-6: here mildly overconfident) or with the text
prior, which pulls W towards s·W_text and so inherits CLIP's logit scale of 100. Not every residue is one scale: the
fine-tuned ConvNeXt-B keeps ECE ≈ 5 after T (floor 1.9) and still puts 24 % of its errors above 0.9. For SigLIP, the
striking contrast of E9 (26 % of the fine-tuned model's errors above 0.9 confidence vs 0.3 % for the probe) is almost
entirely the global scale: after T it is 8 % vs 10 %. So "fine-tuned models are confident when wrong" is true but
should be read together with "the probe is underconfident when right"; a val set fixes both with one number, and
temperature scaling changes no prediction.
