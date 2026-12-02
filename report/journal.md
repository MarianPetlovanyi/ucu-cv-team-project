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
| Pets test, zero-shot | 89.1 | 88.9 | 88.4 | 87.4 | 86.9 | 85.5 |

On val, accuracy increases monotonically up to α = 1 (82.2), so val would pick the fully fine-tuned model.

**Conclusion.** **Wrong** on the size of the effect. Forgetting is small: −3.6 points on Pets (89.1 → 85.5), not a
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

