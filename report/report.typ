#import "@preview/cmarker:0.1.6"

#set document(title: "Zero-shot vision-language models vs trained classifiers on DTD", author: ("Marian Petlovanyi", "Margareta Kepler"))
#set page(paper: "a4", margin: (x: 1.75cm, top: 1.5cm, bottom: 1.6cm), numbering: "1")
#set text(font: "New Computer Modern", size: 9.8pt, lang: "en")
#set par(justify: true, leading: 0.52em, spacing: 0.75em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(size: 11.5pt)
#show heading.where(level: 2): set text(size: 10pt)
#show heading: set block(above: 0.95em, below: 0.55em)
#show figure.caption: set text(size: 8.6pt)
#set figure(gap: 0.45em)
#show figure: set block(above: 0.7em, below: 0.7em)
#set table(inset: (x: 4pt, y: 2.6pt), stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none })
#show table: set text(size: 8.4pt)
#let fig(path, w: 100%) = image("figures/" + path, width: w)

#align(center)[
  #text(size: 15pt, weight: "bold")[Zero-shot vision-language models vs trained classifiers on DTD]
  #v(0.1em)
  #text(size: 10.5pt)[Marian Petlovanyi, Margareta Kepler]
  #v(0.2em)
  #text(size: 9.5pt)[Computer Vision, Module 2 home assignment · track (d) · dataset: Describable Textures (DTD), 47 classes \
  Code: #link("https://github.com/MarianPetlovanyi/ucu-cv-team-project")[`github.com/MarianPetlovanyi/ucu-cv-team-project`]]
]

#align(center, text(weight: "bold")[Abstract])
#v(-0.4em)
  On textures the best zero-shot model (SigLIP B/16) reaches 66 % with no labels; OpenAI CLIP
  B/16 only 55 %. Training on labels helps a lot: +18 to +24 points with all 60 labels per class, and a linear probe on
  frozen features gives almost all of this gain with seconds of compute (SigLIP: 84.5 %). Four labelled images per class
  are enough to beat zero-shot, and one is enough if the probe is regularised towards the zero-shot text classifier
  (+20 points at 1 shot). End-to-end fine-tuning adds +4.6 points to CLIP B/16 at 25× the GPU time
  of a probe, but only +1.2 (not significant) to ConvNeXt-B, nothing at 4 shots, and nothing to the best backbone:
  fine-tuned SigLIP reaches 83.9 ± 0.5 %, its frozen probe 84.5 %. The error analysis shows the remaining errors are
  mostly about the label set itself (near-synonym classes, images with two textures), and that the attention map
  of the best model points to a fixed, uninformative "sink" patch, so it does not explain the decisions.

= Introduction

DTD is a hard test for zero-shot classification: the 47 class names are adjectives (_banded, matted, pitted,
interlaced_) that rarely appear in photo captions, many are near-synonyms (_dotted / polka-dotted_, _banded / lined /
striped_), and texture images usually contain no object. Track (d) asks how accurate a zero-shot vision-language model is, how much training on our labels improves it, and at what cost. We split the question into seven experiments, each with a
hypothesis written before running it (Appendix A has the full journal with predicted numbers), and four
follow-ups: E8 (@tab-sink) explains the unexpected result of the error analysis, E9 fine-tunes the best backbone (E6 compares different backbones), E10 adds a backbone trained without labels or language, E11 measures
calibration:

#table(
  columns: (auto, 1.45fr, 1fr),
  align: (left, left, left),
  [*Exp.*], [*Hypothesis (short)*], [*Outcome*],
  [E1 prompts], [The word _texture_ gives the biggest jump; class descriptions add +2 to +4 points.], [wrong: _texture_ ±0; descriptions +8 to +10],
  [E2 zero-shot models], [Bigger is better; LAION-2B > OpenAI data; even the best stays ≥ 20 points below a full probe.], [mostly: data ≥ size],
  [E3 label efficiency], [1-shot probe < zero-shot; crossover at 2 to 4 shots; later for stronger zero-shot models.], [yes: k\* = 4 (8 for SigLIP)],
  [E4 text prior], [Using the text classifier as a prior removes the low-shot dip: +5 to +10 at 1 shot, ≈ 0 at 60.], [yes, 2× bigger: +20],
  [E5 no language], [ConvNeXt-B (ImageNet-22k) features ≈ CLIP B/16 features (± 2).], [stronger: better at every k],
  [E6 fine-tuning], [+3 to +6 over the probe at 100× the cost; no gain at 4 shots.], [mostly: CLIP +4.6, ConvNeXt +1.2 (n.s.); ×25 GPU (×75 with lr search)],
  [E7 forgetting], [Fine-tuning drops zero-shot on Pets from ≈ 88 % to < 70 %; WiSE-FT (α = 0.5) recovers it.], [wrong: Pets −3.6 only; α = 0.7 keeps DTD],
  [E9 fine-tune SigLIP], [Fine-tuning the best backbone adds +1.5 to +2.5 over its probe, less than for CLIP.], [wrong: −0.6 (n.s.)],
  [E10 no labels], [Self-supervised DINOv2 B/14 features: ≈ 82 % at 60 shots (between ConvNeXt-B and SigLIP), ≈ 46 % at 1 shot.], [yes: 82.6 / 46.6],
  [E11 calibration], [Fine-tuned models are overconfident, probes calibrated; one temperature (val) removes most of it.], [half: plain probes _under_\-confident],
)

= Method

*Data and splits.* `tanganke/dtd` (split 1): 80 train and 40 test images per class. We split the training set
into train 60/class (2,820) and val 20/class (940), stratified, fixed seed (`splits/dtd_split.json`). Every choice
(prompt set, regularisation, mixing weight, learning rate, epoch) is made on val; test is used once per configuration. Few-shot support sets: k ∈ {1, 2, 4, 8, 16, 32, 60} per class, 5 seeds (k = 60 is the full pool).
Classes are balanced, so accuracy is also mean per-class accuracy; with 1,880 test images one standard error is
≈ 0.9 points at 80 %.

*Models* (none from the hands-on). Three OpenAI CLIP ViTs of growing size (B/32, B/16, L/14) to isolate _size_;
CLIP B/32 trained on LAION-2B to isolate _data_ at fixed architecture; SigLIP B/16 (WebLI, sigmoid loss) as the
strongest public base-size VLM; ConvNeXt-B (ImageNet-22k) and ConvNeXt-T (ImageNet-1k) as label-supervised
backbones without language (as CNNs, they also allow standard Grad-CAM); DINOv2 ViT-B/14 (self-supervised,
LVD-142M, 224 px; E10) as a backbone with neither labels nor language.

*Methods.* _Zero-shot_: cosine similarity to the mean embedding of each class's prompts (5 prompt sets, E1).
_Linear probe_: multinomial logistic regression on frozen L2-normalised features, full-batch L-BFGS, L2 strength
λ chosen on val (13 values, 1e-6 to 1). _Text prior_ (E4): (a) mix the log-probabilities of probe and zero-shot with a
weight β chosen on val; (b) penalise ‖W − s·W#sub[text]‖² instead of ‖W‖², i.e. regularise _towards_ the zero-shot
classifier. _Fine-tuning_ (E6): all weights, AdamW, warm-up + cosine, random-resized-crop and flips, fp16, 15 epochs at
k = 60, learning rate from 3 values and epoch picked on val; CLIP and SigLIP start from a cosine head initialised with the text
classifier (so epoch 0 _is_ zero-shot), ConvNeXt from a new head. _WiSE-FT_ (E7): θ(α) = (1 − α) θ#sub[zero-shot] +
α θ#sub[fine-tuned]. Every run is logged (CSV/JSONL, TensorBoard for fine-tuning).

*Compute budget and why these experiments.* All images are embedded once per model (≈ 5k images, seconds to a
minute on a T4) and E1 to E5 run on cached features in seconds each, which makes 5 seeds × 7 shot counts × 7 models
affordable. GPU-hours are used only for the experiments that need them (E6, E7): ≈ 1.8 T4-hours for 16 fine-tuning runs, ≈ 5.5 hours of
Colab T4 time in total (feature extraction, benchmark and WiSE-FT included). E9 to E11 ran later on a local AMD 7900 XTX
(bf16; E9: 6 runs, ≈ 21 min); E9’s T4 cost is estimated with a benchmark of both models on that GPU.

= Results

== How accurate is zero-shot? (E1, E2)

#grid(columns: (1.05fr, 0.95fr), gutter: 10pt,
  figure(fig("e1_prompts.png"), caption: [Zero-shot test accuracy by prompt set. Class names alone are not the worst prompt, the word _texture_ does not help OpenAI CLIP, and one-line class descriptions help most.]),
  [
    *Prompts matter more than model size.* Adding a one-line visual description to CLIP's 8 DTD templates gives
    +9.7 points for B/16 (we predicted +2 to +4) and makes B/16 as good as L/14 with plain templates. The gain is
    not uniform: per class it ranges from +82 (_lacelike_ 0 → 82 %) to −22 (_braided_, _pleated_, _sprinkled_),
    and it shrinks as the model gets stronger (SigLIP +1.4). The word _texture_, which we expected to give the biggest gain,
    does not help OpenAI CLIP (44.5 → 43.0). Some classes stay near 0 % with any prompt because their names are
    near-synonyms: all 40 _dotted_ test images are predicted as _polka-dotted_, 36/40 _banded_ as _striped_.

    *Data matters as much as size.* Zero-shot (best prompts): B/32 52.5, B/16 54.5, L/14 59.8, LAION B/32 59.7,
    SigLIP B/16 66.1. LAION's B/32 equals OpenAI's L/14 at a quarter of the compute; SigLIP is 6 points higher.
  ],
)

== How much do labels help? (E3, E4, E5)

#grid(columns: (1fr, 1fr), gutter: 8pt,
  figure(fig("e3_label_efficiency.png"), caption: [Linear probe vs labelled images per class (mean ± std, 5 seeds);
  dotted lines: zero-shot of the VLM of the same colour.]),
  figure(fig("e4_prior_clip_b16_openai.png"), caption: [CLIP B/16: the zero-shot classifier as a prior removes the
  few-shot dip; at 60 shots all three are within noise.]),
)

*One label is worse than none.* A 1-shot probe is 18 to 21 points _below_ zero-shot for every VLM. Four images per
class (188 in total) are needed to beat CLIP's zero-shot, eight for SigLIP's. Seed standard deviation is 2 to 3 points
at k = 1 and < 1.5 from k = 4. With all labels the probe adds +18 to +24 points over zero-shot for every VLM
(SigLIP 84.5 %, L/14 81.3 %, B/16 76.9 %).

*The text classifier is a useful prior.* Regularising the probe towards the zero-shot weights (E4) gives +20 to +23
points at k = 1 over a plain probe, and is better than zero-shot already at k = 1 (B/16: 57.1 vs 54.5 at 1 shot;
SigLIP: 68.7 vs 66.1). The per-class prior beats a global log-probability mix by 1 to 2 points for k ≥ 2. At k = 60 the
three variants are within 1 point, and this is noise: for B/16, two values of λ tie exactly on val (738/940) and differ
by 1.9 points on test. We checked that the probes are converged (refits with 10× more L-BFGS iterations and a wider λ
grid change < 0.5 points, `scripts/10_probe_checks.py`).

*Language is not what makes the features good.* The ImageNet-22k ConvNeXt-B (no language) beats CLIP B/16 features at
every k (80.6 vs 76.9 at k = 60, +7 at k = 1) and equals CLIP L/14; ImageNet-1k ConvNeXt-T is 7 points lower. For OpenAI
CLIP the advantage on DTD is only zero-shot and the text prior at small k. SigLIP is the exception: its features are
the best at every k.

*Labels are not needed either (E10).* Self-supervised DINOv2 B/14 features (no labels, no text) give 82.6 % at k = 60, as
predicted between ConvNeXt-B (+2.0 [0.4, 3.7]) and SigLIP (−1.9 [−3.5, −0.3]), and 46.6 % at k = 1, the same as SigLIP
(45.4). Captions give both the worst and the best features (CLIP B/16, SigLIP), so the type of supervision does not determine the ranking. Caveat: DINOv2’s pretraining set was built by retrieving ≈ 1 M web images similar to DTD's own
training split (Oquab et al., Table 15): no DTD labels, but DTD-like data.

== What does end-to-end training add, and at what cost? (E6, E7)

*Fine-tuning helps CLIP, barely helps ConvNeXt, and stays below a better frozen backbone (E6).* With all
labels, fine-tuning CLIP B/16 end to end (lr chosen on val from 3 values, @fig-curves) reaches 81.5 ± 0.6 % (3 seeds),
+4.6 over its linear probe (paired bootstrap, seed 0: +4.0 [2.2, 5.8]). ConvNeXt-B gains only +1.2 (80.6 → 81.8 ± 0.8; seed 0:
+1.2 [−0.3, 2.8], not significant), so the two fine-tuned models end at the same accuracy, and both stay ≈ 3 points
below a linear probe on frozen SigLIP features (84.5; seed 0: −3.6 [−5.1, −2.0] for CLIP, −2.7 [−4.3, −1.0] for ConvNeXt). The gain also depends on the number of labels (@tab-e6): at 4 shots
fine-tuning only equals the probe with the text prior, at 16 shots it adds 2.7 points.

*Fine-tuning the best backbone adds nothing (E9).* With the same recipe (lr from {1e-6, 3e-6, 1e-5, 3e-5}, 3e-6 chosen
on val), SigLIP B/16 reaches 83.9 ± 0.5 %, the same as its probe (seed 0: 0.0 [−1.4, 1.4]) and below the probe with
the text prior (85.1). We predicted +1.5 to +2.5. The better the frozen features, the less end-to-end training adds:
+4.6 for CLIP B/16 (probe 76.9), +1.2 for ConvNeXt-B (80.6), −0.6 for SigLIP (84.5). It only _looks_ better on val
(85.0 vs 83.6), and that value is the best of 60 checkpoints (4 lrs × 15 epochs) on 940 images.

#figure(table(
  columns: (auto, auto, auto, auto, auto),
  align: (left, right, right, right, right),
  [*test %*], [*probe*], [*probe + text prior*], [*fine-tune*], [*GPU-s, fine-tune / probe*],
  [CLIP B/16, k = 4], [56.6 ± 0.9], [64.6 ± 0.7], [64.9 ± 0.3], [150 / 9],
  [CLIP B/16, k = 16], [69.2 ± 0.7], [70.8 ± 0.7], [*73.5 ± 0.5*], [260 / 11],
  [CLIP B/16, k = 60], [76.9], [77.6], [*81.5 ± 0.6*], [446 / 20],
  [ConvNeXt-B (IN-22k), k = 60], [80.6], [–], [81.8 ± 0.8], [672 / 21],
  [SigLIP B/16, k = 60 (E9)], [*84.5*], [*85.1*], [83.9 ± 0.5], [430\* / 19],
), caption: [E6 and E9: what end-to-end training adds (mean ± std over seeds: 5 for probes at k < 60, 3 for
fine-tuning; k = 60 probes use all labels and have no sampling noise). GPU time on a T4 for one run, lr search not
included; \* estimated (E9 ran on an AMD 7900 XTX).])
<tab-e6>

*Cost.* One fine-tuning run takes 450 (CLIP) to 670 (ConvNeXt) T4 GPU-seconds, 23 to 32× the probe, whose ≈ 20 s
are almost all spent embedding the images once (@fig-cost). Choosing the learning rate needs 3 such runs, while the
probe's λ search runs on cached features in 2 to 3 s; with it fine-tuning is ≈ 70 to 100× more expensive, as predicted.
Peak GPU memory is 3.6 to 3.9× that of inference (4.5 / 5.8 GB vs 1.3 / 1.5 GB), not the 10× we predicted (fp16,
batch 32, base-size models).

#figure(fig("e6_cost_accuracy.png", w: 62%), caption: [Test accuracy with all labels against T4 GPU time to get the
test predictions (embedding + probe fit, or one fine-tuning run; log scale; SigLIP fine-tuning estimated). The best
point is a probe, not a fine-tuned model.]) <fig-cost>

*Forgetting is small, and weight averaging removes most of it (E7).* Fine-tuning CLIP B/16 on DTD lowers its zero-shot
accuracy on Oxford-IIIT Pets (37 breeds, 3,669 test images) from 89.1 % to 85.4 %, far less than the drop below 70 % we
predicted. Averaging the weights of the zero-shot and fine-tuned encoders (WiSE-FT, @fig-wise in Appendix C) with α = 0.7 keeps the
full DTD gain (81.1 vs 81.0) and halves the Pets loss (87.4); α = 0.5 keeps Pets within 0.7 points but loses 4 points on DTD (we predicted 1 to 2). The fine-tuned image encoder also stays compatible with the text encoder: with the
_original_ text classifier as head it is as accurate on DTD as with its own trained head (81.2 vs 81.0). Our interpretation:
with a small learning rate (10#super[-5]), 1,320 steps and a head initialised from the text classifier, fine-tuning
moves the encoder only a little, mostly along directions that matter for textures.


= Error analysis of the best model

Among E1 to E7 and E10 the best model on val is the SigLIP B/16 linear probe with all labels (val 83.6 %; next: SigLIP
with the text prior 82.9, CLIP L/14 probe 82.8, DINOv2 probe 82.4, fine-tuned ConvNeXt-B 82.2 and CLIP B/16 82.0). Test accuracy 84.5 %, 292
errors, top-3 accuracy 96.2 %. E9’s fine-tuned SigLIP (run later) is higher on val (85.0, best of 60 checkpoints) but not
on test (83.9); we keep the probe and compare the two below.

*Confusions.* The errors are concentrated: 10 class pairs out of 1,081 account for 28 % of them, and the top ones are
near-synonyms: _banded / lined_ 16, _dotted / polka-dotted_ 12, _blotchy / stained_ 8, _smeared / stained_ 8,
_braided / woven_ 7, _spiralled / swirly_ 7, _grid / meshed_ 7 (full matrix in Appendix C). The worst classes are
_blotchy_ (52.5 %), _stained_ (57.5 %), _pitted_ (62.5 %) and _lined_ (65 %). @fig-typical shows the most frequent
confusions next to a training image of each class: for _dotted / polka-dotted_ the two training sets disagree on
what the words mean (big regular dots appear in both), so the confusion happens in both directions.

#figure(fig("ea_typical_errors.png"), caption: [The 8 most frequent confusions
(top: the most confident test error of that pair; middle: a training image of the true class; bottom: of the predicted
class).]) <fig-typical>

*Error taxonomy.* We sampled 60 of the 292 errors at random (seed 0) and assigned each to one kind, applying the rules
in this order (definitions in `scripts/12_error_taxonomy.py`, contact sheets in `results/dtd/error_analysis/`):

#table(
  columns: (auto, 1fr, auto, auto, auto),
  align: (left, left, right, right, right),
  [*Kind*], [*Rule / typical case*], [*n*], [*median conf.*], [*true in top-3*],
  [look-alike classes], [class definitions overlap and differ by degree (stripe width, dot size): _lined → banded_], [27], [0.46], [70 %],
  [multi-texture], [the image shows both textures, the label names one: knitted sweater with flecks], [14], [0.41], [79 %],
  [object / scene], [texture on an object or in a scene: striped bug, mine shaft, desert stones], [8], [0.25], [75 %],
  [atypical / synthetic], [valid but unusual example: rendered patterns, meringue as _bumpy_], [7], [0.23], [86 %],
  [label doubtful], [image fits the predicted class's definition better than its own label], [3], [0.42], [100 %],
  [image quality], [dark, low-contrast image], [1], [0.55], [0 %],
)

Three quarters of the errors (look-alike, multi-texture, doubtful label: 44/60) are not visual failures but
consequences of forcing one adjective per image from an overlapping vocabulary; they come with low confidence (median
0.42 vs 0.83 for correct predictions) and the true class is usually in the top 3. Errors are easy to detect: predictions
with confidence ≥ 0.9 (29 % of the test set) are 99.8 % correct. More training data would not fix most of them; a
multi-label evaluation (DTD has joint attribute annotations) or merging near-synonym classes would. The errors are
also largely the same across models: 188 of the 292 are errors of the fine-tuned ConvNeXt-B too (53 expected if
independent; 123 with the same wrong label), and 167 test images are wrong for all three of our best models. The fine-tuned SigLIP makes exactly as many errors as the probe (292), 197 of them shared (134 with the same wrong
label; 45 expected if independent). Fine-tuned models are, however, much more confident when wrong: 51 % of
ConvNeXt-B's and 26 % of fine-tuned SigLIP's errors have confidence > 0.9, against 0.3 % for the probe
(`results/dtd/error_overlap.json`).

*Calibration (E11).* Fine-tuned models and probes are both miscalibrated, in opposite directions (@tab-calib: expected calibration
error, ECE, over 15 confidence bins; T = one temperature per model, fitted on val by NLL; Guo et al., 2017).
Fine-tuned models are overconfident (confidence 91 to 94 % at 81 to 85 % accuracy), as predicted; the plain VLM probes are underconfident by a similar amount (CLIP B/16: 62 % at 77 %), which we did not predict: λ is chosen for accuracy, and the L2
penalty on unit-norm features keeps the logits small. The text prior inherits the zero-shot logit scale and is
calibrated. Where T could be fitted, it brings ECE to 2 to 5 (floor ≈ 2 on 1,880 images); after it, the SigLIP probe and the fine-tuned
SigLIP have as many errors above 0.9 confidence (10 vs 8 %): the difference seen in E9 is mostly one global scale factor
(@fig-rel).

#figure(placement: auto, table(
  columns: (auto, auto, auto, auto, auto),
  align: (left, right, right, right, right),
  [*ECE (%)*], [*zero-shot*], [*probe*], [*probe + text prior*], [*fine-tuned (3 seeds)*],
  [CLIP B/16], [7.7↑ → 3.2], [15.2↓ → 2.8], [3.4 → 3.4], [12.4↑ → n/a],
  [SigLIP B/16], [11.4↑ → 4.6], [14.2↓ → 2.9], [3.9↑ → 2.1], [7.3↑ → 2.3],
  [ConvNeXt-B (IN-22k)], [–], [6.4↑ → 3.9], [–], [11.5↑ → 5.2],
  [DINOv2 B/14 (E10)], [–], [3.6 → 2.5], [–], [–],
), caption: [E11: ECE on test (k = 60), as trained → after temperature scaling. ↑ / ↓: mean confidence > 3 points
above / below accuracy. n/a: no local checkpoint, so no val logits to fit T (seeds 1, 2 reuse seed 0’s T).])
<tab-calib>

*Visual explanations.* @fig-explain shows three correct and three wrong predictions. For the ViT we use the attention
of SigLIP's pooling head (SigLIP has no CLS token: a learned query attends over all patch tokens), attention rollout
(Appendix C), token Grad-CAM (last block) and, as a check that does not use the model's internals, occlusion; for
the CNN, Grad-CAM on the last stage of the fine-tuned ConvNeXt-B.
The attention (row 2) and, for confident predictions, the token Grad-CAM (row 3) are dominated by the same 1 to 3
isolated patches; we explain why below. Occlusion gives readable maps, and they explain the errors: the _meshed_
lace is called _lacelike_ because of the embroidered roses, not the mesh; the _flecked_ sweater is called _knitted_
because of the knit seam; for the correct _chequered_ cube, the flat top face (an undistorted chequerboard) matters most.
The errors are not caused by background or spurious context: the model looks at a texture that is really there, but
not the one the label names (the _multi-texture_ kind of the taxonomy).
The fine-tuned ConvNeXt-B makes the same six errors, with the same wrong labels at confidence ≥ 0.99, and its Grad-CAM agrees with SigLIP's occlusion: _lacelike_ on
the roses, while its map for the true class _meshed_ lies on the mesh.

#figure(placement: auto, fig("explain_compact.png", w: 88%), caption: [Visual explanations on 3 correct (green) and 3 wrong (red)
test images of the SigLIP probe. Row 2: attention of SigLIP's pooling head, nearly the same in every image (one of two
fixed border patches). Row 3: token Grad-CAM for the predicted class. Row 4: occlusion, drop in log p(predicted class)
when a 48 px patch is greyed out. Row 5: Grad-CAM of the fine-tuned ConvNeXt-B for its own prediction (frame: green = correct). All maps are min-max normalised per image.])
<fig-explain>

*Unexpected result: the attention map is the same for every image.* We expected the pooling attention to point at the
texture. It does not: in 86 % of the 1,880 test images the most-attended patch is the _same position_ (row 9,
column 13, on the right border), and in 99.8 % it is one of two fixed positions. The
token there is nearly the same vector in every image (mean pairwise cosine 0.985, vs 0.17 for random
tokens) and takes a median 18 % of the attention. Our first explanation was the "register" effect of
Darcet et al. (2024): large ViTs reuse a few background tokens as global memory, so they should carry the class
information. We tested it by re-pooling with tokens removed from the attention (`scripts/11_siglip_artifacts.py`,
@tab-sink).

#figure(placement: auto, table(
  columns: (1fr, auto, auto, auto),
  align: (left, right, right, right),
  [*SigLIP pooling over*], [*zero-shot*], [*probe (refit)*], [*cos to original*],
  [all 196 tokens (original)], [66.1], [84.5], [1.00],
  [all but the 1 / 2 / 4 most-attended], [65.9 / 65.4 / 66.0], [84.5 / 84.6 / 84.4], [0.99 / 0.98 / 0.97],
  [all but 4 random tokens], [66.2], [84.2], [1.00],
  [only the 4 most-attended], [*2.6*], [57.5], [0.73],
  [only the 4 highest-norm], [9.0], [68.2], [0.69],
  [only 4 random tokens], [53.4], [71.9], [0.78],
), caption: [Re-pooling the same last-layer tokens with some tokens masked out of the pooling attention (test %;
the probe is refit on train with λ chosen on val; chance = 2.1 %).]) <tab-sink>

The hypothesis is wrong. Removing the most-attended tokens changes nothing (≤ 0.7 points zero-shot, ≤ 0.2 probe:
noise), and pooling _only_ from them gives chance-level zero-shot (2.6 %), while 4 random patches still give 53 %
(@tab-sink). These tokens are not a memory of the image but an _attention sink_: a near-constant vector that absorbs a
large share of the attention and therefore adds almost the same offset to every embedding, which the classifier
ignores. The class evidence is spread thinly over the ≈ 190 texture patches, which is what a texture classifier should
use, but it means that the attention map of this model is not an explanation: it shows where the weight goes, not
what decides. The same tokens also dominate token Grad-CAM for confident predictions (@fig-explain, row 3): Grad-CAM
multiplies the gradient with the activations, and these tokens have ≈ 5× the median norm, so their product is largest even when their gradient is small. For this model only perturbation-based maps (occlusion, deletion tests like
@tab-sink) gave explanations we could check.

= Limitations

- *One split, small test set.* DTD has 10 train/test splits; we used only split 1. With 40 test images per
  class one standard error is ≈ 0.9 points, and paired-bootstrap intervals (`results/dtd/significance.csv`) show that
  differences below ≈ 1.5 points (e.g. prior vs probe at k = 60, ConvNeXt-B vs CLIP L/14) are not resolved.
- *Fine-tuning was explored narrowly.* Three base-size backbones, 3 to 4 learning rates, 15 epochs, one augmentation
  recipe, 3 seeds. CLIP L/14 does not fit a batch of 32 on a T4, so "fine-tuning does not beat the best probe" is shown
  only for base-size models; parameter-efficient methods (LoRA, prompt tuning) were not tried. E9 ran on another GPU
  (AMD, bf16) and its T4 cost is an estimate.
- *Prompts contain human knowledge.* The descriptions that make zero-shot +10 points better were written by an LLM from
  the class names and chosen as a set on val; we do not separate "the model knows textures" from "the description
  names the visual cue".
- *Backbone comparisons are between checkpoints*, not between supervision types: ConvNeXt-B vs CLIP B/16 differ in
  architecture, data size and resolution handling as well as in the use of language. DINOv2 (E10) ran at 224 px only,
  and its pretraining data was curated with DTD's train split as queries.
- *Calibration* (E11): the binned ECE has a floor of 1 to 3 points on 1,880 images, and T could be fitted only where a
  checkpoint was kept (seed 0 of two models).
- *Cost* is GPU time on one T4 (fp16, synthetic-input throughput, which matched the real runs: 104 vs 106 img/s for
  CLIP B/16); other GPUs, batch sizes or mixed-precision settings change the ratios.
- *Forgetting* is measured only on Pets, which is far from DTD; on a more similar task it could be larger.
- *Error taxonomy* is one annotator's judgement on 60 errors (≈ ±6 points of sampling error on a 45 % share); the
  categories overlap, and we resolved overlaps by a fixed rule order.
- *Explanations* are shown for 6 to 12 images. Occlusion is coarse (48 px patches) and only measures single-patch
  removal; apart from the masking experiment (@tab-sink), no map was checked quantitatively.

= Conclusion

On textures, training is still needed, but only a little, and a better pretrained model gives more than additional training. Zero-shot is 18 to 24 points below a trained probe, because DTD's class names are adjectives that the text
encoder links only weakly to images; class descriptions recover up to 10 of them for OpenAI CLIP. A linear probe on frozen features
recovers the rest for ≈ 20 GPU-seconds, and with the zero-shot classifier as a prior it beats zero-shot from the first
label on. End-to-end fine-tuning adds +4.6 points to CLIP B/16 and +1.2 to ConvNeXt-B at 25 to 100× the cost, nothing at 4
shots, and nothing to the best backbone (SigLIP: 83.9 vs 84.5 for its probe); it causes little forgetting (−3.6 on Pets, halved
by WiSE-FT) but is overconfident (a plain probe is underconfident; one temperature fitted on val fixes both). The remaining errors are mostly shared across models and come from the label set
(near-synonyms, images with two textures), so the next gain would come from the labels (multi-label evaluation, merged
classes), not from the model. Practical recipe: choose the frozen backbone on a small labelled val set and fit a probe with
the text prior; fine-tuning helps only a weaker backbone, so compute is better spent on comparing backbones. Finally, the best model's attention map shows
an attention sink, not the evidence: attention maps should be checked against occlusion before they are trusted.

#heading(numbering: none)[References]
#set text(size: 8.4pt)
Radford et al. _Learning transferable visual models from natural language supervision_ (CLIP), ICML 2021.
Zhai et al. _Sigmoid loss for language image pre-training_ (SigLIP), ICCV 2023.
Cimpoi et al. _Describing textures in the wild_ (DTD), CVPR 2014.
Liu et al. _A ConvNet for the 2020s_ (ConvNeXt), CVPR 2022.
Wortsman et al. _Robust fine-tuning of zero-shot models_ (WiSE-FT), CVPR 2022.
Darcet et al. _Vision transformers need registers_, ICLR 2024.
Abnar & Zuidema. _Quantifying attention flow in transformers_ (rollout), ACL 2020.
Selvaraju et al. _Grad-CAM_, ICCV 2017.
Geirhos et al. _ImageNet-trained CNNs are biased towards texture_, ICLR 2019.
Menon & Vondrick. _Visual classification via description from large language models_, ICLR 2023.
Oquab et al. _DINOv2: learning robust visual features without supervision_, TMLR 2024.
Guo et al. _On calibration of modern neural networks_, ICML 2017.
#set text(size: 9.8pt)

#pagebreak()
#set heading(numbering: "A.1")
#counter(heading).update(0)

= Experiment journal
#[
  #set text(size: 8.8pt)
  #cmarker.render(read("journal.md").split("\n").slice(1).join("\n"), h1-level: 1)
]

= LLM use
#[
  #set text(size: 8.8pt)
  #cmarker.render(read("llm_log.md").split("\n").slice(1).join("\n"), h1-level: 1)
]

#figure(fig("desc_check.png", w: 92%), caption: [Training images of the two classes hurt most by the LLM-written
descriptions (LLM bug 6). DTD's _interlaced_ is mostly knotwork ornaments, not "strips that weave over and under".])

= Additional figures

#figure(fig("ea_confusion_matrix.png", w: 100%), caption: [Confusion matrix of the SigLIP B/16 probe (all labels) on
the 1,880 test images, classes ordered alphabetically.]) <fig-cm>

#figure(fig("ea_attention_maps.png", w: 100%), caption: [All 12 explained test images (6 confident correct, 6 confident
wrong) of the SigLIP probe, with every map we computed: pooling attention, attention rollout, token Grad-CAM for the
predicted and the true class, last-layer token norm, occlusion.]) <fig-att-full>

#figure(fig("ea_gradcam_convnext.png", w: 100%), caption: [Grad-CAM (last stage) of the fine-tuned ConvNeXt-B on the
same 12 images, for its predicted and for the true class.]) <fig-gradcam-full>

#figure(fig("e7_wiseft.png", w: 84%), caption: [WiSE-FT for CLIP B/16 (fine-tuned with all labels, seed 0). Left: DTD
and Pets accuracy against the mixing weight α. Right: the same as a trade-off curve. α is not tuned on test: on val,
DTD accuracy increases up to α = 1.]) <fig-wise>

#figure(fig("e6_val_curves.png", w: 100%), caption: [Fine-tuning with all labels (E6, E9): validation accuracy per epoch
for each learning rate (seed 0; the lr is chosen on the best val accuracy) and for two more seeds of the chosen lr.]) <fig-curves>

#figure(fig("per_class_gain_clip_b16_openai.png", w: 85%), caption: [CLIP B/16: per-class test accuracy, zero-shot (x) vs linear probe with all labels, k = 60 (y). Points
above the diagonal are the classes that labels help; the named ones changed most.]) <fig-perclass>

#figure(fig("e11_reliability.png", w: 90%), caption: [E11: reliability diagrams of SigLIP B/16 on test (15 equal-width
confidence bins, bins with ≥ 10 images; fine-tuned: seed 0). Left: as trained; the plain probe lies above the diagonal
(underconfident), the zero-shot and fine-tuned models below it (overconfident). Right: after dividing the logits by one
temperature fitted on val.]) <fig-rel>

= Reproducing the numbers

See `README.md`. Every number in this report is produced by `scripts/01` to `scripts/13` and `scripts/15` from the fixed split in
`splits/`; raw logs and per-run results are in `results/dtd/`. `scripts/14_wandb_upload.py` uploads the same logs to
Weights & Biases.
