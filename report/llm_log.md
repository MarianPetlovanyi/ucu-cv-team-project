# LLM usage log (source for the report's LLM appendix)

Used: Claude (Claude Code) to scaffold the code and the Colab workflow, draft the class descriptions for E1, propose first-pass category labels for the error taxonomy (`scripts/12_error_taxonomy.py`; every label must be checked by a person against the contact sheets), and draft report text.
Every item below is a real mistake made by the LLM during this project and how it was caught.

1. **Wrong PyTorch build installed.** Suggested `uv pip install --index-url <cpu> --extra-index-url <pypi> torch`.
   In uv the *extra* index has priority, so it installed `torch 2.15.0+cu132`, which has no kernels for the local
   GTX 1050 (sm_61). Caught by `CUDA error: no kernel image is available` in the first smoke test.
   Fix: `device()` checks `torch.cuda.get_arch_list()` and falls back to CPU; README install line corrected.
2. **Grad-CAM hook that would silently replace the layer output.** First version:
   `register_forward_hook(lambda m, i, o: store.update(act=o) or o.register_hook(...))`. `dict.update` returns
   `None`, so the lambda returns the hook *handle*, and a forward hook's non-None return value replaces the module's
   output. Caught on code review before running; replaced by a function that returns `None`.
3. **Non-tensor object in a saved feature file.** `gpu_info()` stored `torch.__version__` (a `TorchVersion` object);
   `torch.load` (weights_only=True by default since PyTorch 2.6) refused to load the file. Caught by the smoke test
   (`CVHW_LIMIT=60`); stored as `str`.
4. **API drift.** The usual recipe `model.get_image_features(x)` returns a `BaseModelOutputWithPooling` in
   transformers 5.x, not a tensor, so `F.normalize(...)` on it would fail (or, in some code paths, pick the wrong
   field). Caught by reading the installed source; we call `vision_model` + `visual_projection` directly.
5. **bf16 on a T4.** The LLM-written `amp_dtype()` used `torch.cuda.is_bf16_supported()` to choose bf16 vs fp16.
   On a T4 (no bf16 tensor cores) that function returns True because it counts emulated bf16, so every forward pass
   ran on the slow path. Caught because the logged feature-extraction throughput was implausible: ViT-B/16 at 64 img/s
   and ViT-L/14 at 14 img/s, both ≈ 1.1 TFLOPS, far below what a T4 does in fp16.
   Fix: bf16 only if compute capability ≥ 8.
6. **Class descriptions written from the dictionary, not from the data.** The one-line descriptions for E1
   (`src/cvhw/prompts.py`) were drafted by the LLM. On average they help a lot (+9.7 points for CLIP B/16), but the
   per-class comparison (`scripts/09_zero_shot_analysis.py`) shows they *break* several classes: *interlaced* falls from
   72.5 % to 12.5 % on SigLIP, *braided*, *pleated*, *sprinkled* lose 22 to 28 points. Looking at the training images
   (`report/figures/desc_check.png`) explains it: DTD's *interlaced* is mostly Celtic / Islamic knotwork ornaments, but
   the description ("strips that weave over and under each other") describes basketry, so it pulls the text embedding
   towards *woven*/*braided*; *sprinkled* is described as cake sprinkles, while the class also contains star fields and
   specks. We did **not** rewrite the descriptions: they were selected as a whole on val, and editing them after seeing
   per-class test accuracy would be tuning on test. A fair fix would write descriptions from training images only.

7. **Report text written before the figure.** The LLM's first draft of the visual-explanation paragraph said that
   "Grad-CAM of both models covers the whole texture" for the correct images. The final figure contradicts it: for
   confident SigLIP predictions the token Grad-CAM sits on the same 1 to 3 high-norm "sink" tokens as the attention.
   Caught by looking at `explain_compact.png` before compiling; we rewrote the paragraph and added occlusion maps,
   which do not read the model's internals (`occlusion()` in `scripts/06_error_analysis.py`).
8. **An unchecked explanation of the cost.** The LLM wrote in the limitations that fine-tuning wall-clock time "was
   dominated by data loading" on the 2-vCPU VM (it had seen one `nvidia-smi` sample with 0 % GPU utilisation). The
   logged throughput says otherwise: 104 img/s in the real runs vs 106 img/s in the synthetic GPU benchmark, so the runs
   were GPU-bound. Caught by comparing `train_img_per_s` in `results/dtd/finetune/*/summary.json` with
   `results/dtd/cost/gpu_benchmark.csv`; the sentence was replaced.
