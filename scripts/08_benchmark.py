"""Pure GPU cost per model, on synthetic 224x224 input (independent of the VM's CPU / JPEG decoding).

inference: images/s and peak memory, batch 64, autocast
training : images/s and peak memory of a full AdamW step (forward + backward + update), batch 32, autocast
Writes results/dtd/cost/gpu_benchmark.csv.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import torch
import torch.nn.functional as F

from cvhw.models import FEATURE_MODELS, VLMS, VLM, CLIPClassifier, load_backbone
from cvhw.utils import RESULTS, amp_dtype, device, gpu_info


def bench(fn, n_warm=3, n=10):
    for _ in range(n_warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def main():
    dev = device()
    assert dev.type == "cuda", "benchmark needs a GPU"
    dt = amp_dtype()
    rows = []
    for key in FEATURE_MODELS:
        if key in VLMS:
            vlm = VLM(key).to(dev)
            enc = vlm.encode_image
            trainable = CLIPClassifier(vlm, torch.zeros(47, vlm.model.config.projection_dim)).to(dev) if VLMS[key][0] == "clip" else None
        else:
            net = load_backbone(key).to(dev)
            enc = net
            trainable = load_backbone(key, num_classes=47).to(dev)
        r = {"model": key}
        x = torch.randn(64, 3, 224, 224, device=dev)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

        @torch.no_grad()
        def infer():
            with torch.autocast("cuda", dtype=dt):
                enc(x)
        r["infer_img_per_s"] = 64 / bench(infer)
        r["infer_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        if trainable is not None:
            trainable.train()
            opt = torch.optim.AdamW(trainable.parameters(), lr=1e-6)
            scaler = torch.amp.GradScaler(enabled=dt == torch.float16)
            xb, yb = torch.randn(32, 3, 224, 224, device=dev), torch.randint(0, 47, (32,), device=dev)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

            def step():
                with torch.autocast("cuda", dtype=dt):
                    loss = F.cross_entropy(trainable(xb).float(), yb)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            try:
                r["train_img_per_s"] = 32 / bench(step, n=8)
                r["train_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            except torch.cuda.OutOfMemoryError:
                r["train_img_per_s"], r["train_peak_mem_gb"] = None, "OOM at batch 32"
            del opt, trainable
        r.update(gpu_info())
        rows.append(r)
        print(r, flush=True)
        del enc
        if key in VLMS:
            del vlm
        else:
            del net
        torch.cuda.empty_cache()
    out = RESULTS / "dtd" / "cost"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "gpu_benchmark.csv", index=False)


if __name__ == "__main__":
    main()
