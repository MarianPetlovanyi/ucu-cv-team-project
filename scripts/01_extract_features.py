"""Extract and cache frozen image features (all splits) + zero-shot text classifiers for every model.

Output: cache/features/dtd/<model>.pt with
  {split: {"X": (N,D) float32 raw features, "y": (N,), "idx": (N,)}, "text": {prompt_set: (C,D)},
   "logit_scale": float, "cost": {...}}
Also records inference cost (images/s, peak GPU memory, parameter count) used in the cost table.
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.utils.data import DataLoader

from cvhw.data import HFImages, get_dtd
from cvhw.models import BACKBONES, FEATURE_MODELS, VLM, VLMS, eval_transform, load_backbone
from cvhw.prompts import PROMPT_SETS
from cvhw.utils import CACHE, amp_dtype, device, gpu_info, save_json, RESULTS


@torch.no_grad()
def extract(encode, ds, bs, workers, dev):
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
    feats, ys, idxs = [], [], []
    n, t0 = 0, None
    for i, (x, y, idx) in enumerate(dl):
        if i == 1:  # exclude first batch (cudnn autotune / lazy init) from throughput
            torch.cuda.synchronize() if dev.type == "cuda" else None
            t0, n = time.perf_counter(), 0
        with torch.autocast(dev.type, dtype=amp_dtype(), enabled=dev.type == "cuda"):
            z = encode(x.to(dev, non_blocking=True))
        feats.append(z.float().cpu())
        ys.append(y)
        idxs.append(idx)
        n += len(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ips = n / (time.perf_counter() - t0) if t0 else float("nan")
    return {"X": torch.cat(feats), "y": torch.cat(ys), "idx": torch.cat(idxs)}, ips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=FEATURE_MODELS)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    args = ap.parse_args()

    dev = device()
    splits, classnames = get_dtd()
    out_dir = CACHE / "features" / "dtd"
    out_dir.mkdir(parents=True, exist_ok=True)

    for key in args.models:
        print(f"== {key}", flush=True)
        tf = eval_transform(key)
        if key in VLMS:
            vlm = VLM(key).to(dev).eval()
            encode = vlm.encode_image
            n_params = sum(p.numel() for p in vlm.model.vision_model.parameters())
        else:
            net = load_backbone(key).to(dev).eval()
            encode = net
            n_params = sum(p.numel() for p in net.parameters())
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        res, ips_all = {}, []
        for split, (hf, idx) in splits.items():
            res[split], ips = extract(encode, HFImages(hf, idx, tf), args.bs, args.workers, dev)
            ips_all.append(ips)
            print(f"  {split}: {tuple(res[split]['X'].shape)}  {ips:.0f} img/s", flush=True)
        res["cost"] = {
            "img_per_s": float(sum(ips_all) / len(ips_all)),
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else None,
            "image_encoder_params_m": n_params / 1e6,
            "batch_size": args.bs, **gpu_info(),
        }
        if key in VLMS:
            res["logit_scale"] = vlm.logit_scale
            res["text"] = {ps: vlm.text_classifier(classnames, ps).cpu() for ps in PROMPT_SETS}
            del vlm
        else:
            del net
        res["classnames"] = classnames
        torch.save(res, out_dir / f"{key}.pt")
        save_json(res["cost"], RESULTS / "dtd" / "cost" / f"inference_{key}.json")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
