"""E7: what does fine-tuning cost beyond compute? Zero-shot transfer to Oxford-IIIT Pet + WiSE-FT interpolation.

theta(alpha) = (1 - alpha) * theta_zeroshot + alpha * theta_finetuned   (image encoder, projection and head)
For each alpha: DTD val/test accuracy with the (interpolated) head, DTD test accuracy with the original text head,
and zero-shot accuracy on Pets test with the original (never fine-tuned) text encoder.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from cvhw.data import HFImages, class_names, get_dtd, load_hf
from cvhw.models import VLM, CLIPClassifier, eval_transform
from cvhw.prompts import PETS_TEMPLATES
from cvhw.utils import CACHE, RESULTS, amp_dtype, device, load_json


def to_tensor_cache(ds, workers):
    dl = DataLoader(ds, batch_size=128, num_workers=workers)
    xs, ys = zip(*[(x.half(), y) for x, y, _ in dl])
    return torch.cat(xs), torch.cat(ys)


@torch.no_grad()
def embed_all(net, X, dev, bs=256):
    zs = []
    for i in range(0, len(X), bs):
        with torch.autocast(dev.type, dtype=amp_dtype(), enabled=dev.type == "cuda"):
            z, _ = net.embed(X[i:i + bs].to(dev).float())
        zs.append(z.float())
    return torch.cat(zs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="clip_b16_openai_k60_s0_lr1e-05", help="fine-tuning run (checkpoint) to use")
    ap.add_argument("--alphas", nargs="+", type=float, default=[round(a, 1) for a in np.linspace(0, 1, 11)])
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    args = ap.parse_args()

    dev = device()
    run_args = load_json(RESULTS / "dtd" / "finetune" / args.tag / "summary.json")
    key, ps = run_args["model"], run_args["prompt_set"]
    splits, dtd_names = get_dtd()
    pets = load_hf("pets", "test")
    pets_names = class_names("pets", pets)

    vlm = VLM(key).to(dev).eval()
    W_dtd = vlm.text_classifier(dtd_names, ps)
    W_pets = vlm.text_classifier(pets_names, templates=PETS_TEMPLATES)
    net = CLIPClassifier(vlm, W_dtd).to(dev).eval()
    sd0 = {k: v.detach().clone().float() for k, v in net.state_dict().items()}
    sd1 = {k: v.float().to(dev) for k, v in torch.load(CACHE / "ckpt" / f"{args.tag}.pt").items()}
    del vlm.model.text_model  # never used again; frees memory

    tf = eval_transform(key)
    data = {
        "dtd_val": to_tensor_cache(HFImages(*splits["val"], tf), args.workers),
        "dtd_test": to_tensor_cache(HFImages(*splits["test"], tf), args.workers),
        "pets_test": to_tensor_cache(HFImages(pets, None, tf), args.workers),
    }
    rows = []
    for a in args.alphas:
        net.load_state_dict({k: (1 - a) * sd0[k] + a * sd1[k] for k in sd0})
        r = {"alpha": a}
        for name, (X, y) in data.items():
            z = embed_all(net, X, dev)
            y = y.to(dev)
            if name.startswith("dtd"):
                r[f"{name}_acc"] = float(((net.scale * net.head(z)).argmax(1) == y).float().mean())
                r[f"{name}_texthead_acc"] = float(((z @ W_dtd.T).argmax(1) == y).float().mean())
            else:
                r[f"{name}_zeroshot_acc"] = float(((z @ W_pets.T).argmax(1) == y).float().mean())
        rows.append(r)
        print({k: round(v, 4) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "dtd" / "wiseft.csv", index=False)


if __name__ == "__main__":
    main()
