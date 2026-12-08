"""E6: end-to-end fine-tuning (CLIP B/16 or SigLIP B/16 with zero-shot head init, or a timm ConvNeXt with a new head).

Epoch picked on val. Logs every epoch to results/dtd/finetune/<tag>/history.jsonl and TensorBoard;
summary.json holds accuracy and cost (wall time, peak GPU memory, throughput, trainable parameters).
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cvhw.data import HFImages, decoded_cache, few_shot_indices, get_dtd, labels_of
from cvhw.models import VLMS, VLM, CLIPClassifier, eval_transform, load_backbone, train_transform
from cvhw.utils import CACHE, RESULTS, amp_dtype, append_jsonl, device, gpu_info, load_json, save_json, seed_all


@torch.no_grad()
def evaluate(net, dl, dev):
    net.eval()
    out, ys = [], []
    for x, y, _ in dl:
        with torch.autocast(dev.type, dtype=amp_dtype(), enabled=dev.type == "cuda"):
            out.append(net(x.to(dev, non_blocking=True)).float().cpu())
        ys.append(y)
    logits, y = torch.cat(out), torch.cat(ys)
    return logits, y, float((logits.argmax(1) == y).float().mean()), float(F.cross_entropy(logits, y))


def build(key, classnames, dev):
    if key in VLMS:
        vlm = VLM(key)
        ps = load_json(RESULTS / "dtd" / "zero_shot_choice.json")[key]["prompt_set"]
        Wt = vlm.text_classifier(classnames, ps)
        net = CLIPClassifier(vlm, Wt)
        return net.to(dev), {"prompt_set": ps}
    return load_backbone(key, num_classes=len(classnames)).to(dev), {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="clip_b16_openai")
    ap.add_argument("--k", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    ap.add_argument("--evals", type=int, default=15, help="number of val evaluations over the run")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CVHW_WORKERS", min(8, os.cpu_count() or 2))))
    ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or f"{args.model}_k{args.k}_s{args.seed}_lr{args.lr:g}"
    out = RESULTS / "dtd" / "finetune" / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "history.jsonl").unlink(missing_ok=True)
    save_json(vars(args), out / "args.json")

    seed_all(args.seed)
    dev = device()
    splits, classnames = get_dtd()
    hf_tr, pool = splits["train"]
    pos = few_shot_indices(labels_of(hf_tr)[pool], args.k, args.seed)  # same support sets as the probes
    c_tr = decoded_cache("dtd", "train", hf_tr)
    c_te = decoded_cache("dtd", "test", splits["test"][0])
    ds_tr = HFImages(hf_tr, pool[pos], train_transform(args.model), cache=c_tr)
    ds_va = HFImages(*splits["val"], eval_transform(args.model), cache=c_tr)
    ds_te = HFImages(*splits["test"], eval_transform(args.model), cache=c_te)
    g = torch.Generator().manual_seed(args.seed)
    # E9 ran on a 16 GB machine with ROCm: pinned buffers and forked workers (each copies ~0.75 GB of the ROCm
    # process) got the run OOM-killed, so it used --workers 0 and no pinning; results do not depend on either
    pin = not torch.version.hip
    dl_tr = DataLoader(ds_tr, batch_size=args.bs, shuffle=True, num_workers=args.workers, pin_memory=pin,
                       drop_last=len(ds_tr) > args.bs, generator=g, persistent_workers=args.workers > 0)
    dl_va = DataLoader(ds_va, batch_size=128, num_workers=args.workers, pin_memory=pin)
    dl_te = DataLoader(ds_te, batch_size=128, num_workers=args.workers, pin_memory=pin)

    net, extra = build(args.model, classnames, dev)
    decay = [p for n, p in net.named_parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for n, p in net.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    total = args.epochs * len(dl_tr)
    warm = max(1, int(args.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    dtype = amp_dtype()
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda" and dtype == torch.float16)
    eval_every = max(1, args.epochs // args.evals)

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(str(out / "tb"))

    _, _, va0, vl0 = evaluate(net, dl_va, dev)
    rec = {"epoch": 0, "val_acc": va0, "val_loss": vl0}
    append_jsonl(rec, out / "history.jsonl")
    print(rec, flush=True)
    snap = lambda: {k: v.detach().clone() for k, v in net.state_dict().items()}  # best weights stay on the GPU
    best = (va0, 0, snap())

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_train, n_seen, step = 0.0, 0, 0
    for ep in range(1, args.epochs + 1):
        net.train()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        tl, tc, tn = 0.0, 0, 0
        for x, y, _ in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                logits = net(x)
                loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            tl += float(loss) * len(y)
            tc += int((logits.argmax(1) == y).sum())
            tn += len(y)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_train += time.perf_counter() - t0
        n_seen += tn
        rec = {"epoch": ep, "step": step, "lr": sched.get_last_lr()[0], "train_loss": tl / tn, "train_acc": tc / tn}
        if ep % eval_every == 0 or ep == args.epochs:
            _, _, va, vl = evaluate(net, dl_va, dev)
            rec.update(val_acc=va, val_loss=vl)
            if va > best[0]:
                best = (va, ep, snap())
        append_jsonl(rec, out / "history.jsonl")
        for kk, vv in rec.items():
            if kk not in ("epoch", "step"):
                tb.add_scalar(kk, vv, ep)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)

    peak = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else None
    net.load_state_dict(best[2])
    logits, y, te, tel = evaluate(net, dl_te, dev)
    torch.save({"logits": logits, "y": y, "idx": torch.as_tensor(ds_te.idx)}, out / "test_logits.pt")
    summary = {
        "tag": tag, **vars(args), **extra, "n_train": len(ds_tr),
        "best_epoch": best[1], "val_acc": best[0], "test_acc": te, "test_loss": tel,
        "train_time_s": t_train, "train_img_per_s": n_seen / t_train, "peak_mem_gb": peak,
        "trainable_params_m": sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6, **gpu_info(),
    }
    save_json(summary, out / "summary.json")
    print(summary, flush=True)
    if args.save_ckpt:
        ck = CACHE / "ckpt"
        ck.mkdir(parents=True, exist_ok=True)
        torch.save({k: (v.half() if v.is_floating_point() else v).cpu() for k, v in best[2].items()}, ck / f"{tag}.pt")
    tb.close()


if __name__ == "__main__":
    main()
