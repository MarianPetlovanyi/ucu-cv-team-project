"""Datasets and fixed splits.

DTD (`tanganke/dtd`) is the study dataset. Oxford-IIIT Pet (`timm/oxford-iiit-pet`) is only used in E7 as an
unrelated dataset to measure how much zero-shot ability survives fine-tuning on DTD.

The DTD val split is carved out of the HF train split once (20/class, seed 0) and saved to `splits/dtd_split.json`,
so every run, local or on Colab, uses exactly the same images.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .utils import CACHE, SPLITS, load_json, save_json

HF_IDS = {"dtd": "tanganke/dtd", "pets": "timm/oxford-iiit-pet"}
DTD_VAL_PER_CLASS = 20
DTD_SPLIT_SEED = 0
FEW_SHOT_KS = [1, 2, 4, 8, 16, 32, 60]


def load_hf(name: str, split: str):
    from datasets import load_dataset

    return load_dataset(HF_IDS[name], split=split)


def labels_of(hf_ds) -> np.ndarray:
    # column access does not decode images
    return np.asarray(list(hf_ds["label"]), dtype=np.int64)


def class_names(name: str, hf_ds) -> list[str]:
    names = list(hf_ds.features["label"].names)
    if name == "pets":
        names = [n.replace("_", " ") for n in names]
    return names


def make_dtd_split(train_labels: np.ndarray) -> dict:
    """Stratified train/val split of the HF train split: 60/class train, 20/class val."""
    rng = np.random.default_rng(DTD_SPLIT_SEED)
    tr, va = [], []
    for c in np.unique(train_labels):
        idx = np.flatnonzero(train_labels == c)
        idx = rng.permutation(idx)
        va.extend(idx[:DTD_VAL_PER_CLASS].tolist())
        tr.extend(idx[DTD_VAL_PER_CLASS:].tolist())
    return {"train": sorted(tr), "val": sorted(va), "seed": DTD_SPLIT_SEED,
            "note": "indices into tanganke/dtd split='train'"}


def dtd_split(train_labels: np.ndarray | None = None) -> dict:
    path = SPLITS / "dtd_split.json"
    if path.exists():
        return load_json(path)
    assert train_labels is not None, "split file missing; pass train labels to create it"
    sp = make_dtd_split(train_labels)
    save_json(sp, path)
    return sp


def get_dtd():
    """Returns {split: (hf_dataset, indices)} for train/val/test, and the class names."""
    train = load_hf("dtd", "train")
    test = load_hf("dtd", "test")
    sp = dtd_split(labels_of(train))
    splits = {
        "train": (train, np.asarray(sp["train"])),
        "val": (train, np.asarray(sp["val"])),
        "test": (test, np.arange(len(test))),
    }
    return splits, class_names("dtd", train)


def few_shot_indices(labels: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Positions (into `labels`) of k examples per class. k >= pool size returns the whole pool.

    Seeds are offset so that few-shot sets never share an RNG stream with the train/val split."""
    rng = np.random.default_rng(1000 + seed)
    out = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        out.extend(idx if k >= len(idx) else rng.choice(idx, size=k, replace=False))
    return np.sort(np.asarray(out))


def decoded_cache(name: str, split: str, hf_ds, short: int = 384):
    """Decode every image once, downscale so the shorter side is <= `short`, store as one flat uint8 .npy (memory-mapped,
    shared by DataLoader workers). Used for fine-tuning, where JPEG decoding of DTD's up-to-640px images on a 2-vCPU
    Colab VM was the bottleneck. 384px keeps a 35%-area random crop at ~native 224px resolution."""
    d = CACHE / "images"
    d.mkdir(parents=True, exist_ok=True)
    fb, fs = d / f"{name}_{split}_{short}.npy", d / f"{name}_{split}_{short}_shapes.npy"
    if not fs.exists():
        shapes, chunks = [], []
        for ex in hf_ds:
            im = ex["image"].convert("RGB")
            w, h = im.size
            r = short / min(w, h)
            if r < 1:
                im = im.resize((round(w * r), round(h * r)), Image.BICUBIC)
            a = np.asarray(im, dtype=np.uint8)
            shapes.append(a.shape)
            chunks.append(a.reshape(-1))
        np.save(fb, np.concatenate(chunks))
        np.save(fs, np.asarray(shapes))
    shapes = np.load(fs)
    offsets = np.concatenate([[0], np.cumsum(shapes.prod(1))])
    return np.load(fb, mmap_mode="r"), shapes, offsets


class HFImages(Dataset):
    """Wraps a HF image dataset (+ optional index subset) as a torch Dataset returning (tensor, label, index).
    `cache` = output of decoded_cache() for the same HF split (optional)."""

    def __init__(self, hf_ds, indices=None, transform=None, cache=None):
        self.ds = hf_ds
        self.cache = cache
        self.idx = np.arange(len(hf_ds)) if indices is None else np.asarray(indices)
        if int(os.environ.get("CVHW_LIMIT", 0)):  # smoke tests only: spread the subset over classes
            self.idx = self.idx[:: max(1, len(self.idx) // int(os.environ["CVHW_LIMIT"]))]
        self.transform = transform
        self.labels = labels_of(hf_ds)[self.idx]

    def __len__(self):
        return len(self.idx)

    def image(self, i) -> Image.Image:
        j = int(self.idx[i])
        if self.cache is not None:
            buf, shapes, off = self.cache
            return Image.fromarray(np.array(buf[off[j]:off[j + 1]]).reshape(shapes[j]))
        return self.ds[j]["image"].convert("RGB")

    def __getitem__(self, i):
        img = self.image(i)
        x = self.transform(img) if self.transform is not None else img
        return x, int(self.labels[i]), int(self.idx[i])
