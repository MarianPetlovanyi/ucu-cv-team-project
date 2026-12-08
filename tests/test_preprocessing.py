"""Our torchvision eval transforms must match the official HF processors (else zero-shot numbers are silently off).
Run: .venv/bin/python -m pytest tests -q   (downloads only processor configs)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
import torch
from PIL import Image

from cvhw.models import VLMS, eval_transform


@pytest.mark.parametrize("key", ["clip_b16_openai", "clip_b32_laion2b", "siglip_b16_webli"])
def test_matches_hf_processor(key):
    from transformers import AutoImageProcessor

    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (300, 451, 3), dtype=np.uint8))
    ours = eval_transform(key)(img)
    hf = AutoImageProcessor.from_pretrained(VLMS[key][1])(images=img, return_tensors="pt")["pixel_values"][0]
    assert ours.shape == hf.shape
    # PIL vs torch bicubic resampling differ slightly on random noise; a wrong mean/std or crop gives errors >> 0.5
    assert (ours - hf).abs().mean() < 0.05, (ours - hf).abs().mean()


def test_dinov2_matches_hf_processor():
    """E10: DINOv2 B/14 runs at 224 px like the official HF processor (timm's own config would say 518 px)."""
    from transformers import AutoImageProcessor

    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (300, 451, 3), dtype=np.uint8))
    ours = eval_transform("dinov2_b14_lvd142m")(img)
    hf = AutoImageProcessor.from_pretrained("facebook/dinov2-base")(images=img, return_tensors="pt")["pixel_values"][0]
    assert ours.shape == hf.shape == (3, 224, 224)
    assert (ours - hf).abs().mean() < 0.05, (ours - hf).abs().mean()


def test_few_shot_sets_are_nested_free_and_balanced():
    from cvhw.data import few_shot_indices

    y = np.repeat(np.arange(47), 60)
    for k in (1, 4, 16):
        idx = few_shot_indices(y, k, seed=3)
        assert len(idx) == 47 * k and len(set(idx)) == len(idx)
        assert np.all(np.bincount(y[idx]) == k)
    assert len(few_shot_indices(y, 60, 0)) == len(y)
    assert not np.array_equal(few_shot_indices(y, 4, 0), few_shot_indices(y, 4, 1))


def test_prior_probe_limits():
    """lam -> inf with W_ref = s*W_text must give back the zero-shot classifier's predictions."""
    from cvhw.probe import fit_logreg

    g = torch.Generator().manual_seed(0)
    X = torch.nn.functional.normalize(torch.randn(200, 32, generator=g), dim=-1)
    y = torch.randint(0, 5, (200,), generator=g)
    Wt = torch.nn.functional.normalize(torch.randn(5, 32, generator=g), dim=-1)
    W, b = fit_logreg(X, y, 5, lam=1e4, W_ref=100 * Wt)
    assert torch.equal((X @ W.T + b).argmax(1), (X @ Wt.T).argmax(1))
