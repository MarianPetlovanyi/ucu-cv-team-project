"""Model zoo: vision-language models (HF transformers) and label-supervised backbones (timm).

We call `vision_model` / `text_model` and the projections directly instead of `get_image_features`, because
transformers 5.x changed that method to return an output object instead of a tensor (Colab may run 4.x).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T

from .prompts import prompts_for

VLMS = {
    # key: (family, HF hub id)
    "clip_b32_openai": ("clip", "openai/clip-vit-base-patch32"),
    "clip_b16_openai": ("clip", "openai/clip-vit-base-patch16"),
    "clip_l14_openai": ("clip", "openai/clip-vit-large-patch14"),
    "clip_b32_laion2b": ("clip", "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"),
    "siglip_b16_webli": ("siglip", "google/siglip-base-patch16-224"),
}
BACKBONES = {
    # key: timm name (supervised on labels only, no language)
    "convnext_b_in22k": "convnext_base.fb_in22k",
    "convnext_t_in1k": "convnext_tiny.fb_in1k",
}
FEATURE_MODELS = list(VLMS) + list(BACKBONES)
PRETTY = {
    "clip_b32_openai": "CLIP B/32 (OpenAI)",
    "clip_b16_openai": "CLIP B/16 (OpenAI)",
    "clip_l14_openai": "CLIP L/14 (OpenAI)",
    "clip_b32_laion2b": "CLIP B/32 (LAION-2B)",
    "siglip_b16_webli": "SigLIP B/16 (WebLI)",
    "convnext_b_in22k": "ConvNeXt-B (IN-22k)",
    "convnext_t_in1k": "ConvNeXt-T (IN-1k)",
}

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
BICUBIC = T.InterpolationMode.BICUBIC


def norm_stats(key: str):
    if key in VLMS:
        return ((0.5,) * 3, (0.5,) * 3) if VLMS[key][0] == "siglip" else (CLIP_MEAN, CLIP_STD)
    import timm

    cfg = timm.get_pretrained_cfg(BACKBONES[key]).to_dict()
    return tuple(cfg["mean"]), tuple(cfg["std"])


def eval_transform(key: str):
    """Matches each model's own preprocessing (checked against the HF processor / timm config in tests)."""
    mean, std = norm_stats(key)
    if key in VLMS and VLMS[key][0] == "siglip":
        # SiglipImageProcessor: resize to 224x224 (no crop)
        return T.Compose([T.Resize((224, 224), interpolation=BICUBIC), T.ToTensor(), T.Normalize(mean, std)])
    if key in VLMS:
        # CLIPImageProcessor: shortest side 224 (bicubic) + center crop 224
        return T.Compose([T.Resize(224, interpolation=BICUBIC), T.CenterCrop(224), T.ToTensor(), T.Normalize(mean, std)])
    import timm
    from timm.data import create_transform, resolve_data_config

    m = timm.create_model(BACKBONES[key], pretrained=False)
    return create_transform(**resolve_data_config({}, model=m))


def train_transform(key: str):
    """Same augmentation for every fine-tuned model: random crop at several scales + flips.
    Flips are label-preserving for textures; no colour jitter (colour defines some classes, e.g. stained)."""
    mean, std = norm_stats(key)
    return T.Compose([
        T.RandomResizedCrop(224, scale=(0.35, 1.0), interpolation=BICUBIC),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


class VLM(nn.Module):
    def __init__(self, key: str, attn_implementation: str | None = None):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.key = key
        self.family, self.hf_id = VLMS[key]
        kw = {"attn_implementation": attn_implementation} if attn_implementation else {}
        self.model = AutoModel.from_pretrained(self.hf_id, **kw)
        self.tok = AutoTokenizer.from_pretrained(self.hf_id)

    @property
    def logit_scale(self) -> float:
        return float(self.model.logit_scale.exp())

    def encode_image(self, x, **kw):
        out = self.model.vision_model(pixel_values=x, **kw)
        z = out.pooler_output
        if self.family == "clip":
            z = self.model.visual_projection(z)
        return (z, out) if kw.get("output_attentions") else z

    @torch.no_grad()
    def encode_text(self, texts: list[str], batch: int = 256) -> torch.Tensor:
        dev = next(self.parameters()).device
        outs = []
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            if self.family == "siglip":
                # SigLIP was trained with max_length padding and no attention mask
                tok = self.tok(chunk, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
                inputs = {"input_ids": tok["input_ids"].to(dev)}
            else:
                tok = self.tok(chunk, padding=True, truncation=True, max_length=77, return_tensors="pt")
                inputs = {"input_ids": tok["input_ids"].to(dev), "attention_mask": tok["attention_mask"].to(dev)}
            z = self.model.text_model(**inputs).pooler_output
            if self.family == "clip":
                z = self.model.text_projection(z)
            outs.append(z.float())
        return torch.cat(outs)

    @torch.no_grad()
    def text_classifier(self, classnames: list[str], prompt_set: str = "ensemble8", templates=None) -> torch.Tensor:
        """(C, D) L2-normalised class embeddings: mean of the normalised embeddings of each class's prompts."""
        rows = []
        for c in classnames:
            prompts = [t.format(c) for t in templates] if templates else prompts_for(prompt_set, c)
            e = F.normalize(self.encode_text(prompts), dim=-1).mean(0)
            rows.append(F.normalize(e, dim=-1))
        return torch.stack(rows)


def load_backbone(key: str, num_classes: int = 0):
    import timm

    return timm.create_model(BACKBONES[key], pretrained=True, num_classes=num_classes)


class CLIPClassifier(nn.Module):
    """CLIP image encoder + cosine classifier initialised from the zero-shot text classifier.

    logits = s * normalize(f(x)) @ W^T + b, with W = text embeddings and s = CLIP's logit scale at init,
    so at step 0 the model is exactly the zero-shot classifier."""

    def __init__(self, vlm: VLM, text_weights: torch.Tensor):
        super().__init__()
        assert vlm.family == "clip"
        self.vision = vlm.model.vision_model
        self.proj = vlm.model.visual_projection
        self.head = nn.Linear(text_weights.shape[1], text_weights.shape[0])
        with torch.no_grad():
            self.head.weight.copy_(text_weights)
            self.head.bias.zero_()
        self.register_buffer("scale", torch.tensor(vlm.logit_scale))

    def embed(self, x, **kw):
        out = self.vision(pixel_values=x, **kw)
        return F.normalize(self.proj(out.pooler_output), dim=-1), out

    def forward(self, x):
        z, _ = self.embed(x)
        return self.scale * self.head(z)
