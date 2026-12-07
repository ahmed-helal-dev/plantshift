"""Building, saving and loading the classifier (ResNet-50 from timm by default)."""
from __future__ import annotations

import timm
import torch


def build_model(arch: str = "resnet50", num_classes: int = 27, pretrained: bool = True,
                linear_probe: bool = False) -> torch.nn.Module:
    """ImageNet-pretrained backbone with a new last layer sized to our classes."""
    model = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)
    if linear_probe:                                  # A3: freeze all but the last layer
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    return model


def save_model(path, model: torch.nn.Module, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_model(path, device="cpu"):
    """Load a model.pt written by 20_train.py. Returns (model in eval mode, meta dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)   # our own file
    meta = ckpt["meta"]
    model = build_model(meta["arch"], len(meta["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), meta
