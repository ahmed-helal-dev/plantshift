"""Grad-CAM (Selvaraju et al., ICCV 2017) for a CNN classifier.

For class c and feature maps A_k of the chosen layer:
    w_k = mean over pixels of d score_c / d A_k
    cam = ReLU( sum_k w_k * A_k ), upsampled to the image size and scaled to [0, 1].
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model.eval()
        self.acts = self.grads = None
        self.handle = layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.acts = output                                   # feature maps A_k
        if output.requires_grad:                             # only when computing a CAM
            output.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x: torch.Tensor, target=None):
        """x: normalized batch [B,3,H,W]. target: class ids (default: predicted class).
        Returns (cams [B,H,W] in [0,1], probabilities [B,K])."""
        with torch.enable_grad():
            logits = self.model(x)
            if target is None:
                target = logits.argmax(1)
            self.model.zero_grad(set_to_none=True)
            logits.gather(1, target.view(-1, 1)).sum().backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(1, keepdim=True)).detach()
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / cam.flatten(1).amax(1).clamp_min(1e-8).view(-1, 1, 1)
        return cam.cpu().numpy(), logits.detach().softmax(1).cpu().numpy()

    def remove(self):
        self.handle.remove()


def last_conv_layer(model: torch.nn.Module) -> torch.nn.Module:
    """The last convolutional stage (layer4 in ResNets), the layer Grad-CAM was designed for."""
    if hasattr(model, "layer4"):
        return model.layer4
    raise ValueError("Pick the last convolutional block of this architecture by hand")


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a jet-coloured heat map over the image (both at the CAM's resolution)."""
    from matplotlib import colormaps
    base = np.asarray(img.convert("RGB").resize(cam.shape[::-1]), dtype=np.float32) / 255
    heat = colormaps["jet"](cam)[..., :3]
    mixed = ((1 - alpha) * base + alpha * heat).clip(0, 1)
    return Image.fromarray((mixed * 255).astype(np.uint8))
