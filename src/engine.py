"""Prediction loop shared by training (validation), evaluation and Grad-CAM."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def tta_views(x: torch.Tensor) -> list[torch.Tensor]:
    """Test-time augmentation: the image, its mirror, and five 80% crops resized back."""
    _, _, h, w = x.shape
    ch, cw = int(h * 0.8), int(w * 0.8)
    views = [x, torch.flip(x, dims=[3])]
    for top, left in [(0, 0), (0, w - cw), (h - ch, 0), (h - ch, w - cw),
                      ((h - ch) // 2, (w - cw) // 2)]:
        crop = x[:, :, top:top + ch, left:left + cw]
        views.append(F.interpolate(crop, size=(h, w), mode="bilinear", align_corners=False))
    return views


@torch.no_grad()
def predict(model, loader, device, tta: bool = False):
    """Return (probabilities [N, K], true labels [N]) in the loader's order."""
    device = torch.device(device)
    model.eval()
    all_probs, all_y = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        views = tta_views(x) if tta else [x]
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=device.type == "cuda"):
            probs = sum(model(v).float().softmax(1) for v in views) / len(views)
        all_probs.append(probs.cpu().numpy())
        all_y.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(all_y)
