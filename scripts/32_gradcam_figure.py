"""Figure for the Grad-CAM check: the same pasted leaves, seen by the plain and the final model.

Shows four of the 300 leaves that '30_gradcam.py auto' measures (number 1, 76, 151 and 226, same
composites), so the examples are not hand-picked.
  python scripts/32_gradcam_figure.py
Writes outputs/figures/gradcam_auto.png
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image, ImageDraw, ImageFont

from src.common import ARTIFACTS, OUTPUTS, SPLIT_FILES, data_root, get_device, pick, read_csv
from src.data import eval_transform, leaf_mask, load_rgb, paste_on_texture, texture_files
from src.gradcam import GradCAM, last_conv_layer, overlay
from src.model import load_model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plain", default="r50_plain_s0")
    ap.add_argument("--final", default="r50_strong_bg_s0")
    ap.add_argument("--n", type=int, default=300, help="same value as in '30_gradcam.py auto'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root")
    ap.add_argument("--dtd-root")
    a = ap.parse_args()
    root, dev, s, cols, left = data_root(a.data_root), get_device(), 224, 4, 92
    rows = [r for r in read_csv(SPLIT_FILES["pv_val"]) if r["seg_path"]]
    textures = texture_files(a.dtd_root or root / "dtd")
    photos = []
    for j in pick(range(len(rows)), a.n, a.seed)[::a.n // cols][:cols]:
        rng = random.Random(a.seed * 1_000_003 + j)       # the composite that 'auto' measured
        img = load_rgb(root / rows[j]["path"])
        mask = leaf_mask(root / rows[j]["seg_path"], img.size)
        photos.append(paste_on_texture(img, mask, load_rgb(textures[rng.randrange(len(textures))]), rng)[0])
    sheet = Image.new("RGB", (left + cols * (s + 6), 3 * (s + 6)), "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(24)
    for r, (label, run) in enumerate((("Photo", None), ("Plain", a.plain), ("Final", a.final))):
        draw.text((4, r * (s + 6) + s // 2 - 14), label, fill="black", font=font)
        if run:
            model, meta = load_model(ARTIFACTS / "runs" / run / "model.pt", dev)
            cam, tf = GradCAM(model, last_conv_layer(model)), eval_transform(meta["img_size"])
        for c, photo in enumerate(photos):
            tile = photo.resize((s, s))
            if run:
                with torch.enable_grad():
                    heat, _ = cam(tf(photo)[None].to(dev))
                tile = overlay(photo, heat[0]).resize((s, s))
            sheet.paste(tile, (left + c * (s + 6), r * (s + 6)))
        if run:
            cam.remove()
    out = OUTPUTS / "figures" / "gradcam_auto.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print("wrote", out.name, sheet.size)


if __name__ == "__main__":
    main()
