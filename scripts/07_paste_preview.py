"""Lab 10 - Look at background replacement before training with it (owner: AH).
  python scripts/07_paste_preview.py --n 12
Writes outputs/figures/paste_examples.jpg: original | mask | pasted, for n training leaves.
Check that the mask follows the leaf and that the pasted leaf is not cut off.
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from src.common import OUTPUTS, SPLIT_FILES, data_root, read_csv
from src.data import leaf_mask, load_rgb, paste_on_texture, texture_files


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root")
    ap.add_argument("--dtd-root")
    args = ap.parse_args()
    root, s = data_root(args.data_root), 256
    textures = texture_files(args.dtd_root or root / "dtd")
    rows = [r for r in read_csv(SPLIT_FILES["pv_train"]) if r["seg_path"]]
    rng = random.Random(args.seed)
    chosen = rng.sample(rows, min(args.n, len(rows)))
    sheet = Image.new("RGB", (3 * s, len(chosen) * s), "white")
    for n, r in enumerate(chosen):
        img = load_rgb(root / r["path"])
        mask = leaf_mask(root / r["seg_path"], img.size)
        comp, _ = paste_on_texture(img, mask, load_rgb(rng.choice(textures)), rng, out_size=s)
        for c, tile in enumerate([img, mask.convert("RGB"), comp]):
            sheet.paste(tile.resize((s, s)), (c * s, n * s))
    (OUTPUTS / "figures").mkdir(parents=True, exist_ok=True)
    sheet.save(OUTPUTS / "figures" / "paste_examples.jpg", quality=88)
    print("wrote", OUTPUTS / "figures" / "paste_examples.jpg")


if __name__ == "__main__":
    main()
