"""Photo statistics quoted in the data card: black backgrounds, mask coverage, PlantDoc sizes.

A lab photo counts as "black background" when more than 10% of its pixels (at 64x64) are
almost black (brightest channel under 8). Mask coverage = share of the photo the leaf mask keeps.
  python scripts/09_photo_stats.py
Writes outputs/tables/photo_stats.{csv,md}
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from src.common import OUTPUTS, SPLITS, data_root, load_class_map, pretty_name, read_csv, write_table
from src.data import leaf_mask, load_rgb


def main():
    root = data_root()
    rows = [r for s in ("train", "val", "labtest") for r in read_csv(SPLITS / f"pv_{s}.csv")]

    def lab_stats(r):
        img = load_rgb(root / r["path"]).resize((64, 64))
        dark = (np.asarray(img).max(axis=2) < 8).mean()
        mask = (np.asarray(leaf_mask(root / r["seg_path"], img.size)) > 0).mean()
        return int(r["label"]), dark > 0.10, mask > 0.95

    with ThreadPoolExecutor(6) as pool:
        stats = np.array(list(pool.map(lab_stats, rows)), dtype=float)
    table = []
    for k, c in enumerate(load_class_map()):
        mine = stats[stats[:, 0] == k]
        table.append({"class": pretty_name(c), "lab_photos": len(mine),
                      "black_background": float(mine[:, 1].mean()),
                      "mask_over_95_percent": float(mine[:, 2].mean())})
    table.append({"class": "All", "lab_photos": len(stats), "black_background": float(stats[:, 1].mean()),
                  "mask_over_95_percent": float(stats[:, 2].mean())})
    write_table(OUTPUTS / "tables" / "photo_stats", table)
    sizes = []
    for r in read_csv(SPLITS / "pd_test.csv"):
        with Image.open(root / r["path"]) as img:
            sizes.append(img.size)
    sizes = np.array(sizes)
    print(f"All lab photos: mask over 95% in {stats[:, 2].mean():.1%}")
    print(f"PlantDoc: median long side {np.median(sizes.max(1)):.0f} px, "
          f"widths {sizes[:, 0].min()} to {sizes[:, 0].max()} px")


if __name__ == "__main__":
    main()
