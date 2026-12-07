"""Lab 8 - Example figure for the reports: one lab and one field image for six classes.
  python scripts/06_example_grid.py --classes 0 8 13 19 21 25
Writes outputs/figures/examples.png. Blur any face before the figure is published.
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common import OUTPUTS, SPLIT_FILES, data_root, load_class_map, pretty_name, read_csv
from src.data import load_rgb


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", type=int, nargs="+", default=[0, 8, 13, 19, 21, 25])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root")
    args = ap.parse_args()
    root, names = data_root(args.data_root), [pretty_name(r) for r in load_class_map()]
    sets = [("PlantVillage (lab)", read_csv(SPLIT_FILES["pv_train"])),
            ("PlantDoc (field)", read_csv(SPLIT_FILES["pd_test"]))]
    fig, ax = plt.subplots(2, len(args.classes), figsize=(2 * len(args.classes), 4.6))
    for j, k in enumerate(args.classes):
        for i, (title, rows) in enumerate(sets):
            r = random.Random(args.seed + k).choice([r for r in rows if int(r["label"]) == k])
            ax[i, j].imshow(load_rgb(root / r["path"]))
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
            if j == 0:
                ax[i, j].set_ylabel(title)
        ax[0, j].set_title(names[k], fontsize=8)
    (OUTPUTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUTS / "figures" / "examples.png", dpi=200, bbox_inches="tight")
    print("wrote", OUTPUTS / "figures" / "examples.png")


if __name__ == "__main__":
    main()
