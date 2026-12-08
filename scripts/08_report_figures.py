"""Two small figures for the milestone report (one column wide).
  python scripts/08_report_figures.py
outputs/figures/lab_paste_field.png : four classes as lab photo, pasted lab photo, field photo
outputs/figures/wrong_labels.png    : four PlantDoc photos whose label is wrong (spot check)
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import ImageOps

from src.common import OUTPUTS, SPLITS, data_root, load_class_map, pretty_name, read_csv
from src.data import leaf_mask, load_rgb, paste_on_texture, texture_files

# class index -> spot-check id of the field photo (all marked ok in the spot check)
FIELD = {9: "09-3", 13: "13-9", 21: "21-4", 23: "23-2"}
WRONG = [("19-2", "cannabis leaf"), ("26-9", "squash-type leaf"), ("14-6", "tomato leaf"),
         ("16-8", "lacks potassium")]


def square(img, size=300):
    return ImageOps.fit(img, (size, size))


def grid(cells, col_names, path, height, top, row_names=None, below=None):
    plt.rcParams["font.family"] = "Times New Roman"
    fig, axes = plt.subplots(len(cells), len(cells[0]), figsize=(3.5, height), squeeze=False)
    for r, row in enumerate(cells):
        for c, img in enumerate(row):
            ax = axes[r][c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_names[c], fontsize=7, pad=2)
            if c == 0 and row_names:
                ax.set_ylabel(row_names[r], fontsize=7, labelpad=2)
            if below:
                ax.set_xlabel(below[c], fontsize=7, labelpad=2)
    fig.subplots_adjust(left=0.05 if row_names else 0.005, right=0.995,
                        bottom=0.13 if below else 0.005, top=top, wspace=0.03, hspace=0.03)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=400)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    root, cm = data_root(args.data_root), load_class_map()
    checked = {r["id"]: r for r in read_csv(SPLITS / "spot_check.csv")}
    train, textures = read_csv(SPLITS / "pv_train.csv"), texture_files(root / "dtd")
    rng, lab, pasted, field = random.Random(args.seed), [], [], []
    for k, spot_id in FIELD.items():
        row = rng.choice([r for r in train if int(r["label"]) == k])
        img = load_rgb(root / row["path"])
        mask = leaf_mask(root / row["seg_path"], img.size)
        lab.append(square(img))
        pasted.append(square(paste_on_texture(img, mask, load_rgb(rng.choice(textures)), rng,
                                              scale=(0.7, 0.9))[0]))
        field.append(square(load_rgb(root / checked[spot_id]["path"])))
    figs = OUTPUTS / "figures"
    grid([lab, pasted, field], [pretty_name(cm[k]).replace(": ", "\n") for k in FIELD],
         figs / "lab_paste_field.png", 2.85, 0.90, row_names=["Lab", "Lab, pasted", "Field"])
    grid([[square(load_rgb(root / checked[i]["path"])) for i, _ in WRONG]],
         [pretty_name(cm[int(checked[i]["label"])]).replace(": ", "\n") for i, _ in WRONG],
         figs / "wrong_labels.png", 1.28, 0.78, below=[why for _, why in WRONG])


if __name__ == "__main__":
    main()
