"""Per-class F1 of two runs on one split, drawn as a dot plot (one column wide).
  python scripts/23_compare_per_class.py --split pv_val_paste \\
      --runs "Plain=r50_plain_3ep_s0" "Both steps=r50_strong_bg_3ep_s0"
Writes outputs/figures/compare_<split>.png and outputs/tables/compare_<split>.{csv,md}
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common import OUTPUTS, load_class_map, load_preds, pretty_name, write_table
from src.metrics import per_class

STYLE = [("#eb6834", "o", "white"), ("#2a78d6", "o", "#2a78d6")]   # open dot, filled dot


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="pv_val_paste")
    ap.add_argument("--runs", nargs=2, required=True, help="two 'Label=run name' pairs")
    args = ap.parse_args()
    names, f1 = [pretty_name(r).replace(": ", " ") for r in load_class_map()], {}
    for item in args.runs:
        label, _, run = item.partition("=")
        d = load_preds(run, args.split)
        f1[label] = per_class(d["y"], d["probs"].argmax(1), len(names))[2]
    a, b = f1.values()
    write_table(OUTPUTS / "tables" / f"compare_{args.split}",
                [{"class": n, **{k: float(v[i]) for k, v in f1.items()}, "change": float(b[i] - a[i])}
                 for i, n in enumerate(names)])
    order = np.argsort(a)[::-1]                               # weakest plain class on top
    plt.rcParams["font.family"] = "Times New Roman"
    fig, ax = plt.subplots(figsize=(3.5, 3.9))
    y = np.arange(len(names))
    ax.hlines(y, np.minimum(a, b)[order], np.maximum(a, b)[order], color="#c3c2b7", lw=1.2, zorder=1)
    for (label, v), (color, marker, face) in zip(f1.items(), STYLE):
        ax.plot(v[order], y, marker, ms=4.2, mec=color, mfc=face, mew=1.1, ls="none", label=label, zorder=2)
    ax.set_yticks(y, [names[i] for i in order], fontsize=7)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.tick_params(axis="x", labelsize=7, length=2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e5e0", lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("F1 on validation photos with pasted backgrounds" if args.split == "pv_val_paste"
                  else "F1 on PlantDoc field photos" if args.split == "pd_test" else f"F1 on {args.split}",
                  fontsize=7.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, fontsize=7.5, frameon=False,
              handletextpad=0.2, columnspacing=1.5, borderpad=0.1)
    fig.tight_layout(pad=0.3)
    out = OUTPUTS / "figures" / f"compare_{args.split}.png"
    fig.savefig(out, dpi=400)
    print("wrote", out)


if __name__ == "__main__":
    main()
