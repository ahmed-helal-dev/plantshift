"""Lab 4 - Label spot check of the PlantDoc test set (owner: MA).

sample    : draws --per-class test images per class with a fixed seed and writes
            splits/spot_check.csv (fill in verdict = ok / wrong / unsure, and a note),
            splits/fewshot_train.csv (the same images, for the few-shot fallback),
            splits/pd_rest.csv (all other test images) and one contact sheet per class
            in outputs/spot_check/.
summarize : counts the verdicts per class for the data card.
  python scripts/04_spot_check.py sample
  python scripts/04_spot_check.py summarize
"""
import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw

from src.common import OUTPUTS, SPLITS, class_names, data_root, read_csv, write_csv, write_table
from src.data import load_rgb


def contact_sheet(paths, root, captions, cols=5, size=220) -> Image.Image:
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, rows * (size + 18)), "white")
    draw = ImageDraw.Draw(sheet)
    for n, (p, cap) in enumerate(zip(paths, captions)):
        x, y = (n % cols) * size, (n // cols) * (size + 18)
        img = load_rgb(root / p)
        img.thumbnail((size - 4, size - 4))
        sheet.paste(img, (x + 2, y + 18))
        draw.text((x + 4, y + 2), cap, fill="black")
    return sheet


def sample(args, root):
    out_csv = SPLITS / "spot_check.csv"
    if out_csv.exists() and not args.force:
        sys.exit("splits/spot_check.csv exists (it may already hold verdicts). Use --force.")
    names = class_names()
    by_class = defaultdict(list)
    for r in read_csv(SPLITS / "pd_test.csv"):
        by_class[int(r["label"])].append(r)
    rng, chosen = random.Random(args.seed), []
    for k in sorted(by_class):
        rows = sorted(by_class[k], key=lambda r: r["path"])
        picked = rng.sample(rows, min(args.per_class, len(rows)))
        chosen += [{"id": f"{k:02d}-{n}", "path": r["path"], "label": k, "class": names[k],
                    "verdict": "", "note": ""} for n, r in enumerate(picked)]
        sheet = contact_sheet([r["path"] for r in picked], root,
                              [f"{k:02d}-{n}" for n in range(len(picked))])
        (OUTPUTS / "spot_check").mkdir(parents=True, exist_ok=True)
        sheet.save(OUTPUTS / "spot_check" / f"{k:02d}_{names[k]}.jpg", quality=85)
    write_csv(out_csv, chosen)
    picked_paths = {r["path"] for r in chosen}
    write_csv(SPLITS / "fewshot_train.csv", chosen, ["path", "label"])
    write_csv(SPLITS / "pd_rest.csv",
              [r for r in read_csv(SPLITS / "pd_test.csv") if r["path"] not in picked_paths],
              ["path", "label"])
    print(f"{len(chosen)} images to check. Open outputs/spot_check/*.jpg and fill in "
          "the verdict column of splits/spot_check.csv")


def summarize(args):
    rows = read_csv(SPLITS / "spot_check.csv")
    blank = [r["id"] for r in rows if r["verdict"].strip() == ""]
    if blank:
        print(f"WARNING: {len(blank)} images have no verdict yet, e.g. {blank[:5]}")
    counts = defaultdict(Counter)
    for r in rows:
        counts[r["class"]][r["verdict"].strip().lower() or "blank"] += 1
    table = [{"class": c, "checked": sum(v.values()), "ok": v["ok"], "wrong": v["wrong"],
              "unsure": v["unsure"]} for c, v in counts.items()]
    table.append({"class": "TOTAL", **{k: sum(t[k] for t in table)
                                       for k in ("checked", "ok", "wrong", "unsure")}})
    write_table(OUTPUTS / "tables" / "spot_check_summary", table)
    print(table[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["sample", "summarize"])
    ap.add_argument("--data-root")
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=433)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sample(args, data_root(args.data_root)) if args.mode == "sample" else summarize(args)


if __name__ == "__main__":
    main()
