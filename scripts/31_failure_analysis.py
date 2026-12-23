"""Failure analysis of the final model.

sample : picks --n test errors with a fixed seed (the same errors 30_gradcam.py shows)
         and writes outputs/failures/failure_sheet.csv plus contact sheets. Fill in the
         'category' column (categories: see the manual) and a short note per error.
count  : counts the categories, and adds automatic statistics over ALL errors:
         wrong crop vs right crop / wrong condition, the most confused class pairs, the most
         predicted classes, and how often the model is right above a confidence limit.
fix    : compares the run with its test-time augmentation version ('21_evaluate.py --tta').
  python scripts/31_failure_analysis.py sample --run r50_strong_bg_s0
  python scripts/31_failure_analysis.py count  --run r50_strong_bg_s0
  python scripts/31_failure_analysis.py fix    --run r50_strong_bg_s0
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from src.common import (OUTPUTS, class_names, crop_index, data_root, load_preds, pick, read_csv,
                        write_csv, write_table)
from src.data import load_rgb

FA = OUTPUTS / "failures"


def sample(args, root):
    names, crop_of = class_names(), crop_index()
    pr = load_preds(args.run, args.split)
    y, probs = pr["y"], pr["probs"]
    pred = probs.argmax(1)
    errors = pick(np.nonzero(pred != y)[0], args.n, args.seed)
    rows = [{"id": f"E{n:02d}", "path": str(pr["paths"][i]), "true": names[y[i]],
             "pred": names[pred[i]], "conf": round(float(probs[i].max()), 3),
             "same_crop": int(crop_of[y[i]] == crop_of[pred[i]]), "category": "", "note": ""}
            for n, i in enumerate(errors)]
    FA.mkdir(parents=True, exist_ok=True)
    out = FA / "failure_sheet.csv"
    if out.exists() and not args.force:
        sys.exit(f"{out} exists (it may hold your categories). Use --force to overwrite.")
    write_csv(out, rows)
    size, cols = 240, 5
    for start in range(0, len(rows), 25):                 # 25 thumbnails per sheet
        chunk = rows[start:start + 25]
        sheet = Image.new("RGB", (cols * size, ((len(chunk) + cols - 1) // cols) * (size + 30)),
                          "white")
        draw = ImageDraw.Draw(sheet)
        for n, r in enumerate(chunk):
            x, y0 = (n % cols) * size, (n // cols) * (size + 30)
            img = load_rgb(root / r["path"])
            img.thumbnail((size - 4, size - 4))
            sheet.paste(img, (x + 2, y0 + 30))
            draw.text((x + 3, y0 + 1), f"{r['id']} T: {r['true']}", fill="darkgreen")
            draw.text((x + 3, y0 + 14), f"P: {r['pred']} ({r['conf']})", fill="darkred")
        sheet.save(FA / f"sheet_{start // 25 + 1}.jpg", quality=88)
    print(f"{len(rows)} errors -> {out}; look at {FA}/sheet_*.jpg and fill 'category'.")


def count(args):
    names, crop_of = class_names(), crop_index()
    rows = read_csv(FA / "failure_sheet.csv")
    cats = Counter(r["category"].strip().lower() or "(not filled)" for r in rows)
    table = [{"category": c, "count": n, "share": n / len(rows)} for c, n in cats.most_common()]
    write_table(OUTPUTS / "tables" / "failure_categories", table)
    fig, ax = plt.subplots(figsize=(6, 0.4 * len(table) + 1))
    ax.barh([t["category"] for t in table][::-1], [t["count"] for t in table][::-1])
    ax.set_xlabel(f"errors (of {len(rows)} inspected)")
    fig.tight_layout()
    (OUTPUTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUTS / "figures" / "failure_categories.png", dpi=200)

    pr = load_preds(args.run, args.split)                 # statistics over ALL errors
    y, pred = pr["y"], pr["probs"].argmax(1)
    wrong = pred != y
    cross = wrong & (crop_of[pred] != crop_of[y])
    print(f"All errors: {wrong.sum()} of {len(y)}; wrong crop: {cross.sum()} "
          f"({cross.sum() / max(1, wrong.sum()):.0%}); right crop, wrong condition: "
          f"{(wrong & ~cross).sum()}")
    pairs = Counter((names[t], names[p]) for t, p in zip(y[wrong], pred[wrong]))
    rank = (pr["probs"] > pr["probs"][np.arange(len(y)), y][:, None]).sum(1)     # 0 = right answer first
    write_table(OUTPUTS / "tables" / "failure_summary",
                [{"group": g, "errors": int(m.sum()), "right_answer_2nd_or_3rd": int((rank[m] <= 2).sum())}
                 for g, m in (("all errors", wrong), ("wrong crop", cross),
                              ("right crop, wrong condition", wrong & ~cross))])
    top = Counter(pred.tolist()).most_common(5)
    write_table(OUTPUTS / "tables" / "most_predicted",
                [{"class": names[c], "predicted": n, "labelled": int((y == c).sum())} for c, n in top])
    conf, right = pr["probs"].max(1), ~wrong
    write_table(OUTPUTS / "tables" / "confidence",
                [{"confidence_at_least": t, "share_of_photos": float((conf >= t).mean()),
                  "share_right": float(right[conf >= t].mean())} for t in (0.0, 0.5, 0.7, 0.9)])
    write_table(OUTPUTS / "tables" / "confused_pairs",
                [{"true": t, "predicted": p, "count": n} for (t, p), n in pairs.most_common(10)])
    for t in table:
        print(t)


def fix(args):
    """What did the attempted fix change? One row per group of photos."""
    crop_of = crop_index()
    a, b = load_preds(args.run, args.split), load_preds(args.run + "_tta", args.split)
    assert (a["paths"] == b["paths"]).all()
    y, before, after = a["y"], a["probs"].argmax(1), b["probs"].argmax(1)
    wrong, same = before != y, crop_of[before] == crop_of[y]
    groups = [("all photos", np.ones(len(y), bool)), ("wrong crop", wrong & ~same),
              ("right crop, wrong condition", wrong & same)]
    where = {str(p): i for i, p in enumerate(a["paths"])}
    for c, n in Counter(r["category"] for r in read_csv(FA / "failure_sheet.csv")).most_common():
        ids = [where[r["path"]] for r in read_csv(FA / "failure_sheet.csv") if r["category"] == c]
        groups.append((f"sample: {c}", np.isin(np.arange(len(y)), ids)))
    write_table(OUTPUTS / "tables" / "fix_tta",
                [{"group": g, "photos": int(m.sum()), "repaired": int((m & wrong & (after == y)).sum()),
                  "broken": int((m & ~wrong & (after != y)).sum())} for g, m in groups])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["sample", "count", "fix"])
    ap.add_argument("--run", default="r50_strong_bg_s0")
    ap.add_argument("--split", default="pd_test")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--data-root")
    args = ap.parse_args()
    if args.mode == "sample":
        sample(args, data_root(args.data_root))
    else:
        {"count": count, "fix": fix}[args.mode](args)


if __name__ == "__main__":
    main()
