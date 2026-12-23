"""Figure with example errors: the FIRST photo of each cause in failure_sheet.csv, so they are not hand-picked.

  python scripts/33_failure_figure.py
Writes outputs/figures/failure_examples.png
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.common import OUTPUTS, data_root, load_class_map, pretty_name, read_csv
from src.data import load_rgb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root")
    ap.add_argument("--extra", default="E33", help="one more photo in the last place (used in the report's text)")
    a = ap.parse_args()
    root, s, text_h, cols = data_root(a.data_root), 420, 122, 4
    pretty = {r["name"]: pretty_name(r).replace(": ", " ") for r in load_class_map()}
    rows = read_csv(OUTPUTS / "failures" / "failure_sheet.csv")
    causes = [c for c, _ in Counter(r["category"] for r in rows).most_common(7)]
    shown = [next(r for r in rows if r["category"] == c) for c in causes]
    shown += [r for r in rows if r["id"] == a.extra and r not in shown]
    bold, font = ImageFont.load_default(29), ImageFont.load_default(26)
    sheet = Image.new("RGB", (cols * (s + 14) - 14, (len(shown) + cols - 1) // cols * (s + text_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(shown):
        x, y = i % cols * (s + 14), i // cols * (s + text_h)
        sheet.paste(ImageOps.fit(load_rgb(root / r["path"]), (s, s)), (x, y))
        draw.text((x, y + s + 4), r["category"], fill="black", font=bold)
        draw.text((x, y + s + 40), f"Label: {pretty[r['true']]}", fill="#1f4d36", font=font)
        draw.text((x, y + s + 73), f"Model: {pretty[r['pred']]}", fill="#b94e24", font=font)
    out = OUTPUTS / "figures" / "failure_examples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print("wrote", out.name, sheet.size, [r["id"] for r in shown])


if __name__ == "__main__":
    main()
