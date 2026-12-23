"""What does the demo say for the example photos in demo_examples/? The class is part of each file name.

  python scripts/43_demo_photos.py --run r50_strong_bg_s0
Writes outputs/tables/demo_photos.{csv,md}. Too few photos for a score: it only documents the demo.
"""
import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from app import Predictor
from src.common import OUTPUTS, load_class_map, pretty_name, write_table
from src.data import load_rgb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="r50_strong_bg_s0")
    args = ap.parse_args()
    demo, pretty, table = Predictor(args.run), {r["name"]: pretty_name(r) for r in load_class_map()}, []
    for f in sorted((REPO / "demo_examples").glob("*.jpg")):
        true = pretty[re.sub(r"^(LAB_)?\d+_", "", f.stem)]
        scores, _, _ = demo(load_rgb(f))
        ranked = sorted(scores, key=scores.get, reverse=True)
        table.append({"photo": f.name, "source": "lab test" if f.name.startswith("LAB_") else "internet",
                      "true": true, "predicted": ranked[0], "confidence": round(float(scores[ranked[0]]), 3),
                      "right": int(ranked[0] == true), "in_top_5": int(true in ranked[:5])})
    write_table(OUTPUTS / "tables" / "demo_photos", table)
    for s in ("internet", "lab test"):
        t = [r for r in table if r["source"] == s]
        print(f"{s}: {sum(r['right'] for r in t)} of {len(t)} right, {sum(r['in_top_5'] for r in t)} in the top five")


if __name__ == "__main__":
    main()
