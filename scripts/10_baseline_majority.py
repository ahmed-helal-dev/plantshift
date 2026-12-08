"""Trivial baseline: always predict the most frequent training class.
  python scripts/10_baseline_majority.py                                   # validation only
  python scripts/10_baseline_majority.py --splits pv_val pv_labtest pd_test   # final tables
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.common import SPLIT_FILES, class_names, crop_index, read_csv, save_preds
from src.hashing import check_before_test
from src.metrics import summarize


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["pv_val"])
    args = ap.parse_args()
    check_before_test(args.splits)
    names, k = class_names(), len(class_names())
    train_labels = [int(r["label"]) for r in read_csv(SPLIT_FILES["pv_train"])]
    majority = int(np.bincount(train_labels, minlength=k).argmax())
    print("Majority class:", names[majority])
    for split in args.splits:
        rows = read_csv(SPLIT_FILES[split])
        y = np.array([int(r["label"]) for r in rows])
        probs = np.zeros((len(rows), k), np.float32)
        probs[:, majority] = 1.0                       # all mass on one class
        save_preds("majority", split, probs, y, [r["path"] for r in rows])
        print(split, {m: round(v, 4) for m, v in summarize(y, probs, crop_index()).items()})


if __name__ == "__main__":
    main()
