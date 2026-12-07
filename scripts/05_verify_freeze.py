"""Lab 3 - Check that the frozen test sets are unchanged. Run it before every final
evaluation and before submitting (owner: AH).
  python scripts/05_verify_freeze.py              # file lists and their SHA-256
  python scripts/05_verify_freeze.py --content    # also re-hash every image file
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import data_root
from src.hashing import verify_frozen


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root")
    ap.add_argument("--content", action="store_true")
    args = ap.parse_args()
    frozen = verify_frozen(data_root(args.data_root) if args.content else None)
    for fname, info in frozen.items():
        print(f"OK  {fname}: {info['n_images']} images, frozen {info['frozen_on']}, "
              f"SHA-256 {info['list_sha256']}")


if __name__ == "__main__":
    main()
