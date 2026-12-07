"""Labs 7, 10, 14 - Score a trained model on one or more splits and save its predictions.

  python scripts/21_evaluate.py --run r50_plain_s0 --splits pv_val pv_val_paste
  python scripts/21_evaluate.py --run r50_plain_s0 --splits pv_labtest pd_test
  python scripts/21_evaluate.py --run r50_strong_bg_s0 --splits pd_test --tta   # a fix
Predictions go to artifacts/preds/<run>[_tta]__<split>.npz (the input of 22_aggregate.py).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from src.common import ARTIFACTS, OUTPUTS, crop_index, data_root, save_preds
from src.data import eval_transform, split_dataset, texture_files
from src.engine import predict
from src.hashing import verify_frozen
from src.metrics import summarize
from src.model import load_model


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name under --runs-root")
    ap.add_argument("--runs-root", default=str(ARTIFACTS / "runs"))
    ap.add_argument("--splits", nargs="+", default=["pv_val", "pv_val_paste"])
    ap.add_argument("--tta", action="store_true", help="average flips and crops")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--data-root")
    ap.add_argument("--dtd-root")
    args = ap.parse_args()
    root = data_root(args.data_root)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_model(Path(args.runs_root) / args.run / "model.pt", dev)
    tag = args.run + ("_tta" if args.tta else "")
    if any(s in ("pd_test", "pd_rest", "pv_labtest") for s in args.splits):
        verify_frozen()                                   # never score a changed test set
        print("Test split: report this number, do NOT change anything because of it.")
    results = {}
    for split in args.splits:
        textures = texture_files(args.dtd_root or root / "dtd") if split == "pv_val_paste" else []
        ds = split_dataset(split, root, eval_transform(meta["img_size"]), textures)
        dl = DataLoader(ds, args.batch_size, num_workers=args.workers)
        probs, y = predict(model, dl, dev, tta=args.tta)
        save_preds(tag, split, probs, y, [r["path"] for r in ds.rows])
        results[split] = summarize(y, probs, crop_index())
        print(split, {m: round(v, 4) for m, v in results[split].items()})
    out = OUTPUTS / "metrics" / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**old, **results}, indent=2))


if __name__ == "__main__":
    main()
