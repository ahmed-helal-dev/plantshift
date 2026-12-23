"""FP32 vs INT8 on CPU: file size, latency at batch size 1, macro-F1.
  python scripts/42_benchmark.py --run r50_strong_bg_s0 --splits pv_val pd_test
Predictions are saved as <run>_onnx_fp32__<split>.npz and <run>_onnx_int8__<split>.npz,
the table as outputs/tables/edge.{csv,md}. Run it on the laptop CPU you report.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnxruntime as ort
from torch.utils.data import DataLoader

from src.common import ARTIFACTS, OUTPUTS, class_names, data_root, save_preds, write_table
from src.data import eval_transform, split_dataset
from src.hashing import check_before_test
from src.metrics import bootstrap, macro_f1


def session(path, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads                   # 0 = ONNX Runtime default
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def latency_ms(sess, size, runs, warmup=20):
    x = np.random.default_rng(0).standard_normal((1, 3, size, size)).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times)), float(np.percentile(times, 95))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="r50_strong_bg_s0")
    ap.add_argument("--int8", default="int8", choices=["int8", "int8pc"])
    ap.add_argument("--splits", nargs="+", default=["pv_val", "pd_test"])
    ap.add_argument("--n-latency", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--data-root")
    args = ap.parse_args()
    check_before_test(args.splits)
    onnx_dir, k = ARTIFACTS / "onnx", len(class_names())
    meta = json.loads((onnx_dir / f"{args.run}_meta.json").read_text())
    size, root = meta["img_size"], data_root(args.data_root)
    models = {"fp32": onnx_dir / f"{args.run}_fp32.onnx",
              args.int8: onnx_dir / f"{args.run}_{args.int8}.onnx"}
    table, top1 = [], {}
    for variant, path in models.items():
        sess = session(path, args.threads)
        mean_ms, p95_ms = latency_ms(sess, size, args.n_latency)
        row = {"model": f"{args.run} {variant.upper()} (ONNX Runtime)",
               "size_mb": round(path.stat().st_size / 2**20, 1),
               "latency_mean_ms": round(mean_ms, 1), "latency_p95_ms": round(p95_ms, 1)}
        for split in args.splits:
            ds = split_dataset(split, root, eval_transform(size))
            logits, ys = [], []
            for x, y, _ in DataLoader(ds, batch_size=32, num_workers=2):
                logits.append(sess.run(None, {"input": x.numpy()})[0])
                ys.append(y.numpy())
            z, y = np.concatenate(logits), np.concatenate(ys)
            probs = np.exp(z - z.max(1, keepdims=True))
            probs /= probs.sum(1, keepdims=True)
            save_preds(f"{args.run}_onnx_{variant}", split, probs, y, [r["path"] for r in ds.rows])
            pred = probs.argmax(1)
            top1[(variant, split)] = pred
            (lo, hi), _ = bootstrap(lambda i: macro_f1(y[i], pred[i], k), len(y))
            row[f"{split}_macro_f1"] = round(macro_f1(y, pred, k), 4)
            row[f"{split}_ci95"] = f"[{lo:.3f}, {hi:.3f}]"
        table.append(row)
    agree = [{"split": s, "same_class": float((top1[("fp32", s)] == top1[(args.int8, s)]).mean())}
             for s in args.splits]                        # how often do the two give the same class?
    write_table(OUTPUTS / "tables" / "int8_agreement", agree)
    print("same class as FP32:", agree)
    write_table(OUTPUTS / "tables" / "edge", table)
    print(f"CPU: {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores")
    for r in table:
        print(r)
    if "pv_val" in args.splits:
        drop = table[0]["pv_val_macro_f1"] - table[1]["pv_val_macro_f1"]
        print(f"INT8 loses {drop:.4f} macro-F1 on validation. "
              + ("Rule from the proposal: > 0.02, so re-run 41 with --per-channel."
                 if drop > 0.02 else "Within the 0.02 budget."))


if __name__ == "__main__":
    main()
