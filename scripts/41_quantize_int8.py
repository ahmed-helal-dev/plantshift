"""Lab 15b - Static INT8 quantization with ONNX Runtime (owner: AA).

Static quantization needs the range of every activation, so it runs the FP32 model on
calibration images first. Those come from the PlantVillage VALIDATION split, never from
a test set. --per-channel (one scale per output channel) is the planned fallback if INT8
loses more than 0.02 macro-F1 on validation.
  python scripts/41_quantize_int8.py --run r50_strong_bg_s0
  python scripts/41_quantize_int8.py --run r50_strong_bg_s0 --per-channel
Writes artifacts/onnx/<run>_int8.onnx (or _int8pc.onnx with --per-channel)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from src.common import ARTIFACTS, SPLIT_FILES, data_root, pick, read_csv
from src.data import eval_transform, load_rgb


class ValReader(CalibrationDataReader):
    """Feeds batches of preprocessed validation images to the calibrator."""

    def __init__(self, paths, root, size, batch=8):
        tf = eval_transform(size)
        arrays = [tf(load_rgb(root / p)).numpy() for p in paths]
        self.batches = iter([{"input": np.stack(arrays[i:i + batch])}
                             for i in range(0, len(arrays), batch)])

    def get_next(self):
        return next(self.batches, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="r50_strong_bg_s0")
    ap.add_argument("--n-calib", type=int, default=300)
    ap.add_argument("--per-channel", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root")
    args = ap.parse_args()
    onnx_dir = ARTIFACTS / "onnx"
    meta = json.loads((onnx_dir / f"{args.run}_meta.json").read_text())
    fp32 = onnx_dir / f"{args.run}_fp32.onnx"
    prep = onnx_dir / f"{args.run}_prep.onnx"
    out = onnx_dir / f"{args.run}_{'int8pc' if args.per_channel else 'int8'}.onnx"
    quant_pre_process(str(fp32), str(prep))               # fold/optimize graph + shapes
    val = read_csv(SPLIT_FILES["pv_val"])
    paths = [val[i]["path"] for i in pick(range(len(val)), args.n_calib, args.seed)]
    reader = ValReader(paths, data_root(args.data_root), meta["img_size"])
    quantize_static(str(prep), str(out), reader, quant_format=QuantFormat.QDQ,
                    per_channel=args.per_channel, activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8)
    print(f"Saved {out}: {out.stat().st_size / 2**20:.1f} MB "
          f"(FP32: {fp32.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
