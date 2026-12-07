"""Lab 15a - Export the final PyTorch model to ONNX (FP32) and check it matches (owner: AA).
  python scripts/40_export_onnx.py --run r50_strong_bg_s0
Writes artifacts/onnx/<run>_fp32.onnx and artifacts/onnx/<run>_meta.json
"""
import argparse
import inspect
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.common import ARTIFACTS
from src.data import MEAN, STD
from src.model import load_model


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="r50_strong_bg_s0")
    ap.add_argument("--runs-root", default=str(ARTIFACTS / "runs"))
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    model, meta = load_model(Path(args.runs_root) / args.run / "model.pt", "cpu")
    out_dir = ARTIFACTS / "onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32 = out_dir / f"{args.run}_fp32.onnx"
    s = meta["img_size"]
    dummy = torch.randn(1, 3, s, s)
    kwargs = dict(input_names=["input"], output_names=["logits"], opset_version=args.opset,
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False                          # classic exporter, no extra packages
    torch.onnx.export(model, dummy, str(fp32), **kwargs)
    onnx.checker.check_model(str(fp32))

    x = torch.randn(4, 3, s, s)                           # same output as PyTorch?
    with torch.no_grad():
        ref = model(x).numpy()
    sess = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": x.numpy()})[0]
    print(f"max |PyTorch - ONNX| = {np.abs(ref - got).max():.2e} (should be < 1e-3)")
    (out_dir / f"{args.run}_meta.json").write_text(json.dumps(
        {"class_names": meta["class_names"], "img_size": s, "mean": MEAN, "std": STD}, indent=2))
    print("Saved", fp32, f"({fp32.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
