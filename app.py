"""Lab 17 - Gradio demo: INT8 ONNX model on CPU + Grad-CAM from the FP32 model (owner: MA).

  python app.py --run r50_strong_bg_s0            # local: open http://127.0.0.1:7860
  python app.py --run r50_strong_bg_s0 --share    # Colab: prints a public gradio.live link
Put your own unseen test photos in demo_examples/ to show them as one-click examples.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.common import ARTIFACTS, load_class_map, pretty_name
from src.data import eval_transform
from src.gradcam import GradCAM, last_conv_layer, overlay
from src.model import load_model

DISCLAIMER = ("*First check only, not a diagnosis.* The model knows 27 crop/condition classes "
              "(13 crops) and was trained on lab photos only. Ask an agricultural expert "
              "before treating plants.")


class Predictor:
    def __init__(self, run: str, int8: str = "int8", threshold: float = 0.5,
                 runs_root=ARTIFACTS / "runs"):
        self.labels = [pretty_name(r) for r in load_class_map()]
        onnx_path = ARTIFACTS / "onnx" / f"{run}_{int8}.onnx"
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.model, meta = load_model(Path(runs_root) / run / "model.pt", "cpu")
        self.tf = eval_transform(meta["img_size"])
        self.cam = GradCAM(self.model, last_conv_layer(self.model))
        self.threshold = threshold

    def __call__(self, image):
        if image is None:
            return {}, None, "Upload or take a photo of one leaf."
        image = image.convert("RGB")
        x = self.tf(image)[None]
        t0 = time.perf_counter()
        logits = self.session.run(None, {"input": x.numpy()})[0][0]      # INT8 on CPU
        ms = (time.perf_counter() - t0) * 1000
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        top = int(probs.argmax())
        heat, p32 = self.cam(x)                     # FP32 model: heat map for its own answer
        top32 = int(p32[0].argmax())
        lines = [f"**Prediction (INT8):** {self.labels[top]}, {probs[top]:.0%} "
                 f"({ms:.0f} ms on CPU)"]
        if top32 != top:
            lines.append(f"**Note:** the FP32 model says {self.labels[top32]} "
                         f"({p32[0, top32]:.0%}); the heat map explains the FP32 answer.")
        if probs[top] < self.threshold:
            lines.append(f"**Low confidence (< {self.threshold:.0%}).** The photo may show "
                         "a crop or disease outside the 27 classes, or several leaves. "
                         "Try a close-up of a single leaf.")
        lines.append(DISCLAIMER)
        shown = image.copy()
        shown.thumbnail((512, 512))
        big = Image.fromarray((heat[0] * 255).astype(np.uint8)).resize(shown.size)
        scores = {self.labels[i]: float(probs[i]) for i in np.argsort(-probs)[:5]}
        return scores, overlay(shown, np.asarray(big) / 255.0), "\n\n".join(lines)


def build_ui(predictor: Predictor):
    import gradio as gr
    with gr.Blocks(title="Leaf disease first check") as demo:
        gr.Markdown("# Leaf disease first check\nUpload or photograph **one leaf** of apple, "
                    "bell pepper, blueberry, cherry, corn, grape, peach, potato, raspberry, "
                    "soybean, squash, strawberry or tomato.")
        with gr.Row():
            inp = gr.Image(type="pil", sources=["upload", "webcam", "clipboard"],
                           label="Leaf photo")
            cam = gr.Image(label="Grad-CAM (FP32 model): where the model looked")
        with gr.Row():
            scores = gr.Label(num_top_classes=5, label="Top-5 classes (INT8 model)")
            info = gr.Markdown()
        gr.Button("Diagnose", variant="primary").click(predictor, inp, [scores, cam, info])
        examples = sorted(str(p) for p in Path("demo_examples").glob("*")
                          if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if examples:
            gr.Examples([[e] for e in examples], inputs=inp)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="r50_strong_bg_s0")
    ap.add_argument("--int8", default="int8", choices=["int8", "int8pc"])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build_ui(Predictor(args.run, args.int8, args.threshold)).launch(share=args.share,
                                                                    server_port=args.port)
