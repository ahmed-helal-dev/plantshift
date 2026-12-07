# Model card: PlantShift ResNet-50 v1.0 ([date])

Replace every [bracket]. Every number must match the final report.

**Model details.** ResNet-50 (timm `resnet50`, ImageNet-pretrained), last layer replaced by a
27-class layer, fine-tuned end to end in PyTorch [version] on a Colab T4 GPU: 10 epochs,
224x224, AdamW (lr 3e-4, weight decay 0.05), 1-epoch warm-up + cosine schedule, label
smoothing 0.1, class-balanced sampling, batch 64, mixed precision. Gap reduction: strong
augmentation + background replacement (DTD textures, p = 0.8). Training time [x] min per
seed. Size: FP32 [x] MB, INT8 ONNX [x] MB. Weights: [link].

**Intended use.** A first check for farmers and home gardeners photographing one leaf of one
of the 13 supported crops, with the result reviewed by a person. **Out of scope:** treatment
decisions without an expert, crops or diseases outside the 27 classes, whole-plant or fruit
photos, any automated spraying.

**Training and evaluation data.** See DATA_CARD.md. Training: PlantVillage train split only.
Model selection: PlantVillage validation (plain and pasted backgrounds). Test: frozen
PlantDoc field set ([n] images, out-of-distribution) and PlantVillage lab test.

**Metrics and decision threshold.** Primary: macro-F1 on PlantDoc (imbalanced classes).
Also top-1/top-3 accuracy, crop-level accuracy, per-class F1, ECE, lab-to-field gap.
Demo: INT8 model; a prediction under 50% confidence is shown with a low-confidence warning.

**Results.** PlantDoc macro-F1 [x] ± [x] (3 seeds; 95% bootstrap CI [x]-[x]) vs. [x] for CLIP
zero-shot and [x] for the plain fine-tuned ResNet-50. Lab test macro-F1 [x]; gap [x].
Best/worst classes: [..]. INT8: macro-F1 [x] vs FP32 [x], latency [x] ms vs [x] ms on [CPU].

**Failure modes** ([n] errors reviewed). [category] ([n]), [category] ([n]), ...
Grad-CAM: [x]% of errors of the plain model peak on the background vs [x]% for the final model.

**Ethical considerations and risks.** A wrong "healthy" can let a disease spread; a wrong
disease can lead to unnecessary pesticide use and cost. Performance is unequal across classes
([worst class] F1 [x]) and untested on Kuwaiti field photos. Mitigation: top-5 list,
confidence warning, Grad-CAM overlay, disclaimer.

**Limitations and recommendations.** Do not trust it on photos with several leaves, whole
plants, or crops outside the list. Next: collect and label local field photos; add a leaf
detector/cropper before the classifier; calibrate with temperature scaling.

**How to use.**
```python
from src.model import load_model
model, meta = load_model("artifacts/runs/r50_strong_bg_s0/model.pt")
```
Demo: `python app.py --run r50_strong_bg_s0`
