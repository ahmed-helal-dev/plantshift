# Model card: PlantShift ResNet-50 v0.1 (milestone draft, December 8, 2026)

This draft describes the first 3-epoch model (`r50_strong_bg_3ep_s0`). The final model is trained for
longer with three seeds, and this card will be updated with it. All numbers here are on PlantVillage
validation images. **The model has not been scored on PlantDoc yet, so its field performance is unknown.**

## Model details
ResNet-50 (timm `resnet50`, ImageNet weights) with a new 27-class last layer, fine-tuned end to end in
PyTorch 2.15 on a MacBook M4 (3 epochs, 49 minutes, seed 0). Input 224×224, batch 64, AdamW (learning rate
3e-4, weight decay 0.05), warm-up and cosine schedule, label smoothing 0.1, class-balanced sampling. Two
gap-reduction steps: strong augmentation, and leaves pasted on random DTD textures (80% of the training
images). Size: 95 MB (FP32). The weights are not in the repository. The training command is in the README,
and a link will be added for the final model.

## Intended use and out-of-scope uses
A first check for farmers and home gardeners who photograph one leaf of one of the 13 crops, reviewed by a
person. Not for treatment decisions without an expert, automatic spraying, fruits or whole plants, or
crops and diseases outside the 27 classes. This draft version is only for our own experiments.

## Training and evaluation data
See `DATA_CARD.md`. Training: PlantVillage training split (25,868 images). Evaluation so far: PlantVillage
validation (3,686 images), normal and with pasted backgrounds. The frozen PlantDoc test set (2,475 field
images) is the out-of-distribution test for the final model.

## Metrics and decision threshold
Macro-F1, because the classes are imbalanced, with per-class F1 and 95% bootstrap intervals. The demo
will show a warning when the confidence is under 50%.

## Results
Validation macro-F1 with 95% bootstrap intervals:

| Model | Normal photos | Pasted backgrounds |
|---|---|---|
| Majority class | 0.009 [0.009, 0.010] | 0.009 [0.009, 0.010] |
| CLIP ViT-B/16 zero-shot | 0.250 [0.236, 0.261] | 0.123 [0.111, 0.133] |
| ResNet-50 plain | 0.987 [0.982, 0.991] | 0.651 [0.632, 0.669] |
| ResNet-50, strong augmentation only | 0.978 [0.972, 0.983] | 0.540 [0.520, 0.558] |
| **This model (both steps)** | **0.967 [0.961, 0.974]** | **0.941 [0.932, 0.949]** |

Weakest classes on pasted photos: tomato early blight (F1 0.78), tomato mosaic virus (0.78) and tomato
late blight (0.85). Per-class results of every model: `outputs/tables/perclass_all_*.md`. The pasted
photos are made in the same way as the training photos, so 0.941 is not an estimate of the field score.

## Failure modes
188 of the 3,686 pasted validation photos are wrong (counted from the predictions, not yet inspected one by one):

| Type of error | Count | Example |
|---|---|---|
| One tomato class for another | 113 | bacterial spot predicted as Septoria leaf spot (19) |
| Wrong crop | 52 | healthy apple predicted as healthy blueberry (7) |
| Corn gray leaf spot and northern leaf blight mixed up | 11 | northern leaf blight predicted as gray leaf spot (8) |
| Other, right crop | 12 | |

## Ethical considerations and risks
A wrong "healthy" can let a disease spread, and a wrong disease can lead to unnecessary pesticide use. The
model is not equally good for all crops, and it has seen no photos from Kuwait. The demo will show the top
five classes, the confidence warning, a Grad-CAM map and a note to ask an expert.

## Limitations and recommendations
Trained on lab photos only, for 3 epochs with one seed. Do not trust it on field photos until the PlantDoc
results are in. Next: 10-epoch runs with three seeds, PlantDoc scores, Grad-CAM failure analysis, INT8 version.

## How to use
After training the model with the command in the README:

```python
import torch
from PIL import Image
from src.common import class_names
from src.data import eval_transform
from src.model import load_model

model, meta = load_model("artifacts/runs/r50_strong_bg_3ep_s0/model.pt")
x = eval_transform(meta["img_size"])(Image.open("leaf.jpg").convert("RGB"))[None]
with torch.no_grad():
    p = model(x).softmax(1)[0]
print(class_names()[int(p.argmax())], float(p.max()))
```

The demo (`app.py`) needs the INT8 model, which is made from the final model.
