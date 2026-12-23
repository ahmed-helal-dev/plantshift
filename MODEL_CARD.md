# Model card: PlantShift ResNet-50 v1.0 (December 2026)

A leaf-photo classifier for 27 crop and condition classes of 13 crops, trained on lab photos only. It scores 0.982 macro-F1 on lab photos but only **0.318** on real field photos. It is a course project about this gap, **not a tool for diagnosis**.

## Model details
ResNet-50 (timm `resnet50`, ImageNet weights) with a new 27-class last layer, fine-tuned end to end in
PyTorch 2.15 on an RTX 3050 laptop GPU (10 epochs, about 30 minutes per run, seeds 0, 1 and 2). Input 224×224,
batch 64, AdamW (learning rate 3e-4, weight decay 0.05), warm-up and cosine schedule, label smoothing 0.1,
class-balanced sampling. Two gap-reduction steps: strong augmentation, and leaves pasted on random DTD
textures (80% of the training images). The published weights and the demo are seed 0. This was fixed before
the PlantDoc scores were known. Weights: [GitHub release v1.0](https://github.com/ahmed-helal-dev/plantshift/releases/tag/v1.0).

## Intended use and out-of-scope uses
A first check for one photographed leaf of one of the 13 crops, always reviewed by a person. Its main use is
research on the lab-to-field gap. Not for treatment decisions without an expert, automatic spraying, fruits or
whole plants, or crops and diseases outside the 27 classes.

## Training and evaluation data
See `DATA_CARD.md`. Training: PlantVillage training split (25,868 lab images). Evaluation: PlantVillage
validation (3,686) and lab test (7,312), and the frozen PlantDoc test set (2,475 field images). Nothing was
tuned on PlantDoc. A sample of 270 PlantDoc labels had an error rate of 15.2% (95% interval 11.4–20.0%).

## Metrics and decision threshold
Macro-F1, because the classes are imbalanced, with per-class F1 and 95% bootstrap intervals. The demo
shows a warning when the confidence is under 50%.

## Results

| Model | Runs | PlantDoc macro-F1 | 95% interval | Top-1 | Top-3 | Lab test macro-F1 |
|---|---|---|---|---|---|---|
| Trivial: majority class | 1 | 0.002 | 0.002–0.003 | 0.029 | 0.103 | 0.009 |
| Zero-shot: CLIP ViT-B/16 | 1 | 0.422 | 0.404–0.439 | 0.458 | 0.713 | 0.260 |
| A3: linear probe, frozen ResNet-50 | 3 | 0.199 ± 0.004 | 0.183–0.212 | 0.235 | 0.484 | 0.953 |
| Plain fine-tune (A1 off, A2 off) | 3 | 0.208 ± 0.010 | 0.194–0.220 | 0.238 | 0.441 | 0.990 |
| + strong augmentation (A1 on, A2 off) | 3 | 0.212 ± 0.004 | 0.198–0.225 | 0.246 | 0.460 | 0.989 |
| **+ background replacement (final)** | 3 | **0.318 ± 0.005** | 0.302–0.334 | 0.356 | 0.617 | 0.982 |

| Version | Size | Time per image | Validation macro-F1 | PlantDoc macro-F1 |
|---|---|---|---|---|
| FP32 | 89.8 MB | 11.8 ms | 0.986 | 0.313 |
| INT8, per-channel | 23.0 MB | 6.0 ms | 0.984 | 0.307 |

The INT8 and FP32 files give the same top class on 98.9% of the validation photos and
79.4% of the field photos. The demo says so when they differ.

Strongest and weakest classes on PlantDoc (mean of the seeds, all classes in `outputs/tables/perclass_pd_test.md`):

| Class | Test images | F1 | 95% interval |
|---|---|---|---|
| Squash: powdery mildew | 128 | 0.670 | 0.611–0.721 |
| Raspberry: healthy | 118 | 0.622 | 0.559–0.681 |
| Corn: northern leaf blight | 184 | 0.546 | 0.487–0.603 |
| Grape: healthy | 69 | 0.480 | 0.394–0.561 |
| Grape: black rot | 63 | 0.445 | 0.360–0.518 |
| Apple: healthy | 91 | 0.153 | 0.081–0.227 |
| Peach: healthy | 111 | 0.135 | 0.072–0.202 |
| Soybean: healthy | 64 | 0.101 | 0.032–0.176 |
| Tomato: healthy | 63 | 0.090 | 0.034–0.156 |
| Tomato: bacterial spot | 105 | 0.055 | 0.017–0.097 |

## Failure modes
50 randomly chosen PlantDoc errors of the final model (seed 0), by likely cause:

| Likely cause | Errors |
|---|---|
| similar disease, same crop | 14 |
| non-leaf part or watermark | 9 |
| wrong crop | 8 |
| multiple leaves / whole plant | 8 |
| label noise | 5 |
| cluttered background | 4 |
| lighting or blur | 2 |

## Ethical considerations and risks
A wrong "healthy" can let a disease spread, and a wrong disease can lead to unnecessary pesticide use. The
model is not equally good for all crops, and it has seen no photos from Kuwait. The demo shows the top
five classes, the confidence warning, a Grad-CAM map and a note to ask an expert.

## Limitations and recommendations
- In the field, the first answer is right for 36% of the photos, and the right class is in the top three for 62%. Look at the whole list, not only at the first answer.
- The confidence is too high in the field: of the photos with at least 90% confidence, 66% are right (seed 0).
- The model often answers "tomato late blight": 347 predictions for 99 photos with that label (seed 0).
- Corn, potato and squash have no healthy class, and six crops have only a healthy class. The model cannot answer "I do not know this plant".
- For best results, photograph one leaf that fills most of the picture, in focus and in even light.
- Zero-shot CLIP scores higher on these field photos (0.422), so a model with varied pretraining is a better start for real use.

## How to use

```python
import torch
from PIL import Image
from src.common import class_names
from src.data import eval_transform
from src.model import load_model

model, meta = load_model("artifacts/runs/r50_strong_bg_s0/model.pt")
x = eval_transform(meta["img_size"])(Image.open("leaf.jpg").convert("RGB"))[None]
with torch.no_grad():
    p = model(x).softmax(1)[0]
print(class_names()[int(p.argmax())], float(p.max()))
```

Or start the demo: `python app.py --run r50_strong_bg_s0 --open`.
