# Plant Disease Diagnosis Under Distribution Shift

CpE 433 Computer Vision, Fall 2026, Kuwait University.
Ahmed Helal, Abdullah Alateeqi, Mohammad Alazmi.

A leaf-photo classifier for 27 crop/condition classes, trained **only** on PlantVillage lab
images and tested on PlantDoc field images. We measure the lab-to-field gap, reduce it with
strong augmentation and background replacement, diagnose failures with Grad-CAM, and deploy
the final model as an INT8 ONNX model on CPU with a Gradio demo.

## Main result

| Model | PlantDoc macro-F1 (mean ± std, 3 seeds) | 95% bootstrap CI |
|---|---|---|
| Majority class | [fill from outputs/tables/main_pd_test.md] | |
| CLIP ViT-B/16 zero-shot | | |
| ResNet-50 plain fine-tune | | |
| ResNet-50 + strong aug + background replacement (final) | | |

## Setup (Google Colab, T4 GPU)

```bash
git clone https://github.com/<team>/plantshift.git && cd plantshift
pip install -q timm open_clip_torch imagehash onnx onnxruntime gradio
export PLANT_DATA=/content/data        # where the datasets go
bash scripts/00_download_data.sh       # PlantVillage, PlantDoc, DTD (about 3 GB)
python tests/smoke_test.py             # optional: 10-15 min end-to-end check on fake data
```

## Reproduce the main results table

```bash
python scripts/01_build_index.py
python scripts/02_dedup.py
python scripts/05_verify_freeze.py --content         # splits/ is committed and frozen
python scripts/10_baseline_majority.py
python scripts/11_baseline_clip.py
for s in 0 1 2; do
  for v in plain strong strong_bg; do
    python scripts/20_train.py --variant $v --seed $s
    python scripts/21_evaluate.py --run r50_${v}_s$s --splits pv_val pv_labtest pd_test
  done
  python scripts/20_train.py --variant plain --linear-probe --lr 1e-3 --seed $s
  python scripts/21_evaluate.py --run r50_probe_s$s --splits pv_val pv_labtest pd_test
done
python scripts/22_aggregate.py                      # -> outputs/tables/main_pd_test.md
python scripts/22_aggregate.py --final "r50_strong_s[0-9]" --tag _A1   # A1: strong vs plain
python scripts/22_aggregate.py --final "r50_plain_s[0-9]" --tag _A3    # A3: fine-tune vs probe
```

Do **not** rerun `03_make_splits.py`: the committed files in `splits/` are the frozen splits
(SHA-256 in `splits/FROZEN.json`). Trained weights: [link to Google Drive folder].

## Pinned versions

`requirements.txt` lists the versions of the Colab session that produced the results.
To re-pin them from a Colab session:

```bash
pip freeze | grep -iE "^(torch|torchvision|timm|numpy|pillow|imagehash|scipy)==" > req.txt
pip freeze | grep -iE "^(onnx|onnxruntime|matplotlib|open.clip.torch|gradio)==" >> req.txt
mv req.txt requirements.txt
```

## Demo

```bash
python scripts/40_export_onnx.py --run r50_strong_bg_s0
python scripts/41_quantize_int8.py --run r50_strong_bg_s0
python app.py --run r50_strong_bg_s0 --share
```

## Repository layout

| Path | Content |
|---|---|
| `configs/class_map.csv` | the 27 shared classes and their PlantVillage/PlantDoc folders |
| `src/` | shared code: data, model, metrics, hashing, Grad-CAM |
| `scripts/` | numbered pipeline steps (00 data ... 42 benchmark) |
| `splits/` | frozen split files, test file lists and SHA-256 hashes |
| `outputs/` | tables and figures used in the report |
| `app.py` | Gradio demo |
| `DATA_CARD.md`, `MODEL_CARD.md` | data card and model card |

## Data and licenses

PlantVillage (Hughes & Salathé; CC BY-SA 3.0), PlantDoc (Singh et al., 2020; CC BY 4.0),
Describable Textures Dataset (Cimpoi et al., 2014; research use). The repository holds only
download scripts and file lists, not the images.

## AI use

See the AI-use statement in the appendix of the final report.
