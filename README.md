# Plant Disease Diagnosis Under Distribution Shift

CpE 433 Computer Vision, Fall 2026, Kuwait University.
Ahmed Helal, Abdullah Alateeqi, Mohammad Alazmi.

A leaf-photo classifier for 27 crop/condition classes. It is trained **only** on PlantVillage lab
images and tested on PlantDoc field images. We measure the lab-to-field gap, try to reduce it with
strong augmentation and background replacement, and look at the failures with Grad-CAM. The final
model will run on CPU as an INT8 ONNX model with a Gradio demo.

## Status: milestone (December 8, 2026)

| Item | Where |
|---|---|
| Data card | [`DATA_CARD.md`](DATA_CARD.md) |
| Frozen PlantDoc test set, 2,475 files | [`splits/test_set_files.txt`](splits/test_set_files.txt) |
| Its SHA-256 | `6fb2ede5065a62cfd8c1dca1a7ae86fcb10a785e5f053f3a3d8580743c23c3e2` |
| Baseline code | [`scripts/10_baseline_majority.py`](scripts/10_baseline_majority.py), [`scripts/11_baseline_clip.py`](scripts/11_baseline_clip.py) |
| Label spot check, 270 images (15.2% wrong) | [`splits/spot_check.csv`](splits/spot_check.csv) |

Validation results so far (PlantVillage, 3,686 images). "Pasted" = the same leaves on random
textures. **No model has been scored on PlantDoc yet.**

| Model | Macro-F1 | Top-1 | Macro-F1, pasted |
|---|---|---|---|
| Majority class | 0.009 | 0.146 | 0.009 |
| CLIP ViT-B/16 zero-shot | 0.250 | 0.340 | 0.123 |
| ResNet-50 plain (3 epochs, 1 seed) | 0.987 | 0.990 | 0.651 |
| ResNet-50 with strong augmentation only (3 epochs, 1 seed) | 0.978 | 0.981 | 0.540 |
| ResNet-50 with strong augmentation and background replacement (3 epochs, 1 seed) | 0.967 | 0.972 | 0.941 |

95% bootstrap intervals (`main_*`) and per-class scores of every model (`perclass_all_*`) are in
[`outputs/tables/`](outputs/tables), and the training logs are in [`outputs/logs/`](outputs/logs).

## Setup

Python 3.12 or newer (we used 3.13.5). Works on Google Colab (NVIDIA GPU), on a Mac with Apple silicon, or on CPU.

```bash
git clone https://github.com/ahmed-helal-dev/plantshift.git && cd plantshift
pip install -r requirements.txt
export PLANT_DATA=/content/data        # where the datasets go (5.5 GB)
bash scripts/00_download_data.sh       # PlantVillage, PlantDoc, DTD
python tests/smoke_test.py             # optional: end-to-end check on small fake images
```

- **Mac and Windows:** six PlantDoc file names differ only in upper/lower case, so a normal disk
  keeps 2,572 of the 2,578 images. Put the data on a case-sensitive disk.
- **DTD:** if the Oxford server is slow, the same 5,640 images are in the author's Hugging Face
  dataset `mcimpoi/dtd_split_1`. Save them as `$PLANT_DATA/dtd/images/<category>/<file name>`. We used this
  copy. The pasted scores depend on the sorted texture list, so keep the original file names.

## Check the frozen test set

```bash
shasum -a 256 splits/test_set_files.txt              # must print the hash above
python scripts/05_verify_freeze.py --content         # also checks the image files
```

Do **not** rerun `03_make_splits.py`. The files in `splits/` are the frozen splits.

## Reproduce the milestone results (validation only)

```bash
python scripts/10_baseline_majority.py --splits pv_val pv_val_paste
python scripts/11_baseline_clip.py --splits pv_val pv_val_paste
python scripts/20_train.py --variant plain --seed 0 --epochs 3 --name r50_plain_3ep_s0
python scripts/20_train.py --variant strong --seed 0 --epochs 3 --name r50_strong_3ep_s0
python scripts/20_train.py --variant strong_bg --seed 0 --epochs 3 --name r50_strong_bg_3ep_s0
python scripts/21_evaluate.py --run r50_plain_3ep_s0            # pv_val and pv_val_paste
python scripts/21_evaluate.py --run r50_strong_3ep_s0
python scripts/21_evaluate.py --run r50_strong_bg_3ep_s0
for split in pv_val pv_val_paste; do
  python scripts/22_aggregate.py --split $split --final r50_strong_bg_3ep_s0 \
    --exp "Majority class=majority" --exp "CLIP ViT-B/16 zero-shot=clip_vitb16" \
    --exp "ResNet-50 plain (3 epochs)=r50_plain_3ep_s0" \
    --exp "ResNet-50, augmentation only (3 epochs)=r50_strong_3ep_s0" \
    --exp "ResNet-50, both steps (3 epochs)=r50_strong_bg_3ep_s0"
  python scripts/22_aggregate.py --split $split --final r50_strong_3ep_s0 --tag _A1 \
    --exp "ResNet-50 plain (3 epochs)=r50_plain_3ep_s0" \
    --exp "ResNet-50, augmentation only (3 epochs)=r50_strong_3ep_s0"      # A1: augmentation vs plain
done
python scripts/23_compare_per_class.py --runs "Plain=r50_plain_3ep_s0" "Both steps=r50_strong_bg_3ep_s0"
```

The data steps, already done for this version: `01_build_index.py` (lists the images),
`02_dedup.py` (duplicate check), `03_make_splits.py` (splits and freeze), `04_spot_check.py`
(label check), `09_photo_stats.py` (numbers in the data card).

## Final results (planned, after the milestone)

```bash
python scripts/10_baseline_majority.py --splits pv_val pv_labtest pd_test
python scripts/11_baseline_clip.py --splits pv_val pv_labtest pd_test
for s in 0 1 2; do
  for v in plain strong strong_bg; do
    python scripts/20_train.py --variant $v --seed $s
    python scripts/21_evaluate.py --run r50_${v}_s$s --splits pv_val pv_labtest pd_test
  done
  python scripts/20_train.py --variant plain --linear-probe --lr 1e-3 --seed $s
  python scripts/21_evaluate.py --run r50_probe_s$s --splits pv_val pv_labtest pd_test
done
python scripts/22_aggregate.py                                         # main table
python scripts/22_aggregate.py --final "r50_strong_s[0-9]" --tag _A1   # A1: strong vs plain
python scripts/22_aggregate.py --final "r50_plain_s[0-9]" --tag _A3    # A3: fine-tune vs probe
```

Demo, after the final model is trained: `40_export_onnx.py`, `41_quantize_int8.py`, then
`python app.py --run r50_strong_bg_s0`.

## Repository layout

| Path | Content |
|---|---|
| `configs/class_map.csv` | the 27 shared classes and their folder in each dataset |
| `src/` | shared code: data, model, metrics, hashing, Grad-CAM |
| `scripts/` | numbered steps: 00-09 data and figures, 10-11 baselines, 20-23 training and tables, 30-31 failure analysis, 40-42 INT8 |
| `splits/` | split files, frozen test lists, hashes, spot check |
| `outputs/` | tables and figures used in the report |
| `app.py` | Gradio demo |
| `DATA_CARD.md`, `MODEL_CARD.md` | data card, and a first draft of the model card |

## Data and licenses

PlantVillage (Mohanty et al., 2016; CC BY-SA 3.0), PlantDoc (Singh et al., 2020; CC BY 4.0), Describable
Textures Dataset (Cimpoi et al., 2014; free for research). This repository has download scripts and
file lists, not the datasets. The figures in `outputs/` show a few example images.

## AI use

Claude (Anthropic) was used to help with this milestone and with writing the code. A detailed statement will be in the final report.
