# Plant Disease Diagnosis Under Distribution Shift

CpE 433 Computer Vision, Fall 2026, Kuwait University.
Ahmed Helal, Abdullah Alateeqi, Mohammad Alazmi.

A leaf-photo classifier for 27 crop/condition classes. It is trained **only** on PlantVillage lab
images and tested on PlantDoc field images. We measure the lab-to-field gap, try to reduce it with
strong augmentation and background replacement, and look at the failures with Grad-CAM. The final
model runs on CPU as an INT8 ONNX model with a Gradio demo.

## Results

The final model (strong augmentation and background replacement) reaches **0.318 macro-F1** on the field photos, against 0.208 for the plain fine-tuned model. It uses no PlantDoc photo for training. Our goals were fixed before scoring: better than the plain model (reached), at least 0.35 (**not reached**), and better than zero-shot CLIP, which gets 0.422 (**not reached**).

PlantDoc is the frozen field test set (2,475 images). "Lab test" is 7,312 PlantVillage images.
Intervals are 95% bootstrap intervals (1,000 resamples), and ± is the standard deviation over seeds.

| Model | Runs | PlantDoc macro-F1 | 95% interval | Top-1 | Top-3 | Lab test macro-F1 |
|---|---|---|---|---|---|---|
| Trivial: majority class | 1 | 0.002 | 0.002–0.003 | 0.029 | 0.103 | 0.009 |
| Zero-shot: CLIP ViT-B/16 | 1 | 0.422 | 0.404–0.439 | 0.458 | 0.713 | 0.260 |
| A3: linear probe, frozen ResNet-50 | 3 | 0.199 ± 0.004 | 0.183–0.212 | 0.235 | 0.484 | 0.953 |
| Plain fine-tune (A1 off, A2 off) | 3 | 0.208 ± 0.010 | 0.194–0.220 | 0.238 | 0.441 | 0.990 |
| + strong augmentation (A1 on, A2 off) | 3 | 0.212 ± 0.004 | 0.198–0.225 | 0.246 | 0.460 | 0.989 |
| **+ background replacement (final)** | 3 | **0.318 ± 0.005** | 0.302–0.334 | 0.356 | 0.617 | 0.982 |

Paired differences on the same resampled PlantDoc images:

| Comparison | Difference in macro-F1 | 95% interval |
|---|---|---|
| Final model minus "Trivial: majority class" | +0.316 | +0.300 to +0.332 |
| Final model minus "Zero-shot: CLIP ViT-B/16" | -0.104 | -0.127 to -0.080 |
| Final model minus "A3: linear probe, frozen ResNet-50" | +0.120 | +0.102 to +0.139 |
| Final model minus "Plain fine-tune (A1 off, A2 off)" | +0.111 | +0.095 to +0.127 |
| Final model minus "+ strong augmentation (A1 on, A2 off)" | +0.106 | +0.092 to +0.121 |
| Strong augmentation (A1) minus "Plain fine-tune (A1 off, A2 off)" | +0.005 | -0.006 to +0.017 |
| Plain fine-tune (A3) minus "A3: linear probe, frozen ResNet-50" | +0.009 | -0.007 to +0.026 |

Final model (seed 0) on a laptop CPU:

| Version | Size | Time per image | Validation macro-F1 | PlantDoc macro-F1 |
|---|---|---|---|---|
| FP32 | 89.8 MB | 11.8 ms | 0.986 | 0.313 |
| INT8, per-channel | 23.0 MB | 6.0 ms | 0.984 | 0.307 |

Few-shot test: fine-tuned on 270 field photos and tested on the other 2,205 (reported separately, because it has seen field photos):

| Model | Macro-F1 on 2,205 field photos | 95% interval |
|---|---|---|
| Final model (seed 0) | 0.314 | 0.293–0.331 |
| Few-shot (seed 0) | 0.345 | 0.323–0.363 |

Per-class scores, confusion matrices, Grad-CAM and failure counts are in [`outputs/`](outputs).

| Item | Where |
|---|---|
| Trained weights (final model, seed 0: PyTorch and INT8 ONNX) | [GitHub release v1.0](https://github.com/ahmed-helal-dev/plantshift/releases/tag/v1.0) |
| Data card, model card | [`DATA_CARD.md`](DATA_CARD.md), [`MODEL_CARD.md`](MODEL_CARD.md) |
| Frozen PlantDoc test set | [`splits/test_set_files.txt`](splits/test_set_files.txt) |
| Its SHA-256 | `6fb2ede5065a62cfd8c1dca1a7ae86fcb10a785e5f053f3a3d8580743c23c3e2` |
| Label spot check, 270 images (15.2% wrong) | [`splits/spot_check.csv`](splits/spot_check.csv) |

## Setup

Python 3.12 or newer.

```bash
git clone https://github.com/ahmed-helal-dev/plantshift.git && cd plantshift
pip install -r requirements.txt
export PLANT_DATA=/content/data        # where the datasets go (5.5 GB)
bash scripts/00_download_data.sh       # PlantVillage, PlantDoc, DTD
python scripts/05_verify_freeze.py --content     # the frozen lists and image files are unchanged
python tests/smoke_test.py             # optional: end-to-end check on small fake images
```

- **NVIDIA GPU on Windows:** install PyTorch first with
  `pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134`.
- **Windows file names:** 83 PlantDoc test names contain `?`, which Windows does not allow. Save these
  files with the character U+F03F in place of `?` (WSL does this by itself on Windows drives). The code
  looks for them there, and the frozen lists do not change.
- **Mac and Windows:** six PlantDoc file names differ only in upper/lower case, so a normal folder
  keeps 2,572 of the 2,578 images. Put the data on a case-sensitive disk or folder.
- **DTD:** if the Oxford server is slow, the same 5,640 images are in the author's Hugging Face
  dataset `mcimpoi/dtd_split_1`. Save them as `$PLANT_DATA/dtd/images/<category>/<file name>`. The pasted
  scores depend on the sorted texture list, so keep the original file names.

Do **not** rerun `03_make_splits.py`. The files in `splits/` are the frozen splits.

## Live demo

Put the downloaded weights in place:

```
artifacts/runs/r50_strong_bg_s0/model.pt
artifacts/onnx/r50_strong_bg_s0_int8pc.onnx
artifacts/onnx/r50_strong_bg_s0_meta.json
```

```bash
python app.py --run r50_strong_bg_s0 --open      # http://127.0.0.1:7860, CPU only
```

The prediction comes from the INT8 model and the Grad-CAM map from the PyTorch model. Sources of the
example photos: [`demo_examples/CREDITS.md`](demo_examples/CREDITS.md).

## Reproduce the main results table

About 6 to 7 hours on an RTX 3050 laptop GPU (6 GB). We added `--workers 4 --val-workers 2` to the
training command, which needs about 16 GB of RAM.

```bash
ALL="pv_val pv_val_paste pv_labtest pd_test"
python scripts/10_baseline_majority.py --splits $ALL
python scripts/11_baseline_clip.py --splits $ALL
for s in 0 1 2; do
  for v in plain strong strong_bg; do
    python scripts/20_train.py --variant $v --seed $s
    python scripts/21_evaluate.py --run r50_${v}_s$s --splits $ALL
  done
  python scripts/20_train.py --variant plain --linear-probe --lr 1e-3 --seed $s
  python scripts/21_evaluate.py --run r50_probe_s$s --splits $ALL
done
python scripts/22_aggregate.py                                         # main table
python scripts/22_aggregate.py --final "r50_strong_s[0-9]" --tag _A1   # A1: strong vs plain
python scripts/22_aggregate.py --final "r50_plain_s[0-9]" --tag _A3    # A3: fine-tune vs probe
```

## The other experiments

```bash
# INT8 model. Per-tensor INT8 lost 0.031 macro-F1 on validation, over our limit of 0.02,
# so the final version is per-channel.
python scripts/40_export_onnx.py --run r50_strong_bg_s0
python scripts/41_quantize_int8.py --run r50_strong_bg_s0 --per-channel
python scripts/42_benchmark.py --run r50_strong_bg_s0 --int8 int8pc --splits pv_val pd_test
python scripts/43_demo_photos.py                  # what the demo says for its example photos

# Grad-CAM: heat-map share on the leaf, and the sheet that people mark
python scripts/30_gradcam.py auto
python scripts/32_gradcam_figure.py
python scripts/30_gradcam.py sample
python scripts/30_gradcam.py summarize           # after both markers have finished

# Failure analysis and the post hoc fix (test-time augmentation)
python scripts/31_failure_analysis.py sample --run r50_strong_bg_s0
python scripts/31_failure_analysis.py count --run r50_strong_bg_s0      # after filling in the sheet
python scripts/33_failure_figure.py
for s in 0 1 2; do python scripts/21_evaluate.py --run r50_strong_bg_s$s --splits pd_test --tta; done
python scripts/22_aggregate.py --tag _tta --final "r50_strong_bg_s[0-9]_tta" \
  --exp "Final=r50_strong_bg_s[0-9]" --exp "Final + TTA (post hoc)=r50_strong_bg_s[0-9]_tta"
python scripts/31_failure_analysis.py fix --run r50_strong_bg_s0

# Few-shot: fine-tune on the 270 checked field photos, test on the other 2,205
python scripts/20_train.py --variant strong --train-split fewshot_train --no-val --epochs 5 --lr 3e-5 \
  --init-from artifacts/runs/r50_strong_bg_s0/model.pt --name r50_fewshot_s0
for r in r50_strong_bg_s0 r50_fewshot_s0; do python scripts/21_evaluate.py --run $r --splits pd_rest; done
python scripts/22_aggregate.py --split pd_rest --tag _fewshot --final r50_fewshot_s0 \
  --exp "Final model (seed 0)=r50_strong_bg_s0" --exp "Few-shot (seed 0)=r50_fewshot_s0"
```

The data steps, already done for this version: `01_build_index.py` (lists the images),
`02_dedup.py` (duplicate check), `03_make_splits.py` (splits and freeze), `04_spot_check.py`
(label check), `09_photo_stats.py` (numbers in the data card).

Files with `3ep` in their name are the 3-epoch milestone runs of December 7 (Python 3.13.5, Apple M4). The
final runs started on December 23 (Python 3.12.10, Windows 11, RTX 3050 laptop GPU, mixed precision).
Seeds are fixed, but scores can differ slightly on other hardware.

## Repository layout

| Path | Content |
|---|---|
| `configs/class_map.csv` | the 27 shared classes and their folder in each dataset |
| `src/` | shared code: data, model, metrics, hashing, Grad-CAM |
| `scripts/` | numbered steps: 00-09 data and figures, 10-11 baselines, 20-23 training and tables, 30-33 Grad-CAM and failure analysis, 40-43 INT8 and demo |
| `splits/` | split files, frozen test lists, hashes, spot check |
| `outputs/` | tables, figures and training logs |
| `RESULTS_LOG.md` | the post hoc fix: what we expected before running it, and what happened |
| `app.py`, `demo_examples/` | Gradio demo and its example photos |
| `tests/smoke_test.py` | runs every script on small fake images |

## Data and licenses

PlantVillage (Mohanty et al., 2016; CC BY-SA 3.0), PlantDoc (Singh et al., 2020; CC BY 4.0), Describable
Textures Dataset (Cimpoi et al., 2014; free for research). This repository has download scripts and
file lists, not the datasets. The figures in `outputs/` show a few example images.

## AI use

Claude (Anthropic) was used to write code, run the final experiments and draft text. The full statement is
in the appendix of the final report.
