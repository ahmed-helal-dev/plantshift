# Data card: PlantShift-27 v1.0 (frozen December 7, 2026)

## Summary
36,866 lab images from PlantVillage (training, validation, lab test) and 2,475 field images from
PlantDoc (test only) in 27 shared classes over 13 crops: 17 diseases and 10 healthy classes. It is
made to measure how much a leaf disease classifier loses when it moves from lab to field photos.

## Motivation and task
Input: one RGB photo of a leaf. Output: one of 27 crop/condition labels with a confidence. The
users would be farmers and home gardeners who want a first check, not a final diagnosis.

## Sources and licenses
| Source | What we use | Version | License |
|---|---|---|---|
| [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) | colour and segmented images of 27 of its 38 classes (the ones that also exist in PlantDoc) | commit `7f7ecc7` | CC BY-SA 3.0 |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | 27 of its 28 class folders, `train/` and `test/` merged. Tomato spider mites is dropped (2 images) | commit `5467f60` | CC BY 4.0 |
| [Describable Textures (DTD)](https://www.robots.ox.ac.uk/~vgg/data/dtd/) | all 5,640 textures, only as backgrounds to paste leaves on | r1.0.1, from the author's [Hugging Face copy](https://huggingface.co/datasets/mcimpoi/dtd_split_1) | free for research |

## Collection process
We collected no images ourselves. PlantVillage leaves were picked and photographed one at a time on
a plain background. PlantDoc images were collected from the internet by its authors, so they come
from many cameras, countries and websites. Our only filters are the class list and the cleaning below.

## Composition and statistics
PlantVillage images are 256×256. PlantDoc images vary a lot (median long side 900 px, widths from 115
to 6,000 px) and show hands, soil, whole plants, several leaves, and sometimes slides or watermarks.

| Class | PV train | PV val | PV lab test | PlantDoc raw | PlantDoc test | Wrong labels (of 10) |
|---|---|---|---|---|---|---|
| Apple: scab | 444 | 60 | 126 | 93 | 92 | 0 |
| Apple: cedar apple rust | 196 | 27 | 52 | 89 | 89 | 0 |
| Apple: healthy | 1,157 | 160 | 328 | 91 | 91 | 0 |
| Bell pepper: bacterial spot | 702 | 96 | 199 | 71 | 67 | 2 |
| Bell pepper: healthy | 1,035 | 155 | 288 | 61 | 61 | 2 |
| Blueberry: healthy | 1,062 | 148 | 292 | 117 | 116 | 1 |
| Cherry: healthy | 603 | 88 | 163 | 57 | 56 | 1 |
| Corn: gray leaf spot | 360 | 51 | 102 | 68 | 64 | 0 |
| Corn: northern leaf blight | 690 | 98 | 197 | 192 | 184 | 5 |
| Corn: common rust | 835 | 119 | 238 | 116 | 115 | 3 |
| Grape: black rot | 828 | 116 | 236 | 64 | 63 | 2 |
| Grape: healthy | 297 | 42 | 84 | 69 | 69 | 0 |
| Peach: healthy | 256 | 34 | 70 | 112 | 111 | 2 |
| Potato: early blight | 700 | 100 | 200 | 117 | 102 | 3 |
| Potato: late blight | 700 | 100 | 200 | 105 | 93 | 1 |
| Raspberry: healthy | 265 | 36 | 70 | 119 | 118 | 2 |
| Soybean: healthy | 3,569 | 516 | 1,005 | 65 | 64 | 3 |
| Squash: powdery mildew | 1,285 | 183 | 367 | 130 | 128 | 2 |
| Strawberry: healthy | 320 | 48 | 88 | 96 | 96 | 2 |
| Tomato: bacterial spot | 1,491 | 212 | 424 | 110 | 105 | 4 |
| Tomato: early blight | 700 | 100 | 200 | 88 | 76 | 0 |
| Tomato: late blight | 1,337 | 191 | 381 | 111 | 99 | 0 |
| Tomato: leaf mold | 668 | 96 | 188 | 91 | 90 | 2 |
| Tomato: Septoria leaf spot | 1,242 | 176 | 353 | 151 | 138 | 0 |
| Tomato: mosaic virus | 262 | 37 | 74 | 54 | 53 | 2 |
| Tomato: yellow leaf curl virus | 3,750 | 538 | 1,069 | 76 | 72 | 0 |
| Tomato: healthy | 1,114 | 159 | 318 | 63 | 63 | 2 |
| **Total** | **25,868** | **3,686** | **7,312** | **2,576** | **2,475** | **41 of 270** |

The classes are imbalanced (275 to 5,357 PlantVillage images, 53 to 184 PlantDoc test images), so we
report macro-F1 and per-class F1, not accuracy alone. No class falls under our limit of 40 test images.

## Labeling
Labels come from the two datasets, so no labeling tool was used. Our own part is the class map
(`configs/class_map.csv`). A second member checked its 27 rows: 23 are ok, none is wrong, and 4 are unsure
because the PlantDoc name is more general than our class ("bell pepper leaf spot", "corn leaf blight",
"corn rust", "tomato yellow virus"). These are matched by disease, like "apple rust" to cedar apple rust.

**Quality check.** 10 PlantDoc test images per class (270, seed 433) were compared with lab photos of
the same class. Rules: *ok* = crop and condition are believable; *wrong* = clearly another crop or
condition (a caption in the photo or the original file name counts as evidence); *unsure* = cannot
be decided from the photo.

- **Result: 210 ok, 41 wrong, 19 unsure. Label-error rate 15.2% (95% CI 11.4–20.0%)**, or 16.8%
  weighted by class size. If every unsure image were also wrong it would be 22.2%.
- **Who checked:** an AI model did a first pass on all 270, and the three team members reviewed 102 of them (34
  each): the 75 it had marked wrong or unsure and one random ok image per class. Where they differed, the
  members looked again, and their final marks are used.
- **Limits:** 1 of the 27 ok images was wrong, so a few more errors are likely among the 168 images the members
  did not review. None of us is a plant pathologist.
- Two images that also show a second disease (01-5 and 07-7) count as ok.
- Worst classes: corn northern leaf blight (5 of 10), tomato bacterial spot (4), then corn common rust,
  potato early blight and healthy soybean (3 each).
- All verdicts are in `splits/spot_check.csv`, and the members' marks are in
  `splits/spot_check_marks/`. Wrong labels are **not corrected or removed**, so the test set stays comparable with other work.

## Preprocessing and cleaning
Duplicates are images with a 64-bit perceptual hash (pHash) distance of 5 or less. 101 of 2,576
PlantDoc images were removed (listed in `outputs/tables/pd_removed.csv`):

- 36 extra copies of a photo in the same class;
- 64 images (31 photos) that appear under two or more labels, because we cannot tell which is right;
- 1 image close to a PlantVillage image.

Of the 68 duplicate groups, 67 are real copies and the PlantVillage match is false. We
kept the fixed rule instead of editing the test set by hand. Images are resized to 224×224 when
loaded, and no file is changed on disk.

## Splits and leakage control
PlantVillage has several photos of the same leaf, so we split by **leaf**, not by image. The dataset's
leaf map covers 26,571 of our 36,866 images (72%). The others were grouped by pHash, but this found
almost no matches: 10,190 images (28%) are alone in their group, so **in practice they are split by
image** (see Known gaps). Whole groups go to training (25,868), validation (3,686) or lab test
(7,312), about 70/10/20 of each class, seed 433, and the code checks that no group is in two splits.
PlantDoc is a different source and is used for testing only, except for one few-shot run on the 270
checked images, which is tested on the other 2,205 and reported separately. That run keeps the original labels, also the wrong ones.

| Frozen list | Images | SHA-256 |
|---|---|---|
| `splits/test_set_files.txt` (PlantDoc) | 2,475 | `6fb2ede5065a62cfd8c1dca1a7ae86fcb10a785e5f053f3a3d8580743c23c3e2` |
| `splits/labtest_set_files.txt` (PlantVillage) | 7,312 | `436e053920dcd5b8c0dce72c649cf6842a468bb48241ce1219d3328d3ce990b2` |

Check with `shasum -a 256 splits/test_set_files.txt`. `splits/FROZEN.json` also has a hash of the
image contents. No model was scored on PlantDoc before the freeze.

## Known gaps and biases
- No photos from Kuwait, so performance in local sun, dust and greenhouses is unknown.
- **Background shortcut:** 97% of the corn common rust lab photos have a black background, against
  at most 8% in any other class (`outputs/tables/photo_stats.md`). A model can learn this class from the
  background alone.
- No healthy class for corn, potato and squash, and no disease class for six crops (blueberry,
  cherry, peach, raspberry, soybean, strawberry).
- **Possible leaf overlap between the lab splits** in ten classes: six are not in the leaf map (the
  three corn classes, grape healthy, squash, tomato mosaic virus) and four are only partly in it (tomato
  late blight, yellow leaf curl virus, Septoria, healthy). Their lab and validation scores may be too
  high by an unknown amount. The PlantDoc test set is not affected.
- Two of the 7,312 lab test files are exact copies of other lab test files (7,310 distinct images). They were
  found on December 23, after the freeze, so they stay in. PlantDoc test has no exact copies.
- pHash misses rotated or cropped copies, so a few may remain. CLIP may have seen some PlantDoc web
  photos during its pretraining.

## Privacy, consent and ethics
The images show leaves. Some field photos show hands, and no face appeared in the 270 we checked. A
face would be blurred before the photo is used in a report or slide. Many PlantDoc photos carry
stock-photo watermarks, so we share file lists and only the few examples in the figures.

## Intended use and limits
For research on lab-to-field generalization of leaf classifiers. Not for choosing a pesticide, not
for fruits, stems or whole plants, and not for classes outside the 27. With about 15% label errors,
small differences between models on this test set should not be trusted.

## Access and versioning
`bash scripts/00_download_data.sh` downloads everything (5.5 GB), and the split files are in `splits/`.
On Windows, 83 PlantDoc test names contain `?` and need the renaming described in `README.md`.
This card describes version 1.0, frozen on December 7, 2026.
