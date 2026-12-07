# Data card: PlantShift-27 v1.0 ([date frozen])

Replace every [bracket] with a fact. Numbers come from `outputs/tables/*.md`.

**Summary.** [36,866] PlantVillage lab images (training, validation, lab test) and [2,5xx]
PlantDoc field images (test only) in 27 shared crop/condition classes over 13 crops, for
single-leaf disease classification under a lab-to-field distribution shift.

**Motivation and task.** Input: one RGB photo of a leaf. Output: one of 27 labels with a
confidence. Users: farmers and home gardeners (a first check, not a diagnosis).

**Sources and licenses.**
- PlantVillage, colour + segmented images, github.com/spMohanty/PlantVillage-Dataset
  (CC BY-SA 3.0). 27 of 38 classes used (the classes that also exist in PlantDoc).
- PlantDoc classification set, github.com/pratikkayal/PlantDoc-Dataset (CC BY 4.0).
  train/ and test/ merged into one test set; "Tomato two spotted spider mites" dropped
  (2 images).
- Describable Textures Dataset (research use): backgrounds for pasting only.

**Collection process.** No images collected by the team. PlantVillage: leaves photographed
on a plain background in a lab. PlantDoc: images found on the internet in real conditions.

**Composition.** [Paste outputs/tables/class_counts.md and split_counts.md.] Classes are
imbalanced ([275] to [5,357] PlantVillage images; [54] to [192] PlantDoc images), so we report
macro-F1 and per-class F1.

**Labeling.** Labels come from the datasets. Our work: the 27-row class map
(`configs/class_map.csv`), checked independently by [AH] and [AA]; three PlantDoc names are
matched by disease (apple rust -> cedar apple rust, corn leaf blight -> northern leaf blight,
bell pepper leaf spot -> bacterial spot). Spot check: 10 PlantDoc test images per class
(seed 433) inspected by [MA]: [x] ok, [y] wrong, [z] unsure (`outputs/tables/spot_check_summary.md`).
Wrong labels are recorded, not corrected.

**Preprocessing and cleaning.** pHash (imagehash, 64 bits), Hamming distance <= 5:
[n] PlantDoc near-duplicates removed, [n] label conflicts removed, [n] PlantDoc images that
also appear in PlantVillage removed (`outputs/tables/pd_dedup_summary.md`).

**Splits and leakage control.** PlantVillage split by physical leaf: leaf-map.json groups
([coverage]% of images) plus pHash groups; 70/10/20 of each class, seed 433:
[n] train / [n] validation / [n] lab test. No group in two splits (asserted in code).
PlantDoc is test only (except the separately reported few-shot run).
Frozen on [date]: `splits/test_set_files.txt` ([n] images) SHA-256 `[hash]`;
`splits/labtest_set_files.txt` ([n] images) SHA-256 `[hash]`.

**Known gaps and biases.** No Kuwaiti field photos (performance in local sun, dust and
greenhouses is unknown). PlantDoc images come from the web: often several leaves or whole
plants, some watermarks, some wrong labels. No healthy class for corn, potato, squash; no
disease class for six crops. pHash finds near-identical photos, not the same leaf from a new
angle. CLIP may have seen PlantDoc's web images during pretraining.

**Privacy, consent and ethics.** Images show leaves, not people. Any face visible in a field
photo is blurred before it appears in the report or slides.

**Intended use and limits.** Research on lab-to-field generalization of leaf classifiers.
Not suitable for evaluating whole-plant or fruit diagnosis, or crops outside the 13.

**Access and versioning.** `bash scripts/00_download_data.sh` downloads everything; split
files are in `splits/`. This card describes version 1.0, frozen on [date].
