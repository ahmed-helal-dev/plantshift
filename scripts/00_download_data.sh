#!/usr/bin/env bash
# Download the three public datasets into $PLANT_DATA (default: ./data). Run once (5.5 GB).
# Use a case-sensitive disk (Linux or Colab): six PlantDoc names differ only in upper/lower
# case, so a normal Mac or Windows disk silently keeps 2,572 of the 2,578 images.
#   bash scripts/00_download_data.sh
set -euo pipefail
DATA="${PLANT_DATA:-data}"
mkdir -p "$DATA"
# The exact dataset versions behind the frozen test set.
PV_COMMIT=7f7ecc7e1eaca78107e3affe7cb5abd9427e139a
PD_COMMIT=5467f6012d78d1c446145d5f582da6096f852ae8

# 1) PlantVillage (CC BY-SA 3.0): only the colour and segmented images, plus the
#    files at the repository root (leaf-map.json). The grayscale copy is skipped.
if [ ! -d "$DATA/plantvillage/raw/color" ]; then
  git clone --depth 1 --filter=blob:none --sparse \
      https://github.com/spMohanty/PlantVillage-Dataset "$DATA/plantvillage"
  git -C "$DATA/plantvillage" sparse-checkout set raw/color raw/segmented
  git -C "$DATA/plantvillage" fetch --depth 1 --filter=blob:none origin $PV_COMMIT
  git -C "$DATA/plantvillage" checkout -q $PV_COMMIT
fi

# 2) PlantDoc classification set (CC BY 4.0): train/ and test/ class folders.
if [ ! -d "$DATA/plantdoc/train" ]; then
  git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset "$DATA/plantdoc"
  git -C "$DATA/plantdoc" fetch --depth 1 origin $PD_COMMIT
  git -C "$DATA/plantdoc" checkout -q $PD_COMMIT
fi

# 3) Describable Textures Dataset (free for research use): backgrounds for pasting.
if [ ! -d "$DATA/dtd" ]; then
  python -c "import sys, torchvision; torchvision.datasets.DTD(sys.argv[1], download=True)" "$DATA"
fi

echo "PlantVillage colour images : $(find "$DATA/plantvillage/raw/color" -type f | wc -l)"
echo "PlantVillage segmented     : $(find "$DATA/plantvillage/raw/segmented" -type f | wc -l)"
echo "PlantDoc images            : $(find "$DATA/plantdoc/train" "$DATA/plantdoc/test" -type f | wc -l)"
echo "DTD textures               : $(find "$DATA/dtd" -name '*.jpg' | wc -l)"
ls "$DATA/plantvillage"/*.json
