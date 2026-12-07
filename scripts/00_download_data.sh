#!/usr/bin/env bash
# Lab 0 - Download the three public datasets into $PLANT_DATA (default: ./data). Run once.
#   bash scripts/00_download_data.sh
set -euo pipefail
DATA="${PLANT_DATA:-data}"
mkdir -p "$DATA"

# 1) PlantVillage (CC BY-SA 3.0): only the colour and segmented images, plus the
#    files at the repository root (leaf-map.json). The grayscale copy is skipped.
if [ ! -d "$DATA/plantvillage/raw/color" ]; then
  git clone --depth 1 --filter=blob:none --sparse \
      https://github.com/spMohanty/PlantVillage-Dataset "$DATA/plantvillage"
  git -C "$DATA/plantvillage" sparse-checkout set raw/color raw/segmented
fi

# 2) PlantDoc classification set (CC BY 4.0): train/ and test/ class folders.
if [ ! -d "$DATA/plantdoc/train" ]; then
  git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset "$DATA/plantdoc"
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
