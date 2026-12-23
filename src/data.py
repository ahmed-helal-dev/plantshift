"""Datasets, transforms and the background-replacement step (gap reduction step 2)."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, WeightedRandomSampler

from src.common import SPLIT_FILES, list_images, on_disk, read_csv

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # ImageNet statistics


def load_rgb(path) -> Image.Image:
    with Image.open(on_disk(path)) as im:
        return im.convert("RGB")


def eval_transform(size: int = 224):
    """Test-time transform: the whole photo squeezed to size x size, then normalized."""
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


def train_transform(variant: str, size: int = 224):
    if variant == "plain":                           # A1 off: resize and flip only
        return T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([                               # A1 on: strong augmentation
        T.RandomRotation(30),
        T.RandomResizedCrop(size, scale=(0.35, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 3.0))], p=0.3),
        T.ToTensor(), T.Normalize(MEAN, STD)])


def leaf_mask(seg_path, size) -> Image.Image:
    """Binary leaf mask from PlantVillage's segmented copy (the leaf on a black background)."""
    seg = load_rgb(seg_path).resize(size)
    brightest = np.asarray(seg).max(axis=2)              # black background -> close to 0
    mask = Image.fromarray(((brightest > 20) * 255).astype(np.uint8))
    return mask.filter(ImageFilter.MedianFilter(5))      # remove JPEG speckles


def paste_on_texture(img, mask, texture, rng, out_size: int = 256, scale=(0.35, 0.9)):
    """Cut the leaf out of img and paste it at a random scale and position on a texture.

    After this the background no longer predicts the label and the leaf no longer fills
    the frame. Returns (composite RGB image, mask of the pasted leaf)."""
    bbox = mask.getbbox()
    if bbox is None:                                     # empty mask: keep the image as it is
        return img, mask
    leaf, leaf_m = img.crop(bbox), mask.crop(bbox)
    tw, th = texture.size                                # random square crop of the texture
    side = int(min(tw, th) * rng.uniform(0.5, 1.0))
    x0, y0 = rng.randint(0, tw - side), rng.randint(0, th - side)
    canvas = texture.crop((x0, y0, x0 + side, y0 + side)).resize((out_size, out_size))
    target = out_size * rng.uniform(*scale)              # longest side of the pasted leaf
    ratio = target / max(leaf.size)
    new_size = (max(1, int(leaf.size[0] * ratio)), max(1, int(leaf.size[1] * ratio)))
    leaf, leaf_m = leaf.resize(new_size), leaf_m.resize(new_size)
    px, py = rng.randint(0, out_size - new_size[0]), rng.randint(0, out_size - new_size[1])
    canvas.paste(leaf, (px, py), leaf_m.filter(ImageFilter.GaussianBlur(1.5)))  # soft edge
    full_mask = Image.new("L", (out_size, out_size), 0)
    full_mask.paste(leaf_m, (px, py))
    return canvas, full_mask


class LeafDataset(Dataset):
    """Rows of a split CSV -> (image tensor, label, row index).

    paste_p > 0 replaces the background of PlantVillage images that have a segmented copy.
    deterministic=True gives every image the same texture, scale and position on every
    call; it is used to score the validation split with pasted backgrounds."""

    def __init__(self, rows, root, transform, textures=(), paste_p=0.0,
                 deterministic=False, seed=0):
        self.rows, self.root, self.transform = rows, Path(root), transform
        self.textures, self.paste_p = list(textures), paste_p
        self.deterministic, self.seed = deterministic, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = load_rgb(self.root / row["path"])
        if self.paste_p > 0 and self.textures and row.get("seg_path"):
            rng = random.Random(self.seed * 1_000_003 + i) if self.deterministic else random
            if rng.random() < self.paste_p:
                mask = leaf_mask(self.root / row["seg_path"], img.size)
                texture = load_rgb(self.textures[rng.randrange(len(self.textures))])
                img, _ = paste_on_texture(img, mask, texture, rng)
        return self.transform(img), int(row["label"]), i


def split_dataset(split: str, root, transform, textures=()) -> LeafDataset:
    rows = read_csv(SPLIT_FILES[split])
    if split == "pv_val_paste":
        return LeafDataset(rows, root, transform, textures, paste_p=1.0, deterministic=True)
    return LeafDataset(rows, root, transform)


def texture_files(dtd_root) -> list[Path]:
    files = list_images(dtd_root)
    if not files:
        raise FileNotFoundError(f"No texture images under {dtd_root}. Run 00_download_data.sh")
    return files


def balanced_sampler(labels, num_classes: int, generator=None) -> WeightedRandomSampler:
    """Class-balanced sampling: every class is drawn equally often (275 vs 5,357 images)."""
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    weights = 1.0 / counts[labels]
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                 num_samples=len(labels), replacement=True, generator=generator)
