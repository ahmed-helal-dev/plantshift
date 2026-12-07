"""Lab 6b - Pretrained baseline: CLIP ViT-B/16 zero-shot, no task-specific training (owner: AA).

Each class gets a few text prompts ("a photo of a tomato leaf with early blight");
their embeddings are averaged into one class vector. An image is assigned the class
whose vector has the highest cosine similarity with the image embedding.
The prompts below are fixed before scoring PlantDoc; check them on pv_val only.
  python scripts/11_baseline_clip.py --splits pv_val pv_labtest pd_test
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import open_clip
import torch
from torch.utils.data import DataLoader

from src.common import crop_index, data_root, load_class_map, save_preds
from src.data import split_dataset
from src.metrics import summarize

TEMPLATES = ["a photo of a {}.", "a close-up photo of a {}.", "a photo of a {}, a plant disease.",
             "a field photo of a {}."]


def description(row: dict) -> str:
    if row["condition"] == "healthy":
        return f"healthy {row['crop_name']} leaf"
    return f"{row['crop_name']} leaf with {row['condition']}"


@torch.no_grad()
def class_vectors(model, tokenizer, device) -> torch.Tensor:
    vectors = []
    for row in load_class_map():
        tokens = tokenizer([t.format(description(row)) for t in TEMPLATES]).to(device)
        emb = model.encode_text(tokens).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        mean = emb.mean(0)
        vectors.append(mean / mean.norm())
    return torch.stack(vectors)                        # [K, D], unit length


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["pv_val", "pv_labtest", "pd_test"])
    ap.add_argument("--arch", default="ViT-B-16")
    ap.add_argument("--pretrained", default="openai", help="'none' = random weights (tests)")
    ap.add_argument("--name", default="clip_vitb16")
    ap.add_argument("--data-root")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pretrained = None if args.pretrained == "none" else args.pretrained
    model, _, preprocess = open_clip.create_model_and_transforms(args.arch, pretrained=pretrained)
    model = model.to(device).eval()
    text = class_vectors(model, open_clip.get_tokenizer(args.arch), device)
    for split in args.splits:
        ds = split_dataset(split, data_root(args.data_root), preprocess)
        probs, ys = [], []
        with torch.no_grad():
            for x, y, _ in DataLoader(ds, batch_size=64, num_workers=args.workers):
                img = model.encode_image(x.to(device)).float()
                img = img / img.norm(dim=-1, keepdim=True)
                probs.append((100.0 * img @ text.T).softmax(1).cpu().numpy())
                ys.append(y.numpy())
        probs, y = np.concatenate(probs), np.concatenate(ys)
        save_preds(args.name, split, probs, y, [r["path"] for r in ds.rows])
        print(split, {m: round(v, 4) for m, v in summarize(y, probs, crop_index()).items()})


if __name__ == "__main__":
    main()
