"""Shared helpers used by every script: paths, seeds, the class map and CSV files.

No personal path is hard-coded. The data folder comes from --data-root, else the
PLANT_DATA environment variable, else <repo>/data.
"""
from __future__ import annotations

import csv
import os
import random
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]      # repository root
SPLITS = REPO / "splits"                         # committed split files (small CSV/TXT)
ARTIFACTS = REPO / "artifacts"                   # derived files: index, hashes, runs, predictions
OUTPUTS = REPO / "outputs"                       # tables and figures used in the reports
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SPLIT_FILES = {                                  # split name -> CSV file with path,label
    "pv_train": SPLITS / "pv_train.csv",
    "pv_val": SPLITS / "pv_val.csv",
    "pv_val_paste": SPLITS / "pv_val.csv",       # same images, leaves pasted on textures
    "pv_labtest": SPLITS / "pv_labtest.csv",     # 20% PlantVillage lab test
    "pd_test": SPLITS / "pd_test.csv",           # the frozen PlantDoc field test set
    "pd_rest": SPLITS / "pd_rest.csv",           # pd_test minus the 270 spot-check images
    "fewshot_train": SPLITS / "fewshot_train.csv",  # the 270 spot-check images
}


def data_root(arg: str | None = None) -> Path:
    """Folder that holds plantvillage/, plantdoc/ and dtd/."""
    return Path(arg or os.environ.get("PLANT_DATA") or REPO / "data").resolve()


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows: list[dict], fields: list[str] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_table(stem, rows: list[dict]) -> None:
    """Write rows as <stem>.csv and as a Markdown table <stem>.md (floats: 3 decimals)."""
    stem = Path(stem)
    write_csv(stem.with_suffix(".csv"), rows)
    fields = list(rows[0].keys())

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    lines += ["| " + " | ".join(fmt(r.get(f, "")) for f in fields) + " |" for r in rows]
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_csv(path, row: dict) -> None:
    """Append one row; write the header first if the file is new (used for training logs)."""
    path = Path(path)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            writer.writeheader()
        writer.writerow(row)


def load_class_map(path: Path = REPO / "configs" / "class_map.csv") -> list[dict]:
    rows = read_csv(path)
    rows.sort(key=lambda r: int(r["idx"]))
    assert [int(r["idx"]) for r in rows] == list(range(len(rows))), "idx must be 0..K-1"
    return rows


def class_names(cm: list[dict] | None = None) -> list[str]:
    return [r["name"] for r in (cm or load_class_map())]


def pretty_name(row: dict) -> str:
    """'tomato_early_blight' -> 'Tomato: early blight' (for figures and the demo)."""
    return f"{row['crop_name'].capitalize()}: {row['condition']}"


def crop_index(cm: list[dict] | None = None) -> np.ndarray:
    """crop_index()[c] = integer id of the crop of class c (for crop-level accuracy)."""
    cm = cm or load_class_map()
    crops = sorted({r["crop"] for r in cm})
    return np.array([crops.index(r["crop"]) for r in cm])


def on_disk(path) -> Path:
    """Where an image is stored. 83 PlantDoc test names contain '?', which Windows does not
    allow, so there the file is saved with the character U+F03F instead (as WSL and Cygwin
    do). The split lists and their hashes never change."""
    return Path(str(path).replace("?", "\uf03f")) if os.name == "nt" else Path(path)


def list_images(folder) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT)


def seed_everything(seed: int) -> None:
    """Fix every random number generator we use (Python, NumPy, PyTorch CPU and GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """NVIDIA GPU (Colab) if there is one, else the Apple GPU, else the CPU."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def pick(indices, n: int, seed: int) -> list[int]:
    """Choose n of the given indices with a fixed seed: the same choice every time.
    Grad-CAM and the failure analysis both call this, so they look at the same errors."""
    indices = sorted(int(i) for i in indices)
    return sorted(random.Random(seed).sample(indices, min(n, len(indices))))


def save_preds(run: str, split: str, probs, y, paths) -> Path:
    """Every evaluation writes artifacts/preds/<run>__<split>.npz in this one format."""
    out = ARTIFACTS / "preds" / f"{run}__{split}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, probs=np.asarray(probs, np.float32), y=np.asarray(y, np.int64),
                        paths=np.asarray(paths, dtype=str))
    return out


def load_preds(run: str, split: str) -> dict:
    z = np.load(ARTIFACTS / "preds" / f"{run}__{split}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}
