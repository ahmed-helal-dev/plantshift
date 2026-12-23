"""End-to-end smoke test on a tiny synthetic dataset (CPU only, about 10-15 minutes).

Copies the repository to a temporary folder, fabricates folders shaped like
PlantVillage, PlantDoc and DTD (drawn 'leaves' on noise), and runs every script with
tiny settings (ResNet-18 from scratch, 64x64 pixels, 1 epoch). It proves the code runs
end to end and that the leakage/duplicate checks work - not that the model is good.
  python tests/smoke_test.py          (add --keep to keep the temporary folder)
"""
import argparse
import csv
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]


def leaf(rng, color, size, noise_seed):
    """A coloured ellipse with darker 'lesions' on a random-noise background."""
    bg = np.random.default_rng(noise_seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    img = Image.fromarray(bg)
    w, h = rng.randint(size // 2, size - 8), rng.randint(size // 3, size - 8)
    x, y = rng.randint(0, size - w), rng.randint(0, size - h)
    draw = ImageDraw.Draw(img)
    draw.ellipse([x, y, x + w, y + h], fill=color)
    for _ in range(3):
        cx, cy = rng.randint(x + 2, x + w - 6), rng.randint(y + 2, y + h - 6)
        draw.ellipse([cx, cy, cx + 4, cy + 4], fill=tuple(c // 2 for c in color))
    return img, (x, y, w, h)


def make_data(root: Path, rng: random.Random):
    with open(REPO / "configs" / "class_map.csv", newline="", encoding="utf-8") as f:
        classes = list(csv.DictReader(f))
    leaf_map, seed = {}, 0
    for c in classes:
        k = int(c["idx"])
        color = ((k * 37) % 200 + 40, (k * 91) % 200 + 40, (k * 53) % 200 + 40)
        cdir = root / "plantvillage/raw/color" / c["pv_folder"]
        sdir = root / "plantvillage/raw/segmented" / c["pv_folder"]
        cdir.mkdir(parents=True)
        sdir.mkdir(parents=True)
        for n in range(16):
            tag, seed = f"SYN_C{k} {n}", seed + 1
            stem = f"{rng.getrandbits(64):016x}___{tag}"
            img, (x, y, w, h) = leaf(rng, color, 96, seed)
            img.save(cdir / f"{stem}.JPG")
            seg = Image.new("RGB", img.size)
            ImageDraw.Draw(seg).ellipse([x, y, x + w, y + h], fill=color)
            seg.save(sdir / f"{stem}_final_masked.jpg")
            if n % 4:                                     # 1 in 4 images not in the leaf map
                leaf_map.setdefault(tag.lower(), []).append(f"{c['pv_folder']}:::{n // 2}.0")
        for split, count in (("train", 9), ("test", 3)):
            d = root / "plantdoc" / split / c["pd_folder"]
            d.mkdir(parents=True)
            for n in range(count):
                seed += 1
                leaf(rng, color, 120, seed)[0].save(d / f"{split}_{n}.jpg")
    (root / "plantvillage/leaf-map.json").write_text(json.dumps(leaf_map))
    pd0, pd1 = root / "plantdoc/train", classes
    shutil.copy(pd0 / pd1[0]["pd_folder"] / "train_0.jpg", pd0 / pd1[0]["pd_folder"] / "dup.jpg")
    shutil.copy(pd0 / pd1[1]["pd_folder"] / "train_0.jpg", pd0 / pd1[2]["pd_folder"] / "clash.jpg")
    pv_img = sorted((root / "plantvillage/raw/color" / pd1[3]["pv_folder"]).glob("*.JPG"))[0]
    Image.open(pv_img).save(root / "plantdoc/test" / pd1[3]["pd_folder"] / "from_pv.jpg")
    tex = root / "dtd/dtd/images/synthetic"
    tex.mkdir(parents=True)
    for n in range(5):
        Image.fromarray(np.random.default_rng(1000 + n).integers(0, 255, (128, 128, 3),
                                                                  dtype=np.uint8)).save(
            tex / f"t{n}.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    keep = ap.parse_args().keep
    tmp = Path(tempfile.mkdtemp(prefix="plantshift_smoke_"))
    repo = tmp / "repo"
    shutil.copytree(REPO, repo, ignore=shutil.ignore_patterns(
        "artifacts", "outputs", "data", ".git", "__pycache__", "splits"))
    (repo / "splits").mkdir()
    make_data(tmp / "data", random.Random(0))
    env = {**os.environ, "PLANT_DATA": str(tmp / "data"), "PYTHONIOENCODING": "utf-8"}

    def run(*cmd, ok=True):
        print("\n$", " ".join(cmd), flush=True)
        r = subprocess.run([sys.executable, *cmd], cwd=repo, env=env)
        assert (r.returncode == 0) == ok, f"unexpected exit code {r.returncode}: {cmd}"

    def read(rel):
        with open(repo / rel, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def fill(rel, column, values):
        rows = read(rel)
        for r in rows:
            r[column] = random.Random(r["id"]).choice(values)
        with open(repo / rel, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    tiny = ["--arch", "resnet18", "--pretrained", "0", "--epochs", "1", "--batch-size", "32",
            "--img-size", "64", "--workers", "0"]
    run("scripts/01_build_index.py")
    run("scripts/02_dedup.py")
    reasons = sorted(r["reason"] for r in read("artifacts/dedup/pd_removed.csv"))
    assert reasons == ["duplicate_in_plantdoc", "duplicate_label_conflict",
                       "duplicate_label_conflict", "near_duplicate_of_plantvillage"], reasons
    run("scripts/03_make_splits.py")
    run("scripts/05_verify_freeze.py", "--content")
    run("scripts/03_make_splits.py", ok=False)            # frozen: must refuse
    run("scripts/06_example_grid.py")
    run("scripts/07_paste_preview.py", "--n", "4")
    run("scripts/04_spot_check.py", "sample")
    fill("splits/spot_check.csv", "first_pass", ["ok", "ok", "ok", "wrong", "unsure"])
    run("scripts/04_spot_check.py", "summarize")
    run("scripts/10_baseline_majority.py", "--splits", "pv_val", "pd_test")
    if importlib.util.find_spec("open_clip"):
        run("scripts/11_baseline_clip.py", "--pretrained", "none", "--splits", "pd_test",
            "--workers", "0")
    for variant, seed in [("plain", 0), ("plain", 1), ("strong", 0), ("strong_bg", 0),
                          ("strong_bg", 1)]:
        run("scripts/20_train.py", "--variant", variant, "--seed", str(seed), *tiny)
    run("scripts/20_train.py", "--variant", "plain", "--linear-probe", "--lr", "1e-3", *tiny)
    run("scripts/20_train.py", "--variant", "plain", "--seed", "0", *tiny, ok=False)
    run("scripts/20_train.py", "--variant", "plain", "--seed", "0", *tiny[:4], "--epochs", "2",
        *tiny[6:], "--resume")
    for name in ["r18_plain_s0", "r18_plain_s1", "r18_strong_s0", "r18_strong_bg_s0",
                 "r18_strong_bg_s1", "r18_probe_s0"]:
        run("scripts/21_evaluate.py", "--run", name, "--workers", "0", "--splits", "pv_val",
            "pv_val_paste", "pv_labtest", "pd_test")
    run("scripts/21_evaluate.py", "--run", "r18_strong_bg_s0", "--workers", "0", "--splits",
        "pd_test", "--tta")
    run("scripts/22_aggregate.py", "--B", "200", "--final", "r18_strong_bg_s[0-9]",
        "--exp", "Majority=majority", "--exp", "CLIP=clip_vitb16", "--exp", "Probe=r18_probe_s[0-9]",
        "--exp", "Plain=r18_plain_s[0-9]", "--exp", "Strong=r18_strong_s[0-9]",
        "--exp", "Final=r18_strong_bg_s[0-9]", "--exp", "Final+TTA=r18_strong_bg_s0_tta")
    run("scripts/22_aggregate.py", "--B", "50", "--final", "r18_strong_s[0-9]", "--tag", "_A1",
        "--exp", "Plain=r18_plain_s[0-9]", "--exp", "Strong=r18_strong_s[0-9]")
    assert (repo / "outputs/tables/paired_pd_test_A1.md").exists()
    assert (repo / "outputs/tables/main_pd_test.md").read_text().count("\n") > 5  # not replaced
    models = ["plain=r18_plain_s0", "final=r18_strong_bg_s0"]
    run("scripts/30_gradcam.py", "sample", "--models", *models, "--n-err", "5", "--n-ok", "5")
    for col in ("mark_1", "mark_2"):
        fill("outputs/gradcam/marking_sheet.csv", col, ["lesion", "leaf", "background"])
    run("scripts/30_gradcam.py", "summarize")
    run("scripts/30_gradcam.py", "auto", "--models", *models, "--n", "20")
    run("scripts/32_gradcam_figure.py", "--plain", "r18_plain_s0", "--final", "r18_strong_bg_s0", "--n", "20")
    run("scripts/31_failure_analysis.py", "sample", "--run", "r18_strong_bg_s0", "--n", "10")
    fill("outputs/failures/failure_sheet.csv", "category",
         ["multiple leaves / whole plant", "cluttered background", "label noise"])
    run("scripts/31_failure_analysis.py", "count", "--run", "r18_strong_bg_s0")
    run("scripts/31_failure_analysis.py", "fix", "--run", "r18_strong_bg_s0")
    run("scripts/33_failure_figure.py")
    run("scripts/20_train.py", "--variant", "strong", "--train-split", "fewshot_train",
        "--no-val", "--lr", "3e-5", "--init-from", "artifacts/runs/r18_strong_bg_s0/model.pt",
        "--name", "r18_fewshot_s0", *tiny[4:])
    for name in ["r18_fewshot_s0", "r18_strong_bg_s0"]:
        run("scripts/21_evaluate.py", "--run", name, "--workers", "0", "--splits", "pd_rest")
    run("scripts/40_export_onnx.py", "--run", "r18_strong_bg_s0")
    run("scripts/41_quantize_int8.py", "--run", "r18_strong_bg_s0", "--n-calib", "32")
    run("scripts/41_quantize_int8.py", "--run", "r18_strong_bg_s0", "--n-calib", "32",
        "--per-channel")
    run("scripts/42_benchmark.py", "--run", "r18_strong_bg_s0", "--n-latency", "20")
    run("scripts/43_demo_photos.py", "--run", "r18_strong_bg_s0")
    run("-c", "from PIL import Image; from app import Predictor; "
              "p = Predictor('r18_strong_bg_s0'); s, cam, info = p(Image.new('RGB', (300, 200), "
              "'green')); assert len(s) == 5 and cam.size[0] > 0; print(info)")
    print(f"\nSMOKE TEST PASSED ({tmp})")
    if not keep:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
