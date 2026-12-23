"""Grad-CAM diagnosis, the beyond-lecture technique.

sample    : for each model, picks --n-err test errors and --n-ok correct predictions
            (fixed seed) and saves "image | heat map" pairs under anonymous ids, plus a
            marking sheet. key.csv says which model made each one: do not open it until
            both markers have finished (blind marking).
summarize : joins the sheet and the key and counts where the heat-map peak lies
            (lesion / leaf / background) per model and per correct/error, with the
            agreement between the two markers (Cohen's kappa).
auto      : objective check on PlantVillage validation leaves pasted on textures: the share
            of the Grad-CAM mass that falls on the leaf mask, per model.
  python scripts/30_gradcam.py sample --models plain=r50_plain_s0 final=r50_strong_bg_s0
  python scripts/30_gradcam.py summarize
  python scripts/30_gradcam.py auto --models plain=r50_plain_s0 final=r50_strong_bg_s0
"""
import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.common import (ARTIFACTS, OUTPUTS, SPLIT_FILES, class_names, data_root, get_device,
                        load_preds, pick, read_csv, write_csv, write_table)
from src.data import eval_transform, leaf_mask, load_rgb, paste_on_texture, texture_files
from src.gradcam import GradCAM, last_conv_layer, overlay
from src.metrics import bootstrap
from src.model import load_model

GC = OUTPUTS / "gradcam"
REGIONS = ("lesion", "leaf", "background")


def side_by_side(img: Image.Image, cam: np.ndarray, caption: str) -> Image.Image:
    s = cam.shape[0]
    canvas = Image.new("RGB", (2 * s, s + 30), "white")
    canvas.paste(img.resize((s, s)), (0, 30))
    canvas.paste(overlay(img, cam), (s, 30))
    ImageDraw.Draw(canvas).multiline_text((4, 2), caption, fill="black")
    return canvas


def load_models(specs, runs_root, device):
    for spec in specs:
        label, run = spec.split("=")
        model, meta = load_model(Path(runs_root) / run / "model.pt", device)
        yield label, run, model, meta


def sample(args, root, device):
    names, items = class_names(), []
    for label, run, model, meta in load_models(args.models, args.runs_root, device):
        pr = load_preds(run, args.split)
        y, pred = pr["y"], pr["probs"].argmax(1)
        chosen = (pick(np.nonzero(pred != y)[0], args.n_err, args.seed)
                  + pick(np.nonzero(pred == y)[0], args.n_ok, args.seed))
        cam, tf = GradCAM(model, last_conv_layer(model)), eval_transform(meta["img_size"])
        for i in chosen:
            img = load_rgb(root / str(pr["paths"][i]))
            heat, _ = cam(tf(img)[None].to(device), torch.tensor([int(pred[i])], device=device))
            caption = f"true: {names[y[i]]}\npred: {names[pred[i]]} ({pr['probs'][i].max():.2f})"
            items.append({"model": label, "run": run, "path": str(pr["paths"][i]),
                          "true": names[y[i]], "pred": names[pred[i]],
                          "conf": round(float(pr["probs"][i].max()), 3),
                          "correct": int(pred[i] == y[i]),
                          "image": side_by_side(img, heat[0], caption)})
        cam.remove()
    random.Random(args.seed).shuffle(items)               # hide which model is which
    (GC / "images").mkdir(parents=True, exist_ok=True)
    for n, it in enumerate(items):
        it["id"] = f"{n:03d}"
        it.pop("image").save(GC / "images" / f"{it['id']}.jpg", quality=90)
    write_csv(GC / "marking_sheet.csv",
              [{**it, "mark_1": "", "mark_2": "", "note": ""} for it in items],
              ["id", "true", "pred", "conf", "mark_1", "mark_2", "note"])
    write_csv(GC / "key.csv", items, ["id", "model", "run", "path", "correct"])
    print(f"{len(items)} images in {GC / 'images'}. Each marker fills mark_1 or mark_2 with "
          f"one of {REGIONS}. Do not open key.csv before both are done.")


def kappa(a, b) -> float:
    """Cohen's kappa: agreement between two markers, corrected for chance."""
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in REGIONS)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def summarize(args):
    key = {r["id"]: r for r in read_csv(GC / "key.csv")}
    sheet = read_csv(GC / "marking_sheet.csv")
    for col in ("mark_1", "mark_2"):
        bad = [r["id"] for r in sheet if r[col].strip().lower() not in REGIONS]
        if bad:
            print(f"WARNING: {col} missing or invalid for {len(bad)} images, e.g. {bad[:5]}")
    table = []
    for model in sorted({k["model"] for k in key.values()}):
        for outcome in ("error", "correct"):
            rows = [r for r in sheet if key[r["id"]]["model"] == model
                    and (key[r["id"]]["correct"] == "1") == (outcome == "correct")]
            for col in ("mark_1", "mark_2"):
                c = Counter(r[col].strip().lower() for r in rows)
                table.append({"model": model, "outcome": outcome, "marker": col, "n": len(rows),
                              **{reg: c[reg] for reg in REGIONS}})
    write_table(OUTPUTS / "tables" / "gradcam_marking", table)
    both = [r for r in sheet if r["mark_1"].strip().lower() in REGIONS
            and r["mark_2"].strip().lower() in REGIONS]
    if both:
        m1 = [r["mark_1"].strip().lower() for r in both]
        m2 = [r["mark_2"].strip().lower() for r in both]
        write_table(OUTPUTS / "tables" / "gradcam_agreement",
                    [{"images": len(both), "same_mark": sum(x == y for x, y in zip(m1, m2)),
                      "kappa": kappa(m1, m2)}])
        print(f"Agreement {np.mean([x == y for x, y in zip(m1, m2)]):.3f}, "
              f"Cohen's kappa {kappa(m1, m2):.2f} on {len(both)} images")
    for t in table:
        print(t)


def auto(args, root, device):
    rows = [r for r in read_csv(SPLIT_FILES["pv_val"]) if r["seg_path"]]
    chosen = pick(range(len(rows)), args.n, args.seed)
    textures = texture_files(args.dtd_root or root / "dtd")
    shares, table = {}, []
    for label, run, model, meta in load_models(args.models, args.runs_root, device):
        cam, tf, s = GradCAM(model, last_conv_layer(model)), eval_transform(meta["img_size"]), []
        area = []
        for j in chosen:
            rng = random.Random(args.seed * 1_000_003 + j)  # same composite for every model
            img = load_rgb(root / rows[j]["path"])
            mask = leaf_mask(root / rows[j]["seg_path"], img.size)
            texture = load_rgb(textures[rng.randrange(len(textures))])
            comp, m = paste_on_texture(img, mask, texture, rng)
            heat, _ = cam(tf(comp)[None].to(device))
            on_leaf = np.asarray(m.resize((heat.shape[2], heat.shape[1]))) > 127
            s.append(float((heat[0] * on_leaf).sum() / max(heat[0].sum(), 1e-8)))
            area.append(float(on_leaf.mean()))
        cam.remove()
        shares[label] = np.array(s)
        (lo, hi), _ = bootstrap(lambda i, v=shares[label]: v[i].mean(), len(s))
        table.append({"model": label, "run": run, "n": len(s),
                      "cam_share_on_leaf": float(np.mean(s)), "ci95_low": float(lo),
                      "ci95_high": float(hi), "leaf_area_share": float(np.mean(area))})
    if len(shares) == 2:
        (a, va), (b, vb) = shares.items()
        (lo, hi), _ = bootstrap(lambda i: vb[i].mean() - va[i].mean(), len(va))
        print(f"{b} - {a}: {vb.mean() - va.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    write_table(OUTPUTS / "tables" / "gradcam_auto", table)
    for t in table:
        print(t)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["sample", "summarize", "auto"])
    ap.add_argument("--models", nargs="+", default=["plain=r50_plain_s0",
                                                    "final=r50_strong_bg_s0"])
    ap.add_argument("--runs-root", default=str(ARTIFACTS / "runs"))
    ap.add_argument("--split", default="pd_test")
    ap.add_argument("--n-err", type=int, default=50)
    ap.add_argument("--n-ok", type=int, default=50)
    ap.add_argument("--n", type=int, default=300, help="auto mode: number of images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root")
    ap.add_argument("--dtd-root")
    args = ap.parse_args()
    device = get_device()
    root = data_root(args.data_root)
    if args.mode == "sample":
        sample(args, root, device)
    elif args.mode == "summarize":
        summarize(args)
    else:
        auto(args, root, device)


if __name__ == "__main__":
    main()
