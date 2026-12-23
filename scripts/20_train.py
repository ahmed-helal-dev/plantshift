"""Fine-tune a timm classifier on PlantVillage lab images only.

  python scripts/20_train.py --variant plain     --seed 0   # plain model (A1 off)
  python scripts/20_train.py --variant strong    --seed 0   # A1 on, A2 off
  python scripts/20_train.py --variant strong_bg --seed 0   # A2 on = the final model
  python scripts/20_train.py --variant plain --linear-probe --lr 1e-3 --seed 0      # A3
  python scripts/20_train.py --variant strong --train-split fewshot_train --no-val \
      --epochs 5 --lr 3e-5 --init-from artifacts/runs/r50_strong_bg_s0/model.pt \
      --name r50_fewshot_s0                                 # few-shot fallback
Add --out-root /content/drive/MyDrive/plantshift/runs on Colab, and --resume after a
disconnect. Output: <out-root>/<name>/{config.json, log.csv, last.pt, model.pt}
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.common import (ARTIFACTS, OUTPUTS, SPLIT_FILES, append_csv, class_names, data_root, get_device,
                        read_csv, seed_everything)
from src.data import (LeafDataset, balanced_sampler, eval_transform, split_dataset,
                      texture_files, train_transform)
from src.engine import predict
from src.metrics import macro_f1
from src.model import build_model, load_model, save_model


def get_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["plain", "strong", "strong_bg"], default="plain")
    ap.add_argument("--linear-probe", action="store_true", help="A3: train the last layer only")
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--pretrained", type=int, default=1, help="1 = start from ImageNet weights")
    ap.add_argument("--init-from", help="start from this model.pt instead (few-shot)")
    ap.add_argument("--train-split", default="pv_train")
    ap.add_argument("--no-val", action="store_true", help="skip validation (few-shot run)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--paste-p", type=float, default=0.8, help="strong_bg: share pasted")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--val-workers", type=int, help="validation loaders (default: same as --workers)")
    ap.add_argument("--data-root")
    ap.add_argument("--dtd-root", help="default: <data>/dtd")
    ap.add_argument("--out-root", default=str(ARTIFACTS / "runs"))
    ap.add_argument("--name", help="default: r50_<variant>_s<seed> or r50_probe_s<seed>")
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def main():
    a = get_args()
    seed_everything(a.seed)
    torch.backends.cudnn.benchmark = True                 # fastest convolution algorithms
    dev = get_device()
    use_amp = dev.type == "cuda"                          # mixed precision on the GPU only
    root, names = data_root(a.data_root), class_names()
    k = len(names)
    if a.init_from:                                       # few-shot: keep the old architecture
        init_model, init_meta = load_model(a.init_from, dev)
        a.arch, a.img_size = init_meta["arch"], init_meta["img_size"]
    name = a.name or (f"{a.arch.replace('resnet', 'r')}_"
                      f"{'probe' if a.linear_probe else a.variant}_s{a.seed}")
    out = Path(a.out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "last.pt"
    if ckpt_path.exists() and not a.resume:
        sys.exit(f"{out} already exists. Use --resume to continue it, or a new --name.")
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    need_textures = a.variant == "strong_bg" or not a.no_val
    textures = texture_files(a.dtd_root or root / "dtd") if need_textures else []
    rows = read_csv(SPLIT_FILES[a.train_split])
    labels = np.array([int(r["label"]) for r in rows])
    train_ds = LeafDataset(rows, root, train_transform(a.variant, a.img_size), textures,
                           paste_p=a.paste_p if a.variant == "strong_bg" else 0.0)
    gen = torch.Generator().manual_seed(a.seed)
    train_dl = DataLoader(train_ds, a.batch_size, sampler=balanced_sampler(labels, k, gen),
                          num_workers=a.workers, pin_memory=use_amp,
                          drop_last=len(rows) > a.batch_size, generator=gen,
                          persistent_workers=a.workers > 0)
    val_dls = {} if a.no_val else {
        s: DataLoader(split_dataset(s, root, eval_transform(a.img_size), textures),
                      batch_size=128, pin_memory=use_amp,
                      num_workers=a.workers if a.val_workers is None else a.val_workers)
        for s in ("pv_val", "pv_val_paste")}

    if a.init_from:
        model = init_model
    else:
        model = build_model(a.arch, k, bool(a.pretrained), a.linear_probe).to(dev)
    # Memory layout only: it changes the speed, not the maths. channels_last was 14x slower than
    # the default layout on our RTX 3050 laptop GPU (14 vs 203 images/s, PyTorch 2.15, CUDA 13.4).
    layout = torch.contiguous_format
    model = model.to(memory_format=layout)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * len(train_dl)
    warm = max(1, min(len(train_dl), steps // 10))        # linear warm-up, then cosine decay

    def lr_factor(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)

    start = 0
    if a.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start = ck["epoch"] + 1
        print(f"Resuming {name} at epoch {start}")

    for epoch in range(start, a.epochs):
        model.train()
        if a.linear_probe:
            model.eval()                                  # frozen BatchNorm statistics
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for x, y, _ in train_dl:
            x = x.to(dev, non_blocking=True).to(memory_format=layout)
            y = y.to(dev, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        row = {"epoch": epoch, "train_loss": round(loss_sum / seen, 4),
               "train_acc": round(correct / seen, 4), "lr": sched.get_last_lr()[0],
               "minutes": round((time.time() - t0) / 60, 2)}
        for split, dl in val_dls.items():
            probs, y_val = predict(model, dl, dev)
            row[f"{split}_macro_f1"] = round(macro_f1(y_val, probs.argmax(1), k), 4)
        print(json.dumps(row), flush=True)
        append_csv(out / "log.csv", row)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch}, ckpt_path)

    save_model(out / "model.pt", model, {"arch": a.arch, "class_names": names,
                                         "img_size": a.img_size, "run": name, "args": vars(a)})
    print("Saved", out / "model.pt")
    logs = OUTPUTS / "logs"                                # small copy that is committed
    logs.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "log.csv", logs / f"{name}.csv")


if __name__ == "__main__":
    main()
