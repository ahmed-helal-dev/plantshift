"""Results tables: mean +/- std over seeds, bootstrap CIs, paired bootstrap tests.
An experiment is 'Label=glob'; every run name matching the glob is one seed.

  python scripts/22_aggregate.py                          # default experiments, pd_test
  python scripts/22_aggregate.py --final "r50_strong_s[0-9]" --tag _A1   # paired vs strong
Writes outputs/tables/{main,paired,perclass,perclass_all}_<split><tag>.{csv,md} and two figures
(perclass = the final model with intervals, perclass_all = F1 and recall of every model).
--exp replaces the default list; --final must be the glob of one of the experiments.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common import ARTIFACTS, OUTPUTS, crop_index, load_class_map, load_preds, pretty_name
from src.common import write_table
from src.metrics import bootstrap, confusion, macro_f1, per_class, summarize

DEFAULT_EXPS = [
    "Trivial: majority class=majority",
    "Zero-shot: CLIP ViT-B/16=clip_vitb16",
    "A3: linear probe, frozen ResNet-50=r50_probe_s[0-9]",
    "Plain fine-tune (A1 off, A2 off)=r50_plain_s[0-9]",
    "+ strong augmentation (A1 on, A2 off)=r50_strong_s[0-9]",
    "+ background replacement (final)=r50_strong_bg_s[0-9]",
]


def load_runs(pattern: str, split: str):
    """All runs matching pattern on split -> (run names, y, [probs per run])."""
    suffix = f"__{split}.npz"
    runs = sorted(f.name[: -len(suffix)] for f in (ARTIFACTS / "preds").glob(pattern + suffix))
    preds = [load_preds(r, split) for r in runs]
    for p in preds[1:]:                                   # same images, same order
        assert (p["y"] == preds[0]["y"]).all() and (p["paths"] == preds[0]["paths"]).all()
    return runs, (preds[0]["y"] if preds else None), [p["probs"] for p in preds]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", action="append", help="'Label=run-glob' (repeatable)")
    ap.add_argument("--final", default="r50_strong_bg_s[0-9]", help="glob of the final model")
    ap.add_argument("--split", default="pd_test")
    ap.add_argument("--lab-split", default="pv_labtest")
    ap.add_argument("--B", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--tag", default="", help="suffix of the output file names, e.g. _A1")
    args = ap.parse_args()
    out = f"{args.split}{args.tag}"
    exps = [e.rpartition("=")[::2] for e in (args.exp or DEFAULT_EXPS)]
    cm_rows = load_class_map()
    k, crop_of = len(cm_rows), crop_index(cm_rows)
    tables, preds_of = [], {}
    for label, pattern in exps:
        runs, y, probs = load_runs(pattern, args.split)
        if not runs:
            print(f"skip '{label}': no predictions for {pattern} on {args.split}")
            continue
        preds = [p.argmax(1) for p in probs]
        preds_of[pattern] = (y, preds)
        seeds = [summarize(y, p, crop_of) for p in probs]
        f1s = np.array([s["macro_f1"] for s in seeds])
        (lo, hi), _ = bootstrap(lambda i: np.mean([macro_f1(y[i], p[i], k) for p in preds]),
                                len(y), args.B)
        row = {"experiment": label, "runs": len(runs), "macro_f1": float(f1s.mean()),
               "seed_std": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
               "ci95_low": float(lo), "ci95_high": float(hi)}
        for m in ("top1", "top3", "crop_acc", "ece"):
            row[m] = float(np.mean([s[m] for s in seeds]))
        lab_runs, lab_y, lab_probs = load_runs(pattern, args.lab_split)
        if lab_runs:
            lab = float(np.mean([macro_f1(lab_y, p.argmax(1), k) for p in lab_probs]))
            row.update({"lab_macro_f1": lab, "lab_to_field_gap": lab - row["macro_f1"]})
        tables.append(row)
    if not tables:
        sys.exit("No predictions found. Run 21_evaluate.py first.")
    write_table(OUTPUTS / "tables" / f"main_{out}", tables)
    every = [{"class": pretty_name(r)} for r in cm_rows]
    for label, pattern in exps:
        if pattern in preds_of:
            y, preds = preds_of[pattern]
            scores = np.mean([per_class(y, p, k)[1:3] for p in preds], axis=0)   # recall, F1
            for c, row in enumerate(every):
                row[f"{label}: F1"], row[f"{label}: recall"] = map(float, scores[::-1, c])
    write_table(OUTPUTS / "tables" / f"perclass_all_{out}", every)

    if args.final not in preds_of:
        sys.exit(f"Final model {args.final} has no predictions on {args.split}.")
    y, final = preds_of[args.final]
    paired = []
    for label, pattern in exps:                           # same resamples for both models
        if pattern == args.final or pattern not in preds_of:
            continue
        other = preds_of[pattern][1]

        def diff(i, other=other):
            return (np.mean([macro_f1(y[i], p[i], k) for p in final])
                    - np.mean([macro_f1(y[i], p[i], k) for p in other]))
        (lo, hi), values = bootstrap(diff, len(y), args.B)
        paired.append({"final_minus": label, "delta_macro_f1": float(diff(np.arange(len(y)))),
                       "ci95_low": float(lo), "ci95_high": float(hi),
                       "p_delta_le_0": float((values <= 0).mean())})
    if paired:
        write_table(OUTPUTS / "tables" / f"paired_{out}", paired)

    def class_f1(i):                                      # NaN when a class is not resampled
        out = []
        for p in final:
            f1, support = per_class(y[i], p[i], k)[2:]
            out.append(np.where(support > 0, f1, np.nan))
        return np.nanmean(out, axis=0)
    (lo, hi), _ = bootstrap(class_f1, len(y), args.B)
    prec, rec, f1 = (np.mean([per_class(y, p, k)[j] for p in final], axis=0) for j in range(3))
    support = np.bincount(y, minlength=k)
    rows = [{"class": pretty_name(cm_rows[c]), "n_test": int(support[c]),
             "precision": float(prec[c]), "recall": float(rec[c]), "f1": float(f1[c]),
             "f1_ci_low": float(lo[c]), "f1_ci_high": float(hi[c])} for c in range(k)]
    write_table(OUTPUTS / "tables" / f"perclass_{out}", rows)

    figs = OUTPUTS / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    order = np.argsort(f1)
    fig, ax = plt.subplots(figsize=(6, 7))
    ax.barh(range(k), f1[order], xerr=[f1[order] - lo[order], hi[order] - f1[order]],
            color="#4C72B0", capsize=2)
    ax.set_yticks(range(k), [rows[c]["class"] for c in order], fontsize=7)
    ax.set_xlabel("F1 on " + args.split + " (mean of seeds, 95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(figs / f"perclass_f1_{out}.png", dpi=200)
    cm = sum(confusion(y, p, k) for p in final).astype(float)
    cm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    short = [r["name"] for r in cm_rows]
    ax.set_xticks(range(k), short, rotation=90, fontsize=6)
    ax.set_yticks(range(k), short, fontsize=6)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(figs / f"confusion_{out}.png", dpi=200)
    for r in tables:
        print(f"{r['experiment']:48s} macro-F1 {r['macro_f1']:.3f} +/- {r['seed_std']:.3f} "
              f"[{r['ci95_low']:.3f}, {r['ci95_high']:.3f}]")


if __name__ == "__main__":
    main()
