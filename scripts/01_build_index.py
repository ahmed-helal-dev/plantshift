"""Build the image index of the 27 shared classes.

Reads configs/class_map.csv, lists the PlantVillage colour images (with their
segmented copy, used for background replacement) and the PlantDoc images (its
train/ and test/ folders merged: we train on neither). Writes
artifacts/index/pv_all.csv, artifacts/index/pd_all.csv, outputs/tables/class_counts.*
  python scripts/01_build_index.py
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ARTIFACTS, OUTPUTS, data_root, list_images, load_class_map, write_csv
from src.common import write_table


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root")
    args = ap.parse_args()
    root = data_root(args.data_root)
    pv_color = root / "plantvillage" / "raw" / "color"
    pv_seg = root / "plantvillage" / "raw" / "segmented"
    pd_dir = root / "plantdoc"

    pv_rows, pd_rows, counts, problems = [], [], [], []
    for c in load_class_map():
        label = int(c["idx"])
        folder = pv_color / c["pv_folder"]
        if not folder.is_dir():
            problems.append(f"missing PlantVillage folder: {folder}")
        pv_imgs = list_images(folder) if folder.is_dir() else []
        # Match on the photo tag after "___": the colour files of corn common rust have no
        # "<id>___" prefix ("RS_Rust 1563.JPG"), but their segmented copies do.
        tags = defaultdict(list)
        for s in list_images(pv_seg / c["pv_folder"]):
            tags[s.stem.removesuffix("_final_masked").split("___", 1)[-1]].append(s)
        n_seg = 0
        for p in pv_imgs:
            seg = pv_seg / c["pv_folder"] / f"{p.stem}_final_masked.jpg"
            same_tag = tags.get(p.stem, [])
            if not seg.exists() and len(same_tag) == 1:
                seg = same_tag[0]
            n_seg += seg.exists()
            pv_rows.append({"path": p.relative_to(root).as_posix(), "label": label,
                            "seg_path": seg.relative_to(root).as_posix() if seg.exists() else ""})
        n_pd = {}
        for split in ("train", "test"):
            folder = pd_dir / split / c["pd_folder"]
            if not folder.is_dir():
                problems.append(f"missing PlantDoc folder: {folder}")
            imgs = list_images(folder) if folder.is_dir() else []
            n_pd[split] = len(imgs)
            pd_rows += [{"path": p.relative_to(root).as_posix(), "label": label,
                         "orig_split": split} for p in imgs]
        counts.append({"idx": label, "class": c["name"], "pv": len(pv_imgs),
                       "pv_segmented": n_seg, "pd_train": n_pd["train"],
                       "pd_test": n_pd["test"], "pd_total": n_pd["train"] + n_pd["test"]})

    if problems:
        print("\n".join(problems))
        sys.exit("Fix configs/class_map.csv (exact folder names) or the data, then rerun.")
    write_csv(ARTIFACTS / "index" / "pv_all.csv", pv_rows)
    write_csv(ARTIFACTS / "index" / "pd_all.csv", pd_rows)
    totals = {"idx": "", "class": "TOTAL"}
    totals.update({k: sum(r[k] for r in counts) for k in counts[0] if k not in totals})
    write_table(OUTPUTS / "tables" / "class_counts", counts + [totals])
    for r in counts + [totals]:
        print(f"{r['class']:32s} PV {r['pv']:6} (seg {r['pv_segmented']:6})  PD {r['pd_total']:5}")
    print("Proposal Table I expects 36,866 PlantVillage and 2,576 PlantDoc images.")


if __name__ == "__main__":
    main()
