"""Leaf-grouped PlantVillage splits and the frozen test sets.

PlantVillage has several photos of the same physical leaf, so a random split would put
copies of one leaf in training AND test. We therefore split GROUPS of images:
  * images that leaf-map.json assigns to the same leaf form one group;
  * an image the leaf map does not list joins every image within pHash distance
    --thresh. Two listed images are never merged by pHash: different soybean leaves have
    such similar outlines that this chained 3,415 of 5,090 images into one group.
Groups go to train / val / lab-test (about 70/10/20 of each class) with a fixed seed.
PlantDoc (after 02_dedup.py) is the field test set. Both test sets are then FROZEN:
sorted file list + SHA-256 in splits/, recorded in splits/FROZEN.json.
  python scripts/03_make_splits.py
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import date
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ARTIFACTS, OUTPUTS, SPLITS, class_names, data_root, read_csv, write_csv
from src.common import write_table
from src.hashing import (FROZEN_JSON, UnionFind, content_sha256, link_near_duplicates,
                         list_sha256, to_uint64)


def leaf_lookup(leaf_map: dict) -> dict:
    """leaf-map.json: {"frec_scab 3058": ["Apple___Apple_scab:::29.0"], ...}
    -> {(class folder, photo tag): leaf id}. The tag is the part of the file name after
    '___', lower-cased: '...___FREC_Scab 3058.JPG' -> 'frec_scab 3058'."""
    lookup = {}
    for tag, values in leaf_map.items():
        for v in values if isinstance(values, list) else [values]:
            folder, _, number = str(v).partition(":::")
            lookup[(folder, tag.strip().lower())] = f"{folder}:::{number}"
    return lookup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root")
    ap.add_argument("--leaf-map", help="default: <data>/plantvillage/leaf-map.json")
    ap.add_argument("--thresh", type=int, default=5)
    ap.add_argument("--seed", type=int, default=433)
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.10)
    ap.add_argument("--min-test", type=int, default=40, help="flag PlantDoc classes below this")
    ap.add_argument("--force", action="store_true", help="overwrite a frozen split (DON'T)")
    args = ap.parse_args()
    if FROZEN_JSON.exists() and not args.force:
        sys.exit("The test sets are already frozen (splits/FROZEN.json). Refusing to rebuild.")
    root = data_root(args.data_root)
    leaf_map_path = Path(args.leaf_map or root / "plantvillage" / "leaf-map.json")
    lookup = leaf_lookup(json.loads(leaf_map_path.read_text(encoding="utf-8")))
    phash = {r["path"]: r["phash"] for r in read_csv(ARTIFACTS / "phash" / "pv.csv")}

    by_class = defaultdict(list)
    for r in read_csv(ARTIFACTS / "index" / "pv_all.csv"):
        if phash.get(r["path"]):                     # skip unreadable files
            by_class[int(r["label"])].append(r)
    rng, out = random.Random(args.seed), {"train": [], "val": [], "labtest": []}
    coverage, unmatched = Counter(), []
    for label in sorted(by_class):
        rows = sorted(by_class[label], key=lambda r: r["path"])
        uf, first_of_leaf, known = UnionFind(len(rows)), {}, [False] * len(rows)
        for i, r in enumerate(rows):
            p = Path(r["path"])
            tag = p.stem.split("___", 1)[-1].strip().lower()
            leaf = lookup.get((p.parent.name, tag))
            if leaf is None:
                unmatched.append(p.name)
                continue
            coverage[label] += 1
            known[i] = True
            if leaf in first_of_leaf:
                uf.union(i, first_of_leaf[leaf])
            else:
                first_of_leaf[leaf] = i
        hashes = to_uint64([phash[r["path"]] for r in rows])
        link_near_duplicates(uf, hashes, list(range(len(rows))), args.thresh, known)
        groups = sorted(uf.groups(), key=lambda g: rows[min(g)]["path"])
        rng.shuffle(groups)
        seen, n = 0, len(rows)
        for g in groups:                             # whole groups, never single images
            part = ("train" if seen < args.train * n else
                    "val" if seen < (args.train + args.val) * n else "labtest")
            seen += len(g)
            out[part] += [{**rows[i], "group": f"c{label}_g{min(g)}"} for i in g]

    for a, b in combinations(out, 2):                # leakage checks
        assert not {r["group"] for r in out[a]} & {r["group"] for r in out[b]}, (a, b)
        assert not {r["path"] for r in out[a]} & {r["path"] for r in out[b]}, (a, b)
    pd_test = read_csv(ARTIFACTS / "dedup" / "pd_clean.csv")
    for part, rows in out.items():
        write_csv(SPLITS / f"pv_{part}.csv", rows, ["path", "label", "group", "seg_path"])
    write_csv(SPLITS / "pd_test.csv", pd_test, ["path", "label"])

    frozen = {}
    for fname, csv_name, rows in [("test_set_files.txt", "pd_test.csv", pd_test),
                                  ("labtest_set_files.txt", "pv_labtest.csv", out["labtest"])]:
        paths = sorted(r["path"] for r in rows)
        # No newline at the end: "shasum -a 256 splits/<file>" must print the same hash.
        (SPLITS / fname).write_text("\n".join(paths), encoding="utf-8", newline="\n")
        (SPLITS / fname).with_suffix(".sha256").write_text(
            f"{list_sha256(paths)}  {fname}\n", encoding="utf-8", newline="\n")
        frozen[fname] = {"csv": csv_name, "n_images": len(paths),
                         "list_sha256": list_sha256(paths),
                         "content_sha256": content_sha256(paths, root),
                         "frozen_on": date.today().isoformat()}
    FROZEN_JSON.write_text(json.dumps(frozen, indent=2), encoding="utf-8")

    names, table = class_names(), []
    n_pd = Counter(int(r["label"]) for r in pd_test)
    for k, name in enumerate(names):
        c = {p: sum(int(r["label"]) == k for r in out[p]) for p in out}
        total = sum(c.values())
        table.append({"class": name, **c, "pd_test": n_pd[k],
                      "leafmap_coverage": round(coverage[k] / max(1, total), 3)})
        if n_pd[k] < args.min_test:
            print(f"WARNING: {name} has only {n_pd[k]} PlantDoc test images (< {args.min_test})")
    write_table(OUTPUTS / "tables" / "split_counts", table)
    total_pv = sum(len(v) for v in out.values())
    print({p: len(v) for p, v in out.items()}, "PlantDoc test:", len(pd_test))
    print(f"Leaf-map coverage: {sum(coverage.values())}/{total_pv} images. "
          f"Unmatched examples: {unmatched[:5]}")
    for fname, info in frozen.items():
        print(f"FROZEN {fname}: {info['n_images']} images, SHA-256 {info['list_sha256']}")


if __name__ == "__main__":
    main()
