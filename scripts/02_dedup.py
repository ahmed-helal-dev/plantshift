"""Perceptual-hash duplicate check.

1. Computes a 64-bit perceptual hash (pHash) of every PlantVillage and PlantDoc image.
2. Inside PlantDoc, near-duplicates (Hamming distance <= --thresh) are reduced to one
   copy; if the copies carry different labels, all of them are dropped.
3. Drops every PlantDoc image that is a near-duplicate of a PlantVillage image.
Writes artifacts/phash/{pv,pd}.csv, artifacts/dedup/pd_clean.csv, pd_removed.csv
and outputs/tables/pd_dedup_summary.*
  python scripts/02_dedup.py --thresh 5
"""
import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ARTIFACTS, OUTPUTS, class_names, data_root, read_csv, write_csv
from src.common import write_table
from src.hashing import UnionFind, hamming, link_near_duplicates, phash_file, to_uint64


def hash_all(rows, root, cache: Path) -> list[str]:
    """pHash of every row, cached in a CSV so a rerun only hashes new files."""
    known = {r["path"]: r["phash"] for r in read_csv(cache)} if cache.exists() else {}
    todo = [r["path"] for r in rows if r["path"] not in known]
    with ThreadPoolExecutor(8) as pool:
        for path, h in zip(todo, pool.map(lambda p: phash_file(root / p), todo)):
            known[path] = h
    write_csv(cache, [{"path": r["path"], "phash": known[r["path"]]} for r in rows])
    return [known[r["path"]] for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root")
    ap.add_argument("--thresh", type=int, default=5, help="max Hamming distance (of 64 bits)")
    args = ap.parse_args()
    root = data_root(args.data_root)
    pv = read_csv(ARTIFACTS / "index" / "pv_all.csv")
    pd = read_csv(ARTIFACTS / "index" / "pd_all.csv")
    pv_hex = hash_all(pv, root, ARTIFACTS / "phash" / "pv.csv")
    pd_hex = hash_all(pd, root, ARTIFACTS / "phash" / "pd.csv")

    removed = [{**r, "reason": "unreadable", "matched": "", "distance": ""}
               for r, h in zip(pd, pd_hex) if not h]
    ok = [i for i, h in enumerate(pd_hex) if h]
    hashes = to_uint64([pd_hex[i] for i in ok])

    # Step 2: near-duplicates inside PlantDoc (train and test folders were merged).
    uf = UnionFind(len(ok))
    link_near_duplicates(uf, hashes, list(range(len(ok))), args.thresh)
    survivors = []
    for group in uf.groups():
        group.sort(key=lambda g: pd[ok[g]]["path"])
        rows = [pd[ok[g]] for g in group]
        dist = [int(hamming(hashes[group[0]], hashes[[g]])[0]) for g in group]
        if len({r["label"] for r in rows}) == 1:
            survivors.append(rows[0])                       # keep the first copy only
            removed += [{**r, "reason": "duplicate_in_plantdoc", "matched": rows[0]["path"],
                         "distance": d} for r, d in zip(rows[1:], dist[1:])]
        else:                                               # same photo, different labels
            removed += [{**r, "reason": "duplicate_label_conflict", "matched": rows[0]["path"],
                         "distance": d} for r, d in zip(rows, dist)]

    # Step 3: PlantDoc images that also appear in PlantVillage.
    pv_ok = [i for i, h in enumerate(pv_hex) if h]
    pv_hashes = to_uint64([pv_hex[i] for i in pv_ok])
    hex_of = {r["path"]: h for r, h in zip(pd, pd_hex)}
    clean = []
    for r in sorted(survivors, key=lambda r: r["path"]):
        d = hamming(int(hex_of[r["path"]], 16), pv_hashes)
        j = int(d.argmin())
        if d[j] <= args.thresh:
            removed.append({**r, "reason": "near_duplicate_of_plantvillage",
                            "matched": pv[pv_ok[j]]["path"], "distance": int(d[j])})
        else:
            clean.append(r)

    write_csv(ARTIFACTS / "dedup" / "pd_clean.csv", clean, ["path", "label", "orig_split"])
    for folder in (ARTIFACTS / "dedup", OUTPUTS / "tables"):       # the second copy is committed
        write_csv(folder / "pd_removed.csv", removed,
                  ["path", "label", "orig_split", "reason", "matched", "distance"])
    names = class_names()
    before, after = Counter(r["label"] for r in pd), Counter(r["label"] for r in clean)
    summary = [{"class": n, "before": before[str(i)], "removed": before[str(i)] - after[str(i)],
                "after": after[str(i)]} for i, n in enumerate(names)]
    summary.append({"class": "TOTAL", "before": len(pd), "removed": len(pd) - len(clean),
                    "after": len(clean)})
    write_table(OUTPUTS / "tables" / "pd_dedup_summary", summary)
    print(f"PlantDoc: {len(pd)} -> {len(clean)} images. Removed by reason:",
          dict(Counter(r["reason"] for r in removed)))


if __name__ == "__main__":
    main()
