"""Label spot check of the PlantDoc test set.

sample    : draws --per-class test images per class with a fixed seed and writes
            splits/spot_check.csv (the images to check), splits/fewshot_train.csv (the
            same images, for the few-shot fallback) and splits/pd_rest.csv (all others).
first-pass: copies splits/spot_check_marks/first_pass.csv (one verdict and reason for all
            270 images) into spot_check.csv.
pages     : writes one review page per team member to outputs/spot_check/. The pages hold the
            images the first pass marked wrong or unsure and one random ok image per class,
            without showing its verdict.
merge     : reads the members' final marks from splits/spot_check_marks/<member>.txt. A member's
            verdict replaces the first-pass verdict of that image.
summarize : label-error rate per class and overall, and how often the members agreed.

Marking rules: ok     = the crop and the condition of the label are believable;
               wrong  = clearly another crop or condition, or no leaf of that crop at all
                        (a caption in the photo or the original file name counts as evidence);
               unsure = the photo is too small, blurred or ambiguous to decide.
  python scripts/04_spot_check.py sample
  python scripts/04_spot_check.py first-pass
  python scripts/04_spot_check.py pages --members Ahmed Abdullah Mohammad
  python scripts/04_spot_check.py merge
  python scripts/04_spot_check.py summarize
"""
import argparse
import base64
import html
import io
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import (OUTPUTS, SPLITS, class_names, data_root, load_class_map, pretty_name,
                        read_csv, write_csv, write_table)
from src.data import load_rgb

CSV = SPLITS / "spot_check.csv"
MARKS = SPLITS / "spot_check_marks"
FIELDS = ["id", "path", "label", "class", "first_pass", "reason", "review", "reviewed_by"]
CODE = {"o": "ok", "w": "wrong", "u": "unsure"}


def sample(args):
    if CSV.exists() and not args.force:
        sys.exit("splits/spot_check.csv exists (it may already hold verdicts). Use --force.")
    names, by_class = class_names(), defaultdict(list)
    test = read_csv(SPLITS / "pd_test.csv")
    for r in test:
        by_class[int(r["label"])].append(r)
    rng, chosen = random.Random(args.seed), []
    for k in sorted(by_class):
        rows = sorted(by_class[k], key=lambda r: r["path"])
        picked = rng.sample(rows, min(args.per_class, len(rows)))
        chosen += [{"id": f"{k:02d}-{n}", "path": r["path"], "label": k, "class": names[k]}
                   for n, r in enumerate(picked)]
    write_csv(CSV, chosen, FIELDS)
    picked_paths = {r["path"] for r in chosen}
    write_csv(SPLITS / "fewshot_train.csv", chosen, ["path", "label"])
    write_csv(SPLITS / "pd_rest.csv", [r for r in test if r["path"] not in picked_paths],
              ["path", "label"])
    print(f"{len(chosen)} images to check ({len(test) - len(chosen)} others).")


def first_pass(args):
    marks = {m["id"]: m for m in read_csv(MARKS / "first_pass.csv")}
    rows = read_csv(CSV)
    for r in rows:
        r.update(first_pass=marks[r["id"]]["verdict"], reason=marks[r["id"]]["reason"])
    write_csv(CSV, rows, FIELDS)
    print("First pass:", dict(Counter(r["first_pass"] for r in rows)))


def to_review(rows, seed=433):
    """Images for the members: all wrong or unsure ones and one random ok image per class."""
    ok = defaultdict(list)
    for r in rows:
        if r["first_pass"] == "ok":
            ok[r["class"]].append(r["id"])
    rng = random.Random(seed)
    extra = {rng.choice(ids) for _, ids in sorted(ok.items())}
    return [r for r in rows if r["first_pass"] != "ok" or r["id"] in extra]


def assignment(rows, members):
    """member -> images to review, in blocks of classes."""
    chosen, todo = to_review(rows), defaultdict(list)
    for i, r in enumerate(chosen):
        todo[members[i * len(members) // len(chosen)]].append(r)
    return todo


def data_uri(path, size) -> str:
    img = load_rgb(path)
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Label check: __WHO__</title>
<style>
:root{--ok:#1a7f4b;--wrong:#b3261e;--unsure:#8a6100}
body{font:16px/1.45 system-ui,sans-serif;margin:0;background:#f5f6f4;color:#1c211d}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #d6dbd4;padding:12px 16px;z-index:2}
header b{font-size:18px} main{max-width:1060px;margin:0 auto;padding:16px}
h2{font-size:19px;margin:32px 0 8px} .ref{display:flex;gap:8px;align-items:center;flex-wrap:wrap;color:#59625b}
.ref img{height:92px;border-radius:4px} .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:16px;margin-top:12px}
.card{background:#fff;border:2px solid #d6dbd4;border-radius:8px;padding:8px}
.card img{width:100%;height:290px;object-fit:contain;background:#eceeea;border-radius:4px;cursor:zoom-in}
.card.big{grid-column:1/-1}.card.big img{height:80vh;cursor:zoom-out}
.file{font-size:13px;color:#59625b;overflow-wrap:anywhere;margin-top:4px}
.row{display:flex;gap:8px;margin-top:8px} button{flex:1;font:inherit;padding:8px;border:1px solid #b9c0b8;border-radius:6px;background:#fff;color:inherit;cursor:pointer}
button:focus-visible{outline:3px solid #3b6fd4}
.card[data-v=o]{border-color:var(--ok)}.card[data-v=w]{border-color:var(--wrong)}.card[data-v=u]{border-color:var(--unsure)}
[data-v=o] .o{background:var(--ok);color:#fff}[data-v=w] .w{background:var(--wrong);color:#fff}[data-v=u] .u{background:var(--unsure);color:#fff}
#done{margin:32px 0;padding:16px;background:#fff;border:1px solid #d6dbd4;border-radius:8px}textarea{width:100%;height:110px;box-sizing:border-box}
</style>
<header><b>__WHO__</b>: <span id="n"></span> checked</header><main>
<p>For every photo: does the label in the heading look right? The small photos are lab examples of
that class. Click a photo to enlarge it. Your marks are saved in this browser.</p>
<p><b>OK</b>: the crop and the condition are believable. <b>Wrong</b>: clearly another crop or
condition, or no such leaf (a caption or the file name counts). <b>Unsure</b>: you cannot tell from the photo.</p>
<div id="list"></div>
<div id="done"><b>When all are checked</b><p>Copy this text and send it to Ahmed.</p>
<textarea id="out" readonly></textarea><div class="row"><button id="copy">Copy the result</button></div></div></main>
<script>
const WHO=__WHOJS__, DATA=__DATA__, KEY="plantshift-"+WHO; let m={};
try{m=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
const list=document.getElementById("list"), total=DATA.reduce((a,g)=>a+g.items.length,0);
function sync(){document.getElementById("n").textContent=Object.keys(m).length+" of "+total;
 document.getElementById("out").value=WHO+": "+Object.keys(m).sort().map(k=>k+"="+m[k]).join(" ");
 try{localStorage.setItem(KEY,JSON.stringify(m))}catch(e){}}
for(const g of DATA){const h=document.createElement("h2");h.textContent=g.name;list.append(h);
 const r=document.createElement("div");r.className="ref";r.append("Lab examples:");
 for(const s of g.refs){const i=new Image();i.src=s;i.alt="lab example";r.append(i)}list.append(r);
 const grid=document.createElement("div");grid.className="grid";list.append(grid);
 for(const it of g.items){const c=document.createElement("div");c.className="card";if(m[it.id])c.dataset.v=m[it.id];
  const i=new Image();i.src=it.src;i.alt="photo "+it.id;i.onclick=()=>c.classList.toggle("big");c.append(i);
  const f=document.createElement("div");f.className="file";f.textContent=it.file;c.append(f);
  const b=document.createElement("div");b.className="row";
  for(const [k,t] of [["o","OK"],["w","Wrong"],["u","Unsure"]]){const x=document.createElement("button");x.className=k;x.textContent=t;
   x.onclick=()=>{m[it.id]=k;c.dataset.v=k;sync()};b.append(x)}c.append(b);grid.append(c)}}
document.getElementById("copy").onclick=async e=>{const o=document.getElementById("out");o.select();
 try{await navigator.clipboard.writeText(o.value)}catch(_){document.execCommand("copy")}e.target.textContent="Copied"};
sync();
</script></html>"""


def pages(args, root):
    cm, lab = load_class_map(), defaultdict(list)
    for r in read_csv(SPLITS / "pv_train.csv"):
        lab[int(r["label"])].append(r["path"])
    out = OUTPUTS / "spot_check"
    out.mkdir(parents=True, exist_ok=True)
    for who, todo in assignment(read_csv(CSV), args.members).items():
        groups = defaultdict(list)
        for r in todo:
            groups[int(r["label"])].append({"id": r["id"], "file": unquote(Path(r["path"]).name),
                                            "src": data_uri(root / r["path"], 640)})
        data = [{"name": pretty_name(cm[k]), "items": items,
                 "refs": [data_uri(root / p, 160)
                          for p in random.Random(args.seed + k).sample(sorted(lab[k]), 4)]}
                for k, items in sorted(groups.items())]
        page = (PAGE.replace("__WHOJS__", json.dumps(who)).replace("__WHO__", html.escape(who))
                .replace("__DATA__", json.dumps(data)))
        f = out / f"check_{who}.html"
        f.write_text(page, encoding="utf-8")
        print(f"{f.name}: {len(todo)} photos, {f.stat().st_size / 1e6:.1f} MB")


def merge(args):
    rows = read_csv(CSV)
    for who, todo in assignment(rows, args.members).items():
        f = MARKS / f"{who}.txt"
        if not f.exists():
            print(f"no marks yet from {who} ({f})")
            continue
        marks = dict(re.findall(r"(\d\d-\d+)=([owu])", f.read_text(encoding="utf-8")))
        missing = [r["id"] for r in todo if r["id"] not in marks]
        print(f"{who}: {len(marks)} marks" + (f", missing {missing}" if missing else ""))
        for r in todo:
            if r["id"] in marks:
                r["review"], r["reviewed_by"] = CODE[marks[r["id"]]], who
    write_csv(CSV, rows, FIELDS)


def wilson(x, n, z=1.96):
    """95% Wilson confidence interval of the proportion x / n."""
    p, d = x / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / d, (mid + half) / d


def summarize(args):
    rows = read_csv(CSV)
    counts = defaultdict(Counter)
    for r in rows:
        counts[r["class"]][r["review"] or r["first_pass"] or "blank"] += 1
    table = [{"class": c, "checked": sum(v.values()) - v["blank"], "ok": v["ok"],
              "wrong": v["wrong"], "unsure": v["unsure"]} for c, v in counts.items()]
    total = {"class": "TOTAL", **{k: sum(t[k] for t in table)
                                  for k in ("checked", "ok", "wrong", "unsure")}}
    write_table(OUTPUTS / "tables" / "spot_check_summary", table + [total])
    print(total)
    if total["checked"]:
        lo, hi = wilson(total["wrong"], total["checked"])
        print(f"Label-error rate: {total['wrong'] / total['checked']:.1%} (95% CI {lo:.1%}-{hi:.1%})")
    chosen = to_review(rows)
    for name, part in (("wrong or unsure", [r for r in chosen if r["first_pass"] != "ok"]),
                       ("ok (sample)", [r for r in chosen if r["first_pass"] == "ok"])):
        done = [r for r in part if r["review"]]
        print(f"First pass {name}: {len(part)}, reviewed by a team member: {len(done)}, "
              f"same verdict: {sum(r['review'] == r['first_pass'] for r in done)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["sample", "first-pass", "pages", "merge", "summarize"])
    ap.add_argument("--data-root")
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=433)
    ap.add_argument("--members", nargs="+", default=["Ahmed", "Abdullah", "Mohammad"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.mode == "pages":
        pages(args, data_root(args.data_root))
    else:
        {"sample": sample, "first-pass": first_pass, "merge": merge,
         "summarize": summarize}[args.mode](args)


if __name__ == "__main__":
    main()
