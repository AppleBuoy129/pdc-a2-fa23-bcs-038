"""Make a small test batch csv (image_id,label) for testing the Jenkins loop.

Usage:  python scripts/make_test_batch.py <food-101 dir> <out.csv> [n_rows=300] [source=train|reserved]

source=train    -> rows are sampled from YOUR train.txt (allowed by the assignment; safe default)
source=reserved -> rows come from the instructor-reserved 10% (only for a local dry run, never push it)
Same format as the grader's data/batch_01.csv:  image_id,label  (image_id = class/number, label = class).
"""
import sys, json, csv, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from split import split

food, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
src = sys.argv[4] if len(sys.argv) > 4 else "train"
cfg = json.load(open(Path(__file__).resolve().parents[1] / "config" / "FA23-BCS-038.json"))
train, test, reserved = split(cfg["seed"], food, cfg["train_frac"], cfg["test_frac"])
pool = train if src == "train" else reserved
rows = random.Random().sample(pool, n)
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "label"])
    for r in rows:
        w.writerow([r, r.split("/")[0]])
print(f"wrote {n} rows from {src} -> {out}")
