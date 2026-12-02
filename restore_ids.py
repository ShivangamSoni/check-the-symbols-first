"""Put the original Memotion 1 test ids back into the released files.

The image files of the Memotion 1 test split are named after their captions. The released files therefore replace
each such id with "m1te_sha256_" and the first 16 hex digits of the SHA-256 hash of the original id. If you have
Memotion 1, run scripts/01_prepare_data.py first. It writes data/processed/samples.csv, which has the original ids.
This script then replaces the hashes in the CSV files under results/ and annotation/.
Do not publish the changed files, because the original ids contain captions.
Usage: python restore_ids.py
"""
import csv, hashlib, io, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRE = "m1te_sha256_"
src = ROOT / "data" / "processed" / "samples.csv"
if not src.exists():
    sys.exit("data/processed/samples.csv does not exist. Run scripts/01_prepare_data.py first.")
with open(src, encoding="utf-8", newline="") as fh:
    ids = [r["sample_id"] for r in csv.DictReader(fh) if r["sample_id"].startswith("m1te_")]
back = {PRE + hashlib.sha256(i.encode("utf-8")).hexdigest()[:16]: i for i in ids}
if len(back) != len(set(ids)):
    sys.exit("Two ids have the same hash.")
for p in sorted([*(ROOT / "results").rglob("*.csv"), *(ROOT / "annotation").rglob("*.csv")]):
    text = p.read_bytes().decode("utf-8")
    found = set(re.findall(PRE + r"[0-9a-f]{16}", text))
    if not found:
        continue
    missing = found - back.keys()
    if missing:
        print("not changed:", p.relative_to(ROOT), "-", len(missing), "ids are not in samples.csv")
        continue
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows([back.get(c, c) for c in row] for row in csv.reader(io.StringIO(text)))
    p.write_bytes(buf.getvalue().encode("utf-8"))
    print("restored", len(found), "ids in", p.relative_to(ROOT))
