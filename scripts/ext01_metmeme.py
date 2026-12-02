"""Extension step 1 for MET-Meme (English): label mapping, 70/15/15 split, overlap with Memotion, A6 sample.

Mapping:
  y_pos = sentiment category in {1 happiness, 2 love}
  y_neg = sentiment category in {3 anger, 4 sorrow, 5 fear, 6 hate}      (7 surprise counts as neither)
  y_off = offensiveness detection > 0 (above "0(non-offensive)")
Split: no official split exists (README_STRUCTURE.md), so 70/15/15 by iterative multi-label stratification over the
three targets, seed 2027 (first test 15%, then validation 15% of the whole from the rest).
Overlap: perceptual hash (same settings as 01_prepare_data.py: imagehash.phash, Hamming <= 4) against all Memotion 1
and Memotion 2 memes, and against the 340 memes the two annotators already saw (P1 main/top-up/calibration + errors).
A6 sample: 100 memes from the MET-Meme test split, seed 2030, leaving out memes the annotators have already seen.
Writes data/processed/metmeme_samples.csv, config/extension/metmeme_split_ids.csv, annotation/a6_items.csv (private).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from PIL import Image, ImageFile
import imagehash
from concurrent.futures import ThreadPoolExecutor
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from src.common import RAW, PROC, ROOT, write_json

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
D = RAW / "MET-Meme"
CFG = ROOT / "config" / "extension"; CFG.mkdir(parents=True, exist_ok=True)

lab = pd.read_csv(D / "label_E.csv", encoding="gbk")
txt = pd.read_csv(D / "E_text.csv", encoding="gbk")
df = lab.merge(txt, on="file_name", how="left")
assert len(df) == 3994, len(df)
cat = df["sentiment category"].astype(str).str.extract(r"^(\d)")[0].astype(int)
off = df["offensiveness detection"].astype(str).str.extract(r"^(\d)")[0].astype(int)
print("category strings:", sorted(df["sentiment category"].astype(str).unique()))
print("offensiveness strings:", sorted(df["offensiveness detection"].astype(str).unique()))
print("intention strings:", df["intention detection"].astype(str).value_counts().to_dict())
out = pd.DataFrame({
    "sample_id": "met_" + df.file_name.str.extract(r"\((\d+)\)")[0],
    "file_name": df.file_name, "image_path": "MET-Meme/Eimages/" + df.file_name,
    "caption": df.text.fillna("").astype(str).str.strip(),
    "category_raw": df["sentiment category"], "offensive_raw": df["offensiveness detection"],
    "intention_raw": df["intention detection"],
    "y_pos": cat.isin([1, 2]).astype(int), "y_neg": cat.isin([3, 4, 5, 6]).astype(int), "y_off": (off > 0).astype(int)})
out["caption_empty"] = (out.caption == "").astype(int)

# ---------- split ----------
Y = out[["y_pos", "y_neg", "y_off"]].values
idx = np.arange(len(out))
s1 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=2027)
rest, test = next(s1.split(idx, Y))
s2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=2027)
tr, va = next(s2.split(rest, Y[rest]))
split = np.empty(len(out), dtype=object)
split[rest[tr]] = "train"; split[rest[va]] = "val"; split[test] = "test"
out["split"] = split


# ---------- overlap with Memotion and with what the annotators saw ----------
def ph(p):
    try:
        with Image.open(RAW / p) as im:
            im.seek(0)
            return str(imagehash.phash(im.convert("RGB")))
    except Exception as e:
        return ""


with ThreadPoolExecutor(8) as ex:
    out["phash"] = list(ex.map(ph, out.image_path))
S = pd.read_csv(PROC / "samples.csv", keep_default_na=False)
mh = [(r.sample_id, imagehash.hex_to_hash(r.phash)) for r in S.itertuples() if r.phash]
mh_ids = np.array([m[0] for m in mh])
mh_bits = np.array([m[1].hash.flatten() for m in mh])
A = ROOT / "annotation"
seen = set(pd.read_csv(A / "p1_items.csv").sample_id) | set(pd.read_csv(A / "errors_items.csv").sample_id)


def nearest(h):
    if not h:
        return "", 99
    b = imagehash.hex_to_hash(h).hash.flatten()
    d = (mh_bits != b).sum(1)
    i = int(d.argmin())
    return mh_ids[i], int(d[i])


nn = [nearest(h) for h in out.phash]
out["memotion_match"] = [m if d <= 4 else "" for m, d in nn]
out["memotion_dist"] = [d for _, d in nn]
seen_bits = [imagehash.hex_to_hash(p).hash.flatten() for p in S[S.sample_id.isin(seen)].phash if p]
seen_bits = np.array(seen_bits)
out["seen_by_annotators"] = [int(bool(h) and ((seen_bits != imagehash.hex_to_hash(h).hash.flatten()).sum(1) <= 4).any())
                             for h in out.phash]
PROC.mkdir(exist_ok=True, parents=True)
out.to_csv(PROC / "metmeme_samples.csv", index=False)
out[["sample_id", "file_name", "split"]].to_csv(CFG / "metmeme_split_ids.csv", index=False)

# ---------- A6 sample ----------
pool = out[(out.split == "test") & (out.seen_by_annotators == 0)]
a6 = pool.sample(n=100, random_state=2030).reset_index(drop=True)
a6["item_id"] = [f"N{i + 1:03d}" for i in range(len(a6))]
a6[["item_id", "sample_id", "image_path"]].to_csv(A / "a6_items.csv", index=False)

summ = {
    "n": len(out), "split_sizes": out.split.value_counts().to_dict(),
    "rates": {s: out[out.split == s][["y_pos", "y_neg", "y_off"]].mean().round(4).to_dict() for s in ["train", "val", "test"]},
    "surprise_n": int((cat == 7).sum()), "empty_captions": int(out.caption_empty.sum()),
    "memotion_near_duplicates": int((out.memotion_match != "").sum()),
    "memotion_near_duplicates_by_dataset": out[out.memotion_match != ""].memotion_match.str.extract(r"^(m\d)")[0].value_counts().to_dict() if (out.memotion_match != "").any() else {},
    "seen_by_annotators": int(out.seen_by_annotators.sum()),
    "seen_by_annotators_in_test": int(((out.split == "test") & (out.seen_by_annotators == 1)).sum()),
    "a6_pool": len(pool),
}
write_json(summ, CFG / "metmeme_summary.json")
print(summ)
