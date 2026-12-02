"""Build data/processed/samples.csv for Memotion 1 (train/val/test) and Memotion 2 (transfer only).

Binary mapping: humour, sarcasm, offensive positive at intensity >= 1; motivational binary.
Sentiment folded to 3 classes: 0 negative, 1 neutral, 2 positive.
Validation: 15% of Memotion-1 train, iterative multi-label stratification over 4 labels + sentiment.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from PIL import Image, ImageFile
import imagehash
from concurrent.futures import ThreadPoolExecutor
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from src.common import RAW, PROC, RESULTS, write_json

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

HUM = ["not_funny", "funny", "very_funny", "hilarious"]
SAR1 = ["not_sarcastic", "general", "twisted_meaning", "very_twisted"]
SAR2 = ["not_sarcastic", "little_sarcastic", "very_sarcastic", "extremely_sarcastic"]
OFF = ["not_offensive", "slight", "very_offensive", "hateful_offensive"]
MOT = ["not_motivational", "motivational"]
SENT5 = {"very_negative": 0, "negative": 0, "neutral": 1, "positive": 2, "very_positive": 2}

audit = {}

# ---------------- Memotion 1 train ----------------
m1 = RAW / "Memotion1.0"
tr = pd.read_csv(m1 / "memotion_dataset_7k" / "labels.csv", keep_default_na=False)
rows = []
dropped = 0
for _, r in tr.iterrows():
    try:
        h, s, o, m = HUM.index(r.humour), SAR1.index(r.sarcasm), OFF.index(r.offensive), MOT.index(r.motivational)
        sent = SENT5[r.overall_sentiment]
    except (ValueError, KeyError):
        dropped += 1; continue
    corr, ocr = str(r.text_corrected).strip(), str(r.text_ocr).strip()
    cap = corr if corr else ocr
    rows.append(dict(sample_id=f"m1tr_{Path(r.image_name).stem}",
                     image_path=str((m1 / "memotion_dataset_7k" / "images" / r.image_name).relative_to(RAW)),
                     caption=cap, humour_raw=h, sarcasm_raw=s, offensive_raw=o, motivational_raw=m,
                     sentiment_raw=r.overall_sentiment, s=sent, split="train", dataset="m1"))
audit["m1_train_dropped_missing_label"] = dropped

# ---------------- Memotion 1 test ----------------
te = pd.read_csv(m1 / "test" / "2000_testdata.csv", keep_default_na=False)
gt = pd.read_csv(m1 / "test" / "Meme_groundTruth .csv", keep_default_na=False)
te = te.merge(gt, on="Image_name", how="inner")
audit["m1_test_joined"] = len(te)
for _, r in te.iterrows():
    a, b, c = r.Labels.split("_")
    corr, ocr = str(r.corrected_text).strip(), str(r.OCR_extracted_text).strip()
    cap = corr if corr else ocr
    rows.append(dict(sample_id=f"m1te_{Path(r.Image_name).stem}",
                     image_path=str((m1 / "test" / "2000_data" / r.Image_name).relative_to(RAW)),
                     caption=cap, humour_raw=int(c[0]), sarcasm_raw=int(c[1]), offensive_raw=int(c[2]),
                     motivational_raw=int(c[3]), sentiment_raw=a, s=int(a) + 1, split="test", dataset="m1"))

# ---------------- Memotion 2 (labelled train + val; transfer only) ----------------
m2 = RAW / "Memotion2.0"
S3 = {"negative": 0, "neutral": 1, "positive": 2}
for part, folder in [("train", "train_images"), ("val", "val_images")]:
    d = pd.read_csv(m2 / f"memotion_{part}.csv", keep_default_na=False)
    for _, r in d.iterrows():
        rows.append(dict(sample_id=f"m2{part[:2]}_{r.Id}",
                         image_path=str((m2 / folder / f"{r.Id}.jpg").relative_to(RAW)),
                         caption=str(r.ocr_text).strip(), humour_raw=HUM.index(r.humour),
                         sarcasm_raw=SAR2.index(r.sarcastic), offensive_raw=OFF.index(r.offensive),
                         motivational_raw=MOT.index(r.motivational), sentiment_raw=r.overall_sentiment,
                         s=S3[r.overall_sentiment], split=f"m2_{part}", dataset="m2"))

df = pd.DataFrame(rows)
df["y_hum"] = (df.humour_raw >= 1).astype(int)
df["y_sar"] = (df.sarcasm_raw >= 1).astype(int)
df["y_off"] = (df.offensive_raw >= 1).astype(int)
df["y_mot"] = (df.motivational_raw >= 1).astype(int)
df["caption"] = df.caption.str.replace(r"\s+", " ", regex=True).str.strip()
df["caption_empty"] = (df.caption.str.len() == 0).astype(int)
assert df.sample_id.is_unique

# ---------------- validation split ----------------
idx = np.where(df.split == "train")[0]
Y = np.c_[df.loc[idx, ["y_hum", "y_sar", "y_off", "y_mot"]].values, np.eye(3)[df.loc[idx, "s"].values]]
msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=0)
_, va = next(msss.split(np.zeros(len(idx)), Y))
df.loc[idx[va], "split"] = "val"


# ---------------- perceptual hashes ----------------
def ph(p):
    try:
        with Image.open(RAW / p) as im:
            im.seek(0)
            return str(imagehash.phash(im.convert("RGB")))
    except Exception as e:
        print("hash fail", p, e); return ""

with ThreadPoolExecutor(8) as ex:
    df["phash"] = list(ex.map(ph, df.image_path, chunksize=64))
audit["hash_failures"] = int((df.phash == "").sum())

def ham_min(test_hashes, ref_hashes):
    ref = np.array([int(h, 16) for h in ref_hashes if h], dtype=np.uint64)
    out = []
    for h in test_hashes:
        if not h: out.append(64); continue
        x = np.bitwise_xor(ref, np.uint64(int(h, 16)))
        # popcount
        bits = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        out.append(int(bits.min()))
    return np.array(out)

trainval = df[df.split.isin(["train", "val"])].phash.tolist()
te_mask = df.split == "test"
df["near_dup_train"] = 0
d_te = ham_min(df.loc[te_mask, "phash"].tolist(), trainval)
df.loc[te_mask, "near_dup_train"] = (d_te <= 4).astype(int)
va_mask = df.split == "val"
d_va = ham_min(df.loc[va_mask, "phash"].tolist(), df[df.split == "train"].phash.tolist())
df.loc[va_mask, "near_dup_train"] = (d_va <= 4).astype(int)
m2_mask = df.dataset == "m2"
d_m2 = ham_min(df.loc[m2_mask, "phash"].tolist(), trainval)
df.loc[m2_mask, "near_dup_train"] = (d_m2 <= 4).astype(int)

cols = ["sample_id", "image_path", "caption", "humour_raw", "sarcasm_raw", "offensive_raw", "motivational_raw",
        "sentiment_raw", "y_hum", "y_sar", "y_off", "y_mot", "s", "split", "dataset", "phash", "caption_empty",
        "near_dup_train"]
df[cols].to_csv(PROC / "samples.csv", index=False)

# ---------------- audit ----------------
for sp in ["train", "val", "test", "m2_train", "m2_val"]:
    d = df[df.split == sp]
    a = {"n": len(d), "caption_empty": int(d.caption_empty.sum()), "near_dup_train": int(d.near_dup_train.sum())}
    for l in ["hum", "sar", "off", "mot"]:
        p = float(d[f"y_{l}"].mean()); a[f"P_{l}"] = round(p, 4); a[f"lift_ceiling_{l}"] = round(1 / p, 3) if p else None
    a["sentiment_counts"] = d.s.value_counts().sort_index().to_dict()
    audit[sp] = a
write_json(audit, RESULTS / "data_audit.json")
print(json.dumps(audit, indent=1))
