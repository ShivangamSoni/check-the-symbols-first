"""Loaders for the further datasets.

Every loader returns a DataFrame with sample_id, image_path (relative to RAW), caption, caption_empty, split and
one 0/1 column per audited label (named in LABELS). Captions: whitespace collapsed and stripped.
"""
import json, re
import numpy as np, pandas as pd
from src.common import RAW, PROC, FEAT, ALL_PREDS

EXT = FEAT / "ext"
EXT.mkdir(parents=True, exist_ok=True)

LABELS = {
    "memotion1": {"y_hum": "humour", "y_sar": "sarcasm", "y_off": "offensive", "y_mot": "motivational",
                  "y_spos": "sentiment positive", "y_sneg": "sentiment negative"},
    "memotion2": {"y_hum": "humour", "y_sar": "sarcasm", "y_off": "offensive", "y_mot": "motivational",
                  "y_spos": "sentiment positive", "y_sneg": "sentiment negative"},
    "metmeme": {"y_pos": "positive", "y_neg": "negative", "y_off": "offensive"},
    "hateful": {"y_hate": "hateful"},
    "mmsd": {"y_sar": "sarcastic"},
}
AUDIT_SPLIT = {"memotion1": "train", "memotion2": None, "metmeme": "train", "hateful": "train", "mmsd": "train"}   # None = all rows
NAMES = {"memotion1": "Memotion 1", "memotion2": "Memotion 2", "metmeme": "MET-Meme", "hateful": "Hateful Memes", "mmsd": "MMSD2.0"}


def clean(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def load(ds):
    if ds in ("memotion1", "memotion2"):
        s = pd.read_csv(PROC / "samples.csv", keep_default_na=False)
        d = s[s.dataset == ("m1" if ds == "memotion1" else "m2")].copy()
        d["y_spos"] = (d.s.astype(int) == 2).astype(int); d["y_sneg"] = (d.s.astype(int) == 0).astype(int)
        if ds == "memotion2":
            d["split"] = "all"
    elif ds == "metmeme":
        d = pd.read_csv(PROC / "metmeme_samples.csv", keep_default_na=False)
    elif ds == "hateful":
        rows = []
        for sp, f in [("train", "train.jsonl"), ("dev", "dev.jsonl")]:
            with open(RAW / "HatefulMemes" / f, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    rows.append({"sample_id": f"hm_{r['id']}", "image_path": "HatefulMemes/" + r["img"],
                                 "caption": r.get("text", ""), "split": sp, "y_hate": int(r["label"])})
        d = pd.DataFrame(rows)
    elif ds == "mmsd":
        rows = []
        for sp in ["train", "valid", "test"]:
            with open(RAW / "MMSD2.0" / "text_json_final" / f"{sp}.json", encoding="utf-8") as fh:
                for r in json.load(fh):
                    rows.append({"sample_id": f"mmsd_{r['image_id']}",
                                 "image_path": f"MMSD2.0/dataset_image/{r['image_id']}.jpg",
                                 "caption": r["text"], "split": sp, "y_sar": int(r["label"])})
        d = pd.DataFrame(rows)
    else:
        raise ValueError(ds)
    d["caption"] = d.caption.map(clean)
    d["caption_empty"] = (d.caption == "").astype(int)
    return d.reset_index(drop=True)


def load_q(ds, d):
    """Predicate matrix aligned with load(ds)."""
    if ds in ("memotion1", "memotion2"):
        q = pd.read_csv(FEAT / "predicates.csv").set_index("sample_id").loc[d.sample_id]
    else:
        q = pd.read_csv(EXT / f"{ds}_predicates.csv").set_index("sample_id").loc[d.sample_id]
    return q[ALL_PREDS].values.astype(np.float32)
