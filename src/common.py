"""Shared paths and constants."""
from pathlib import Path
import json, random, os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("MEME_DATA", ROOT / "datasets"))   # dataset folder (read-only)
PROC = ROOT / "data" / "processed"
FEAT = ROOT / "data" / "features"
RULES = ROOT / "rules"
RESULTS = ROOT / "results"
CONFIG = ROOT / "config"
FIGS = ROOT / "figures"
for d in (PROC, FEAT, RULES, RESULTS, FIGS):
    d.mkdir(parents=True, exist_ok=True)

LABELS = ["hum", "sar", "off", "mot"]
LABEL_NAMES = {"hum": "humour", "sar": "sarcasm", "off": "offensive", "mot": "motivational"}
NAME2LAB = {v: k for k, v in LABEL_NAMES.items()}

BASE_PREDS = ["txt_irony", "txt_pos", "txt_neg",
              "txt_joy", "txt_anger", "txt_disgust", "txt_sadness", "txt_fear", "txt_surprise",
              "img_pos", "img_neg", "img_texty"]
DERIVED_PREDS = ["mis", "img_neutral"]
ALL_PREDS = BASE_PREDS + DERIVED_PREDS


def seed_all(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_samples():
    import pandas as pd
    return pd.read_csv(PROC / "samples.csv", keep_default_na=False)


def load_q(df=None):
    """Return the predicate matrix q (N x K) aligned with samples.csv and the predicate names."""
    import pandas as pd
    q = pd.read_csv(FEAT / "predicates.csv")
    if df is not None:
        assert (q["sample_id"].values == df["sample_id"].values).all()
    return q[ALL_PREDS].values.astype(np.float32), ALL_PREDS


def write_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
