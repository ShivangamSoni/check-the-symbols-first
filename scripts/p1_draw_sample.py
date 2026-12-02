"""P1 / error-typology samples. Run once, before anyone annotates.

- P1 main sample: 300 Memotion-1 test memes, simple random sampling, seed 2027.
- P1 top-up reserve: 100 further test memes, seed 2028 (used only if the top-up rule fires).
- Calibration: 10 training-split memes (not validation, not in any sample), seed 2027; never analysed.
- Error typology: 40 test errors of the fusion network (pooled seeds, validation thresholds): 5 false positives and
  5 false negatives per label, drawn with seed 2030 from test memes outside the P1 sample and reserve.
Every item gets a neutral anonymous id so that file names (which carry topic words) do not leak into annotation.
Writes annotation/p1_items.csv (private mapping), annotation/errors_items.csv (private), annotation/manifest.json.
"""
import sys, json, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.common import ROOT, RESULTS, LABELS, load_samples, write_json

OUT = ROOT / "annotation"; OUT.mkdir(exist_ok=True)
df = load_samples()
test = df[df.split == "test"].reset_index(drop=True)
train = df[df.split == "train"].reset_index(drop=True)

main = test.sample(n=300, random_state=2027)
rest = test[~test.sample_id.isin(main.sample_id)]
topup = rest.sample(n=100, random_state=2028)
calib = train.sample(n=10, random_state=2027)

rows = []
for kind, d in [("calibration", calib), ("main", main), ("topup", topup)]:
    for i, r in enumerate(d.itertuples(), 1):
        prefix = {"calibration": "C", "main": "M", "topup": "T"}[kind]
        rows.append({"item_id": f"{prefix}{i:03d}", "set": kind, "sample_id": r.sample_id, "image_path": r.image_path,
                     "caption_empty": r.caption_empty, "near_dup_train": r.near_dup_train})
items = pd.DataFrame(rows)
items.to_csv(OUT / "p1_items.csv", index=False)

# ---- error typology: fusion network (pooled over seeds) errors, outside P1 main + top-up ----
P = np.load(RESULTS / "pooled_test_preds.npz")
Pt, th = P["E3_P"], P["E3_th"]
te = df[df.split == "test"].reset_index(drop=True)
assert len(te) == len(Pt)
Y = te[[f"y_{l}" for l in LABELS]].values
yh = (Pt >= th[None, :]).astype(int)
excluded = set(main.sample_id) | set(topup.sample_id)
rng = np.random.default_rng(2030)
err = []
for j, l in enumerate(LABELS):
    for etype, cond in [("false_positive", (yh[:, j] == 1) & (Y[:, j] == 0)), ("false_negative", (yh[:, j] == 0) & (Y[:, j] == 1))]:
        idx = [i for i in np.where(cond)[0] if te.sample_id[i] not in excluded]
        pick = rng.choice(idx, size=5, replace=False)
        for i in pick:
            err.append({"sample_id": te.sample_id[i], "image_path": te.image_path[i], "label": l, "error": etype,
                        "gold": int(Y[i, j]), "pred": int(yh[i, j]), "p": float(Pt[i, j]), "threshold": float(th[j])})
err = pd.DataFrame(err).sample(frac=1, random_state=2030).reset_index(drop=True)
err.insert(0, "item_id", [f"E{i:03d}" for i in range(1, len(err) + 1)])
err.to_csv(OUT / "errors_items.csv", index=False)

h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
write_json({"created": "2026-11-28", "p1_main": 300, "p1_topup": 100, "calibration": 10, "errors": len(err),
            "seeds": {"main": 2027, "topup": 2028, "calibration": 2027, "errors": 2030},
            "sha256": {"p1_items.csv": h(OUT / "p1_items.csv"), "errors_items.csv": h(OUT / "errors_items.csv")}},
           OUT / "manifest.json")
print(items.set.value_counts().to_dict(), "errors", len(err), err.groupby(["label", "error"]).size().to_dict())
print("main: empty captions", int(main.caption_empty.sum()), "near-dups", int(main.near_dup_train.sum()))
