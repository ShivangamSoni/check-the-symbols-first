"""A6 analysis (descriptive): the MET-Meme re-annotation.

Inputs: annotation/human/a6/A1_a6.csv, A2_a6.csv (annotation tool). Last row per item counts; skipped and undone rows are dropped.
For each annotator:
  - binary Cohen's kappa (positive vs negative) against MET-Meme, on memes where both the annotator's overall_sent
    and the MET-Meme label are positive or negative (MET surprise excluded); n kept; share called neutral;
  - the same binary kappa against Memotion's sentiment on the A6 memes that match a Memotion meme (overlap);
  - the same binary kappa against Memotion on the Table 5 sample (P1 main memes, first task);
  - linear-weighted kappa between the two annotators on overall_sent (3 classes).
All kappas with 1,000-resample bootstrap 95% CIs. Writes results/extension/a6.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
from src.common import ROOT, PROC, RESULTS, write_json

A = ROOT / "annotation"
rng = np.random.default_rng(2030)
items = pd.read_csv(A / "a6_items.csv")
met = pd.read_csv(PROC / "metmeme_samples.csv", keep_default_na=False).set_index("sample_id")
S = pd.read_csv(PROC / "samples.csv", keep_default_na=False).set_index("sample_id")
items["met"] = np.where(met.loc[items.sample_id, "y_pos"].values == 1, "positive",
                        np.where(met.loc[items.sample_id, "y_neg"].values == 1, "negative", "surprise"))
mm = met.loc[items.sample_id, "memotion_match"].values
items["mem"] = [{0: "negative", 1: "neutral", 2: "positive"}[int(S.loc[m, "s"])] if m else "" for m in mm]
items = items.set_index("item_id")


def last(path):
    if not path.exists():
        return None
    d = pd.read_csv(path, dtype=str, keep_default_na=False).groupby("item_id").tail(1).set_index("item_id")
    if "status" in d:
        return d[d.status == "ok"]
    return d[d.skipped == "0"]


def kci(x, y, weights=None):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 10 or len(set(x) | set(y)) < 2:
        return {"kappa": None, "ci": [None, None], "n": int(len(x))}
    k = cohen_kappa_score(x, y, weights=weights); bs = []
    for _ in range(1000):
        i = rng.integers(0, len(x), len(x))
        try:
            bs.append(cohen_kappa_score(x[i], y[i], weights=weights))
        except ValueError:
            pass
    bs = [b for b in bs if np.isfinite(b)]
    return {"kappa": float(k), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": int(len(x))}


def binary(ann, ref):
    m = ann.isin(["positive", "negative"]) & ref.isin(["positive", "negative"])
    return kci((ann[m] == "positive").astype(int), (ref[m] == "positive").astype(int))


# Table 5 sample (first task): annotators vs Memotion, binary
p1 = pd.read_csv(A / "p1_items.csv"); p1 = p1[p1.set == "main"].set_index("item_id")
p1["mem"] = [{0: "negative", 1: "neutral", 2: "positive"}[int(S.loc[s, "s"])] for s in p1.sample_id]
out = {"n_items": int(len(items)), "met_classes": items.met.value_counts().to_dict(),
       "n_matched_memotion": int((items.mem != "").sum()), "annotators": {}}
labs = {}
for n in (1, 2):
    d = last(A / "human" / "a6" / f"A{n}_a6.csv")
    if d is None:
        continue
    ov = d.overall_sent.reindex(items.index)
    labs[n] = ov
    first = last(A / "human" / f"A{n}_main.csv")
    t5 = first.overall_sent.reindex(p1.index) if first is not None else pd.Series(dtype=str)
    out["annotators"][f"A{n}"] = {
        "n_labelled": int(ov.notna().sum()), "share_neutral": float((ov == "neutral").mean()),
        "binary_vs_metmeme": binary(ov, items.met),
        "binary_vs_memotion_same_memes": binary(ov[items.mem != ""], items.mem[items.mem != ""]),
        "binary_vs_memotion_table5": binary(t5, p1.mem)}
if len(labs) == 2:
    num = {"negative": 0, "neutral": 1, "positive": 2}
    m = labs[1].notna() & labs[2].notna()
    out["A1_vs_A2_weighted"] = kci(labs[1][m].map(num), labs[2][m].map(num), "linear")
write_json(out, RESULTS / "extension" / "a6.json")
print(out)
