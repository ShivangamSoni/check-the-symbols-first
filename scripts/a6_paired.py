"""A6 on verified shared memes.

Same memes, same annotators, two reference labels. Items: A6 memes that are verified pairs under the final matching rule
(data/processed/shared_pairs_final.csv). For A1, A2 and their agreed overall feeling: keep the memes where the
annotator, MET-Meme and Memotion are all positive or negative; binary Cohen's kappa against each label set and the
paired-bootstrap difference (MET-Meme minus Memotion, 1,000 resamples of memes, seed 2031). n < 30: numbers only, no
conclusion. Does not replace scripts/a6_analysis.py, which is unchanged. Writes results/extension/a6_paired.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
from src.common import ROOT, PROC, RESULTS, write_json

A = ROOT / "annotation"
items = pd.read_csv(A / "a6_items.csv")
P = pd.read_csv(PROC / "shared_pairs_final.csv", keep_default_na=False)[["sample_id", "memotion_id"]]
M = pd.read_csv(PROC / "metmeme_samples.csv", keep_default_na=False).set_index("sample_id")
S = pd.read_csv(PROC / "samples.csv", keep_default_na=False).set_index("sample_id")
d = items.merge(P, on="sample_id").set_index("item_id")
d["met"] = np.where(M.loc[d.sample_id, "y_pos"].values == 1, "positive",
                    np.where(M.loc[d.sample_id, "y_neg"].values == 1, "negative", "surprise"))
d["mem"] = [{0: "negative", 1: "neutral", 2: "positive"}[int(S.loc[m, "s"])] for m in d.memotion_id]
for n in (1, 2):
    a = pd.read_csv(A / "human" / "a6" / f"A{n}_a6.csv", dtype=str, keep_default_na=False)
    a = a.groupby("item_id").tail(1).set_index("item_id")
    d[f"A{n}"] = a[a.skipped == "0"].overall_sent.reindex(d.index)
d["agreed"] = d.A1.where(d.A1 == d.A2)

PN = ["positive", "negative"]
out = {"n_verified_a6": int(len(d))}
for who in ("A1", "A2", "agreed"):
    k = d[d[who].isin(PN) & d.met.isin(PN) & d.mem.isin(PN)]
    x, m, o = [(k[c] == "positive").astype(int).values for c in (who, "met", "mem")]
    rng, b1, b2, bd = np.random.default_rng(2031), [], [], []
    for _ in range(1000):
        i = rng.integers(0, len(k), len(k))
        u, w = cohen_kappa_score(x[i], m[i]), cohen_kappa_score(x[i], o[i])
        if np.isfinite(u) and np.isfinite(w):
            b1.append(u); b2.append(w); bd.append(u - w)
    pc = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    km, ko = float(cohen_kappa_score(x, m)), float(cohen_kappa_score(x, o))
    out[who] = {"n": int(len(k)), "kappa_metmeme": km, "ci_metmeme": pc(b1), "kappa_memotion": ko, "ci_memotion": pc(b2),
                "diff": km - ko, "diff_ci": pc(bd), "n_negative": {"annotator": int((x == 0).sum()),
                "metmeme": int((m == 0).sum()), "memotion": int((o == 0).sum())},
                "bootstrap_used": len(bd), "conclusion_allowed": bool(len(k) >= 30)}
write_json(out, RESULTS / "extension" / "a6_paired.json")
for k, v in out.items():
    print(k, v)
