"""P1 check: do the fresh sarcastic / funny labels agree with Memotion's sarcasm / humour
labels? Cohen's kappa with 1,000-sample bootstrap 95% CIs on the 300 main memes: A1 vs A2, each annotator vs
Memotion, and the agreed label vs Memotion. Writes results/p1/p1_label_kappa.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
from src.common import ROOT, RESULTS, load_samples, write_json

rng = np.random.default_rng(2032)
it = pd.read_csv(ROOT / "annotation" / "p1_items.csv"); it = it[it.set == "main"].set_index("item_id")
S = load_samples().set_index("sample_id")
H = {n: pd.read_csv(ROOT / "annotation" / "human" / f"A{n}_main.csv", dtype=str, keep_default_na=False)
     .groupby("item_id").tail(1).set_index("item_id").loc[it.index] for n in (1, 2)}
MEM = {"sarcastic": "y_sar", "funny": "y_hum"}


def kci(x, y):
    bs = []
    for _ in range(1000):
        i = rng.integers(0, len(x), len(x)); bs.append(cohen_kappa_score(x[i], y[i]))
    return {"kappa": float(cohen_kappa_score(x, y)), "ci": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
            "n": int(len(x))}


out = {}
for f, col in MEM.items():
    a1 = (H[1][f] == "yes").astype(int).values; a2 = (H[2][f] == "yes").astype(int).values
    m = S.loc[it.sample_id, col].values.astype(int); ag = a1 == a2
    out[f] = {"A1|A2": kci(a1, a2), "A1|Memotion": kci(a1, m), "A2|Memotion": kci(a2, m), "agreed|Memotion": kci(a1[ag], m[ag]),
              "rate_yes": {"A1": float(a1.mean()), "A2": float(a2.mean()), "Memotion": float(m.mean())}}
write_json(out, RESULTS / "p1" / "p1_label_kappa.json")
for f, v in out.items():
    print(f, {k: (round(x["kappa"], 3), [round(c, 3) for c in x["ci"]]) if "kappa" in x else {a: round(b, 2) for a, b in x.items()} for k, x in v.items()})
