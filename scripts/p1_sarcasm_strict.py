"""Sarcasm binarisation check on the 300 re-annotated memes. Memotion's sarcasm levels are 0 not sarcastic,
1 general, 2 twisted meaning, 3 very twisted. The paper's mapping counts levels >= 1 as sarcastic. This script
recomputes Cohen's kappa between each annotator (and their agreed label) and Memotion with a stricter mapping:
levels >= 2 count as sarcastic. 1,000-sample bootstrap 95% CIs. Writes results/p1/p1_sarcasm_strict.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
from src.common import ROOT, RESULTS, load_samples, write_json

rng = np.random.default_rng(2034)
it = pd.read_csv(ROOT / "annotation" / "p1_items.csv"); it = it[it.set == "main"].set_index("item_id")
S = load_samples().set_index("sample_id")
H = {n: pd.read_csv(ROOT / "annotation" / "human" / f"A{n}_main.csv", dtype=str, keep_default_na=False)
     .groupby("item_id").tail(1).set_index("item_id").loc[it.index] for n in (1, 2)}
raw = S.loc[it.sample_id, "sarcasm_raw"].astype(int).to_numpy()


def kci(x, y):
    bs = []
    for _ in range(1000):
        i = rng.integers(0, len(x), len(x)); bs.append(cohen_kappa_score(x[i], y[i]))
    return {"kappa": float(cohen_kappa_score(x, y)), "ci": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
            "n": int(len(x))}


a1 = (H[1]["sarcastic"] == "yes").astype(int).to_numpy(); a2 = (H[2]["sarcastic"] == "yes").astype(int).to_numpy()
ag = a1 == a2
out = {"memotion_level_counts": {int(k): int(v) for k, v in zip(*np.unique(raw, return_counts=True))}}
for name, thr in [("level>=1 (paper)", 1), ("level>=2 (strict)", 2)]:
    m = (raw >= thr).astype(int)
    out[name] = {"memotion_rate": float(m.mean()), "A1|Memotion": kci(a1, m), "A2|Memotion": kci(a2, m),
                 "agreed|Memotion": kci(a1[ag], m[ag])}
# Annotators' "yes" rate within each Memotion level
out["annotator_yes_rate_by_level"] = {int(l): {"n": int((raw == l).sum()), "A1": float(a1[raw == l].mean()),
                                              "A2": float(a2[raw == l].mean())} for l in sorted(set(raw))}
write_json(out, RESULTS / "p1" / "p1_sarcasm_strict.json")
print("Memotion level counts:", out["memotion_level_counts"])
for name in ["level>=1 (paper)", "level>=2 (strict)"]:
    r = out[name]
    print(name, f"Memotion rate {r['memotion_rate']:.2f}",
          {k: (round(v["kappa"], 3), [round(c, 3) for c in v["ci"]]) for k, v in r.items() if isinstance(v, dict)})
print("annotator yes-rate by Memotion level:", out["annotator_yes_rate_by_level"])
