"""Seed-level paired effects for the Table 2 comparisons.

The paired bootstrap of 10_evaluate.py resamples test memes for fixed pooled predictions, so it shows test-sampling
uncertainty but not training variability. This script adds the training side. For each comparison A - B and each
seed s (0-4), it takes the test macro-F1 of model A with seed s minus that of model B with seed s, each with its own
validation thresholds (the per-seed metric of 10_evaluate.py). It reports the five differences, their mean, their
sample standard deviation, and how many are above zero. With five seeds there is no test and no interval.
Comparisons (Table 2, full training data): H1 E3-E1, E3-E2; H2 P-E4, P-E6; H3 P-E5; and P-E3, for P = E7 (strict)
and E7r (relaxed), with the lambda that 10_evaluate.py selected. Reads saved predictions only; trains nothing.
Writes results/seed_paired.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.common import RESULTS, CONFIG, LABELS, read_json, write_json, load_samples
from src.metrics import per_label_f1
from src.train import load_runs, PRED_DIR

df = load_samples()
te = np.where((df.dataset == "m1") & (df.split == "test"))[0]
Yt = df[[f"y_{l}" for l in LABELS]].values[te].astype(int)
runs = load_runs()
lam = read_json(CONFIG / "selected.json")["lambda"]
T = read_json(RESULTS / "test_results.json")["main"]


def seed_f1(exp):
    r = runs[(runs.exp == exp) & (runs.tag == "main") & np.isclose(runs.frac, 1.0)]
    if exp in lam:
        r = r[np.isclose(r.lam, lam[exp])]
    r = r.sort_values("seed")
    assert list(r.seed) == [0, 1, 2, 3, 4], (exp, list(r.seed))
    out = []
    for k in r.key:
        z = np.load(PRED_DIR / f"{k}.npz")
        out.append(float(per_label_f1(z["test"], Yt, z["th"]).mean()) * 100)
    assert abs(np.mean(out) - T[exp]["mean"]["macro_f1"] * 100) < 1e-6, (exp, np.mean(out))   # same as Table 1
    return np.array(out)


F = {e: seed_f1(e) for e in ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E7r"]}
pairs = [("H1", "E3", "E1"), ("H1", "E3", "E2")]
for P in ["E7", "E7r"]:
    pairs += [("H2", P, "E4"), ("H2", P, "E6"), ("H3", P, "E5"), ("vs fusion", P, "E3")]
out = []
for h, a, b in pairs:
    d = F[a] - F[b]
    out.append({"hyp": h, "a": a, "b": b, "diffs": [round(float(x), 4) for x in d], "mean": float(d.mean()),
                "sd": float(d.std(ddof=1)), "n_positive": int((d > 0).sum())})
write_json({"note": "seed-level paired differences in test macro-F1 (points)", "comparisons": out},
           RESULTS / "seed_paired.json")
for o in out:
    print(f'{o["hyp"]:9s} {o["a"]:4s}-{o["b"]:3s} mean {o["mean"]:+.2f} sd {o["sd"]:.2f} positive {o["n_positive"]}/5  {o["diffs"]}')
