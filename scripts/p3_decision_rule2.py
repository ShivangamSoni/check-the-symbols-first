"""Check of decision rule 2 of the re-annotation: does the VLM track Memotion's own
sentiment labels with AUC >= 0.60 and an interval above the recognisers? Compared on the same memes
(Memotion-1 test split; the 2,000-meme Memotion-2 sample), with a paired bootstrap of the AUC difference.
Writes results/p3_decision_rule2.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from src.common import FEAT, RESULTS, load_samples, write_json

rng = np.random.default_rng(2030); B = 1000
S = load_samples(); Q = pd.read_csv(FEAT / "predicates.csv"); d = S.merge(Q, on="sample_id")
sets = {"m1test": (d[(d.dataset == "m1") & (d.split == "test")], "vlm_scores_m1test.csv"),
        "m2sample": (d[d.dataset == "m2"], "vlm_scores_m2.csv")}
PAIRS = [("pos", "overall_pos", ["txt_pos", "img_pos"]), ("neg", "overall_neg", ["txt_neg", "img_neg"]),
         ("neg", "caption_neg", ["txt_neg"]), ("neg", "image_neg", ["img_neg"])]
out = {}
for name, (base, f) in sets.items():
    j = base.merge(pd.read_csv(RESULTS / "vlm" / f), on="sample_id")
    res = []
    for kind, vcol, fcols in PAIRS:
        y = (j.s == (2 if kind == "pos" else 0)).astype(int).to_numpy()
        for fc in fcols:
            a, b = j[vcol].to_numpy(), j[fc].to_numpy()
            diff = []
            for _ in range(B):
                i = rng.integers(0, len(y), len(y))
                if 0 < y[i].sum() < len(i):
                    diff.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
            res.append({"label": kind, "vlm": vcol, "recogniser": fc, "n": int(len(y)),
                        "auc_vlm": float(roc_auc_score(y, a)), "auc_recogniser": float(roc_auc_score(y, b)),
                        "diff_ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]})
    out[name] = res
best = max(r["auc_vlm"] for v in out.values() for r in v)
met = any(r["auc_vlm"] >= 0.60 and r["diff_ci"][0] > 0 for v in out.values() for r in v)
out["decision_rule_2"] = {"max_vlm_auc_on_memotion_sentiment": best, "met": bool(met)}
write_json(out, RESULTS / "p3_decision_rule2.json")
for k, v in out.items():
    if k == "decision_rule_2": print(k, v); continue
    for r in v: print(k, r["vlm"], "vs", r["recogniser"], f"{r['auc_vlm']:.3f} vs {r['auc_recogniser']:.3f}", "diff CI", [round(x, 3) for x in r["diff_ci"]])
