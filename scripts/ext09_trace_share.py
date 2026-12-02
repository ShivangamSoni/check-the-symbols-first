"""Share of test decisions of the rule-only model with a non-empty trace (at least one rule
contributing more than 0.05, the definition of NoisyOR.trace used for Memotion in 13_traces.py), on MET-Meme and
MMSD2.0. Uses the saved rules and rule-only parameters of ext06_train.py; no refitting.
Writes results/extension/trace_share.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.common import RESULTS, ALL_PREDS, read_json, write_json
from src.extdata import load, load_q, LABELS
from src import rules as R

out = {}
for ds in ["metmeme", "mmsd"]:
    D = RESULTS / "extension" / f"train_{ds}"
    rj = read_json(D / "rules.json"); par = read_json(D / "R1_params.json")
    grounded = [r for r in rj["F2"] + rj["F3"] if r["weight"] > 0]
    d = load(ds); qdf = pd.DataFrame(load_q(ds, d), columns=ALL_PREDS)
    te = np.where(d.split == "test")[0]
    A = R.static_antecedents(grounded, qdf)[te]
    col = {r["rule_id"]: k for k, r in enumerate(grounded)}
    share = {}
    for l, p in par.items():
        contrib = np.zeros((len(te), 0))
        for rid, w in p["pos"] + p["neg"]:
            contrib = np.c_[contrib, w * A[:, col[rid]]]
        share[l] = float((contrib > 0.05).any(1).mean()) if contrib.shape[1] else 0.0
    out[ds] = {"n_test": int(len(te)), "n_rules": len(grounded), "share_nonempty_trace": share}
    print(ds, out[ds])
out["memotion1"] = read_json(RESULTS / "trace_stats.json")["nonempty_trace_share"]
write_json(out, RESULTS / "extension" / "trace_share.json")
print(out["memotion1"])
