"""R1: noisy-OR over F2 + F3 rules, at full data and on each low-data subset (rules re-mined per subset).
Saves predictions in the same format as the networks and logs validation metrics to runs.jsonl."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.common import RESULTS, RULES, write_json
from src.train import Data, subset_indices, get_rules, violation_rate, PRED_DIR
from src.noisy_or import NoisyOR
from src.metrics import tune_thresholds, all_metrics
from src import rules as R
from src.common import read_json

D = Data.get()
va, te, m2 = D.idx["val"], D.idx["test"], D.idx["m2"]
eval_rules = [r for f in ("F2", "F2r", "F3") for r in read_json(RULES / f"rules_{f}.json")["rules"] if r["weight"] > 0]
A_eval = R.static_antecedents(eval_rules, D.qdf)
jobs = [(1.0, 0)] + [(f, s) for f in [0.1, 0.25, 0.5] for s in range(5)]
for exp, fams in [("R1", ("F2", "F3")), ("R1r", ("F2r", "F3"))]:
  for frac, seed in jobs:
    key = f"{exp}_{'main' if frac == 1.0 else 'low'}_f{frac}_s{seed}"
    if (PRED_DIR / f"{key}.npz").exists():
        continue
    t0 = time.time()
    tr = subset_indices(D.idx["train"], D.Y, D.S, frac, seed)
    rs = get_rules(D, tr, frac, seed)
    rules = [r for f in fams for r in rs[f] if r["weight"] > 0]
    A = R.static_antecedents(rules, D.qdf)
    m = NoisyOR(rules).fit(A[tr], D.Y[tr], seed=seed)
    Pv, Pt, Pm = m.predict(A[va]), m.predict(A[te]), m.predict(A[m2])
    th = tune_thresholds(Pv, D.Y[va])
    vm, vg, vn = violation_rate(Pv, th, A_eval[va], eval_rules, D.Y[va])
    np.savez_compressed(PRED_DIR / f"{key}.npz", val=Pv, test=Pt, m2=Pm, th=th, train_idx=tr)
    if frac == 1.0:
        write_json({"rules": [r["rule_id"] for r in rules], "params": m.export()}, RULES / f"{exp}_params.json")
    rec = {"exp": exp, "tag": "main" if frac == 1.0 else "low", "frac": frac, "seed": seed, "lam": 0.0,
           "alpha": 0.0, "pos_weight": False, "key": key, "n_train": int(len(tr)), "n_rules_static": len(rules),
           "n_rules_f1": 0, "seconds": round(time.time() - t0, 1), "threshold": th.tolist(),
           **all_metrics(Pv, D.Y[va], th, prefix="val_"),
           "val_violation_model": vm, "val_violation_gold": vg, "val_violation_pairs": vn}
    with open(RESULTS / "runs.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(key, f"val_F1={rec['val_macro_f1']:.4f}", "rules", len(rules), flush=True)
