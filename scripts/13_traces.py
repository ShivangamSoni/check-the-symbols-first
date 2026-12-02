"""R1r decision traces on test memes (text only; no images shown). Picks two correct and two wrong
decisions with the strongest traces. Writes results/traces.json."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.common import RESULTS, RULES, LABELS, read_json, write_json
from src.train import Data, PRED_DIR
from src.noisy_or import NoisyOR
from src import rules as R

D = Data.get(); te = D.idx["test"]; tr = D.idx["train"]
rules = [r for f in ("F2r", "F3") for r in read_json(RULES / f"rules_{f}.json")["rules"] if r["weight"] > 0]
A = R.static_antecedents(rules, D.qdf)
m = NoisyOR(rules).fit(A[tr], D.Y[tr], seed=0)
z = np.load(PRED_DIR / "R1r_main_f1.0_s0.npz"); th = z["th"]; Pt = z["test"]
assert np.allclose(m.predict(A[te]), Pt, atol=1e-5)
cands = []
for i, gi in enumerate(te):
    tr_ = m.trace(A[gi])
    for j, l in enumerate(LABELS):
        items = [t for t in tr_ if t[1] == l]
        if not items: continue
        strength = max(t[3] for t in items)
        pred = int(Pt[i, j] >= th[j]); gold = int(D.Y[gi, j])
        cands.append((strength, i, l, pred, gold, items, float(Pt[i, j]), float(th[j])))
cands.sort(key=lambda c: -c[0])
pick = [c for c in cands if c[3] == c[4]][:6] + [c for c in cands if c[3] != c[4]][:6]
out = []
for s, i, l, pred, gold, items, p, t in pick:
    gi = te[i]
    out.append({"sample_id": D.df.sample_id[gi], "caption": D.df.caption[gi][:200], "label": l, "pred": pred, "gold": gold,
                "p": round(p, 3), "threshold": t, "trace": [{"rule": a, "dir": d, "strength": round(v, 3),
                "reading": R.reading(next(r for r in rules if r["rule_id"] == a))} for a, _, d, v in items],
                "preds": {k: round(float(D.qdf[k].values[gi]), 2) for k in ["txt_pos", "txt_neg", "txt_irony", "txt_joy", "txt_disgust", "txt_surprise", "img_pos", "img_neg", "img_texty"]}})
write_json(out, RESULTS / "traces.json")
for o in out: print(json.dumps(o)[:600]); print()
# share of test decisions with a non-empty trace
nonempty = np.mean([[any(t[1] == l for t in m.trace(A[gi])) for l in LABELS] for gi in te], 0)
print("share of test decisions with non-empty trace per label", dict(zip(LABELS, nonempty.round(3))))
write_json({"nonempty_trace_share": dict(zip(LABELS, nonempty.tolist())), "params": m.export()}, RESULTS / "trace_stats.json")
