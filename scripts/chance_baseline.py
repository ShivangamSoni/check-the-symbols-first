"""Prior-matched random baseline for the official Memotion Task B metric (class-averaged F1 per label, mean
over the four labels). For each label, a random guesser predicts "positive" with probability p, where p is the
label's positive rate on the Memotion-1 training split. 1,000 draws per evaluation set; mean and standard
deviation over draws. Expected value is close to 50 for every label, whatever p is.
Writes results/chance_baseline.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.common import RESULTS, load_samples, write_json
from src.metrics import f1_cls_avg

LAB = ["y_hum", "y_sar", "y_off", "y_mot"]
S = load_samples()
train = S[(S.dataset == "m1") & (S.split == "train")]
p_train = train[LAB].astype(float).mean().to_numpy()
SETS = {"m1_test": S[(S.dataset == "m1") & (S.split == "test")], "m2_transfer": S[S.dataset == "m2"]}
rng = np.random.default_rng(2033)
B = 1000
out = {"p_train": dict(zip(LAB, p_train.round(4).tolist())), "draws": B, "sets": {}}
for name, d in SETS.items():
    Y = d[LAB].astype(float).to_numpy()
    for prior_name, p in [("train_prior", p_train), ("own_prior", Y.mean(0))]:
        macro, per = [], []
        for _ in range(B):
            Yh = (rng.random(Y.shape) < p[None, :]).astype(float)
            f = f1_cls_avg(Y, Yh)
            per.append(f); macro.append(f.mean())
        macro = np.array(macro) * 100; per = np.array(per) * 100
        out["sets"].setdefault(name, {})[prior_name] = {
            "n": int(len(Y)), "macro_f1_mean": float(macro.mean()), "macro_f1_sd": float(macro.std(ddof=1)),
            "macro_f1_p2.5": float(np.percentile(macro, 2.5)), "macro_f1_p97.5": float(np.percentile(macro, 97.5)),
            "per_label_mean": dict(zip(["hum", "sar", "off", "mot"], per.mean(0).round(2).tolist()))}
write_json(out, RESULTS / "chance_baseline.json")
for name, v in out["sets"].items():
    for pr, r in v.items():
        print(f"{name:12s} {pr:12s} n={r['n']:5d}  {r['macro_f1_mean']:.2f} +- {r['macro_f1_sd']:.2f} "
              f"[{r['macro_f1_p2.5']:.2f}, {r['macro_f1_p97.5']:.2f}]  per label {r['per_label_mean']}")
