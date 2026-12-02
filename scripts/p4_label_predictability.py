"""Descriptive: what predicts each Memotion label?

For each target label B, an L2 logistic regression on the training split from one feature set:
  other   - the three other gold labels + gold sentiment (one-hot); an upper reference, not deployable
  affect  - q(x), the 14 predicate probabilities
  affvlm  - q(x) + VLM scores (only if results/vlm/vlm_scores_m1all.csv covers train, val and test)
  emb     - z, the 1,152-d CLIP + MiniLM embeddings (standardised on train)
C from {0.01, 0.1, 1, 10} by 5-fold stratified CV (ROC AUC) on train; threshold from validation (official
class-averaged F1, same 0.10-0.90 grid as the main runs). Test ROC AUC and per-label official F1 with
1,000-sample bootstrap 95% CIs. Tests no hypothesis.
Writes results/p4_label_predictability.json and paper/tables/p4_rows.tex.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from src.common import FEAT, RESULTS, ROOT, LABELS, ALL_PREDS, load_samples, write_json
from src.metrics import tune_thresholds, f1_cls_avg

B = 1000
rng = np.random.default_rng(2027)
df = load_samples()
qdf = pd.read_csv(FEAT / "predicates.csv"); assert (qdf.sample_id.values == df.sample_id.values).all()
Y = df[[f"y_{l}" for l in LABELS]].values.astype(int)
S1 = np.eye(3)[df.s.values.astype(int)]
Q = qdf[ALL_PREDS].values.astype(float)
Z = np.c_[np.load(FEAT / "z_img.npy"), np.load(FEAT / "z_txt.npy")].astype(float)
idx = {k: np.where(df.split.values == k)[0] for k in ["train", "val", "test"]}

SETS = {"other": None, "affect": Q, "emb": Z}
vf = RESULTS / "vlm" / "vlm_scores_m1all.csv"
if vf.exists():
    V = pd.read_csv(vf)
    V = df[["sample_id"]].merge(V, on="sample_id", how="left")
    vcols = [c for c in V.columns if c != "sample_id"]
    if not V[vcols].iloc[np.r_[idx["train"], idx["val"], idx["test"]]].isna().any().any():
        SETS = {"other": None, "affect": Q, "affvlm": np.c_[Q, V[vcols].values.astype(float)], "emb": Z}
NAMES = {"other": "Other labels", "affect": "Affect $q(x)$", "affvlm": "Affect + VLM",
         "emb": "Embeddings $z$"}


def boot(y, p, th):
    a = roc_auc_score(y, p); f = float(f1_cls_avg(y[:, None].astype(float), (p >= th)[:, None].astype(float))[0])
    A, F = [], []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            A.append(roc_auc_score(y[i], p[i]))
            F.append(float(f1_cls_avg(y[i, None].astype(float), (p[i] >= th)[:, None].astype(float))[0]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"auc": float(a), "auc_ci": ci(A), "f1": f, "f1_ci": ci(F)}


out, Ptest = {}, {}
for s, X0 in SETS.items():
    out[s] = {}; Ptest[s] = np.zeros((len(idx["test"]), 4)); TH = np.zeros(4)
    for j, l in enumerate(LABELS):
        X = np.c_[np.delete(Y, j, 1), S1] if s == "other" else X0
        sc = StandardScaler().fit(X[idx["train"]])
        Xt = {k: sc.transform(X[v]) for k, v in idx.items()}
        g = GridSearchCV(LogisticRegression(penalty="l2", max_iter=5000),
                         {"C": [0.01, 0.1, 1, 10]}, scoring="roc_auc",
                         cv=StratifiedKFold(5, shuffle=True, random_state=2027), n_jobs=4)
        g.fit(Xt["train"], Y[idx["train"], j])
        pv = g.predict_proba(Xt["val"])[:, 1]; pt = g.predict_proba(Xt["test"])[:, 1]
        th = float(tune_thresholds(pv[:, None], Y[idx["val"], j:j + 1])[0])
        out[s][l] = {"C": g.best_params_["C"], "cv_auc": float(g.best_score_), "threshold": th,
                     **boot(Y[idx["test"], j], pt, th)}
        Ptest[s][:, j] = pt; TH[j] = th
        print(f"{s:7s} {l}: C={g.best_params_['C']:<5} test AUC {out[s][l]['auc']:.3f} "
              f"[{out[s][l]['auc_ci'][0]:.3f},{out[s][l]['auc_ci'][1]:.3f}]  F1 {out[s][l]['f1']:.3f}")
    # mean over labels (official macro-F1), bootstrap over memes jointly
    yt = Y[idx["test"]]; yh = (Ptest[s] >= TH[None, :]).astype(float)
    mf = float(f1_cls_avg(yt.astype(float), yh).mean()); ma = float(np.mean([out[s][l]["auc"] for l in LABELS]))
    MF, MA = [], []
    for _ in range(B):
        i = rng.integers(0, len(yt), len(yt))
        MF.append(float(f1_cls_avg(yt[i].astype(float), yh[i]).mean()))
        MA.append(float(np.mean([roc_auc_score(yt[i, j], Ptest[s][i, j]) for j in range(4)])))
    out[s]["mean"] = {"auc": ma, "auc_ci": [float(np.percentile(MA, 2.5)), float(np.percentile(MA, 97.5))],
                      "f1": mf, "f1_ci": [float(np.percentile(MF, 2.5)), float(np.percentile(MF, 97.5))]}
    print(f"{s:7s} mean AUC {ma:.3f}  macro-F1 {mf:.3f} {out[s]['mean']['f1_ci']}")

write_json({"results": out, "n_test": int(len(idx["test"])),
            "note": "descriptive analysis; tests no hypothesis"},
           RESULTS / "p4_label_predictability.json")

lines = []
for s in SETS:
    r = out[s]
    cells = [f"{r[l]['auc']:.2f}" for l in LABELS]
    m = r["mean"]
    lines.append(f"{NAMES[s]} & " + " & ".join(cells) +
                 f" & {m['auc']:.2f} {{\\tiny[{m['auc_ci'][0]:.2f}, {m['auc_ci'][1]:.2f}]}}"
                 f" & {100 * m['f1']:.1f} {{\\tiny[{100 * m['f1_ci'][0]:.1f}, {100 * m['f1_ci'][1]:.1f}]}} \\\\")
(ROOT / "paper" / "tables" / "p4_rows.tex").write_text("\n".join(lines), encoding="utf-8")
