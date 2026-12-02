"""The symbol-label audit, identical for every dataset.

Per dataset and label, on the audit split: base rate; recogniser AUC with 1,000-resample bootstrap CIs for the
fixed predicate-label pairs; grounded rules kept by the unchanged strict filters (src/rules.py, with the single
fallback to AV >= 0.05); the largest added value of any grounded candidate that passes the count; the same for
label-label candidates where a dataset has several labels; for sarcasm and hate labels, P(label | q_mis >= 0.5)
against the base rate with Wilson CIs; best VLM AUC on the VLM split if scores exist; prior-matched chance level on
the evaluation split. src/rules.py is used unchanged: its module-level label list is pointed at the dataset's labels
for the duration of each call (the mining code reads the label list only to name consequents and apply the cap).

Writes results/extension/audit.csv, results/extension/audit_<ds>.json, rules/extension/<ds>_{F2,F1}.json.
Usage: python scripts/ext03_audit.py memotion2 metmeme hateful mmsd
"""
import sys, json
from itertools import combinations
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from src.common import RESULTS, ROOT, ALL_PREDS, write_json
from src import rules as R
from src.extdata import load, load_q, LABELS, AUDIT_SPLIT, NAMES
from src.metrics import f1_cls_avg

OUT = RESULTS / "extension"; OUT.mkdir(parents=True, exist_ok=True)
RD = ROOT / "rules" / "extension"; RD.mkdir(parents=True, exist_ok=True)
PAIRS = {   # (predicate, label column)
    "memotion1": [("txt_pos", "y_spos"), ("img_pos", "y_spos"), ("txt_neg", "y_sneg"), ("img_neg", "y_sneg"),
                  ("txt_irony", "y_sar"), ("mis", "y_sar"), ("txt_anger", "y_off")],
    "memotion2": [("txt_pos", "y_spos"), ("img_pos", "y_spos"), ("txt_neg", "y_sneg"), ("img_neg", "y_sneg"),
                  ("txt_irony", "y_sar"), ("mis", "y_sar"), ("txt_anger", "y_off")],
    "metmeme": [("txt_pos", "y_pos"), ("img_pos", "y_pos"), ("txt_neg", "y_neg"), ("img_neg", "y_neg"),
                ("txt_anger", "y_off")],
    "hateful": [("txt_neg", "y_hate"), ("img_neg", "y_hate"), ("txt_anger", "y_hate"), ("txt_disgust", "y_hate")],
    "mmsd": [("txt_irony", "y_sar"), ("mis", "y_sar")],
}
MIS_LABELS = {"memotion1": ["y_sar"], "memotion2": ["y_sar"], "hateful": ["y_hate"], "mmsd": ["y_sar"], "metmeme": []}
VLM = {"memotion1": ("vlm_scores_m1test.csv", "sample_id", "test"), "memotion2": ("vlm_scores_m2.csv", "sample_id", None), "metmeme": ("vlm_scores_met.csv", "file_name", None),
       "hateful": ("vlm_scores_hm_dev.csv", "sample_id", "dev"), "mmsd": ("vlm_scores_mmsd_test.csv", "sample_id", "test")}
VLM_PAIRS = {"y_spos": ["overall_pos", "caption_pos", "image_pos"], "y_pos": ["overall_pos", "caption_pos", "image_pos"],
             "y_sneg": ["overall_neg", "caption_neg", "image_neg"], "y_neg": ["overall_neg", "caption_neg", "image_neg"],
             "y_sar": ["sarcastic_yes"], "y_hate": ["overall_neg", "image_neg"], "y_off": ["overall_neg"]}
EXCLUSIVE = {"memotion1": {("spos", "sneg")}, "memotion2": {("spos", "sneg")}, "metmeme": {("pos", "neg")}}   # exclusive by construction
EVAL_SPLIT = {"memotion1": "test", "memotion2": None, "metmeme": "test", "hateful": "dev", "mmsd": "test"}
B = 1000


def proportion_confint(k, n, z=1.959964):
    """Wilson interval, the same helper as in 10_evaluate.py."""
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def auc_ci(y, s, seed=0):
    ok = ~np.isnan(s); y, s = y[ok], s[ok]
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan, int(ok.sum())
    a = roc_auc_score(y, s); rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            bs.append(roc_auc_score(y[i], s[i]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5), int(len(y))


class labels_as:
    """Point src/rules.py's label list at this dataset's labels (restored afterwards)."""
    def __init__(self, labs):
        self.labs = labs
    def __enter__(self):
        self.old = R.LABELS; R.LABELS = self.labs
    def __exit__(self, *a):
        R.LABELS = self.old


def mine_grounded(qdf, Y, labs):
    with labels_as(labs):
        rules, st = R.mine_F2(qdf, Y, seed=0)
        fallback = False
        if not rules:
            rules, st = R.mine_F2(qdf, Y, seed=0, min_av=0.05); fallback = True
    return rules, st, fallback


def candidate_av(Abin, Y, min_count=R.MIN_COUNT):
    """Largest added value per label (positive or negated consequent) over candidates with count >= min_count."""
    A = Abin.astype(float); nA = A.sum(0); keep = nA >= min_count
    out = []
    for j in range(Y.shape[1]):
        best = -1.0
        for yv in (Y[:, j], 1 - Y[:, j]):
            conf = (A[:, keep].T @ yv) / nA[keep]
            if keep.any():
                best = max(best, float((conf - yv.mean()).max()))
        out.append(best)
    return out


def grounded_antecedents(qdf):
    Qb = qdf[R.F2_POOL].values >= 0.5
    cols = [Qb[:, i] for i in range(len(R.F2_POOL))]
    for i, j in combinations(range(len(R.F2_POOL)), 2):
        cols.append(Qb[:, i] & Qb[:, j])
    return np.stack(cols, 1)


def label_label(ds, Y, labs):
    """Antecedents: every other label and its negation, excluding the same label and pairs exclusive by construction."""
    names, cols = [], []
    for j, l in enumerate(labs):
        names += [("lab:" + l,), ("not:" + l,)]; cols += [Y[:, j] == 1, Y[:, j] == 0]
    excl = EXCLUSIVE.get(ds, set())
    def skip(a, l):
        al = a[0].split(":")[1]
        return al == l or (al, l) in excl or (l, al) in excl
    with labels_as(labs):
        rules, st = R.mine(np.stack(cols, 1), names, Y, "F1", 0, R.MIN_AV, None, skip)
    # candidate-level largest AV per label, same exclusions
    A = np.stack(cols, 1).astype(float); nA = A.sum(0); best = []
    for j, l in enumerate(labs):
        b = -1.0
        for yv in (Y[:, j], 1 - Y[:, j]):
            for i, a in enumerate(names):
                if skip(a, l) or nA[i] < R.MIN_COUNT:
                    continue
                b = max(b, float((A[:, i] @ yv) / nA[i] - yv.mean()))
        best.append(b)
    return rules, st, best


def chance(Ytr, Yev, seed=2033):
    p = Ytr.mean(0); rng = np.random.default_rng(seed); m = []
    for _ in range(B):
        m.append(f1_cls_avg(Yev, (rng.random(Yev.shape) < p[None, :]).astype(float)).mean() * 100)
    return float(np.mean(m)), float(np.std(m, ddof=1))


def run(ds):
    d = load(ds); q = load_q(ds, d)
    labs = list(LABELS[ds]); short = [l[2:] for l in labs]
    sp = AUDIT_SPLIT[ds]
    m = np.ones(len(d), bool) if sp is None else (d.split == sp).values
    da, qa = d[m].reset_index(drop=True), q[m]
    qdf = pd.DataFrame(qa, columns=ALL_PREDS)
    Y = da[labs].values.astype(int)
    rules, st, fb = mine_grounded(qdf, Y, short)
    av_g = candidate_av(grounded_antecedents(qdf), Y)
    f1_rules, f1_st, av_l = (label_label(ds, Y, short) if len(labs) > 1 else ([], {}, [np.nan] * len(labs)))
    json.dump({"rules": rules, "stats": st, "fallback_used": fb}, open(RD / f"{ds}_F2.json", "w"), indent=1)
    if len(labs) > 1:
        json.dump({"rules": f1_rules, "stats": f1_st}, open(RD / f"{ds}_F1.json", "w"), indent=1)
    # VLM
    vf, vkey, vsplit = VLM[ds]; vpath = RESULTS / "vlm" / vf
    V = None
    if vpath.exists():
        V = pd.read_csv(vpath)
        if vkey == "file_name":
            V = V.merge(d[["file_name", "sample_id"]], on="file_name")
        V = V.merge(d[["sample_id"] + labs], on="sample_id")
    # chance level on the evaluation split, training rates from the audit split
    ev = EVAL_SPLIT[ds]
    Yev = (d[labs].values if ev is None else d[d.split == ev][labs].values).astype(float)
    ch = chance(Y.astype(float), Yev)
    rows, detail = [], {"dataset": ds, "n_audit": int(len(da)), "grounded_stats": st, "fallback_used": fb,
                        "n_grounded_rules": len(rules), "label_label_stats": f1_st, "n_label_label_rules": len(f1_rules),
                        "chance_eval": {"split": ev or "all", "n": int(len(Yev)), "mean": ch[0], "sd": ch[1]},
                        "auc": [], "vlm_auc": [], "mismatch": []}
    for j, l in enumerate(labs):
        y = Y[:, j]
        aucs = []
        for p, lab in PAIRS[ds]:
            if lab != l:
                continue
            a, lo, hi, n = auc_ci(y, qdf[p].values.astype(float))
            aucs.append((a, lo, hi, p)); detail["auc"].append({"label": l, "predicate": p, "auc": a, "ci": [lo, hi], "n": n})
        best = max(aucs, key=lambda t: t[0]) if aucs else (np.nan, np.nan, np.nan, "")
        vbest = (np.nan, np.nan, np.nan, "", 0)
        if V is not None and l in VLM_PAIRS:
            for c in VLM_PAIRS[l]:
                if c in V:
                    a, lo, hi, n = auc_ci(V[l].values.astype(int), V[c].values.astype(float))
                    detail["vlm_auc"].append({"label": l, "score": c, "auc": a, "ci": [lo, hi], "n": n})
                    if not np.isnan(a) and (np.isnan(vbest[0]) or a > vbest[0]):
                        vbest = (a, lo, hi, c, n)
        mis = {}
        if l in MIS_LABELS[ds]:
            hit = qdf["mis"].values >= 0.5
            k, n = int(y[hit].sum()), int(hit.sum())
            lo, hi = proportion_confint(k, n) if n else (np.nan, np.nan)
            mis = {"label": l, "n_mis": n, "rate_mis": k / n if n else np.nan, "wilson": [lo, hi],
                   "base_rate": float(y.mean()), "rate_no_mis": float(y[~hit].mean()),
                   "upper_minus_base_points": (hi - y.mean()) * 100 if n else np.nan}
            detail["mismatch"].append(mis)
        rows.append({"dataset": NAMES[ds], "label": LABELS[ds][l], "n": len(da), "base_rate": round(float(y.mean()), 3),
                     "best_recogniser": best[3], "auc": best[0], "auc_lo": best[1], "auc_hi": best[2],
                     "vlm_score": vbest[3], "vlm_auc": vbest[0], "vlm_lo": vbest[1], "vlm_hi": vbest[2], "vlm_n": vbest[4],
                     "grounded_rules_kept": sum(r["consequent"]["label"] == short[j] for r in rules),
                     "largest_av_grounded": av_g[j], "largest_av_label_label": av_l[j],
                     "label_label_rules_kept": sum(r["consequent"]["label"] == short[j] for r in f1_rules),
                     "n_mis": mis.get("n_mis", ""), "rate_mis": mis.get("rate_mis", ""),
                     "mis_lo": mis.get("wilson", ["", ""])[0], "mis_hi": mis.get("wilson", ["", ""])[1],
                     "fallback_used": fb, "chance_eval": round(ch[0], 2)})
    write_json(detail, OUT / f"audit_{ds}.json")
    return rows


if __name__ == "__main__":
    allrows = []
    for ds in sys.argv[1:]:
        r = run(ds); allrows += r
        print(pd.DataFrame(r).drop(columns=["dataset"]).round(3).to_string(index=False), flush=True)
    f = OUT / "audit.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    new = pd.DataFrame(allrows)
    if len(old):
        old = old[~old.dataset.isin(new.dataset.unique())]
    order = ["Memotion 1", "Memotion 2", "MET-Meme", "Hateful Memes", "MMSD2.0"]
    out = pd.concat([old, new])
    out["o"] = out.dataset.map({k: i for i, k in enumerate(order)}); out = out.sort_values(["o"], kind="stable").drop(columns="o")
    out.to_csv(f, index=False)
