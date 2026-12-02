"""P1 analysis: the first re-annotation.

Inputs (from --ann-dir, default annotation):
  p1_items.csv, errors_items.csv     private item -> sample_id mapping
  human/A1_main.csv, human/A2_main.csv (+ *_errors.csv)   from the human package
Outputs (to --out, default results/p1): p1_results.json, p1_table.tex, confusion_overall.csv.

Fresh label = agreed label of the two human annotators (memes where both give the same answer).
Each annotator alone is a robustness check. Skips are missing.
A-checks:
  A1 reliability: linear-weighted kappa (overall/caption/image sentiment, on the 3 sentiment classes), plain kappa
     (sarcastic, funny); 1,000-sample bootstrap 95% CIs. Descriptive.
  A2 kappa(A1,A2) - mean(kappa(A1,Mem), kappa(A2,Mem)) on overall_sent; supported if CI excludes 0.
  A3 AUC(txt_pos vs fresh positive caption) - AUC(txt_pos vs Memotion positive sentiment), same memes; same for
     txt_neg (fresh negative caption vs Memotion negative). Paired bootstrap; supported if CI excludes 0 (> 0).
  A4 as A3 with img_pos / img_neg vs fresh image_sent, on memes neither annotator marked "text only".
  A5 AUC(txt_irony vs fresh sarcastic) and vs Memotion sarcasm. Descriptive.
Top-up rule: fewer than 40 memes labelled negative overall by at least one annotator -> annotate the top-up set.
Decision rules: the first matching row is reported.
"""
import sys, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, cohen_kappa_score
from src.common import ROOT, FEAT, load_samples, write_json

ap = argparse.ArgumentParser()
ap.add_argument("--ann-dir", default=str(ROOT / "annotation"))
ap.add_argument("--out", default=str(ROOT / "results" / "p1"))
ap.add_argument("--include-topup", action="store_true")
ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args()
ANN, OUT = Path(a.ann_dir), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2027)
SENT = {"negative": 0, "neutral": 1, "positive": 2}

items = pd.read_csv(ANN / "p1_items.csv")
items = items[items.set.isin(["main", "topup"] if a.include_topup else ["main"])]
S = load_samples().set_index("sample_id")
Q = pd.read_csv(FEAT / "predicates.csv").set_index("sample_id")
base = items.set_index("item_id")[["sample_id", "caption_empty", "near_dup_train"]]
base["mem_sent"] = S.loc[base.sample_id, "s"].values               # 0 neg, 1 neu, 2 pos
base["mem_sar"] = S.loc[base.sample_id, "y_sar"].values
base["mem_hum"] = S.loc[base.sample_id, "y_hum"].values
for c in ["txt_pos", "txt_neg", "txt_irony", "img_pos", "img_neg"]:
    base[c] = Q.loc[base.sample_id, c].values
vlm_f = ROOT / "results" / "vlm" / "vlm_scores_m1test.csv"
if vlm_f.exists():
    V = pd.read_csv(vlm_f).set_index("sample_id")
    for c in V.columns:
        base[f"vlm_{c}"] = V.reindex(base.sample_id)[c].values


def last_rows(path):
    if not path.exists():
        return None
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    d = d.groupby("item_id").tail(1).set_index("item_id")
    d = d[d.skipped.isin(["0", "1"])] if "skipped" in d else d
    if "skipped" in d:
        d = d[d.skipped == "0"]
    return d


humans = {n: last_rows(ANN / "human" / f"A{n}_main.csv") for n in (1, 2)}
humans = {n: d for n, d in humans.items() if d is not None}


def col(d, field, ids):
    return d.reindex(ids)[field] if d is not None else pd.Series(index=ids, dtype=object)


def boot_ci(fn, n, B=a.boot):
    vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        try:
            v = fn(i)
        except ValueError:
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) > 50 else [None, None]


def kappa(x, y, weighted=False):
    m = x.notna() & y.notna()
    x, y = x[m].values, y[m].values
    if len(x) < 10 or len(set(x) | set(y)) < 2:
        return None, [None, None], int(len(x))
    w = "linear" if weighted else None
    k = cohen_kappa_score(x, y, weights=w)
    ci = boot_ci(lambda i: cohen_kappa_score(x[i], y[i], weights=w), len(x))
    return float(k), ci, int(len(x))


def sent_num(s):
    return s.map(SENT)


def auc(y, s):
    y = np.asarray(y, int)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def auc_diff(y_fresh, y_mem, score):
    """AUC(score vs fresh) - AUC(score vs Memotion) on the same memes, paired bootstrap."""
    m = y_fresh.notna()
    yf, ym, sc = y_fresh[m].astype(int).values, y_mem[m].astype(int).values, score[m].values
    f = lambda i: (roc_auc_score(yf[i], sc[i]) - roc_auc_score(ym[i], sc[i])) if (0 < yf[i].sum() < len(i) and 0 < ym[i].sum() < len(i)) else None
    d = f(np.arange(len(yf)))
    return {"auc_fresh": auc(yf, sc), "auc_memotion": auc(ym, sc), "diff": d, "ci": boot_ci(f, len(yf)), "n": int(len(yf)),
            "n_pos_fresh": int(yf.sum()), "n_pos_mem": int(ym.sum())}


ids = base.index
R = {"n_items": int(len(ids)), "annotators": sorted(humans)}

# ---------------- fresh labels ----------------
def agreed(field):
    if len(humans) < 2:
        return col(humans.get(1), field, ids)                       # single-annotator fallback
    x, y = col(humans[1], field, ids), col(humans[2], field, ids)
    return x.where(x == y)


fresh = {f: agreed(f) for f in ["caption_sent", "image_sent", "overall_sent", "sarcastic", "funny"]}
R["coverage"] = {k: int(v.notna().sum()) for k, v in fresh.items()}
R["coverage"]["annotated_by"] = {n: int(len(d.index.intersection(ids))) for n, d in humans.items()}
R["flags_in_sample"] = {"caption_empty": int(base.caption_empty.sum()), "near_dup_train": int(base.near_dup_train.sum())}

# top-up rule
neg_any = pd.Series(False, index=ids)
for d in humans.values():
    neg_any |= (col(d, "overall_sent", ids) == "negative")
R["topup"] = {"n_negative_by_any": int(neg_any.sum()), "needed": bool(neg_any.sum() < 40)}

# ---------------- A1 reliability ----------------
A1 = {}
raters = {f"A{n}": d for n, d in humans.items()}
pairs = [("A1", "A2")]
for p, q in pairs:
    if p not in raters or q not in raters:
        continue
    r = {}
    for f in ["overall_sent", "caption_sent", "image_sent"]:
        r[f] = kappa(sent_num(col(raters[p], f, ids)), sent_num(col(raters[q], f, ids)), weighted=True)
    for f in ["sarcastic", "funny"]:
        r[f] = kappa(col(raters[p], f, ids), col(raters[q], f, ids))
    A1[f"{p}|{q}"] = r
R["A1_reliability"] = A1

# ---------------- A2 humans agree with each other more than with Memotion ----------------
mem = base.mem_sent.astype(float)
kv = {}
for name, d in raters.items():
    kv[name] = kappa(sent_num(col(d, "overall_sent", ids)), mem, weighted=True)
R["kappa_vs_memotion_overall"] = kv
if len(humans) == 2:
    x1 = sent_num(col(humans[1], "overall_sent", ids)); x2 = sent_num(col(humans[2], "overall_sent", ids))
    m = x1.notna() & x2.notna()
    X1, X2, M = x1[m].values, x2[m].values, mem[m].values
    def a2(i):
        return cohen_kappa_score(X1[i], X2[i], weights="linear") - 0.5 * (
            cohen_kappa_score(X1[i], M[i], weights="linear") + cohen_kappa_score(X2[i], M[i], weights="linear"))
    d = a2(np.arange(len(X1))); ci = boot_ci(a2, len(X1))
    R["A2"] = {"diff": float(d), "ci": ci, "n": int(len(X1)), "supported": bool(ci[0] is not None and ci[0] > 0)}

# ---------------- A3 / A4 / A5 ----------------
def checks(label_src, tag):
    out = {}
    cap, img, sar = label_src["caption_sent"], label_src["image_sent"], label_src["sarcastic"]
    capv = cap.where(cap.isin(["negative", "neutral", "positive"]))
    out["A3_txt_pos"] = auc_diff((capv == "positive").where(capv.notna()), (base.mem_sent == 2), base.txt_pos)
    out["A3_txt_neg"] = auc_diff((capv == "negative").where(capv.notna()), (base.mem_sent == 0), base.txt_neg)
    keep = img.isin(["negative", "neutral", "positive"])
    if tag == "agreed" and len(humans) == 2:                         # exclude memes either annotator marked text only
        keep &= (col(humans[1], "image_sent", ids) != "text only") & (col(humans[2], "image_sent", ids) != "text only")
    imgv = img.where(keep)
    out["A4_img_pos"] = auc_diff((imgv == "positive").where(imgv.notna()), (base.mem_sent == 2), base.img_pos)
    out["A4_img_neg"] = auc_diff((imgv == "negative").where(imgv.notna()), (base.mem_sent == 0), base.img_neg)
    sv = (sar == "yes").where(sar.notna())
    out["A5_irony"] = auc_diff(sv, base.mem_sar == 1, base.txt_irony)
    for c in [c for c in base.columns if c.startswith("vlm_")]:      # P3 VLM rows if available
        tgt = {"vlm_caption_pos": ("A3", capv, "positive", 2), "vlm_caption_neg": ("A3", capv, "negative", 0),
               "vlm_image_pos": ("A4", imgv, "positive", 2), "vlm_image_neg": ("A4", imgv, "negative", 0),
               "vlm_overall_pos": ("ov", label_src["overall_sent"], "positive", 2),
               "vlm_overall_neg": ("ov", label_src["overall_sent"], "negative", 0)}.get(c)
        if tgt:
            _, lab, val, mv = tgt
            out[c] = auc_diff((lab == val).where(lab.notna()), base.mem_sent == mv, base[c])
        if c == "vlm_sarcastic_yes":
            out[c] = auc_diff(sv, base.mem_sar == 1, base[c])
    for k in ["A3_txt_pos", "A3_txt_neg", "A4_img_pos", "A4_img_neg"]:
        ci = out[k]["ci"]
        out[k]["supported"] = bool(ci[0] is not None and ci[0] > 0)
    out["A3_supported"] = out["A3_txt_pos"]["supported"] or out["A3_txt_neg"]["supported"]
    out["A4_supported"] = out["A4_img_pos"]["supported"] or out["A4_img_neg"]["supported"]
    return out


R["checks_agreed"] = checks(fresh, "agreed")
for n, d in humans.items():
    R[f"checks_A{n}"] = checks({f: col(d, f, ids) for f in fresh}, f"A{n}")

# confusion: fresh overall vs Memotion sentiment
conf = pd.crosstab(fresh["overall_sent"], base.mem_sent.map({0: "negative", 1: "neutral", 2: "positive"}),
                   rownames=["fresh"], colnames=["memotion"], dropna=True)
conf.to_csv(OUT / "confusion_overall.csv")
R["confusion_overall"] = conf.to_dict()

# ---------------- decision rules ----------------
k12 = A1.get("A1|A2", {}).get("overall_sent", (None,))[0]
ca = R["checks_agreed"]
vlm_mem = [ca.get(c, {}).get("auc_memotion") for c in ["vlm_overall_pos", "vlm_overall_neg"]]
row = None
if k12 is not None and k12 < 0.2:
    row = 1
elif vlm_mem[0] is not None and max(v for v in vlm_mem if v is not None) >= 0.60:
    row = 2                                   # also requires CI above the recognisers: checked by hand in the paper
elif (ca["A3_supported"] or ca["A4_supported"]) and R.get("A2", {}).get("supported"):
    row = 3
elif not (ca["A3_supported"] or ca["A4_supported"]) and any(
        (ca.get(c, {}).get("auc_fresh") or 0) >= 0.60 for c in ["vlm_caption_pos", "vlm_caption_neg", "vlm_image_pos", "vlm_image_neg"]):
    row = 4
else:
    row = 5
R["decision_row"] = row
R["single_annotator_fallback"] = len(humans) < 2

# ---------------- error typology ----------------
E = {}
for n in (1, 2):
    d = last_rows(ANN / "human" / f"A{n}_errors.csv")
    if d is not None:
        E[f"A{n}"] = d
err_items = pd.read_csv(ANN / "errors_items.csv").set_index("item_id")
ET = {"counts": {k: d.primary_type.value_counts().to_dict() for k, d in E.items()},
      "agree_with_gold": {k: d.agree_with_gold.value_counts().to_dict() for k, d in E.items()}}
if "A1" in E and "A2" in E:
    ET["kappa_A1_A2_type"] = kappa(col(E["A1"], "primary_type", err_items.index), col(E["A2"], "primary_type", err_items.index))
    x, y = col(E["A1"], "primary_type", err_items.index), col(E["A2"], "primary_type", err_items.index)
    ET["agreed_counts"] = x.where(x == y).value_counts().to_dict()
R["error_typology"] = ET

write_json(R, OUT / "p1_results.json")


# ---------------- LaTeX table ----------------
def fk(t):
    k, ci, n = t
    return "--" if k is None else f"{k:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]" if ci[0] is not None else f"{k:.2f}"


def fa(d):
    if d["diff"] is None:
        return "--"
    ci = d["ci"]
    return f"{d['auc_fresh']:.2f} & {d['auc_memotion']:.2f} & {d['diff']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] & {d['n']}"


lines = []
if "A1|A2" in A1:
    for f, nm in [("overall_sent", "Overall feeling"), ("caption_sent", "Caption feeling"), ("image_sent", "Picture feeling"),
                  ("sarcastic", "Sarcastic"), ("funny", "Funny")]:
        lines.append(f"$\\kappa$ annotators, {nm} & \\multicolumn{{4}}{{l}}{{{fk(A1['A1|A2'][f])}}} \\\\")
for nm, k in [("Caption positive (txt-pos)", "A3_txt_pos"), ("Caption negative (txt-neg)", "A3_txt_neg"),
              ("Picture positive (img-pos)", "A4_img_pos"), ("Picture negative (img-neg)", "A4_img_neg"),
              ("Sarcastic (irony)", "A5_irony")]:
    lines.append(f"{nm} & {fa(ca[k])} \\\\")
(OUT / "p1_table.tex").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({k: R[k] for k in ["n_items", "annotators", "coverage", "topup", "decision_row"]}, indent=1))
print("A2", R.get("A2")); print({k: (ca[k]["auc_fresh"], ca[k]["auc_memotion"], ca[k]["diff"], ca[k]["ci"]) for k in ["A3_txt_pos", "A3_txt_neg", "A4_img_pos", "A4_img_neg", "A5_irony"]})
