"""Recogniser-vs-label AUCs on Memotion 1 (training split), Memotion 2
(8,500 labelled memes) and MET-Meme (English), with 1,000-sample bootstrap 95% CIs on every cell.
Same predicates, prompts and labels as before; no tuning. Optional VLM rows (P3) when results/vlm/*.csv exist.
Writes results/p2_recogniser_table.json and paper/tables/recog_rows.tex.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from src.common import FEAT, RESULTS, ROOT, load_samples, write_json

rng = np.random.default_rng(2027)
B = 1000
S = load_samples(); Q = pd.read_csv(FEAT / "predicates.csv")
d = S.merge(Q, on="sample_id")
m1 = d[d.split == "train"]; m2 = d[d.dataset == "m2"]
met = pd.read_csv(FEAT / "metmeme_predicates.csv")
POS, NEG = {"happiness", "love"}, {"anger", "sorrow", "fear", "hate"}

# optional VLM scores (P3). The VLM ran on the Memotion-1 *test* split (1,878), a random 2,000 of Memotion 2
# (seed 2029) and all English MET-Meme memes, so its Memotion cells use those memes, not the training split.
VL = {}
for name, f in [("m1", "vlm_scores_m1test.csv"), ("m2", "vlm_scores_m2.csv"), ("met", "vlm_scores_met.csv")]:
    p = RESULTS / "vlm" / f
    if p.exists():
        VL[name] = pd.read_csv(p)
m1test = d[(d.dataset == "m1") & (d.split == "test")]


def auc_ci(y, s):
    y = np.asarray(y, int); s = np.asarray(s, float)
    ok = ~np.isnan(s); y, s = y[ok], s[ok]
    if not 0 < y.sum() < len(y):
        return None
    a = roc_auc_score(y, s); bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            bs.append(roc_auc_score(y[i], s[i]))
    return {"auc": float(a), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": int(len(y)),
            "n_pos": int(y.sum())}


def lab(df, kind):
    if kind == "pos": return df.s == 2
    if kind == "neg": return df.s == 0
    if kind == "off": return df.y_off == 1
    if kind == "sar": return df.y_sar == 1


ROWS = [  # name, predicate, Memotion label kind, MET label function
    (r"Caption pos.\ $\to$ positive", "txt_pos", "pos", lambda m: m.category.isin(POS)),
    (r"Caption neg.\ $\to$ negative", "txt_neg", "neg", lambda m: m.category.isin(NEG)),
    (r"Image pos.\ $\to$ positive", "img_pos", "pos", lambda m: m.category.isin(POS)),
    (r"Image neg.\ $\to$ negative", "img_neg", "neg", lambda m: m.category.isin(NEG)),
    (r"Caption neg.\ $\to$ offensive", "txt_neg", "off", lambda m: m.offensiveness >= 1),
    (r"Caption anger $\to$ offensive", "txt_anger", "off", lambda m: m.offensiveness >= 1),
    (r"Caption irony $\to$ sarcastic", "txt_irony", "sar", None),
    (r"Mismatch $\to$ sarcastic", "mis", "sar", None),
    (r"Caption anger $\to$ anger", "txt_anger", None, lambda m: m.category == "anger"),
    (r"Caption joy $\to$ happiness", "txt_joy", None, lambda m: m.category == "happiness"),
    (r"Caption sadness $\to$ sorrow", "txt_sadness", None, lambda m: m.category == "sorrow"),
]
out = []
for name, pred, mk, metf in ROWS:
    r = {"row": name, "pred": pred}
    r["m1"] = auc_ci(lab(m1, mk), m1[pred]) if mk else None
    r["m2"] = auc_ci(lab(m2, mk), m2[pred]) if mk else None
    r["met"] = auc_ci(metf(met), met[pred]) if (metf and pred in met) else None
    out.append(r)

VROWS = [  # name, VLM column, Memotion label kind, MET label function
    (r"VLM overall\ $\to$ positive", "overall_pos", "pos", lambda m: m.category.isin(POS)),
    (r"VLM overall\ $\to$ negative", "overall_neg", "neg", lambda m: m.category.isin(NEG)),
    (r"VLM caption\ $\to$ negative", "caption_neg", "neg", lambda m: m.category.isin(NEG)),
    (r"VLM image\ $\to$ negative", "image_neg", "neg", lambda m: m.category.isin(NEG)),
    (r"VLM sarcastic $\to$ sarcastic", "sarcastic_yes", "sar", None),
]
if VL:
    for name, col, mk, metf in VROWS:
        r = {"row": name, "pred": "vlm_" + col, "vlm": True}
        for k, base, key in [("m1", m1test, "sample_id"), ("m2", m2, "sample_id")]:
            if k in VL:
                j = base.merge(VL[k][[key, col]], on=key)
                r[k] = auc_ci(lab(j, mk), j[col])
            else:
                r[k] = None
        if "met" in VL and metf:
            j = met[["file_name", "category", "offensiveness"]].merge(VL["met"][["file_name", col]], on="file_name")
            r["met"] = auc_ci(metf(j), j[col])
        else:
            r["met"] = None
        out.append(r)
write_json({"rows": out, "n": {"m1_train": int(len(m1)), "m2": int(len(m2)), "met": int(len(met))},
            "note": "Memotion-1 column uses the training split"},
           RESULTS / "p2_recogniser_table.json")


def cell(c):
    return "--" if c is None else f"{c['auc']:.2f} {{\\tiny[{c['ci'][0]:.2f}, {c['ci'][1]:.2f}]}}"


# The paper shows a subset (Table 5 is supporting evidence after the re-annotation); the JSON keeps every row.
PAPER = {"txt_pos", "txt_neg", "img_pos", "img_neg", "txt_irony", "mis",
         "vlm_overall_pos", "vlm_overall_neg", "vlm_sarcastic_yes"}
shown = [r for r in out if r["pred"] in PAPER and not (r["pred"] in ("txt_neg",) and "offensive" in r["row"])]
lines = []
for i, r in enumerate(shown):
    if i > 0 and (r["pred"] in ("txt_irony",) or (r.get("vlm") and not shown[i - 1].get("vlm"))):
        lines.append(r"\midrule")
    lines.append(f"{r['row']} & {cell(r['m1'])} & {cell(r['m2'])} & {cell(r['met'])} \\\\")
(ROOT / "paper" / "tables" / "recog_rows.tex").write_text("\n".join(lines), encoding="utf-8")
for r in out:
    print(f"{r['row'][:40]:40s}", *[("--" if r[k] is None else f"{r[k]['auc']:.3f} [{r[k]['ci'][0]:.3f},{r[k]['ci'][1]:.3f}]") for k in ("m1", "m2", "met")])
