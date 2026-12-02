"""Tables for the multi-dataset extension, built from the result files (never typed by hand).

audit_rows.tex (Table: audit): results/extension/audit.csv. Rows: the labels that have a recogniser pair.
metmeme_rows.tex (Table: MET-Meme grid): results/extension/train_metmeme.json.
Run: python paper/tables/make_ext_tables.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TAB = Path(__file__).resolve().parent
A = pd.read_csv(ROOT / "results" / "extension" / "audit.csv")
KEEP = {"sentiment positive": "Positive", "sentiment negative": "Negative", "sarcasm": "Sarcastic",
        "offensive": "Offensive", "positive": "Positive", "negative": "Negative", "hateful": "Hateful",
        "sarcastic": "Sarcastic"}
ORDER = ["Positive", "Negative", "Sarcastic", "Offensive", "Hateful"]
PRED = {"txt_pos": "cap.\\ pos.", "img_pos": "img.\\ pos.", "txt_neg": "cap.\\ neg.", "img_neg": "img.\\ neg.",
        "txt_irony": "irony", "mis": "mismatch", "txt_anger": "anger", "txt_disgust": "disgust"}
VL = {"overall_pos": "overall", "overall_neg": "overall", "caption_pos": "caption", "caption_neg": "caption",
      "image_pos": "image", "image_neg": "image", "sarcastic_yes": "sarcasm"}


def ci(a, lo, hi):
    return "--" if pd.isna(a) else f"{a:.2f} {{\\tiny[{lo:.2f}, {hi:.2f}]}}"


lines, prev = [], None
A = A[A.label.isin(KEEP)].copy()
A["L"] = A.label.map(KEEP); A["o"] = A.L.map({k: i for i, k in enumerate(ORDER)})
for ds in ["Memotion 1", "MET-Meme", "Hateful Memes", "MMSD2.0"]:   # Memotion 2 rows cut for space (caption summary)
    sub = A[A.dataset == ds].sort_values("o")
    if sub.empty:
        continue
    if prev is not None:
        lines.append(r"\midrule")
    for k, r in enumerate(sub.itertuples()):
        name = f"{ds} ({int(r.n):,})" if k == 0 else ""
        av_ll = "--" if pd.isna(r.largest_av_label_label) else f"{r.largest_av_label_label:.2f}"
        lines.append(" & ".join([name, r.L, f"{r.base_rate:.2f}",
                                 ci(r.auc, r.auc_lo, r.auc_hi) + f" {{\\tiny {PRED.get(r.best_recogniser, '')}}}",
                                 ci(r.vlm_auc, r.vlm_lo, r.vlm_hi), str(int(r.grounded_rules_kept)),
                                 f"{r.largest_av_grounded:.2f}", av_ll]) + r" \\")
    prev = ds
(TAB / "audit_rows.tex").write_text("\n".join(lines), encoding="utf-8")

T = json.loads((ROOT / "results" / "extension" / "train_metmeme.json").read_text(encoding="utf-8"))
G = T["groups"]
NAMES = [("E3", "Fusion"), ("E4", "+ label-dependency layer"), ("E5", "+ predicates as input"),
         ("E6", "+ label--label rules"), ("E7", "+ grounded rules"), ("R1", "Rule-only model")]
nets = ["E3", "E4", "E5", "E6", "E7"]
best = {k: max(round(G[e]["mean"][k] * 100, 1 if k != "macro_f1" else 2) for e in nets) for k in ["macro_f1", "f1_pos", "f1_neg", "f1_off", "pr_auc"]}
best["ece"] = min(round(G[e]["mean"]["ece"] * 100, 1) for e in nets)
rows = []
for e, n in NAMES:
    m, s = G[e]["mean"], G[e]["std"]
    def f(k, d=1):
        v = round(m[k] * 100, d); t = f"{v:.{d}f}"
        return f"\\textbf{{{t}}}" if e in nets and v == best[k] else t
    mf = f("macro_f1", 2) + (f"$\\pm${s['macro_f1'] * 100:.2f}" if s else "")
    rows.append(" & ".join([n, mf, f("f1_pos"), f("f1_neg"), f("f1_off"), f("pr_auc"), f("ece")]) + r" \\")
    if e == "E7":
        rows.append(r"\midrule")
ch = T["chance"]
rows.append(f"Random baseline & {ch['mean'] * 100:.2f}$\\pm${ch['sd'] * 100:.2f} & & & & & \\\\")
(TAB / "metmeme_rows.tex").write_text("\n".join(rows), encoding="utf-8")
print((TAB / "audit_rows.tex").read_text(encoding="utf-8")); print((TAB / "metmeme_rows.tex").read_text(encoding="utf-8"))

# shared_rows.tex (Table: shared memes): results/extension/shared_final.json (scripts/shared_images.py).
# Columns: Memotion labels, MET-Meme labels,
# difference MET-Meme minus Memotion.
Sh = json.loads((ROOT / "results" / "extension" / "shared_final.json").read_text(encoding="utf-8"))
r2 = lambda v: f"{v:.2f}".replace("-", "$-$")
cr = lambda c: "{\\tiny[" + r2(c[0]) + ", " + r2(c[1]) + "]}"
sg = lambda v: ("$+$" if v >= 0 else "$-$") + f"{abs(v):.2f}"
rows = [r"\multicolumn{4}{@{}l}{\emph{Agreement of the two label sets (Cohen's $\kappa$)}} \\"]
for k, n in [("sentiment_kappa", "Sentiment"), ("offensive_kappa", "Offensive")]:
    v = Sh[k]
    rows.append(f"{n} ($n$={v['n']:,})" + r" & \multicolumn{3}{c}{" + r2(v["kappa"]) + " " + cr(v["ci"]) + r"} \\")
rows += [r"\midrule", r"AUC of the same score & Memotion & MET-Meme & Difference \\", r"\midrule"]
for k, n in [("caption positive", r"Caption pos.\ $\to$ pos."), ("image positive", r"Image pos.\ $\to$ pos."),
             ("caption negative", r"Caption neg.\ $\to$ neg."), ("image negative", r"Image neg.\ $\to$ neg."),
             ("VLM positive", r"VLM pos.\ $\to$ pos."), ("VLM negative", r"VLM neg.\ $\to$ neg.")]:
    v = Sh["auc"][k]
    rows.append(f"{n} & {v['auc_memotion']:.2f} & {v['auc_met']:.2f} & {sg(v['diff'])} {cr(v['diff_ci'])}" + r" \\")
rows += [r"\midrule", r"Strict rules (pos./neg./off.) & Memotion & MET-Meme & \\", r"\midrule"]
for k, n in [("met_predicates", "MET-Meme predicates"), ("memotion_predicates", "Memotion predicates")]:
    a, b = Sh["rules"][f"{k} / MET-Meme labels"]["kept"], Sh["rules"][f"{k} / Memotion labels"]["kept"]
    rows.append(f"{n} & {b['pos']}/{b['neg']}/{b['off']} & {a['pos']}/{a['neg']}/{a['off']} &" + r" \\")
(TAB / "shared_rows.tex").write_text("\n".join(rows), encoding="utf-8")

# cost_rows.tex (Table: what readability costs): Memotion from results/test_results.json (relaxed rules, R1r) and
# results/chance_baseline.json; MET-Meme and MMSD2.0 (strict rules) from results/extension/train_*.json.
# Difference: pooled rule-only minus pooled fusion, paired bootstrap. Kept: (rule-only - chance) / (fusion - chance).
TR = json.loads((ROOT / "results" / "test_results.json").read_text(encoding="utf-8"))
CB = json.loads((ROOT / "results" / "chance_baseline.json").read_text(encoding="utf-8"))
# +Rules: Memotion E7r (relaxed), others E7 (strict), seed means. Traced: mean over labels of the share of test
# decisions with a non-empty trace (results/extension/trace_share.json, scripts/ext09_trace_share.py).
TS = json.loads((ROOT / "results" / "extension" / "trace_share.json").read_text(encoding="utf-8"))
tr_mean = lambda d: np.mean(list(d.values())) * 100
cost = [(r"Memotion~1$^a$", CB["sets"]["m1_test"]["train_prior"]["macro_f1_mean"], TR["main"]["E3"]["mean"]["macro_f1"] * 100,
         TR["main"]["E7r"]["mean"]["macro_f1"] * 100, TR["main"]["R1r"]["mean"]["macro_f1"] * 100,
         TR["hypotheses"]["H6_R1r"]["vs_E3"], tr_mean(TS["memotion1"]))]
for f, n, k in [("train_metmeme", "MET-Meme", "metmeme"), ("train_mmsd", "MMSD2.0", "mmsd")]:
    T = json.loads((ROOT / "results" / "extension" / f"{f}.json").read_text(encoding="utf-8"))
    cost.append((n, T["chance"]["mean"] * 100, T["groups"]["E3"]["mean"]["macro_f1"] * 100, T["groups"]["E7"]["mean"]["macro_f1"] * 100,
                 T["groups"]["R1"]["mean"]["macro_f1"] * 100, T["comparisons"]["R1_vs_E3"], tr_mean(TS[k]["share_nonempty_trace"])))
rows = []
for n, ch, e3, e7, r1, c, tr in cost:
    rows.append(f"{n} & {ch:.2f} & {e3:.2f} & {e7:.2f} & {r1:.2f} & {sg(c['diff'] * 100)} "
                + cr([c["ci"][0] * 100, c["ci"][1] * 100]) + f" & {tr:.0f}" + r"\% \\")
(TAB / "cost_rows.tex").write_text("\n".join(rows), encoding="utf-8")
print((TAB / "shared_rows.tex").read_text(encoding="utf-8")); print((TAB / "cost_rows.tex").read_text(encoding="utf-8"))
