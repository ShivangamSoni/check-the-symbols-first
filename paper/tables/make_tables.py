"""Tables 1 and 2 of the paper, built from the result files (never typed by hand).

Table 1 (main_rows.tex): test results per model. Sources: results/test_results.json (five seeds),
results/chance_baseline.json (prior-matched random baseline, 1,000 draws). Bold marks the best value per column
among the networks (highest, except ECE: lowest).
Table 2 (hyp_rows.tex): hypothesis comparisons for the strict and the relaxed rule sets. Source: test_results.json.
Run from anywhere: python paper/tables/make_tables.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES, TAB = ROOT / "results", Path(__file__).resolve().parent
T = json.loads((RES / "test_results.json").read_text(encoding="utf-8"))
C = json.loads((RES / "chance_baseline.json").read_text(encoding="utf-8"))
H = T["hypotheses"]
LAB = ["hum", "sar", "off", "mot"]

# ---------- Table 1 ----------
NETS = [("E1", "Text only"), ("E2", "Image only"), ("E3", "Fusion"), None,
        ("E4", "+ label-dependency layer"), ("E5", "+ predicates as input"), ("E6", "+ label--label rules"), None,
        ("E7", "+ grounded rules, strict$^a$"), ("E7r", "+ grounded rules, relaxed"),
        ("E8r", "+ predicates as input + relaxed rules"), ("E9r", "+ label-dep.\\ layer + relaxed rules")]
OTHER = [("R1r", "Rule-only model, relaxed rules"), ("R1", "Rule-only model, strict$^b$")]


def vals(e):
    g = T["main"][e]; m = g["mean"]
    return {"mf": m["macro_f1"] * 100, "sd": (g["std"].get("macro_f1") or 0.0) * 100,
            **{l: m[f"f1_{l}"] * 100 for l in LAB}, "pr": m["pr_auc"] * 100, "ece": m["ece"] * 100,
            "m2": g["transfer_m2"]["macro_f1"] * 100}


V = {e: vals(e) for r in NETS + OTHER if r for e in [r[0]]}
net_ids = [r[0] for r in NETS if r]
best = {k: (min if k == "ece" else max)(round(V[e][k], 1 if k in LAB + ["pr", "ece"] else 2) for e in net_ids)
        for k in ["mf"] + LAB + ["pr", "ece", "m2"]}


def fmt(e, k, d):
    v = round(V[e][k], d); s = f"{v:.{d}f}"
    return f"\\textbf{{{s}}}" if e in net_ids and v == best[k] else s


lines = []
for r in NETS + [None] + OTHER:
    if r is None:
        lines.append(r"\midrule"); continue
    e, name = r
    mf = fmt(e, "mf", 2) + (f"$\\pm${V[e]['sd']:.2f}" if V[e]["sd"] > 1e-9 else "")
    cells = [name, mf] + [fmt(e, l, 1) for l in LAB] + [fmt(e, "pr", 1), fmt(e, "ece", 1), fmt(e, "m2", 2)]
    lines.append(" & ".join(cells) + r" \\")
lines.append(r"\midrule")
ct, c2 = C["sets"]["m1_test"]["train_prior"], C["sets"]["m2_transfer"]["train_prior"]
lines.append("Prior-matched random baseline$^c$ & " + f"{ct['macro_f1_mean']:.2f}$\\pm${ct['macro_f1_sd']:.2f} & "
             + " & ".join(f"{ct['per_label_mean'][l]:.1f}" for l in LAB) + f" & & & {c2['macro_f1_mean']:.2f} \\\\")
lines.append(f"All memes positive & {H['reference_all_positive_macro_f1']*100:.2f} & \\multicolumn{{4}}{{c}}{{}} & & & "
             f"{T['transfer']['all_positive_macro_f1']*100:.2f} \\\\")
(TAB / "main_rows.tex").write_text("\n".join(lines), encoding="utf-8")

# Table 1, one-column version: macro-F1, PR-AUC, ECE, Memotion 2; per-label F1 and the
# all-positive reference stay in main_rows.tex and the repository.
SHORT = {"+ predicates as input + relaxed rules": "+ pred.\\ as input + relaxed rules",
         "Rule-only model, relaxed rules": "Rule-only, relaxed", "Rule-only model, strict$^b$": "Rule-only, strict$^b$"}
lines = []
for r in NETS + [None] + OTHER:
    if r is None:
        lines.append(r"\midrule"); continue
    e, name = r
    mf = fmt(e, "mf", 2) + (f"$\\pm${V[e]['sd']:.2f}" if V[e]["sd"] > 1e-9 else "")
    lines.append(" & ".join([SHORT.get(name, name), mf, fmt(e, "pr", 1), fmt(e, "ece", 1), fmt(e, "m2", 2)]) + r" \\")
lines.append(r"\midrule")
lines.append("Random baseline$^c$ & " + f"{ct['macro_f1_mean']:.2f}$\\pm${ct['macro_f1_sd']:.2f} & & & {c2['macro_f1_mean']:.2f} \\\\")
(TAB / "main_rows_compact.tex").write_text("\n".join(lines), encoding="utf-8")


# ---------- Table 2 ----------
def c(cmp, d=2):
    return f"{cmp['diff']*100:+.{d}f} [{cmp['ci'][0]*100:+.{d}f}, {cmp['ci'][1]*100:+.{d}f}]"


P7, Pr = H["strict_E7"], H["relaxed_E7r"]          # strict filters, relaxed filters
SAME = "= fusion"
sl = lambda h: f"{h['slope_per_doubling']*100:+.2f} [{h['slope_ci'][0]*100:+.2f}, {h['slope_ci'][1]*100:+.2f}]"
h5 = H["H5a"]
same = lambda s: SAME if s == "+0.00 [+0.00, +0.00]" else s
rows = [
    ("H1", "Fusion $>$ text only", c(H["H1"]["comparisons"][0]), "", H["H1"]["verdict"]),
    ("", "Fusion $>$ image only", c(H["H1"]["comparisons"][1]), "", ""),
    ("H2", "Rules $>$ label-dependency layer", same(c(P7["H2"]["comparisons"][0])), c(Pr["H2"]["comparisons"][0]),
     f"{P7['H2']['verdict']} / {Pr['H2']['verdict']}"),
    ("", "Rules $>$ label--label rules", same(c(P7["H2"]["comparisons"][1])), c(Pr["H2"]["comparisons"][1]), ""),
    ("H3", "Rules $>$ predicates as input", same(c(P7["H3"]["comparisons"][0])), c(Pr["H3"]["comparisons"][0]),
     f"{P7['H3']['verdict']} / {Pr['H3']['verdict']}"),
    ("H4", "Gain over fusion grows as data shrinks$^d$", sl(P7["H4"]), sl(Pr["H4"]),
     f"not testable$^d$ / {Pr['H4']['verdict']}"),   # strict model: no grounded rule at any size
    ("H5", r"$P(\text{sarc.}\mid\qmis\ge0.5)$ $<$ base rate $+10$ points",
     f"{h5['p_sar_given_mis']*100:.1f} [{h5['wilson_ci'][0]*100:.1f}, {h5['wilson_ci'][1]*100:.1f}] vs.\\ {h5['base_rate']*100:.1f}",
     f"$n={h5['table_test']['mis1_sar1'] + h5['table_test']['mis1_sar0']}$ memes", h5["verdict"]),
    ("", "Gain larger where unimodal networks disagree$^e$", same(c(P7["H5b"]["model"]["gain_dis_minus_gain_agree"])),
     c(Pr["H5b"]["model"]["gain_dis_minus_gain_agree"]),
     f"{P7['H5b']['model']['verdict']} / {Pr['H5b']['model']['verdict']}"),
    ("", "Gain larger where $\\qmis\\ge0.5$$^e$", same(c(P7["H5b"]["affect"]["gain_dis_minus_gain_agree"])),
     c(Pr["H5b"]["affect"]["gain_dis_minus_gain_agree"]), ""),
    ("H6", "Rule-only share of fusion macro-F1", f"{H['H6_R1']['ratio_seedmean']*100:.1f}\\%",
     f"{H['H6_R1r']['ratio_seedmean']*100:.1f}\\%", "descriptive"),
]
(TAB / "hyp_rows.tex").write_text("\n".join(f"{a} & {b} & {x} & {y} & {v} \\\\" for a, b, x, y, v in rows), encoding="utf-8")

# Table 2, compact: H1 rows merged, short verdicts (yes / no / open / descr.).
VS = lambda v: (v.replace("not testable", "n.t.").replace("not supported", "no").replace("inconclusive", "open").replace("supported", "yes")
                .replace("descriptive", "descr."))
cr = [("H1", r"Fusion $>$ text only; $>$ image only",
       r"\multicolumn{2}{c}{" + c(H["H1"]["comparisons"][0]) + "; " + c(H["H1"]["comparisons"][1]) + "}", None, VS(H["H1"]["verdict"]))]
cr += [(a, b, x, y, VS(v)) for a, b, x, y, v in rows[2:]]
(TAB / "hyp_rows_compact.tex").write_text("\n".join(f"{a} & {b} & {x} & {v} \\\\" if y is None else f"{a} & {b} & {x} & {y} & {v} \\\\"
                                                    for a, b, x, y, v in cr), encoding="utf-8")
print((TAB / "main_rows.tex").read_text(encoding="utf-8")); print(); print((TAB / "hyp_rows.tex").read_text(encoding="utf-8"))
