"""Generate LaTeX tables and figures for the paper from results/*.json and rules/*.json (never typed by hand)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.common import RESULTS, RULES, ROOT, read_json

PAPER = ROOT / "paper"; TAB = PAPER / "tables"; FIG = PAPER / "figures"
TAB.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
T = read_json(RESULTS / "test_results.json")
H = T["hypotheses"]
X = lambda v: f"{v*100:.1f}"


def c(cmp, d=2):
    return f"{cmp['diff']*100:+.{d}f} [{cmp['ci'][0]*100:+.{d}f}, {cmp['ci'][1]*100:+.{d}f}]"


# ---------- main table ----------
ROWS = [("E1", "Text only"), ("E2", "Image only"), ("E3", "Fusion"), None,
        ("E4", "+ label-dependency layer"), ("E5", "+ predicates as input"), ("E6", "+ label--label rules"), None,
        ("E7", "+ grounded rules, strict filters$^a$"), ("E7r", "+ grounded rules, relaxed filters"),
        ("E8r", "+ predicates as input + expl.\\ rules"), ("E9r", "+ label-dep.\\ layer + expl.\\ rules"), None,
        ("R1r", "Rule-only noisy-OR, relaxed rules"), ("R1", "Rule-only noisy-OR, strict rules$^b$")]
lines = []
for r in ROWS:
    if r is None:
        lines.append(r"\midrule"); continue
    e, name = r
    g = T["main"][e]; m, s = g["mean"], g["std"]
    sd = s.get("macro_f1") or 0.0
    mf = f"{m['macro_f1']*100:.2f}" + (f"$\\pm${sd*100:.2f}" if sd > 1e-9 else "")
    cells = [name, mf] + [X(m[f"f1_{l}"]) for l in ["hum", "sar", "off", "mot"]] + \
            [X(m["pr_auc"]), X(m["ece"]), f"{g['transfer_m2']['macro_f1']*100:.2f}"]
    lines.append(" & ".join(cells) + r" \\")
lines.append(r"\midrule")
lines.append(f"All memes positive & {H['reference_all_positive_macro_f1']*100:.2f} & \\multicolumn{{5}}{{c}}{{}} & & {T['transfer']['all_positive_macro_f1']*100:.2f} \\\\")
(TAB / "main_rows.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------- hypothesis table ----------
P7, Pr = H["strict_E7"], H["relaxed_E7r"]
rows = [
    ("H1", "Fusion $>$ text only", c(H["H1"]["comparisons"][0]), "", H["H1"]["verdict"]),
    ("", "Fusion $>$ image only", c(H["H1"]["comparisons"][1]), "", ""),
    ("H2", "Rules $>$ label-dependency layer", c(P7["H2"]["comparisons"][0]), c(Pr["H2"]["comparisons"][0]), ""),
    ("", "Rules $>$ label--label rules", c(P7["H2"]["comparisons"][1]), c(Pr["H2"]["comparisons"][1]), ""),
    ("H3", "Rules $>$ predicates as input", c(P7["H3"]["comparisons"][0]), c(Pr["H3"]["comparisons"][0]), ""),
    ("H4", "Gain over fusion grows as data shrinks$^c$",
     f"{P7['H4']['slope_per_doubling']*100:+.2f} [{P7['H4']['slope_ci'][0]*100:+.2f}, {P7['H4']['slope_ci'][1]*100:+.2f}]",
     f"{Pr['H4']['slope_per_doubling']*100:+.2f} [{Pr['H4']['slope_ci'][0]*100:+.2f}, {Pr['H4']['slope_ci'][1]*100:+.2f}]", ""),
    ("H5", "Gain larger where unimodal nets disagree$^d$", c(P7["H5b"]["model"]["gain_dis_minus_gain_agree"]),
     c(Pr["H5b"]["model"]["gain_dis_minus_gain_agree"]), ""),
    ("", "Gain larger where $\\qmis\\ge0.5$$^d$", c(P7["H5b"]["affect"]["gain_dis_minus_gain_agree"]),
     c(Pr["H5b"]["affect"]["gain_dis_minus_gain_agree"]), ""),
]
VERD = {"H1": H["H1"]["verdict"],
        "H2": f"{P7['H2']['verdict']} / {Pr['H2']['verdict']}", "H3": f"{P7['H3']['verdict']} / {Pr['H3']['verdict']}",
        "H4": f"{P7['H4']['verdict']}$^c$ / {Pr['H4']['verdict']}",
        "H5": f"{P7['H5b']['model']['verdict']} / {Pr['H5b']['model']['verdict']}"}
SAME = "= fusion"
rows = [(h, t, (SAME if a == "+0.00 [+0.00, +0.00]" else a), b, v) for h, t, a, b, v in rows]
h5 = H["H5a"]
rows.insert(6, ("H5", r"$P(\text{sarc.}\mid\qmis\ge0.5)$ $<$ base rate $+10$ pts",
                f"{h5['p_sar_given_mis']*100:.1f} [{h5['wilson_ci'][0]*100:.1f}, {h5['wilson_ci'][1]*100:.1f}] vs.\ {h5['base_rate']*100:.1f}",
                f"$n={h5['table_test']['mis1_sar1'] + h5['table_test']['mis1_sar0']}$ memes", ""))
rows[7] = ("", ) + rows[7][1:]
rows.append(("H6", "Rule-only share of fusion macro-F1", f"{H['H6_R1']['ratio_seedmean']*100:.1f}\%",
             f"{H['H6_R1r']['ratio_seedmean']*100:.1f}\%", ""))
VCOL = {0: VERD["H1"], 2: VERD["H2"], 4: VERD["H3"], 5: VERD["H4"], 6: H["H5a"]["verdict"],
        7: VERD["H5"], 9: "descriptive"}
lines = []
for i, (h, txt, a, b, _) in enumerate(rows):
    lines.append(f"{h} & {txt} & {a} & {b} & {VCOL.get(i, '')} \\\\")
(TAB / "hyp_rows.tex").write_text("\n".join(lines), encoding="utf-8")
pd.Series(VERD).to_json(TAB / "verdicts.json")

# ---------- rule inventory (exploratory F2r + F3) ----------
inv = pd.read_csv(RULES / "inventory.csv")
plaus = read_json(RULES / "plausibility.json")
PN = {"txt_irony": "irony", "txt_pos": "txt-pos", "txt_neg": "txt-neg", "txt_joy": "joy", "txt_anger": "anger",
      "txt_disgust": "disgust", "txt_sadness": "sadness", "txt_fear": "fear", "txt_surprise": "surprise",
      "img_pos": "img-pos", "img_neg": "img-neg", "img_texty": "img-texty", "img_neutral": "img-neutral", "mis": "mismatch"}
LN = {"hum": "humour", "sar": "sarcastic", "off": "offensive", "mot": "motivational"}
lines = []
# page budget: the 10 exploratory rules with the largest added value, then the 3 mismatch rules;
# the full list is in rules/inventory.csv in the repository
top = inv[inv.family == "F2r"].nlargest(10, "added_value").sort_values("rule_id", key=lambda s: s.str[1:].astype(int))
for _, r in pd.concat([top, inv[inv.family == "F3"]]).iterrows():
    ant = r" $\wedge$ ".join(r"\pred{" + PN[a] + "}" for a in r.antecedent.split(" AND "))
    neg = r.consequent.startswith("NOT ")
    cons = (r"$\neg$" if neg else "") + LN[r.consequent.replace("NOT ", "")]
    flag = "" if plaus.get(r.rule_id, {"plausible": True})["plausible"] else r"$^\dagger$"
    p = "--" if pd.isna(r.get("p_bh", np.nan)) else f"{r.p_bh:.3f}"
    lines.append(f"{r.rule_id}{flag} & {ant} & {cons} & {int(r['count'])} & {r.confidence:.2f} & {r.added_value:+.3f} & {p} & {r.weight:.2f} \\\\")
    if r.rule_id == top.rule_id.iloc[-1]:
        lines.append(r"\midrule")
(TAB / "rules_rows.tex").write_text("\n".join(lines), encoding="utf-8")
f1 = inv[inv.family == "F1"].sort_values("added_value", ascending=False)
FN = lambda a: {"lab": "", "not": r"$\neg$", "sent": "sentiment "}[a.split(":")[0]] + \
    (LN.get(a.split(":")[1], {"neg": "negative", "neu": "neutral", "pos": "positive"}.get(a.split(":")[1], a)))
lines = [f"{FN(r.antecedent)} $\\to$ " + ((r"$\neg$" + LN[r.consequent[4:]]) if r.consequent.startswith("NOT ") else LN[r.consequent])
         + f" & {r.confidence:.2f} & {r.added_value:+.3f}" for _, r in f1.head(5).iterrows()]
(TAB / "rulesF1_top.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------- recogniser contrast ----------
# Replaced by scripts/p2_recogniser_table.py (Memotion 2 column and bootstrap CIs),
# which now writes paper/tables/recog_rows.tex.

# ---------- learning curve figure ----------
LC = T["learning_curve"]
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(3.4, 2.4))
style = {"E3": ("Fusion", "#444444", "o", "-"), "E4": ("+ label-dep. layer", "#8c6bb1", "s", "--"),
         "E5": ("+ predicates as input", "#1b9e77", "^", "--"), "E7r": ("+ grounded rules (expl.)", "#d95f02", "D", "-"),
         "R1r": ("Rule-only (expl.)", "#377eb8", "v", ":")}
fr = ["0.1", "0.25", "0.5", "1.0"]
n = [LC["E3"][f]["n_train"] for f in fr]
for e, (lab, col, mk, ls) in style.items():
    m = np.array([LC[e][f]["mean"] for f in fr]) * 100
    s = np.array([LC[e][f]["std"] or 0 for f in fr]) * 100
    ax.plot(n, m, marker=mk, color=col, ls=ls, lw=1.1, ms=3.2, label=lab)
    ax.fill_between(n, m - s, m + s, color=col, alpha=0.13, lw=0)
ax.axhline(H["reference_all_positive_macro_f1"] * 100, color="#999999", lw=0.8, ls="-.")
ax.text(n[0], H["reference_all_positive_macro_f1"] * 100 + 0.3, "all positive", fontsize=6, color="#777777")
ax.set_xscale("log"); ax.set_xticks(n); ax.set_xticklabels([f"{v:,}" for v in n]); ax.minorticks_off()
ax.set_xlabel("training memes (log scale)"); ax.set_ylabel("test macro-F1 (%)")
ax.set_ylim(36, 55)
ax.grid(alpha=0.3, lw=0.5); ax.legend(fontsize=6, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "learning_curve.pdf"); fig.savefig(FIG / "learning_curve.png", dpi=200)
print("tables and figures written")
