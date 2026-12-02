"""Table 6 (P1 re-annotation) for the paper, from results/p1/p1_results.json and
results/p1/p1_label_kappa.json (sarcasm/humour kappa check). Three blocks: kappa, recogniser AUC, VLM AUC.
Writes paper/tables/p1_rows.tex.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, RESULTS

R = json.loads((RESULTS / "p1" / "p1_results.json").read_text(encoding="utf-8"))
K = json.loads((RESULTS / "p1" / "p1_label_kappa.json").read_text(encoding="utf-8"))
ca = R["checks_agreed"]


def kc(k, ci):
    return f"{k:.2f} {{\\tiny[{ci[0]:.2f}, {ci[1]:.2f}]}}"


def dc(d, ci):
    return f"{d:+.2f} {{\\tiny[{ci[0]:+.2f}, {ci[1]:+.2f}]}}"


L = [r"\multicolumn{4}{@{}l}{\emph{Agreement (Cohen's $\kappa$; weighted for overall feeling)}} \\",
     r" & Overall & Sarcastic & Funny \\", r"\cmidrule(lr){2-4}"]
ov = R["A1_reliability"]["A1|A2"]["overall_sent"]; km = R["kappa_vs_memotion_overall"]
rel = R["A1_reliability"]["A1|A2"]   # annotator agreement
L.append(f"Ann. 1 vs 2 & {kc(ov[0], ov[1])} & {kc(rel['sarcastic'][0], rel['sarcastic'][1])} & "
         f"{kc(rel['funny'][0], rel['funny'][1])} \\\\")
for n in ("A1", "A2"):
    L.append(f"Ann. {n[1]} vs Memotion & {kc(km[n][0], km[n][1])} & "
             f"{kc(K['sarcastic'][n + '|Memotion']['kappa'], K['sarcastic'][n + '|Memotion']['ci'])} & "
             f"{kc(K['funny'][n + '|Memotion']['kappa'], K['funny'][n + '|Memotion']['ci'])} \\\\")
L += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{Recognisers (AUC against each label source)}} \\",
      r" & Annotators & Memotion & Difference \\", r"\cmidrule(lr){2-4}"]
for key, name in [("A3_txt_pos", r"Caption pos.\ $\to$ positive"), ("A3_txt_neg", r"Caption neg.\ $\to$ negative"),
                  ("A4_img_pos", r"Image pos.\ $\to$ positive"), ("A4_img_neg", r"Image neg.\ $\to$ negative"),
                  ("A5_irony", r"Irony $\to$ sarcastic$^a$")]:
    c = ca[key]
    L.append(f"{name} & {c['auc_fresh']:.2f} & {c['auc_memotion']:.2f} & {dc(c['diff'], c['ci'])} \\\\")
L += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{Vision-language model (AUC against each label source)}} \\"]
for key, name in [("vlm_overall_pos", r"VLM overall $\to$ positive"), ("vlm_overall_neg", r"VLM overall $\to$ negative"),
                  ("vlm_caption_neg", r"VLM caption $\to$ negative"), ("vlm_image_neg", r"VLM image $\to$ negative"),
                  ("vlm_sarcastic_yes", r"VLM sarcasm $\to$ sarcastic")]:
    c = ca[key]
    L.append(f"{name} & {c['auc_fresh']:.2f} & {c['auc_memotion']:.2f} & {dc(c['diff'], c['ci'])} \\\\")
(ROOT / "paper" / "tables" / "p1_rows.tex").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
