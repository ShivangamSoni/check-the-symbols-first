"""Sanity checks, recogniser coverage, and full-data rule mining (train split only).
Writes rules/rules_F1.json, rules_F2.json, rules_F3.json, rules/inventory.csv, results/gate1.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from src.common import FEAT, RULES, RESULTS, CONFIG, LABELS, ALL_PREDS, load_samples, read_json, write_json
from src import rules as R

df = load_samples()
q = pd.read_csv(FEAT / "predicates.csv")
assert (q.sample_id.values == df.sample_id.values).all()
tr = (df.split == "train").values
Y = df[[f"y_{l}" for l in LABELS]].values.astype(int)
S = df.s.values

gate = {}
clip = pd.read_csv(FEAT / "clip_predicates.csv")
gate["image_ok_share"] = float(clip.img_ok.mean())
gate["caption_nonempty_share"] = float(1 - df.caption_empty.mean())
# sanity 1: text sentiment agrees with sentiment label (Memotion-1 train)
d = df[tr]; qq = q[tr]
pred_sent = np.select([qq.txt_neg > qq.txt_pos], [0], 2)
pred_sent = np.where((1 - qq.txt_pos - qq.txt_neg) > np.maximum(qq.txt_pos, qq.txt_neg), 1, pred_sent)
gate["txt_sentiment_vs_label_acc"] = float((pred_sent == d.s.values).mean())
gate["majority_sentiment_acc"] = float(d.s.value_counts(normalize=True).max())
rho = spearmanr(qq.txt_pos - qq.txt_neg, d.s.values)
gate["txt_valence_spearman_with_sentiment"] = [float(rho.statistic), float(rho.pvalue)]
# sanity 2: irony higher on sarcastic memes
a = qq.txt_irony[d.y_sar == 1]; b = qq.txt_irony[d.y_sar == 0]
gate["irony_mean_sarcastic"] = float(a.mean()); gate["irony_mean_not_sarcastic"] = float(b.mean())
gate["irony_mannwhitney_p_greater"] = float(mannwhitneyu(a, b, alternative="greater").pvalue)
# image valence vs sentiment
rho = spearmanr(qq.img_pos - qq.img_neg, d.s.values)
gate["img_valence_spearman_with_sentiment"] = [float(rho.statistic), float(rho.pvalue)]

# coverage of recognisers (all Memotion-1 memes)
m1 = (df.dataset == "m1").values
tcols = [c for c in ALL_PREDS if c.startswith("txt_")]
emo = ["txt_joy", "txt_anger", "txt_disgust", "txt_sadness", "txt_fear", "txt_surprise"]
gate["coverage"] = {
    "share_all_txt_below_0.5": float((q.loc[m1, tcols].max(1) < 0.5).mean()),
    "share_all_emotions_below_0.5": float((q.loc[m1, emo].max(1) < 0.5).mean()),
    "share_img_neutral_argmax": float((q.loc[m1, "img_neutral"] > q.loc[m1, ["img_pos", "img_neg"]].max(1)).mean()),
    "share_img_neutral_ge_0.5": float((q.loc[m1, "img_neutral"] >= 0.5).mean()),
    "share_mis_ge_0.5": float((q.loc[m1, "mis"] >= 0.5).mean()),
    "share_texty_ge_0.5": float((q.loc[m1, "img_texty"] >= 0.5).mean()),
    "share_pred_ge_0.5": {c: float((q.loc[m1, c] >= 0.5).mean()) for c in ALL_PREDS},
    "mean_pred": {c: float(q.loc[m1, c].mean()) for c in ALL_PREDS},
}

# ---------- mining ----------
qtr = q[tr].reset_index(drop=True); Ytr = Y[tr]; Str = S[tr]
f2, s2 = R.mine_F2(qtr, Ytr, seed=0)
gate["F2_stats"] = s2
if s2["after_cap"] < 5:   # planned fallback: lower AV to 0.05 once
    f2, s2 = R.mine_F2(qtr, Ytr, seed=0, min_av=0.05)
    gate["F2_stats_lowered_av"] = s2
# exploratory relaxed set (added after the strict filters kept no rule)
f2r, s2r = R.mine_F2(qtr, Ytr, seed=0, relaxed=True)
gate["F2r_stats"] = s2r
f1, s1 = R.mine_F1(Ytr, Str, seed=0)
gate["F1_stats"] = s1
if s1["after_cap"] < 3:
    f1b, s1b = R.mine_F1(Ytr, Str, seed=0, min_av=0.05)
    gate["F1_stats_lowered_av"] = s1b
    f1 = f1b
f3 = R.estimate_F3(read_json(CONFIG / "rules_F3.json")["rules"], qtr, Ytr)
for name, rs in [("F1", f1), ("F2", f2), ("F2r", f2r), ("F3", f3)]:
    for r in rs:
        r["reading"] = R.reading(r)
    write_json({"rules": rs}, RULES / f"rules_{name}.json")
inv = pd.DataFrame([{k: (" AND ".join(v) if k == "antecedent" else v) for k, v in r.items() if k != "consequent"}
                    | {"consequent": ("NOT " if r["consequent"]["negated"] else "") + r["consequent"]["label"]}
                    for r in f1 + f2 + f2r + f3])
inv.to_csv(RULES / "inventory.csv", index=False)
gate["n_rules"] = {"F1": len(f1), "F2": len(f2), "F2r": len(f2r), "F3": len(f3)}
gate["F3"] = [{k: r[k] for k in ["rule_id", "confidence", "base_rate", "added_value", "weight", "count", "soft_count"]} for r in f3]
write_json(gate, RESULTS / "gate1.json")
import json; print(json.dumps({k: v for k, v in gate.items() if k != "coverage"}, indent=1))
print(inv[["rule_id", "reading", "count", "confidence", "added_value", "stability", "weight"]].to_string())
