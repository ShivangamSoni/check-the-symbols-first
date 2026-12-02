"""Shared memes, final rule.

Matching:
  candidates  every MET-Meme English meme x every Memotion meme (Memotion 1 and 2, any split) with pHash Hamming <= 4
  text        lower case, punctuation removed, whitespace collapsed; rapidfuzz.fuzz.ratio >= 80 accepts
  one-to-many per MET-Meme meme keep the accepted candidate with the highest similarity, drop on a tie at the top;
              per Memotion meme likewise (one pair per Memotion meme)
  manual      50 random accepted pairs (seed 2041), 30 random MET-Meme memes rejected only by the text test (seed
              2042); ids in results/extension/pair_check_final/, checked with scripts/pair_check_build.py
Analyses on the verified pairs: kappa (sentiment, offensive) with 2x2 counts and exclusion counts; AUC of
recognisers and VLM against each label set with paired-bootstrap differences; strict rule mining per label set
(both predicate extractions); free A6 on annotated test memes.
Writes data/processed/shared_pairs_final.csv, results/extension/shared_final.json,
rules/extension/sharedF_*.json. Usage: python scripts/shared_images.py [sheets]
"""
import sys, json, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import imagehash
from rapidfuzz import fuzz
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from src.common import PROC, RESULTS, ROOT, FEAT, ALL_PREDS, write_json
from src.extdata import EXT
from ext03_audit import mine_grounded, candidate_av, grounded_antecedents

from src.common import RAW as DATA
B, THR = 1000, 80
OUT = RESULTS / "extension"; CK = OUT / "pair_check_final"; CK.mkdir(parents=True, exist_ok=True)
RD = ROOT / "rules" / "extension"


def norm(s):
    return " ".join(re.sub(r"[^\w\s]|_", " ", str(s).lower()).split())


M = pd.read_csv(PROC / "metmeme_samples.csv", keep_default_na=False)
S = pd.read_csv(PROC / "samples.csv", keep_default_na=False)
S = S[S.phash != ""].reset_index(drop=True)
Sb = np.array([imagehash.hex_to_hash(h).hash.flatten() for h in S.phash])
rows = []
for r in M.itertuples():
    if not r.phash:
        continue
    d = (Sb != imagehash.hex_to_hash(r.phash).hash.flatten()).sum(1)
    for j in np.where(d <= 4)[0]:
        rows.append({"sample_id": r.sample_id, "memotion_id": S.sample_id[j], "dist": int(d[j]),
                     "sim": fuzz.ratio(norm(r.caption), norm(S.caption[j]))})
C = pd.DataFrame(rows)
n_met_cand = C.sample_id.nunique()


def best_unique(df, key):
    """Keep the row with the highest sim per key; drop keys whose top sim is tied."""
    df = df.sort_values("sim", ascending=False)
    top = df.groupby(key).sim.transform("max")
    tied = df[df.sim == top].groupby(key).size()
    keep = df[df.sim == top].drop_duplicates(key)
    return keep[~keep[key].isin(tied[tied > 1].index)], int((tied > 1).sum())


acc = C[C.sim >= THR]
P1, ties_met = best_unique(acc, "sample_id")
P, ties_mem = best_unique(P1, "memotion_id")
best_sim = C.groupby("sample_id").sim.max()
rej_text = best_sim[best_sim < THR].index          # every candidate fails the text test
P = P.merge(M[["sample_id", "split", "caption", "image_path", "file_name"]].rename(columns={"split": "met_split"}), on="sample_id")
P = P.merge(S[["sample_id", "split", "caption", "image_path"]].rename(columns={"sample_id": "memotion_id", "split": "memotion_split",
            "caption": "mem_caption", "image_path": "mem_image"}), on="memotion_id")
P.to_csv(PROC / "shared_pairs_final.csv", index=False)
match = {"n_candidate_pairs": int(len(C)), "n_met_with_candidate": int(n_met_cand),
         "n_met_accepted_text": int(acc.sample_id.nunique()), "dropped_tie_met": ties_met, "dropped_tie_memotion": ties_mem,
         "n_verified": int(len(P)), "n_met_rejected_by_text_only": int(len(rej_text)),
         "memotion_split": P.memotion_split.value_counts().to_dict(), "met_split": P.met_split.value_counts().to_dict()}

# manual-check samples (fixed seeds); author's answers: scripts/pair_check_score.py
acc_s = P.sample(n=50, random_state=2041).reset_index(drop=True)
rj = C[C.sample_id.isin(rej_text)].sort_values("sim", ascending=False).drop_duplicates("sample_id")
rj = rj.merge(M[["sample_id", "caption", "image_path"]], on="sample_id").merge(
    S[["sample_id", "caption", "image_path"]].rename(columns={"sample_id": "memotion_id", "caption": "mem_caption", "image_path": "mem_image"}), on="memotion_id")
rej_s = rj.sample(n=30, random_state=2042).reset_index(drop=True)
for name, df in [("accepted_50", acc_s), ("rejected_30", rej_s)]:
    f = CK / f"{name}.csv"
    df[["sample_id", "memotion_id", "dist", "sim", "caption", "mem_caption"]].to_csv(f, index=False)

if len(sys.argv) > 1 and sys.argv[1] == "sheets":
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(); W, H = 250, 190
    for name, df in [("accepted", acc_s), ("rejected", rej_s)]:
        for s in range(len(df) // 10):
            sh = Image.new("RGB", (4 * W + 60, 5 * (H + 50)), "white"); d = ImageDraw.Draw(sh)
            for k in range(10):
                r = df.iloc[s * 10 + k]; x0 = (k % 2) * (2 * W + 40); y0 = (k // 2) * (H + 50)
                for c, pth in enumerate([DATA / r.image_path, DATA / str(r.mem_image).replace("\\", "/")]):
                    try:
                        im = Image.open(pth).convert("RGB"); im.thumbnail((W - 5, H - 15)); sh.paste(im, (x0 + c * W, y0 + 14))
                    except Exception as e:
                        d.text((x0 + c * W, y0 + 30), "missing", fill="red", font=font)
                d.text((x0, y0 + 1), f"#{s*10+k+1} d={r.dist} sim={r.sim:.0f}", fill="black", font=font)
                d.text((x0, y0 + H), "MET: " + str(r.caption)[:70], fill="blue", font=font)
                d.text((x0, y0 + H + 14), "MEM: " + str(r.mem_caption)[:70], fill="darkgreen", font=font)
            sh.save(CK / f"{name}_{s+1:02d}.png")

# ---------------- analyses ----------------
Mi = M.set_index("sample_id").loc[P.sample_id]; Si = S.set_index("sample_id").loc[P.memotion_id]
LAB = ["pos", "neg", "off"]
Y = {"MET-Meme": np.stack([Mi.y_pos.values, Mi.y_neg.values, Mi.y_off.values], 1).astype(int),
     "Memotion": np.stack([(Si.s.astype(int) == 2).values, (Si.s.astype(int) == 0).values, Si.y_off.values], 1).astype(int)}
rng = np.random.default_rng(23)


def kappa_ci(a, b):
    k = cohen_kappa_score(a, b); bs = []
    for _ in range(B):
        i = rng.integers(0, len(a), len(a)); bs.append(cohen_kappa_score(a[i], b[i]))
    return {"kappa": float(k), "ci": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))], "n": int(len(a))}


met_cls = np.where(Y["MET-Meme"][:, 0] == 1, "pos", np.where(Y["MET-Meme"][:, 1] == 1, "neg", "surprise"))
mem_cls = np.where(Y["Memotion"][:, 0] == 1, "pos", np.where(Y["Memotion"][:, 1] == 1, "neg", "neutral"))
both = (met_cls != "surprise") & (mem_cls != "neutral")
out = {"matching": match, "n_pairs": int(len(P)),
       "base_rates": {k: dict(zip(LAB, v.mean(0).round(4).tolist())) for k, v in Y.items()},
       "sentiment_kappa": kappa_ci((met_cls[both] == "pos").astype(int), (mem_cls[both] == "pos").astype(int)),
       "sentiment_exclusions": {"met_surprise": int((met_cls == "surprise").sum()), "memotion_neutral": int((mem_cls == "neutral").sum()),
                                "either": int((~both).sum())},
       "sentiment_2x2_met_rows": pd.crosstab(pd.Series(met_cls[both], name="MET"), pd.Series(mem_cls[both], name="Memotion")).to_dict("index"),
       "share_memotion_pos_given_met": {c: float((mem_cls[met_cls == c] == "pos").mean()) for c in ["pos", "neg"]},
       "offensive_kappa": kappa_ci(Y["MET-Meme"][:, 2], Y["Memotion"][:, 2])}
Qmet = pd.read_csv(EXT / "metmeme_predicates.csv").set_index("sample_id").loc[P.sample_id][ALL_PREDS].reset_index(drop=True)
Qmem = pd.read_csv(FEAT / "predicates.csv").set_index("sample_id").loc[P.memotion_id][ALL_PREDS].reset_index(drop=True)
V = pd.read_csv(RESULTS / "vlm" / "vlm_scores_met.csv").set_index("file_name").reindex(Mi.file_name.values).reset_index(drop=True)


def auc_pair(score, j):
    ok = ~np.isnan(score); s, a, b = score[ok], Y["MET-Meme"][ok, j], Y["Memotion"][ok, j]
    A1, A2 = roc_auc_score(a, s), roc_auc_score(b, s); d1, d2, dd = [], [], []
    for _ in range(B):
        i = rng.integers(0, len(s), len(s))
        if len(set(a[i])) == 2 and len(set(b[i])) == 2:
            x, y = roc_auc_score(a[i], s[i]), roc_auc_score(b[i], s[i]); d1.append(x); d2.append(y); dd.append(x - y)
    pc = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"auc_met": float(A1), "ci_met": pc(d1), "auc_memotion": float(A2), "ci_memotion": pc(d2),
            "diff": float(A1 - A2), "diff_ci": pc(dd), "n": int(ok.sum())}


SC = [("caption positive", Qmet.txt_pos.values, 0), ("image positive", Qmet.img_pos.values, 0),
      ("caption negative", Qmet.txt_neg.values, 1), ("image negative", Qmet.img_neg.values, 1),
      ("caption anger", Qmet.txt_anger.values, 2),
      ("VLM positive", V.overall_pos.values, 0), ("VLM negative", V.overall_neg.values, 1)]
out["auc"] = {n: auc_pair(s.astype(float), j) for n, s, j in SC}
out["rules"] = {}
for qn, Q in [("met_predicates", Qmet), ("memotion_predicates", Qmem)]:
    for ln, y in Y.items():
        rules, st, fb = mine_grounded(Q, y, LAB)
        av = candidate_av(grounded_antecedents(Q), y)
        json.dump({"rules": rules, "stats": st, "fallback_used": fb},
                  open(RD / f"sharedF_{'met' if ln == 'MET-Meme' else 'memotion'}_{qn[:3]}q.json", "w"), indent=1)
        out["rules"][f"{qn} / {ln} labels"] = {
            "kept": {l: int(sum(r["consequent"]["label"] == l for r in rules)) for l in LAB}, "total": len(rules),
            "fallback_used": fb, "largest_candidate_av": dict(zip(LAB, np.round(av, 4).tolist()))}

# free A6: annotated Memotion test memes among the verified pairs
items = pd.read_csv(ROOT / "annotation" / "p1_items.csv")
ann = items[items.set.isin(["main", "topup"]) & items.sample_id.isin(P.memotion_id)]
out["free_a6"] = {"n_annotated_items_in_pairs": int(len(ann)),
                  "note": "no analysis if n < 30" if len(ann) < 30 else "see a6 section"}
write_json(out, OUT / "shared_final.json")
print(json.dumps(match, indent=1))
print({k: out[k] for k in ["base_rates", "sentiment_kappa", "sentiment_exclusions", "sentiment_2x2_met_rows",
                           "share_memotion_pos_given_met", "offensive_kappa", "free_a6"]})
for k, v in out["auc"].items():
    print(f"{k:18s} MET {v['auc_met']:.3f} Memotion {v['auc_memotion']:.3f} diff {v['diff']:+.3f} {np.round(v['diff_ci'], 3)}")
for k, v in out["rules"].items():
    print(k, v["kept"], v["fallback_used"], v["largest_candidate_av"])
