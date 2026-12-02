"""Single look at the Memotion-1 test split (and Memotion-2 transfer).

Per-seed metrics (mean +- std over 5 seeds, each seed with its own validation thresholds) and pooled
metrics (seed-averaged probabilities, thresholds re-tuned on the seed-averaged validation probabilities).
Paired bootstrap (1,000 resamples of test memes) on pooled predictions for every hypothesis comparison.
Hypotheses H2-H5b are evaluated for the grounded model with strict filters (E7) and with relaxed filters (E7r).
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy.stats import pointbiserialr
from src.common import RESULTS, RULES, CONFIG, LABELS, read_json, write_json
from src.train import Data, load_runs, PRED_DIR, violation_rate
from src.metrics import tune_thresholds, all_metrics, per_label_f1
from src import rules as R

B = 1000
rng = np.random.default_rng(12345)
D = Data.get()
va, te, m2 = D.idx["val"], D.idx["test"], D.idx["m2"]
Yv, Yt, Ym = D.Y[va], D.Y[te], D.Y[m2]
SEL = read_json(CONFIG / "selected.json")
runs = load_runs()
eval_rules = [r for f in ("F2", "F2r", "F3") for r in read_json(RULES / f"rules_{f}.json")["rules"] if r["weight"] > 0]
A_eval = R.static_antecedents(eval_rules, D.qdf)
BOOT_IDX = [rng.integers(0, len(te), len(te)) for _ in range(B)]
BOOT_W = np.stack([np.bincount(i, minlength=len(te)) for i in BOOT_IDX]).astype(float)   # B x N


def select(exp, tag="main", frac=1.0, lam=None):
    r = runs[(runs.exp == exp) & (runs.tag == tag) & (np.isclose(runs.frac, frac))]
    if lam is not None:
        r = r[np.isclose(r.lam, lam)]
    r = r.drop_duplicates("key")
    return r.sort_values("seed")


def group(exp, tag="main", frac=1.0, lam=None, name=None):
    r = select(exp, tag, frac, lam)
    assert len(r) > 0, (exp, tag, frac, lam)
    npz = [np.load(PRED_DIR / f"{k}.npz") for k in r.key]
    per = []
    for z in npz:
        th = z["th"]
        m = all_metrics(z["test"], Yt, th, z["test_s"] if "test_s" in z else None, D.S[te] if "test_s" in z else None)
        vm, vg, vn = violation_rate(z["test"], th, A_eval[te], eval_rules, Yt)
        m.update({"violation_model": vm, "violation_gold": vg})
        per.append(m)
    per = pd.DataFrame(per)
    Pv = np.mean([z["val"] for z in npz], 0); Pt = np.mean([z["test"] for z in npz], 0)
    Pm = np.mean([z["m2"] for z in npz], 0)
    th = tune_thresholds(Pv, Yv)
    pooled = all_metrics(Pt, Yt, th)
    vm, vg, _ = violation_rate(Pt, th, A_eval[te], eval_rules, Yt)
    pooled.update({"violation_model": vm, "violation_gold": vg})
    nd = D.df.near_dup_train.values[te] == 0
    pooled["macro_f1_dedup"] = float(per_label_f1(Pt[nd], Yt[nd], th).mean())
    trans = all_metrics(Pm, Ym, th)
    return {"name": name or exp, "n_seeds": len(npz), "lam": float(r.lam.iloc[0]),
            "mean": per.mean().to_dict(), "std": per.std(ddof=1).to_dict() if len(per) > 1 else {},
            "pooled": pooled, "transfer_m2": trans,
            "_P": Pt, "_th": th, "_Pm": Pm, "_val_pooled": all_metrics(Pv, Yv, th)}


def _boot_f1(yh, Y, W):
    tp = W @ (Y * yh); fp = W @ ((1 - Y) * yh); fn = W @ (Y * (1 - yh))
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1e-9), 0)


def boot_macro(yh, Y, W):
    """Class-averaged macro-F1 under bootstrap weights W (B x N) for fixed binary predictions yh."""
    return (0.5 * (_boot_f1(yh, Y, W) + _boot_f1(1 - yh, 1 - Y, W))).mean(1)


def paired(ga, gb, Y=Yt, W=None, Pkey="_P"):
    W = BOOT_W if W is None else W
    ya = (ga[Pkey] >= ga["_th"]).astype(float); yb = (gb[Pkey] >= gb["_th"]).astype(float)
    pa = per_label_f1(ga[Pkey], Y, ga["_th"]).mean(); pb = per_label_f1(gb[Pkey], Y, gb["_th"]).mean()
    d = boot_macro(ya, Y, W) - boot_macro(yb, Y, W)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"a": ga["name"], "b": gb["name"], "diff": float(pa - pb), "ci": [float(lo), float(hi)],
            "p_boot_le0": float((d <= 0).mean())}


def verdict(cmp_list):
    if all(c["ci"][0] > 0 for c in cmp_list): return "supported"
    if any(c["ci"][1] < 0 for c in cmp_list): return "not supported (reversed)"
    return "not supported" if all(c["diff"] <= 0 for c in cmp_list) else "inconclusive"


def proportion_confint(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


out = {"selected": SEL}
lam = SEL["lambda"]
G = {e: group(e) for e in ["E1", "E2", "E3", "E4", "E5"]}
for e in ["E6", "E7", "E8", "E9", "E7r", "E8r", "E9r"]:
    G[e] = group(e, lam=lam[e])
G["R1"] = group("R1"); G["R1r"] = group("R1r")
out["main"] = {k: {kk: vv for kk, vv in g.items() if not kk.startswith("_")} for k, g in G.items()}

fracs = [0.1, 0.25, 0.5, 1.0]
LC = {}
for e in ["E3", "E4", "E5", "E7", "E7r", "R1", "R1r"]:
    LC[e] = {f: (G[e] if f == 1.0 else group(e, tag="low", frac=f, lam=lam.get(e))) for f in fracs}
out["learning_curve"] = {}
for e, d in LC.items():
    out["learning_curve"][e] = {}
    for f, g in d.items():
        r = select(e, "low" if f < 1 else "main", f, lam.get(e))
        out["learning_curve"][e][str(f)] = {"mean": g["mean"]["macro_f1"], "std": g["std"].get("macro_f1"),
                                            "pooled": g["pooled"]["macro_f1"], "ece_mean": g["mean"]["ece"],
                                            "n_train": int(r.n_train.iloc[0]), "n_rules": float(r.n_rules_static.mean())}

# disagreement subsets (shared definitions)
e1, e2 = G["E1"], G["E2"]
dis_model = (e1["_P"] >= e1["_th"]) != (e2["_P"] >= e2["_th"])    # N x 4, per label
mis_t = D.qdf["mis"].values[te]
mb = mis_t >= 0.5
dis_aff = np.repeat(mb[:, None], 4, 1)


def subset_f1(g, mask_lab):
    f = []
    for j in range(4):
        m = mask_lab[:, j]
        f.append(per_label_f1(g["_P"][m][:, j:j + 1], Yt[m][:, j:j + 1], g["_th"][j:j + 1])[0] if m.sum() else np.nan)
    return float(np.nanmean(f)), [float(v) for v in f]


def subset_boot_gain(ga, gb, mask_lab):
    ya = (ga["_P"] >= ga["_th"]).astype(float); yb = (gb["_P"] >= gb["_th"]).astype(float)
    a_, b_ = [], []
    for j in range(4):
        Wm = BOOT_W * mask_lab[:, j].astype(float)[None, :]
        a_.append(boot_macro(ya[:, j:j + 1], Yt[:, j:j + 1], Wm)); b_.append(boot_macro(yb[:, j:j + 1], Yt[:, j:j + 1], Wm))
    return np.mean(a_, 0) - np.mean(b_, 0)


def hyp_for(P):
    """H2-H5b for proposed model P (E7 strict, E7r relaxed)."""
    Hs = {}
    c2 = [paired(G[P], G["E4"]), paired(G[P], G["E6"])]
    Hs["H2"] = {"comparisons": c2, "verdict": verdict(c2)}
    c3 = [paired(G[P], G["E5"])]
    Hs["H3"] = {"comparisons": c3, "verdict": verdict(c3)}
    Hs["vs_E3"] = paired(G[P], G["E3"])
    x = np.log2(np.array(fracs)); xc = x - x.mean()
    gb, gp = [], []
    for f in fracs:
        a, b = LC[P][f], LC["E3"][f]
        ya = (a["_P"] >= a["_th"]).astype(float); yb = (b["_P"] >= b["_th"]).astype(float)
        gb.append(boot_macro(ya, Yt, BOOT_W) - boot_macro(yb, Yt, BOOT_W))
        gp.append(per_label_f1(a["_P"], Yt, a["_th"]).mean() - per_label_f1(b["_P"], Yt, b["_th"]).mean())
    gb = np.stack(gb, 1); slopes = gb @ xc / (xc @ xc); sp = float(np.array(gp) @ xc / (xc @ xc))
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    seed_gain = {}
    for f in fracs:
        tag = "low" if f < 1 else "main"
        ra = select(P, tag, f, lam[P]); rb = select("E3", tag, f)
        seed_gain[str(f)] = (ra.set_index("seed").val_macro_f1 - rb.set_index("seed").val_macro_f1).tolist()
    Hs["H4"] = {"gain_pooled": dict(zip(map(str, fracs), map(float, gp))),
                "gain_ci": {str(f): [float(np.percentile(gb[:, i], 2.5)), float(np.percentile(gb[:, i], 97.5))]
                            for i, f in enumerate(fracs)},
                "slope_per_doubling": sp, "slope_ci": [float(lo), float(hi)],
                "verdict": "supported" if hi < 0 else ("not supported (reversed)" if lo > 0 else
                                                       ("not supported" if sp >= 0 else "inconclusive")),
                "val_seed_gains": seed_gain,
                "vs_E4_by_frac": {str(f): paired(LC[P][f], LC["E4"][f]) for f in fracs},
                "vs_E5_by_frac": {str(f): paired(LC[P][f], LC["E5"][f]) for f in fracs}}
    DIS = {}
    for dname, mask in [("model", dis_model), ("affect", dis_aff)]:
        DIS[dname] = {"n_dis_per_label": mask.sum(0).tolist(), "n_agree_per_label": (~mask).sum(0).tolist()}
        for e in ["E3", "E4", "E5", P]:
            DIS[dname][e] = {"dis": subset_f1(G[e], mask), "agree": subset_f1(G[e], ~mask)}
        dd = subset_boot_gain(G[P], G["E3"], mask) - subset_boot_gain(G[P], G["E3"], ~mask)
        pt = (DIS[dname][P]["dis"][0] - DIS[dname]["E3"]["dis"][0]) - (DIS[dname][P]["agree"][0] - DIS[dname]["E3"]["agree"][0])
        ci = [float(np.nanpercentile(dd, 2.5)), float(np.nanpercentile(dd, 97.5))]
        DIS[dname]["gain_dis_minus_gain_agree"] = {"diff": float(pt), "ci": ci}
        DIS[dname]["verdict"] = "supported" if ci[0] > 0 else ("not supported" if pt <= 0 else "inconclusive")
    Hs["H5b"] = DIS
    return Hs


H = {}
c1 = [paired(G["E3"], G["E1"]), paired(G["E3"], G["E2"])]
H["H1"] = {"comparisons": c1, "verdict": verdict(c1)}
H["strict_E7"] = hyp_for("E7")
H["relaxed_E7r"] = hyp_for("E7r")
H["extra_comparisons"] = [paired(G[a], G[b]) for a, b in
                          [("E8", "E5"), ("E9", "E4"), ("E6", "E3"), ("E4", "E3"), ("E5", "E3"),
                           ("E8r", "E5"), ("E9r", "E4"), ("E7r", "E7"), ("E8r", "E3"), ("E9r", "E3")]]
ys = Yt[:, 1]
k, n = int(ys[mb].sum()), int(mb.sum())
lo, hi = proportion_confint(k, n) if n else (np.nan, np.nan)
base = float(ys.mean())
tr = D.idx["train"]; mtr = D.qdf["mis"].values[tr] >= 0.5; ytr = D.Y[tr, 1]
ktr, ntr = int(ytr[mtr].sum()), int(mtr.sum())
H["H5a"] = {"table_test": {"mis1_sar1": k, "mis1_sar0": n - k, "mis0_sar1": int(ys[~mb].sum()),
                           "mis0_sar0": int((~mb).sum() - ys[~mb].sum())},
            "p_sar_given_mis": k / n if n else None, "wilson_ci": [lo, hi], "base_rate": base,
            "p_sar_given_no_mis": float(ys[~mb].mean()),
            "diff": (k / n - base) if n else None,
            "train": {"n_mis": ntr, "p_sar_given_mis": ktr / ntr if ntr else None,
                      "wilson_ci": list(proportion_confint(ktr, ntr)) if ntr else None, "base_rate": float(ytr.mean())},
            "verdict": ("supported" if n and hi < base + 0.10 else ("inconclusive" if n else "untestable")),
            "pointbiserial_test": list(map(float, pointbiserialr(ys, mis_t)))}
H["H5b_jaccard_any_label"] = float((dis_model.any(1) & mb).sum() / max((dis_model.any(1) | mb).sum(), 1))
H["H5b_jaccard_sarcasm"] = float((dis_model[:, 1] & mb).sum() / max((dis_model[:, 1] | mb).sum(), 1))
for r1 in ["R1", "R1r"]:
    H[f"H6_{r1}"] = {"pooled": G[r1]["pooled"]["macro_f1"], "E3_pooled": G["E3"]["pooled"]["macro_f1"],
                     "ratio_pooled": G[r1]["pooled"]["macro_f1"] / G["E3"]["pooled"]["macro_f1"],
                     "ratio_seedmean": G[r1]["mean"]["macro_f1"] / G["E3"]["mean"]["macro_f1"],
                     "vs_E3": paired(G[r1], G["E3"])}
H["reference_all_positive_macro_f1"] = float(per_label_f1(np.ones_like(Yt), Yt, np.full(4, 0.5)).mean())
out["hypotheses"] = H

# ablations (exploratory grounded model)
AB = {}
for tag in ["abl_noF3", "abl_noF2", "abl_notxt", "abl_noimg", "abl_nosent"]:
    g = group("E7r", tag=tag, lam=lam["E7r"], name=f"E7r_{tag}")
    AB[tag] = {kk: vv for kk, vv in g.items() if not kk.startswith("_")}
    AB[tag]["vs_E7r"] = paired(g, G["E7r"]); AB[tag]["vs_E3"] = paired(g, G["E3"])
g3 = group("E3", tag="abl_nosent", name="E3_abl_nosent")
AB["E3_nosent"] = {kk: vv for kk, vv in g3.items() if not kk.startswith("_")}
AB["E3_nosent"]["vs_E3"] = paired(g3, G["E3"])
out["ablations"] = AB

# transfer to Memotion 2 (thresholds from Memotion-1 validation)
rngm = np.random.default_rng(7)
Wm = np.stack([np.bincount(rngm.integers(0, len(m2), len(m2)), minlength=len(m2)) for _ in range(B)]).astype(float)
TR = {e: G[e]["transfer_m2"] for e in G}
TR["comparisons"] = [paired(G[a], G[b], Ym, Wm, "_Pm") for a, b in
                     [("E3", "E1"), ("E3", "E2"), ("E7", "E3"), ("E7r", "E3"), ("E7r", "E5"), ("E5", "E3"),
                      ("E4", "E3"), ("E6", "E3"), ("R1r", "E3")]]
TR["all_positive_macro_f1"] = float(per_label_f1(np.ones_like(Ym), Ym, np.full(4, 0.5)).mean())
out["transfer"] = TR

np.savez_compressed(RESULTS / "pooled_test_preds.npz", **{f"{e}_P": g["_P"] for e, g in G.items()},
                    **{f"{e}_th": g["_th"] for e, g in G.items()}, dis_model=dis_model, mis_t=mis_t)
write_json(out, RESULTS / "test_results.json")


def fmt(c): return f"{c['a']} - {c['b']}: {c['diff']*100:+.2f} [{c['ci'][0]*100:+.2f}, {c['ci'][1]*100:+.2f}]"


for e, g in G.items():
    m, s_, p_ = g["mean"], g["std"], g["pooled"]
    print(f"{e:4s} macroF1 {m['macro_f1']*100:.2f}+-{s_.get('macro_f1', 0)*100:.2f} pooled {p_['macro_f1']*100:.2f} "
          f"posF1 {m['pos_f1']*100:.1f} ECE {m['ece']*100:.2f} PR-AUC {m['pr_auc']*100:.1f} "
          f"viol {m['violation_model']:.3f} gold {m['violation_gold']:.3f} M2 {g['transfer_m2']['macro_f1']*100:.2f}")
print("H1", H["H1"]["verdict"], [fmt(c) for c in H["H1"]["comparisons"]])
for P in ["strict_E7", "relaxed_E7r"]:
    h = H[P]
    print(P, "H2", h["H2"]["verdict"], [fmt(c) for c in h["H2"]["comparisons"]])
    print(P, "H3", h["H3"]["verdict"], [fmt(c) for c in h["H3"]["comparisons"]], "vsE3", fmt(h["vs_E3"]))
    print(P, "H4", {k: round(v * 100, 2) for k, v in h["H4"]["gain_pooled"].items()}, "slope",
          round(h["H4"]["slope_per_doubling"] * 100, 2), [round(v * 100, 2) for v in h["H4"]["slope_ci"]], h["H4"]["verdict"])
    print(P, "H5b", {d: (h["H5b"][d]["gain_dis_minus_gain_agree"], h["H5b"][d]["verdict"]) for d in ("model", "affect")})
print("extra", [fmt(c) for c in H["extra_comparisons"]])
print("H5a", H["H5a"]["table_test"], H["H5a"]["p_sar_given_mis"], H["H5a"]["wilson_ci"], base, H["H5a"]["verdict"])
print("H6", {r: (round(H[f"H6_{r}"]["ratio_seedmean"], 3), fmt(H[f"H6_{r}"]["vs_E3"])) for r in ["R1", "R1r"]})
print("ablations", {t: fmt(AB[t]["vs_E7r"]) for t in AB if "vs_E7r" in AB[t]})
print("transfer", [fmt(c) for c in TR["comparisons"]], "allpos", TR["all_positive_macro_f1"])
