"""Extension training grid (MET-Meme positive control; MMSD2.0 only if its audit keeps a grounded rule).

Same architecture, optimiser, schedule, early stopping, clipping, class weights (capped at 5), prior-shifted
rule confidences, constant antecedents and alpha = 0 as the Memotion runs (src/train.py); the code is the same
logic with the number of labels taken from the dataset. Models (5 seeds, 0-4):
  E3 fusion (z) | E4 + label-dependency layer | E5 + predicates as input [z; q] | E6 + label-label rules (F1)
  E7 + grounded rules (strict filters; plus mismatch rules M1, M2 on MMSD2.0) | R1 rule-only noisy-OR (grounded rules)
lambda per rule model from {0.05, 0.1, 0.25, 0.5, 1, 2} on validation with seed 0; then per-label thresholds on
validation. The test split is read only in the final evaluation block, after every choice is fixed.
Evaluation as in 10_evaluate.py: seed mean +- sd; pooled seed probabilities with thresholds re-tuned on pooled
validation; paired bootstrap (1,000 test resamples, seed 12345) for G2 and G3.
Usage: python scripts/ext06_train.py metmeme
"""
import sys, json, time, copy, importlib.util
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import average_precision_score
from src.common import RESULTS, ROOT, ALL_PREDS, CONFIG, seed_all, read_json, write_json
from src.extdata import load, load_q, LABELS, EXT
from src.metrics import tune_thresholds, per_label_f1, ece_binary
from src import rules as R
import src.penalty as PEN
import src.noisy_or as NOR

ds = sys.argv[1]
spec = importlib.util.spec_from_file_location("aud", Path(__file__).parent / "ext03_audit.py")
aud = importlib.util.module_from_spec(spec); spec.loader.exec_module(aud)
DEV = __import__("os").environ.get("EXT_DEV", "cuda")  # MMSD2.0 ran on CPU while the VLM held the GPU
SEEDS, LAMS = [0, 1, 2, 3, 4], [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
OUT = RESULTS / "extension" / f"train_{ds}"; OUT.mkdir(parents=True, exist_ok=True)
RD = ROOT / "rules" / "extension"

d = load(ds); q = load_q(ds, d)
labs = list(LABELS[ds]); short = [l[2:] for l in labs]; L = len(labs)
Y = d[labs].values.astype(np.float32)
zI = np.load(EXT / f"{ds}_z_img.npy"); zT = np.load(EXT / f"{ds}_z_txt.npy")
qdf = pd.DataFrame(q, columns=ALL_PREDS)
idx = {"train": np.where(d.split == "train")[0], "val": np.where(d.split.isin(["val", "valid"]))[0],
       "test": np.where(d.split == "test")[0]}
X = {"z": np.c_[zI, zT], "zq": np.c_[zI, zT, q]}
tr, va, te = idx["train"], idx["val"], idx["test"]

# ---------------- rules, mined on the training split only ----------------
with aud.labels_as(short):
    f2, st2, fb = aud.mine_grounded(qdf.iloc[tr].reset_index(drop=True), Y[tr].astype(int), short)
    f3 = []
    if ds == "mmsd":
        cfg3 = [r for r in read_json(CONFIG / "rules_F3.json")["rules"] if r["consequent"]["label"] in ("sarcasm", "sarcastic", "sar")]
        cfg3 = [{**r, "consequent": {**r["consequent"], "label": "sar"}} for r in cfg3]
        f3 = R.estimate_F3(cfg3, qdf.iloc[tr].reset_index(drop=True), Y[tr].astype(int))
f1 = aud.label_label(ds, Y[tr].astype(int), short)[0] if L > 1 else []
grounded = [r for r in f2 + f3 if r["weight"] > 0]
f1 = [r for r in f1 if r["weight"] > 0]
write_json({"F2": f2, "F2_stats": st2, "fallback_used": fb, "F3": f3, "F1": f1}, OUT / "rules.json")
print(f"{ds}: {len(f2)} grounded (strict) + {len([r for r in f3 if r['weight'] > 0])} mismatch rules with weight > 0, "
      f"{len(f1)} label-label rules", flush=True)
A_g = R.static_antecedents(grounded, qdf)


class ExtMLP(nn.Module):
    """FusionMLP with L outputs (src/models.py): same body; optional LxL label-dependency layer at identity."""
    def __init__(self, d_in, L, label_dep=False, hid=(512, 256), p=0.2):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, hid[0]), nn.ReLU(), nn.Dropout(p),
                                  nn.Linear(hid[0], hid[1]), nn.ReLU(), nn.Dropout(p))
        self.aff = nn.Linear(hid[1], L); self.dep = None
        if label_dep:
            self.dep = nn.Linear(L, L)
            with torch.no_grad():
                self.dep.weight.copy_(torch.eye(L)); self.dep.bias.zero_()

    def forward(self, x):
        a = self.aff(self.body(x))
        return self.dep(a) if self.dep is not None else a


EXPS = {"E3": ("z", False, "none"), "E4": ("z", True, "none"), "E5": ("zq", False, "none"),
        "E6": ("z", False, "F1"), "E7": ("z", False, "F2")}
if not f1:  # one label (MMSD2.0): no label-label rules, so the E6 control does not exist
    EXPS.pop("E6")
Yg = torch.as_tensor(Y, device=DEV)
Xg = {k: torch.as_tensor(v, dtype=torch.float32, device=DEV) for k, v in X.items()}


def train(exp, seed, lam):
    key = f"{exp}_l{lam}_s{seed}"; f = OUT / f"{key}.npz"
    if f.exists():
        return dict(np.load(f))
    inp, dep, fam = EXPS[exp]
    seed_all(seed)
    Xx = Xg[inp]
    model = ExtMLP(Xx.shape[1], L, dep).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    Ytr = Y[tr]
    pw = torch.tensor(np.minimum((1 - Ytr).sum(0) / np.maximum(Ytr.sum(0), 1), 5.0), dtype=torch.float32, device=DEV)
    PEN.LABELS = short
    static = grounded if fam == "F2" else []
    rl1 = f1 if fam == "F1" else []
    pen = PEN.RulePenalty(static, R.static_antecedents(static, qdf), rl1, DEV, pos_weight=pw)
    tr_t = torch.as_tensor(tr, device=DEV)

    def predict(ix):
        model.eval()
        with torch.no_grad():
            a = model(Xx[ix])
        model.train()
        return torch.sigmoid(a).cpu().numpy()

    best, best_state, bad, ep_done = -1, None, 0, 0
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    dummy_s = None
    for ep in range(50):
        perm = tr_t[torch.randperm(len(tr_t), device=DEV, generator=g)]
        for b in range(0, len(perm), 128):
            ix = perm[b:b + 128]
            a = model(Xx[ix])
            loss = F.binary_cross_entropy_with_logits(a, Yg[ix], pos_weight=pw)
            if lam > 0 and pen.R > 0:
                p = torch.sigmoid(a)
                loss = loss + lam * pen(ix, p, p.new_zeros(len(ix), 3))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        Pv = predict(va)
        fv = float(per_label_f1(Pv, Y[va], tune_thresholds(Pv, Y[va])).mean())
        sched.step(fv); ep_done = ep + 1
        if fv > best + 1e-6:
            best, bad, best_state = fv, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(best_state)
    out = {"val": predict(va), "test": predict(te), "th": tune_thresholds(predict(va), Y[va]),
           "val_f1": np.array(best), "epochs": np.array(ep_done), "n_rules": np.array(pen.R)}
    np.savez_compressed(f, **out)
    print(f"{key:20s} val={best:.4f} ep={ep_done} rules={pen.R}", flush=True)
    return out


# ---------------- lambda selection on validation (seed 0) ----------------
sel = {}
for exp, rl in [("E6", f1), ("E7", grounded)]:
    if not rl:
        sel[exp] = 0.0; continue
    vals = {lam: float(train(exp, 0, lam)["val_f1"]) for lam in LAMS}
    sel[exp] = max(vals, key=vals.get)
    print(exp, "lambda sweep", vals, "->", sel[exp], flush=True)
write_json({"lambda": sel}, OUT / "selected.json")

# ---------------- 5 seeds ----------------
runs = {e: [train(e, s, sel.get(e, 0.0)) for s in SEEDS] for e in EXPS}

# ---------------- rule-only noisy-OR on the grounded rules ----------------


class NoisyORL(NOR.NoisyOR):
    def predict(self, A):
        A = np.asarray(A, dtype=np.float64); out = np.zeros((len(A), L))
        for j, l in enumerate(short):
            pr = self.params[l]
            keep = (1 - pr["w0"]) * (np.prod(1 - pr["w"][None, :] * A[:, pr["pos"]], 1) if pr["pos"] else 1.0)
            p = 1 - keep
            if pr["neg"]:
                p = p * np.prod(1 - pr["v"][None, :] * A[:, pr["neg"]], 1)
            out[:, j] = p
        return out


NOR.LABELS = short
nor = NoisyORL(grounded).fit(A_g[tr], Y[tr], seed=0)
Pv_r = nor.predict(A_g[va]); Pt_r = nor.predict(A_g[te]); th_r = tune_thresholds(Pv_r, Y[va])
write_json(nor.export(), OUT / "R1_params.json")

# ---------------- evaluation (test split read here only) ----------------
Yv, Yt = Y[va], Y[te]
rng = np.random.default_rng(12345)
BW = np.stack([np.bincount(rng.integers(0, len(te), len(te)), minlength=len(te)) for _ in range(1000)]).astype(float)


def metrics(P, Yy, th):
    pl = per_label_f1(P, Yy, th)
    return {"macro_f1": float(pl.mean()), **{f"f1_{s}": float(pl[j]) for j, s in enumerate(short)},
            "pr_auc": float(np.mean([average_precision_score(Yy[:, j], P[:, j]) for j in range(L)])),
            "ece": float(np.mean([ece_binary(P[:, j], Yy[:, j]) for j in range(L)]))}


def group(name, rs):
    per = pd.DataFrame([metrics(r["test"], Yt, r["th"]) for r in rs])
    Pv = np.mean([r["val"] for r in rs], 0); Pt = np.mean([r["test"] for r in rs], 0)
    th = tune_thresholds(Pv, Yv)
    return {"name": name, "n_seeds": len(rs), "mean": per.mean().to_dict(),
            "std": per.std(ddof=1).to_dict() if len(rs) > 1 else {}, "pooled": metrics(Pt, Yt, th), "_P": Pt, "_th": th}


def boot_macro(yh, Yy, W):
    def f(a, b):
        tp = W @ (b * a); fp = W @ ((1 - b) * a); fn = W @ (b * (1 - a)); dd = 2 * tp + fp + fn
        return np.where(dd > 0, 2 * tp / np.maximum(dd, 1e-9), 0)
    return (0.5 * (f(yh, Yy) + f(1 - yh, 1 - Yy))).mean(1)


def paired(ga, gb):
    ya = (ga["_P"] >= ga["_th"]).astype(float); yb = (gb["_P"] >= gb["_th"]).astype(float)
    dd = boot_macro(ya, Yt, BW) - boot_macro(yb, Yt, BW)
    pa = per_label_f1(ga["_P"], Yt, ga["_th"]).mean(); pb = per_label_f1(gb["_P"], Yt, gb["_th"]).mean()
    lo, hi = np.percentile(dd, [2.5, 97.5])
    return {"a": ga["name"], "b": gb["name"], "diff": float(pa - pb), "ci": [float(lo), float(hi)]}


G = {e: group(e, rs) for e, rs in runs.items()}
G["R1"] = {"name": "R1", "n_seeds": 1, "mean": metrics(Pt_r, Yt, th_r), "std": {}, "pooled": metrics(Pt_r, Yt, th_r),
           "_P": Pt_r, "_th": th_r}
rng2 = np.random.default_rng(2033); p_tr = Y[tr].mean(0)
ch = [per_label_f1((rng2.random(Yt.shape) < p_tr).astype(float), Yt, np.full(L, 0.5)).mean() for _ in range(1000)]
cmp = {"G2_E7_vs_E3": paired(G["E7"], G["E3"]), "G3_E7_vs_E5": paired(G["E7"], G["E5"]),
       "G3_E7_vs_E4": paired(G["E7"], G["E4"]),
       "E5_vs_E3": paired(G["E5"], G["E3"]), "R1_vs_E3": paired(G["R1"], G["E3"])}
if "E6" in G:
    cmp["E6_vs_E3"] = paired(G["E6"], G["E3"])
res = {"dataset": ds, "n": {k: int(len(v)) for k, v in idx.items()}, "lambda": sel,
       "n_rules": {"grounded": len(grounded), "label_label": len(f1)}, "fallback_used": fb,
       "chance": {"mean": float(np.mean(ch)), "sd": float(np.std(ch, ddof=1))},
       "groups": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in G.items()},
       "comparisons": cmp,
       "G1": "supported" if len([r for r in f2 if r["weight"] > 0]) > 0 else "not supported",
       "G2": "supported" if cmp["G2_E7_vs_E3"]["ci"][0] > 0 else "not supported",
       "G3": "supported" if cmp["G3_E7_vs_E5"]["ci"][0] > 0 and cmp["G3_E7_vs_E4"]["ci"][0] > 0 else "not supported"}
write_json(res, RESULTS / "extension" / f"train_{ds}.json")
for k, v in G.items():
    print(f"{k}: mean {v['mean']['macro_f1'] * 100:.2f} +- {v['std'].get('macro_f1', 0) * 100:.2f}  pooled {v['pooled']['macro_f1'] * 100:.2f}")
print(json.dumps({k: res[k] for k in ["G1", "G2", "G3", "chance", "lambda", "n_rules"]}, indent=1))
for k, c in cmp.items():
    print(k, f"{c['diff'] * 100:+.2f} [{c['ci'][0] * 100:+.2f}, {c['ci'][1] * 100:+.2f}]")
