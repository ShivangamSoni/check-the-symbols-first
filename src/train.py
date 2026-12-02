"""One trainer for every network (E1-E9 and ablations).

Experiment config keys:
  exp, seed, frac, input ('txt'|'img'|'z'|'zq'), label_dep (bool), families (subset of F1,F2,F3),
  lam, alpha, pos_weight (bool), rule_filter (None|'no_txt'|'no_img'), tag
Writes: results/preds/<key>.npz (val/test/m2 probabilities, thresholds) and one line in results/runs.jsonl
with validation metrics only. Test metrics are computed later by scripts/10_evaluate.py.
"""
import json, time, copy
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from src.common import FEAT, RESULTS, RULES, CONFIG, LABELS, ALL_PREDS, seed_all, load_samples, read_json, write_json
from src.models import FusionMLP
from src.penalty import RulePenalty
from src.metrics import tune_thresholds, macro_f1, all_metrics
from src import rules as R

PRED_DIR = RESULTS / "preds"; PRED_DIR.mkdir(exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Data:
    _inst = None

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def __init__(self):
        self.df = load_samples()
        self.zI = np.load(FEAT / "z_img.npy"); self.zT = np.load(FEAT / "z_txt.npy")
        self.qdf = pd.read_csv(FEAT / "predicates.csv")
        assert (self.qdf.sample_id.values == self.df.sample_id.values).all()
        self.q = self.qdf[ALL_PREDS].values.astype(np.float32)
        self.Y = self.df[[f"y_{l}" for l in LABELS]].values.astype(np.float32)
        self.S = self.df.s.values.astype(np.int64)
        sp = self.df.split.values
        self.idx = {k: np.where(sp == k)[0] for k in ["train", "val", "test"]}
        self.idx["m2"] = np.where(self.df.dataset.values == "m2")[0]
        self.X = {"txt": self.zT, "img": self.zI, "z": np.c_[self.zI, self.zT],
                  "zq": np.c_[self.zI, self.zT, self.q]}
        self._gpu = {}

    def gpu(self, key):
        if key not in self._gpu:
            arr = {"Y": self.Y, "S": self.S}.get(key, None)
            if arr is None: arr = self.X[key]
            self._gpu[key] = torch.as_tensor(arr, device=DEV)
        return self._gpu[key]


def subset_indices(train_idx, Y, S, frac, seed):
    if frac >= 1.0:
        return train_idx
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    M = np.c_[Y[train_idx], np.eye(3)[S[train_idx]]]
    ms = MultilabelStratifiedShuffleSplit(n_splits=1, train_size=frac, test_size=None, random_state=1000 + seed)
    a, _ = next(ms.split(np.zeros(len(train_idx)), M))
    return np.sort(train_idx[a])


def get_rules(D, tr_idx, frac, seed):
    """Full-data rules from rules/*.json; low-data rules re-mined on the subset (cached)."""
    if frac >= 1.0:
        return {f: read_json(RULES / f"rules_{f}.json")["rules"] for f in ["F1", "F2", "F2r", "F3"]}
    cache = RULES / "lowdata" / f"frac{frac}_seed{seed}.json"
    if cache.exists():
        return read_json(cache)["rules"]
    cache.parent.mkdir(exist_ok=True)
    q = D.qdf.iloc[tr_idx].reset_index(drop=True); Y = D.Y[tr_idx].astype(int); S = D.S[tr_idx]
    f2, s2 = R.mine_F2(q, Y, seed=seed)
    f2r, s2r = R.mine_F2(q, Y, seed=seed, relaxed=True)
    f1, s1 = R.mine_F1(Y, S, seed=seed)
    f3 = R.estimate_F3(read_json(CONFIG / "rules_F3.json")["rules"], q, Y)
    out = {"F1": f1, "F2": f2, "F2r": f2r, "F3": f3}
    write_json({"rules": out, "stats": {"F1": s1, "F2": s2, "F2r": s2r}, "n_train": int(len(tr_idx))}, cache)
    return out


def select_rules(rule_sets, families, rule_filter):
    static = [r for f in ("F2", "F2r", "F3") if f in families for r in rule_sets[f]]
    if rule_filter == "no_txt":
        static = [r for r in static if not any(a.startswith("txt_") for a in r["antecedent"])]
    elif rule_filter == "no_img":
        static = [r for r in static if not any(a.startswith("img_") or a == "mis" for a in r["antecedent"])]
    static = [r for r in static if r["weight"] > 0]
    f1 = [r for r in rule_sets["F1"] if r["weight"] > 0] if "F1" in families else []
    return static, f1


def violation_rate(P, th, A, rules, Y):
    """Share of (x, r) with a_r(x) >= 0.5 where the thresholded prediction contradicts B_r; same for gold."""
    if not rules:
        return None, None, 0
    yh = (P >= th[None, :]).astype(int)
    v_m = v_g = n = 0
    for k, r in enumerate(rules):
        m = A[:, k] >= 0.5
        if not m.any(): continue
        j = LABELS.index(r["consequent"]["label"]); want = 0 if r["consequent"]["negated"] else 1
        v_m += (yh[m, j] != want).sum(); v_g += (Y[m, j] != want).sum(); n += m.sum()
    return (float(v_m / n), float(v_g / n), int(n)) if n else (None, None, 0)


def run_key(cfg):
    return f"{cfg['exp']}_{cfg.get('tag','main')}_f{cfg['frac']}_l{cfg['lam']}_a{cfg['alpha']}_pw{int(cfg['pos_weight'])}_s{cfg['seed']}"


def train_one(cfg, log=True, force=False):
    key = run_key(cfg)
    out_f = PRED_DIR / f"{key}.npz"
    if out_f.exists() and not force:
        return None
    t0 = time.time()
    D = Data.get(); seed_all(cfg["seed"])
    tr = subset_indices(D.idx["train"], D.Y, D.S, cfg["frac"], cfg["seed"])
    va, te, m2 = D.idx["val"], D.idx["test"], D.idx["m2"]
    X = D.gpu(cfg["input"]); Y = D.gpu("Y"); S = D.gpu("S")
    model = FusionMLP(X.shape[1], label_dep=cfg["label_dep"]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    Ytr = D.Y[tr]
    pw = torch.tensor(np.minimum((1 - Ytr).sum(0) / np.maximum(Ytr.sum(0), 1), 5.0), dtype=torch.float32,
                      device=DEV) if cfg["pos_weight"] else None
    rule_sets = get_rules(D, tr, cfg["frac"], cfg["seed"]) if cfg["families"] else {"F1": [], "F2": [], "F2r": [], "F3": []}
    static, f1 = select_rules(rule_sets, cfg["families"], cfg.get("rule_filter"))
    A_all = R.static_antecedents(static, D.qdf)
    pen = RulePenalty(static, A_all, f1, DEV, pos_weight=pw if cfg.get("conf_adjust", True) else None)
    tr_t = torch.as_tensor(tr, device=DEV)

    def predict(idx):
        model.eval()
        with torch.no_grad():
            a, s = model(X[idx])
        model.train()
        return torch.sigmoid(a).cpu().numpy(), torch.softmax(s, -1).cpu().numpy()

    best, best_state, bad, ep_done = -1, None, 0, 0
    g = torch.Generator(device=DEV); g.manual_seed(cfg["seed"])
    for ep in range(50):
        perm = tr_t[torch.randperm(len(tr_t), device=DEV, generator=g)]
        for b in range(0, len(perm), 128):
            idx = perm[b:b + 128]
            a, s = model(X[idx])
            loss = F.binary_cross_entropy_with_logits(a, Y[idx], pos_weight=pw)
            if cfg["alpha"] > 0:
                loss = loss + cfg["alpha"] * F.cross_entropy(s, S[idx])
            if cfg["lam"] > 0 and pen.R > 0:
                loss = loss + cfg["lam"] * pen(idx, torch.sigmoid(a), torch.softmax(s, -1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        Pv, _ = predict(va)
        f = macro_f1(Pv, D.Y[va], tune_thresholds(Pv, D.Y[va]))
        sched.step(f); ep_done = ep + 1
        if f > best + 1e-6:
            best, bad, best_state = f, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= 5: break
    model.load_state_dict(best_state)
    Pv, Sv = predict(va); Pt, St = predict(te); Pm, Sm = predict(m2)
    th = tune_thresholds(Pv, D.Y[va])
    # violations against the full grounded rule set (F2+F3, full data) so all networks are comparable
    eval_rules = [r for f in ("F2", "F2r", "F3") for r in read_json(RULES / f"rules_{f}.json")["rules"] if r["weight"] > 0]
    A_eval = R.static_antecedents(eval_rules, D.qdf)
    vm, vg, vn = violation_rate(Pv, th, A_eval[va], eval_rules, D.Y[va])
    np.savez_compressed(out_f, val=Pv, val_s=Sv, test=Pt, test_s=St, m2=Pm, m2_s=Sm, th=th, train_idx=tr)
    rec = {**cfg, "key": key, "n_train": int(len(tr)), "n_rules_static": len(static), "n_rules_f1": len(f1),
           "epochs": ep_done, "seconds": round(time.time() - t0, 1), "threshold": th.tolist(),
           **all_metrics(Pv, D.Y[va], th, Sv, D.S[va], prefix="val_"),
           "val_violation_model": vm, "val_violation_gold": vg, "val_violation_pairs": vn}
    if log:
        with open(RESULTS / "runs.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    return rec


EXPS = {
    "E1": dict(input="txt", label_dep=False, families=[]),
    "E2": dict(input="img", label_dep=False, families=[]),
    "E3": dict(input="z", label_dep=False, families=[]),
    "E4": dict(input="z", label_dep=True, families=[]),
    "E5": dict(input="zq", label_dep=False, families=[]),
    "E6": dict(input="z", label_dep=False, families=["F1"]),
    "E7": dict(input="z", label_dep=False, families=["F2", "F3"]),
    "E8": dict(input="zq", label_dep=False, families=["F2", "F3"]),
    "E9": dict(input="z", label_dep=True, families=["F2", "F3"]),
    # exploratory: relaxed grounded rule set
    "E7r": dict(input="z", label_dep=False, families=["F2r", "F3"]),
    "E8r": dict(input="zq", label_dep=False, families=["F2r", "F3"]),
    "E9r": dict(input="z", label_dep=True, families=["F2r", "F3"]),
}


def make_cfg(exp, seed, frac=1.0, lam=0.0, alpha=0.25, pos_weight=True, tag="main", rule_filter=None, families=None):
    c = {"exp": exp, "seed": seed, "frac": frac, "lam": lam, "alpha": alpha, "pos_weight": pos_weight,
         "tag": tag, "rule_filter": rule_filter, **copy.deepcopy(EXPS[exp])}
    if families is not None:
        c["families"] = families
    if not c["families"]:
        c["lam"] = 0.0
    return c


def load_runs():
    rows = [json.loads(l) for l in open(RESULTS / "runs.jsonl")] if (RESULTS / "runs.jsonl").exists() else []
    return pd.DataFrame(rows)
