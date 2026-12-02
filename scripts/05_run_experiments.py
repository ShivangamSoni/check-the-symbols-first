"""Experiment stages. All selection uses validation metrics only.

--stage select   : alpha in {0,.25,.5} x pos_weight on/off for E3 (5 seeds) -> config/selected.json
--stage base     : E1-E5, 5 seeds
--stage sweep    : lambda in {0.05,0.1,0.25,0.5,1.0} for E6,E7,E8,E9 (5 seeds) -> selected lambdas
--stage ablate   : E7 ablations at E7's lambda
--stage lowdata  : E3,E4,E5,E7 at 10/25/50% of train
--stage single --exp E3 --seed 0 [--frac 0.25 --lam 0.1]
"""
import sys, argparse, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.common import CONFIG, write_json, read_json
from src.train import train_one, make_cfg, load_runs

SEEDS = [0, 1, 2, 3, 4]
LAMS = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
SEL = CONFIG / "selected.json"


def sel():
    return read_json(SEL) if SEL.exists() else {}


def run(cfgs):
    for c in cfgs:
        r = train_one(c)
        if r:
            print(f"{r['key']:60s} val_F1={r['val_macro_f1']:.4f} ep={r['epochs']} {r['seconds']}s "
                  f"rules={r['n_rules_static']}+{r['n_rules_f1']}", flush=True)


def mean_val(runs, **kw):
    m = np.ones(len(runs), bool)
    for k, v in kw.items():
        m &= (runs[k] == v).values
    return runs[m].val_macro_f1.mean(), m.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--exp"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=1.0); ap.add_argument("--lam", type=float, default=0.0)
    a = ap.parse_args()
    S = sel()

    if a.stage == "single":
        run([make_cfg(a.exp, a.seed, a.frac, a.lam, S.get("alpha", 0.25), S.get("pos_weight", True), tag="dbg")])

    elif a.stage == "select":
        cfgs = [make_cfg("E3", s, alpha=al, pos_weight=pw, tag="select") for al in [0.0, 0.25, 0.5]
                for pw in [True, False] for s in SEEDS]
        run(cfgs)
        R = load_runs(); R = R[(R.tag == "select") & (R.exp == "E3")]
        g = R.groupby(["alpha", "pos_weight"]).val_macro_f1.agg(["mean", "std"]).reset_index()
        print(g)
        best = g.loc[g["mean"].idxmax()]
        S.update({"alpha": float(best.alpha), "pos_weight": bool(best.pos_weight),
                  "select_table": g.to_dict("records")})
        write_json(S, SEL); print("selected", S["alpha"], S["pos_weight"])

    elif a.stage == "base":
        run([make_cfg(e, s, alpha=S["alpha"], pos_weight=S["pos_weight"]) for e in ["E1", "E2", "E3", "E4", "E5"] for s in SEEDS])

    elif a.stage == "sweep":
        exps = ["E6", "E7", "E8", "E9", "E7r", "E8r", "E9r"]
        run([make_cfg(e, s, lam=l, alpha=S["alpha"], pos_weight=S["pos_weight"]) for e in exps for l in LAMS for s in SEEDS])
        R = load_runs(); R = R[R.tag == "main"]
        S["lambda"] = {}; S["sweep_table"] = {}
        for e in exps:
            t = R[R.exp == e].groupby("lam").val_macro_f1.agg(["mean", "std"]).reset_index()
            S["sweep_table"][e] = t.to_dict("records")
            S["lambda"][e] = float(t.loc[t["mean"].idxmax(), "lam"])
            print(e, t.round(4).to_dict("records"))
        write_json(S, SEL); print("lambdas", S["lambda"])

    elif a.stage == "ablate":
        # ablations on the exploratory grounded model (the strict E7 has no active rule)
        l = S["lambda"]["E7r"]; al, pw = S["alpha"], S["pos_weight"]
        cfgs = []
        for s in SEEDS:
            cfgs += [make_cfg("E7r", s, lam=l, alpha=al, pos_weight=pw, tag="abl_noF3", families=["F2r"]),
                     make_cfg("E7r", s, lam=l, alpha=al, pos_weight=pw, tag="abl_noF2", families=["F3"]),
                     make_cfg("E7r", s, lam=l, alpha=al, pos_weight=pw, tag="abl_notxt", rule_filter="no_txt"),
                     make_cfg("E7r", s, lam=l, alpha=al, pos_weight=pw, tag="abl_noimg", rule_filter="no_img"),
                     # alpha was selected as 0, so the auxiliary-task ablation adds it (alpha = 0.25) instead of removing it
                     make_cfg("E7r", s, lam=l, alpha=0.25 if al == 0 else 0.0, pos_weight=pw, tag="abl_nosent"),
                     make_cfg("E3", s, alpha=0.25 if al == 0 else 0.0, pos_weight=pw, tag="abl_nosent")]
        run(cfgs)

    elif a.stage == "lowdata":
        al, pw = S["alpha"], S["pos_weight"]
        cfgs = []
        for f in [0.1, 0.25, 0.5]:
            for s in SEEDS:
                for e in ["E3", "E4", "E5"]:
                    cfgs.append(make_cfg(e, s, frac=f, alpha=al, pos_weight=pw, tag="low"))
                cfgs.append(make_cfg("E7", s, frac=f, lam=S["lambda"]["E7"], alpha=al, pos_weight=pw, tag="low"))
                cfgs.append(make_cfg("E7r", s, frac=f, lam=S["lambda"]["E7r"], alpha=al, pos_weight=pw, tag="low"))
        run(cfgs)


if __name__ == "__main__":
    main()
