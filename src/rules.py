"""Rule mining (F1 label-label, F2 grounded affect), F3 confidence estimation, rule tensors.

A rule A -> B (or A -> not B). Statistics on the training split (or a training subset):
support = P(A), confidence c = P(B|A), added value AV = P(B|A) - P(B), lift = c / P(B).
Filters: count(A) >= MIN_COUNT, AV >= MIN_AV, one-sided Fisher exact + Benjamini-Hochberg (q < 0.05)
over all candidates, bootstrap stability (AV > 0 in >= 95% of 200 resamples), pair redundancy
(pair AV beats both single parents by >= 0.03), cap of 8 rules per label ranked by AV * sqrt(support).
Weight w = clip(AV / c, 0, 0.5).
"""
from itertools import combinations
import numpy as np
from scipy.stats import fisher_exact
from src.common import LABELS

MIN_COUNT, MIN_AV, BH_Q, N_BOOT, STAB, RED_MARGIN, CAP = 30, 0.08, 0.05, 200, 0.95, 0.03, 8
F2_POOL = ["txt_irony", "txt_pos", "txt_neg", "txt_joy", "txt_anger", "txt_disgust", "txt_sadness",
           "txt_fear", "txt_surprise", "img_pos", "img_neg", "img_texty", "img_neutral"]   # mis is reserved for F3


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    adj = np.empty(n); prev = 1.0
    for rank, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, p[i] * n / rank); adj[i] = prev
    return adj


def _consequents(Y):
    """8 consequent columns: label positive then negated."""
    cons = [(l, False) for l in LABELS] + [(l, True) for l in LABELS]
    B = np.c_[Y, 1 - Y].astype(float)
    return cons, B


def mine(Abin, ant_names, Y, family, rng_seed=0, min_av=MIN_AV, parents=None, exclude_same_label=None, use_bh=True):
    """Abin: N x C binary antecedent matrix; ant_names: list of tuples (predicate names).
    parents: dict ant_index -> (parent indices) for pair redundancy.
    exclude_same_label: function(ant_name, cons_label) -> bool to skip trivial candidates."""
    N = len(Y)
    cons, B = _consequents(Y)
    A = Abin.astype(float)
    nA = A.sum(0); nB = B.sum(0); nAB = A.T @ B                      # C x 8
    with np.errstate(divide="ignore", invalid="ignore"):
        conf = np.where(nA[:, None] > 0, nAB / nA[:, None], 0.0)
    pB = nB / N
    AV = conf - pB[None, :]
    # candidate mask
    valid = np.ones_like(AV, dtype=bool)
    if exclude_same_label is not None:
        for i, a in enumerate(ant_names):
            for k, (l, _) in enumerate(cons):
                if exclude_same_label(a, l):
                    valid[i, k] = False
    # Fisher one-sided on all valid candidates with nA > 0
    pval = np.ones_like(AV)
    for i in range(A.shape[1]):
        if nA[i] == 0: continue
        for k in range(B.shape[1]):
            if not valid[i, k]: continue
            a = nAB[i, k]; b = nA[i] - a; c = nB[k] - a; d = N - nA[i] - nB[k] + a
            pval[i, k] = fisher_exact([[a, b], [c, d]], alternative="greater")[1]
    cand = valid & (nA[:, None] > 0)
    padj = np.ones_like(AV)
    padj[cand] = bh(pval[cand]) if use_bh else pval[cand]
    keep = cand & (nA[:, None] >= MIN_COUNT) & (AV >= min_av) & (padj < BH_Q)
    # bootstrap stability
    rng = np.random.default_rng(rng_seed)
    pos = np.zeros_like(AV)
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        bnA = w @ A; bnB = w @ B; bnAB = (A * w[:, None]).T @ B
        with np.errstate(divide="ignore", invalid="ignore"):
            bAV = np.where(bnA[:, None] > 0, bnAB / bnA[:, None], -1.0) - (bnB / N)[None, :]
        pos += bAV > 0
    stab = pos / N_BOOT
    keep &= stab >= STAB
    # redundancy for pairs
    if parents:
        for i, par in parents.items():
            for k in range(B.shape[1]):
                if keep[i, k] and AV[i, k] < max(AV[j, k] for j in par) + RED_MARGIN:
                    keep[i, k] = False
    # collect + cap
    rules = []
    for i, k in zip(*np.where(keep)):
        l, neg = cons[k]
        rules.append({"family": family, "antecedent": list(ant_names[i]),
                      "consequent": {"label": l, "negated": bool(neg)},
                      "count": int(nA[i]), "support": float(nA[i] / N), "confidence": float(conf[i, k]),
                      "base_rate": float(pB[k]), "added_value": float(AV[i, k]),
                      "lift": float(conf[i, k] / pB[k]) if pB[k] > 0 else None,
                      "p_bh": float(padj[i, k]), "stability": float(stab[i, k]),
                      "weight": float(np.clip(AV[i, k] / conf[i, k], 0, 0.5)) if conf[i, k] > 0 else 0.0})
    out = []
    for l in LABELS:
        rl = sorted([r for r in rules if r["consequent"]["label"] == l],
                    key=lambda r: -r["added_value"] * np.sqrt(r["support"]))
        out += rl[:CAP]
    stats = {"n_candidates": int(cand.sum()),
             "pass_count_av": int((cand & (nA[:, None] >= MIN_COUNT) & (AV >= min_av)).sum()),
             "pass_bh": int((cand & (nA[:, None] >= MIN_COUNT) & (AV >= min_av) & (padj < BH_Q)).sum()),
             "pass_stability": int((cand & (nA[:, None] >= MIN_COUNT) & (AV >= min_av) & (padj < BH_Q) & (stab >= STAB)).sum()),
             "after_redundancy": len(rules), "after_cap": len(out), "min_av": min_av}
    return out, stats


def mine_F2(qdf, Y, seed=0, min_av=MIN_AV, relaxed=False):
    """relaxed=True (exploratory): AV >= 0.02, uncorrected one-sided Fisher p < 0.05."""
    if relaxed:
        min_av = 0.02
    Qb = (qdf[F2_POOL].values >= 0.5)
    names = [(p,) for p in F2_POOL]
    cols = [Qb[:, i] for i in range(len(F2_POOL))]
    parents = {}
    for i, j in combinations(range(len(F2_POOL)), 2):
        parents[len(names)] = (i, j)
        names.append((F2_POOL[i], F2_POOL[j])); cols.append(Qb[:, i] & Qb[:, j])
    rules, st = mine(np.stack(cols, 1), names, Y, "F2r" if relaxed else "F2", seed, min_av, parents, use_bh=not relaxed)
    for n, r in enumerate(rules):
        r["rule_id"] = f"{'X' if relaxed else 'G'}{n+1:02d}"
    return rules, st


F1_ANTS = [("lab:" + l,) for l in LABELS] + [("not:" + l,) for l in LABELS] + [("sent:neg",), ("sent:neu",), ("sent:pos",)]


def mine_F1(Y, S, seed=0, min_av=MIN_AV):
    cols = [Y[:, j] == 1 for j in range(4)] + [Y[:, j] == 0 for j in range(4)] + [S == k for k in range(3)]
    same = lambda a, l: a[0].split(":")[1] == l
    rules, st = mine(np.stack(cols, 1), F1_ANTS, Y, "F1", seed, min_av, None, same)
    for n, r in enumerate(rules):
        r["rule_id"] = f"L{n+1:02d}"
    return rules, st


def estimate_F3(rules_cfg, qdf, Y):
    """Soft-count confidence for the F3 rules: c = sum a*B / sum a."""
    from src.common import NAME2LAB
    out = []
    for r in rules_cfg:
        r = {**r, "consequent": {**r["consequent"], "label": NAME2LAB.get(r["consequent"]["label"], r["consequent"]["label"])}}
        a = np.prod(qdf[r["antecedent"]].values, 1)
        j = LABELS.index(r["consequent"]["label"]); B = Y[:, j] if not r["consequent"]["negated"] else 1 - Y[:, j]
        c = float((a * B).sum() / max(a.sum(), 1e-8)); pB = float(B.mean())
        ab = a >= 0.5
        out.append({**r, "count": int(ab.sum()), "soft_count": float(a.sum()), "support": float(a.mean()),
                    "confidence": c, "base_rate": pB, "added_value": c - pB, "lift": c / pB,
                    "binary_confidence": float(B[ab].mean()) if ab.any() else None,
                    "weight": float(np.clip((c - pB) / c, 0, 0.5)) if c > 0 else 0.0})
    return out


# ---------------- rule tensors for training / R1 ----------------
def static_antecedents(rules, qdf):
    """N x R antecedent strengths for F2/F3 rules from soft predicates (product t-norm)."""
    if not rules:
        return np.zeros((len(qdf), 0), np.float32)
    return np.stack([np.prod(qdf[r["antecedent"]].values, 1) for r in rules], 1).astype(np.float32)


def rule_arrays(rules):
    cons = np.array([LABELS.index(r["consequent"]["label"]) for r in rules], dtype=np.int64)
    neg = np.array([r["consequent"]["negated"] for r in rules], dtype=bool)
    c = np.array([r["confidence"] for r in rules], dtype=np.float32)
    w = np.array([r["weight"] for r in rules], dtype=np.float32)
    return cons, neg, c, w


def reading(r):
    a = " AND ".join(r["antecedent"])
    b = ("NOT " if r["consequent"]["negated"] else "") + r["consequent"]["label"]
    return f"{a} -> {b}"
