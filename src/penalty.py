"""Rule penalty with detached antecedents.

l_r(x) = a_r(x) * max(0, c_r - pi_r(x))^2,  pi_r = p_B or 1 - p_B for a negated consequent.
L_rule = sum_r w_r mean_x l_r(x) / (sum_r w_r + eps)
F2/F3 antecedents come from q(x) (constants). F1 antecedents are the network's own
probabilities, detached so that a rule cannot be satisfied by lowering p(A).
"""
import torch
from src.common import LABELS

EPS = 1e-8


class RulePenalty:
    def __init__(self, static_rules, A_static, f1_rules, device, pos_weight=None):
        """pos_weight (4,) if the affect loss is class-weighted: rule confidences, estimated on the natural
        label distribution, are mapped onto the network's reweighted probability scale by multiplying the
        odds of the positive class by pos_weight (prior shift). Without this, the penalty compares
        probabilities on two different scales."""
        rules = list(static_rules) + list(f1_rules)
        self.n_static = len(static_rules)
        self.R = len(rules)
        if self.R == 0:
            return
        self.cons = torch.tensor([LABELS.index(r["consequent"]["label"]) for r in rules], device=device)
        self.neg = torch.tensor([r["consequent"]["negated"] for r in rules], device=device)
        c = torch.tensor([r["confidence"] for r in rules], dtype=torch.float32, device=device)
        if pos_weight is not None:
            pw = torch.as_tensor(pos_weight, dtype=torch.float32, device=device)[self.cons]
            pB = torch.where(self.neg, 1 - c, c)                       # P(B=1 | A) on the natural scale
            pB = pB * pw / (pB * pw + (1 - pB))                         # reweighted scale
            c = torch.where(self.neg, 1 - pB, pB)
        self.c = c
        self.w = torch.tensor([r["weight"] for r in rules], dtype=torch.float32, device=device)
        self.A_static = torch.as_tensor(A_static, dtype=torch.float32, device=device)   # N_all x n_static
        self.f1 = []
        for r in f1_rules:
            kind, what = r["antecedent"][0].split(":")
            self.f1.append((kind, LABELS.index(what) if kind in ("lab", "not") else ["neg", "neu", "pos"].index(what)))

    def antecedents(self, idx, p, sent_prob):
        parts = []
        if self.n_static:
            parts.append(self.A_static[idx])
        if self.f1:
            cols = []
            for kind, j in self.f1:
                if kind == "lab": cols.append(p[:, j])
                elif kind == "not": cols.append(1 - p[:, j])
                else: cols.append(sent_prob[:, j])
            parts.append(torch.stack(cols, 1))
        return torch.cat(parts, 1).detach()

    def __call__(self, idx, p, sent_prob):
        if self.R == 0:
            return p.new_zeros(())
        a = self.antecedents(idx, p, sent_prob)
        pi = p[:, self.cons]
        pi = torch.where(self.neg[None, :], 1 - pi, pi)
        l = a * torch.clamp(self.c[None, :] - pi, min=0) ** 2
        return (self.w * l.mean(0)).sum() / (self.w.sum() + EPS)
