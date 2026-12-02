"""R1: rule-only noisy-OR model over F2 + F3 rules.

P(B|x) = [1 - (1 - w0) prod_{r in R+} (1 - w_r a_r(x))] * prod_{r in R-} (1 - v_r a_r(x))
w0, w_r, v_r in [0, 1] (sigmoid-parameterised), fitted by BCE on the training split.
Trace for x: every rule with (learned weight) * a_r(x) > 0.05.
"""
import numpy as np, torch
from src.common import LABELS


class NoisyOR:
    def __init__(self, rules):
        self.rules = rules
        self.params = {}

    def fit(self, A, Y, steps=600, lr=0.05, seed=0):
        torch.manual_seed(seed)
        A = torch.as_tensor(A, dtype=torch.float32); Y = torch.as_tensor(Y, dtype=torch.float32)
        for j, l in enumerate(LABELS):
            pos = [k for k, r in enumerate(self.rules) if r["consequent"]["label"] == l and not r["consequent"]["negated"]]
            neg = [k for k, r in enumerate(self.rules) if r["consequent"]["label"] == l and r["consequent"]["negated"]]
            y = Y[:, j]; base = float(y.mean().clamp(0.02, 0.98))
            b0 = torch.tensor(float(np.log(base / (1 - base))), dtype=torch.float32, requires_grad=True)
            tp = torch.full((len(pos),), -1.5, requires_grad=True)
            tn = torch.full((len(neg),), -1.5, requires_grad=True)
            opt = torch.optim.Adam([b0, tp, tn], lr=lr)
            for _ in range(steps):
                p = self._prob(A, pos, neg, b0, tp, tn).clamp(1e-6, 1 - 1e-6)
                loss = torch.nn.functional.binary_cross_entropy(p, y)
                opt.zero_grad(); loss.backward(); opt.step()
            self.params[l] = dict(pos=pos, neg=neg, w0=float(torch.sigmoid(b0)),
                                  w=torch.sigmoid(tp).detach().numpy(), v=torch.sigmoid(tn).detach().numpy())
        return self

    @staticmethod
    def _prob(A, pos, neg, b0, tp, tn):
        w0 = torch.sigmoid(b0)
        keep = (1 - w0) * torch.prod(1 - torch.sigmoid(tp)[None, :] * A[:, pos], 1) if pos else (1 - w0).expand(A.shape[0])
        p = 1 - keep
        if neg:
            p = p * torch.prod(1 - torch.sigmoid(tn)[None, :] * A[:, neg], 1)
        return p

    def predict(self, A):
        A = np.asarray(A, dtype=np.float64); out = np.zeros((len(A), 4))
        for j, l in enumerate(LABELS):
            pr = self.params[l]
            keep = (1 - pr["w0"]) * (np.prod(1 - pr["w"][None, :] * A[:, pr["pos"]], 1) if pr["pos"] else 1.0)
            p = 1 - keep
            if pr["neg"]:
                p = p * np.prod(1 - pr["v"][None, :] * A[:, pr["neg"]], 1)
            out[:, j] = p
        return out

    def trace(self, a_row, thr=0.05):
        items = []
        for l in LABELS:
            pr = self.params[l]
            for k, wk in zip(pr["pos"], pr["w"]):
                if wk * a_row[k] > thr: items.append((self.rules[k]["rule_id"], l, "+", float(wk * a_row[k])))
            for k, vk in zip(pr["neg"], pr["v"]):
                if vk * a_row[k] > thr: items.append((self.rules[k]["rule_id"], l, "-", float(vk * a_row[k])))
        return items

    def export(self):
        return {l: {"w0": p["w0"], "pos": [[self.rules[k]["rule_id"], float(w)] for k, w in zip(p["pos"], p["w"])],
                    "neg": [[self.rules[k]["rule_id"], float(v)] for k, v in zip(p["neg"], p["v"])]}
                for l, p in self.params.items()}
