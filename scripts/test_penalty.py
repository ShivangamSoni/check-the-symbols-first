"""Unit tests: penalty is zero when pi >= c, positive otherwise, and F1 antecedents carry no gradient."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.penalty import RulePenalty

r_pos = {"consequent": {"label": "sar", "negated": False}, "confidence": 0.8, "weight": 0.2, "antecedent": ["x"]}
r_neg = {"consequent": {"label": "mot", "negated": True}, "confidence": 0.7, "weight": 0.1, "antecedent": ["x"]}
A = torch.ones(4, 2)
pen = RulePenalty([r_pos, r_neg], A, [], "cpu")
idx = torch.arange(4)
p = torch.tensor([[0.5, 0.9, 0.5, 0.2]] * 4)       # p_sar=0.9>=0.8, 1-p_mot=0.8>=0.7
assert pen(idx, p, torch.ones(4, 3) / 3).item() == 0.0
p2 = torch.tensor([[0.5, 0.6, 0.5, 0.5]] * 4, requires_grad=True)
l = pen(idx, p2, torch.ones(4, 3) / 3)
exp = (0.2 * 0.2 ** 2 + 0.1 * 0.2 ** 2) / 0.3
assert abs(l.item() - exp) < 1e-6, (l.item(), exp)
l.backward()
assert p2.grad[0, 1] < 0 and p2.grad[0, 3] > 0     # raise p_sar, lower p_mot
# F1 rule: antecedent from network prob must be detached
f1 = {"consequent": {"label": "off", "negated": False}, "confidence": 0.9, "weight": 0.3, "antecedent": ["lab:hum"]}
pen = RulePenalty([], torch.zeros(4, 0), [f1], "cpu")
p3 = torch.tensor([[0.7, 0.5, 0.2, 0.5]] * 4, requires_grad=True)
pen(idx, p3, torch.ones(4, 3) / 3).backward()
assert p3.grad[0, 0] == 0 and p3.grad[0, 2] < 0
print("penalty tests passed")
# prior-shift of confidences under pos_weight: c=0.8, w=0.25 -> odds 4*0.25=1 -> 0.5
r = {"consequent": {"label": "hum", "negated": False}, "confidence": 0.8, "weight": 0.2, "antecedent": ["x"]}
rn = {"consequent": {"label": "hum", "negated": True}, "confidence": 0.2, "weight": 0.2, "antecedent": ["x"]}
pen = RulePenalty([r, rn], torch.ones(4, 2), [], "cpu", pos_weight=torch.tensor([0.25, 1, 1, 1.]))
assert torch.allclose(pen.c, torch.tensor([0.5, 0.5])), pen.c
print("prior-shift test passed")
