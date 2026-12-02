import torch, torch.nn as nn


class FusionMLP(nn.Module):
    """Shared MLP for every network. Optional 4x4 label-dependency layer (E4, E9), initialised at identity."""
    def __init__(self, d_in, label_dep=False, hid=(512, 256), p=0.2):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, hid[0]), nn.ReLU(), nn.Dropout(p),
                                  nn.Linear(hid[0], hid[1]), nn.ReLU(), nn.Dropout(p))
        self.aff = nn.Linear(hid[1], 4)
        self.sent = nn.Linear(hid[1], 3)
        self.dep = None
        if label_dep:
            self.dep = nn.Linear(4, 4)
            with torch.no_grad():
                self.dep.weight.copy_(torch.eye(4)); self.dep.bias.zero_()

    def forward(self, x):
        h = self.body(x)
        a = self.aff(h)
        if self.dep is not None:
            a = self.dep(a)
        return a, self.sent(h)
