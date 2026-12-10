"""Image-side A2 attention residual block inserted before layer4."""
import torch
import torch.nn as nn


class DoubleAttention(nn.Module):
    """A2-Nets aggregate-and-redistribute operator."""

    def __init__(self, in_channels, c_m=128, c_n=128):
        super().__init__()
        self.c_m, self.c_n = c_m, c_n
        self.convA = nn.Conv2d(in_channels, c_m, 1)
        self.convB = nn.Conv2d(in_channels, c_n, 1)
        self.convV = nn.Conv2d(in_channels, c_n, 1)
        self.conv_reconstruct = nn.Conv2d(c_m, in_channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        tmpA = self.convA(x).view(b, self.c_m, -1)
        attn_maps = torch.softmax(self.convB(x).view(b, self.c_n, -1), dim=-1)
        attn_vecs = torch.softmax(self.convV(x).view(b, self.c_n, -1), dim=-1)
        g = torch.bmm(tmpA, attn_maps.permute(0, 2, 1))
        z = g.matmul(attn_vecs).view(b, self.c_m, h, w)
        return self.conv_reconstruct(z)


ATTN_KINDS = ("a2",)


class _ResGate(nn.Module):
    """Per-sample scalar gate on the residual, initialised close to 1."""

    def __init__(self, dim, hidden=128, bias=4.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.normal_(self.net[2].weight, std=1e-3)
        nn.init.constant_(self.net[2].bias, bias)

    def forward(self, pooled):
        return torch.sigmoid(self.net(pooled))


class AttnResidualBlock(nn.Module):
    def __init__(self, dim=1024, mid=128, kind="a2", gated=False):
        super().__init__()
        assert kind == "a2", kind
        self.kind = kind
        self.register_buffer("kind_id", torch.tensor([0]), persistent=True)
        self.down = nn.Sequential(
            nn.Conv2d(dim, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.module = DoubleAttention(mid, c_m=mid, c_n=mid)
        self.up = nn.Conv2d(mid, dim, 1, bias=False)
        nn.init.zeros_(self.up.weight)
        self.gamma = nn.Parameter(torch.ones(1))
        self.res_scale = 1.0
        self.gate = _ResGate(dim) if gated else None
        if gated:
            self.register_buffer("has_gate", torch.tensor([1]), persistent=True)

    def forward(self, x):
        delta = self.up(self.module(self.down(x)))
        if self.gate is not None:
            delta = self.gate(x.mean(dim=(2, 3))).view(-1, 1, 1, 1) * delta
        return x + self.res_scale * self.gamma * delta


def infer_config(state_dict, prefix="visual.line_conv."):
    key = prefix + "kind_id"
    if key not in state_dict:
        return None
    mid = int(state_dict[prefix + "down.0.weight"].shape[0])
    dim = int(state_dict[prefix + "up.weight"].shape[0])
    return {"dim": dim, "mid": mid, "kind": "a2", "gated": prefix + "has_gate" in state_dict}
