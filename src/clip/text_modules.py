"""Text-side sparse semantic-slot routing inserted before [EOS] pooling."""
import torch
import torch.nn as nn

KINDS = ("router",)


class SparseRouter(nn.Module):
    """Each token routes to its top-k learned entity slots."""

    def __init__(self, dim=1024, mid=256, entities=8, k=2):
        super().__init__()
        self.register_buffer("kind_id", torch.tensor([0]), persistent=True)
        self.register_buffer("topk", torch.tensor([k]), persistent=True)
        self.entities = nn.Parameter(torch.randn(entities, mid) * 0.02)
        self.k = k
        self.inp = nn.Linear(dim, mid)
        self.out = nn.Linear(mid, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, mask):
        p = self.inp(x)
        logits = p @ self.entities.t()
        logits = logits.masked_fill(~mask.unsqueeze(-1), torch.finfo(logits.dtype).min)
        w = torch.softmax(logits, dim=-1)
        idx = w.topk(self.k, dim=-1).indices
        sparse = torch.zeros_like(w).scatter_(-1, idx, 1.0) * w
        agg = torch.einsum("bme,bmk->bek", sparse, p)
        agg = agg / sparse.sum(dim=1).unsqueeze(-1).clamp(min=1e-6)
        return self.out(agg.mean(dim=1))


def build_text_module(kind, dim=1024, mid=256, slots=4, heads=4, k=2):
    if kind != "router":
        raise ValueError(kind)
    return SparseRouter(dim=dim, mid=mid, entities=max(4, slots * 2), k=k)


def infer_config(state_dict, prefix="text_module."):
    if prefix + "kind_id" not in state_dict:
        return None
    mid = int(state_dict[prefix + "inp.weight"].shape[0])
    dim = int(state_dict[prefix + "inp.weight"].shape[1])
    slots = int(state_dict[prefix + "entities"].shape[0]) // 2
    k = int(state_dict[prefix + "topk"].item()) if prefix + "topk" in state_dict else 2
    return {"kind": "router", "dim": dim, "mid": mid, "slots": slots, "heads": 4, "k": k}
