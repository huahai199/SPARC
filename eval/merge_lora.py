import argparse, sys, torch
import torch.nn as nn
from types import SimpleNamespace

p = argparse.ArgumentParser()
p.add_argument("--code-root", required=True)
p.add_argument("--base", required=True)
p.add_argument("--lora", required=True)
p.add_argument("--out", required=True)
p.add_argument("--r", type=int, default=4)
p.add_argument("--mid", type=int, default=128)
p.add_argument("--variant", default="a2")
p.add_argument("--tm-mid", type=int, default=256)
p.add_argument("--tm-heads", type=int, default=4)
p.add_argument("--tm-slots", type=int, default=4)
p.add_argument("--tm-k", type=int, default=2)
p.add_argument("--lora-all", action="store_true")
a = p.parse_args()

sys.path.insert(0, a.code_root)
from clip.model_LORA import build_model_LORA
from clip.attn_blocks import AttnResidualBlock
from clip.text_modules import build_text_module

bk = torch.load(a.base, map_location="cpu")
base = bk.get("state_dict", bk)
base = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in base.items()}
base = {k: v for k, v in base.items() if not k.startswith("attn_mil") and not k.startswith("ot_")}

args = SimpleNamespace(lora_r=a.r, lora_all=a.lora_all, lora_lock_text=False, lora_lock_image=False)
model = build_model_LORA(base, args=args)

# attach the SAME modules used in training
dev = "cpu"
v = model.visual
dim = (getattr(v.layer3[-1].conv3, "conv", v.layer3[-1].conv3)).weight.shape[0]
if a.variant != "a2":
    raise SystemExit(f"unsupported variant: {a.variant}")
v.line_conv = AttnResidualBlock(dim=dim, mid=a.mid, kind="a2", gated=True)
w = model.text_projection.shape[0]
model.text_module = build_text_module("router", dim=w, mid=a.tm_mid, slots=a.tm_slots, heads=a.tm_heads, k=a.tm_k)
model.text_gate = nn.Sequential(nn.Linear(2 * w, 128), nn.GELU(), nn.Linear(128, 1))
model = model.to(dev)

lk = torch.load(a.lora, map_location="cpu")
sd = lk.get("state_dict", lk)
miss, unexp = model.load_state_dict(sd, strict=False)
if unexp:
    raise SystemExit(f"unexpected keys: {unexp[:8]}")
nlora = sum(v.numel() for k, v in sd.items() if "lora" in k)

model.float().eval()  # loralib merges B@A into .weight
full = {k: v for k, v in model.state_dict().items() if "lora" not in k}
nmod = sum(v.numel() for k, v in full.items() if any(s in k for s in ("line_conv", "text_module", "text_gate")))
torch.save({"state_dict": full}, a.out)
print(f"merged -> {a.out}  module_params~{nmod}  lora_params~{nlora}")
