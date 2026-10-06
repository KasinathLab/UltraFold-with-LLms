"""lora_dgrna.py — inject LoRA adapters into the frozen DGRNA backbone so a per-family
partial-unfreeze can raise the representation ceiling E0 identified (SRP: ~30% of true pairs
invisible to the frozen features, calibration exhausted). Backbone weights stay frozen; only the
low-rank A/B adapters (and the probe head, trained separately) receive gradients.

Targets the projection Linears: Mamba2 mixer.in_proj / mixer.out_proj (48), the RoPE attention
Wqkv / out_proj (2), and the forward/backward-combining hidden_fc (12). ~3M params @ r=16,
~6M @ r=32. Usage:
    model, alphabet, dim = load_dgrna(device)
    lora_params = inject_lora(model, r=32, alpha=64)   # freezes base, returns trainable A/B params
    # forward WITH grad (no torch.no_grad); autocast bf16; loss.backward() updates lora_params + head
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Default = attention (Wqkv + out_proj, both under attn_layers.*) + the 12 hidden_fc combiners.
# These use normal nn.Linear calls, so LoRA works WITHOUT disabling Mamba2's fast fused path
# (grad still flows to them through the fused SSM backward). Add "mixer.in_proj"/"mixer.out_proj"
# to also adapt the SSM cores, but that forces the slow non-fused path (~10x).
DEFAULT_TARGETS = ("attn_layers", "hidden_fc")


class LoRALinear(nn.Module):
    """Wrap a frozen nn.Linear: y = base(x) + (alpha/r) * (x A^T) B^T.  A: (r,in)  B: (out,r)."""
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        in_f, out_f = base.in_features, base.out_features
        # LoRA params in fp32 for stable optimisation under bf16 autocast
        self.lora_A = nn.Parameter(torch.zeros(r, in_f, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))   # A ~ small, B = 0 -> ΔW starts at 0
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        base_out = self.base(x)
        xf = self.drop(x).to(torch.float32)
        delta = F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(base_out.dtype)


def _match(name: str, targets) -> bool:
    return any(t in name for t in targets)


def inject_lora(model, r: int = 32, alpha: float = 64.0, dropout: float = 0.0,
                targets=DEFAULT_TARGETS, verbose: bool = True):
    """Replace matching nn.Linear modules with LoRALinear in-place; freeze everything else.
    Returns the list of trainable LoRA parameters."""
    # freeze the whole backbone first
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = 0
    # collect (parent_module, attr_name, full_name) for target Linears
    to_wrap = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and _match(name, targets) and "lm_head" not in name:
            to_wrap.append(name)
    name_set = set(to_wrap)
    modules = dict(model.named_modules())
    for full in to_wrap:
        parent_name, _, attr = full.rpartition(".")
        parent = modules[parent_name] if parent_name else model
        base = getattr(parent, attr)
        if isinstance(base, nn.Linear):
            setattr(parent, attr, LoRALinear(base, r=r, alpha=alpha, dropout=dropout).to(
                base.weight.device))
            replaced += 1
    # Only if we wrapped a Mamba2 mixer's out_proj: its fused path (use_mem_eff_path=True) reads
    # out_proj.weight DIRECTLY, bypassing the wrapper, so disable the fused path (slow but correct).
    # With the default attn+hidden_fc targets we wrap NO mamba out_proj, so the fast fused path
    # stays on and grad still reaches the wrapped layers through the fused SSM backward.
    n_eff = 0
    if any("mixer.out_proj" in n for n in to_wrap):
        for m in model.modules():
            if hasattr(m, "use_mem_eff_path") and m.use_mem_eff_path:
                m.use_mem_eff_path = False; n_eff += 1
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad]
    n_lora = sum(p.numel() for p in lora_params)
    if verbose:
        print(f"[lora] wrapped {replaced} Linear layers (r={r} alpha={alpha}); "
              f"disabled fused path on {n_eff} Mamba2 mixers; trainable LoRA params = {n_lora/1e6:.2f}M", flush=True)
    return lora_params


def lora_state_dict(model):
    """Only the LoRA A/B tensors (small checkpoint)."""
    return {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}


def load_lora_state_dict(model, sd):
    own = dict(model.named_parameters())
    with torch.no_grad():
        for n, t in sd.items():
            if n in own:
                own[n].copy_(t.to(own[n].device, own[n].dtype))
