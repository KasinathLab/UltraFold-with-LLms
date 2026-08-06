"""eva_backbone.py — load GENTEL-Lab/EVA (long-context RNA MoE LM) on a single GPU and
expose a frozen per-token embedder for compare_backbones.py / train_probe.py.

EVA ships as raw `model_weights.pt` in MegaBlocks *grouped* MoE format with no AutoModel
and an unfinished eager remap. To avoid the fragile MegaBlocks/flash-attn kernel stack we:
  * stub `megablocks` so EVA's modeling imports cleanly (the eager path never calls it),
  * reimplement the grouped dMoE forward in plain PyTorch (GroupedMoE) with parameters
    named to match the checkpoint EXACTLY (verified: 0 missing / 0 unexpected keys, real-RNA
    perplexity at the nucleotide-entropy floor), and
  * use EVA's SDPA attention (flash->SDPA->manual fallback; no flash_attn needed).

EVA is a decoder-only (causal) model with an 8,192-token context, so our longest RNA
(2,968 nt) is embedded in ONE pass -- no windowing. Embeddings are left-context-only
(causal), which is weaker for base-pairing than a bidirectional encoder; the probe head
reveals whether the 8k-context reach outweighs that.

Vendored model code: rna-benchmarking/third_party/eva (Apache-2.0).
"""
from __future__ import annotations
import os, sys, types
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "third_party"))
EVA_HF = "GENTEL-Lab/EVA"
_CACHE = {}


def _stub_megablocks():
    if "megablocks" in sys.modules:
        return

    def mk(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    mb = mk("megablocks")
    lay = mk("megablocks.layers")
    mk("megablocks.layers.moe", clear_load_balancing_loss=lambda *a, **k: None,
       batched_load_balancing_loss=lambda *a, **k: 0.0)
    class _dMoE:  # noqa: E701  (dummy for isinstance checks)
        ...
    mk("megablocks.layers.dmoe", dMoE=_dMoE)
    class _Args:
        def __init__(self, **k):
            pass
    mk("megablocks.layers.arguments", Arguments=_Args)
    mk("megablocks.layers.common")
    mb.layers = lay
    for s in ("moe", "dmoe", "arguments", "common"):
        setattr(lay, s, sys.modules[f"megablocks.layers.{s}"])


class GroupedMoE(nn.Module):
    """Plain-PyTorch equivalent of EVA's MegaBlocks grouped dMoE (softmax top-k 'switch'
    routing, normalize_expert_weights=1). Param names match the checkpoint:
    moe_layer.moe_layer.{experts.mlp.w1, experts.mlp.w2[, .v1], router.layer.weight}."""

    def __init__(self, config, **kw):
        super().__init__()
        from transformers.activations import ACT2FN
        self.E, self.k = config.num_experts, config.num_experts_per_tok
        self.D, self.ffn = config.hidden_size, config.intermediate_size
        self.act = ACT2FN[config.hidden_act]
        self.gated = config.gated_mlp
        inner, experts, mlp = nn.Module(), nn.Module(), nn.Module()
        mlp.w1 = nn.Parameter(torch.zeros(self.E * self.ffn, self.D))
        mlp.w2 = nn.Parameter(torch.zeros(self.E * self.ffn, self.D))
        if self.gated:
            mlp.v1 = nn.Parameter(torch.zeros(self.E * self.ffn, self.D))
        experts.mlp = mlp
        router = nn.Module()
        router.layer = nn.Linear(self.D, self.E, bias=False)
        inner.experts, inner.router = experts, router
        self.moe_layer = inner

    def forward(self, hs):
        B, L, D = hs.shape
        x = hs.reshape(-1, D)
        rl = self.moe_layer.router.layer(x)
        w = F.softmax(rl, dim=-1, dtype=torch.float32)
        tw, ti = torch.topk(w, self.k, dim=-1)
        tw = (tw / tw.sum(-1, keepdim=True)).to(x.dtype)
        w1 = self.moe_layer.experts.mlp.w1.view(self.E, self.ffn, D)
        w2 = self.moe_layer.experts.mlp.w2.view(self.E, self.ffn, D)
        v1 = self.moe_layer.experts.mlp.v1.view(self.E, self.ffn, D) if self.gated else None
        out = torch.zeros_like(x)
        for e in range(self.E):
            idx, slot = (ti == e).nonzero(as_tuple=True)
            if idx.numel() == 0:
                continue
            xe = x[idx]
            h = self.act(xe @ w1[e].T)
            if self.gated:
                h = h * (xe @ v1[e].T)
            oe = (h @ w2[e]) * tw[idx, slot].unsqueeze(-1)
            out.index_add_(0, idx, oe.to(out.dtype))
        return out.reshape(B, L, D), rl


def load_eva(size="EVA_1.4B_CLM", device="cuda"):
    """Return (model, tokenizer, hidden_size) for one EVA checkpoint, cached per (size, device)."""
    key = (size, str(device))
    if key in _CACHE:
        return _CACHE[key]
    import json
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    _stub_megablocks()
    import eva.moe as evamoe
    from eva.config import EvaConfig
    from eva.causal_lm import EvaForCausalLM
    evamoe.MOE_CLASSES.setdefault("eager_grouped", GroupedMoE)

    cfg = EvaConfig(**json.load(open(hf_hub_download(EVA_HF, f"{size}/config.json"))))
    cfg.moe_implementation = "eager_grouped"
    cfg.gradient_checkpointing = False
    print(f"[eva] building {size} (hidden={cfg.hidden_size}, layers={cfg.num_hidden_layers}, "
          f"ctx={cfg.max_position_embeddings}, experts={cfg.num_experts})", flush=True)
    model = EvaForCausalLM(cfg)
    sd = torch.load(hf_hub_download(EVA_HF, f"{size}/model_weights.pt"), map_location="cpu", weights_only=False)
    rep = model.load_state_dict(sd, strict=False)
    miss = [k for k in rep.missing_keys if "rotary" not in k and "inv_freq" not in k]
    assert not miss and not rep.unexpected_keys, f"EVA load key mismatch: missing={miss[:5]} unexpected={rep.unexpected_keys[:5]}"
    model = model.to(device)
    if str(device).startswith("cuda"):
        model = model.to(torch.bfloat16)
    model.eval()
    tok = Tokenizer.from_file(hf_hub_download(EVA_HF, f"{size}/tokenizer.json"))
    _CACHE[key] = (model, tok, cfg.hidden_size)
    return _CACHE[key]


def make_eva_embedder(size="EVA_1.4B_CLM", device="cuda"):
    """Return (embed_fn, hidden_size). embed_fn(seq) -> (L, hidden) per-residue hidden states
    from the final layer (causal; whole sequence in one 8k-context pass)."""
    model, tok, dim = load_eva(size, device)

    def embed(seq):
        ids = tok.encode(seq, add_special_tokens=False).ids   # char-level -> one id per residue
        x = torch.tensor([ids], device=device)
        L = x.shape[1]
        pos = torch.arange(L, device=device).unsqueeze(0)
        sid = torch.zeros_like(x)
        ac = torch.amp.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") \
            else _nullctx()
        with torch.no_grad(), ac:
            out = model(input_ids=x, position_ids=pos, sequence_ids=sid, output_hidden_states=True)
        h = out.hidden_states[-1][0].float()                  # (L, hidden)
        return h[:len(seq)]

    return embed, dim


def _nullctx():
    import contextlib
    return contextlib.nullcontext()
