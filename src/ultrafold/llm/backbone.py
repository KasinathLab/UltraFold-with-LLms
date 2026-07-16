"""backbone.py — load the frozen DGRNA RNA foundation model and expose a
per-residue embedder.

DGRNA (Yuan, Chen & Pan, bioRxiv 2024.10.31.621427; https://github.com/TimothyChen225/DGRNA)
is a ~100M-param RNA encoder: 12 bidirectional Mamba2 blocks (separate forward +
backward Mamba2 stacks, concatenated -> Linear(2d->d)) + one RoPE multi-head-attention
layer; hidden 768; ~2,048-nt trained context. Bidirectional reading (both 5'->3' and
3'->5') is what makes it strong for base pairing.

DGRNA IS A DEPENDENCY, NOT VENDORED HERE (it has its own license). To use this track:
  1. Install the DGRNA package so `import DGRNA` works — e.g. clone
     https://github.com/TimothyChen225/DGRNA and put it on PYTHONPATH, or set the
     DGRNA_PATH environment variable to the checkout directory.
  2. Place the DGRNA checkpoint at
     ~/.cache/torch/hub/checkpoints/checkpoint_best_100M.pt (from the DGRNA repo's
     released weights).
See src/ultrafold/llm/README.md for details.

Requires CUDA (mamba-ssm triton kernels + flash-attn); runs in bf16.
"""
from __future__ import annotations

import os
import sys

import torch

_CACHE = {}


def _import_dgrna():
    """Import the external DGRNA package, honoring an optional DGRNA_PATH env var."""
    dgrna_path = os.environ.get("DGRNA_PATH")
    if dgrna_path and dgrna_path not in sys.path:
        sys.path.insert(0, dgrna_path)
    try:
        import DGRNA  # noqa: F401  (external dependency; see module docstring)
        return DGRNA
    except ImportError as e:
        raise ImportError(
            "The DGRNA package is required for the LLM folding track but is not "
            "importable. Clone https://github.com/TimothyChen225/DGRNA and put it on "
            "PYTHONPATH, or set DGRNA_PATH to the checkout directory. "
            "(DGRNA is not bundled with UltraFold — it has its own license.)"
        ) from e


def _patch_runtime():
    """Two version-skew shims so the DGRNA dependency stack imports/runs on modern
    torch/transformers:

    1) mamba-ssm's utils/generation.py imports GreedySearchDecoderOnlyOutput /
       SampleDecoderOnlyOutput from transformers.generation, removed in transformers
       5.x. We never call mamba's GenerationMixin, so stub them.
    2) flash-attn's triton rotary calls torch.library.wrap_triton(kernel)[grid](...);
       wrap_triton only exists in torch >= 2.6. In eager mode it is a no-op wrapper,
       so shim it to identity."""
    import transformers.generation as tg
    for nm in ("GreedySearchDecoderOnlyOutput", "SampleDecoderOnlyOutput",
               "GreedySearchEncoderDecoderOutput", "SampleEncoderDecoderOutput",
               "BeamSearchDecoderOnlyOutput", "BeamSearchEncoderDecoderOutput",
               "BeamSampleDecoderOnlyOutput", "BeamSampleEncoderDecoderOutput"):
        if not hasattr(tg, nm):
            setattr(tg, nm, type(nm, (), {}))
    import torch.library as tlib
    if not hasattr(tlib, "wrap_triton"):
        tlib.wrap_triton = lambda fn: fn


def load_dgrna(device="cuda"):
    """Return (model, alphabet, hidden_size=768), cached per device. bf16 on CUDA."""
    key = str(device)
    if key in _CACHE:
        return _CACHE[key]
    if not str(device).startswith("cuda"):
        raise RuntimeError("DGRNA requires CUDA (mamba-ssm triton kernels + flash-attn).")
    ckpt = os.path.expanduser("~/.cache/torch/hub/checkpoints/checkpoint_best_100M.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(
            f"DGRNA checkpoint not found at {ckpt}. Download checkpoint_best_100M.pt "
            "from the DGRNA repo's released weights and place it there.")
    _patch_runtime()
    DGRNA = _import_dgrna()
    print("[dgrna] loading rna_mamba2_L24 from", ckpt, flush=True)
    model, alphabet, _ = DGRNA.mamba2_pretrained.rna_mamba2_L24()
    model = model.to(device).to(torch.bfloat16).eval()
    dim = model.backbone.embedding.weight.shape[1]
    print(f"[dgrna] loaded: hidden={dim}, "
          f"fwd_layers={len(model.backbone.forward_layers)} (bidirectional)", flush=True)
    _CACHE[key] = (model, alphabet, dim)
    return _CACHE[key]


def make_dgrna_embedder(device="cuda"):
    """Return (embed_fn, hidden_size). embed_fn(seq) -> (L, 768) per-residue hidden
    states (final norm_f output), special tokens stripped. Bidirectional; whole
    sequence in one pass."""
    model, alphabet, dim = load_dgrna(device)
    batch_converter = alphabet.get_batch_converter()

    def embed(seq):
        s = seq.upper().replace("T", "U")
        _, _, toks = batch_converter([("x", s)])  # [cls] + residues + [eos]
        toks = toks.to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(toks)  # (1, L+2, 768)
        h = out[0].float()
        return h[1:1 + len(s)]  # (L, 768), drop cls/eos

    return embed, dim
