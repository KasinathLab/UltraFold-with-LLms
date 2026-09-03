"""dgrna_backbone.py — load DGRNA (bidirectional attention-Mamba2 RNA foundation model)
on a single GPU and expose a frozen per-residue embedder for compare_backbones.py /
train_probe.py.

DGRNA (Yuan, Chen & Pan, bioRxiv 2024.10.31.621427; repo github.com/TimothyChen225/DGRNA)
is a ~100M-param RNA encoder: 12 bidirectional Mamba2 blocks (separate forward + backward
Mamba2 stacks, concatenated -> Linear(2d->d)) + one RoPE multi-head-attention layer; hidden
768; bidirectional, so unlike EVA it reads RNA in both directions (better for base pairing).
Trained context ~2048 nt; Mamba2 SSM backbone is linear-complexity.

Loading notes (the upstream repo is rough):
  * The vendored package (third_party/DGRNA) needed its __init__ patched: upstream imports
    mamba2_pretrained1/2/3 which were never released. Only mamba2_pretrained ships.
  * mamba-ssm 2.2.6's import chain pulls transformers names (GreedySearchDecoderOnlyOutput,
    SampleDecoderOnlyOutput) that newer transformers (5.x) removed. We never use mamba's
    generation utilities, so we stub those names into transformers.generation before import.
  * Weights: rna_mamba2_L24() loads from torch hub cache file
    ~/.cache/torch/hub/checkpoints/checkpoint_best_100M.pt. The shipped loader's URL actually
    points at RNA-FM, but torch.hub uses the cached file if present, so we place DGRNA's
    checkpoint there (per the repo README) and it loads DGRNA, not RNA-FM.

Requires CUDA (mamba-ssm triton kernels + flash-attn); runs in bf16.
"""
from __future__ import annotations
import os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "third_party"))
_CACHE = {}


def _patch_runtime():
    """Two version-skew shims so the DGRNA dependency stack imports/runs on this box
    (transformers 5.x + torch 2.5.1):

    1) mamba-ssm 2.2.6's utils/generation.py does `from transformers.generation import
       GreedySearchDecoderOnlyOutput, SampleDecoderOnlyOutput, TextStreamer` -- the first two
       were removed in transformers 5.x. We never call mamba's GenerationMixin, so stub them.
    2) flash-attn 2.8.3's triton rotary calls `torch.library.wrap_triton(kernel)[grid](...)`;
       wrap_triton only exists in torch >= 2.6. In eager mode it is a no-op wrapper, so
       `kernel[grid](...)` launches the triton kernel exactly the same -> shim to identity."""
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


def load_dgrna(device="cuda", fresh=False):
    """Return (model, alphabet, hidden_size=768), cached per device unless fresh=True. bf16 on CUDA."""
    key = str(device)
    if not fresh and key in _CACHE:
        return _CACHE[key]
    if not str(device).startswith("cuda"):
        raise RuntimeError("DGRNA requires CUDA (mamba-ssm triton kernels + flash-attn).")
    ckpt = os.path.expanduser("~/.cache/torch/hub/checkpoints/checkpoint_best_100M.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(
            f"DGRNA checkpoint not found at {ckpt}. Download checkpoint_best_100M.pt from the "
            "repo's Google Drive and place it there.")
    _patch_runtime()
    import DGRNA  # vendored: third_party/DGRNA
    print("[dgrna] loading rna_mamba2_L24 from", ckpt, flush=True)
    model, alphabet, _ = DGRNA.mamba2_pretrained.rna_mamba2_L24()
    model = model.to(device).to(torch.bfloat16).eval()
    dim = model.backbone.embedding.weight.shape[1]
    print(f"[dgrna] loaded: hidden={dim}, "
          f"fwd_layers={len(model.backbone.forward_layers)} (bidirectional)", flush=True)
    _CACHE[key] = (model, alphabet, dim)
    return _CACHE[key]


def make_dgrna_embedder(device="cuda"):
    """Return (embed_fn, hidden_size). embed_fn(seq) -> (L, 768) per-residue hidden states
    (final norm_f output), special tokens stripped. Bidirectional; whole sequence one pass."""
    model, alphabet, dim = load_dgrna(device)
    batch_converter = alphabet.get_batch_converter()

    def embed(seq):
        s = seq.upper().replace("T", "U")
        _, _, toks = batch_converter([("x", s)])      # [cls] + residues + [eos]
        toks = toks.to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(toks)                          # (1, L+2, 768)
        h = out[0].float()
        return h[1:1 + len(s)]                         # (L, 768), drop cls/eos

    return embed, dim
