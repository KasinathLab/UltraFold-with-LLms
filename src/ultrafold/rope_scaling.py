"""rope_scaling.py — inference-time RoPE context extension for RiNALMo.

RiNALMo-giga uses rotary position embeddings (RoPE; head_dim=64, base=10000,
`position_embedding_type="rotary"`). Its secondary-structure head was fine-tuned on
short, <=~200 nt effective bpRNA-1m windows, so at 400+ nt the rotary *phases* fall
outside the range the head ever optimized for and local pairing calibration degrades
(empirically: long/xl tiers prefer window <=200, larger windows hurt). These helpers
rescale the rotary phases at inference -- weights FROZEN -- so larger windows, and
thus longer-range base pairs, stay inside a trained phase regime.

Three schemes, all reversible (`reset_rope(model)` restores the trained defaults):

  * linear : Position Interpolation (Chen et al., 2023). Divide every position by
             `factor` (RotaryEmbedding implements this via its `scale`:
             freqs = outer(t, inv_freq) / scale). Cheapest; uniformly compresses all
             frequencies, so it dulls the high-frequency dims that encode local detail.
  * ntk    : NTK-aware base scaling. Raise the rotary base so low-frequency dims
             stretch (longer reach) while high-frequency dims are ~preserved (local
             detail kept): base' = base * factor ** (dim / (dim - 2)).
  * yarn   : YaRN (Peng et al., 2023). NTK-by-parts: interpolate only the low-freq
             dims (wavelength > original context), keep the high-freq dims, linear
             ramp between, plus an attention temperature (mscale) folded into cos/sin.

`factor` is the context-extension ratio (target_len / original_max_position, e.g.
2.0 to go 1024 -> ~2048). Apply AFTER the model is on its device.

IMPLEMENTATION NOTE: RiNALMo loads under transformers-v5 meta-init, so the rotary
`inv_freq` buffer can stay on the META device until the first forward re-registers it
(RotaryEmbedding.forward does this while `_initialized` is False). We therefore NEVER
read or clone `inv_freq` for the linear/ntk/none paths -- we only set `base`/`scale`
and leave `_initialized=False` so the model's own forward recomputes inv_freq from
`base`. Only YaRN needs a hand-built per-dim inv_freq; it is computed from the model's
real parameter device/dtype (never the meta buffer) and pinned with `_initialized=True`.

Import-light (torch + stdlib) so the window-sweep harness can reach it through the
loaded engine (`uf.configure_rinalmo_rope`).
"""
from __future__ import annotations

import math
import types

import torch


def _is_rotary_module(m) -> bool:
    """Duck-type a multimolecule RotaryEmbedding without importing the class (the engine
    is loaded via spec_from_file_location, so we avoid a hard import dependency)."""
    return (
        type(m).__name__ == "RotaryEmbedding"
        and hasattr(m, "base")
        and hasattr(m, "scale")
        and hasattr(m, "embedding_dim")
    )


def iter_rotary_modules(model):
    for m in model.modules():
        if _is_rotary_module(m):
            yield m


def _clear_cache(r) -> None:
    r._seq_len_cached = None
    r._cos_cached = None
    r._sin_cached = None


def _restore_method(r) -> None:
    """Drop any per-instance `_update_cos_sin_tables` override (YaRN), restoring the
    class implementation."""
    r.__dict__.pop("_update_cos_sin_tables", None)


# ---- YaRN (NTK-by-parts + attention temperature) -----------------------------
def _yarn_correction_range(beta_fast, beta_slow, dim, base, max_pos):
    def correction_dim(num_rotations):
        return (dim * math.log(max_pos / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

    low = math.floor(correction_dim(beta_fast))
    high = math.ceil(correction_dim(beta_slow))
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp(low, high, size):
    if low == high:
        high += 0.001
    ramp = (torch.arange(size, dtype=torch.float32) - low) / (high - low)
    return torch.clamp(ramp, 0.0, 1.0)


def _yarn_inv_freq(dim, base, factor, max_pos, beta_fast, beta_slow):
    """Per-dim inv_freq (float32): interpolate low-freq dims, keep high-freq dims, ramp."""
    exponent = torch.arange(0, dim, 2, dtype=torch.float32) / dim
    inv_freq_extrap = 1.0 / (base ** exponent)          # high-freq: extrapolate (unchanged)
    inv_freq_interp = inv_freq_extrap / factor          # low-freq: interpolate
    low, high = _yarn_correction_range(beta_fast, beta_slow, dim, base, max_pos)
    extrap_factor = 1.0 - _yarn_linear_ramp(low, high, dim // 2)   # 1 on dims we keep
    return inv_freq_interp * (1.0 - extrap_factor) + inv_freq_extrap * extrap_factor


def _yarn_mscale(factor: float) -> float:
    return 0.1 * math.log(factor) + 1.0 if factor > 1.0 else 1.0


def _make_yarn_update(mscale: float):
    """Per-instance replacement for RotaryEmbedding._update_cos_sin_tables that folds the
    YaRN attention temperature into the cached cos/sin (q and k each scaled by `mscale`).
    Mirrors the class method otherwise."""

    def _update(self, x, seq_len_dim: int = 2, seq_length=None):
        if seq_length is None:
            seq_length = x.shape[seq_len_dim]
        needs_update = (
            seq_length != self._seq_len_cached or self._cos_cached is None or self._cos_cached.device != x.device
        )
        if needs_update:
            self._seq_len_cached = seq_length
            t = torch.arange(seq_length, device=x.device, dtype=self.inv_freq.dtype)
            freqs = torch.outer(t, self.inv_freq) / self.scale
            if self.interleaved:
                emb = freqs.repeat_interleave(2, dim=-1).to(x.device)
            else:
                emb = torch.cat((freqs, freqs), dim=-1).to(x.device)
            self._cos_cached = (emb.cos() * mscale)[None, None, :, :]
            self._sin_cached = (emb.sin() * mscale)[None, None, :, :]
        assert self._cos_cached is not None and self._sin_cached is not None
        return self._cos_cached, self._sin_cached

    return _update


def configure_rope(
    model,
    method: str = "none",
    factor: float = 1.0,
    original_max_position: int = 1024,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> int:
    """Reconfigure every RoPE module in `model` in place (inference-time, reversible).

    method: "none" | "linear" | "ntk" | "yarn"; factor: extension ratio (>= 1.0).
    Returns the number of RoPE modules patched.
    """
    method = (method or "none").lower()
    if method not in ("none", "linear", "ntk", "yarn"):
        raise ValueError(f"unknown rope method {method!r} (use none|linear|ntk|yarn)")
    if method != "none" and factor < 1.0:
        raise ValueError(f"rope factor must be >= 1.0, got {factor}")

    # real device/dtype from a materialized parameter (never the possibly-meta inv_freq).
    p = next(model.parameters())
    dev, cdt = p.device, p.dtype

    n = 0
    for r in iter_rotary_modules(model):
        if not hasattr(r, "_orig_base"):
            r._orig_base = float(r.base)
            r._orig_scale = float(r.scale)
        dim = int(r.embedding_dim)

        # restore a clean baseline, then apply the requested method.
        _restore_method(r)
        r.base = r._orig_base
        r.scale = r._orig_scale

        if method in ("none", "linear", "ntk"):
            if method == "linear":
                r.scale = float(factor)                       # freqs / scale == positions / factor
            elif method == "ntk":
                r.base = r._orig_base * (factor ** (dim / (dim - 2)))
            # let the model's own forward re-register inv_freq from `base` (handles the
            # meta-device buffer correctly); do NOT touch inv_freq here.
            r._initialized = False
        else:  # yarn -- needs an explicit per-dim inv_freq pinned against forward's reset
            inv_freq = _yarn_inv_freq(dim, r._orig_base, float(factor),
                                      original_max_position, beta_fast, beta_slow)
            r.register_buffer("inv_freq", inv_freq.to(device=dev, dtype=cdt), persistent=False)
            r._initialized = True
            r._update_cos_sin_tables = types.MethodType(_make_yarn_update(_yarn_mscale(float(factor))), r)

        _clear_cache(r)
        n += 1
    return n


def reset_rope(model) -> int:
    """Restore the trained RoPE defaults (base=10000, scale=1.0, model recomputes inv_freq)."""
    return configure_rope(model, "none", 1.0)
