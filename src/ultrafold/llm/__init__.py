"""Experimental sequence-only deep-learning folding track for UltraFold.

A **frozen DGRNA** RNA language model + a small trained **probe head** predicts base
pairs directly from sequence — no SHAPE/DMS restraints. This is the research-spike
deliverable for docs/issues/15-gpu-dl-research-spike.md: a *new method on its own
track* that does NOT touch, and is fully independent of, the v1 physics reference.

Quick use::

    from ultrafold.llm import fold
    out = fold("GGGCUAUU...")          # needs CUDA + DGRNA (see README.md)
    print(out["dotbracket"])

The decoder (`pairs_deployed`, `pairs_to_dotbracket`) is pure NumPy and importable
without torch/DGRNA. The model entry points (`fold`, `DGRNAFolder`) are imported
lazily so `import ultrafold.llm` works in a torch-free environment.
"""
from .decode import MIN_SEP, pairs_deployed, pairs_greedy, pairs_nested_dp, pairs_to_dotbracket

__all__ = [
    "fold", "DGRNAFolder",
    "pairs_deployed", "pairs_greedy", "pairs_nested_dp", "pairs_to_dotbracket", "MIN_SEP",
]


def __getattr__(name):
    # Lazily expose the torch-dependent entry points (PEP 562).
    if name in ("fold", "DGRNAFolder"):
        from . import predict
        return getattr(predict, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
