"""decode.py — turn an L×L base-pair probability map into a discrete structure.

Pure NumPy (no torch), so it can be used and unit-tested without the model. Three
decoders plus helpers; the deployed system uses ``pairs_deployed`` (nested DP for
L ≤ 600, greedy above).

Rules enforced by every decoder:
  * one partner per base,
  * a minimum separation ``|i-j| >= MIN_SEP`` (no physically impossible tight loops),
  * a probability floor ``tau`` (candidates below it are discarded before matching).

``pairs_nested_dp`` additionally enforces a non-crossing (nested) structure via a
Nussinov-style max-weight dynamic program; ``pairs_greedy`` does not (it can emit
crossing / long-range pairs, which is why it is used for long sequences where the
tiled head produces genuine long-range signal).

Extracted from the benchmark engine (``run_quick_benchmark.py`` / ``benchmark_real.py``)
with no algorithmic change.
"""
from __future__ import annotations

import numpy as np

MIN_SEP = 4  # minimum |i-j| for a predictable pair


def pairs_greedy(cm, tau=0.1, min_sep=MIN_SEP):
    """Greedy max-weight matching: take candidates strongest-first, keep any whose
    two bases are both still free. Does NOT enforce non-crossing."""
    L = cm.shape[0]
    iu = np.triu_indices(L, k=min_sep)
    probs = cm[iu]
    keep = probs >= tau
    cand = [(float(probs[t]), int(iu[0][t]), int(iu[1][t])) for t in np.nonzero(keep)[0]]
    cand.sort(reverse=True)
    used = np.zeros(L, dtype=bool)
    out = set()
    for _, i, j in cand:
        if not used[i] and not used[j]:
            used[i] = used[j] = True
            out.add((i, j))
    return out


def pairs_nested_dp(cm, tau=0.1, min_sep=MIN_SEP):
    """Nussinov-style max-weight non-crossing (nested) decode. O(L^3); optimal for a
    nested-only target. Returns the nested pair set that maximizes total probability."""
    L = cm.shape[0]
    cand = [[] for _ in range(L)]
    for i in range(L):
        row = cm[i]
        for k in range(i + min_sep, L):
            if row[k] >= tau:
                cand[i].append(k)
    dp = [[0.0] * L for _ in range(L)]
    bk = [[-1] * L for _ in range(L)]
    for span in range(1, L):
        for i in range(0, L - span):
            j = i + span
            best = dp[i + 1][j] if i + 1 <= j else 0.0
            choice = -1
            dpi1 = dp[i + 1]
            for k in cand[i]:
                if k > j:
                    break
                left = dpi1[k - 1] if (i + 1 <= k - 1) else 0.0
                right = dp[k + 1][j] if (k + 1 <= j) else 0.0
                val = float(cm[i, k]) + left + right
                if val > best:
                    best = val
                    choice = k
            dp[i][j] = best
            bk[i][j] = choice
    pairs = set()
    stack = [(0, L - 1)]
    while stack:
        i, j = stack.pop()
        if i >= j:
            continue
        c = bk[i][j]
        if c == -1:
            stack.append((i + 1, j))
        else:
            pairs.add((i, c))
            stack.append((i + 1, c - 1))
            stack.append((c + 1, j))
    return pairs


def pairs_deployed(cm, tau=0.1, dp_maxlen=600, min_sep=MIN_SEP):
    """Deployed decoder: optimal nested DP for L <= dp_maxlen, greedy above (where the
    O(L^3) DP is infeasible and the tiled long-range map already performs well)."""
    if cm.shape[0] <= dp_maxlen:
        return pairs_nested_dp(cm, tau, min_sep)
    return pairs_greedy(cm, tau, min_sep)


def matrix_from_pairs(pairs, L):
    """Symmetric L×L 0/1 contact matrix from a set of (i, j) pairs."""
    m = np.zeros((L, L), dtype=np.int32)
    for i, j in pairs:
        m[i, j] = 1
        m[j, i] = 1
    return m


def pairs_to_dotbracket(pairs, L):
    """Dot-bracket string for a pair set. Nested pairs use ``()``; any residual
    crossing pairs (possible only from the greedy path on long RNAs) are dropped from
    the string with a note, since a single bracket type cannot represent crossings.
    Use ``pairs`` / a .ct file for a lossless representation."""
    db = ["."] * L
    placed = []
    for a, b in sorted((min(i, j), max(i, j)) for i, j in pairs):
        # Keep the pair only if it does not partially overlap (cross) a placed one,
        # guaranteeing a balanced string even when greedy emitted crossings.
        if all(not (a < pa < b < pb or pa < a < pb < b) for pa, pb in placed):
            db[a] = "("
            db[b] = ")"
            placed.append((a, b))
    return "".join(db)
