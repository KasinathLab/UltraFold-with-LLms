"""Four-output pseudoknot decoder and evaluation utilities for frozen Broader RiNALMo."""

from collections import Counter
from pathlib import Path
from statistics import mean
import sys

import numpy as np

BENCH_ROOT = Path(__file__).resolve().parent.parent
DECODE_DIR = BENCH_ROOT / "pseudoknot_decode_20261102_v1"
V3_RUN_DIR = BENCH_ROOT / "weeks_rinalmo_v31_20261203/v3_run"
for _path in (DECODE_DIR, V3_RUN_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from decode import crossing_events, decode as _raw_decode  # noqa: E402
from pk_consensus import stems as contiguous_stems  # noqa: E402
from pk_prune import prune_pairs  # noqa: E402
from pk_rescue import rescue_pairs  # noqa: E402


def greedy_decode(probabilities, threshold=0.50, min_separation=4):
    """Run deterministic greedy decoding with crossing pairs allowed."""
    return _raw_decode(probabilities, threshold=threshold, min_separation=min_separation, method="greedy")

LOCKED_OUTPUT_LABELS = (
    "output_1_nested_safe",
    "output_2_balanced_primary",
    "output_3_pk_sensitive",
    "output_4_neural_led",
)

LOCKED_PRUNE_CUTOFF = 0.90
LOCKED_RESCUE_SUPPORT = 3
LOCKED_PRIMARY_INDEX = 1


def validate_matching(pairs, observed=None, min_separation=4):
    """Verify valid one-partner matching constraints on base pairs."""
    seen = set()
    for i, j in pairs:
        assert i < j and j - i >= min_separation, f"Invalid pair span {(i, j)}"
        assert i not in seen and j not in seen, f"Duplicate endpoint in {(i, j)}"
        if observed is not None:
            assert observed[i] and observed[j], f"Unobserved endpoint in {(i, j)}"
        seen.add(i)
        seen.add(j)


def dp_noncrossing_subset(pairs, weights=None):
    """Return a maximum-weight non-crossing subset of a valid matching.

    Compresses coordinates to paired nucleotides only so long RNAs run quickly.
    """
    pair_set = set(map(tuple, pairs))
    if not pair_set or not crossing_events(pair_set):
        return pair_set
    pts = sorted({pos for pair in pair_set for pos in pair})
    idx = {pos: k for k, pos in enumerate(pts)}
    m = len(pts)
    partner = [-1] * m
    pair_weight = [0.0] * m
    for i, j in pair_set:
        ui, uj = idx[i], idx[j]
        partner[ui] = uj
        pair_weight[ui] = float(weights[i, j]) if weights is not None else 1.0

    dp = [[0.0] * m for _ in range(m)]
    take = [False] * (m * m)
    for span in range(1, m):
        for i in range(m - span):
            j = i + span
            best = dp[i + 1][j]
            k = partner[i]
            if k != -1 and k <= j:
                inside = dp[i + 1][k - 1] if i + 1 <= k - 1 else 0.0
                after = dp[k + 1][j] if k + 1 <= j else 0.0
                cand = pair_weight[i] + inside + after
                if cand > best:
                    best = cand
                    take[i * m + j] = True
            dp[i][j] = best

    kept = set()
    stack = [(0, m - 1)]
    while stack:
        i, j = stack.pop()
        if i >= j:
            continue
        if take[i * m + j]:
            k = partner[i]
            kept.add((pts[i], pts[k]))
            stack.append((i + 1, k - 1))
            stack.append((k + 1, j))
        else:
            stack.append((i + 1, j))
    assert not crossing_events(kept)
    return kept


def dp_noncrossing_matrix(probabilities, threshold=0.50, min_separation=4):
    """Exact maximum-weight non-crossing structure over candidates >= threshold."""
    n = probabilities.shape[0]
    if n < min_separation + 1:
        return set()
    rows, cols = np.where(np.triu(probabilities >= threshold, k=min_separation))
    if len(rows) == 0:
        return set()
    pts = sorted({int(x) for x in rows} | {int(x) for x in cols})
    idx = {pos: k for k, pos in enumerate(pts)}
    m = len(pts)
    adj = [[] for _ in range(m)]
    for r, c in zip(rows, cols):
        ri, ci = int(r), int(c)
        adj[idx[ri]].append((idx[ci], float(probabilities[ri, ci])))

    dp = np.zeros((m, m), dtype=np.float64)
    take = np.full((m, m), -1, dtype=np.int32)
    for i in range(m - 1, -1, -1):
        dp[i, i:] = dp[i + 1, i:] if i + 1 < m else 0.0
        for k, w in adj[i]:
            if k <= i:
                continue
            inside = dp[i + 1, k - 1] if i + 1 <= k - 1 else 0.0
            cand = w + inside + dp[k + 1, k:] if k + 1 < m else w + inside
            if k + 1 < m:
                better = cand > dp[i, k:]
                dp[i, k:][better] = cand[better]
                take[i, k:][better] = k
            else:
                if cand > dp[i, k]:
                    dp[i, k] = cand
                    take[i, k] = k

    kept = set()
    stack = [(0, m - 1)]
    while stack:
        i, j = stack.pop()
        if i >= j:
            continue
        k = int(take[i, j])
        if k < 0:
            stack.append((i + 1, j))
        else:
            kept.add((pts[i], pts[k]))
            stack.append((i + 1, k - 1))
            stack.append((k + 1, j))
    assert not crossing_events(kept)
    validate_matching(kept, min_separation=min_separation)
    return kept


def crossing_stem_filter(pairs, min_support=2):
    """Iteratively remove short stems (< min_support) involved in any crossing."""
    current = set(map(tuple, pairs))
    if min_support <= 1 or not current:
        return current
    while True:
        events = crossing_events(current)
        if not events:
            return current
        stem_of = contiguous_stems(current)
        bad = set()
        for a, b in events:
            sa, sb = stem_of[a], stem_of[b]
            if len(sa) < min_support:
                bad.update(sa)
            if len(sb) < min_support:
                bad.update(sb)
        if not bad:
            return current
        current -= bad


def conflict_repelled_decode(
    alt_probabilities,
    anchor_pairs,
    threshold=0.50,
    min_separation=4,
    repel_scale=0.0,
    whole_stem_repel=False,
):
    """Repel anchor pairs whose endpoints block competing >= threshold candidates.

    Leaves uncontested anchor stems intact while freeing endpoint conflicts so an
    alternative conformation or pseudoknot stem can be decoded in a single pass.
    """
    n = alt_probabilities.shape[0]
    anchor_set = set(map(tuple, anchor_pairs))
    if not anchor_set:
        return greedy_decode(alt_probabilities, threshold=threshold, min_separation=min_separation)

    rows, cols = np.where(np.triu(alt_probabilities >= threshold, k=min_separation))
    blocked_endpoints = set()
    for r, c in zip(rows, cols):
        pair = (int(r), int(c))
        if pair not in anchor_set:
            blocked_endpoints.add(pair[0])
            blocked_endpoints.add(pair[1])

    if not blocked_endpoints:
        return greedy_decode(alt_probabilities, threshold=threshold, min_separation=min_separation)

    stem_of = contiguous_stems(anchor_set) if whole_stem_repel else None
    repelled_pairs = set()
    for a, b in anchor_set:
        if a in blocked_endpoints or b in blocked_endpoints:
            if stem_of is not None:
                repelled_pairs.update(stem_of[(a, b)])
            else:
                repelled_pairs.add((a, b))

    adjusted = np.array(alt_probabilities, dtype=np.float32, copy=True)
    for a, b in repelled_pairs:
        if 0 <= a < n and 0 <= b < n:
            val = adjusted[a, b] * float(repel_scale)
            adjusted[a, b] = val
            adjusted[b, a] = val
    return greedy_decode(adjusted, threshold=threshold, min_separation=min_separation)


def decode_four_outputs(probs_100, probs_025, probs_000, threshold=0.50, min_separation=4):
    """Decode the Calibration-locked 4 complementary structures from one forward pass.

    1. output_1_nested_safe:     Non-crossing DP subset of λ=1.00 greedy pairs (0% false crossings).
    2. output_2_balanced_primary: Locked prune + rescue [0.25, 3, 0.90] (Rank-1 primary).
    3. output_3_pk_sensitive:    Greedy decode at λ=0.25 (resolves endpoint conflicts).
    4. output_4_neural_led:      Greedy decode at λ=0.00 (pure neural head logits).
    """
    greedy_100 = greedy_decode(probs_100, threshold=threshold, min_separation=min_separation)
    greedy_025 = greedy_decode(probs_025, threshold=threshold, min_separation=min_separation)
    greedy_000 = greedy_decode(probs_000, threshold=threshold, min_separation=min_separation)

    out1 = dp_noncrossing_subset(greedy_100)
    pruned = prune_pairs(greedy_100, probs_100, LOCKED_PRUNE_CUTOFF)
    out2 = rescue_pairs(pruned, greedy_025, LOCKED_RESCUE_SUPPORT)
    out3 = greedy_025
    out4 = greedy_000

    outputs = {
        "output_1_nested_safe": out1,
        "output_2_balanced_primary": out2,
        "output_3_pk_sensitive": out3,
        "output_4_neural_led": out4,
    }
    for pairs in outputs.values():
        validate_matching(pairs, min_separation=min_separation)
    assert not crossing_events(out1)
    return outputs


def jaccard_similarity(pairs_a, pairs_b):
    """Compute base-pair Jaccard similarity between two structures."""
    a, b = set(map(tuple, pairs_a)), set(map(tuple, pairs_b))
    union = len(a | b)
    return len(a & b) / union if union else 1.0


def summarize_four_outputs(records, names=LOCKED_OUTPUT_LABELS, primary_idx=LOCKED_PRIMARY_INDEX):
    """Summarize Rank-1, Best-of-4 Oracle headroom, false-call rates, and diversity.

    Each record must contain:
      - pk: bool (True if reference has crossing pairs)
      - scores: list of [whole, verified, context, verified_pairs, pred_pk_pairs, gold_pk_pairs]
    Optionally:
      - pairs: list of pair collections matching `names`
    """
    n = len(records)
    assert n > 0
    k = len(names)
    pk_records = [r for r in records if r["pk"]]
    neg_records = [r for r in records if not r["pk"]]

    per_output = {}
    for idx, name in enumerate(names):
        tp = sum(r["scores"][idx][3] for r in records)
        pred_pk = sum(r["scores"][idx][4] for r in records)
        gold_pk = sum(r["scores"][idx][5] for r in records)
        per_output[name] = dict(
            rnas=n,
            pk_rnas=len(pk_records),
            whole_f1=mean(r["scores"][idx][0] for r in records),
            verified_pk_f1=mean(r["scores"][idx][1] for r in pk_records) if pk_records else None,
            any_pk_hit_rate=mean(r["scores"][idx][3] > 0 for r in pk_records) if pk_records else None,
            any_pk_hit_count=sum(r["scores"][idx][3] > 0 for r in pk_records),
            pk_precision=tp / max(1, pred_pk),
            pk_recall=tp / max(1, gold_pk) if gold_pk else None,
            verified_pk_pairs=tp,
            reference_pk_pairs=gold_pk,
            false_call_rate=mean(r["scores"][idx][4] > 0 for r in neg_records) if neg_records else None,
            false_call_count=sum(r["scores"][idx][4] > 0 for r in neg_records),
            neg_rnas=len(neg_records),
        )

    rank1 = dict(per_output[names[primary_idx]])
    tie_order = [primary_idx] + [i for i in range(k) if i != primary_idx]

    best_whole_per_rna = []
    best_pk_per_rna = []
    best_by_whole_ver_pk = []
    whole_winner_counts = Counter()
    pk_winner_counts = Counter()
    strict_whole_beats_primary = Counter()
    strict_pk_beats_primary = Counter()

    for r in records:
        w_vals = [r["scores"][i][0] for i in range(k)]
        mx_w = max(w_vals)
        best_whole_per_rna.append(mx_w)
        win_idx = next(i for i in tie_order if w_vals[i] == mx_w)
        whole_winner_counts[names[win_idx]] += 1
        for i in range(k):
            if i != primary_idx and w_vals[i] > w_vals[primary_idx] + 1e-12:
                strict_whole_beats_primary[names[i]] += 1
        if r["pk"]:
            p_vals = [r["scores"][i][1] for i in range(k)]
            mx_p = max(p_vals)
            best_pk_per_rna.append(mx_p)
            best_by_whole_ver_pk.append(r["scores"][win_idx][1])
            p_win = next(i for i in tie_order if p_vals[i] == mx_p)
            pk_winner_counts[names[p_win]] += 1
            for i in range(k):
                if i != primary_idx and p_vals[i] > p_vals[primary_idx] + 1e-12:
                    strict_pk_beats_primary[names[i]] += 1

    oracle_best_of_k = dict(
        max_whole_f1=mean(best_whole_per_rna),
        max_verified_pk_f1=mean(best_pk_per_rna) if pk_records else None,
        best_whole_selected_ver_pk_f1=mean(best_by_whole_ver_pk) if pk_records else None,
        any_pk_hit_rate=mean(any(r["scores"][i][3] > 0 for i in range(k)) for r in pk_records) if pk_records else None,
        any_pk_hit_count=sum(any(r["scores"][i][3] > 0 for i in range(k)) for r in pk_records),
        pooled_best_pk_pairs=sum(max(r["scores"][i][3] for i in range(k)) for r in pk_records),
        pooled_reference_pk_pairs=sum(r["scores"][0][5] for r in pk_records),
        false_call_any_of_k=mean(any(r["scores"][i][4] > 0 for i in range(k)) for r in neg_records) if neg_records else None,
        false_call_any_count=sum(any(r["scores"][i][4] > 0 for i in range(k)) for r in neg_records),
        false_call_two_plus=mean(sum(r["scores"][i][4] > 0 for i in range(k)) >= 2 for r in neg_records) if neg_records else None,
        false_call_two_plus_count=sum(sum(r["scores"][i][4] > 0 for i in range(k)) >= 2 for r in neg_records),
        whole_winner_counts=dict(whole_winner_counts),
        pk_winner_counts=dict(pk_winner_counts),
        strict_whole_beats_primary=dict(strict_whole_beats_primary),
        strict_pk_beats_primary=dict(strict_pk_beats_primary),
    )

    diversity = None
    if all("pairs" in r and len(r["pairs"]) == k for r in records):
        pairwise = {}
        for a in range(k):
            for b in range(a + 1, k):
                key = f"{names[a]}__vs__{names[b]}"
                jacc = [jaccard_similarity(r["pairs"][a], r["pairs"][b]) for r in records]
                exact = sum(set(map(tuple, r["pairs"][a])) == set(map(tuple, r["pairs"][b])) for r in records)
                pairwise[key] = dict(
                    mean_jaccard=mean(jacc),
                    identical_count=exact,
                    identical_rate=exact / n,
                )
        distinct_counts = [len({frozenset(map(tuple, p)) for p in r["pairs"]}) for r in records]
        diversity = dict(
            mean_distinct_structures_per_rna=mean(distinct_counts),
            distinct_count_histogram=dict(sorted(Counter(distinct_counts).items())),
            pairwise=pairwise,
        )

    return dict(
        rnas=n,
        pk_rnas=len(pk_records),
        neg_rnas=len(neg_records),
        rank1_name=names[primary_idx],
        rank1=rank1,
        oracle_best_of_k=oracle_best_of_k,
        per_output=per_output,
        diversity=diversity,
    )
