"""PK-aware guarded composite validation metric, decoder suite, and confirmation scoring."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import random
from statistics import mean
import sys

import numpy as np

BENCH_ROOT = Path(__file__).resolve().parent.parent
DECODE_DIR = BENCH_ROOT / "pseudoknot_decode_20261102_v1"
V3_RUN_DIR = BENCH_ROOT / "weeks_rinalmo_v31_20261203/v3_run"
FOUR_OUT_DIR = BENCH_ROOT / "pk_four_outputs_20261217"

for _path in (DECODE_DIR, V3_RUN_DIR, FOUR_OUT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from decode import crossing_events, decode as raw_decode  # noqa: E402
from four_output_decoder import (  # noqa: E402
    LOCKED_OUTPUT_LABELS,
    LOCKED_PRIMARY_INDEX,
    decode_four_outputs,
    summarize_four_outputs,
    validate_matching,
)
from pk_audit import metrics as pair_metrics  # noqa: E402

PRIMARY_TRACKS = ("greedy", "prune_rescue")
ALL_TRACKS = ("greedy", "prune_rescue") + LOCKED_OUTPUT_LABELS
MEDIUM_PLUS_TIERS = frozenset({"M", "L", "XL"})


@dataclass(frozen=True)
class GuardedSelectionConfig:
    """Pre-locked calibration selection rule for Broader PK-weighted checkpoints."""

    primary_track: str = "greedy"
    pk_weight: float = 0.50
    false_call_penalty: float = 0.15
    max_whole_drop: float = 0.005
    max_false_call_increase: float = 0.000
    min_verified_pk_gain: float = 0.010
    max_medium_plus_whole_drop: float = 0.015
    require_beat_control_pk: bool = True
    require_confirmation_ci_positive: bool = True
    bootstrap_draws: int = 2000
    bootstrap_seed: int = 20261217

    def to_dict(self):
        return asdict(self)


def compute_composite_score(summary, config=None):
    """Compute guarded composite score: Whole F1 + 0.50 * Verified PK F1 - 0.15 * False-Call Rate."""
    cfg = config or GuardedSelectionConfig()
    whole = float(summary["whole"])
    verified = float(summary["verified"]) if summary["verified"] is not None else 0.0
    false_rate = float(summary["false_pk_rate"]) if summary["false_pk_rate"] is not None else 0.0
    return whole + cfg.pk_weight * verified - cfg.false_call_penalty * false_rate


def decode_all_tracks(
    probs_100,
    probs_025,
    probs_000,
    observed=None,
    threshold=0.50,
    min_separation=4,
):
    """Decode Greedy, Prune + Rescue, and Top 4 from one single-pass logit evaluation.

    Masks unobserved endpoints BEFORE decoding so unobserved nucleotides cannot
    occupy valid partners or emit unscorable base pairs.
    """
    p100 = np.array(probs_100, dtype=np.float32, copy=True)
    p025 = np.array(probs_025, dtype=np.float32, copy=True)
    p000 = np.array(probs_000, dtype=np.float32, copy=True)

    if observed is not None:
        obs = np.asarray(observed, dtype=bool)
        assert obs.shape == (p100.shape[0],)
        for mat in (p100, p025, p000):
            mat[~obs, :] = 0.0
            mat[:, ~obs] = 0.0
    else:
        obs = None

    greedy_100 = raw_decode(p100, threshold=threshold, min_separation=min_separation, method="greedy")
    validate_matching(greedy_100, observed=obs, min_separation=min_separation)

    four = decode_four_outputs(p100, p025, p000, threshold=threshold, min_separation=min_separation)
    for pairs in four.values():
        validate_matching(pairs, observed=obs, min_separation=min_separation)

    decoded = {
        "greedy": greedy_100,
        "prune_rescue": four["output_2_balanced_primary"],
    }
    decoded.update(four)
    return decoded


def score_rna_all_tracks(
    row,
    probs_100,
    probs_025,
    probs_000,
    threshold=0.50,
    min_separation=4,
    save_pairs=False,
):
    """Score one RNA across Greedy, Prune + Rescue, and Top 4 with observation-mask hygiene."""
    length = len(row["sequence"])
    mask_str = row.get("score_mask", row.get("label_mask"))
    if mask_str is not None:
        observed = np.fromiter((ch == "1" for ch in mask_str), dtype=bool, count=length)
    else:
        observed = np.ones(length, dtype=bool)

    gold = {
        (int(i), int(j))
        for i, j in row["pairs"]
        if observed[i] and observed[j]
    }
    gold_events = crossing_events(gold)

    decoded = decode_all_tracks(
        probs_100,
        probs_025,
        probs_000,
        observed=observed,
        threshold=threshold,
        min_separation=min_separation,
    )

    scores = {}
    for name, pred_pairs in decoded.items():
        scores[name] = pair_metrics(pred_pairs, gold, gold_events, crossing_events)

    tier = row.get(
        "tier",
        "S" if length <= 300 else "M" if length <= 600 else "L" if length <= 1000 else "XL",
    )
    record = {
        "id": row["id"],
        "group": row.get("split_group", row["id"]),
        "tier": tier,
        "evidence": row.get("evidence_type", "unknown"),
        "pk": bool(gold_events),
        "reference_nonempty": bool(gold),
        "scores": scores,
    }
    if save_pairs:
        record["pairs"] = {name: sorted(pairs) for name, pairs in decoded.items()}
    return record


def _summarize_score_list(score_rows):
    n = len(score_rows)
    if n == 0:
        return None
    pk_rows = [s for s in score_rows if s[1] is not None]
    neg_rows = [s for s in score_rows if s[1] is None]
    tp = sum(s[3] for s in score_rows)
    pred_pk = sum(s[4] for s in score_rows)
    gold_pk = sum(s[5] for s in score_rows)
    return {
        "rnas": n,
        "pk_rnas": len(pk_rows),
        "neg_rnas": len(neg_rows),
        "whole": mean(s[0] for s in score_rows),
        "verified": mean(s[1] for s in pk_rows) if pk_rows else None,
        "context": mean(s[2] for s in pk_rows) if pk_rows else None,
        "any_pk_hit_rate": mean(s[3] > 0 for s in pk_rows) if pk_rows else None,
        "any_pk_hit_count": sum(s[3] > 0 for s in pk_rows),
        "pk_precision": tp / max(1, pred_pk),
        "pk_recall": tp / gold_pk if gold_pk > 0 else None,
        "verified_pk_pairs": tp,
        "reference_pk_pairs": gold_pk,
        "false_pk_rate": mean(s[4] > 0 for s in neg_rows) if neg_rows else None,
        "false_call_count": sum(s[4] > 0 for s in neg_rows),
    }


def summarize_track(records, track="greedy", config=None):
    """Aggregate panel-wide and length-tier metrics for one decoding track."""
    score_rows = [r["scores"][track] for r in records]
    summary = _summarize_score_list(score_rows)
    assert summary is not None, "Cannot summarize empty record list"

    tiers = {}
    for tier in ("S", "M", "L", "XL"):
        subset = [r["scores"][track] for r in records if r["tier"] == tier]
        if subset:
            tiers[tier] = _summarize_score_list(subset)
    summary["tiers"] = tiers

    med_plus = [r["scores"][track] for r in records if r["tier"] in MEDIUM_PLUS_TIERS]
    summary["medium_plus_rnas"] = len(med_plus)
    summary["medium_plus_whole"] = mean(s[0] for s in med_plus) if med_plus else None
    summary["composite_score"] = compute_composite_score(summary, config=config)
    return summary


def summarize_top4_panel(records):
    """Summarize Track A Top 4 outputs with strict Rank-1 vs Oracle Best-of-4 separation."""
    adapted = []
    for r in records:
        item = {
            "pk": r["pk"],
            "scores": [r["scores"][label] for label in LOCKED_OUTPUT_LABELS],
        }
        if "pairs" in r and all(label in r["pairs"] for label in LOCKED_OUTPUT_LABELS):
            item["pairs"] = [r["pairs"][label] for label in LOCKED_OUTPUT_LABELS]
        adapted.append(item)
    return summarize_four_outputs(
        adapted,
        names=LOCKED_OUTPUT_LABELS,
        primary_idx=LOCKED_PRIMARY_INDEX,
    )


def evaluate_candidate_gates(candidate, baseline, control_best=None, config=None):
    """Check all hard guardrails on calibration and return detailed pass/fail audit."""
    cfg = config or GuardedSelectionConfig()
    tol = 1e-12

    whole_delta = candidate["whole"] - baseline["whole"]
    pk_delta = candidate["verified"] - baseline["verified"]
    fc_delta = candidate["false_pk_rate"] - baseline["false_pk_rate"]

    gates = {
        "whole_guard": {
            "passed": whole_delta >= -cfg.max_whole_drop - tol,
            "delta": whole_delta,
            "limit": -cfg.max_whole_drop,
        },
        "false_call_guard": {
            "passed": fc_delta <= cfg.max_false_call_increase + tol,
            "delta": fc_delta,
            "limit": cfg.max_false_call_increase,
        },
        "pk_gain_guard": {
            "passed": pk_delta >= cfg.min_verified_pk_gain - tol,
            "delta": pk_delta,
            "limit": cfg.min_verified_pk_gain,
        },
    }

    base_mp = baseline.get("medium_plus_whole")
    cand_mp = candidate.get("medium_plus_whole")
    if base_mp is not None and cand_mp is not None:
        mp_delta = cand_mp - base_mp
        gates["long_rna_guard"] = {
            "passed": mp_delta >= -cfg.max_medium_plus_whole_drop - tol,
            "delta": mp_delta,
            "limit": -cfg.max_medium_plus_whole_drop,
        }
    else:
        gates["long_rna_guard"] = {"passed": True, "delta": None, "limit": -cfg.max_medium_plus_whole_drop}

    if cfg.require_beat_control_pk and control_best is not None:
        ctrl_pk_delta = candidate["verified"] - control_best["verified"]
        gates["beats_control_pk_guard"] = {
            "passed": ctrl_pk_delta > tol,
            "delta": ctrl_pk_delta,
            "control_verified": control_best["verified"],
        }
    else:
        gates["beats_control_pk_guard"] = {"passed": True, "delta": None}

    all_passed = all(g["passed"] for g in gates.values())
    score = compute_composite_score(candidate, config=cfg)
    return {
        "eligible": all_passed,
        "composite_score": score,
        "composite_delta": score - compute_composite_score(baseline, config=cfg),
        "gates": gates,
    }


def select_locked_checkpoint(baseline, entries, config=None):
    """Select the single best eligible PK-weighted checkpoint on Broader calibration.

    Each item in `entries` must contain:
      - arm: str ("control" or a PK-weighted arm name)
      - step: int
      - whole, verified, false_pk_rate (plus optional medium_plus_whole, checkpoint_sha)
    """
    cfg = config or GuardedSelectionConfig()
    control_entries = [e for e in entries if e["arm"] == "control"]
    candidate_entries = [e for e in entries if e["arm"] != "control"]

    control_best = (
        max(control_entries, key=lambda e: (e["verified"], e["whole"], -e["false_pk_rate"], -e["step"]))
        if control_entries
        else None
    )

    audited = []
    passing = []
    for entry in entries:
        is_control = entry["arm"] == "control"
        gate_info = evaluate_candidate_gates(
            entry,
            baseline,
            control_best=None if is_control else control_best,
            config=cfg,
        )
        enriched = dict(entry)
        enriched["selection_audit"] = gate_info
        enriched["composite_score"] = gate_info["composite_score"]
        audited.append(enriched)
        if (not is_control) and gate_info["eligible"]:
            passing.append(enriched)

    winner = (
        max(
            passing,
            key=lambda e: (
                e["composite_score"],
                e["verified"],
                e["whole"],
                -e["false_pk_rate"],
                -e["step"],
            ),
        )
        if passing
        else None
    )

    return {
        "status": "LOCKED" if winner is not None else "RETAIN_BASELINE",
        "config": cfg.to_dict(),
        "baseline": dict(baseline, composite_score=compute_composite_score(baseline, config=cfg)),
        "control_best": control_best,
        "candidate": winner,
        "entries": audited,
    }


def paired_group_bootstrap(
    baseline_records,
    candidate_records,
    track="greedy",
    config=None,
    n_boot=None,
    seed=None,
):
    """Compute paired 95% split-group bootstrap CIs for Whole F1, Verified PK F1, False Calls, and Composite."""
    cfg = config or GuardedSelectionConfig()
    draws_count = cfg.bootstrap_draws if n_boot is None else int(n_boot)
    boot_seed = cfg.bootstrap_seed if seed is None else int(seed)

    assert len(baseline_records) == len(candidate_records) > 0
    assert [r["id"] for r in baseline_records] == [r["id"] for r in candidate_records]

    groups = defaultdict(lambda: [0.0, 0, 0.0, 0, 0.0, 0])
    for base_r, cand_r in zip(baseline_records, candidate_records):
        a = base_r["scores"][track]
        b = cand_r["scores"][track]
        g = groups[base_r["group"]]
        g[0] += b[0] - a[0]
        g[1] += 1
        if base_r["pk"]:
            g[2] += b[1] - a[1]
            g[3] += 1
        else:
            g[4] += int(b[4] > 0) - int(a[4] > 0)
            g[5] += 1

    group_stats = [groups[key] for key in sorted(groups)]
    rng = random.Random(boot_seed)
    draws = {"whole_delta": [], "verified_delta": [], "false_call_delta": [], "composite_delta": []}

    for _ in range(draws_count):
        sample = rng.choices(group_stats, k=len(group_stats))
        w_den = sum(x[1] for x in sample)
        p_den = sum(x[3] for x in sample)
        f_den = sum(x[5] for x in sample)
        dw = sum(x[0] for x in sample) / w_den if w_den else None
        dp = sum(x[2] for x in sample) / p_den if p_den else None
        df = sum(x[4] for x in sample) / f_den if f_den else None
        if dw is not None:
            draws["whole_delta"].append(dw)
        if dp is not None:
            draws["verified_delta"].append(dp)
        if df is not None:
            draws["false_call_delta"].append(df)
        if dw is not None and dp is not None and df is not None:
            draws["composite_delta"].append(dw + cfg.pk_weight * dp - cfg.false_call_penalty * df)

    def quantile_ci(series):
        if not series:
            return None
        ordered = sorted(series)
        lo = ordered[int(0.025 * (len(ordered) - 1))]
        hi = ordered[int(0.975 * (len(ordered) - 1))]
        return [lo, hi]

    return {key: quantile_ci(series) for key, series in draws.items()}


def evaluate_confirmation(
    baseline_records,
    candidate_records,
    config=None,
    calibration_ids=None,
):
    """Run one-shot locked confirmation evaluation across Greedy, Prune + Rescue, and Top 4."""
    cfg = config or GuardedSelectionConfig()
    if calibration_ids is not None:
        conf_ids = {r["id"] for r in candidate_records}
        overlap = conf_ids & set(calibration_ids)
        assert not overlap, f"Confirmation overlaps calibration on {len(overlap)} RNAs"

    track = cfg.primary_track
    base_primary = summarize_track(baseline_records, track=track, config=cfg)
    cand_primary = summarize_track(candidate_records, track=track, config=cfg)
    ci_primary = paired_group_bootstrap(baseline_records, candidate_records, track=track, config=cfg)

    tol = 1e-12
    whole_ok = cand_primary["whole"] >= base_primary["whole"] - cfg.max_whole_drop - tol
    fc_ok = cand_primary["false_pk_rate"] <= base_primary["false_pk_rate"] + cfg.max_false_call_increase + tol
    pk_point_ok = cand_primary["verified"] > base_primary["verified"] + tol
    ci_lo = ci_primary["verified_delta"][0] if ci_primary["verified_delta"] else -1.0
    pk_ci_ok = (ci_lo > 0.0) if cfg.require_confirmation_ci_positive else True
    passed = whole_ok and fc_ok and pk_point_ok and pk_ci_ok

    companion_tracks = {}
    for other in ("greedy", "prune_rescue"):
        companion_tracks[other] = {
            "baseline": summarize_track(baseline_records, track=other, config=cfg),
            "candidate": summarize_track(candidate_records, track=other, config=cfg),
            "intervals": paired_group_bootstrap(baseline_records, candidate_records, track=other, config=cfg),
        }

    return {
        "status": "PASS" if passed else "RETAIN_BASELINE",
        "primary_track": track,
        "checks": {
            "whole_ok": whole_ok,
            "false_call_ok": fc_ok,
            "pk_point_ok": pk_point_ok,
            "pk_ci_excludes_zero": pk_ci_ok,
        },
        "baseline": base_primary,
        "candidate": cand_primary,
        "intervals": ci_primary,
        "tracks": companion_tracks,
        "top4": {
            "baseline": summarize_top4_panel(baseline_records),
            "candidate": summarize_top4_panel(candidate_records),
        },
    }
