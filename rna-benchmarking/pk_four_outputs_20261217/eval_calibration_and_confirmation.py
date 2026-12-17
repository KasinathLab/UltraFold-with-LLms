"""Evaluate 4-output calibration headroom, lock recipe, and check saved confirmation/transfer."""

import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

from four_output_decoder import (
    BENCH_ROOT,
    LOCKED_OUTPUT_LABELS,
    dp_noncrossing_subset,
    jaccard_similarity,
    summarize_four_outputs,
)

from decode import crossing_events
from pk_audit import atomic, group_half, metrics
from pk_weight import intervals

OUT_DIR = Path(__file__).resolve().parent
BROAD = BENCH_ROOT / "weeks_rinalmo_v31_20261203"

WEIGHT_TAR = BROAD / "pk_physics_weight_v1/calibration_per_rna.tar.gz"
PRUNE_TAR = BROAD / "pk_prune_rescue_v1/per_rna_results.tar.gz"
RESCUE_TAR = BROAD / "pk_stem_rescue_v1/calibration_per_rna.tar.gz"
FUSION_TAR = BROAD / "pk_fusion_stems_v1/per_rna_results.tar.gz"
COMBINED_TAR = BROAD / "pk_combined_s20261206/per_rna_results.tar.gz"
VAL_JSONL = BROAD / "v3_candidate/validation.jsonl.gz"
FROZEN_VAL = BROAD / "pk_consensus_hybrid_v1/frozen_baseline_validation.json.gz"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_tar_stage(tar_path, stage):
    with tarfile.open(tar_path) as tf:
        manifest = json.load(tf.extractfile(f"{stage}/manifest.json"))
        files = sorted(
            m.name
            for m in tf.getmembers()
            if m.name.startswith(f"{stage}/") and m.name.split("/")[-1][:5].isdigit()
        )
        rows = [r for fn in files for r in json.load(tf.extractfile(fn))]
    return manifest, rows


def load_validation_gold():
    rows = {}
    with gzip.open(VAL_JSONL, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            mask = row.get("label_mask")
            gold = {
                tuple(pair)
                for pair in row["pairs"]
                if mask is None or all(mask[pos] == "1" for pos in pair)
            }
            rows[row["id"]] = dict(
                row=row,
                gold=gold,
                ge=crossing_events(gold),
                half=group_half(row["split_group"]),
            )
    return rows


def build_candidate_table(m_w, r_w, m_p, r_p, m_s, r_s, m_f, r_f, m_c, r_c, nested_scores):
    """Collect all zero-GPU calibration single-output score vectors."""
    pool = {"nested_dp_w1.00": nested_scores}
    for idx, weight in enumerate(m_w["configs"]):
        pool[f"w_{weight:.2f}"] = [r["scores"][idx] for r in r_w]
    for idx, cfg in enumerate(m_p["configs"]):
        if cfg != [1.0, 0, 0.0]:
            pool[f"prune_{cfg[0]:.2f}_s{cfg[1]}_c{cfg[2]:.2f}"] = [r["scores"][idx] for r in r_p]
    for idx, cfg in enumerate(m_s["configs"]):
        if cfg != [1.0, 0]:
            pool[f"rescue_{cfg[0]:.2f}_s{cfg[1]}"] = [r["scores"][idx] for r in r_s]
    for idx, cfg in enumerate(m_f["configs"]):
        if cfg[0] not in ("original", "locked"):
            pool["_".join(map(str, cfg))] = [r["scores"][idx] for r in r_f]
    for idx, cfg in enumerate(m_c["configs"]):
        if cfg[0] not in ("original", "locked"):
            pool["_".join(map(str, cfg))] = [r["scores"][idx] for r in r_c]
    return pool


def eval_calibration_combo(r_w, pool, combo_keys, names=LOCKED_OUTPUT_LABELS):
    records = []
    cols = [pool[key] for key in combo_keys]
    for i, rw in enumerate(r_w):
        records.append(
            dict(
                id=rw["id"],
                group=rw["group"],
                tier=rw["tier"],
                pk=rw["pk"],
                scores=[cols[k][i] for k in range(len(combo_keys))],
            )
        )
    overall = summarize_four_outputs(records, names=names, primary_idx=1)
    by_tier = {}
    for tier in sorted({r["tier"] for r in records}):
        subset = [r for r in records if r["tier"] == tier]
        by_tier[tier] = summarize_four_outputs(subset, names=names, primary_idx=1)
    return dict(combo=combo_keys, overall=overall, by_tier=by_tier)


def run_calibration():
    val_gold = load_validation_gold()
    with gzip.open(FROZEN_VAL, "rt") as stream:
        frozen_pairs = {
            r["id"]: {tuple(pair) for pair in r["predicted_pairs"]}
            for r in json.load(stream)["records"]
        }

    m_w, r_w = load_tar_stage(WEIGHT_TAR, "calibration")
    m_p, r_p = load_tar_stage(PRUNE_TAR, "calibration")
    m_s, r_s = load_tar_stage(RESCUE_TAR, "calibration")
    m_f, r_f = load_tar_stage(FUSION_TAR, "calibration")
    m_c, r_c = load_tar_stage(COMBINED_TAR, "calibration")

    ids = [r["id"] for r in r_w]
    assert len(ids) == 3124 and sum(r["pk"] for r in r_w) == 217
    assert ids == [r["id"] for r in r_p] == [r["id"] for r in r_s] == [r["id"] for r in r_f] == [r["id"] for r in r_c]

    nested_scores = []
    recoverable_pairs = []
    for i, rw in enumerate(r_w):
        rid = rw["id"]
        entry = val_gold[rid]
        assert entry["half"] == 0
        bp = frozen_pairs[rid]
        assert metrics(bp, entry["gold"], entry["ge"], crossing_events) == rw["scores"][5]
        ndp = dp_noncrossing_subset(bp)
        nested_scores.append(metrics(ndp, entry["gold"], entry["ge"], crossing_events))

        pr_90 = (bp - {tuple(p) for p in r_p[i]["removed_pairs"][4]}) | {
            tuple(p) for p in r_p[i]["added_pairs"][4]
        }
        locked = (bp - {tuple(p) for p in r_p[i]["removed_pairs"][8]}) | {
            tuple(p) for p in r_p[i]["added_pairs"][8]
        }
        res_25_2 = bp | {tuple(p) for p in r_s[i]["added_pairs"][1]}
        recoverable_pairs.append(
            dict(nested=ndp, orig=bp, prune90=pr_90, locked=locked, rescue_025_s2=res_25_2)
        )

    pool = build_candidate_table(m_w, r_w, m_p, r_p, m_s, r_s, m_f, r_f, m_c, r_c, nested_scores)

    # Evaluate candidate 4-output ensembles purely on Calibration.
    candidate_combos = [
        ["nested_dp_w1.00", "prune_0.25_s3_c0.90", "w_0.25", "w_0.00"],
        ["nested_dp_w1.00", "prune_0.25_s3_c0.90", "rescue_0.25_s2", "w_0.00"],
        ["nested_dp_w1.00", "prune_0.25_s3_c0.90", "fusion_0.75_0.001", "w_0.00"],
        ["nested_dp_w1.00", "prune_0.25_s3_c0.90", "w_0.50", "w_0.25"],
        ["prune_1.00_s0_c0.90", "prune_0.25_s3_c0.90", "w_0.25", "w_0.00"],
        ["combined_pages", "prune_0.25_s3_c0.90", "w_0.25", "w_0.00"],
        ["stems", "prune_0.25_s3_c0.90", "w_0.25", "w_0.00"],
        ["nested_dp_w1.00", "w_1.00", "w_0.25", "w_0.00"],
    ]
    sweep = [eval_calibration_combo(r_w, pool, combo) for combo in candidate_combos]

    # Lock the calibration winner: Output 1 = nested_dp_w1.00 (0% FC), Output 2 = locked prune+rescue,
    # Output 3 = w_0.25, Output 4 = w_0.00.
    locked_summary = sweep[0]

    # Also summarize the 745 flagged crossing-pair instances across outputs.
    tot_flags = sum(len(r["flags"]) for r in r_w)
    assert tot_flags == 745
    flagged_recovery = dict(
        total=tot_flags,
        orig_w100=sum(o[2] for r in r_w for o in r["outcomes"][5]),
        out1_nested=0,
        out2_locked=sum(o[2] for r in r_p for o in r["outcomes"][8]),
        out3_w025=sum(o[2] for r in r_w for o in r["outcomes"][1]),
        out4_w000=sum(o[2] for r in r_w for o in r["outcomes"][0]),
        union_across_4=sum(
            int(rp["outcomes"][8][j][2] or rw["outcomes"][1][j][2] or rw["outcomes"][0][j][2])
            for rw, rp in zip(r_w, r_p)
            for j in range(len(rw["flags"]))
        ),
    )

    # Diversity on recoverable calibration pairs.
    rec_keys = ["nested", "orig", "prune90", "locked", "rescue_025_s2"]
    recoverable_diversity = {}
    for a in range(len(rec_keys)):
        for b in range(a + 1, len(rec_keys)):
            ka, kb = rec_keys[a], rec_keys[b]
            jacc = [jaccard_similarity(d[ka], d[kb]) for d in recoverable_pairs]
            exact = sum(d[ka] == d[kb] for d in recoverable_pairs)
            recoverable_diversity[f"{ka}__vs__{kb}"] = dict(
                mean_jaccard=sum(jacc) / len(jacc),
                identical_count=exact,
                identical_rate=exact / len(recoverable_pairs),
            )

    lock_payload = dict(
        status="LOCKED_ON_CALIBRATION",
        checkpoint_sha=m_p["checkpoint_sha"],
        split_sha=m_p["split_sha"],
        sources_sha256={
            "calibration_physics_weight": sha256(WEIGHT_TAR),
            "prune_rescue": sha256(PRUNE_TAR),
            "stem_rescue": sha256(RESCUE_TAR),
            "fusion_stems": sha256(FUSION_TAR),
            "combined": sha256(COMBINED_TAR),
        },
        locked_recipe=dict(
            output_1_nested_safe="dp_noncrossing_subset(greedy(P_1.00))",
            output_2_balanced_primary="rescue(prune(greedy(P_1.00), P_1.00, 0.90), greedy(P_0.25), 3)",
            output_3_pk_sensitive="greedy(P_0.25)",
            output_4_neural_led="greedy(P_0.00)",
            primary_rank1="output_2_balanced_primary",
        ),
        locked_calibration=locked_summary,
        flagged_745_recovery=flagged_recovery,
        recoverable_diversity=recoverable_diversity,
        candidate_sweep=[
            dict(
                combo=item["combo"],
                rank1=item["overall"]["rank1"],
                oracle_best_of_k=item["overall"]["oracle_best_of_k"],
            )
            for item in sweep
        ],
    )
    atomic(OUT_DIR / "calibration_lock.json", lock_payload)
    print("Locked calibration saved -> calibration_lock.json")
    return lock_payload, val_gold


def eval_archived_confirmation_and_transfer(lock_payload, val_gold):
    """Evaluate outputs recoverable from pk_prune_rescue_v1 on Confirmation & Transfer."""
    cal_manifest, _ = load_tar_stage(PRUNE_TAR, "calibration")
    conf_manifest, conf_rows = load_tar_stage(PRUNE_TAR, "confirmation")
    assert conf_manifest["checkpoint_sha"] == lock_payload["checkpoint_sha"]
    assert len(conf_rows) == 2818 and sum(r["pk"] for r in conf_rows) == 217
    assert set(conf_manifest["ids"]).isdisjoint(set(cal_manifest["ids"]))
    assert conf_manifest["configs"] == [[1.0, 0, 0.0], [0.25, 3, 0.9]]

    # Outputs available in saved archive: Original (0), Out2 Locked (1), plus derived Out1 Nested.
    conf_records = []
    for row in conf_rows:
        rid = row["id"]
        entry = val_gold[rid]
        assert entry["half"] == 1
        orig_pairs = {tuple(p) for p in row["predictions"][0]}
        locked_pairs = {tuple(p) for p in row["predictions"][1]}
        assert metrics(orig_pairs, entry["gold"], entry["ge"], crossing_events) == row["scores"][0]
        assert metrics(locked_pairs, entry["gold"], entry["ge"], crossing_events) == row["scores"][1]
        nested_pairs = dp_noncrossing_subset(orig_pairs)
        nested_score = metrics(nested_pairs, entry["gold"], entry["ge"], crossing_events)
        conf_records.append(
            dict(
                id=rid,
                group=row["group"],
                tier=row["tier"],
                pk=row["pk"],
                scores=[nested_score, row["scores"][1], row["scores"][0]],
                pairs=[sorted(nested_pairs), sorted(locked_pairs), sorted(orig_pairs)],
            )
        )

    conf_names = ("output_1_nested_safe", "output_2_balanced_primary", "baseline_original_w1.00")
    conf_summary = summarize_four_outputs(conf_records, names=conf_names, primary_idx=1)
    ci_out2_vs_orig = intervals(conf_records, 2, 1)
    ci_out1_vs_orig = intervals(conf_records, 2, 0)
    ci_out2_vs_out1 = intervals(conf_records, 0, 1)

    # Also summarize T1, T2, Weeks21_measured from transfer stage of pk_prune_rescue_v1.
    tr_manifest, tr_rows = load_tar_stage(PRUNE_TAR, "transfer")
    assert tr_manifest["checkpoint_sha"] == lock_payload["checkpoint_sha"]
    transfer_summary = {}
    for panel in sorted({r["panel"] for r in tr_rows}):
        subset = [r for r in tr_rows if r["panel"] == panel]
        panel_records = []
        for row in subset:
            orig_pairs = {tuple(p) for p in row["predictions"][0]}
            locked_pairs = {tuple(p) for p in row["predictions"][1]}
            gold = {tuple(p) for p in row["reference_pairs"]}
            ge = crossing_events(gold)
            assert metrics(orig_pairs, gold, ge, crossing_events) == row["scores"][0]
            assert metrics(locked_pairs, gold, ge, crossing_events) == row["scores"][1]
            nested_pairs = dp_noncrossing_subset(orig_pairs)
            nested_score = metrics(nested_pairs, gold, ge, crossing_events)
            panel_records.append(
                dict(
                    id=row["id"],
                    group=row["group"],
                    tier=row["tier"],
                    pk=row["pk"],
                    reference_nonempty=row["reference_nonempty"],
                    scores=[nested_score, row["scores"][1], row["scores"][0]],
                    pairs=[sorted(nested_pairs), sorted(locked_pairs), sorted(orig_pairs)],
                )
            )
        summary = summarize_four_outputs(panel_records, names=conf_names, primary_idx=1)
        if panel in ("T1", "T2"):
            paired = [r for r in panel_records if r["reference_nonempty"]]
            paired_sum = summarize_four_outputs(paired, names=conf_names, primary_idx=1)
            for name in conf_names:
                summary["per_output"][name]["whole_f1_all_rnas"] = summary["per_output"][name]["whole_f1"]
                summary["per_output"][name]["whole_f1"] = paired_sum["per_output"][name]["whole_f1"]
                summary["per_output"][name]["structure_rnas"] = len(paired)
            summary["rank1"] = dict(summary["per_output"][conf_names[1]])
            summary["oracle_best_of_k"]["max_whole_f1_paired_rnas"] = paired_sum["oracle_best_of_k"]["max_whole_f1"]
        transfer_summary[panel] = summary

    payload = dict(
        note=(
            "Saved confirmation and T1/T2 archives contain predictions for Original (lambda=1.00) and "
            "Locked Prune+Rescue (Output 2), allowing exact evaluation of Output 1 and Output 2. "
            "Outputs 3 (lambda=0.25) and 4 (lambda=0.00) on Confirmation and T1/T2 require running "
            "the Broader feature cache on Blanca (pk_physics_weight_v1 stopped after calibration)."
        ),
        confirmation=dict(
            summary=conf_summary,
            paired_intervals_95={
                "out2_vs_original": ci_out2_vs_orig,
                "out1_vs_original": ci_out1_vs_orig,
                "out2_vs_out1": ci_out2_vs_out1,
            },
        ),
        transfer_archived_outputs_1_and_2=transfer_summary,
    )
    atomic(OUT_DIR / "confirmation_and_transfer_archived.json", payload)
    print("Archived confirmation & transfer saved -> confirmation_and_transfer_archived.json")
    return payload


if __name__ == "__main__":
    lock_payload, val_gold = run_calibration()
    eval_archived_confirmation_and_transfer(lock_payload, val_gold)
