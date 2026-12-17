"""Build the deterministic, SHA-256-locked PK label-hygiene manifest and training schedule."""

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import sys

BENCH = Path(__file__).resolve().parent.parent
V3_DIR = BENCH / "weeks_rinalmo_v31_20261203"
CANDIDATE_TRAIN = V3_DIR / "v3_candidate/train.jsonl.gz"
CANDIDATE_VAL = V3_DIR / "v3_candidate/validation.jsonl.gz"
SOURCE_TSV = V3_DIR / "v3_source/16_training_v3/train_v3.tsv.gz"
OUT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(BENCH / "pseudoknot_decode_20261102_v1"))
from decode import crossed_pairs, crossing_events  # noqa: E402

EXPECTED_TRAIN_SHA = "54df794e6529de13105e0bc0a4cdadab6cdf148edbbf0a6feee0797a9bf5d04e"
EXPECTED_VAL_SHA = "b666f460cd839b40716e1ccb08b9c28ca223dedfb580fc9bbb33289d858d525a"
EXPECTED_SOURCE_SHA = "23b7a72e6aa6035f73330c8b05f3676c24d7cd644840e6a4d8c7c33c1f3ac955"

SEED = 20261217
TOTAL_STEPS = 16384
CHECKPOINT_STEPS = (4096, 8192, 12288, 16384)
FAMILY_PK_CAP = 75
MIN_CROSSING_STEM = 2
MIN_SEPARATION = 4

CANONICAL_PAIRS = frozenset({
    ("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G"),
})

PK_CAPABLE_PROBING_SOURCES = frozenset({
    "das_openknot_scoring",
    "prb_supp_shapemap_siegfried2014",
    "das_eternabench",
})

VIRAL_EXTRA_PATTERN = re.compile(
    r"(?<![a-z])(?:sars2|sars.?cov|hcv|hiv(?:[-_]?1)?|virus|viral|viroid|phage|coronavirus|norovirus)(?![a-z])",
    re.I,
)

# Evidence multipliers for positive crossing carrot and trusted nested stick
ROLE_MULTIPLIERS = {
    "carrot_probing": 1.00,
    "carrot_comp_strong": 1.00,
    "carrot_comp_partial": 0.80,
    "carrot_comp_unassessed": 0.75,
    "stick_tier1_pk_capable": 1.00,
    "stick_tier2_probing_nested": 0.60,
    "background_bce_only": 0.00,
}

# Length-tier targets for Tier-2 nested controls (combined with 1,024 Tier-1 -> 2,868 total)
TIER2_STRATA_TARGETS = {
    "M": 200,
    "L": 200,
    "XL": 200,
    # Remaining budget fills tier S so total trusted nested == total selected PK+
}


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest_ids(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def stem_length_map(pairs):
    pair_set = set(pairs)
    lengths = {}
    for i, j in sorted(pair_set):
        if (i - 1, j + 1) in pair_set:
            continue
        stem = []
        a, b = i, j
        while (a, b) in pair_set:
            stem.append((a, b))
            a += 1
            b -= 1
        stem_len = len(stem)
        for pair in stem:
            lengths[pair] = stem_len
    return lengths


def count_clean_crossing_pairs(sequence, pairs):
    valid_pairs = {tuple(p) for p in pairs if p[1] - p[0] >= MIN_SEPARATION}
    if not valid_pairs:
        return 0
    smap = stem_length_map(valid_pairs)
    eligible = {
        p for p in crossed_pairs(valid_pairs)
        if (sequence[p[0]], sequence[p[1]]) in CANONICAL_PAIRS
        and smap[p] >= MIN_CROSSING_STEM
    }
    if not eligible:
        return 0
    clean_events = [
        (a, b) for a, b in crossing_events(valid_pairs)
        if a in eligible and b in eligible
    ]
    return len({p for event in clean_events for p in event})


def load_source_meta(path):
    meta = {}
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
            meta[row["seq_id"]] = {
                "pk_weight_class": row["pk_weight_class"],
                "pk_evidence_label": row["pk_evidence_label"],
                "has_crossing_any_structure": row["has_crossing_any_structure"] == "1",
                "n_noncanonical_pairs": int(row["n_noncanonical_pairs"]),
                "riboswitch": row["riboswitch"] == "1",
            }
    return meta


def build_manifest(train_path=CANDIDATE_TRAIN, val_path=CANDIDATE_VAL, source_path=SOURCE_TSV):
    train_sha = sha256_file(train_path)
    val_sha = sha256_file(val_path)
    source_sha = sha256_file(source_path)
    assert train_sha == EXPECTED_TRAIN_SHA, train_sha
    assert val_sha == EXPECTED_VAL_SHA, val_sha
    assert source_sha == EXPECTED_SOURCE_SHA, source_sha

    meta = load_source_meta(source_path)

    all_rows = []
    pos_by_family = defaultdict(list)
    tier1_neg = []
    tier2_neg_by_tier = defaultdict(list)
    viral_excluded_ids = set()
    role_by_id = {}
    summary_pool_counts = Counter()

    with gzip.open(train_path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            rid = row["id"]
            ev = row["evidence_type"]
            src = row["source_id"]
            origin = row["label_origin"]
            tier = row["tier"]
            m = meta[row["george_seq_id"]]
            all_rows.append(row)

            if VIRAL_EXTRA_PATTERN.search(src) or VIRAL_EXTRA_PATTERN.search(row.get("source_record_id", "")):
                viral_excluded_ids.add(rid)
                role_by_id[rid] = "background_bce_only"
                summary_pool_counts["excluded_viral_named"] += 1
                continue

            fully_observed = "0" not in row.get("label_mask", "")

            if row["has_pk"] and row["pk_visible_to_window_loss"] and fully_observed:
                cls = m["pk_weight_class"]
                candidate_role = None
                if ev == "2_probing_model":
                    candidate_role = "carrot_probing"
                elif ev == "3_comparative" and cls == "pk_strong":
                    candidate_role = "carrot_comp_strong"
                elif ev == "3_comparative" and cls == "pk_partial":
                    candidate_role = "carrot_comp_partial"
                elif ev == "3_comparative" and cls == "pk_unassessed":
                    candidate_role = "carrot_comp_unassessed"

                if candidate_role is not None:
                    n_clean = count_clean_crossing_pairs(row["sequence"], row["pairs"])
                    if n_clean > 0:
                        pos_by_family[row["family_group"]].append((rid, candidate_role, tier, n_clean))
                        summary_pool_counts[f"eligible_{candidate_role}"] += 1
                        continue
                    summary_pool_counts["pk_rejected_no_clean_stem_ge2"] += 1

            elif (
                not row["has_pk"]
                and ev == "2_probing_model"
                and origin in ("individual", "probing_guided_fold_benchmark")
                and fully_observed
                and len(row["pairs"]) > 0
                and not m["has_crossing_any_structure"]
            ):
                if src in PK_CAPABLE_PROBING_SOURCES:
                    tier1_neg.append((rid, tier))
                    summary_pool_counts["eligible_stick_tier1_pk_capable"] += 1
                else:
                    tier2_neg_by_tier[tier].append(rid)
                    summary_pool_counts["eligible_stick_tier2_probing_nested"] += 1
                continue

            role_by_id[rid] = "background_bce_only"
            summary_pool_counts["background_only_pool"] += 1

    # 1. Family-capped PK+ selection (prioritizing probing -> pk_strong -> pk_partial -> pk_unassessed)
    priority = {
        "carrot_probing": 0,
        "carrot_comp_strong": 1,
        "carrot_comp_partial": 2,
        "carrot_comp_unassessed": 3,
    }
    rng = random.Random(SEED)
    selected_pos_ids = []
    selected_counts = Counter()
    selected_tier_counts = defaultdict(Counter)

    for family in sorted(pos_by_family):
        items = list(pos_by_family[family])
        # Deterministic shuffle within same priority tier so selection is unbiased across length/source
        items.sort(key=lambda x: x[0])
        rng.shuffle(items)
        items.sort(key=lambda x: priority[x[1]])
        kept = items[:FAMILY_PK_CAP]
        dropped = items[FAMILY_PK_CAP:]
        for rid, role, tier, _ in kept:
            selected_pos_ids.append(rid)
            role_by_id[rid] = role
            selected_counts[role] += 1
            selected_tier_counts["carrot"][tier] += 1
        for rid, _, _, _ in dropped:
            role_by_id[rid] = "background_bce_only"
            summary_pool_counts["pk_capped_to_background"] += 1

    # 2. Matched 1:1 trusted nested controls (all Tier-1 + length-stratified Tier-2)
    target_neg_total = len(selected_pos_ids)
    selected_neg_ids = []
    for rid, tier in sorted(tier1_neg):
        selected_neg_ids.append(rid)
        role_by_id[rid] = "stick_tier1_pk_capable"
        selected_counts["stick_tier1_pk_capable"] += 1
        selected_tier_counts["stick"][tier] += 1

    remaining_neg = target_neg_total - len(selected_neg_ids)
    assert remaining_neg > 0
    for tier in ("M", "L", "XL"):
        pool = sorted(tier2_neg_by_tier[tier])
        take = min(TIER2_STRATA_TARGETS[tier], len(pool), remaining_neg)
        chosen = rng.sample(pool, take)
        chosen_set = set(chosen)
        for rid in pool:
            if rid in chosen_set:
                selected_neg_ids.append(rid)
                role_by_id[rid] = "stick_tier2_probing_nested"
                selected_counts["stick_tier2_probing_nested"] += 1
                selected_tier_counts["stick"][tier] += 1
            else:
                role_by_id[rid] = "background_bce_only"
        remaining_neg -= take

    pool_s = sorted(tier2_neg_by_tier["S"])
    assert len(pool_s) >= remaining_neg
    chosen_s = set(rng.sample(pool_s, remaining_neg))
    for rid in pool_s:
        if rid in chosen_s:
            selected_neg_ids.append(rid)
            role_by_id[rid] = "stick_tier2_probing_nested"
            selected_counts["stick_tier2_probing_nested"] += 1
            selected_tier_counts["stick"]["S"] += 1
        else:
            role_by_id[rid] = "background_bce_only"

    assert len(selected_pos_ids) == len(selected_neg_ids)

    # 3. Fill remaining schedule with non-viral background Broader RNAs (base BCE only)
    already_selected = set(selected_pos_ids) | set(selected_neg_ids)
    background_candidates = sorted(
        row["id"] for row in all_rows
        if row["id"] not in already_selected and row["id"] not in viral_excluded_ids
    )
    need_bg = TOTAL_STEPS - len(already_selected)
    assert need_bg > 0 and len(background_candidates) >= need_bg
    selected_bg_ids = rng.sample(background_candidates, need_bg)
    for rid in selected_bg_ids:
        # Ensure background draws do not receive auxiliary carrot or stick terms
        role_by_id[rid] = "background_bce_only"
        selected_counts["background_bce_only"] += 1

    id_to_tier = {row["id"]: row["tier"] for row in all_rows}
    for rid in selected_bg_ids:
        selected_tier_counts["background"][id_to_tier[rid]] += 1

    order = selected_pos_ids + selected_neg_ids + selected_bg_ids
    rng.shuffle(order)
    assert len(order) == len(set(order)) == TOTAL_STEPS
    assert not (set(order) & viral_excluded_ids)

    # Compact manifest for the selected schedule (plus full-corpus counts for auditing)
    schedule_roles = {rid: role_by_id[rid] for rid in order}
    manifest = {
        "schema_version": "pk_weighted_hygiene_v1",
        "seed": SEED,
        "total_steps": TOTAL_STEPS,
        "checkpoint_steps": list(CHECKPOINT_STEPS),
        "family_pk_cap": FAMILY_PK_CAP,
        "min_crossing_stem": MIN_CROSSING_STEM,
        "min_separation": MIN_SEPARATION,
        "inputs_sha256": {
            "train.jsonl.gz": train_sha,
            "validation.jsonl.gz": val_sha,
            "train_v3.tsv.gz": source_sha,
        },
        "order_sha256": digest_ids(order),
        "role_multipliers": ROLE_MULTIPLIERS,
        "pool_counts": dict(sorted(summary_pool_counts.items())),
        "selected_role_counts": dict(sorted(selected_counts.items())),
        "selected_tier_counts": {k: dict(sorted(v.items())) for k, v in sorted(selected_tier_counts.items())},
        "unique_selected_pk_family_groups": len(pos_by_family),
        "viral_excluded_count": len(viral_excluded_ids),
        "order": order,
        "schedule_roles": schedule_roles,
    }
    return manifest


def main():
    manifest = build_manifest()
    out_gz = OUT_DIR / "hygiene_manifest.json.gz"
    with gzip.open(out_gz, "wt", compresslevel=6) as stream:
        json.dump(manifest, stream, separators=(",", ":"))
    summary = {k: v for k, v in manifest.items() if k not in ("order", "schedule_roles")}
    summary["manifest_gz_sha256"] = sha256_file(out_gz)
    (OUT_DIR / "hygiene_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
