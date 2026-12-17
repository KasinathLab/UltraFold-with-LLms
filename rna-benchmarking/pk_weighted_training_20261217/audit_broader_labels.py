"""Audit Broader + Predicted Structures labels, evidence types, and pseudoknot quality."""

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

BENCH = Path(__file__).resolve().parent.parent
V3_DIR = BENCH / "weeks_rinalmo_v31_20261203"
CANDIDATE_DIR = V3_DIR / "v3_candidate"
SOURCE_TSV = V3_DIR / "v3_source/16_training_v3/train_v3.tsv.gz"
OUT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(BENCH / "pseudoknot_decode_20261102_v1"))
from decode import crossed_pairs, crossing_events  # noqa: E402


def group_half(group):
    key = ("spyder-pk-decode-v1/" + str(group)).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 2


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_source_metadata(path):
    meta = {}
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            meta[row["seq_id"]] = {
                "pk_evidence_label": row["pk_evidence_label"],
                "pk_weight_class": row["pk_weight_class"],
                "has_crossing_any_structure": row["has_crossing_any_structure"] == "1",
                "structure_source": row["structure_source"],
                "structure_sources": row["structure_sources"],
                "evidence": row["evidence"],
                "label_origin": row["label_origin"],
                "n_noncanonical_pairs": int(row["n_noncanonical_pairs"]),
                "riboswitch": row["riboswitch"] == "1",
                "has_measured_probing": row["has_measured_probing"] == "1",
                "n_pages": int(row["n_pages"]),
                "rfam_family": row["rfam_family"],
                "rfam_clan": row["rfam_clan"],
            }
    return meta


def contiguous_stems(pairs):
    pair_set = set(pairs)
    stems = []
    for i, j in sorted(pair_set):
        if (i - 1, j + 1) in pair_set:
            continue
        stem = []
        a, b = i, j
        while (a, b) in pair_set:
            stem.append((a, b))
            a += 1
            b -= 1
        stems.append(stem)
    return stems


def audit_split(jsonl_path, source_meta, split_label):
    total = 0
    by_evidence = defaultdict(lambda: Counter())
    by_evidence_tier = defaultdict(lambda: Counter())
    by_evidence_source = defaultdict(lambda: Counter())
    by_pk_class = defaultdict(lambda: Counter())
    by_pk_label = defaultdict(lambda: Counter())
    by_label_origin = defaultdict(lambda: Counter())
    family_groups_pk = defaultdict(set)
    family_groups_neg = defaultdict(set)
    neg_crossing_any_struct = defaultdict(Counter)
    pk_stem_stats = defaultdict(lambda: Counter())
    label_mask_present = 0
    noncanonical_stats = defaultdict(Counter)

    with gzip.open(jsonl_path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            total += 1
            ev = row["evidence_type"]
            tier = row["tier"]
            has_pk = bool(row["has_pk"])
            vis_pk = bool(row["pk_visible_to_window_loss"])
            src = row["source_id"]
            origin = row["label_origin"]
            fg = row["family_group"]
            m = source_meta.get(row["george_seq_id"], {})
            pk_cls = m.get("pk_weight_class", "missing")
            pk_lbl = m.get("pk_evidence_label", "missing")
            any_cross = m.get("has_crossing_any_structure", False)
            noncan = m.get("n_noncanonical_pairs", 0)
            n_pairs = len(row["pairs"])

            if "label_mask" in row:
                label_mask_present += 1

            by_evidence[ev]["total"] += 1
            by_evidence[ev]["has_pk"] += int(has_pk)
            by_evidence[ev]["pk_visible"] += int(has_pk and vis_pk)
            by_evidence[ev]["nested"] += int(not has_pk)
            by_evidence[ev]["nested_nonempty"] += int((not has_pk) and n_pairs > 0)
            by_evidence[ev]["nested_no_alt_pk"] += int((not has_pk) and (not any_cross))
            by_evidence[ev]["riboswitch"] += int(m.get("riboswitch", False))
            by_evidence[ev]["measured_probing"] += int(m.get("has_measured_probing", False))

            by_evidence_tier[f"{ev}|{tier}"]["total"] += 1
            by_evidence_tier[f"{ev}|{tier}"]["pk_visible"] += int(has_pk and vis_pk)
            by_evidence_tier[f"{ev}|{tier}"]["nested"] += int(not has_pk)

            by_evidence_source[f"{ev}|{src}"]["total"] += 1
            by_evidence_source[f"{ev}|{src}"]["has_pk"] += int(has_pk)
            by_evidence_source[f"{ev}|{src}"]["pk_visible"] += int(has_pk and vis_pk)
            by_evidence_source[f"{ev}|{src}"]["nested"] += int(not has_pk)
            by_evidence_source[f"{ev}|{src}"]["nested_alt_pk"] += int((not has_pk) and any_cross)

            by_label_origin[f"{ev}|{origin}"]["total"] += 1
            by_label_origin[f"{ev}|{origin}"]["has_pk"] += int(has_pk)
            by_label_origin[f"{ev}|{origin}"]["nested"] += int(not has_pk)

            if has_pk:
                family_groups_pk[ev].add(fg)
                by_pk_class[f"{ev}|{pk_cls}"]["total"] += 1
                by_pk_class[f"{ev}|{pk_cls}"]["pk_visible"] += int(vis_pk)
                by_pk_class[f"{ev}|{pk_cls}"][f"tier_{tier}"] += 1
                by_pk_label[f"{ev}|{pk_lbl}"]["total"] += 1
                by_pk_label[f"{ev}|{pk_lbl}"]["pk_visible"] += int(vis_pk)

                # Inspect crossing pair counts and minimum stem support
                pairs_set = {tuple(p) for p in row["pairs"] if p[1] - p[0] >= 4}
                cp = crossed_pairs(pairs_set)
                stems = contiguous_stems(pairs_set)
                pair_to_len = {pair: len(st) for st in stems for pair in st}
                pk_stem_stats[ev]["pk_rnas"] += 1
                pk_stem_stats[ev]["total_crossing_pairs"] += len(cp)
                if cp:
                    min_cross_stem = min(pair_to_len[p] for p in cp)
                    max_cross_stem = max(pair_to_len[p] for p in cp)
                    pk_stem_stats[ev][f"min_stem_ge_2"] += int(min_cross_stem >= 2)
                    pk_stem_stats[ev][f"min_stem_ge_3"] += int(min_cross_stem >= 3)
                    pk_stem_stats[ev][f"max_stem_ge_3"] += int(max_cross_stem >= 3)
                    pk_stem_stats[ev][f"has_isolated_crossing"] += int(min_cross_stem == 1)
            else:
                family_groups_neg[ev].add(fg)
                neg_crossing_any_struct[ev]["alt_pk"] += int(any_cross)
                neg_crossing_any_struct[ev]["clean_nested"] += int(not any_cross)

            noncanonical_stats[ev]["has_noncanonical"] += int(noncan > 0)
            noncanonical_stats[ev]["canonical_only"] += int(noncan == 0)

    return {
        "split": split_label,
        "sha256": sha256_file(jsonl_path),
        "total_rows": total,
        "label_mask_present_rows": label_mask_present,
        "by_evidence": {k: dict(v) for k, v in sorted(by_evidence.items())},
        "by_evidence_tier": {k: dict(v) for k, v in sorted(by_evidence_tier.items())},
        "by_evidence_source": {k: dict(v) for k, v in sorted(by_evidence_source.items())},
        "by_label_origin": {k: dict(v) for k, v in sorted(by_label_origin.items())},
        "by_pk_class": {k: dict(v) for k, v in sorted(by_pk_class.items())},
        "by_pk_label": {k: dict(v) for k, v in sorted(by_pk_label.items())},
        "unique_family_groups_pk": {k: len(v) for k, v in sorted(family_groups_pk.items())},
        "unique_family_groups_neg": {k: len(v) for k, v in sorted(family_groups_neg.items())},
        "neg_alt_structure_pk": {k: dict(v) for k, v in sorted(neg_crossing_any_struct.items())},
        "pk_stem_stats": {k: dict(v) for k, v in sorted(pk_stem_stats.items())},
        "noncanonical_stats": {k: dict(v) for k, v in sorted(noncanonical_stats.items())},
    }


def audit_validation_halves(val_path, source_meta):
    halves = {0: defaultdict(Counter), 1: defaultdict(Counter)}
    totals = {0: Counter(), 1: Counter()}
    with gzip.open(val_path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            h = group_half(row["split_group"])
            ev = row["evidence_type"]
            m = source_meta.get(row["george_seq_id"], {})
            has_pk = bool(row["has_pk"])
            totals[h]["total"] += 1
            totals[h]["has_pk"] += int(has_pk)
            totals[h]["nested"] += int(not has_pk)
            totals[h][f"tier_{row['tier']}"] += 1
            if has_pk:
                totals[h][f"pk_tier_{row['tier']}"] += 1
                totals[h][f"pk_class_{m.get('pk_weight_class', 'missing')}"] += 1
            halves[h][ev]["total"] += 1
            halves[h][ev]["has_pk"] += int(has_pk)
            halves[h][ev]["nested"] += int(not has_pk)
    return {
        "calibration_half_0": {
            "totals": dict(totals[0]),
            "by_evidence": {k: dict(v) for k, v in sorted(halves[0].items())},
        },
        "confirmation_half_1": {
            "totals": dict(totals[1]),
            "by_evidence": {k: dict(v) for k, v in sorted(halves[1].items())},
        },
    }


def main():
    meta = load_source_metadata(SOURCE_TSV)
    train_audit = audit_split(CANDIDATE_DIR / "train.jsonl.gz", meta, "train")
    val_audit = audit_split(CANDIDATE_DIR / "validation.jsonl.gz", meta, "validation")
    val_halves = audit_validation_halves(CANDIDATE_DIR / "validation.jsonl.gz", meta)

    report = {
        "source_tsv_sha256": sha256_file(SOURCE_TSV),
        "train": train_audit,
        "validation": val_audit,
        "validation_halves": val_halves,
    }
    out_path = OUT_DIR / "data_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["train"]["by_evidence"], indent=2))
    print("--- PK WEIGHT CLASS (TRAIN) ---")
    print(json.dumps(report["train"]["by_pk_class"], indent=2))
    print("--- PK EVIDENCE LABEL (TRAIN) ---")
    print(json.dumps(report["train"]["by_pk_label"], indent=2))
    print("--- BY EVIDENCE & TIER (TRAIN) ---")
    print(json.dumps(report["train"]["by_evidence_tier"], indent=2))
    print("--- BY EVIDENCE & SOURCE (TRAIN) ---")
    print(json.dumps(report["train"]["by_evidence_source"], indent=2))
    print("--- NEG ALT STRUCT PK (TRAIN) ---")
    print(json.dumps(report["train"]["neg_alt_structure_pk"], indent=2))
    print("--- PK STEM STATS (TRAIN) ---")
    print(json.dumps(report["train"]["pk_stem_stats"], indent=2))
    print("--- UNIQUE FAMILY GROUPS PK / NEG (TRAIN) ---")
    print("PK:", report["train"]["unique_family_groups_pk"])
    print("NEG:", report["train"]["unique_family_groups_neg"])
    print("--- VALIDATION HALVES ---")
    print(json.dumps(report["validation_halves"], indent=2))


if __name__ == "__main__":
    main()
