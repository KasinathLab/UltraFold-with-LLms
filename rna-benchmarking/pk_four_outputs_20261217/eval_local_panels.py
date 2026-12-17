"""Evaluate frozen Broader epoch-3 RiNALMo 4-output decoder on CASP17 and Weeks21."""

import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

from four_output_decoder import (
    BENCH_ROOT,
    LOCKED_OUTPUT_LABELS,
    conflict_repelled_decode,
    crossing_stem_filter,
    decode_four_outputs,
    dp_noncrossing_matrix,
    dp_noncrossing_subset,
    greedy_decode,
    summarize_four_outputs,
    validate_matching,
)

from decode import crossing_events
from pk_audit import atomic, metrics
from pk_weight import window_probabilities

OUT_DIR = Path(__file__).resolve().parent
BROAD = BENCH_ROOT / "weeks_rinalmo_v31_20261203"
CHECKPOINT = BENCH_ROOT / "casp17_nonviral_20261215/checkpoints/RiNALMo/output_after_training/epoch_3.pt"
CASP_DIR = BENCH_ROOT / "casp17_nonviral_20261215"
NUCLEO_DIR = BENCH_ROOT / "nucleo_weeks_20261215"
WEEKS_JSON = BENCH_ROOT / "four_method_input_comparison_20261006_v1/panels/weeks.json"
SHAPE_BPP_DIR = BENCH_ROOT / "shape_guided_physics_weeks22_20261009_v1/bpp/RNAstructure/shape_physics"
PRUNE_TAR = BROAD / "pk_prune_rescue_v1/per_rna_results.tar.gz"
CANONICAL = {"AU", "UA", "CG", "GC", "GU", "UG"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_predictor():
    for folder in (
        BENCH_ROOT / "physics_bypass_comparison_20261023_v1",
        BENCH_ROOT / "physics_bypass_comparison_20261023_v1/src",
    ):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    import bypass
    import rnet_pipeline as pipeline

    pipeline.R.BENCH = BENCH_ROOT
    pipeline.CSRC = BENCH_ROOT / "rinalmo professor 6way repair/source_evidence"
    pipeline.DSRC = BENCH_ROOT / "professor unified dgrna rinalmo/dgrna/source_evidence"

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    expected_sha = json.loads(CHECKPOINT.with_name("summary.json").read_text())["best_checkpoint_sha256"]
    assert sha256(CHECKPOINT) == expected_sha
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    condition = saved["condition"]
    assert condition["family"] == "RiNALMo" and condition["route"] == "output_after_training"

    predictor = pipeline.Predictor("RiNALMo", True)
    predictor.backbone.eval()
    adapters = predictor.build_heads(True, condition["encoding"])
    weights = {n: p for n, p in predictor.backbone.named_parameters() if "lora_" in n}
    assert weights.keys() == saved["lora_state_dict"].keys()
    with torch.no_grad():
        for name, param in weights.items():
            param.copy_(saved["lora_state_dict"][name])
    for module, key in zip(adapters, ("head_state_dict", "early_state_dict", "late_state_dict"), strict=True):
        module.load_state_dict(saved[key], strict=True)
        module.eval()
    return predictor, adapters, condition, bypass, pipeline


def single_pass_probabilities(predictor, adapters, bypass, sequence, signal, valid, prior, weights, allowed_mask=None):
    """Run one forward pass across sequence windows and fuse at requested physics weights."""
    length = len(sequence)
    logits = []
    coverage = np.zeros(prior.shape, dtype=np.uint8)
    with torch.inference_mode():
        for start, stop in bypass.windows(length):
            physics = torch.as_tensor(prior[start:stop, start:stop], device="cuda", dtype=torch.float32)
            neural = predictor.forward(sequence[start:stop], signal[start:stop], valid[start:stop], physics, *adapters)
            logits.append(((start, stop), neural, physics))
            coverage[start:stop, start:stop] += 1

    matrices = {}
    for w in weights:
        mat = window_probabilities(bypass, logits, prior, coverage, w)
        if allowed_mask is not None:
            mat = np.where(allowed_mask, mat, 0.0)
        matrices[w] = mat
    return matrices


def evaluate_matrix_suite(probs, gold, ge, seq_id, observed_mask=None):
    """Compute both locked 4-output predictions and exploratory matrix-level ablations."""
    locked = decode_four_outputs(probs[1.0], probs[0.25], probs[0.0])
    orig_100 = greedy_decode(probs[1.0], threshold=0.50, min_separation=4)
    if observed_mask is not None:
        for pairs in [*locked.values(), orig_100]:
            validate_matching(pairs, observed=observed_mask)

    out1 = locked["output_1_nested_safe"]
    out2 = locked["output_2_balanced_primary"]
    out3 = locked["output_3_pk_sensitive"]
    out4 = locked["output_4_neural_led"]

    # Matrix-dependent exploratory ablations (not tuned on calibration).
    exp = dict(
        out1_matrix_dp=dp_noncrossing_matrix(probs[1.0], threshold=0.50, min_separation=4),
        out3_stem2=crossing_stem_filter(out3, min_support=2),
        out3_stem3=crossing_stem_filter(out3, min_support=3),
        out4_stem2=crossing_stem_filter(out4, min_support=2),
        out4_repel_025=conflict_repelled_decode(probs[0.25], out2, repel_scale=0.0, whole_stem_repel=False),
        out4_repel_stem_025=conflict_repelled_decode(probs[0.25], out2, repel_scale=0.0, whole_stem_repel=True),
        out4_repel_000=conflict_repelled_decode(probs[0.0], out2, repel_scale=0.0, whole_stem_repel=False),
        w050_greedy=greedy_decode(probs[0.50], threshold=0.50, min_separation=4),
    )

    locked_list = [out1, out2, out3, out4]
    record = dict(
        id=seq_id,
        pk=bool(ge),
        scores=[metrics(p, gold, ge, crossing_events) for p in locked_list],
        pairs=[sorted(p) for p in locked_list],
        orig_score=metrics(orig_100, gold, ge, crossing_events),
        orig_pairs=sorted(orig_100),
        exploratory={
            name: dict(score=metrics(p, gold, ge, crossing_events), pairs=sorted(p))
            for name, p in exp.items()
        },
    )
    return record


def evaluate_casp17(predictor, adapters, condition, bypass, pipeline):
    panel = json.loads((CASP_DIR / "panel.json").read_text())["rows"]
    saved_scores = json.loads((CASP_DIR / "scores.json").read_text())
    records = []
    nucleo_records = []

    for row in panel:
        tid = row["id"]
        seq = row["sequence"]
        prior = np.load(CASP_DIR / "features/bpp" / f"{hashlib.sha256(tid.encode()).hexdigest()[:16]}.npy")
        prof = np.load(CASP_DIR / "features" / f"{tid}.profile.npy")
        val = np.load(CASP_DIR / "features" / f"{tid}.valid.npy")
        signal, valid = pipeline.encode_signal(prof[:, 0], val, condition["encoding"])
        obs = set(row["observed"])
        obs_arr = np.array([i in obs for i in range(len(seq))], dtype=bool)
        allowed = np.array(
            [[i in obs and j in obs and seq[i] + seq[j] in CANONICAL for j in range(len(seq))] for i in range(len(seq))]
        )
        probs = single_pass_probabilities(
            predictor, adapters, bypass, seq, signal, valid, prior, (1.0, 0.50, 0.25, 0.0), allowed_mask=allowed
        )
        gold = {tuple(p) for p in row["reference"] if set(p) <= obs}
        ge = crossing_events(gold)
        rec = evaluate_matrix_suite(probs, gold, ge, tid, observed_mask=obs_arr)

        # Replay parity assertion against CASP17 saved scores.json.
        saved_orig = next(s for s in saved_scores if s["target"] == tid and s["model"] == "RiNALMo")
        saved_pr = next(s for s in saved_scores if s["target"] == tid and s["model"] == "RiNALMo prune + rescue")
        assert [list(p) for p in rec["orig_pairs"]] == saved_orig["pairs"], f"CASP17 orig mismatch on {tid}"
        assert [list(p) for p in rec["pairs"][1]] == saved_pr["pairs"], f"CASP17 prune+rescue mismatch on {tid}"
        records.append(rec)

        nucleo_pred = {tuple(p) for p in row["nucleo"] if set(p) <= obs}
        nucleo_records.append(
            dict(id=tid, pk=bool(ge), scores=[metrics(nucleo_pred, gold, ge, crossing_events)], pairs=[sorted(nucleo_pred)])
        )

    summary = summarize_four_outputs(records, names=LOCKED_OUTPUT_LABELS, primary_idx=1)
    nucleo_sum = summarize_four_outputs(nucleo_records, names=("nucleo_frozen_rank1",), primary_idx=0)
    return dict(
        summary=summary,
        nucleo_frozen_rank1=nucleo_sum["rank1"],
        per_target=records,
    )


def load_weeks_rows():
    source = json.loads(WEEKS_JSON.read_text())
    rows = [r for r in source if "virus" not in r["id"].lower()]
    assert len(rows) == 21
    return sorted(rows, key=lambda r: (r["length"], r["id"]))


def evaluate_weeks(predictor, adapters, condition, bypass, pipeline, mode):
    assert mode in ("rnet", "measured_shape")
    rows = load_weeks_rows()

    # Load transfer reference for parity check on measured_shape.
    transfer_ref = {}
    if mode == "measured_shape":
        with tarfile.open(PRUNE_TAR) as tf:
            for item in json.load(tf.extractfile("transfer/00250.json")):
                if item["panel"] == "Weeks21_measured":
                    transfer_ref[item["id"]] = item

    records = []
    for row in rows:
        rid, seq = row["id"], row["sequence"]
        key = hashlib.sha256(rid.encode()).hexdigest()[:16]
        if mode == "rnet":
            prior = np.load(NUCLEO_DIR / "broader_rnet_features/bpp" / f"{key}.npy")
            raw_sig = np.load(row["rnet_path"])[:, 0]
            raw_val = np.load(row["rnet_validity_path"])
        else:
            prior = np.load(SHAPE_BPP_DIR / f"{key}.npy")
            raw_sig = np.array([0.0 if x is None else x for x in row["reactivity"]], dtype=np.float32)
            raw_val = np.asarray(row["validity"])

        signal, valid = pipeline.encode_signal(raw_sig, raw_val, condition["encoding"])
        probs = single_pass_probabilities(predictor, adapters, bypass, seq, signal, valid, prior, (1.0, 0.50, 0.25, 0.0))
        gold = {tuple(p) for p in row["pairs"]}
        ge = crossing_events(gold)
        rec = evaluate_matrix_suite(probs, gold, ge, rid)
        rec["length"] = len(seq)

        if mode == "measured_shape":
            ref = transfer_ref[rid]
            assert [list(p) for p in rec["orig_pairs"]] == ref["predictions"][0], f"Weeks measured orig mismatch on {rid}"
            assert [list(p) for p in rec["pairs"][1]] == ref["predictions"][1], f"Weeks measured prune+rescue mismatch on {rid}"
        records.append(rec)

    summary_21 = summarize_four_outputs(records, names=LOCKED_OUTPUT_LABELS, primary_idx=1)
    short_records = [r for r in records if r["length"] <= 600]
    long_records = [r for r in records if r["length"] > 600]
    return dict(
        all_21=summary_21,
        short_17=summarize_four_outputs(short_records, names=LOCKED_OUTPUT_LABELS, primary_idx=1),
        long_4=summarize_four_outputs(long_records, names=LOCKED_OUTPUT_LABELS, primary_idx=1),
        per_rna=records,
    )


def evaluate_weeks17_vs_nucleo(rnet_eval, shape_eval):
    """Compare Spyder-Fold 4 outputs against Nucleo 5 diffusion samples on 17 short Weeks RNAs."""
    nucleo_data = json.loads((OUT_DIR / "nucleo_weeks17_samples.json").read_text())["rows"]
    weeks_map = {r["id"]: r for r in load_weeks_rows()}
    saved_nucleo_scores = json.loads((NUCLEO_DIR / "scores.json").read_text())["rows"]

    nucleo_records = []
    spyder_rnet_records = []
    spyder_shape_records = []

    rnet_by_id = {r["id"]: r for r in rnet_eval["per_rna"]}
    shape_by_id = {r["id"]: r for r in shape_eval["per_rna"]}

    for n_row in nucleo_data:
        tid = n_row["id"]
        w_row = weeks_map[tid]
        seq = w_row["sequence"]
        # Use Nucleo rank-1 observed positions & canonical filter identically to nucleo_weeks_20261215/compare.py
        obs = set(n_row["samples_ranked_by_plddt"][0]["observed"])
        keep = lambda p: p[0] in obs and p[1] in obs and p[1] - p[0] >= 4 and seq[p[0]] + seq[p[1]] in CANONICAL
        gold = {tuple(p) for p in w_row["pairs"] if keep(p)}
        ge = crossing_events(gold)

        # Verify Nucleo Rank-1 matches saved scores.json.
        n_samples = []
        n_scores = []
        for s in n_row["samples_ranked_by_plddt"]:
            sp = {tuple(p) for p in s["pairs"] if keep(p)}
            n_samples.append(sorted(sp))
            n_scores.append(metrics(sp, gold, ge, crossing_events))

        saved_r1 = next(x for x in saved_nucleo_scores if x["target"] == tid and x["model"] == "Nucleo post-CASP · sequence")
        assert abs(n_scores[0][0] - saved_r1["structure_f1"]) < 1e-12, f"Nucleo F1 mismatch on {tid}"

        nucleo_records.append(dict(id=tid, pk=bool(ge), scores=n_scores, pairs=n_samples))

        for target_list, src in ((spyder_rnet_records, rnet_by_id[tid]), (spyder_shape_records, shape_by_id[tid])):
            filtered_pairs = [[p for p in plist if keep(p)] for plist in src["pairs"]]
            filtered_scores = [metrics({tuple(p) for p in plist}, gold, ge, crossing_events) for plist in filtered_pairs]
            target_list.append(dict(id=tid, pk=bool(ge), scores=filtered_scores, pairs=filtered_pairs))

    nucleo_names = tuple(f"nucleo_plddt_rank_{i + 1}" for i in range(5))
    return dict(
        nucleo_5_samples=summarize_four_outputs(nucleo_records, names=nucleo_names, primary_idx=0),
        spyder_rnet_short17=summarize_four_outputs(spyder_rnet_records, names=LOCKED_OUTPUT_LABELS, primary_idx=1),
        spyder_shape_short17=summarize_four_outputs(spyder_shape_records, names=LOCKED_OUTPUT_LABELS, primary_idx=1),
    )


def summarize_exploratory_ablations(casp_records, rnet_records, shape_records):
    """Summarize matrix-dependent exploratory ablations separately from locked results."""
    out = {}
    for label, recs in (("casp17", casp_records), ("weeks21_rnet", rnet_records), ("weeks21_measured_shape", shape_records)):
        # Evaluate each exploratory single variant + exploratory 4-output combos.
        variant_names = (
            "orig_w100",
            "out1_locked",
            "out1_matrix_dp",
            "out2_locked",
            "out3_locked_w025",
            "out3_stem2",
            "out3_stem3",
            "out4_locked_w000",
            "out4_stem2",
            "out4_repel_025",
            "out4_repel_stem_025",
            "out4_repel_000",
            "w050_greedy",
        )
        single_recs = []
        for r in recs:
            s = [
                r["orig_score"],
                r["scores"][0],
                r["exploratory"]["out1_matrix_dp"]["score"],
                r["scores"][1],
                r["scores"][2],
                r["exploratory"]["out3_stem2"]["score"],
                r["exploratory"]["out3_stem3"]["score"],
                r["scores"][3],
                r["exploratory"]["out4_stem2"]["score"],
                r["exploratory"]["out4_repel_025"]["score"],
                r["exploratory"]["out4_repel_stem_025"]["score"],
                r["exploratory"]["out4_repel_000"]["score"],
                r["exploratory"]["w050_greedy"]["score"],
            ]
            p = [
                r["orig_pairs"],
                r["pairs"][0],
                r["exploratory"]["out1_matrix_dp"]["pairs"],
                r["pairs"][1],
                r["pairs"][2],
                r["exploratory"]["out3_stem2"]["pairs"],
                r["exploratory"]["out3_stem3"]["pairs"],
                r["pairs"][3],
                r["exploratory"]["out4_stem2"]["pairs"],
                r["exploratory"]["out4_repel_025"]["pairs"],
                r["exploratory"]["out4_repel_stem_025"]["pairs"],
                r["exploratory"]["out4_repel_000"]["pairs"],
                r["exploratory"]["w050_greedy"]["pairs"],
            ]
            single_recs.append(dict(id=r["id"], pk=r["pk"], scores=s, pairs=p))

        singles = summarize_four_outputs(single_recs, names=variant_names, primary_idx=3)["per_output"]

        # Exploratory 4-output ensembles replacing Out3 / Out4 with matrix prototypes.
        combos = {
            "locked_v1": (1, 3, 4, 7),
            "exp_stem2_w000": (1, 3, 5, 7),
            "exp_stem2_repel025": (1, 3, 5, 9),
            "exp_w025_repel025": (1, 3, 4, 9),
            "exp_stem2_repel000": (1, 3, 5, 11),
            "exp_matdp_stem2_repel000": (2, 3, 5, 11),
        }
        combo_summaries = {}
        for cname, idxs in combos.items():
            cnames = tuple(variant_names[i] for i in idxs)
            crecs = [
                dict(
                    id=sr["id"],
                    pk=sr["pk"],
                    scores=[sr["scores"][i] for i in idxs],
                    pairs=[sr["pairs"][i] for i in idxs],
                )
                for sr in single_recs
            ]
            combo_summaries[cname] = summarize_four_outputs(crecs, names=cnames, primary_idx=1)

        out[label] = dict(single_variants=singles, exploratory_4output_combos=combo_summaries)
    return out


def main():
    lock_payload = json.loads((OUT_DIR / "calibration_lock.json").read_text())
    assert lock_payload["status"] == "LOCKED_ON_CALIBRATION"

    predictor, adapters, condition, bypass, pipeline = load_predictor()
    casp_eval = evaluate_casp17(predictor, adapters, condition, bypass, pipeline)
    rnet_eval = evaluate_weeks(predictor, adapters, condition, bypass, pipeline, "rnet")
    shape_eval = evaluate_weeks(predictor, adapters, condition, bypass, pipeline, "measured_shape")
    weeks17_nucleo = evaluate_weeks17_vs_nucleo(rnet_eval, shape_eval)
    exploratory = summarize_exploratory_ablations(
        casp_eval["per_target"], rnet_eval["per_rna"], shape_eval["per_rna"]
    )

    output = dict(
        checkpoint_sha=sha256(CHECKPOINT),
        locked_recipe=lock_payload["locked_recipe"],
        casp17=casp_eval,
        weeks21_rnet={k: v for k, v in rnet_eval.items() if k != "per_rna"},
        weeks21_measured_shape={k: v for k, v in shape_eval.items() if k != "per_rna"},
        weeks17_short_vs_nucleo=weeks17_nucleo,
        exploratory_matrix_ablations_uncalibrated=exploratory,
        weeks_per_rna_rnet=rnet_eval["per_rna"],
        weeks_per_rna_measured_shape=shape_eval["per_rna"],
    )
    atomic(OUT_DIR / "local_panels_eval.json", output)
    print("Saved local panels evaluation -> local_panels_eval.json")


if __name__ == "__main__":
    main()
