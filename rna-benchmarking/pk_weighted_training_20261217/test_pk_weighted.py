"""Local unit, integration, and real-GPU smoke tests for Track B PK-weighted training."""

import copy
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
for _p in (
    HERE,
    BENCH / "physics_bypass_comparison_20261023_v1/src",
    BENCH / "pseudoknot_decode_20261102_v1",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decode import crossing_events  # noqa: E402
from pk_weighted_loss import (  # noqa: E402
    CARROT_ROLES,
    STICK_ROLES,
    compute_window_pk_weighted_loss,
    crossing_negative_mask,
    fuse_logits_weighted,
    get_arm_config,
    prepare_crossing_supervision,
)
from selection_metric import (  # noqa: E402
    GuardedSelectionConfig,
    compute_composite_score,
    evaluate_confirmation,
    score_rna_all_tracks,
    select_locked_checkpoint,
    summarize_top4_panel,
    summarize_track,
)
from train_pk_weighted import (  # noqa: E402
    EXPECTED_INITIAL_SHA,
    build_supervision,
    load_hygiene_manifest,
    lr_multiplier,
    predict_three_regimes,
    set_deterministic_seed,
    sha256_file,
)


def _synthetic_pk_rna():
    """Create a 40-nt canonical H-type pseudoknot with two 4-bp crossing stems."""
    # Stem A: (2,19), (3,18), (4,17), (5,16)  -> G-C pairs
    # Stem B: (10,33), (11,32), (12,31), (13,30) -> A-U / G-C pairs crossing Stem A
    seq = list("A" * 40)
    stem_a = [(2, 19), (3, 18), (4, 17), (5, 16)]
    stem_b = [(10, 33), (11, 32), (12, 31), (13, 30)]
    for i, j in stem_a:
        seq[i], seq[j] = "G", "C"
    for i, j in stem_b:
        seq[i], seq[j] = "C", "G"
    return "".join(seq), stem_a, stem_b, stem_a + stem_b


def _synthetic_nested_rna():
    """Create a 40-nt canonical nested RNA with two disjoint 4-bp stems."""
    seq = list("A" * 40)
    stem_1 = [(2, 15), (3, 14), (4, 13), (5, 12)]
    stem_2 = [(20, 35), (21, 34), (22, 33), (23, 32)]
    for i, j in stem_1 + stem_2:
        seq[i], seq[j] = "G", "C"
    return "".join(seq), stem_1 + stem_2


def test_hygiene_manifest_integrity():
    manifest_path = HERE / "hygiene_manifest.json.gz"
    manifest = load_hygiene_manifest(manifest_path)
    assert manifest["total_steps"] == 16384
    assert len(manifest["order"]) == 16384

    counts = manifest["selected_role_counts"]
    n_carrot = sum(v for k, v in counts.items() if k in CARROT_ROLES)
    n_stick = sum(v for k, v in counts.items() if k in STICK_ROLES)
    assert n_carrot == n_stick == 2864, (n_carrot, n_stick)
    assert manifest["unique_selected_pk_family_groups"] >= 650

    # Verify all 4 length tiers appear in both carrot and stick selections
    for group in ("carrot", "stick"):
        for tier in ("S", "M", "L", "XL"):
            assert manifest["selected_tier_counts"][group][tier] > 0, (group, tier)

    # Cross-check against train.jsonl.gz: NO comparative/projected RNA ever gets a stick role
    roles = manifest["schedule_roles"]
    train_path = BENCH / "weeks_rinalmo_v31_20261203/v3_candidate/train.jsonl.gz"
    checked = 0
    with gzip.open(train_path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            rid = row["id"]
            if rid not in roles:
                continue
            checked += 1
            role = roles[rid]
            if role in STICK_ROLES:
                assert row["evidence_type"] == "2_probing_model", row["id"]
                assert not row["has_pk"], row["id"]
                assert row["label_origin"] in ("individual", "probing_guided_fold_benchmark")
            elif role in CARROT_ROLES:
                assert row["has_pk"] and row["pk_visible_to_window_loss"], row["id"]
                assert row["evidence_type"] in ("2_probing_model", "3_comparative"), row["id"]
    assert checked == 16384
    print("PASS: test_hygiene_manifest_integrity")


def test_control_equals_plain_bce():
    seq, _, _, pairs = _synthetic_pk_rna()
    n = len(seq)
    win_list, gold, masks, cov = build_supervision(n, pairs, lambda L: [(0, L)])
    denom = int(np.count_nonzero(cov))
    torch.manual_seed(7)
    head = torch.randn((n, n), dtype=torch.float32, requires_grad=True)
    head_ref = head.detach().clone().requires_grad_(True)
    prior = torch.full((n, n), 0.01, dtype=torch.float32)

    cfg = get_arm_config("control")
    loss, diag = compute_window_pk_weighted_loss(
        head_logits=head,
        physics_prior=prior,
        gold_block=gold,
        window_mask=masks[0],
        coverage_block=cov,
        denominator=denom,
        window_bounds=win_list[0],
        config=cfg,
        role="carrot_probing",
        has_pk=True,
    )
    assert not diag["aux_active"] and diag["carrot_loss"] == 0.0 and diag["stick_loss"] == 0.0

    m = torch.as_tensor(masks[0], dtype=torch.bool)
    ref_loss = (
        F.binary_cross_entropy_with_logits(
            head_ref[m],
            torch.as_tensor(gold[masks[0]], dtype=torch.float32),
            pos_weight=torch.tensor(50.0),
            reduction="none",
        )
        / torch.as_tensor(cov[masks[0]], dtype=torch.float32)
    ).sum() / float(denom)

    loss.backward()
    ref_loss.backward()
    assert torch.allclose(loss, ref_loss, atol=1e-7)
    assert torch.allclose(head.grad, head_ref.grad, atol=1e-7)
    print("PASS: test_control_equals_plain_bce")


def test_carrot_overcomes_negative_prior_and_focuses_bottleneck():
    seq, stem_a, stem_b, pairs = _synthetic_pk_rna()
    n = len(seq)
    win_list, gold, masks, cov = build_supervision(n, pairs, lambda L: [(0, L)])
    denom = int(np.count_nonzero(cov))
    sup = prepare_crossing_supervision(pairs, seq, win_list, masks, cov, min_stem_len=2)
    assert len(sup["clean_pairs"]) == 8
    assert len(sup["couple_coverage"]) == 1

    # Major stem A has strong RNAstructure prior (0.95); crossing stem B has zero prior (0.00 -> -13.8)
    prior = torch.zeros((n, n), dtype=torch.float32)
    for i, j in stem_a:
        prior[i, j] = prior[j, i] = 0.95

    head = torch.zeros((n, n), dtype=torch.float32, requires_grad=True)
    head_ctrl = torch.zeros((n, n), dtype=torch.float32, requires_grad=True)
    cfg = get_arm_config("pk_balanced")
    loss, diag = compute_window_pk_weighted_loss(
        head_logits=head,
        physics_prior=prior,
        gold_block=gold,
        window_mask=masks[0],
        coverage_block=cov,
        denominator=denom,
        window_bounds=(0, n),
        config=cfg,
        role="carrot_comp_strong",
        window_pos_pairs=sup["window_pos_pairs"][0],
        total_clean_pairs=len(sup["clean_pairs"]),
        window_stem_couples=sup["window_stem_couples"][0],
        couple_coverage=sup["couple_coverage"],
        has_pk=True,
    )
    loss_ctrl, _ = compute_window_pk_weighted_loss(
        head_logits=head_ctrl,
        physics_prior=prior,
        gold_block=gold,
        window_mask=masks[0],
        coverage_block=cov,
        denominator=denom,
        window_bounds=(0, n),
        config=get_arm_config("control"),
        role="carrot_comp_strong",
        has_pk=True,
    )
    assert diag["aux_active"] and diag["carrot_loss"] > 0.0 and diag["carrot_couple_loss"] > 0.0
    loss.backward()
    loss_ctrl.backward()
    carrot_only_grad = head.grad - head_ctrl.grad

    # Total gradient on suppressed Stem B must be negative and > 2x Stem A;
    # carrot-only gradient concentrates > 20x more strongly on bottleneck Stem B than satisfied Stem A.
    grad_a = np.mean([float(head.grad[i, j]) for i, j in stem_a])
    grad_b = np.mean([float(head.grad[i, j]) for i, j in stem_b])
    cgrad_a = np.mean([float(carrot_only_grad[i, j]) for i, j in stem_a])
    cgrad_b = np.mean([float(carrot_only_grad[i, j]) for i, j in stem_b])
    assert grad_b < 0.0 and cgrad_b < 0.0, (grad_b, cgrad_b)
    assert abs(grad_b) > 2.0 * abs(grad_a), (grad_a, grad_b)
    assert abs(cgrad_b) > 20.0 * abs(cgrad_a), (cgrad_a, cgrad_b)

    # Optimize head directly for 5 steps and verify fused Stem B logits strictly rise
    opt_head = torch.zeros((n, n), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([opt_head], lr=0.5)
    before = float(
        torch.stack([fuse_logits_weighted(opt_head, prior, 1.0)[i, j] for i, j in stem_b]).mean()
    )
    for _ in range(5):
        opt.zero_grad()
        l, _ = compute_window_pk_weighted_loss(
            head_logits=opt_head,
            physics_prior=prior,
            gold_block=gold,
            window_mask=masks[0],
            coverage_block=cov,
            denominator=denom,
            window_bounds=(0, n),
            config=cfg,
            role="carrot_probing",
            window_pos_pairs=sup["window_pos_pairs"][0],
            total_clean_pairs=len(sup["clean_pairs"]),
            window_stem_couples=sup["window_stem_couples"][0],
            couple_coverage=sup["couple_coverage"],
            has_pk=True,
        )
        l.backward()
        opt.step()
    after = float(
        torch.stack([fuse_logits_weighted(opt_head, prior, 1.0)[i, j] for i, j in stem_b]).mean()
    )
    assert after > before + 1.5, (before, after)
    print("PASS: test_carrot_overcomes_negative_prior_and_focuses_bottleneck")


def test_stick_suppresses_dual_regime_hard_negatives_only():
    seq, pairs = _synthetic_nested_rna()
    n = len(seq)
    win_list, gold, masks, cov = build_supervision(n, pairs, lambda L: [(0, L)])
    denom = int(np.count_nonzero(cov))

    # Create two false crossing positions interleaving stem_1 (2,15)..(5,12):
    # (7, 25) has high head_logit (+15.0) -> fires stick_100 and stick_025
    # (8, 26) has moderate head_logit (+5.0) -> safe at λ=1.00 (-8.8), fires stick_025 (+1.55)
    prior = torch.zeros((n, n), dtype=torch.float32)
    for i, j in pairs:
        prior[i, j] = prior[j, i] = 0.90
    head = torch.full((n, n), -6.0, dtype=torch.float32)
    for i, j in pairs:
        head[i, j] = head[j, i] = 4.0
    head[7, 25] = head[25, 7] = 15.0
    head[8, 26] = head[26, 8] = 5.0
    head.requires_grad_(True)

    # Compare pk_balanced against control to isolate the pure stick gradient
    head_ctrl = head.detach().clone().requires_grad_(True)
    loss_pk, diag = compute_window_pk_weighted_loss(
        head_logits=head,
        physics_prior=prior,
        gold_block=gold,
        window_mask=masks[0],
        coverage_block=cov,
        denominator=denom,
        window_bounds=(0, n),
        config=get_arm_config("pk_balanced"),
        role="stick_tier1_pk_capable",
        anchor_pairs_local=pairs,
        num_active_windows=1,
        has_pk=False,
        fully_observed=True,
    )
    loss_ctrl, _ = compute_window_pk_weighted_loss(
        head_logits=head_ctrl,
        physics_prior=prior,
        gold_block=gold,
        window_mask=masks[0],
        coverage_block=cov,
        denominator=denom,
        window_bounds=(0, n),
        config=get_arm_config("control"),
        role="stick_tier1_pk_capable",
        anchor_pairs_local=pairs,
        num_active_windows=1,
        has_pk=False,
        fully_observed=True,
    )
    assert diag["aux_active"] and diag["stick_100_loss"] > 0.0 and diag["stick_025_loss"] > 0.0
    loss_pk.backward()
    loss_ctrl.backward()
    stick_only_grad = head.grad - head_ctrl.grad

    # False crossings receive strictly positive gradient (descent pushes them DOWN)
    assert float(stick_only_grad[7, 25]) > 0.0
    assert float(stick_only_grad[8, 26]) > 0.0
    # True reference stems receive exact zero stick gradient
    for i, j in pairs:
        assert abs(float(stick_only_grad[i, j])) < 1e-8
    print("PASS: test_stick_suppresses_dual_regime_hard_negatives_only")


def test_hygiene_masks_and_untrusted_rows_ignored():
    seq, pairs = _synthetic_nested_rna()
    n = len(seq)
    win_list, gold, masks, cov = build_supervision(n, pairs, lambda L: [(0, L)])
    denom = int(np.count_nonzero(cov))
    prior = torch.zeros((n, n), dtype=torch.float32)
    head = torch.full((n, n), 16.0, dtype=torch.float32, requires_grad=True)
    cfg = get_arm_config("pk_balanced")

    # 1. background_bce_only (e.g. comparative nested) -> zero aux
    _, d1 = compute_window_pk_weighted_loss(
        head, prior, gold, masks[0], cov, denom, (0, n), cfg,
        role="background_bce_only", anchor_pairs_local=pairs, has_pk=False, fully_observed=True,
    )
    assert not d1["aux_active"] and d1["stick_loss"] == 0.0

    # 2. partially observed (label_mask has '0') -> stick blocked
    _, d2 = compute_window_pk_weighted_loss(
        head, prior, gold, masks[0], cov, denom, (0, n), cfg,
        role="stick_tier1_pk_capable", anchor_pairs_local=pairs, has_pk=False, fully_observed=False,
    )
    assert not d2["aux_active"] and d2["stick_loss"] == 0.0

    # 3. has_pk=True with stick role -> stick blocked
    _, d3 = compute_window_pk_weighted_loss(
        head, prior, gold, masks[0], cov, denom, (0, n), cfg,
        role="stick_tier1_pk_capable", anchor_pairs_local=pairs, has_pk=True, fully_observed=True,
    )
    assert not d3["aux_active"] and d3["stick_loss"] == 0.0

    # 4. Isolated 1-bp crossing and unobserved crossing endpoints excluded from carrot targets
    pk_seq, stem_a, stem_b, pk_pairs = _synthetic_pk_rna()
    obs = np.ones(len(pk_seq), dtype=bool)
    obs[10] = False  # masks pair (10, 33)
    w, _, m, c = build_supervision(len(pk_seq), pk_pairs, lambda L: [(0, L)], observed=obs)
    sup = prepare_crossing_supervision(pk_pairs, pk_seq, w, m, c, observed=obs, min_stem_len=2)
    assert (10, 33) not in sup["clean_pairs"]
    assert len(sup["clean_pairs"]) == 7  # 4 in stem_a + 3 remaining in stem_b

    # Isolated 1-bp crossing stem rejected when min_stem_len=2
    iso_pairs = stem_a + [(10, 33)]
    w2, _, m2, c2 = build_supervision(len(pk_seq), iso_pairs, lambda L: [(0, L)])
    sup_iso = prepare_crossing_supervision(iso_pairs, pk_seq, w2, m2, c2, min_stem_len=2)
    assert len(sup_iso["clean_pairs"]) == 0
    print("PASS: test_hygiene_masks_and_untrusted_rows_ignored")


def test_long_rna_sliding_window_inverse_coverage():
    import bypass

    length = 1200
    seq = list("A" * length)
    stem_a = [(302, 319), (303, 318), (304, 317), (305, 316)]
    stem_b = [(310, 333), (311, 332), (312, 331), (313, 330)]
    for i, j in stem_a:
        seq[i], seq[j] = "G", "C"
    for i, j in stem_b:
        seq[i], seq[j] = "C", "G"
    seq = "".join(seq)
    pairs = stem_a + stem_b

    win_list, gold, masks, cov = build_supervision(length, pairs, bypass.windows)
    assert win_list == [(0, 1000), (200, 1200)]
    sup = prepare_crossing_supervision(pairs, seq, win_list, masks, cov, min_stem_len=2)
    assert sup["couple_coverage"] == {0: 2}
    assert all(cov[i, j] == 2 for i, j in pairs)
    print("PASS: test_long_rna_sliding_window_inverse_coverage")


def test_selection_metric_guardrails_and_ranking():
    cfg = GuardedSelectionConfig()
    baseline = {
        "arm": "frozen",
        "step": 0,
        "whole": 0.6965,
        "verified": 0.0522,
        "false_pk_rate": 0.1741,
        "medium_plus_whole": 0.3910,
    }
    entries = [
        # Control arm: slightly better Whole, lower PK -> cannot win
        {"arm": "control", "step": 8192, "whole": 0.7016, "verified": 0.0479, "false_pk_rate": 0.1503, "medium_plus_whole": 0.3940},
        # Output During Training profile: high PK, collapses Whole and explodes FC -> FAIL
        {"arm": "odt_like", "step": 4096, "whole": 0.6623, "verified": 0.2201, "false_pk_rate": 0.6508, "medium_plus_whole": 0.3400},
        # Long-RNA regression trap -> FAIL long_rna_guard
        {"arm": "pk_bad_long", "step": 4096, "whole": 0.6950, "verified": 0.1500, "false_pk_rate": 0.1200, "medium_plus_whole": 0.3600},
        # Historical pk_matched_v2 step 12288 -> PASS (whole only -0.0003)
        {"arm": "pk_v2_ref", "step": 12288, "whole": 0.6962, "verified": 0.0908, "false_pk_rate": 0.0822, "medium_plus_whole": 0.3900},
        # Strong Track B candidate -> PASS and beats pk_v2_ref on composite score
        {"arm": "pk_balanced", "step": 12288, "whole": 0.6978, "verified": 0.1680, "false_pk_rate": 0.1050, "medium_plus_whole": 0.3925},
    ]
    decision = select_locked_checkpoint(baseline, entries, config=cfg)
    assert decision["status"] == "LOCKED"
    assert decision["candidate"]["arm"] == "pk_balanced"

    by_arm = {e["arm"]: e for e in decision["entries"]}
    assert not by_arm["odt_like"]["selection_audit"]["eligible"]
    assert not by_arm["odt_like"]["selection_audit"]["gates"]["whole_guard"]["passed"]
    assert not by_arm["odt_like"]["selection_audit"]["gates"]["false_call_guard"]["passed"]
    assert not by_arm["pk_bad_long"]["selection_audit"]["eligible"]
    assert not by_arm["pk_bad_long"]["selection_audit"]["gates"]["long_rna_guard"]["passed"]
    assert by_arm["pk_v2_ref"]["selection_audit"]["eligible"]

    # When only failing candidates exist, decision must RETAIN_BASELINE
    fail_decision = select_locked_checkpoint(baseline, entries[:3], config=cfg)
    assert fail_decision["status"] == "RETAIN_BASELINE"
    assert fail_decision["candidate"] is None
    assert compute_composite_score(baseline, cfg) < decision["candidate"]["composite_score"]
    print("PASS: test_selection_metric_guardrails_and_ranking")


def test_decoder_tracks_top4_and_confirmation_bootstrap():
    seq_pk, stem_a, stem_b, pk_pairs = _synthetic_pk_rna()
    seq_neg, neg_pairs = _synthetic_nested_rna()
    n = len(seq_pk)

    def make_prob(active_pairs, extra_false=None, val=0.92):
        m = np.zeros((n, n), dtype=np.float32)
        for i, j in active_pairs:
            m[i, j] = m[j, i] = val
        if extra_false:
            for i, j, v in extra_false:
                m[i, j] = m[j, i] = v
        return m

    base_records = []
    cand_records = []
    for k in range(12):
        is_pk = k < 6
        if is_pk:
            # Include one RNA with a masked endpoint to verify mask hygiene
            mask_str = "1" * n if k > 0 else ("0" + "1" * (n - 1))
            row = {
                "id": f"rna_{k}",
                "split_group": f"grp_{k}",
                "tier": "S" if k < 4 else "M",
                "sequence": seq_pk,
                "pairs": pk_pairs,
                "label_mask": mask_str,
            }
            # Baseline misses stem_b at λ=1.00, recovers at λ=0.25 and λ=0.00
            b_100 = make_prob(stem_a, extra_false=[(0, 20, 0.99)] if k == 0 else None)
            b_025 = make_prob(pk_pairs, val=0.85)
            b_000 = make_prob(pk_pairs, val=0.80)
            # Candidate recovers both stems cleanly at λ=1.00
            c_100 = make_prob(pk_pairs, val=0.90)
            c_025 = make_prob(pk_pairs, val=0.92)
            c_000 = make_prob(pk_pairs, val=0.90)
        else:
            row = {
                "id": f"rna_{k}",
                "split_group": f"grp_{k}",
                "tier": "S" if k < 10 else "L",
                "sequence": seq_neg,
                "pairs": neg_pairs,
            }
            # Baseline has a false crossing on 2 nested RNAs; candidate removes them
            fc = [(7, 25, 0.80)] if k in (6, 7) else None
            b_100 = make_prob(neg_pairs, extra_false=fc)
            b_025 = make_prob(neg_pairs, extra_false=fc)
            b_000 = make_prob(neg_pairs, extra_false=fc)
            c_100 = make_prob(neg_pairs)
            c_025 = make_prob(neg_pairs)
            c_000 = make_prob(neg_pairs)

        br = score_rna_all_tracks(row, b_100, b_025, b_000, save_pairs=True)
        cr = score_rna_all_tracks(row, c_100, c_025, c_000, save_pairs=True)
        # Verify unobserved endpoint (0, 20) was masked out before decoding
        if k == 0:
            for pairs_list in br["pairs"].values():
                assert all(i != 0 and j != 0 for i, j in pairs_list)
        # Output 1 must ALWAYS be non-crossing
        assert not crossing_events(set(map(tuple, br["pairs"]["output_1_nested_safe"])))
        assert not crossing_events(set(map(tuple, cr["pairs"]["output_1_nested_safe"])))
        # Prune + Rescue equals Top 4 Output 2 identically
        assert br["scores"]["prune_rescue"] == br["scores"]["output_2_balanced_primary"]
        base_records.append(br)
        cand_records.append(cr)

    cfg = GuardedSelectionConfig(bootstrap_draws=400)
    conf = evaluate_confirmation(base_records, cand_records, config=cfg, calibration_ids=["other_rna"])
    assert conf["status"] == "PASS"
    assert conf["candidate"]["verified"] == 1.0
    assert conf["baseline"]["verified"] == 0.0
    assert conf["candidate"]["false_pk_rate"] == 0.0
    assert conf["intervals"]["verified_delta"][0] > 0.0
    assert "rank1" in conf["top4"]["candidate"] and "oracle_best_of_k" in conf["top4"]["candidate"]
    assert summarize_track(cand_records, "greedy", cfg)["tiers"]["L"]["rnas"] == 2
    assert summarize_top4_panel(cand_records)["rank1"]["false_call_rate"] == 0.0
    print("PASS: test_decoder_tracks_top4_and_confirmation_bootstrap")


def test_real_rinalmo_epoch3_gpu_smoke():
    if not torch.cuda.is_available():
        print("SKIP: test_real_rinalmo_epoch3_gpu_smoke (no CUDA GPU)")
        return
    ckpt = BENCH / "casp17_nonviral_20261215/checkpoints/RiNALMo/output_after_training/epoch_3.pt"
    assert ckpt.exists(), ckpt
    assert sha256_file(ckpt) == EXPECTED_INITIAL_SHA

    import bypass
    import rnet_pipeline as P

    P.R.BENCH = BENCH
    P.CSRC = BENCH / "rinalmo professor 6way repair/source_evidence"

    set_deterministic_seed(20261217)
    predictor = P.Predictor("RiNALMo", True)
    head, early, late = predictor.build_heads(True, "continuous")
    modules = (head, early, late)
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    lora_params = {n: p for n, p in predictor.backbone.named_parameters() if "lora_" in n}
    assert lora_params.keys() == saved["lora_state_dict"].keys()
    with torch.no_grad():
        for name, param in lora_params.items():
            param.copy_(saved["lora_state_dict"][name].to(param.device))
    for module, key in ((head, "head_state_dict"), (early, "early_state_dict"), (late, "late_state_dict")):
        module.load_state_dict(saved[key], strict=True)

    groups = predictor.trainable_groups(*modules)
    params = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups, lr=5e-5, weight_decay=0.01)

    seq, stem_a, stem_b, pk_pairs = _synthetic_pk_rna()
    n = len(seq)
    signal = np.zeros(n, dtype=np.float32)
    valid = np.ones(n, dtype=np.float32)
    prior_np = np.zeros((n, n), dtype=np.float32)
    for i, j in stem_a:
        prior_np[i, j] = prior_np[j, i] = 0.90
    prior_t = torch.as_tensor(prior_np, device="cuda", dtype=torch.float32)

    win_list, gold, masks, cov = build_supervision(n, pk_pairs, bypass.windows)
    denom = int(np.count_nonzero(cov))
    sup = prepare_crossing_supervision(pk_pairs, seq, win_list, masks, cov, min_stem_len=2)
    cfg = get_arm_config("pk_balanced")

    def snapshot():
        return {
            "lora": {k: v.detach().cpu().clone() for k, v in lora_params.items()},
            "head": copy.deepcopy(head.state_dict()),
            "early": copy.deepcopy(early.state_dict()),
            "late": copy.deepcopy(late.state_dict()),
            "opt": copy.deepcopy(optimizer.state_dict()),
        }

    def restore(snap):
        with torch.no_grad():
            for k, p in lora_params.items():
                p.copy_(snap["lora"][k].to(p.device))
        head.load_state_dict(snap["head"])
        early.load_state_dict(snap["early"])
        late.load_state_dict(snap["late"])
        optimizer.load_state_dict(snap["opt"])

    def one_step():
        for m in modules:
            m.train()
        optimizer.zero_grad(set_to_none=True)
        h_logits = predictor.forward(seq, signal, valid, prior_t, *modules)
        loss, diag = compute_window_pk_weighted_loss(
            head_logits=h_logits,
            physics_prior=prior_t,
            gold_block=gold,
            window_mask=masks[0],
            coverage_block=cov,
            denominator=denom,
            window_bounds=(0, n),
            config=cfg,
            role="carrot_probing",
            window_pos_pairs=sup["window_pos_pairs"][0],
            total_clean_pairs=len(sup["clean_pairs"]),
            window_stem_couples=sup["window_stem_couples"][0],
            couple_coverage=sup["couple_coverage"],
            has_pk=True,
        )
        loss.backward()
        # Strict frozen-backbone gradient isolation check
        assert all(
            p.grad is None
            for name, p in predictor.backbone.named_parameters()
            if "lora_" not in name
        )
        assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in lora_params.values())
        assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in head.parameters())
        assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in early.parameters())
        assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in late.parameters())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        return float(loss.detach()), diag

    # 1. Bit-identical deterministic replay check
    snap0 = snapshot()
    loss_a, diag_a = one_step()
    snap_after_a = snapshot()
    restore(snap0)
    loss_b, diag_b = one_step()
    assert loss_a == loss_b and diag_a["carrot_loss"] == diag_b["carrot_loss"]
    for k in snap_after_a["head"]:
        assert torch.equal(snap_after_a["head"][k].cpu(), head.state_dict()[k].cpu())

    # 2. Verify 3 updates push physics-suppressed Stem B fused logits UP
    restore(snap0)
    for m in modules:
        m.eval()
    with torch.inference_mode():
        h0 = predictor.forward(seq, signal, valid, prior_t, *modules)
        f0 = float(torch.stack([fuse_logits_weighted(h0, prior_t, 1.0)[i, j] for i, j in stem_b]).mean())
    for _ in range(3):
        one_step()
    for m in modules:
        m.eval()
    with torch.inference_mode():
        h1 = predictor.forward(seq, signal, valid, prior_t, *modules)
        f1 = float(torch.stack([fuse_logits_weighted(h1, prior_t, 1.0)[i, j] for i, j in stem_b]).mean())
    assert f1 > f0, f"Expected crossing fused logits to rise: before={f0:.4f}, after={f1:.4f}"

    # 3. Verify 3 stick updates on a trusted nested RNA push top-16 hard-negative crossing logits DOWN
    restore(snap0)
    neg_seq, neg_pairs = _synthetic_nested_rna()
    neg_prior_np = np.full((n, n), 0.20, dtype=np.float32)
    for i, j in neg_pairs:
        neg_prior_np[i, j] = neg_prior_np[j, i] = 0.90
    neg_prior_t = torch.as_tensor(neg_prior_np, device="cuda", dtype=torch.float32)
    _, neg_gold, neg_masks, neg_cov = build_supervision(n, neg_pairs, bypass.windows)
    neg_denom = int(np.count_nonzero(neg_cov))
    neg_hard = crossing_negative_mask(n, neg_pairs) & neg_masks[0] & (neg_gold == 0)
    neg_hard_t = torch.as_tensor(neg_hard, device="cuda", dtype=torch.bool)

    for m in modules:
        m.eval()
    with torch.inference_mode():
        nh0 = predictor.forward(neg_seq, signal, valid, neg_prior_t, *modules)
        nf0 = float(torch.topk(fuse_logits_weighted(nh0, neg_prior_t, 1.0)[neg_hard_t], 16).values.mean())
    for _ in range(3):
        for m in modules:
            m.train()
        optimizer.zero_grad(set_to_none=True)
        nh = predictor.forward(neg_seq, signal, valid, neg_prior_t, *modules)
        nloss, ndiag = compute_window_pk_weighted_loss(
            head_logits=nh,
            physics_prior=neg_prior_t,
            gold_block=neg_gold,
            window_mask=neg_masks[0],
            coverage_block=neg_cov,
            denominator=neg_denom,
            window_bounds=(0, n),
            config=cfg,
            role="stick_tier1_pk_capable",
            anchor_pairs_local=neg_pairs,
            num_active_windows=1,
            has_pk=False,
            fully_observed=True,
        )
        assert ndiag["aux_active"] and ndiag["stick_loss"] > 0.0
        nloss.backward()
        assert all(
            p.grad is None
            for name, p in predictor.backbone.named_parameters()
            if "lora_" not in name
        )
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
    for m in modules:
        m.eval()
    with torch.inference_mode():
        nh1 = predictor.forward(neg_seq, signal, valid, neg_prior_t, *modules)
        nf1 = float(torch.topk(fuse_logits_weighted(nh1, neg_prior_t, 1.0)[neg_hard_t], 16).values.mean())
    assert nf1 < nf0, f"Expected hard-negative crossing logits to drop: before={nf0:.4f}, after={nf1:.4f}"

    # 4. Single-pass 3-regime prediction + Greedy / Prune + Rescue / Top 4 decode
    restore(snap0)
    for m in modules:
        m.eval()
    with torch.inference_mode():
        p100, p025, p000 = predict_three_regimes(predictor, modules, seq, signal, valid, prior_np, bypass)
    rec = score_rna_all_tracks(
        {"id": "smoke_pk", "sequence": seq, "pairs": pk_pairs},
        p100, p025, p000, save_pairs=True,
    )
    assert "greedy" in rec["scores"] and "prune_rescue" in rec["scores"]
    assert not crossing_events(set(map(tuple, rec["pairs"]["output_1_nested_safe"])))
    print(
        f"PASS: test_real_rinalmo_epoch3_gpu_smoke "
        f"(carrot Stem B fused {f0:.3f} -> {f1:.3f}; stick top-16 fused {nf0:.3f} -> {nf1:.3f})"
    )


def test_lr_schedule_and_slurm_safety():
    # LR warmup + cosine decay check
    assert lr_multiplier(1, 16384) < lr_multiplier(250, 16384) < lr_multiplier(500, 16384)
    assert abs(lr_multiplier(500, 16384) - 1.0) < 1e-6
    assert lr_multiplier(8192, 16384) > lr_multiplier(16384, 16384)
    assert abs(lr_multiplier(16384, 16384) - 0.20) < 1e-6

    slurm_path = HERE / "run_alpine_or_blanca.slurm"
    text = slurm_path.read_text()
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#SBATCH"):
            assert "blanca-biokem" not in stripped, f"Forbidden BioKEM SBATCH line: {stripped}"
    assert "sinfo -N -h -p blanca-biokem -o '%N'" in text
    assert "exit 3" in text
    subprocess.run(["bash", "-n", str(slurm_path)], check=True)
    print("PASS: test_lr_schedule_and_slurm_safety")


def main():
    test_hygiene_manifest_integrity()
    test_control_equals_plain_bce()
    test_carrot_overcomes_negative_prior_and_focuses_bottleneck()
    test_stick_suppresses_dual_regime_hard_negatives_only()
    test_hygiene_masks_and_untrusted_rows_ignored()
    test_long_rna_sliding_window_inverse_coverage()
    test_selection_metric_guardrails_and_ranking()
    test_decoder_tracks_top4_and_confirmation_bootstrap()
    test_lr_schedule_and_slurm_safety()
    test_real_rinalmo_epoch3_gpu_smoke()
    print("ALL_TESTS_PASS")


if __name__ == "__main__":
    main()
