"""Balanced carrot-and-stick pseudoknot loss on fused RNAstructure + neural logits."""

from dataclasses import asdict, dataclass
import numpy as np
import torch
from torch.nn import functional as F

EPS = 1e-6
MIN_SEPARATION = 4

CANONICAL_PAIRS = frozenset({
    ("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G"),
})

CARROT_ROLES = frozenset({
    "carrot_probing",
    "carrot_comp_strong",
    "carrot_comp_partial",
    "carrot_comp_unassessed",
})

STICK_ROLES = frozenset({
    "stick_tier1_pk_capable",
    "stick_tier2_probing_nested",
})

DEFAULT_ROLE_MULTIPLIERS = {
    "carrot_probing": 1.00,
    "carrot_comp_strong": 1.00,
    "carrot_comp_partial": 0.80,
    "carrot_comp_unassessed": 0.75,
    "stick_tier1_pk_capable": 1.00,
    "stick_tier2_probing_nested": 0.60,
    "background_bce_only": 0.00,
}


@dataclass(frozen=True)
class PKWeightedLossConfig:
    """Hyperparameters for matched control and PK-weighted training arms."""

    arm: str
    base_pos_weight: float = 50.0
    w_pos: float = 0.25
    w_neg_100: float = 0.15
    w_neg_025: float = 0.04
    pos_margin: float = 1.00
    neg_margin_100: float = 1.50
    neg_margin_025: float = 1.00
    couple_fraction: float = 0.50
    couple_tau: float = 1.00
    neg_topk: int = 16
    min_crossing_stem: int = 2
    min_separation: int = MIN_SEPARATION
    eps: float = EPS

    def to_dict(self):
        return asdict(self)


ARM_CONFIGS = {
    "control": PKWeightedLossConfig(
        arm="control",
        w_pos=0.00,
        w_neg_100=0.00,
        w_neg_025=0.00,
    ),
    "pk_balanced": PKWeightedLossConfig(
        arm="pk_balanced",
        w_pos=0.25,
        w_neg_100=0.15,
        w_neg_025=0.04,
        pos_margin=1.00,
        neg_margin_100=1.50,
        neg_margin_025=1.00,
        couple_fraction=0.50,
        couple_tau=1.00,
        neg_topk=16,
    ),
    "pk_strong_carrot": PKWeightedLossConfig(
        arm="pk_strong_carrot",
        w_pos=0.45,
        w_neg_100=0.15,
        w_neg_025=0.05,
        pos_margin=1.25,
        neg_margin_100=1.50,
        neg_margin_025=1.00,
        couple_fraction=0.55,
        couple_tau=1.00,
        neg_topk=16,
    ),
}


def get_arm_config(arm):
    if arm not in ARM_CONFIGS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {sorted(ARM_CONFIGS)}")
    return ARM_CONFIGS[arm]


def fuse_logits_weighted(head_logits, physics_prior, weight=1.0, eps=EPS):
    """Add scaled RNAstructure prior log-odds to neural head logits."""
    if weight == 0.0:
        return head_logits.float()
    if physics_prior is None:
        raise ValueError("physics_prior is required when weight != 0")
    if physics_prior.shape != head_logits.shape:
        raise ValueError(f"Shape mismatch: head {head_logits.shape} vs prior {physics_prior.shape}")
    p = physics_prior.float().clamp(eps, 1.0 - eps)
    prior_log_odds = torch.log(p) - torch.log1p(-p)
    return head_logits.float() + float(weight) * prior_log_odds


def crossing_negative_mask(window_size, anchor_pairs):
    """Mark upper-triangle (r, c) pairs that interleave at least one anchor pair (i, j).

    Uses a 2D difference-array prefix sum in O(L^2 + |anchors|).
    """
    delta = np.zeros((window_size + 1, window_size + 1), dtype=np.int32)
    for i, j in anchor_pairs:
        if not (0 <= i < j < window_size):
            continue
        # Pairs (r, c) with 0 <= r < i < c < j OR i < r < j < c < window_size
        for r0, r1, c0, c1 in ((0, i, i + 1, j), (i + 1, j, j + 1, window_size)):
            if r0 < r1 and c0 < c1:
                delta[r0, c0] += 1
                delta[r1, c1] += 1
                delta[r0, c1] -= 1
                delta[r1, c0] -= 1
    return delta.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)[:-1, :-1] > 0


def _contiguous_stems(pairs):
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


def prepare_crossing_supervision(
    pairs,
    sequence,
    windows,
    window_masks,
    coverage,
    observed=None,
    min_stem_len=2,
    min_separation=MIN_SEPARATION,
):
    """Extract canonical, stem-supported crossing pairs and stem-pair couplings per window.

    Returns a dictionary containing:
      - clean_pairs: set of global (i, j) crossing pairs covered by at least one window
      - window_pos_pairs: list (per window) of global (i, j) clean crossing pairs in that window
      - window_stem_couples: list (per window) of (couple_id, arm_u_global, arm_v_global)
      - couple_coverage: dict mapping couple_id -> number of windows containing both arms
    """
    length = len(sequence)
    if observed is None:
        observed = np.ones(length, dtype=bool)
    else:
        observed = np.asarray(observed, dtype=bool)
        assert observed.shape == (length,)

    valid_pairs = {
        (int(i), int(j))
        for i, j in pairs
        if 0 <= i < j < length
        and j - i >= min_separation
        and observed[i]
        and observed[j]
    }
    if not valid_pairs:
        return {
            "clean_pairs": set(),
            "window_pos_pairs": [[] for _ in windows],
            "window_stem_couples": [[] for _ in windows],
            "couple_coverage": {},
        }

    # Build canonical stems meeting minimum stack length
    canon_pairs = {
        (i, j) for (i, j) in valid_pairs
        if (sequence[i], sequence[j]) in CANONICAL_PAIRS
    }
    stems = [s for s in _contiguous_stems(canon_pairs) if len(s) >= min_stem_len]
    if len(stems) < 2:
        return {
            "clean_pairs": set(),
            "window_pos_pairs": [[] for _ in windows],
            "window_stem_couples": [[] for _ in windows],
            "couple_coverage": {},
        }

    # Identify all stem pairs (u, v) whose base pairs interleave
    crossing_couples = []
    participating_pairs = set()
    for u in range(len(stems)):
        su = stems[u]
        for v in range(u + 1, len(stems)):
            sv = stems[v]
            crosses = any(
                (a < c < b < d) or (c < a < d < b)
                for (a, b) in su
                for (c, d) in sv
            )
            if crosses:
                crossing_couples.append((su, sv))
                participating_pairs.update(su)
                participating_pairs.update(sv)

    clean_pairs = {p for p in participating_pairs if coverage[p[0], p[1]] > 0}
    window_pos_pairs = []
    window_stem_couples = []
    couple_coverage = {}

    for (a, b), mask in zip(windows, window_masks):
        w_pos = sorted(
            (i, j) for (i, j) in clean_pairs
            if a <= i < j < b and mask[i - a, j - a]
        )
        window_pos_pairs.append(w_pos)

        w_couples = []
        for cid, (su, sv) in enumerate(crossing_couples):
            u_in = [(i, j) for (i, j) in su if a <= i < j < b and mask[i - a, j - a]]
            v_in = [(i, j) for (i, j) in sv if a <= i < j < b and mask[i - a, j - a]]
            if u_in and v_in:
                w_couples.append((cid, u_in, v_in))
                couple_coverage[cid] = couple_coverage.get(cid, 0) + 1
        window_stem_couples.append(w_couples)

    return {
        "clean_pairs": clean_pairs,
        "window_pos_pairs": window_pos_pairs,
        "window_stem_couples": window_stem_couples,
        "couple_coverage": couple_coverage,
    }


def compute_window_pk_weighted_loss(
    head_logits,
    physics_prior,
    gold_block,
    window_mask,
    coverage_block,
    denominator,
    window_bounds,
    config,
    role="background_bce_only",
    role_multiplier=None,
    window_pos_pairs=None,
    total_clean_pairs=0,
    window_stem_couples=None,
    couple_coverage=None,
    anchor_pairs_local=None,
    num_active_windows=1,
    has_pk=False,
    fully_observed=True,
):
    """Compute window-masked base BCE plus optional carrot or stick auxiliary loss.

    Guarantees:
      - Base BCE always runs on unfused head logits with exact inverse-overlap scaling.
      - Control arm and background_bce_only rows receive exact zero auxiliary loss.
      - Stick terms ONLY run on fully observed, non-PK trusted nested roles.
      - Carrot terms ONLY run on clean, stem-supported crossing pairs/couples.
    """
    a, b = window_bounds
    device = head_logits.device
    gpu_mask = torch.as_tensor(window_mask, device=device, dtype=torch.bool)
    target = torch.as_tensor(gold_block[window_mask], device=device, dtype=torch.float32)
    inv_cov = torch.as_tensor(coverage_block[window_mask], device=device, dtype=torch.float32)

    base_loss = (
        F.binary_cross_entropy_with_logits(
            head_logits[gpu_mask].float(),
            target,
            pos_weight=head_logits.new_tensor(config.base_pos_weight, dtype=torch.float32),
            reduction="none",
        )
        / inv_cov
    ).sum() / float(denominator)

    if role_multiplier is None:
        role_multiplier = DEFAULT_ROLE_MULTIPLIERS.get(role, 0.0)

    diag = {
        "base_loss": float(base_loss.detach()),
        "carrot_loss": 0.0,
        "carrot_pair_loss": 0.0,
        "carrot_couple_loss": 0.0,
        "stick_loss": 0.0,
        "stick_100_loss": 0.0,
        "stick_025_loss": 0.0,
        "carrot_pair_count": 0,
        "carrot_couple_count": 0,
        "stick_neg_count": 0,
        "aux_active": False,
    }

    if config.arm == "control" or role == "background_bce_only" or role_multiplier <= 0.0:
        return base_loss, diag

    aux_loss = None

    # --- CARROT: positive crossing supervision on fused logits (λ = 1.00) ---
    if role in CARROT_ROLES and config.w_pos > 0.0 and total_clean_pairs > 0 and window_pos_pairs:
        fused_100 = fuse_logits_weighted(head_logits, physics_prior, weight=1.0, eps=config.eps)
        ix = torch.tensor([i - a for i, _ in window_pos_pairs], device=device, dtype=torch.long)
        jx = torch.tensor([j - a for _, j in window_pos_pairs], device=device, dtype=torch.long)
        pair_inv = torch.tensor(
            [1.0 / float(coverage_block[i - a, j - a]) for i, j in window_pos_pairs],
            device=device,
            dtype=torch.float32,
        )
        pair_loss = (
            F.softplus(config.pos_margin - fused_100[ix, jx]) * pair_inv
        ).sum() / float(total_clean_pairs)

        diag["carrot_pair_loss"] = float(pair_loss.detach())
        diag["carrot_pair_count"] = len(window_pos_pairs)

        total_couples = len(couple_coverage) if couple_coverage else 0
        if total_couples > 0 and window_stem_couples and config.couple_fraction > 0.0:
            tau = float(config.couple_tau)
            couple_terms = []
            for cid, u_pairs, v_pairs in window_stem_couples:
                u_r = torch.tensor([i - a for i, _ in u_pairs], device=device, dtype=torch.long)
                u_c = torch.tensor([j - a for _, j in u_pairs], device=device, dtype=torch.long)
                v_r = torch.tensor([i - a for i, _ in v_pairs], device=device, dtype=torch.long)
                v_c = torch.tensor([j - a for _, j in v_pairs], device=device, dtype=torch.long)
                s_u = fused_100[u_r, u_c].mean()
                s_v = fused_100[v_r, v_c].mean()
                # Smooth lower bound on min(s_u, s_v) concentrates gradient on the bottleneck arm
                bottleneck = -tau * torch.logsumexp(
                    torch.stack([-s_u / tau, -s_v / tau]), dim=0
                )
                inv_c = 1.0 / float(couple_coverage[cid])
                couple_terms.append(F.softplus(config.pos_margin - bottleneck) * inv_c)
            couple_loss = torch.stack(couple_terms).sum() / float(total_couples)
            diag["carrot_couple_loss"] = float(couple_loss.detach())
            diag["carrot_couple_count"] = len(window_stem_couples)
            carrot_raw = (
                (1.0 - config.couple_fraction) * pair_loss
                + config.couple_fraction * couple_loss
            )
        else:
            carrot_raw = pair_loss

        carrot_loss = (config.w_pos * role_multiplier) * carrot_raw
        diag["carrot_loss"] = float(carrot_loss.detach())
        diag["aux_active"] = True
        aux_loss = carrot_loss

    # --- STICK: hard-negative crossing suppression on trusted nested controls ---
    elif (
        role in STICK_ROLES
        and (config.w_neg_100 > 0.0 or config.w_neg_025 > 0.0)
        and (not has_pk)
        and fully_observed
        and anchor_pairs_local
    ):
        win_len = b - a
        hard = crossing_negative_mask(win_len, anchor_pairs_local) & window_mask & (gold_block == 0)
        if hard.any():
            hard_gpu = torch.as_tensor(hard, device=device, dtype=torch.bool)
            stick_parts = []
            k_used = 0
            denom_win = float(max(1, num_active_windows))

            if config.w_neg_100 > 0.0:
                fused_100 = fuse_logits_weighted(head_logits, physics_prior, weight=1.0, eps=config.eps)
                vals_100 = fused_100[hard_gpu]
                k_used = min(config.neg_topk, int(vals_100.numel()))
                top_100 = torch.topk(vals_100, k_used).values
                stick_100 = F.softplus(top_100 + config.neg_margin_100).mean() / denom_win
                diag["stick_100_loss"] = float(stick_100.detach())
                stick_parts.append(config.w_neg_100 * stick_100)

            if config.w_neg_025 > 0.0:
                fused_025 = fuse_logits_weighted(head_logits, physics_prior, weight=0.25, eps=config.eps)
                vals_025 = fused_025[hard_gpu]
                k_025 = min(config.neg_topk, int(vals_025.numel()))
                k_used = max(k_used, k_025)
                top_025 = torch.topk(vals_025, k_025).values
                stick_025 = F.softplus(top_025 + config.neg_margin_025).mean() / denom_win
                diag["stick_025_loss"] = float(stick_025.detach())
                stick_parts.append(config.w_neg_025 * stick_025)

            if stick_parts:
                stick_loss = role_multiplier * torch.stack(stick_parts).sum()
                diag["stick_loss"] = float(stick_loss.detach())
                diag["stick_neg_count"] = k_used
                diag["aux_active"] = True
                aux_loss = stick_loss

    total_loss = base_loss if aux_loss is None else base_loss + aux_loss
    return total_loss, diag
