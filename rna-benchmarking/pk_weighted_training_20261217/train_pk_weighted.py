"""Matched PK-weighted continuation training, calibration selection, and confirmation driver.

Starts from RiNALMo Broader · Output After Training · Epoch 3 and trains matched arms
on an identical, SHA-256-locked 16,384-RNA schedule with strict label hygiene.
"""

import argparse
from collections import Counter
import copy
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time

import numpy as np
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from pk_weighted_loss import (  # noqa: E402
    ARM_CONFIGS,
    DEFAULT_ROLE_MULTIPLIERS,
    compute_window_pk_weighted_loss,
    get_arm_config,
    prepare_crossing_supervision,
)
from selection_metric import (  # noqa: E402
    GuardedSelectionConfig,
    evaluate_confirmation,
    score_rna_all_tracks,
    select_locked_checkpoint,
    summarize_top4_panel,
    summarize_track,
)

ANALYSIS_SUBDIR = "analysis/pk_weighted_training_20261217"
EXPECTED_INITIAL_SHA = "ddd38a5cd113c6dd042656422eb5d7c9845f77ba52972190c0da4d259cbf72ed"
ROUTE = "output_after_training"
SEED = 20261217
WARMUP_STEPS = 500
LR_LORA_PEAK = 5e-6
LR_HEAD_PEAK = 1.5e-5
LR_MIN_FRACTION = 0.20

STOP = False


def _handle_stop(*_):
    global STOP
    STOP = True


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    tmp.replace(path)


def atomic_torch_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def group_half(group):
    key = ("spyder-pk-decode-v1/" + str(group)).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 2


def iter_jsonl_gz(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def lr_multiplier(step, total_steps, warmup_steps=WARMUP_STEPS, min_fraction=LR_MIN_FRACTION):
    """Linear warmup followed by smooth cosine decay to min_fraction."""
    if step <= warmup_steps:
        return max(1e-3, float(step) / float(max(1, warmup_steps)))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_fraction + (1.0 - min_fraction) * cosine)


def set_deterministic_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.use_deterministic_algorithms(True)


def build_supervision(length, pairs, windows_fn, observed=None, min_separation=4):
    """Build window-masked pair target matrices matching train_broader.py + observation masks."""
    partner = np.full(length, -1, dtype=np.int32)
    gold = np.zeros((length, length), dtype=np.float32)
    obs = np.ones(length, dtype=bool) if observed is None else np.asarray(observed, dtype=bool)
    for i, j in pairs:
        if obs[i] and obs[j]:
            partner[i] = j
            partner[j] = i
            if j - i >= min_separation:
                gold[i, j] = 1.0
    masks = []
    coverage = np.zeros((length, length), dtype=np.uint8)
    win_list = windows_fn(length)
    for a, b in win_list:
        inside = (partner[a:b] < 0) | ((partner[a:b] >= a) & (partner[a:b] < b))
        mask = (
            np.triu(np.ones((b - a, b - a), dtype=bool), min_separation)
            & inside[:, None]
            & inside[None, :]
            & obs[a:b, None]
            & obs[None, a:b]
        )
        masks.append(mask)
        coverage[a:b, a:b] += mask
    return win_list, gold, masks, coverage


def load_hygiene_manifest(path):
    with gzip.open(path, "rt") as stream:
        manifest = json.load(stream)
    assert manifest["schema_version"] == "pk_weighted_hygiene_v1"
    order_digest = hashlib.sha256("\n".join(manifest["order"]).encode()).hexdigest()
    assert order_digest == manifest["order_sha256"]
    return manifest


def load_eval_records(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    receipt = json.loads((directory / "complete.json").read_text())
    records = [
        item
        for shard in sorted(directory.glob("[0-9]*.json"))
        for item in json.loads(shard.read_text())
    ]
    assert len(records) == receipt["rows"]
    assert receipt["checkpoint_sha"] == manifest["checkpoint_sha"]
    assert [r["id"] for r in records] == manifest["ids"]
    return manifest, records


def predict_three_regimes(predictor, modules, sequence, signal, valid, prior, bypass_mod):
    """Single forward pass returning probability matrices for λ = 1.00, 0.25, and 0.00."""
    head, early, late = modules
    length = len(sequence)
    coverage = np.zeros((length, length), dtype=np.uint8)
    totals = {w: np.zeros((length, length), dtype=np.float32) for w in (1.0, 0.25, 0.0)}

    for a, b in bypass_mod.windows(length):
        phys = torch.as_tensor(prior[a:b, a:b], device="cuda", dtype=torch.float32)
        neural = predictor.forward(sequence[a:b], signal[a:b], valid[a:b], phys, head, early, late)
        p_clamped = phys.float().clamp(bypass_mod.EPS, 1.0 - bypass_mod.EPS)
        prior_log_odds = torch.log(p_clamped) - torch.log1p(-p_clamped)
        neural_f = neural.float()
        for w in (1.0, 0.25, 0.0):
            fused = neural_f if w == 0.0 else neural_f + w * prior_log_odds
            totals[w][a:b, a:b] += torch.sigmoid(fused).float().cpu().numpy()
        coverage[a:b, a:b] += 1

    probs = {}
    for w in (1.0, 0.25, 0.0):
        # Preserve prior outside neural window coverage (matching pk_weight.window_probabilities)
        result = prior.astype(np.float32).copy()
        np.divide(totals[w], coverage, out=result, where=coverage > 0)
        assert np.isfinite(result).all()
        assert np.array_equal(result, result.T)
        probs[w] = result
    return probs[1.0], probs[0.25], probs[0.0]


def verify_platform_owner(owner_path, platform):
    owner_path = Path(owner_path)
    owner_path.parent.mkdir(parents=True, exist_ok=True)
    with owner_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if owner_path.is_file():
            previous = json.loads(owner_path.read_text())
            if previous["platform"] != platform:
                raise RuntimeError(
                    f"Platform mismatch: run owned by {previous['platform']!r}, got {platform!r}. "
                    "Never mix Alpine and Blanca checkpoint runtimes."
                )
        else:
            atomic_json(
                owner_path,
                {
                    "platform": platform,
                    "job": os.environ.get("SLURM_JOB_ID", "local"),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )


class PKWeightedTrainer:
    """Cluster trainer for matched RiNALMo Broader PK-weighted continuation."""

    def __init__(self, root, arm, stage, manifest_path, checkpoint_override=None):
        self.root = Path(root)
        self.arm = arm
        self.stage = stage
        self.loss_config = get_arm_config("control" if arm == "frozen" else arm)
        self.selection_config = GuardedSelectionConfig()

        jobs_dir = self.root / "jobs"
        if str(jobs_dir) not in sys.path:
            sys.path.insert(0, str(jobs_dir))
        import train_broader as trial  # noqa: E402

        self.trial = trial
        self.C, self.B, self.P, self.fresh = trial.C, trial.B, trial.P, trial.fresh

        self.analysis_root = self.root / ANALYSIS_SUBDIR
        subdir = "pilots" if stage == "pilot" else "runs"
        self.output = self.analysis_root / subdir / arm
        self.output.mkdir(parents=True, exist_ok=True)
        self.lockfile = (self.output / "process.lock").open("a")
        fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)

        platform = os.environ.get("SPYDER_PLATFORM", "local")
        verify_platform_owner(self.output / "platform_owner.json", platform)

        gate_path = jobs_dir / "training_inputs.json"
        self.gate = self.C.read(gate_path)
        assert self.gate["status"] == "PASS"

        train_path = self.root / "train.jsonl.gz"
        val_path = self.root / "validation.jsonl.gz"
        assert sha256_file(train_path) == self.gate["labels_sha256"]["train"]
        assert sha256_file(val_path) == self.gate["labels_sha256"]["validation"]

        self.manifest = load_hygiene_manifest(manifest_path)
        assert self.manifest["inputs_sha256"]["train.jsonl.gz"] == self.gate["labels_sha256"]["train"]
        assert self.manifest["inputs_sha256"]["validation.jsonl.gz"] == self.gate["labels_sha256"]["validation"]

        self.order = self.manifest["order"]
        self.schedule_roles = self.manifest["schedule_roles"]
        self.role_multipliers = self.manifest["role_multipliers"]
        self.total_steps = int(self.manifest["total_steps"])
        self.history_steps = tuple(int(s) for s in self.manifest["checkpoint_steps"])

        train_rows = list(iter_jsonl_gz(train_path))
        val_rows = list(iter_jsonl_gz(val_path))
        assert len(train_rows) == 112833
        assert len(val_rows) == 5942

        self.cal_ids = [r["id"] for r in val_rows if group_half(r["split_group"]) == 0]
        self.conf_ids = [r["id"] for r in val_rows if group_half(r["split_group"]) == 1]
        assert (len(self.cal_ids), len(self.conf_ids)) == (3124, 2818)
        assert Counter((group_half(r["split_group"]), r["has_pk"]) for r in val_rows) == {
            (0, False): 2907, (0, True): 217, (1, False): 2601, (1, True): 217,
        }

        self.data = {r["id"]: r for r in train_rows + val_rows}
        self.entries = self.gate["entries"]
        self.cache_roots = {
            "arm_a": trial.ARM_A / "cache",
            "v31": trial.STRICT / "cache",
            "broader": self.root / "cache",
        }
        assert all(
            sha256_file(p / "engine.json") == self.gate["feature_engine_sha256"]
            for p in self.cache_roots.values()
        )
        self.checked_cache = set()

        source_dir = self.root / "runs/blanca/conditions/RiNALMo" / ROUTE
        self.initial_path = Path(checkpoint_override) if checkpoint_override else (source_dir / "epoch_3.pt")
        self.initial_sha = sha256_file(self.initial_path)
        assert self.initial_sha == EXPECTED_INITIAL_SHA, f"Unexpected checkpoint SHA: {self.initial_sha}"

        self.contract = {
            "schema_version": "pk_weighted_training_v1",
            "platform": platform,
            "arm": arm,
            "starting_model": "RiNALMo Broader · Output After Training · Epoch 3",
            "initial_sha": self.initial_sha,
            "manifest_sha": sha256_file(manifest_path),
            "order_sha": self.manifest["order_sha256"],
            "gate_sha": sha256_file(gate_path),
            "code_sha": {
                "train_pk_weighted.py": sha256_file(HERE / "train_pk_weighted.py"),
                "pk_weighted_loss.py": sha256_file(HERE / "pk_weighted_loss.py"),
                "selection_metric.py": sha256_file(HERE / "selection_metric.py"),
            },
            "seed": SEED,
            "total_steps": self.total_steps,
            "checkpoint_steps": list(self.history_steps),
            "warmup_steps": WARMUP_STEPS,
            "lr_lora_peak": LR_LORA_PEAK,
            "lr_head_peak": LR_HEAD_PEAK,
            "lr_min_fraction": LR_MIN_FRACTION,
            "loss_config": self.loss_config.to_dict(),
            "selection_config": self.selection_config.to_dict(),
        }
        contract_path = self.output / "trial_contract.json"
        if contract_path.exists():
            assert json.loads(contract_path.read_text()) == self.contract
        else:
            atomic_json(contract_path, self.contract)
        self.lock_sha = hashlib.sha256(
            json.dumps(self.contract, sort_keys=True).encode()
        ).hexdigest()

        self.cond = {
            "id": f"RiNALMo_pk_weighted_{arm}",
            "family": "RiNALMo",
            "route": ROUTE,
            "lora": True,
            "encoding": "continuous",
            "head_physics": True,
            "direct_physics": True,
            "training_direct_physics": False,
            "prediction_direct_physics": True,
            "decoder": "greedy_crossing",
        }

        set_deterministic_seed(SEED)
        self.pred = self.P.Predictor("RiNALMo", True)
        self.pred.enable_long_checkpointing()
        self.head, self.early, self.late = self.pred.build_heads(True, "continuous")
        self.modules = (self.head, self.early, self.late)
        self.groups = self.pred.trainable_groups(*self.modules)
        self.params = [p for g in self.groups for p in g["params"]]
        self.optimizer = torch.optim.AdamW(self.groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

        # Load frozen RiNALMo Broader · Output After Training · Epoch 3 weights (fresh optimizer)
        saved = torch.load(self.initial_path, map_location="cpu", weights_only=False)
        self.restore_state(saved, restore_optimizer=False, restore_cursor=False)

        self.cursor = {
            "next_index": 0,
            "loss_sum": 0.0,
            "loss_count": 0,
            "aux_sum": 0.0,
            "aux_active_count": 0,
            "train_seconds": 0.0,
        }
        if stage == "train":
            self.resume_if_present()

    def _lora_params(self):
        return {n: p for n, p in self.pred.backbone.named_parameters() if "lora_" in n}

    def payload(self):
        return {
            "condition": self.cond,
            "lock_sha256": self.lock_sha,
            "physics_manifest_sha256": self.contract["gate_sha"],
            "lora_state_dict": {k: v.detach().cpu().clone() for k, v in self._lora_params().items()},
            "head_state_dict": {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()},
            "early_state_dict": {k: v.detach().cpu().clone() for k, v in self.early.state_dict().items()},
            "late_state_dict": {k: v.detach().cpu().clone() for k, v in self.late.state_dict().items()},
            "optimizer_state_dict": self.optimizer.state_dict(),
            "cursor": copy.deepcopy(self.cursor),
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all(),
            },
        }

    def restore_state(self, state, restore_optimizer=True, restore_cursor=True):
        lora = self._lora_params()
        assert lora.keys() == state["lora_state_dict"].keys()
        with torch.no_grad():
            for key, param in lora.items():
                param.copy_(state["lora_state_dict"][key].to(param.device))
        for module, key in (
            (self.head, "head_state_dict"),
            (self.early, "early_state_dict"),
            (self.late, "late_state_dict"),
        ):
            module.load_state_dict(state[key], strict=True)
        if restore_optimizer and "optimizer_state_dict" in state:
            self.optimizer.load_state_dict(state["optimizer_state_dict"])
        if restore_cursor and "cursor" in state:
            self.cursor = copy.deepcopy(state["cursor"])
        if restore_cursor and "rng" in state:
            random.setstate(state["rng"]["python"])
            np.random.set_state(state["rng"]["numpy"])
            torch.set_rng_state(state["rng"]["torch"])
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])

    def save_resume(self):
        current = self.output / "resume.pt"
        backup = self.output / "resume_previous.pt"
        if current.exists():
            current.replace(backup)
        atomic_torch_save(current, self.payload())

    def resume_if_present(self):
        for candidate in (self.output / "resume.pt", self.output / "resume_previous.pt"):
            if not candidate.exists():
                continue
            try:
                saved = torch.load(candidate, map_location="cpu", weights_only=False)
                assert saved["condition"] == self.cond
                assert saved["lock_sha256"] == self.lock_sha
                self.restore_state(saved, restore_optimizer=True, restore_cursor=True)
                atomic_json(
                    self.output / "restoration_verification.json",
                    {
                        "status": "PASS",
                        "source": candidate.name,
                        "next_index": self.cursor["next_index"],
                    },
                )
                return
            except Exception:
                if candidate.name == "resume.pt" and (self.output / "resume_previous.pt").exists():
                    continue
                raise

    def load_inputs(self, rid):
        cache_name, expected = self.entries[rid]
        cache_root = self.cache_roots[cache_name]
        if rid not in self.checked_cache:
            npz_path = cache_root / "inputs" / rid[4:6] / f"{rid}.npz"
            assert sha256_file(npz_path) == expected, rid
            self.checked_cache.add(rid)
        raw, valid, physics = self.trial.arm.load_example(self.data[rid], cache_root)
        signal, valid = self.P.encode_signal(raw[:, 0], valid, "continuous")
        return signal, valid, physics

    def train_step(self, rid, step_num, role_override=None, check_grads=False):
        row = self.data[rid]
        seq = row["sequence"]
        length = len(seq)
        signal, valid, physics = self.load_inputs(rid)

        scale = lr_multiplier(step_num, self.total_steps)
        for group in self.groups:
            peak = LR_LORA_PEAK if group["role"] == "lora" else LR_HEAD_PEAK
            group["lr"] = scale * peak

        self.optimizer.zero_grad(set_to_none=True)

        mask_str = row.get("label_mask")
        observed = (
            np.fromiter((ch == "1" for ch in mask_str), dtype=bool, count=length)
            if mask_str is not None
            else np.ones(length, dtype=bool)
        )
        fully_observed = bool(observed.all())

        win_list, gold, masks, coverage = build_supervision(
            length,
            row["pairs"],
            self.B.windows,
            observed=observed,
            min_separation=self.loss_config.min_separation,
        )
        denominator = int(np.count_nonzero(coverage))
        assert denominator > 0, rid

        role = role_override if role_override is not None else self.schedule_roles.get(rid, "background_bce_only")
        role_mult = float(self.role_multipliers.get(role, DEFAULT_ROLE_MULTIPLIERS.get(role, 0.0)))

        crossing_sup = None
        if self.arm != "control" and role.startswith("carrot_") and row["has_pk"]:
            crossing_sup = prepare_crossing_supervision(
                row["pairs"],
                seq,
                win_list,
                masks,
                coverage,
                observed=observed,
                min_stem_len=self.loss_config.min_crossing_stem,
                min_separation=self.loss_config.min_separation,
            )

        active_windows = [idx for idx, m in enumerate(masks) if m.any()]
        num_active = max(1, len(active_windows))
        observed_pairs = [(i, j) for i, j in row["pairs"] if observed[i] and observed[j]]

        total_loss_val = 0.0
        aux_loss_val = 0.0
        aux_active = False

        for w_idx in active_windows:
            a, b = win_list[w_idx]
            mask = masks[w_idx]
            block = np.s_[a:b, a:b]
            prior = torch.as_tensor(physics[block], device="cuda", dtype=torch.float32)
            head_logits = self.pred.forward(seq[a:b], signal[a:b], valid[a:b], prior, *self.modules)

            anchors_local = [
                (i - a, j - a) for i, j in observed_pairs if a <= i < j < b
            ]
            loss, diag = compute_window_pk_weighted_loss(
                head_logits=head_logits,
                physics_prior=prior,
                gold_block=gold[block],
                window_mask=mask,
                coverage_block=coverage[block],
                denominator=denominator,
                window_bounds=(a, b),
                config=self.loss_config,
                role=role,
                role_multiplier=role_mult,
                window_pos_pairs=crossing_sup["window_pos_pairs"][w_idx] if crossing_sup else None,
                total_clean_pairs=len(crossing_sup["clean_pairs"]) if crossing_sup else 0,
                window_stem_couples=crossing_sup["window_stem_couples"][w_idx] if crossing_sup else None,
                couple_coverage=crossing_sup["couple_coverage"] if crossing_sup else None,
                anchor_pairs_local=anchors_local,
                num_active_windows=num_active,
                has_pk=bool(row["has_pk"]),
                fully_observed=fully_observed,
            )
            assert torch.isfinite(loss), rid
            loss.backward()
            total_loss_val += float(loss.detach())
            aux_loss_val += diag["carrot_loss"] + diag["stick_loss"]
            aux_active = aux_active or diag["aux_active"]

        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        assert torch.isfinite(grad_norm), rid
        if check_grads:
            assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in self.params)
            assert all(
                p.grad is None
                for name, p in self.pred.backbone.named_parameters()
                if "lora_" not in name
            )
        self.optimizer.step()
        return total_loss_val, aux_loss_val, aux_active

    def score_split(self, ids, label, checkpoint_sha, save_pairs=False):
        directory = self.output / label
        directory.mkdir(parents=True, exist_ok=True)
        manifest = {
            "ids": list(ids),
            "checkpoint_sha": checkpoint_sha,
            "order_sha": self.manifest["order_sha256"],
            "arm": self.arm,
            "label": label,
            "tracks": ["greedy", "prune_rescue", "top4"],
        }
        mpath = directory / "manifest.json"
        if mpath.exists():
            assert json.loads(mpath.read_text()) == manifest
        else:
            atomic_json(mpath, manifest)

        for module in self.modules:
            module.eval()
        with torch.inference_mode():
            for offset in range(0, len(ids), 50):
                part = ids[offset : offset + 50]
                shard_path = directory / f"{offset:05d}.json"
                if shard_path.exists():
                    assert [r["id"] for r in json.loads(shard_path.read_text())] == part
                    continue
                shard_records = []
                for rid in part:
                    row = self.data[rid]
                    signal, valid, physics = self.load_inputs(rid)
                    p100, p025, p000 = predict_three_regimes(
                        self.pred, self.modules, row["sequence"], signal, valid, physics, self.B
                    )
                    shard_records.append(
                        score_rna_all_tracks(
                            row, p100, p025, p000, save_pairs=save_pairs
                        )
                    )
                atomic_json(shard_path, shard_records)
                if STOP:
                    self.save_resume()
                    raise SystemExit(75)
        atomic_json(
            directory / "complete.json",
            {"checkpoint_sha": checkpoint_sha, "rows": len(ids)},
        )

    def run_pilot(self):
        """Bit-identical replay + carrot/stick/long-RNA gradient check before full run."""
        pos_id = next(rid for rid in self.order if self.schedule_roles[rid] == "carrot_comp_strong")
        neg_id = next(rid for rid in self.order if self.schedule_roles[rid] == "stick_tier1_pk_capable")
        long_id = next(rid for rid in self.order if self.data[rid]["length"] > 1022)
        for module in self.modules:
            module.train()
        aux_flags = []
        for idx, rid in enumerate((pos_id, neg_id, long_id), 1):
            replay_path = self.output / "replay.pt"
            atomic_torch_save(replay_path, self.payload())
            saved = torch.load(replay_path, map_location="cpu", weights_only=False)
            self.restore_state(copy.deepcopy(saved))
            loss_a, aux_a, active_a = self.train_step(rid, idx, check_grads=True)
            state_a = copy.deepcopy(self.payload())
            self.restore_state(copy.deepcopy(saved))
            loss_b, aux_b, active_b = self.train_step(rid, idx, check_grads=True)
            assert loss_a == loss_b and aux_a == aux_b and active_a == active_b
            self.fresh.CHECK.same(state_a, self.payload())
            aux_flags.append({"id": rid, "role": self.schedule_roles[rid], "aux": aux_a, "active": active_a})
        if self.arm != "control":
            assert aux_flags[0]["active"] and aux_flags[1]["active"]
        else:
            assert all(not f["active"] for f in aux_flags)
        atomic_json(
            self.output / "PASS.json",
            {
                "status": "PASS",
                "arm": self.arm,
                "initial_sha": self.initial_sha,
                "order_sha": self.manifest["order_sha256"],
                "lock_sha": self.lock_sha,
                "checks": aux_flags,
            },
        )
        print("PILOT_PASS", self.arm, aux_flags, flush=True)

    def run_train(self):
        pilot_path = self.analysis_root / "pilots" / self.arm / "PASS.json"
        pilot = json.loads(pilot_path.read_text())
        assert pilot["status"] == "PASS"
        assert pilot["initial_sha"] == self.initial_sha
        assert pilot["order_sha"] == self.manifest["order_sha256"]

        for target_step in self.history_steps:
            ckpt_path = self.output / f"step_{target_step}.pt"
            if not ckpt_path.exists():
                for module in self.modules:
                    module.train()
                seg_start = time.monotonic()
                for idx in range(self.cursor["next_index"], target_step):
                    loss, aux, active = self.train_step(self.order[idx], idx + 1)
                    self.cursor["next_index"] = idx + 1
                    self.cursor["loss_sum"] += loss
                    self.cursor["loss_count"] += 1
                    self.cursor["aux_sum"] += aux
                    self.cursor["aux_active_count"] += int(active)
                    if (idx + 1) % 200 == 0:
                        elapsed = time.monotonic() - seg_start
                        print(
                            f"[{self.arm}] step {idx + 1}/{self.total_steps} "
                            f"mean_loss={self.cursor['loss_sum'] / self.cursor['loss_count']:.4f} "
                            f"last_aux={aux:.4f} elapsed={elapsed:.0f}s",
                            flush=True,
                        )
                    if (idx + 1) % 500 == 0 or STOP:
                        self.cursor["train_seconds"] += time.monotonic() - seg_start
                        seg_start = time.monotonic()
                        self.save_resume()
                    if STOP:
                        raise SystemExit(75)
                self.cursor["train_seconds"] += time.monotonic() - seg_start
                atomic_torch_save(ckpt_path, self.payload())
                self.save_resume()
            ckpt_sha = sha256_file(ckpt_path)
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.restore_state(saved, restore_optimizer=False, restore_cursor=False)
            self.score_split(self.cal_ids, f"calibration_{target_step}", ckpt_sha, save_pairs=False)

        atomic_json(
            self.output / "COMPLETE.json",
            {
                "status": "COMPLETE",
                "arm": self.arm,
                "steps": list(self.history_steps),
                "order_sha": self.manifest["order_sha256"],
                "lock_sha": self.lock_sha,
            },
        )
        print("TRAIN_COMPLETE", self.arm, flush=True)


def run_select(root, arms):
    """Run locked calibration selection across all completed arms (no auto-submission)."""
    out = Path(root) / ANALYSIS_SUBDIR
    cfg = GuardedSelectionConfig()

    base_manifest, base_records = load_eval_records(out / "runs/frozen/calibration_0")
    assert len(base_records) == 3124
    baseline_greedy = summarize_track(base_records, track="greedy", config=cfg)
    baseline_pr = summarize_track(base_records, track="prune_rescue", config=cfg)
    baseline_top4 = summarize_top4_panel(base_records)
    baseline_entry = dict(
        arm="frozen",
        step=0,
        checkpoint_sha=base_manifest["checkpoint_sha"],
        **baseline_greedy,
        prune_rescue=baseline_pr,
        top4_rank1=baseline_top4["rank1"],
        top4_oracle=baseline_top4["oracle_best_of_k"],
    )

    entries = []
    order_sha = None
    for arm in arms:
        run_dir = out / "runs" / arm
        receipt = json.loads((run_dir / "COMPLETE.json").read_text())
        contract = json.loads((run_dir / "trial_contract.json").read_text())
        assert receipt["status"] == "COMPLETE"
        assert contract["initial_sha"] == base_manifest["checkpoint_sha"]
        assert order_sha in (None, contract["order_sha"])
        order_sha = contract["order_sha"]
        for step in contract["checkpoint_steps"]:
            m, recs = load_eval_records(run_dir / f"calibration_{step}")
            assert m["ids"] == base_manifest["ids"]
            assert m["order_sha"] == order_sha
            s_greedy = summarize_track(recs, track="greedy", config=cfg)
            s_pr = summarize_track(recs, track="prune_rescue", config=cfg)
            s_top4 = summarize_top4_panel(recs)
            entries.append(
                dict(
                    arm=arm,
                    step=step,
                    checkpoint_sha=m["checkpoint_sha"],
                    **s_greedy,
                    prune_rescue=s_pr,
                    top4_rank1=s_top4["rank1"],
                    top4_oracle=s_top4["oracle_best_of_k"],
                )
            )

    decision = select_locked_checkpoint(baseline_entry, entries, config=cfg)
    decision["order_sha"] = order_sha
    decision["initial_sha"] = base_manifest["checkpoint_sha"]
    atomic_json(out / "selection.json", decision)

    lines = [
        "# PK-Weighted Broader Continuation — Calibration Selection",
        "",
        "Starting checkpoint: **RiNALMo Broader · Output After Training · Epoch 3**.",
        "Calibration split: 3,124 Broader validation RNAs (217 PK+, 2,907 PK−).",
        "",
        "## Greedy (λ = 1.00) — Primary Selection Track",
        "",
        "| Arm | Step | Whole F1 | Verified PK F1 | False Calls | Composite | Eligible |",
        "|---|---:|---:|---:|---:|---:|---|",
        "| frozen | 0 | {:.4f} | {:.4f} | {:.2%} | {:.4f} | baseline |".format(
            baseline_entry["whole"],
            baseline_entry["verified"],
            baseline_entry["false_pk_rate"],
            decision["baseline"]["composite_score"],
        ),
    ]
    for e in decision["entries"]:
        lines.append(
            "| {} | {} | {:.4f} | {:.4f} | {:.2%} | {:.4f} | {} |".format(
                e["arm"],
                e["step"],
                e["whole"],
                e["verified"],
                e["false_pk_rate"],
                e["composite_score"],
                "PASS" if e["selection_audit"]["eligible"] else "FAIL",
            )
        )
    lines.extend([
        "",
        "## Prune + Rescue ([0.25, 3, 0.90]) — Companion Single-Structure View",
        "",
        "| Arm | Step | Whole F1 | Verified PK F1 | False Calls |",
        "|---|---:|---:|---:|---:|",
        "| frozen | 0 | {:.4f} | {:.4f} | {:.2%} |".format(
            baseline_pr["whole"], baseline_pr["verified"], baseline_pr["false_pk_rate"]
        ),
    ])
    for e in decision["entries"]:
        pr = e["prune_rescue"]
        lines.append(
            "| {} | {} | {:.4f} | {:.4f} | {:.2%} |".format(
                e["arm"], e["step"], pr["whole"], pr["verified"], pr["false_pk_rate"]
            )
        )
    lines.append("")
    if decision["candidate"]:
        win = decision["candidate"]
        lines.append(
            f"**Decision: LOCKED `{win['arm']}` at step {win['step']}** "
            f"(composite {win['composite_score']:.4f}). Ready for one-shot confirmation on 2,818 RNAs."
        )
    else:
        lines.append("**Decision: RETAIN_BASELINE.** No candidate cleared all calibration guardrails.")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": decision["status"], "candidate": decision["candidate"]}), flush=True)


def run_finish(root):
    """Summarize locked one-shot confirmation on 2,818 Broader validation RNAs."""
    out = Path(root) / ANALYSIS_SUBDIR
    cfg = GuardedSelectionConfig()
    decision = json.loads((out / "selection.json").read_text())
    assert decision["status"] == "LOCKED"
    selected = decision["candidate"]

    cal_m, _ = load_eval_records(out / "runs/frozen/calibration_0")
    base_m, base_recs = load_eval_records(out / "runs/frozen/confirmation")
    cand_m, cand_recs = load_eval_records(out / "runs" / selected["arm"] / "confirmation")
    assert base_m["ids"] == cand_m["ids"]
    assert base_m["checkpoint_sha"] == decision["initial_sha"]
    assert cand_m["checkpoint_sha"] == selected["checkpoint_sha"]
    assert len(cand_recs) == 2818

    result = evaluate_confirmation(
        base_recs,
        cand_recs,
        config=cfg,
        calibration_ids=cal_m["ids"],
    )
    result["selected_arm"] = selected["arm"]
    result["selected_step"] = selected["step"]
    atomic_json(out / "confirmation.json", result)

    report_path = out / "REPORT.md"
    existing = report_path.read_text().split("\n## Confirmation")[0]
    b, c = result["baseline"], result["candidate"]
    ci = result["intervals"]
    b_pr, c_pr = result["tracks"]["prune_rescue"]["baseline"], result["tracks"]["prune_rescue"]["candidate"]
    conf_block = [
        "",
        "## Confirmation (2,818 RNAs; 217 PK+, 2,601 PK−)",
        "",
        "| Track | Model | Whole F1 | Verified PK F1 | False Calls |",
        "|---|---|---:|---:|---:|",
        f"| Greedy (λ = 1.00) | Frozen Epoch 3 | {b['whole']:.4f} | {b['verified']:.4f} | {b['false_pk_rate']:.2%} |",
        f"| Greedy (λ = 1.00) | {selected['arm']} step {selected['step']} | {c['whole']:.4f} | {c['verified']:.4f} | {c['false_pk_rate']:.2%} |",
        f"| Prune + Rescue | Frozen Epoch 3 | {b_pr['whole']:.4f} | {b_pr['verified']:.4f} | {b_pr['false_pk_rate']:.2%} |",
        f"| Prune + Rescue | {selected['arm']} step {selected['step']} | {c_pr['whole']:.4f} | {c_pr['verified']:.4f} | {c_pr['false_pk_rate']:.2%} |",
        "",
        f"Paired 95% split-group bootstrap CIs (Greedy): "
        f"ΔWhole [{ci['whole_delta'][0]:+.4f}, {ci['whole_delta'][1]:+.4f}], "
        f"ΔVerified PK [{ci['verified_delta'][0]:+.4f}, {ci['verified_delta'][1]:+.4f}], "
        f"ΔFalse Calls [{ci['false_call_delta'][0]:+.4f}, {ci['false_call_delta'][1]:+.4f}].",
        "",
        f"**Confirmation Decision: {result['status']}.**",
    ]
    report_path.write_text(existing + "\n".join(conf_block) + "\n")
    print(json.dumps({"status": result["status"], "checks": result["checks"], "intervals": ci}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("pilot", "train", "baseline_cal", "baseline_conf", "select", "confirm", "finish"),
    )
    parser.add_argument("root", type=Path, help="PetaLibrary release root (george_v3_candidate_20261203)")
    parser.add_argument("--arm", choices=tuple(ARM_CONFIGS.keys()), default="pk_balanced")
    parser.add_argument("--arms", nargs="+", choices=tuple(ARM_CONFIGS.keys()), default=["control", "pk_balanced", "pk_strong_carrot"])
    parser.add_argument("--manifest", type=Path, default=HERE / "hygiene_manifest.json.gz")
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _handle_stop)

    if args.stage == "select":
        run_select(args.root, args.arms)
        return
    if args.stage == "finish":
        run_finish(args.root)
        return

    if args.stage in ("baseline_cal", "baseline_conf"):
        # Score frozen Epoch 3 baseline under identical single-pass 3-regime evaluation
        trainer = PKWeightedTrainer(
            args.root, arm="frozen", stage=args.stage, manifest_path=args.manifest, checkpoint_override=args.checkpoint
        )
        saved = torch.load(trainer.initial_path, map_location="cpu", weights_only=False)
        trainer.restore_state(saved, restore_optimizer=False, restore_cursor=False)
        if args.stage == "baseline_cal":
            trainer.score_split(trainer.cal_ids, "calibration_0", trainer.initial_sha, save_pairs=False)
        else:
            trainer.score_split(trainer.conf_ids, "confirmation", trainer.initial_sha, save_pairs=True)
        return

    trainer = PKWeightedTrainer(
        args.root, arm=args.arm, stage=args.stage, manifest_path=args.manifest, checkpoint_override=args.checkpoint
    )
    if args.stage == "pilot":
        trainer.run_pilot()
    elif args.stage == "train":
        trainer.run_train()
    elif args.stage == "confirm":
        decision = json.loads((trainer.analysis_root / "selection.json").read_text())
        assert decision["status"] == "LOCKED"
        assert decision["candidate"]["arm"] == args.arm
        step = int(decision["candidate"]["step"])
        ckpt_path = trainer.output / f"step_{step}.pt"
        assert sha256_file(ckpt_path) == decision["candidate"]["checkpoint_sha"]
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        trainer.restore_state(saved, restore_optimizer=False, restore_cursor=False)
        trainer.score_split(trainer.conf_ids, "confirmation", decision["candidate"]["checkpoint_sha"], save_pairs=True)


if __name__ == "__main__":
    main()
