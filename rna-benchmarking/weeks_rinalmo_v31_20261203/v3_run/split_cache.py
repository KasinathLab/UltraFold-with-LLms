"""Use a GPU for RNet and independent CPU workers for RNAstructure."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import hashlib
from pathlib import Path
import subprocess
from threading import local
from time import monotonic
from types import SimpleNamespace
import sys

import numpy as np

import inputs

ROOT = inputs.ROOT
CACHE = ROOT / "cache"
PROFILE_DIR = CACHE / "rnet_profiles"
ARM = inputs.ARM
sys.path.insert(0, str(ARM / "project/rna-benchmarking/george_arm_a_dataset_20261125_v1"))
import features

NATIVE = features.BENCH / "physics_bypass_comparison_20261023_v1/physics.py"
RNET = features.BENCH / "rnet_preflight_20261002_v1/rnet_common.py"
EXECUTABLE = ARM / "rnastructure"


def profile_path(row):
    name = row["id"]
    return PROFILE_DIR / name[4:6] / (name + ".npy")


def completed(row):
    feature = features.feature_path(CACHE, row["id"])
    return feature.with_suffix(".json").is_file()


def check_profile(row, profile):
    if profile.shape != (row["length"], 2) or profile.dtype != np.float32 or not np.isfinite(profile).all():
        raise ValueError(f"Invalid RNet profile for {row['id']}")
    return profile


def load_rnet(engine):
    import torch

    sys.path.insert(0, str(ROOT / "jobs/rnet-python-deps"))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    rnet = features.load_module("curated_rnet", RNET)
    assert rnet.base_identity()["weights_sha256"] == engine["rnet_weights_sha256"]
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    model, _ = rnet.load_model()
    return model, rnet


def predict(row, model, rnet):
    sequence = row["sequence"]
    sums = np.zeros((len(sequence), 2), np.float32)
    coverage = np.zeros(len(sequence), np.uint8)
    for start, end in features.windows(len(sequence)):
        sums[start:end] += rnet.infer(model, [sequence[start:end]])[0]
        coverage[start:end] += 1
    assert coverage.min() > 0
    return check_profile(row, sums / coverage[:, None])


def pilot(rows, engine):
    candidates = [r for r in rows if inputs.shard_of(r["id"]) in (0, 1) and completed(r)]
    model, rnet = load_rnet(engine)
    comparisons = []
    for target in (100, 300, 600, 900, 1200, 1500, 2000, 2500):
        row = min(candidates, key=lambda r: (abs(r["length"] - target), r["id"]))
        candidates.remove(row)
        old_path = features.feature_path(CACHE, row["id"])
        assert inputs.read(old_path.with_suffix(".json"))["sha256"] == inputs.sha(old_path)
        previous, _, _ = features.load_example(row, CACHE)
        start = monotonic()
        delta = np.abs(predict(row, model, rnet) - previous)
        result = dict(length=row["length"], max_absolute_error=float(delta.max()),
                      mean_absolute_error=float(delta.mean()), seconds=round(monotonic() - start, 3))
        print(result, flush=True)
        comparisons.append(result)
    assert max(r["max_absolute_error"] for r in comparisons) <= 0.005
    assert max(r["mean_absolute_error"] for r in comparisons) <= 0.001
    inputs.save(ROOT / "jobs/rtx_rnet_pilot.json",
                dict(status="PASS", feature_engine_sha256=inputs.sha(CACHE / "engine.json"),
                     comparisons=comparisons))


@contextmanager
def shard_lock(stage, index):
    with (CACHE / f"{stage}-{index}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def generate_profiles(rows, index, engine):
    receipt = inputs.read(ROOT / "jobs/rtx_rnet_pilot.json")
    assert receipt["status"] == "PASS" and receipt["feature_engine_sha256"] == inputs.sha(CACHE / "engine.json")
    model = None
    archived = 0
    for n, row in enumerate(rows, 1):
        if not completed(row):
            path = profile_path(row)
            if path.exists():
                check_profile(row, np.load(path, allow_pickle=False))
            else:
                if model is None:
                    model, rnet = load_rnet(engine)
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix(".tmp")
                with temp.open("wb") as f:
                    np.save(f, predict(row, model, rnet), allow_pickle=False)
                temp.replace(path)
            archived += 1
        if n % 100 == 0:
            print(f"RNET shard {index} {n}/{len(rows)} profiles staged {archived}", flush=True)
    print(f"RNET_PASS shard {index}, {archived} profiles staged", flush=True)


def run_native(command, *, timeout, **kwargs):
    return subprocess.run(command, timeout=max(timeout, 7200), **kwargs)


def fold(rows, split, shard, workers, engine):
    assert inputs.sha(NATIVE) == engine["native_code_sha256"]
    assert inputs.sha(EXECUTABLE / "bin/partition") == engine["partition_sha256"]
    assert inputs.sha(EXECUTABLE / "bin/ProbabilityPlot") == engine["probabilityplot_sha256"]
    (CACHE / "scratch").mkdir(exist_ok=True)
    context = local()

    def compute(row):
        if not hasattr(context, "native"):
            context.native = features.load_module("native", NATIVE)
            # Keep the pinned command and outputs while allowing long folds to finish.
            context.native.subprocess = SimpleNamespace(run=run_native, STDOUT=subprocess.STDOUT)
        profile = check_profile(row, np.load(profile_path(row), allow_pickle=False))
        features.make_features(row, profile, CACHE, context.native, EXECUTABLE)

    remaining = [row for row in rows if not completed(row)]
    # Start long folds first so they can finish while workers drain the short queue.
    remaining.sort(key=lambda r: (-r["length"], r["id"]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(compute, row) for row in remaining]
        for n, future in enumerate(as_completed(tasks), 1):
            future.result()
            if n % 100 == 0:
                print(f"FOLD {split} shard {shard} {n}/{len(tasks)} new inputs", flush=True)
    ids = sorted(row["id"] for row in rows)
    assert all(completed(row) for row in rows)
    inputs.save(CACHE / f"{split}-{shard}-{inputs.SHARDS}.json",
                dict(status="PASS", split=split, examples=len(ids), pilot=False,
                     shard_index=shard, shards=inputs.SHARDS,
                     examples_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest()))
    print(f"FOLD_PASS {split} shard {shard}, {len(remaining)} new inputs", flush=True)


def run_shard(stage, index, workers, missing, engine, *, repair=False):
    assert 0 <= index < 2 * inputs.SHARDS
    split_index, shard = divmod(index, inputs.SHARDS)
    split = ("train", "validation")[split_index]
    selected = [row for row in missing[split] if inputs.shard_of(row["id"]) == shard]
    with shard_lock(stage, index):
        if stage == "rnet":
            generate_profiles(selected, index, engine)
        elif stage == "fold":
            if not repair or not (CACHE / f"{split}-{shard}-{inputs.SHARDS}.json").is_file():
                fold(selected, split, shard, workers, engine)
        else:
            raise ValueError(f"Unknown cache stage {stage}")


if __name__ == "__main__":
    stage = sys.argv[1]
    _, engine_sha, _, _, _, missing = inputs.screen()
    assert engine_sha == inputs.sha(CACHE / "engine.json")
    engine = inputs.read(CACHE / "engine.json")
    if stage == "pilot":
        pilot(missing["train"], engine)
    elif stage == "repair":
        for index in range(2 * inputs.SHARDS):
            run_shard("fold", index, int(sys.argv[3]), missing, engine, repair=True)
    else:
        run_shard(stage, int(sys.argv[2]), int(sys.argv[3]), missing, engine)
