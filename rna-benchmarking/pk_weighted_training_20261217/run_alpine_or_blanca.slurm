#!/bin/bash -l
#SBATCH --job-name=pk-weighted-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append

# Submit with explicit Alpine or generic Blanca flags (NEVER blanca-biokem partition/QoS):
#
#   Alpine example (aa100 or al40):
#     module load slurm/alpine
#     sbatch --partition=aa100 --qos=normal --gres=gpu:1 --time=06:00:00 \
#       -J pk-w-balanced -o "$OUT/train-pk_balanced-%j.log" \
#       run_alpine_or_blanca.slurm "$ROOT" alpine train pk_balanced
#
#   Generic Blanca example (MUST refresh live BioKEM node exclusion list before sbatch):
#     module load slurm/blanca
#     BANNED=$(sinfo -N -h -p blanca-biokem -o '%N' | sort -u | paste -sd, -)
#     test -n "$BANNED"
#     sbatch --account=blanca-biokem --partition=blanca-curc-gpu,blanca-ivc \
#       --qos=preemptable --gres=gpu:a100:1 --exclude="$BANNED" --time=06:00:00 \
#       -J pk-w-balanced -o "$OUT/train-pk_balanced-%j.log" \
#       run_alpine_or_blanca.slurm "$ROOT" blanca train pk_balanced

set -euo pipefail

root=${1:?PetaLibrary release root (george_v3_candidate_20261203)}
platform=${2:?alpine or blanca}
stage=${3:?pilot|train|baseline_cal|baseline_conf|select|confirm|finish}
arm=${4:-pk_balanced}

# Hard safety guard: never run on any node listed in blanca-biokem
if [[ "$platform" == blanca ]]; then
  module load slurm/blanca
  banned=$(sinfo -N -h -p blanca-biokem -o '%N' | sort -u)
  if [[ -z "$banned" ]]; then
    echo "ERROR: Could not query blanca-biokem node list for exclusion safety check." >&2
    exit 3
  fi
  current_host=$(hostname -s)
  if printf '%s\n' "$banned" | grep -Fxq "$current_host"; then
    echo "ERROR: Refusing to run on BioKEM node $current_host." >&2
    exit 3
  fi
  if [[ "${SLURM_JOB_PARTITION:-}" == "blanca-biokem" || "${SLURM_JOB_QOS:-}" == "blanca-biokem" ]]; then
    echo "ERROR: Refusing to run in blanca-biokem partition or QoS." >&2
    exit 3
  fi
elif [[ "$platform" == alpine ]]; then
  module load slurm/alpine
else
  echo "ERROR: Unsupported platform '$platform' (expected alpine or blanca)." >&2
  exit 2
fi

p=/projects/vemu9934/spyder-fold
prior=/scratch/alpine/vemu9934/spyder-fold/fresh_start_20261107_v1
code_dir="$root/analysis/pk_weighted_training_20261217/code"
manifest="$code_dir/hygiene_manifest.json.gz"

export SPYDER_PLATFORM="$platform"
export SPYDER_PRIOR_PROJECT="$prior/project"
export SPYDER_RINALMO_MODEL="$p/runtime/v31-rinalmo-project/models/rinalmo"
export SPYDER_DGRNA_CHECKPOINT="$SPYDER_PRIOR_PROJECT/models/dgrna/checkpoints/checkpoint_best_100M.pt"
export SPYDER_RUN_ROOT="$root/analysis/pk_weighted_training_20261217"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

if [[ "$platform" == alpine ]]; then
  runtime="$p/runtime/pytorch251-cuda121-devel.sif"
  python="$p/environments/torch251-cuda121-py312-fresh-v1/bin/python"
  export SPYDER_RUNTIME_RECEIPT="$p/runtime/v31-assets.sha256"
else
  stable="$p/runtime/dgrna-sm120-v1"
  runtime="$stable/pytorch-2.9.0-cuda12.8-devel.sif"
  export APPTAINERENV_PYTHONPATH="$(cat "$stable/build_pass.txt")"
  export SPYDER_RUNTIME_RECEIPT="$root/jobs/blackwell_rinalmo_ready.txt"
  python="$(cat "$SPYDER_RUNTIME_RECEIPT")/bin/python"
fi

test -s "$root/jobs/training_inputs.json"
test -s "$code_dir/train_pk_weighted.py"
test -s "$manifest"

apptainer=$(command -v apptainer || printf '%s' /curc/sw/apptainer/1.2.4/bin/apptainer)

extra_args=()
case "$stage" in
  pilot|train|confirm)
    extra_args=(--arm "$arm" --manifest "$manifest")
    ;;
  baseline_cal|baseline_conf)
    extra_args=(--manifest "$manifest")
    ;;
  select)
    if [[ "$#" -ge 4 ]]; then
      extra_args=(--arms "${@:4}")
    else
      extra_args=(--arms control pk_balanced pk_strong_carrot)
    fi
    ;;
  finish)
    extra_args=()
    ;;
  *)
    echo "ERROR: Unknown stage '$stage'." >&2
    exit 2
    ;;
esac

child=""
forward_signal() {
  if [[ -n "$child" ]]; then
    kill -USR1 "$child" 2>/dev/null || true
  fi
}
trap forward_signal USR1 TERM INT

nv_flag=()
case "$stage" in
  pilot|train|baseline_cal|baseline_conf|confirm)
    nv_flag=(--nv)
    ;;
esac

"$apptainer" exec "${nv_flag[@]}" --bind /projects,/scratch/alpine,/pl/active,/curc "$runtime" \
  "$python" -u "$code_dir/train_pk_weighted.py" "$stage" "$root" "${extra_args[@]}" &
child=$!

set +e
wait "$child"
code=$?
while kill -0 "$child" 2>/dev/null; do
  wait "$child"
  code=$?
done
set -e

if [[ "$code" == 75 && "${SLURM_RESTART_COUNT:-0}" -lt 8 ]]; then
  case "$stage" in
    train|baseline_cal|baseline_conf|confirm)
      scontrol requeue "$SLURM_JOB_ID"
      exit $?
      ;;
  esac
fi

exit "$code"
