#!/usr/bin/env bash
set -euo pipefail

work=$(cd "$(dirname "$0")" && pwd)
: "${NUCLEO_CHECKOUT:=/mnt/work_1/vemu9934/_tmp/spyder-nucleo}"
: "${NUCLEO_PYTHON:=/mnt/work_1/vemu9934/_tmp/spyder-nucleo-env/bin/python}"
cd "$NUCLEO_CHECKOUT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1 NUCLEO_FORCE_TORCH_TRIMUL_N=4096

for batch in "$@"; do
    "$NUCLEO_PYTHON" -u runner/predict_rna.py \
        --input_json_path "$work/$batch.json" --dump_dir "$work/$batch" \
        --load_checkpoint_dir release_data/checkpoints --model_name nucleo_post_casp \
        --use_wandb False --use_msa False --seeds 101 --sample_diffusion.N_sample 5 \
        --infer_setting.sample_diffusion_chunk_size 1 --num_workers 0 \
        --ranking.top_n 1 --ranking.rank_by plddt > "$work/$batch.log" 2>&1
done
