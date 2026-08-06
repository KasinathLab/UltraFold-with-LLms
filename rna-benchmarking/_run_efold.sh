#!/bin/bash
cd /mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -u benchmark_eternafold.py --frac 0.20 --seed 1016 --procs 28 --out results_eternafold > run_eternafold.log 2>&1
echo EFOLD_DONE > efold_done.flag
