#!/bin/bash
cd /mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
$PY -u benchmark_real.py --frac 0.20 --seed 1016 --out results_native > run_native.log 2>&1
$PY -u benchmark_real.py --frac 0.20 --seed 1016 --ctx 150 --win 150 --step 30 --out results_product > run_product.log 2>&1
echo BOTH_DONE > runs_done.flag
