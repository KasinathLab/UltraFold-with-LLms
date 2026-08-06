#!/bin/bash
cd /mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export DATAPATH=/mnt/work_1/vemu9934/UltraFold-with-LLms/tools/physics/rnastructure/share/rnastructure/data_tables
.venv/bin/python -u benchmark_rnastructure.py --frac 0.20 --seed 1016 --procs 28 --out results_rnastructure > run_rnastructure.log 2>&1
echo RS_DONE > rs_done.flag
