#!/bin/bash
# Master Sequential Runner:
# Step 1: Run/Resume Phase 3 (SHAPE + LoRA) to completion.
# Step 2: Automatically run ONLY the Hybrid Multi-Engine + ThreshKnot pipeline.
set -u
cd /mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking

echo "[$(date +'%H:%M:%S')] STEP 1: RESUMING PHASE 3 (SHAPE + LORA)..." >> logs_lora_shape_physics/_progress.txt
./run_lora_shape_physics.sh >> logs_lora_shape_physics/_progress.txt 2>&1

echo "[$(date +'%H:%M:%S')] PHASE 3 COMPLETE. STOPPING (AUTO-LAUNCH OF STEP 2 DISABLED)." >> logs_lora_shape_physics/_progress.txt

