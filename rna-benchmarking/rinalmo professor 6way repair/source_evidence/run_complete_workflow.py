#!/usr/bin/env python3
"""
run_complete_workflow.py — End-to-End Master Workflow Driver.

Executes:
1. run_full_6way_experiment.py (trains C1..C6, dev eval, six-real eval, results & deltas)
2. RINALMO_FINAL_6WAY_GATE.py (primary artifact consistency gate)
3. package_and_verify_archive.py (packaging, sha256 manifest, archive self-check)
"""

import os
import sys
import time
import subprocess

REPAIR_DIR = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/rinalmo professor 6way repair"
SRC_DIR = os.path.join(REPAIR_DIR, "source_evidence")
PYTHON = "/mnt/work_1/vemu9934/conda-envs/UltraFold/bin/python"


def run_step(cmd, desc):
    print(f"\n========================================================")
    print(f"STEP: {desc}")
    print(f"COMMAND: {' '.join(cmd)}")
    print(f"========================================================")
    t0 = time.time()
    res = subprocess.run(cmd, cwd=REPAIR_DIR)
    dt = time.time() - t0
    if res.returncode != 0:
        print(f"ERROR: {desc} failed with exit code {res.returncode} after {dt:.1f}s")
        sys.exit(res.returncode)
    print(f"SUCCESS: {desc} completed in {dt:.1f}s")


def main():
    print("=== STARTING MASTER FULL 6-WAY EXPERIMENT WORKFLOW ===")
    t_start = time.time()

    # Step 1: Run 6-Way Experiment
    run_step([PYTHON, "-u", os.path.join(SRC_DIR, "run_full_6way_experiment.py")], "6-Way Matrix Training & Evaluation")

    # Step 2: Run Final Consistency Gate
    run_step([PYTHON, "-u", os.path.join(SRC_DIR, "RINALMO_FINAL_6WAY_GATE.py")], "Primary Artifact Final Consistency Gate")

    # Step 3: Package & Verify Archive
    run_step([PYTHON, "-u", os.path.join(SRC_DIR, "package_and_verify_archive.py")], "Packaging & Self-Check Verification")

    total_time = time.time() - t_start
    print(f"\n========================================================")
    print(f"ALL WORKFLOW STEPS COMPLETE IN {total_time/3600:.2f} HOURS ({total_time:.1f}s)")
    print(f"========================================================")


if __name__ == "__main__":
    main()
