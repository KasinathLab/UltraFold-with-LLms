# Approved RNet experiment

18 fresh conditions: DGRNA with LoRA, RiNALMo with LoRA, and frozen RiNALMo;
each uses no reactivity, binary RNet, or continuous RNet, with physics ON and OFF.
One seed per backbone, three epochs, 33,356 train RNAs, 1,756 dev RNAs.
The historical dataset, epoch orders, BPP bytes and fresh head/adapter initializers are locked.
RNet conditioning is predicted 2A3/SHAPE, not measured probing or the structure-derived proxy.
234 ambiguous RNAs remain present with their full RNet profile MISSING.

## Launch and reconnect

Run from the repository root:

```bash
rna-benchmarking/.venv/bin/python rna-benchmarking/rnet_training_20261003_v1/src/status.py
```

The full job runs in detached tmux session `rna-rnet-20261003-v1`.
Closing SSH, VS Code or this chat leaves that session running. The remote PC must remain on and awake.
The supervisor runs conditions serially, so no manual command is needed between them.

If the supervisor has exited, relaunch the same matrix using:

```bash
rna-benchmarking/.venv/bin/python rna-benchmarking/rnet_training_20261003_v1/src/launch.py
```

This checks for an existing tmux session. Process locks also prevent duplicate workers or duplicate conditions.
Completed conditions are verified and preserved; unfinished conditions resume optimizer and RNG state.
Closing a tmux window or issuing `tmux kill-session` stops its processes, so disconnect the client normally.

## Saved progress and recovery

- `status.json`: supervisor state and current condition.
- `conditions/<condition>/progress.json`: current epoch, row, loss and heartbeat.
- `conditions/<condition>/training.log`: complete training output and exceptions.
- `conditions/<condition>/resume.pt`: atomic checkpoint every 1,000 updates, plus epoch boundaries.
- `conditions/<condition>/resume_previous.pt`: previous checkpoint if the latest file cannot load.
- `conditions/<condition>/best.pt`: best of three epochs by corrected structural dev macro-F1.
- `results_so_far.json` and `final_results.json`: completed condition results.
- `launch_gate.json`: actual tests of every condition, validation, saving and interrupted resume.

Checkpoints include LoRA, head, adapters, optimizer, row cursor, loss counters, and CPU/CUDA RNG state.
An interrupted process can repeat up to 999 updates since its last checkpoint without skipping RNAs.
The supervisor retries a failed condition twice in a fresh process, then records FAILED and stops.
No automatic failure handling changes precision, sequences, signals, thresholds or the approved matrix.

## Evaluation contract

Loss is BCE with positive weight 50, upper triangle separation >=4. Gradient clipping is 1.
AdamW uses LoRA LR 5e-5 and head/adapter LR 1e-4, betas .9/.999, eps 1e-8, weight decay .01.
DGRNA warms both groups over 500 steps; RiNALMo warms new LoRA over 500 steps while retaining historical constant head LR.
DGRNA backbone executes in BF16; RiNALMo retains FP32. Both frozen foundations remain in eval mode.
Long RiNALMo activations are recomputed during backpropagation to fit the 24 GB GPU.

Selection uses corrected `pairs_deployed`: nested DP at lengths <=600, otherwise greedy single-partner matching;
threshold .5 and minimum separation 4. Contact scores are reported separately from structure scores.
After dev selection, the six repeatedly inspected legacy diagnostic RNAs use sequence-predicted RNet 2A3.
Their results are descriptive and never choose encodings, checkpoints or thresholds.
RNet prior training exposure remains UNKNOWN; the matched split is not established as family/clan disjoint.

The rough preflight planning estimate is 61.5–123.1 hours for the matrix on this GPU.
Small smoke-test scores are execution checks and must not be reported as experiment results.
