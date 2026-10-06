"""Prepare a reviewable matrix and measure DGRNA training steps; no full training."""
import gc
import json
from pathlib import Path
import time
import numpy as np
import torch
import rnet_common as R
import rnet_pipeline as P

torch.manual_seed(20260914)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
data, ids = R.dataset()
pred = P.Predictor('DGRNA', True)
head, early, late = pred.build_heads(True, 'continuous')
initial = R.BENCH / 'professor unified dgrna rinalmo/dgrna'
for mod, name in [(head, 'INIT_HEAD_PHYSICS_ON.pt'), (early, 'INIT_EARLY_ADAPTER.pt'),
                  (late, 'INIT_LATE_ADAPTER.pt')]:
    mod.load_state_dict(torch.load(initial / name, map_location='cpu', weights_only=True))
lora_initial = torch.load(initial / 'INIT_LORA.pt', map_location='cpu', weights_only=True)
assert all('lora_' in name for name in lora_initial)
current = dict(pred.backbone.named_parameters())
with torch.no_grad():
    for name, tensor in lora_initial.items():
        current[name].copy_(tensor)
groups = pred.trainable_groups(head, early, late)
params = [p for g in groups for p in g['params']]
optimizer = torch.optim.AdamW(groups, betas=(.9, .999), eps=1e-8, weight_decay=.01)
supported = [rid for _, rid in ids if not set(data[rid]['sequence']) - R.TOKENS.keys()]
tests = []
for length in [30, 120, 300, 600, 1014]:
    rid = min(supported, key=lambda rid: abs(len(data[rid]['sequence']) - length))
    seq = data[rid]['sequence']; L = len(seq)
    folder = R.ROOT / 'matched_rnet_cache/profiles'
    signal, valid = P.encode_signal(np.load(folder / f'{rid}.npy')[:, 0],
                                    np.load(folder / f'{rid}.valid.npy'), 'continuous')
    bpp = torch.from_numpy(np.load(R.BENCH / f'prompt fourteen/run_20260827_071151/full_run/bpp/{rid}_bpp.npy')).cuda().float()
    gold = torch.zeros(L, L, device='cuda')
    mask = torch.triu(torch.ones(L, L, device='cuda', dtype=torch.bool), diagonal=4)
    for i, j in data[rid]['pairs']:
        if j-i >= 4:
            gold[i, j] = 1
    timings = []
    torch.cuda.reset_peak_memory_stats()
    for repeat in range(3):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); start = time.perf_counter()
        logits = pred.forward(seq, signal, valid, bpp, head, early, late)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[mask], gold[mask], pos_weight=torch.tensor(50., device='cuda'))
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None for name, p in pred.backbone.named_parameters() if 'lora_' not in name)
        assert any(p.grad is not None and float(p.grad.norm()) > 0 for name, p in pred.backbone.named_parameters() if 'lora_' in name)
        assert early.conv2.weight.grad is not None and float(early.conv2.weight.grad.norm()) > 0
        assert late.fc2.weight.grad is not None and float(late.fc2.weight.grad.norm()) > 0
        assert torch.isfinite(torch.nn.utils.clip_grad_norm_(params, 1.))
        optimizer.step(); torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
        del logits, loss
    tests.append(dict(rna_id=rid, length=L, encoding='continuous', physics='ON',
                      step_seconds=float(np.median(timings[1:])), repeat_seconds=timings,
                      peak_vram_gb=torch.cuda.max_memory_allocated()/1024**3))
    print(json.dumps(tests[-1]), flush=True)
    del bpp, gold, mask
    gc.collect(); torch.cuda.empty_cache()
benchmark = dict(status='PASS', tests=tests, trainable_parameters=sum(p.numel() for p in params),
                 weights_usage='Pilot updates discarded; full training must start fresh.')
(R.ROOT / 'dgrna_preflight.json').write_text(json.dumps(benchmark, indent=2)+'\n')
rinalmo = json.loads((R.ROOT / 'lora_preflight.json').read_text())
train_lengths = np.array([len(data[rid]['sequence']) for split, rid in ids if split == 'train'])
estimates = {}
for family, measurements in [('DGRNA', tests), ('RiNALMo', rinalmo['tests'])]:
    lengths = [t['length'] for t in measurements]
    seconds = [t['step_seconds'] for t in measurements]
    hours = float(np.interp(train_lengths, lengths, seconds).sum()*3/3600)
    estimates[family] = dict(measured_interpolated_three_epoch_hours=hours,
                            planning_range_hours=[hours*1.5, hours*3],
                            caveat='Rough pilot extrapolation; includes a planning allowance for I/O, dev decoding and checkpoints. Not a measured full run.')
matrix = []
for family, lora in [('DGRNA', True), ('RiNALMo', True), ('RiNALMo', False)]:
    for encoding in ['none', 'binary', 'continuous']:
        for physics in [True, False]:
            matrix.append(dict(family=family, lora=lora, encoding=encoding, physics=physics,
                               epochs=3, seeds=1, fresh_initialization=True))
total_low = 6*estimates['DGRNA']['planning_range_hours'][0] + 12*estimates['RiNALMo']['planning_range_hours'][0]
total_high = 6*estimates['DGRNA']['planning_range_hours'][1] + 12*estimates['RiNALMo']['planning_range_hours'][1]
plan = dict(status='PROPOSED_NOT_LAUNCHED', matrix=matrix, new_runs=18,
            comparison='Fresh no-reactivity controls and frozen RiNALMo controls isolate reactivity and LoRA gains.',
            output_channel='Raw RNet 2A3/SHAPE column 0; not experimentally measured',
            signal_policy={'continuous': 'Raw finite predictions, no clipping or normalization',
                           'binary': 'Within-RNA average rank; percentile >= 0.5 HIGH; explicit validity mask',
                           'unsupported': '234 complete profiles MISSING; retain all 35,112 RNAs'},
            rinalmo_lora=dict(targets='All 33 layers query/value; 66 sites', rank=32, alpha=32,
                              dropout=0, parameters=5406720, status='Candidate passed real-data preflight'),
            dgrna_lora=dict(rank=32, alpha=32, targets='Historical in_proj/out_proj/attn_layers/hidden_fc'),
            selection='Corrected structure decoder, full 1,756 dev macro-F1 after each epoch, tau=0.5, min_sep=4',
            initialization='Historical fresh INIT assets; zero LoRA B; never use trained checkpoints or pilot weights',
            optimizer={'name':'AdamW', 'lora_lr':5e-5, 'head_adapter_lr':1e-4,
                       'betas':[.9,.999], 'eps':1e-8, 'weight_decay':.01, 'clip':1},
            precision='DGRNA BF16 backbone, FP32 head; RiNALMo FP32; eval backbone; checkpoint long RiNALMo activations',
            runtime=estimates, total_planning_range_hours=[total_low,total_high],
            prior_rnet_training_exposure='UNKNOWN; no leakage-free claim',
            six_rna_panel='Legacy development diagnostic, not used for tuning or selection',
            approval_gate='Recovery handoff requires approval before full training; no production training is started by this script')
(R.ROOT / 'experiment_plan.json').write_text(json.dumps(plan, indent=2)+'\n')
report = f'''# RNet preflight and proposed runs

All 35,112 cached profiles verified; 34,878 official RNet predictions and 234 approved MISSING profiles.
RNet generation took 954 seconds. Conditioning uses predicted 2A3/SHAPE, column 0, not DMS or measured SHAPE.
RiNALMo LoRA passed actual-data gradients at lengths 30, 120, 300, 601 and 1014, including all 66 query/value sites.
Foundation parameters remained byte-identical. Zero-initialized LoRA and MISSING adapter bypass were exact.
Longest RiNALMo gradient step peaked at 14.02 GiB on the 24 GB GPU. DGRNA gradient/timing gates also passed.

## Proposed experiment matrix

| Backbone | LoRA | Encoding | Physics | New runs |
|---|---|---|---|---|
| DGRNA | ON | none, binary, continuous | ON and OFF | 6 |
| RiNALMo | ON | none, binary, continuous | ON and OFF | 6 |
| RiNALMo | OFF | none, binary, continuous | ON and OFF | 6 |

All 18 runs start fresh: one seed, three historical epochs and orders, identical matched split and frozen BPP bytes.
RiNALMo candidate: rank 32, alpha 32, zero dropout, query/value in every layer; 5,406,720 LoRA parameters.
Binary encoding preserves rank binarization; continuous retains raw floats without clipping.
Select only by full matched-dev structural macro-F1, corrected decoder, tau .5 and min separation 4.
Six repeatedly inspected RNAs remain a development diagnostic. RNet prior training exposure remains unknown.

## Estimated runtime

Pilot interpolation plus an allowance for I/O, dev decoding and checkpointing estimates **{total_low:.1f}–{total_high:.1f} hours** for all 18 runs serially.
This is an estimate, not an observed full experiment; frozen RiNALMo conditions may be faster.
See experiment_plan.json for exact candidate settings, measured timings and caveats.

## Training gate

Full training has not started. The pasted recovery handoff explicitly requires approval after preflight.
Pilot updates are discarded and cannot initialize any production run.
'''
(R.ROOT / 'PREFLIGHT_REPORT.md').write_text(report)
print('REVIEW PLAN READY', total_low, total_high, flush=True)
