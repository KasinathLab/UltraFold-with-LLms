"""Inspect the fresh baseline mismatch without changing historical artifacts."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import experiment as X

sys.path.insert(0, str(X.OLD))
import common as C
import learned as L
T, torch = L.T, L.torch
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(20260912)
method = 'DGRNA'
root = X.TRAIN / 'conditions' / X.MODELS[method]
pred = T.P.Predictor(method, True)
head, early, late = pred.build_heads(True, 'binary')
checkpoint = torch.load(root / 'best.pt', map_location='cpu', weights_only=False)
params = dict(pred.backbone.named_parameters())
with torch.no_grad():
    for name, tensor in checkpoint['lora_state_dict'].items():
        params[name].copy_(tensor)
for module, field in [(head, 'head_state_dict'), (early, 'early_state_dict'), (late, 'late_state_dict')]:
    module.load_state_dict(checkpoint[field])
for module in (pred.backbone, head, early, late):
    module.eval().requires_grad_(False)
dest = X.OUT / 'baseline_diagnosis'
dest.mkdir(exist_ok=True)
records = []
with torch.inference_mode():
    for row in X.panel():
        if row['id'] not in (*X.PILOT_IDS, 'Lysine_riboswitch_T_maritime'):
            continue
        prob, pairs = X.predict(torch, T, pred, head, early, late, row, np.load(row['bpp_path']))
        np.save(dest / (row['id'] + '.prob.npy'), prob, allow_pickle=False)
        old = X.read(X.OLD / 'results/weeks/measured' / method / (X.key(row) + '.json'))
        oldpairs = {tuple(p) for p in old['predicted_pairs']}
        previous = X.BENCH / ('weeks_long_shape_comparison_20261004_v1' if row['length'] > 1022
                             else 'weeks_measured_shape_comparison_20261004_v1')
        oldprob = np.load(previous / 'predictions' / ('new_' + X.MODELS[method]) / (row['id'] + '.prob.npy'))
        reference_predict = L.predict(pred, head, early, late, row, 'measured', 'binary')
        repeat_prob, repeat_pairs = X.predict(torch, T, pred, head, early, late, row, np.load(row['bpp_path']))
        delta = prob - oldprob
        record = {'rna_id': row['id'], 'old_metrics': old['metrics'], 'fresh_metrics': C.score(pairs, row),
                  'previous_pair_list_reproduced': pairs == oldpairs,
                  'original_four_method_runner_matches_new_runner': reference_predict == pairs,
                  'fresh_repeat_probability_identical': bool(np.array_equal(prob, repeat_prob)),
                  'fresh_repeat_pairs_identical': repeat_pairs == pairs,
                  'maximum_probability_difference': float(np.abs(delta).max()),
                  'mean_absolute_probability_difference': float(np.abs(delta).mean()),
                  'changed_pairs': {'fresh_only': sorted(pairs - oldpairs), 'old_only': sorted(oldpairs - pairs)}}
        records.append(record)
        print(json.dumps(record), flush=True)
X.save(dest / 'diagnosis.json', records)
