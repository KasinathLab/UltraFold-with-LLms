"""Evaluate two fixed trained checkpoints; no optimizer or training operations."""
import argparse
import csv
import fcntl
import gc
from pathlib import Path
import sys
import time
import numpy as np
import common as C

sys.path.insert(0, str(C.TRAIN / 'src'))
import train as T
import torch


def import_existing():
    imported = 0
    for method, condition in C.MODELS.items():
        root = C.TRAIN / 'conditions' / condition
        summary = C.read(root / 'summary.json')
        assert C.sha(root / 'best.pt') == summary['best_checkpoint_sha256']
        old = C.read(root / f"epoch_{summary['best_epoch']}_dev.json")
        lookup = {r['rna_id']: r for r in old['records']}
        for row in C.read(C.OUT / 'panels/dev.json'):
            result = C.result_path('dev', 'rnet', method, row)
            if result.exists():
                continue
            saved = lookup[row['id']]
            assert saved['length'] == row['length']
            metrics = C.score(saved['pairs'], row)
            assert all(metrics[k] == saved['structure'][k] for k in metrics)
            C.finish('dev', 'rnet', method, row, {tuple(p) for p in saved['pairs']},
                     origin='verified_saved_best_epoch_dev',
                     source_path=str(root / f"epoch_{summary['best_epoch']}_dev.json"),
                     checkpoint_sha256=summary['best_checkpoint_sha256'])
            imported += 1
        short = C.read(C.SHORT / 'all_per_rna.json')
        long = C.read(C.LONG / 'all_per_rna.json')
        lookup = {r['rna_id']: r for r in short + long if r['condition'] == 'new_' + condition}
        for row in C.read(C.OUT / 'panels/weeks.json'):
            result = C.result_path('weeks', 'measured', method, row)
            if result.exists():
                continue
            saved = lookup[row['id']]
            assert saved['length'] == row['length']
            assert {tuple(p) for p in saved['gold_pairs']} == {tuple(p) for p in row['pairs'] if p[1] - p[0] >= 4}
            metrics = C.score(saved['structure_pairs'], row)
            assert all(metrics[k] == saved['structure'][k] for k in metrics)
            source = C.SHORT if row['length'] <= 1022 else C.LONG
            old_summary = C.read(source / 'predictions' / ('new_' + condition) / 'summary.json')
            assert old_summary['checkpoint_sha256'] == C.sha(root / 'best.pt')
            C.finish('weeks', 'measured', method, row, {tuple(p) for p in saved['structure_pairs']},
                     origin='verified_saved_measured_shape', source_path=str(source / 'all_per_rna.json'),
                     checkpoint_sha256=summary['best_checkpoint_sha256'])
            imported += 1
    return imported


def signal(row, mode, encoding):
    if mode == 'sequence':
        raw = np.zeros(row['length'], dtype=np.float32)
        valid = np.zeros(row['length'], dtype=np.uint8)
    elif mode == 'rnet':
        raw = np.load(row['rnet_path'])[:, 0]
        valid = np.load(row['rnet_validity_path'])
    else:
        raw = np.asarray([0. if x is None else x for x in row['reactivity']], dtype=np.float32)
        valid = np.asarray(row['validity'], dtype=np.uint8)
    return T.P.encode_signal(raw, valid, encoding)


def windows(length):
    starts = list(range(0, length - 1000 + 1, 512))
    if starts[-1] != length - 1000:
        starts.append(length - 1000)
    return starts


def predict(pred, head, early, late, row, mode, encoding):
    sig, valid = signal(row, mode, encoding)
    bpp = np.load(row['bpp_path']).astype(np.float32)
    assert bpp.shape == (row['length'], row['length']) and np.isfinite(bpp).all()
    seq, length = row['sequence'], row['length']
    def forward(start, end):
        physics = torch.as_tensor(bpp[start:end, start:end].copy(), device='cuda')
        logits = pred.forward(seq[start:end], sig[start:end], valid[start:end], physics, head, early, late)
        assert logits.shape == (end - start, end - start) and torch.isfinite(logits).all()
        return torch.sigmoid(logits.float()).cpu().numpy()
    if length <= 1022:
        prob = forward(0, length)
        counts = None
    else:
        prob = np.zeros((length, length), dtype=np.float32)
        counts = np.zeros((length, length), dtype=np.uint8)
        for start in windows(length):
            end = start + 1000
            prob[start:end, start:end] += forward(start, end)
            counts[start:end, start:end] += 1
        covered = counts > 0
        assert np.diag(covered).all()
        prob[covered] /= counts[covered]
        assert not prob[~covered].any()
    pairs = T.D.pairs_deployed(prob, .5, dp_maxlen=600, min_sep=4)
    if counts is not None:
        assert all(counts[i, j] > 0 for i, j in pairs)
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    lock = (C.OUT / 'learned_worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    C.verify_sources()
    T.verify_lock()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(20260912)
    imported = import_existing()
    print('IMPORTED VERIFIED SCORES', imported, flush=True)
    jobs = C.expected_jobs(['DGRNA', 'RiNALMo'])
    if args.pilot:
        selected = {}
        for panel, mode, method, row in jobs:
            key = panel, mode, method, C.tier(row['length'])
            selected.setdefault(key, (panel, mode, method, row))
        jobs = list(selected.values())
    completed = 0
    start = time.monotonic()
    for method, condition in C.MODELS.items():
        required = [job for job in jobs if job[2] == method and not C.result_path(*job).exists()]
        if not required:
            continue
        root = C.TRAIN / 'conditions' / condition
        checkpoint_sha = C.sha(root / 'best.pt')
        encoding = 'binary' if method == 'DGRNA' else 'continuous'
        pred = T.P.Predictor(method, True)
        head, early, late = pred.build_heads(True, encoding)
        checkpoint = torch.load(root / 'best.pt', map_location='cpu', weights_only=False)
        params = dict(pred.backbone.named_parameters())
        assert set(checkpoint['lora_state_dict']) == {n for n in params if 'lora_' in n}
        with torch.no_grad():
            for name, tensor in checkpoint['lora_state_dict'].items():
                params[name].copy_(tensor)
        head.load_state_dict(checkpoint['head_state_dict'])
        early.load_state_dict(checkpoint['early_state_dict'])
        late.load_state_dict(checkpoint['late_state_dict'])
        del checkpoint
        for module in [pred.backbone, head, early, late]:
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        with torch.inference_mode():
            for panel, mode, _, row in required:
                t = time.monotonic()
                pairs = predict(pred, head, early, late, row, mode, encoding)
                C.finish(panel, mode, method, row, pairs, origin='fresh_fixed_checkpoint_inference',
                         checkpoint_sha256=checkpoint_sha, seconds=time.monotonic() - t,
                         regime='full_sequence' if row['length'] <= 1022 else 'common_1000nt_windows')
                completed += 1
                C.save(C.OUT / ('learned_pilot_progress.json' if args.pilot else 'learned_progress.json'),
                       dict(fresh_completed=completed, fresh_expected=sum(not C.result_path(*j).exists() for j in jobs) + completed,
                            method=method, panel=panel, input=mode, rna_id=row['id'],
                            elapsed_seconds=time.monotonic() - start, utc=C.utc()))
                if completed % 100 == 0 or args.pilot:
                    print('LEARNED', method, panel, mode, completed, 'elapsed', round(time.monotonic() - start, 1), flush=True)
        assert C.sha(root / 'best.pt') == checkpoint_sha
        if method == 'DGRNA':
            sys.modules['rnet_dgrna_loader']._CACHE.clear()
        del pred, head, early, late, params
        gc.collect()
        torch.cuda.empty_cache()
    C.save(C.OUT / ('learned_pilot.json' if args.pilot else 'learned_completion.json'),
           dict(status='PASS', fresh_completed=completed, verified_imports=imported,
                expected_jobs=len(jobs), elapsed_seconds=time.monotonic() - start, utc=C.utc()))


if __name__ == '__main__':
    main()
