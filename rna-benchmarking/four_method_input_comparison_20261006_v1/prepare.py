"""Lock authentic input panels and generate full-sequence RNet predictions for Weeks22."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import common as C

sys.path.insert(0, str(C.TRAIN / 'src'))
import train as T
import torch


def main():
    assert not (C.OUT / 'input_lock.json').exists(), 'Preserve prepared inputs'
    T.verify_lock()
    torch.set_num_threads(4)
    full, membership = T.R.dataset()
    cache = {r['rna_id']: r for r in T.read_rows(T.PRE / 'matched_rnet_cache/per_rna_manifest.tsv')}
    bpp = {r['rna_id']: r for r in T.read_rows(C.BENCH / 'professor unified dgrna rinalmo/dgrna/DGRNA_FULL_BPP_MANIFEST.tsv')}
    dev = []
    files = set()
    for split, rid in membership:
        if split != 'dev':
            continue
        seq = full[rid]['sequence']
        info = cache[rid]
        row = dict(id=rid, sequence=seq, sequence_sha256=hashlib.sha256(seq.encode()).hexdigest(),
                   length=len(seq), pairs=full[rid]['pairs'],
                   rnet_path=info['profile_path'], rnet_validity_path=info['validity_path'],
                   bpp_path=bpp[rid]['bpp_path'])
        assert row['sequence_sha256'] == info['sequence_sha256']
        for field in ['rnet_path', 'rnet_validity_path', 'bpp_path']:
            files.add(Path(row[field]))
        dev.append(row)
    assert len(dev) == 1756 and len({r['id'] for r in dev}) == 1756
    weeks = C.read(C.SHORT / 'panel_all22.json')
    assert len(weeks) == 22
    short_bpp = {r['rna_id']: r['bpp_path'] for r in C.read(C.SHORT / 'physics_manifest.json')}
    long_bpp = {r['rna_id']: r['path'] for r in C.read(C.LONG / 'physics_manifest.json')}
    folder = C.OUT / 'rnet_week_profiles'
    folder.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20260912)
    model, _ = T.R.load_model()
    for row in weeks:
        seq = row['sequence']
        assert not set(seq) - set('ACGU')
        print('RNET FULL SEQUENCE', row['id'], len(seq), flush=True)
        try:
            values = T.R.infer(model, [seq])[0]
            row['rnet_device'] = 'cuda'
        except torch.cuda.OutOfMemoryError:
            # Preserve full-sequence inference and FP32 instead of truncating RNA.
            model.to('cpu')
            torch.cuda.empty_cache()
            tokens = torch.tensor([[T.R.TOKENS[c] for c in seq]], dtype=torch.long)
            with torch.inference_mode():
                values = model(tokens, torch.ones_like(tokens)).float().numpy()[0]
            assert values.shape == (len(seq), 2) and np.isfinite(values).all()
            row['rnet_device'] = 'cpu_full_sequence_after_cuda_oom'
            model.to('cuda')
        profile = folder / (C.key(row) + '.npy')
        validity = folder / (C.key(row) + '.valid.npy')
        np.save(profile, values, allow_pickle=False)
        np.save(validity, np.ones(len(seq), dtype=np.uint8), allow_pickle=False)
        row['rnet_path'], row['rnet_validity_path'] = str(profile), str(validity)
        row['sequence_sha256'] = hashlib.sha256(seq.encode()).hexdigest()
        row['bpp_path'] = short_bpp.get(row['id'], long_bpp.get(row['id']))
        assert row['bpp_path']
        for field in ['rnet_path', 'rnet_validity_path', 'bpp_path']:
            files.add(Path(row[field]))
    del model
    torch.cuda.empty_cache()
    C.save(C.OUT / 'panels/dev.json', dev)
    C.save(C.OUT / 'panels/weeks.json', weeks)
    for panel, rows in [('dev', dev), ('weeks', weeks)]:
        for mode in C.INPUTS[panel]:
            for row in rows:
                if mode == 'sequence':
                    values = np.full(row['length'], -999., dtype=np.float64)
                elif mode == 'rnet':
                    raw = np.load(row['rnet_path'])[:, 0]
                    valid = np.load(row['rnet_validity_path']).astype(bool)
                    values = np.where(valid, raw, -999.)
                else:
                    valid = np.asarray(row['validity']).astype(bool)
                    values = np.asarray([0. if x is None else x for x in row['reactivity']])
                    values = np.where(valid, values, -999.)
                assert values.shape == (row['length'],) and np.isfinite(values).all()
                path = C.profile_path(panel, mode, row)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(''.join(f'{i+1}\t{float(value):.9g}\t0\t{base}\n'
                                        for i, (base, value) in enumerate(zip(row['sequence'], values))))
                files.add(path)
    snapshot = C.OUT / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for name in ['Ultrafold.py', 'RNAtools.py', 'drawArcRibbons_simple.py', 'PyCircleCompareSF.py']:
        original = C.REPO / 'src/ultrafold' / name
        target = snapshot / name
        shutil.copyfile(original, target)
        files.update([original, target])
    original = snapshot / 'Ultrafold.py'
    shutil.copyfile(original, snapshot / 'Ultrafold_full.py')
    text = original.read_text()
    marker = '    initialStructure.writeCT(initialStructureFileName)\n'
    assert text.count(marker) == 1
    original.write_text(text.replace(marker, marker + '\n    if os.environ.get("RNA_BENCHMARK_CORE_ONLY") == "1":\n        return\n', 1))
    files.add(snapshot / 'Ultrafold_full.py')
    for name in ['Fold', 'partition', 'ProbabilityPlot', 'dot2ct']:
        files.add(C.RS / 'bin' / name)
    files.update([C.EF / 'src/contrafold', C.EF / 'parameters/EternaFoldParams_PLUS_POTENTIALS.v1',
                  C.TRAIN / 'input_lock.json', C.TRAIN / 'approved_plan.json',
                  C.SHORT / 'panel_all22.json', C.LONG / 'protocol.json'])
    for model, condition in C.MODELS.items():
        files.add(C.TRAIN / 'conditions' / condition / 'best.pt')
        files.add(C.TRAIN / 'conditions' / condition / 'summary.json')
    files.update(C.OUT.glob('*.py'))
    files.update((C.OUT / 'panels').glob('*.json'))
    C.save(C.OUT / 'protocol.json', dict(
        status='INPUTS_PREPARED', evaluation_only=True, fixed_models=C.MODELS,
        panels={'dev': len(dev), 'weeks': len(weeks)}, inputs=C.INPUTS,
        tiers={'S': 'L<=300', 'M': '300<L<=600', 'L': '600<L<=1000', 'XL': 'L>1000'},
        tier_counts={p: dict(collections.Counter(C.tier(r['length']) for r in rows))
                     for p, rows in [('dev', dev), ('weeks', weeks)]},
        neural_no_shape='Same selected checkpoint, whole reactivity signal MISSING; physics remains ON.',
        neural_long='Same 1000-nt windows, stride512, final end anchor; ranks over full RNA; mean covered pair probabilities; full reference scoring.',
        rnet='Official pinned FP32 model, full original sequence, channel0 2A3; no measured or gold input.',
        baselines={'SuperFold': 'Project Python3 SuperFold assembly via RNAstructure engine; not the unmodified upstream Python2 executable.',
                   'UltraFold': 'Project native EternaFold assembly with PLUS_POTENTIALS parameters.'},
        native_preprocessing='RNAstructure uses native SHAPE pseudoenergy; EternaFold maps negative reactivities to missing. Original raw input profiles retained.',
        baseline_core_snapshot='Only an early return AFTER final consensus CT writing is added to skip plotting; partition, folding, and assembly functions unchanged.',
        baseline_parameters='Default CLI windows1200/100 partition,3000/300 fold; maxPairingDist600 RNAstructure, kappa1 EternaFold; no fitting.',
        scoring='Exact structure pairs, min separation4, per-RNA macroF1; learned decoder DP<=600 else greedy, tau.5.',
        interpretation='Internal dev and previously examined public Weeks transfer panel; one seed; prior structure/pretraining exposure and family overlap not excluded.',
        prepared_utc=C.utc()))
    files.add(C.OUT / 'protocol.json')
    C.save(C.OUT / 'input_lock.json', dict(files={str(p): C.sha(p) for p in sorted(files)},
                                           prepared_utc=C.utc()))
    print('INPUTS LOCKED', len(files), 'EXPECTED PREDICTIONS', len(C.expected_jobs()), flush=True)


if __name__ == '__main__':
    main()
