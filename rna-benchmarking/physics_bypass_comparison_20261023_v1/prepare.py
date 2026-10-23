"""Verify original split/RNet identities, then lock the isolated experiment."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import common as C

sys.path.insert(0, str(C.RUN / 'src'))
import train as T


def original_lock():
    for path, expected in C.read(C.OLD / 'input_lock.json')['files'].items():
        assert C.sha(path) == expected, 'Original locked input changed: ' + path


def prepare():
    original_lock()
    data, ids = T.R.dataset()
    rows = T.read_rows(C.PRE / 'matched_rnet_cache/per_rna_manifest.tsv')
    assert [(r['split'], r['rna_id']) for r in rows] == ids
    assert sum(split == 'train' for split, _ in ids) == 33356
    assert sum(split == 'dev' for split, _ in ids) == 1756
    assert not ({rid for split, rid in ids if split == 'train'} & {rid for split, rid in ids if split == 'dev'})
    records = []
    missing = 0
    negative_native_values = 0
    encoded = 0
    for number, row in enumerate(rows, 1):
        seq = data[row['rna_id']]['sequence']
        length = len(seq)
        assert 4 < length <= 1022 and length == int(row['length'])
        assert __import__('hashlib').sha256(seq.encode()).hexdigest() == row['sequence_sha256']
        for key, digest in [('profile_path', 'profile_sha256'), ('validity_path', 'validity_sha256')]:
            assert C.sha(row[key]) == row[digest]
        raw = np.load(row['profile_path'])
        valid = np.load(row['validity_path'])
        assert raw.shape == (length, 2) and valid.shape == (length,)
        assert np.isfinite(raw[valid != 0]).all()
        assert np.all((valid == 0) | (valid == 1))
        ambiguous = set(seq) - set('ACGU')
        if ambiguous:
            assert not valid.any() and np.isnan(raw).all()
            missing += 1
        else:
            assert valid.all() and np.isfinite(raw).all()
        negative_native_values += int(np.count_nonzero((raw[:, 0] < 0) & (valid != 0)))
        native_seq = ''.join(base if base in 'ACGU' else 'N' for base in seq)
        changes = [{'position1': i, 'original': base, 'native': 'N'}
                   for i, base in enumerate(seq, 1) if base not in 'ACGUN']
        encoded += bool(changes)
        records.append(dict(row, sequence=seq, native_sequence=native_seq,
                            encoded_positions=changes, length=length))
        if number % 5000 == 0:
            print('RNET INPUTS VERIFIED', number, '/', len(rows), flush=True)
    assert missing == 234
    assert len({C.key(r) for r in records}) == 35112
    C.save(C.RUN / 'inputs/physics_input_records.json', records)
    smoke = C.read(C.OLD / 'inputs/smoke_ids.json')
    zero = next(rid for split, rid in ids if split == 'train' and not data[rid]['pairs']
                and not set(data[rid]['sequence']) - set('ACGU'))
    smoke['train'] = list(dict.fromkeys(smoke['train'] + [zero]))
    smoke['dev'] = list(dict.fromkeys(smoke['dev'] + [rid for split, rid in ids if split == 'dev'
                                                   and set(data[rid]['sequence']) - set('ACGU')]))
    smoke['purpose'] = 'Actual three-epoch training/resume gate only; production uses all original train/dev RNAs'
    C.save(C.RUN / 'inputs/smoke_ids.json', smoke)
    C.save(C.RUN / 'input_identity_verification.json', dict(status='PASS', train=33356, dev=1756,
        missing_profiles=missing, encoded_native_rnas=encoded, negative_native_values=negative_native_values,
        original_sequence_profiles_and_labels_preserved=True, original_lock_verified=True,
        physics_inputs_exclude_gold_pairs_and_structure=True, utc=C.utc()))
    print('PREPARED INPUT IDENTITIES', len(records), 'missing', missing, flush=True)


def freeze():
    original_lock()
    assert C.read(C.RUN / 'pilot_physics_verification.json')['status'] == 'PASS'
    # Physics outputs are separately hash-verified. The pilot manifest is fixed
    # here; full-cache identity is additionally bound into production checkpoints.
    files = dict(C.read(C.OLD / 'input_lock.json')['files'])
    added = list(C.RUN.glob('*.py')) + list((C.RUN / 'src').glob('*.py'))
    added += list((C.RUN / 'inputs').glob('*'))
    added += [C.RUN / 'approved_plan.json', C.RUN / 'input_identity_verification.json',
              C.RUN / 'pilot_physics_verification.json', C.RS / 'bin/partition', C.RS / 'bin/ProbabilityPlot']
    added += [p for p in (C.RS / 'share/rnastructure/data_tables').rglob('*') if p.is_file()]
    for row in T.read_rows(C.RUN / 'inputs/pilot_bpp_manifest.tsv'):
        added.append(Path(row['bpp_path']))
        added.append(Path(row['metadata_path']))
    # Bind measured evaluation priors, historical baseline results and frozen checkpoints.
    old_compare = C.BENCH / 'four_method_input_comparison_20261006_v1'
    added += [old_compare / 'panels/dev.json', old_compare / 'panels/weeks.json',
              old_compare / 'verification.json', C.RUN / 'README.md']
    for panel, mode in [('dev','rnet'),('weeks','measured')]:
        added += list((old_compare / 'results' / panel / mode / 'SuperFold').glob('*.json'))
    added += list((C.BENCH / 'shape_guided_physics_weeks22_20261009_v1/bpp/RNAstructure/shape_physics').glob('*'))
    for condition in ['03_DGRNA_loraON_binary_physicsON','11_RiNALMo_loraON_continuous_physicsON']:
        added += [C.OLD / 'conditions' / condition / 'best.pt', C.OLD / 'conditions' / condition / 'summary.json']
    for path in added:
        if path.is_file():
            files[str(path.resolve())] = C.sha(path)
    C.save(C.RUN / 'input_lock.json', dict(status='VERIFIED', files=files, cache_rows=35112,
        train_rnas=33356, dev_rnas=1756, source='Original frozen identities plus new native physics protocol',
        production_physics_identity='Full manifest SHA-256 bound into every checkpoint; all matrices independently checked before production',
        cuda=T.torch.version.cuda, torch=str(T.torch.__version__), utc=C.utc()))
    print('SOURCE AND PILOT PHYSICS LOCK READY', len(files), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    freeze() if args.freeze else prepare()
