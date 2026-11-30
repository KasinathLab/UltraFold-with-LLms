"""Verify the published metrics against the saved RiNALMo run artifacts."""
import argparse
import hashlib
import json
import math
from pathlib import Path


PUBLISHED = Path(__file__).with_name('rinalmo_results.json')
TIERS = ('S', 'M', 'L', 'XL')


def read(path):
    return json.loads(path.read_text())


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def mean(values):
    values = tuple(values)
    return math.fsum(values) / len(values)


def group_metrics(records):
    crossing = [record['crossing']['f1'] for record in records if record['has_pk']]
    return {
        'rnas': len(records),
        'macro_f1': mean(record['structure']['f1'] for record in records),
        'pk_crossing_macro_f1': mean(crossing) if crossing else None,
    }


def verify_equal(observed, expected):
    if isinstance(expected, dict):
        assert observed.keys() == expected.keys()
        for key, value in expected.items():
            verify_equal(observed[key], value)
    elif isinstance(expected, float):
        assert math.isclose(observed, expected, rel_tol=0, abs_tol=1e-12), (observed, expected)
    else:
        assert observed == expected, (observed, expected)


def verify(root):
    published = read(PUBLISHED)
    for route, expected in published['conditions'].items():
        directory = root / route
        summary = read(directory / 'summary.json')
        assert summary['status'] == 'COMPLETE'
        assert summary['train_rnas'] == published['splits']['train']['RNAs']
        assert summary['condition']['family'] == published['model']
        assert summary['condition']['route'] == route
        scores = [[epoch, read(directory / f'epoch_{epoch}_dev.json')['metrics']['selection_macro_f1']]
                  for epoch in range(4)]
        assert scores == expected['validation_selection_scores'] == summary['scores']
        selected = max(scores, key=lambda entry: entry[1])[0]
        assert selected == expected['best_epoch'] == summary['best_epoch']
        assert checksum(directory / 'best.pt') == expected['best_checkpoint_sha256']

        test = read(directory / 'held_out_test.json')
        rows = test['records']
        assert len({row['id'] for row in rows}) == len(rows) == published['splits']['test']['RNAs']
        with_pk = [row for row in rows if row['has_pk']]
        without_pk = [row for row in rows if not row['has_pk']]
        assert len(with_pk) == published['splits']['test']['pseudoknot_RNAs']
        metrics = group_metrics(rows)
        metrics.update(
            with_pk=group_metrics(with_pk),
            without_pk=group_metrics(without_pk),
            tiers={tier: group_metrics([row for row in rows if row['tier'] == tier]) for tier in TIERS},
        )
        metrics['selection_macro_f1'] = mean(
            (metrics['with_pk']['macro_f1'], metrics['without_pk']['macro_f1'])
        )
        verify_equal(metrics, expected['held_out_test'])
        verify_equal(metrics, test['metrics'])
        print(f'{route}: checkpoint and test metrics verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rinalmo_run_directory', type=Path)
    verify(parser.parse_args().rinalmo_run_directory)
