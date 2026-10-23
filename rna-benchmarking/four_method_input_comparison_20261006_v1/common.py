"""Shared input identities, scoring, and atomic results for fixed-model evaluation."""
from pathlib import Path
import collections
import datetime
import hashlib
import json
import os

OUT = Path(__file__).resolve().parent
BENCH = OUT.parent
REPO = BENCH.parent
TRAIN = BENCH / 'rnet_training_20261003_v1'
SHORT = BENCH / 'weeks_measured_shape_comparison_20261004_v1'
LONG = BENCH / 'weeks_long_shape_comparison_20261004_v1'
RS = Path('/mnt/work_1/vemu9934/conda-envs/UltraFold')
EF = REPO / 'tools/physics/EternaFold'
PYTHON = BENCH / '.venv/bin/python'
MODELS = {
    'DGRNA': '03_DGRNA_loraON_binary_physicsON',
    'RiNALMo': '11_RiNALMo_loraON_continuous_physicsON',
}
INPUTS = {'dev': ['sequence', 'rnet'], 'weeks': ['sequence', 'rnet', 'measured']}
METHODS = ['DGRNA', 'RiNALMo', 'SuperFold', 'UltraFold']


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def read(path):
    return json.loads(Path(path).read_text())


def tier(length):
    return 'S' if length <= 300 else 'M' if length <= 600 else 'L' if length <= 1000 else 'XL'


def key(row):
    return hashlib.sha256(row['id'].encode()).hexdigest()[:16]


def result_path(panel, mode, method, row):
    return OUT / 'results' / panel / mode / method / (key(row) + '.json')


def score(predicted, row):
    predicted = {(int(i), int(j)) for i, j in predicted}
    length = row['length']
    assert all(0 <= i < j < length for i, j in predicted)
    endpoints = [n for pair in predicted for n in pair]
    assert len(endpoints) == len(set(endpoints)), 'More than one partner per nucleotide'
    predicted = {(i, j) for i, j in predicted if j - i >= 4}
    gold = {(i, j) for i, j in row['pairs'] if j - i >= 4}
    tp, fp, fn = len(predicted & gold), len(predicted - gold), len(gold - predicted)
    return dict(tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else float(not gold),
                recall=tp / (tp + fn) if tp + fn else 1.,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.)


def ct_pairs(path, row):
    lines = Path(path).read_text().splitlines()
    length = int(lines[0].split()[0])
    assert length == row['length'] and len(lines) >= length + 1
    partners = []
    for index, line in enumerate(lines[1:length + 1], 1):
        fields = line.split()
        assert len(fields) >= 6 and int(fields[0]) == index
        base = fields[1].upper().replace('T', 'U')
        original = row['sequence'][index - 1].upper().replace('T', 'U')
        assert base == original or original not in 'ACGU' and base in 'NX', (index, base, original)
        partner = int(fields[4])
        assert 0 <= partner <= length and partner != index
        partners.append(partner)
    for i, j in enumerate(partners, 1):
        if j:
            assert partners[j - 1] == i, 'Asymmetric CT pairing'
    return {(i - 1, j - 1) for i, j in enumerate(partners, 1) if j > i}


def finish(panel, mode, method, row, predicted, **details):
    result = dict(status='COMPLETE', panel=panel, input=mode, method=method,
                  rna_id=row['id'], length=row['length'], tier=tier(row['length']),
                  sequence_sha256=row['sequence_sha256'],
                  metrics=score(predicted, row), predicted_pairs=sorted(predicted),
                  completed_utc=utc(), **details)
    save(result_path(panel, mode, method, row), result)
    return result


def aggregate(records):
    n = len(records)
    if not n:
        return None
    sums = {k: sum(r['metrics'][k] for r in records) for k in ['tp', 'fp', 'fn']}
    return dict(n=n, macro_f1=sum(r['metrics']['f1'] for r in records) / n,
                macro_precision=sum(r['metrics']['precision'] for r in records) / n,
                macro_recall=sum(r['metrics']['recall'] for r in records) / n,
                micro_f1=2 * sums['tp'] / (2 * sums['tp'] + sums['fp'] + sums['fn'])
                if 2 * sums['tp'] + sums['fp'] + sums['fn'] else 1., **sums)


def expected_jobs(methods=METHODS):
    return [(panel, mode, method, row)
            for panel, modes in INPUTS.items()
            for mode in modes for method in methods
            for row in read(OUT / 'panels' / (panel + '.json'))]


def verify_sources():
    lock = read(OUT / 'input_lock.json')
    for name, digest in lock['files'].items():
        assert sha(name) == digest, 'Locked input changed: ' + name


def profile_path(panel, mode, row):
    return OUT / 'profiles' / panel / mode / (key(row) + '.map')


def baseline_environment():
    environment = dict(os.environ)
    environment.update(PATH=str(RS / 'bin') + ':' + str(EF / 'src') + ':' + environment['PATH'],
                       DATAPATH=str(RS / 'share/rnastructure/data_tables'),
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       NUMEXPR_NUM_THREADS='1', MPLBACKEND='Agg',
                       RNA_BENCHMARK_CORE_ONLY='1')
    return environment
