"""Identity and atomic reporting for the RNAstructure SHAPE training run."""
from pathlib import Path
import datetime
import hashlib
import json
import os

RUN = Path(__file__).resolve().parent
BENCH = RUN.parent
ROOT = BENCH.parent
OLD = BENCH / 'rnet_training_20261003_v1'
PRE = BENCH / 'rnet_preflight_20261002_v1'
RS = Path('/mnt/work_1/vemu9934/conda-envs/UltraFold')
PYTHON = BENCH / '.venv/bin/python'
SESSION = 'rna-rnastructure-shape-20261010-v1'


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def key(row):
    return hashlib.sha256(row['rna_id'].encode()).hexdigest()[:16]


def matrix_path(row):
    return RUN / 'bpp' / (key(row) + '.npy')
