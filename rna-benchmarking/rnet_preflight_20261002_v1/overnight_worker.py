"""Detached preflight supervisor; full training retains the handoff approval gate."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parent
STATUS = ROOT / 'overnight_status.json'

def status(state, **details):
    payload = dict(state=state, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   pid=os.getpid(), **details)
    temporary = STATUS.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(STATUS)
    print(json.dumps(payload), flush=True)

try:
    for script, result in [('verify_cache.py', 'matched_rnet_cache/verification.json'),
                           ('preflight_lora.py', 'lora_preflight.json'),
                           ('make_review_plan.py', 'dgrna_preflight.json')]:
        existing = ROOT / result
        if existing.exists():
            assert json.loads(existing.read_text())['status'] == 'PASS'
            print('Preserving completed gate: ' + result, flush=True)
            continue
        status('RUNNING', stage=script)
        subprocess.run([sys.executable, '-u', str(ROOT / script)], cwd=ROOT, check=True)
        assert json.loads(existing.read_text())['status'] == 'PASS'
    status('PREFLIGHT_PASSED_TRAINING_NOT_STARTED',
           reason='Recovery handoff explicitly requires approval before full training.',
           cache_verification=str(ROOT / 'matched_rnet_cache/verification.json'),
           lora_preflight=str(ROOT / 'lora_preflight.json'),
           user_decisions={'encodings': ['binary', 'continuous'], 'physics': ['ON', 'OFF'],
                           'seeds': 1, 'epochs': 3, 'ambiguous_RNAs': 'Keep; entire RNet profile MISSING'})
except BaseException as error:
    status('FAILED', error=repr(error), traceback=traceback.format_exc())
    raise
