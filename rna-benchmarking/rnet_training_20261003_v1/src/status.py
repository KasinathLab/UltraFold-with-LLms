"""Read progress without joining the detached session."""
import json
import os
from pathlib import Path
RUN=Path(__file__).resolve().parent.parent
path=RUN/'status.json'
if not path.exists():
    print('Not launched');raise SystemExit(0)
state=json.loads(path.read_text());print(json.dumps(state,indent=2))
if state.get('condition'):
    progress=RUN/'conditions'/state['condition']/'progress.json'
    if progress.exists():
        row=json.loads(progress.read_text())
        print(f"\n{row['state']}: epoch {row['epoch']}/3, step {row['step']:,}/{row['epoch_steps']:,}, mean loss {row['loss_mean']:.5f}")
        print('Last update:',row['utc'],'| RNA:',row.get('current_rna'))
try:
    os.kill(state['pid'],0)
    print('Supervisor process: alive')
except ProcessLookupError:
    print('Supervisor process: exited; consult saved state')
