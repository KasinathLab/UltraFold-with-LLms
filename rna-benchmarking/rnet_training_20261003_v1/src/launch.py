"""Launch the approved matrix in tmux, or report the existing session."""
from pathlib import Path
import shlex
import subprocess
import sys
RUN=Path(__file__).resolve().parent.parent
session='rna-rnet-20261003-v1'
if subprocess.run(['tmux','has-session','-t',session],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
    print('Already running:',session);raise SystemExit(0)
command='exec '+shlex.join([sys.executable,'-u',str(RUN/'src/worker.py')])+' >> '+shlex.quote(str(RUN/'worker.log'))+' 2>&1'
subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(RUN),command],check=True)
print('Detached session:',session)
