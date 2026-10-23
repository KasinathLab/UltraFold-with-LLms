"""Launch the gated six-run physics bypass experiment in detached tmux."""
import shlex
import subprocess
import common as C

if subprocess.run(['tmux', 'has-session', '-t', C.SESSION], stdout=subprocess.DEVNULL,
                  stderr=subprocess.DEVNULL).returncode == 0:
    print('Already running:', C.SESSION)
    raise SystemExit(0)
assert C.read(C.RUN/'input_lock.json')['status'] == 'VERIFIED'
command = 'exec ' + shlex.join([str(C.PYTHON), '-u', str(C.RUN/'pipeline.py')])
command += ' >> ' + shlex.quote(str(C.RUN/'pipeline.log')) + ' 2>&1'
subprocess.run(['tmux', 'new-session', '-d', '-s', C.SESSION, '-c', str(C.ROOT), command], check=True)
print('DETACHED PIPELINE', C.SESSION)
