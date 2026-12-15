"""Run the authorized TASK A batch and summarize only after every shape succeeds."""
from pathlib import Path
import subprocess as sp,sys,json,time,os
W=Path(__file__).resolve().parents[1];os.chdir(W)
with (W/'results/chain-batch.log').open('w') as f:
 p=sp.Popen([sys.executable,'patches/batch.py','specs/chain-manifest.json'],stdout=f,stderr=sp.STDOUT)
 (W/'results/owned-chain-batch-pid.txt').write_text(str(p.pid)+'\n');rc=p.wait()
if rc:raise SystemExit(rc)
with (W/'results/chain-summary.log').open('w') as f:rc=sp.run([sys.executable,'patches/summarize.py'],stdout=f,stderr=sp.STDOUT).returncode
if rc:raise SystemExit(rc)
(W/'results/complete-chain.json').write_text(json.dumps(dict(complete=True,time=time.time(),batch_pid=p.pid))+'\n')
print('TASK_A_COMPLETE',flush=True)
