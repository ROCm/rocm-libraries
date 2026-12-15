"""Run A0's noise extension and then TASK A, after the original status batch exits."""
from pathlib import Path
import sys,time,subprocess as sp,os,json
W=Path(__file__).resolve().parents[1];os.chdir(W);pid=int(sys.argv[1]);ticks=Path('/proc')/str(pid)
while ticks.exists():time.sleep(5)
assert 'BATCH_DONE 48' in (W/'results/status-batch.log').read_text(),'status batch needs repair before A'
for manifest,log in [('status','status-extension.log'),('chain','chain-batch.log')]:
 with (W/'results'/log).open('w') as f:
  p=sp.Popen([sys.executable,'patches/batch.py','specs/'+manifest+'-manifest.json'],stdout=f,stderr=sp.STDOUT)
  (W/'results/owned-continuation-child-pid.txt').write_text(str(p.pid)+'\n')
  assert p.wait()==0,(manifest,'batch failed; inspect retained log')
 if manifest=='status':
  with (W/'results/status-summary.log').open('w') as f:assert sp.run([sys.executable,'patches/summarize.py','--status-only'],stdout=f,stderr=sp.STDOUT).returncode==0,'status summary failed'
 (W/'results'/('complete-'+manifest+'.json')).write_text(json.dumps({'complete':True,'time':time.time(),'pid':p.pid})+'\n')
print('A_DONE',flush=True)
