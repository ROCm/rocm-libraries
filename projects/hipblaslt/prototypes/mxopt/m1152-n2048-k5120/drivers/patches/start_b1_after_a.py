"""Enforce TASK A completion and verification before starting the first large-N study."""
from pathlib import Path
import time,json,subprocess as sp,shutil,hashlib
W=Path(__file__).resolve().parents[1]
while not (W/'results/complete-chain.json').exists():time.sleep(5)
assert json.loads((W/'results/complete-chain.json').read_text())['complete']
sp.run(['python3',str(W/'patches/verify_delivery.py')],cwd=W,check=True)
# Freeze the TASK A replay harness before adding binary-source hashing for TASK B.
p=W/'patches/rt.py';dest=W/'specs/harness-history/rt-task-a.py';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
(W/'results/task-a-harness-final.json').write_text(json.dumps(dict(path=str(dest.relative_to(W)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),task_a_complete=True),indent=2)+'\n')
shutil.copy2(W/'patches/rt-b.py',p)
vs=[dict(label='prod',spec='prod=plain:prod:0:0',kind='TensileLite generated')]
for name in ['store-sc1','nt','sc1nt','alpha1','loadnt','loadsc1']:
 q=W/'kernels/largen1'/f'{name}.elf';audit=q.with_suffix('.json')
 if not q.exists() or not audit.exists():continue
 d=json.loads(audit.read_text());assert d['output_sha256']==hashlib.sha256(q.read_bytes()).hexdigest()
 vs.append(dict(label=name.replace('-','_'),spec=name.replace('-','_')+'=plain:/workspace/kernels/largen1/'+name+'.elf:0:0:asis=1',kind='hand-patched assembly',sha256=d['output_sha256'],goal=name))
assert len(vs)>=5
row=dict(id='largen1-screen',shape='16384_2048_5120',M=5120,N=16384,K=2048,slots=10,sustained_required=True,variants=vs)
(W/'specs/largen1-screen-manifest.json').write_text(json.dumps([row],indent=2)+'\n')
with (W/'results/largen1-screen-batch.log').open('w') as f:
 p=sp.Popen(['python3','patches/batch.py','specs/largen1-screen-manifest.json'],cwd=W,stdout=f,stderr=sp.STDOUT)
 (W/'results/owned-largen1-screen-pid.txt').write_text(str(p.pid)+'\n');rc=p.wait()
assert rc==0,rc
(W/'results/largen1-screen-complete.json').write_text(json.dumps(dict(complete=True,time=time.time()))+'\n')
print('B1_SCREEN_COMPLETE',flush=True)
