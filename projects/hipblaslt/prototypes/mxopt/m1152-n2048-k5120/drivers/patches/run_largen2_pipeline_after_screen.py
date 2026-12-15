from pathlib import Path
import subprocess as sp,time,json,os
pid=1868661
while Path('/proc/'+str(pid)).exists():time.sleep(5)
assert 'BATCH_DONE' in Path('results/largen2-corrected-batch.log').read_text(), 'Screen failed; do not run pipeline batch'
p=sp.Popen(['python3','patches/batch.py','specs/largen2-pipeline-manifest.json'],stdout=open('results/largen2-pipeline-batch.log','w'),stderr=sp.STDOUT)
Path('results/owned-largen2-pipeline-batch-pid.txt').write_text(str(p.pid)+'\n')
assert p.wait()==0
print('PIPELINE_DONE',flush=True)
