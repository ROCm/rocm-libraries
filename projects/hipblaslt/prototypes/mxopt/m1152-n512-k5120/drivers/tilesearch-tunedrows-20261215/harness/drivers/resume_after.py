# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,shutil,subprocess as sp,sys,time
from gpu_common import Runner,R,DEADLINE
runner=Runner(int(sys.argv[1]));W=runner.W;old=int(sys.argv[2]);tags=sys.argv[3:]
while True:
 rows=sp.check_output(['ps','-eo','pid,pgid,args'],text=True).splitlines()[1:];ours=[r for r in rows if r.split()[1]==str(old)]
 if not ours:break
 assert time.time()<DEADLINE;time.sleep(5)
runner.idle()
for p in (W/'results').glob('*-screen-*.json'):
 if p.stem.rsplit('-',1)[-1].isdigit() and not p.with_suffix('.gate.json').exists():p.rename(p.with_name(p.stem+'-interrupted.json'))
(W/'specs/assigned-shapes.json').write_text(json.dumps(tags)+'\n')
for f in ['gpu_common.py','worker.py','full.py','count_calls.py','recover_missing.py']:shutil.copyfile(R/'workspace/drivers'/f,W/'drivers'/f)
sp.run([sys.executable,str(R/'workspace/drivers/launch_workers.py'),str(runner.g)],check=True)
print('RESUMED',runner.g,tags,flush=True)
