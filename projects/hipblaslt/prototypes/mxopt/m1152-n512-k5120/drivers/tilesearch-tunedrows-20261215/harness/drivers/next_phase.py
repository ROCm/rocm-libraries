# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,shutil,subprocess as sp,sys,time
from gpu_common import Runner,R,DEADLINE
runner=Runner(int(sys.argv[1]));W=runner.W;pid=json.loads((W/'results/worker-pid.json').read_text())['pid']
while Path(f'/proc/{pid}/cmdline').exists():
 cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
 if str(W/'drivers/worker.py').encode() not in cmd:break
 assert time.time()<DEADLINE;time.sleep(30)
runner.idle()
(W/'specs/assigned-shapes.json').write_text(json.dumps(sys.argv[2:])+'\n')
for f in ['gpu_common.py','worker.py','full.py','count_calls.py','recover_missing.py']:shutil.copyfile(R/'workspace/drivers'/f,W/'drivers'/f)
sp.run([sys.executable,str(R/'workspace/drivers/launch_workers.py'),str(runner.g)],check=True)
print('PHASE_STARTED',runner.g,sys.argv[2:],flush=True)
