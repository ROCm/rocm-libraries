# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,subprocess as sp,sys,time
from gpu_common import Runner,R,DEADLINE
runner=Runner(int(sys.argv[1]));W=runner.W;tags=sys.argv[2:]
while 'INSTALL_DONE' not in (W/'results/install.log').read_text():
 assert time.time()<DEADLINE;time.sleep(5)
runner.idle()
if runner.g==5:
 p=W/'specs/4096_32_1280-finalists.json';rc=sp.run([sys.executable,str(W/'drivers/full.py'),'5',str(p)]).returncode
 assert rc==0;print('FRESH_FULL_DONE',5,flush=True)
else:
 (W/'specs/assigned-shapes.json').write_text(json.dumps(tags)+'\n')
 with (W/'results/precompile.log').open('w') as f:rc=sp.run(['docker','exec',runner.C,'bash','-c','source patches/env.sh; exec python drivers/precompile.py "$@"','precompile',*tags],stdout=f,stderr=sp.STDOUT).returncode
 assert rc==0
 sp.run([sys.executable,str(R/'workspace/drivers/launch_workers.py'),str(runner.g)],check=True);print('READY_WORKER_STARTED',runner.g,tags,flush=True)
