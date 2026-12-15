# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,subprocess,sys
from gpu_common import R
for g in (list(map(int,sys.argv[1:])) or [6,7]):
 W=R/f'gpu{g}/workspace';assert 'INSTALL_DONE' in (W/'results/install.log').read_text();record=json.loads((W/'results/resource.json').read_text());audit=json.loads(subprocess.check_output(['docker','inspect',record['container']]))[0];assert audit['Config']['Labels']['task']=='round8/tilesearch';assert str(W) in [m['Source'] for m in audit['Mounts']]
 with (W/'results/worker.log').open('a') as f:p=subprocess.Popen([sys.executable,str(W/'drivers/worker.py'),str(g)],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 (W/'results/worker-pid.json').write_text(json.dumps(dict(pid=p.pid,gpu=g),indent=2)+'\n');print('WORKER_STARTED',g,p.pid,flush=True)
