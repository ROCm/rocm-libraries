# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,time,sys
from gpu_common import Runner
pid=int(sys.argv[2])
while Path(f'/proc/{pid}').exists():time.sleep(2)
runner=Runner(int(sys.argv[1]));W=runner.W
for r in json.loads((W/'specs/manifest.json').read_text()):
 if len(sys.argv)>3 and r['id']!=sys.argv[3]:continue
 tag=r['id'];final='copy_issue_order' if 'mt16' in tag else 'pipelined-polls' if 'n128' in tag else 'wide-output-store'
 vs=[v for v in r['variants'] if v['label'] in ['prod','old--'+final+'_p1','end--'+final+'_p1']];specs=sum((['--v',v['spec']] for v in vs),[]);M,N,K=[r[x] for x in ['M','N','K']];cap=runner.capture(M,N,K);dest='results/'+tag+'-node-audit.json'
 rc,gate=runner.invoke(['python','drivers/node_audit.py','once',cap,'--out',dest,*specs],runner.env(M,N,K,4),dest.replace('.json','.log'));print(tag,rc,flush=True);assert rc==0 and gate['pass_']
