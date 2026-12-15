# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json
import hazscan
W=Path('/workspace');out=W/'results/hazards';out.mkdir(exist_ok=True)
rs=json.loads((W/'generation/candidate/records.json').read_text())+json.loads((W/'generation/noring/records.json').read_text());cache={};records=[]
for r in rs:
 if r['case'] not in ('m1152-n32-k5120','m1792-n32-k5120') or not r.get('assemble_ok'):continue
 if r['sha256'] not in cache:cache[r['sha256']]=hazscan.scan(W/r['kernel'])
 q={k:r[k] for k in ('case','label','mode','sha256')};q['scan']=cache[r['sha256']];records.append(q)
 print(q['case'],q['label'],q['mode'],q['scan']['sites'],flush=True)
 (out/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
assert len(records)==98
print('SCANS_DONE',len(records),flush=True)
