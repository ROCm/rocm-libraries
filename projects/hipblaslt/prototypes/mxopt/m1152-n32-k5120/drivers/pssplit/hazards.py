# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,sys
import hazscan
W=Path('/workspace');out=W/'results/hazards';out.mkdir(exist_ok=True)
records=[]
for r in json.loads((W/'generation/candidate/records.json').read_text()):
 if r['case'] not in ['m1152-n32-k5120','m1792-n32-k5120']:continue
 p=W/r['kernel'];scan=hazscan.scan(p)
 q=dict(case=r['case'],label=r['label'],mode=r['mode'],sha256=r['sha256'],scan=scan)
 records.append(q);print(q['case'],q['label'],q['mode'],scan['sites'],flush=True)
(out/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
changed=[r for r in records if r['label'] in ['splitk-xcd-colocation','partial-store-scope']]
assert len(changed)==8
assert all(r['scan']['sites']==0 and r['scan']['pk_f32_invalid_opsel']==0 for r in changed)
(out/'new-rows.json').write_text(json.dumps(changed,indent=2)+'\n')
print('NEW_ROWS_HAZARD_PASS',len(changed),flush=True)
