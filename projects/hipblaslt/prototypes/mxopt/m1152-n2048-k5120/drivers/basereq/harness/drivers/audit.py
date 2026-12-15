# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,hashlib,subprocess
W=Path(__file__).resolve().parents[1];CO=W/'checkout';P=CO/'projects/hipblaslt/prototypes/mxopt'
rs=json.loads((W/'generation/accepted/records.json').read_text());records=[]
for r in rs:
 s=json.loads((P/r['case']/'results.json').read_text())['shapes'][0];rows=s.get('rows_by_plsin',{}).get(str(r['mode']),s['rows']);row=next(x for x in rows if x['label']==r['label']);url=row['kernel']
 if r['mode']==0:url=row.get('kernel_plsin0') or row.get('plsin0_kernel') or url.replace('plsin1','plsin0')
 expected=url.split('/{TAG}/')[1];h=hashlib.sha256((CO/expected).read_bytes()).hexdigest();changed=r['case']=='m1152-n2048-k5120' and r['label']=='tuned' and 'basereq-tuned-' in expected
 if not changed:assert h==r['sha256'],(r['case'],r['label'],r['mode'],h,r['sha256'])
 else:
  native=list(map(json.loads,(W/'results/native-generation.jsonl').read_text().splitlines()));assert any(x.get('source_sha256')==h and x['resolved']['PostLoopStoreInNll']==r['mode'] for x in native)
  subprocess.run(['/opt/rocm/llvm/bin/clang','-x','assembler','-target','amdgcn-amd-amdhsa','-mcpu=gfx950','-c',str(CO/expected),'-o',str(W/'results/selected-assemble.o')],check=True,capture_output=True)
 assert r['assemble_ok'];records.append(dict(case=r['case'],label=r['label'],mode=r['mode'],expected_kernel=expected,source_sha256=h,assemble_ok=True))
(W/'results/exact-row-identity.json').write_text(json.dumps(dict(rows=len(records),all_other_accepted_identical=True,changed_comparator_modes=sum(x["expected_kernel"].endswith(("basereq-tuned-plsin0.s","basereq-tuned-plsin1.s")) for x in records),records=records),indent=2)+'\n')
print('EXACT_ROW_IDENTITY',len(records))
changes=subprocess.check_output(['git','-C',str(CO),'diff','--name-only','mxopt-v20'],text=True).splitlines();assert all('/prototypes/mxopt/' in p for p in changes);assert not any(p.endswith('.s') for p in changes)
print('GENERATOR_AND_OTHER_ACCEPTED_KERNEL_TREES_UNCHANGED')
