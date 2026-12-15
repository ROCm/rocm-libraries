# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,re,sys
from gpu_common import Runner,R
runner=Runner(int(sys.argv[1]));W=runner.W;r=json.loads((W/sys.argv[2]).read_text())[0];M,N,K=(r[k] for k in ['M','N','K']);tag=r['id'];cap=runner.capture(M,N,K);fly=f'results/cap/flydsl-{N}_{K}_{M}'
hostcap=R/f'gpu{runner.g}/venv/captures'
if not (hostcap/Path(fly).name/'caps').exists():
 rc,_=runner.invoke(['bash','patches/capture.sh',fly,'flydsl'],runner.env(M,N,K,4),f'results/{tag}-fly-capture.log');assert rc==0
rows=[]
for backend,d in [('default',cap),('flydsl',fly)]:
 p=hostcap/Path(d).name;text=(p/'launches.log').read_text().split('# armed=1',1)[1].split('# armed=0',1)[0];kernels=[l for l in text.splitlines() if re.search(r'^\d+ (?:ext|module|launchKernel|launch|kernel)',l)];resets=[l for l in text.splitlines() if 'memset' in l];rows.append(dict(backend=backend,kernels_per_call=len(kernels),memsets_per_call=len(resets),trace=text))
rows.append(dict(backend='every generated/tuned assembly variant',kernels_per_call=1,memsets_per_call=0,evidence='lab.Variant.launch performs one hipModuleLaunchKernel/hipExtModuleLaunchKernel; per-call output/workspace allocations occur inside the callable.'))
(W/'results'/f'{tag}-calls.json').write_text(json.dumps(rows,indent=2)+'\n');print('CALL_COUNTS',rows[:2],flush=True)
