# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,shutil,subprocess as sp,sys,time
from gpu_common import Runner,R,DEADLINE
runner=Runner(6);W=runner.W;tag='1152_2048_5120';pid=json.loads((W/'results/worker-pid.json').read_text())['pid']
while Path(f'/proc/{pid}/cmdline').exists():
 if str(W/'drivers/worker.py').encode() not in Path(f'/proc/{pid}/cmdline').read_bytes():break
 assert time.time()<DEADLINE;time.sleep(5)
runner.idle()
p=W/'specs'/f'{tag}-finalists.json';manifest=json.loads(p.read_text());v=next(v for v in manifest[0]['variants'] if v['label']=='current_tuned');jobs=json.loads((W/'specs'/f'{tag}-screen-jobs.json').read_text());grid=int(v['spec'].split(':')[2]);match=next(j for j in jobs if j['sha256']==v['sha256'] and j['grid']==grid)
original=v['spec'];parts=match['spec'].split(':');parts[0]='current_tuned=plain';parts[1]=original.split(':')[1];v['spec']=':'.join(parts);assert v['spec'].split(':')[2:4]==original.split(':')[2:4]
record=dict(original_spec=original,normalized_spec=v['spec'],source_sha256=v['sha256'],matching_stock_seed=match['label'],reason='Accepted as-is launch depends on /workspace/legacy-cap, absent in the fresh runtime. The byte-identical stock seed at the same grid/mapping uses the existing metadata bridge on the fresh capture; source, config, workgroup size and grid are unchanged.')
(W/'results'/f'{tag}-launch-normalization.json').write_text(json.dumps(record,indent=2)+'\n');p.write_text(json.dumps(manifest,indent=2)+'\n')
for q in (W/'results/validation').glob(f'{tag}-current_tuned-*'):
 q.rename(q.with_name(q.stem+'-missing-legacy'+q.suffix))
old=W/'results'/f'{tag}-validation-summary.json'
if old.exists():old.rename(old.with_name(old.stem+'-missing-legacy.json'))
for f in ['gpu_common.py','full.py','count_calls.py']:shutil.copyfile(R/'workspace/drivers'/f,W/'drivers'/f)
rc=sp.run([sys.executable,str(W/'drivers/full.py'),'6',str(p)]).returncode;assert rc==0;print('LEGACY_NORMALIZATION_DONE',flush=True)
