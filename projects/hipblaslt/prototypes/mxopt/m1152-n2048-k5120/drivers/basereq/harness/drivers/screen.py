# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,math,sys
from gpu_common import Runner,R,spec
runner=Runner(2);W=runner.W;A=R/'workspace';M,N,K=1152,2048,5120
cs={r['id']:r['config'] for r in json.loads((A/'specs/default-candidates.json').read_text())};gs=list(map(json.loads,(A/'default-generation.jsonl').read_text().splitlines()));jobs=[];seen=set()
for r in gs:
 if not r.get('source'):continue
 r['config']=cs[r['id']]
 for grid in [192,198,128,256]:
  if (r['source_sha256'],grid) in seen:continue
  seen.add((r['source_sha256'],grid));label=r['id']+'g'+str(grid);jobs.append(dict(label=label,spec=spec(r,label,grid),sha256=r['source_sha256'],config=r['config'],generation=r,grid=grid))
cap=runner.capture(M,N,K);scores={};fails=[]
for i in range(0,len(jobs),12):
 group=jobs[i:i+12];dest=f'results/default-screen-{i//12}.json';args=sum((['--v',r['spec']] for r in group),[])
 rc,gate=runner.invoke(['python','patches/rt.py','time',cap,'--quick','--num','3','--out',dest,*args],dict(runner.env(M,N,K,63),RT_PASSES=2),dest.replace('.json','.log'))
 if rc or not gate['pass_']:raise RuntimeError(dest)
 d=json.loads((W/dest).read_text());scores.update({k:v['median_us'] for k,v in d.get('timing',{}).items()});fails.extend([r['label'] for r in group if r['label'] not in d.get('timing',{})]);print('SCREEN',i,len(scores),flush=True)
 (W/'results/screen-summary.json').write_text(json.dumps(dict(scores=scores,jobs=jobs,failures=fails),indent=2))
print('SCREEN_COMPLETE',flush=True)
