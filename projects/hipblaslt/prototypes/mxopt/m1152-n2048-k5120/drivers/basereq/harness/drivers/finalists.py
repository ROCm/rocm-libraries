# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,sys,subprocess
from gpu_common import Runner,R,spec
r=Runner(2);W=r.W;A=R/'workspace';d=json.loads((W/'results/screen-summary.json').read_text());scores=d['scores'];rank=sorted([j for j in d['jobs'] if j['label'] in scores],key=lambda j:scores[j['label']]);keep=[];seen=set()
for j in rank:
 if j['sha256'] in seen:continue
 seen.add(j['sha256']);keep.append(j)
 if len(keep)==3:break
shipped=next(j for j in rank if j['generation']['id']=='shipped1')
if shipped['sha256'] not in seen:keep.append(shipped)
variants=[dict(label='prod',spec='prod=plain:prod:0:0')];control=next(j for j in d['jobs'] if j['generation']['id']=='oldwinner' and j['grid']==198);variants.append(dict(label='current_tuned',spec='current_tuned='+control['spec'].split('=',1)[1],sha256=control['sha256'],config=control['config']))
g0={j['id']:j for j in map(json.loads,(A/'default-mode0-generation.jsonl').read_text().splitlines())}
for i,j in enumerate(keep):
 name='c'+str(i);variants.append(dict(label=name,spec=name+'='+j['spec'].split('=',1)[1],sha256=j['sha256'],config=j['config'],grid=j['grid'],screen_label=j['label']))
 m=g0[j['generation']['id']+'p0'];assert m.get('source'),('mode0 generation failed',j['label']);m['config']=j['config'];variants.append(dict(label=name+'p0',spec=spec(m,name+'p0',j['grid']),sha256=m['source_sha256'],config=dict(j['config'],PostLoopStoreInNll=0),validation_only=True,grid=j['grid']))
manifest=dict(id='basereq2048',M=1152,N=2048,K=5120,slots=63,variants=variants);path=W/'specs/finalists.json';path.write_text(json.dumps([manifest],indent=2));(W/'results/selected.json').write_text(json.dumps(keep,indent=2))
rc,_=r.invoke(['python','drivers/scan_finalists.py','specs/finalists.json'],{},'results/finalist-scan.log');assert rc==0
rc=subprocess.run([sys.executable,str(W/'drivers/full.py'),'2',str(path)]).returncode;assert rc==0
print('FINISHED_FULL',flush=True)
