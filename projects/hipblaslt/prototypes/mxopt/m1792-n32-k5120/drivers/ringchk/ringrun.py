# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import copy,json,subprocess as sp,sys,time,shutil,hashlib
from gpu_common import R
G=int(sys.argv[1]);assert G in (5,6);M=1152 if G==5 else 1792
A=R/'workspace';W=R/f'gpu{G}/workspace'
while not (A/'results/cpu.log').exists() or 'CPU_DONE' not in (A/'results/cpu.log').read_text():
 if (A/'results/cpu.log').exists() and 'Traceback' in (A/'results/cpu.log').read_text():raise RuntimeError('CPU generation failed')
 time.sleep(5)
S=R/'gpu5/workspace'
if G==6:shutil.copytree(S/'generation',W/'generation',dirs_exist_ok=True)
for name in ['full.py','gpu_common.py','count_calls.py']:shutil.copyfile(A/'drivers'/name,W/'drivers'/name)
records=json.loads((W/'generation/candidate/records.json').read_text());lookup={(q['case'],q['label'],q['mode']):q for q in records}
no=json.loads((W/'generation/noring/records.json').read_text());nolook={(q['case'],q['label'],q['mode']):q for q in no if q['status']=='generates' and q.get('assemble_ok')}
m=next(q for q in json.loads((A/'specs/ring-manifests.json').read_text()) if q['M']==M);m=copy.deepcopy(m);vs=[]
for original in m['variants']:
 if original['label'].startswith('old_xcc8'):continue
 v=copy.deepcopy(original)
 if v['label']=='prod':vs.append(v);continue
 label=v.get('row_label');mode=v.get('mode')
 if v['label'].startswith('old_tuned'):label='tuned';mode=int(v['label'][-1])
 q=lookup[(m['id'],label,mode)];parts=v['spec'].split(':');parts[1]='/workspace/'+q['kernel'];v.update(spec=':'.join(parts),sha256=q['sha256']);vs.append(v)
 key=(m['id'],'noring-'+label,mode)
 if label!='lds-ring' and key in nolook:
  n=copy.deepcopy(v);q=nolook[key];n['label']='noring-'+v['label'];parts=n['spec'].split(':');parts[0]=n['label']+'='+parts[0].split('=',1)[1];parts[1]='/workspace/'+q['kernel'];n.update(spec=':'.join(parts),sha256=q['sha256']);n['config']['MxOpts']=[o for o in n['config'].get('MxOpts',[]) if o.split('.')[0]!='lds-ring'];vs.append(n)
m.update(variants=vs,gpu=G);(W/'specs').mkdir(exist_ok=True)
p=W/'specs'/('run-'+m['id']+'.json');p.write_text(json.dumps([m],indent=2)+'\n')
# full.py's tuned-control lookup reads this own task file dynamically; both cases coexist.
allman=json.loads((A/'specs/ring-manifests.json').read_text())
for j,old in enumerate(allman):
 if old['M']==M:allman[j]=m
(A/'specs/manifests.json').write_text(json.dumps(allman,indent=2)+'\n')
sp.run(['python3',str(W/'drivers/full.py'),str(G),str(p)],check=True)
sp.run(['python3',str(W/'drivers/count_calls.py'),str(G),'specs/run-'+m['id']+'.json'],check=True)
print('RINGRUN_DONE',M,flush=True)
