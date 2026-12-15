# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,tarfile,subprocess as sp
R=Path('/dev/shm/rkayaith-pssplit-20261215');A=R/'workspace';W=R/'gpu5/workspace';C='rkayaith-aiter-custom-hipblaslt-image-pssplit-gpu5'
def generate(src,spec,run,off=False):
 with (W/'results'/('generate-'+run+'.log')).open('w') as f:
  sp.run(['docker','exec','-e','DEVPORT_SPEC_FILE=/sweep/'+spec,'-e','PSSPLIT_GENERATION_ROOT=/workspace',C,'/shared/generator-venv-develop/bin/python','/sweep/drivers/generate_accepted.py','/sweep/'+src,run,'off' if off else 'on'],stdout=f,stderr=sp.STDOUT,check=True)
 ref=json.loads((W/'generation/candidate/records.json').read_text());ref={(q['case'],q['label'],q['mode']):q for q in ref};rs=json.loads((W/'generation'/run/'records.json').read_text());assert all(q['assemble_ok'] and q['status']=='generates' for q in rs)
 if not off:assert all(q['sha256']==ref[(q['case'],q['label'],q['mode'])]['sha256'] for q in rs),run
 return rs
proof=[]
for opt in ['specialized-prologue','kernarg-preload-loads','splitk-xcd-colocation','partial-store-scope']:
 name='followup1-prefix-'+opt;dest=A/name;dest.mkdir(exist_ok=True)
 with tarfile.open(A/(name+'.tar.gz')) as f:f.extractall(dest)
 rs=generate(name,name+'.json',name);proof.append(dict(opt=opt,rows=len(rs),all_identical=True,records=[{k:q[k] for k in ['case','label','mode','sha256']} for q in rs]));print('PREFIX_PASS',opt,len(rs),flush=True)
(W/'results/prefix-identity.json').write_text(json.dumps(proof,indent=2)+'\n')
a=generate('baseline','followup1-migrated.json','followup1-baseline-off',True);b=generate('followup1-source','followup1-migrated.json','followup1-candidate-off',True);assert len(a)==len(b)==480
assert all(x['sha256']==y['sha256'] for x,y in zip(a,b));d=dict(pass_=True,rows=480,distinct_configs=len(set(q['config_sha256'] for q in b)),base_tag='mxopt-v18',records=[dict(case=x['case'],label=x['label'],mode=x['mode'],sha256=x['sha256'],baseline_sha256=y['sha256'],match=True) for x,y in zip(b,a)]);(W/'results/all-off-identity.json').write_text(json.dumps(d,indent=2)+'\n');print('ALL_OFF_PASS',len(b),d['distinct_configs'],flush=True)
