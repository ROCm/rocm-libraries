# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import copy,json,subprocess as sp,time,shutil
from gpu_common import Runner,R
install=R/'gpu5/workspace/results/install.log'
while not install.exists() or 'INSTALL_DONE' not in install.read_text():time.sleep(5)
runner=Runner(5);W=runner.W;A=R/'workspace';p=W/'generation/candidate/records.json'
while not p.exists() or len(json.loads(p.read_text()))!=480:time.sleep(5)
records=json.loads(p.read_text());assert all(q['status']=='generates' and q['assemble_ok'] for q in records)
lookup={(q['case'],q['label'],q['mode']):q for q in records};configs=json.loads((A/'followup1-migrated.json').read_text());cfg={(q['case'],q['label'],q['mode']):q['config'] for q in configs}
old=json.loads((A/'followup1-original-manifests.json').read_text());manifests=[]
for m in old:
 m=copy.deepcopy(m);vs=[]
 for original in m['variants']:
  v=copy.deepcopy(original)
  if v['label'].startswith('old_tuned') and not v['label'].startswith('old_tuned_v17'):continue
  if v.get('row_label')=='splitk-xcd-colocation':continue
  if v['label']=='prod':vs.append(v);continue
  label=v.get('row_label');mode=v.get('mode')
  if v['label'].startswith('old_tuned_v17'):
   label='tuned';mode=int(v['label'][-1])
  elif label=='padded-xcd-map':label='splitk-xcd-colocation';v['label']='splitk-xcd-colocation_p'+str(mode);v['row_label']=label
  q=lookup[(m['id'],label,mode)];c=cfg[(m['id'],label,mode)];parts=v['spec'].split(':');parts[0]=v['label']+'='+parts[0].split('=',1)[1];parts[1]='/workspace/'+q['kernel'];parts[3]=str((int(parts[3]) & ~(0x3fff<<16)) | c['WorkGroupMappingXCC']<<16);v.update(spec=':'.join(parts),sha256=q['sha256'],config=c);vs.append(v)
 start=False
 for ov in m['variants']:
  if ov.get('row_label')=='splitk-xcd-colocation':start=True
  if ov.get('row_label')=='padded-xcd-map':start=False
  if not start:continue
  v=copy.deepcopy(ov);v['label']='old_xcc8_'+v['label'];parts=v['spec'].split(':');parts[0]=v['label']+'='+parts[0].split('=',1)[1];src=R/'gpu3/workspace'/parts[1].removeprefix('/workspace/');dest=W/'generation/previous-xcc8'/src.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest);parts[1]='/workspace/'+str(dest.relative_to(W));v['spec']=':'.join(parts);vs.append(v)
 m.update(variants=vs,gpu=5);manifests.append(m)
# This owned shared-workspace file is read dynamically by full.py.
(A/'specs/manifests.json').write_text(json.dumps(manifests,indent=2)+'\n')
for m in manifests:
 p=W/'specs'/('run-'+m['id']+'.json');me=copy.deepcopy(m);me['variants']=[v for v in me['variants'] if not v['label'].startswith('old_xcc8')];p.write_text(json.dumps([me],indent=2)+'\n');sp.run(['python3',str(W/'drivers/full.py'),'5',str(p)],check=True)
for m in manifests:sp.run(['python3',str(W/'drivers/count_calls.py'),'5','specs/run-'+m['id']+'.json'],check=True)
print('FOLLOWUP_ALL_DONE',flush=True)
