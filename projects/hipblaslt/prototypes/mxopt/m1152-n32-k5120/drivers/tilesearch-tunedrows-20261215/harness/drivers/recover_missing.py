# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import hashlib,json,subprocess as sp,sys,time
from gpu_common import Runner,DEADLINE,spec
runner=Runner(int(sys.argv[1]));W=runner.W
pid=json.loads((W/'results/worker-pid.json').read_text())['pid']
while Path(f'/proc/{pid}/cmdline').exists():
 cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
 if str(W/'drivers/worker.py').encode() not in cmd:break
 assert time.time()<DEADLINE,'worker still active at cutoff'
 time.sleep(30)
runner.idle()
for p in sorted((W/'specs').glob('*-finalists.json')):
 tag=p.name.removesuffix('-finalists.json')
 if not (W/'results'/f'{tag}-paired-summary.json').exists():
  print('RECOVER_FULL',tag,flush=True)
  rc=sp.run([sys.executable,str(W/'drivers/full.py'),str(runner.g),str(p)]).returncode
  if rc:print('RECOVERY_FAILED',tag,rc,flush=True)
 elif not (W/'results'/f'{tag}-calls.json').exists():
  rc=sp.run([sys.executable,str(W/'drivers/count_calls.py'),str(runner.g),str(p)]).returncode
  if rc:print('CALL_RECOVERY_FAILED',tag,rc,flush=True)
 # If the quick-screen leaders fail the full checks, try the next ranked distinct sources.
 for stage in range(1,5):
  summary=W/'results'/f'{tag}-paired-summary.json'
  if not summary.exists():break
  d=json.loads(summary.read_text());valid=[n for n in d['variants'] if n.startswith('c') and n!='current_tuned']
  if len(valid)>=3:break
  manifest=json.loads(p.read_text());r=manifest[0];seen={v.get('sha256') for v in r['variants']};scores=json.loads((W/'results'/f'{tag}-screen-summary.json').read_text())['scores'];jobs=json.loads((W/'specs'/f'{tag}-screen-jobs.json').read_text());extra=[]
  for job in sorted((j for j in jobs if j['label'] in scores),key=lambda j:scores[j['label']]):
   if job['sha256'] in seen:continue
   extra.append(job);seen.add(job['sha256'])
   if len(extra)==3:break
  if not extra:break
  print('NEXT_FINALISTS',tag,stage,[j['label'] for j in extra],flush=True)
  select=W/'results'/f'{tag}-selection.json';selection=json.loads(select.read_text());selection['selected']+=extra;select.write_text(json.dumps(selection,indent=2)+'\n')
  r['variants'] += [{k:j[k] for k in ['label','spec','sha256','config']} for j in extra]
  cfgfile=W/'specs'/f'{tag}-mode0-candidates.json';configs=json.loads(cfgfile.read_text())
  for j in extra:
   cfg=dict(j['config'],PostLoopStoreInNll=0);configs.append(dict(id=j['generation']['id']+'p0',shape=tag,M=r['M'],N=r['N'],K=r['K'],config=cfg,origin='next-finalist-mode0',config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()))
  cfgfile.write_text(json.dumps(configs,indent=2)+'\n')
  rc,_=runner.invoke(['python','drivers/generate.py',tag+'-mode0'],dict(TILESEARCH_SOURCE_ROOT='/sweep'),f'results/{tag}-mode0-next{stage}.log');assert rc==0
  for g in map(json.loads,(W/'results'/f'{tag}-mode0-generation.jsonl').read_text().splitlines()):
   j=next((j for j in extra if g['id']==j['generation']['id']+'p0'),None)
   if j and g.get('source'):
    g['config']=j['config'];r['variants'].append(dict(label=j['label']+'p0',spec=spec(g,j['label']+'p0',j['grid'],'/workspace/'+g['source']),sha256=g['source_sha256'],config=dict(j['config'],PostLoopStoreInNll=0),validation_only=True))
  p.write_text(json.dumps(manifest,indent=2)+'\n');rc,_=runner.invoke(['python','drivers/scan_finalists.py',str(p.relative_to(W))],{},f'results/{tag}-finalist-next{stage}-scan.log');assert rc==0
  for old in (W/'results').glob(f'{tag}-*-r*.json'):
   if '-prior' not in old.name:old.rename(old.with_name(old.stem+f'-prior{stage}'+old.suffix))
  summary.rename(summary.with_name(summary.stem+f'-prior{stage}.json'))
  rc=sp.run([sys.executable,str(W/'drivers/full.py'),str(runner.g),str(p)]).returncode
  if rc:print('NEXT_FINALISTS_FAILED',tag,stage,rc,flush=True);break
print('RECOVERY_DONE',runner.g,flush=True)
