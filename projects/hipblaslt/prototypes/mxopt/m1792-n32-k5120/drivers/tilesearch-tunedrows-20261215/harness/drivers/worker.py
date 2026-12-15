# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import collections,hashlib,json,math,statistics,sys,subprocess as sp
from gpu_common import Runner,R,spec
runner=Runner(int(sys.argv[1]));W=runner.W;A=R/'workspace'
assigned=json.loads((W/'specs/assigned-shapes.json').read_text()) if (W/'specs/assigned-shapes.json').exists() else None
comps=[r for r in json.loads((A/'specs/comparators.json').read_text()) if (r['shape'] in assigned if assigned is not None else r['gpu']==runner.g)]
assembly={r['sha256']:r for r in json.loads((A/'specs/assembly-known.json').read_text())}
for comp in comps:
 if (W/'results'/f'{comp["shape"]}-paired-summary.json').exists() and (W/'results'/f'{comp["shape"]}-calls.json').exists():
  print('SHAPE_ALREADY_DONE',comp['shape'],flush=True);continue
 M,N,K=(comp[k] for k in ['M','N','K']);tag=comp['shape'];slots=min(96,max(4,math.ceil(400*2**20/(M*K+N*K))));env=runner.env(M,N,K,slots);cap=runner.capture(M,N,K)
 gen=list(map(json.loads,(A/'results'/f'{tag}-generation.jsonl').read_text().splitlines()));cfgs={r['id']:r for r in json.loads((A/'specs'/f'{tag}-candidates.json').read_text())};unique={};aliases={};jobs=[]
 for r in gen:
  if not r.get('source') or assembly.get(r['source_sha256'],{}).get('rc',0)!=0:continue
  r['config']=cfgs[r['id']]['config'];s=r['resolved'];tiles=math.ceil(M/s['MacroTile0'])*math.ceil(N/s['MacroTile1']);grids=sorted({tiles,128,256}) if s['TileProcessingStrategy']=='StreamK' else [tiles]
  for grid in grids:
   key=(r['source_sha256'],grid);label=r['id']+f'g{grid}';aliases[label]=unique.setdefault(key,label)
   if unique[key]!=label:continue
   jobs.append(dict(label=label,spec=spec(r,label,grid),sha256=r['source_sha256'],generation=r,config=cfgs[r['id']]['config'],grid=grid))
 (W/'specs'/f'{tag}-screen-jobs.json').write_text(json.dumps(jobs,indent=2)+'\n');scores={};failures=[]
 def screen(group,dest):
  args=sum((['--v',r['spec']] for r in group),[]);p=W/dest
  if not p.exists():rc,gate=runner.invoke(['python','patches/rt.py','time',cap,'--quick','--out',dest,*args],dict(env,RT_PASSES=2),dest.replace('.json','.log'))
  else:rc=0;gate=json.loads(p.with_suffix('.gate.json').read_text())
  if rc==0 and gate['pass_'] and p.exists():
   d=json.loads(p.read_text());scores.update({l:v['median_us'] for l,v in d.get('timing',{}).items() if l!='flydsl'})
   for r in group:
    if r['label'] not in scores:failures.append(dict(label=r['label'],reason=d.get('check',{}).get(r['label'],'not timed'),file=dest))
   return True
  failures.append(dict(labels=[r['label'] for r in group],reason='process or GPU gate failure',file=dest,rc=rc));return False
 for i in range(0,len(jobs),16):
  group=jobs[i:i+16];dest=f'results/{tag}-screen-{i//16}.json'
  if not screen(group,dest):
   for j,r in enumerate(group):screen([r],f'results/{tag}-single-{i+j}.json')
  if i%160==0:
   with (W/'STATUS.md').open('a') as f:f.write(f'\nScreened {tag}: {min(i+16,len(jobs))}/{len(jobs)}, {len(scores)} successful timings.\n')
  (W/'results'/f'{tag}-screen-summary.json').write_text(json.dumps(dict(scores=scores,failures=failures,aliases=aliases,jobs=len(jobs)),indent=2)+'\n')
 print('SCREEN_DONE',tag,len(jobs),len(scores),flush=True)
 # Best three, preserving a distinct small-tile finalist when one is competitive.
 ranked=sorted([r for r in jobs if r['label'] in scores],key=lambda r:scores[r['label']]);selected=[];seen_sources=set()
 for r in ranked:
  if r['sha256'] in seen_sources:continue
  selected.append(r);seen_sources.add(r['sha256'])
  if len(selected)==3:break
 (W/'results'/f'{tag}-selection.json').write_text(json.dumps(dict(selected=selected,slots=slots),indent=2)+'\n')
 variants=[dict(label='prod',spec='prod=plain:prod:0:0')]
 for c in comp['variants']:
  config=c['config'];mi=config['MatrixInstruction'];resolved=dict(MacroTile0=16*mi[5]*mi[7],MacroTile1=16*mi[6]*mi[8],NumThreads=64*mi[7]*mi[8]*config.get('LocalSplitU',1),DepthU=config['DepthU'],TileProcessingStrategy=config['TileProcessingStrategy'],UniformSummationOrder=config.get('UniformSummationOrder',False))
  # Frozen tuned/base launch grid comes from the accepted timing argv, when available.
  grid=c.get('grid',math.ceil(M/resolved['MacroTile0'])*math.ceil(N/resolved['MacroTile1']))
  parts=c['accepted_argv'].split(':');parts[0]=c['label']+'=plain';parts[1]='/sweep/'+c['path'];variants.append(dict(label=c['label'],spec=':'.join(parts),sha256=c['sha256'],config=config))
 variants += [{k:r[k] for k in ['label','spec','sha256','config']} for r in selected]
 # Generate and include the other PLSIN mode for each selected configuration.
 subset=[]
 for r in selected:
  cfg=dict(r['config'],PostLoopStoreInNll=0);cid=r['generation']['id']+'p0';subset.append(dict(id=cid,shape=tag,M=M,N=N,K=K,config=cfg,origin='finalist-mode0',config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()))
 (W/'specs'/f'{tag}-mode0-candidates.json').write_text(json.dumps(subset,indent=2)+'\n')
 rc,_=runner.invoke(['python','drivers/generate.py',tag+'-mode0'],dict(TILESEARCH_SOURCE_ROOT='/sweep'),f'results/{tag}-mode0-generation.log');assert rc==0
 for r in map(json.loads,(W/'results'/f'{tag}-mode0-generation.jsonl').read_text().splitlines()):
  if r.get('source'):
   src='/workspace/'+r['source'];parent=next(x for x in selected if r['id']==x['generation']['id']+'p0');r['config']=parent['config'];variants.append(dict(label=parent['label']+'p0',spec=spec(r,parent['label']+'p0',parent['grid'],src),sha256=r['source_sha256'],config=dict(parent['config'],PostLoopStoreInNll=0),validation_only=True))
 manifest=dict(id=tag,shape=f'{N}_{K}_{M}',M=M,N=N,K=K,slots=slots,variants=variants,sustained_required= M==25600)
 (W/'specs'/f'{tag}-finalists.json').write_text(json.dumps([manifest],indent=2)+'\n')
 rc,_=runner.invoke(['python','drivers/scan_finalists.py',f'specs/{tag}-finalists.json'],{},f'results/{tag}-finalist-scan.log');assert rc==0
 rc=sp.run([sys.executable,str(W/'drivers/full.py'),str(runner.g),str(W/'specs'/f'{tag}-finalists.json')]).returncode
 if rc:print('FINAL_VALIDATION_FAILED',tag,rc,flush=True)
 else:print('SHAPE_DONE',tag,flush=True)
print('WORKER_DONE',runner.g,flush=True)
