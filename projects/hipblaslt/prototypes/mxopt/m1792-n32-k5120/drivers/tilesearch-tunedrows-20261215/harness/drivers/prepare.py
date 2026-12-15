# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Freeze mxopt-v14 seeds, exact comparison sources, and a bounded stock search."""
from pathlib import Path
import copy,hashlib,itertools,json,shutil
W=Path(__file__).resolve().parents[1];B=W/'checkout/projects/hipblaslt/prototypes/mxopt'
(W/'specs').mkdir(exist_ok=True);(W/'comparators').mkdir(exist_ok=True)
shapes=[(1152,32,5120),(1792,32,5120),(1152,128,5120),(1152,512,5120),(1152,2048,5120),(4096,32,1280),(4096,128,1280),(5120,32,2048),(8192,32,1280),(25600,32,6144)]
seeds=[];comparators=[]
def full_config(p,r):
 if 'config' in r:c=copy.deepcopy(r['config'])
 else:c=json.loads((p/'drivers/specs/config.json').read_text());c.update(r.get('params') or {})
 for k in list(c):
  if k.startswith('Mx'):c.pop(k)
 c['ISA']=[9,5,0];c['ActivationFuncCall']=False;c['ProblemType']['MXBlockFreeA']=1
 mi=c['MatrixInstruction']
 if len(mi)==4:
  wt=c.pop('MIWaveTile',[2,2]);wg=c.pop('MIWaveGroup',[1,1]);c['MatrixInstruction']=mi+[1,*wt,*wg]
 # Expanding a previously resolved config must not retain a derived WorkGroup or ThreadTile.
 for k in ['WorkGroup','ThreadTile','MIBlock','MatrixInstM','MatrixInstN','MatrixInstK','MatrixInstB','MatrixInstBM','MatrixInstBN','EnableMatrixInstruction']:
  c.pop(k,None)
 c['PostLoopStoreInNll']=1
 return c
for M,N,K in shapes:
 tag=f'{M}_{N}_{K}';cases=[p for p in sorted(B.glob('*/results.json')) if tuple(json.loads(p.read_text())['shapes'][0][k] for k in ['M','N','K'])==(M,N,K)];comps=[];ss=[]
 for f in cases:
  p=f.parent;s=json.loads(f.read_text())['shapes'][0]
  for i,r in enumerate(s['rows']):
   if r.get('mxopts') or (i and r.get('label')!='base'):continue
   c=full_config(p,r);label=('current_tuned' if i==0 else 'flymatching')+('_mt16' if p.name.endswith('mt16x16') else '')
   seed=dict(shape=tag,M=M,N=N,K=K,label=label,case=p.name,config=c,previous_us=r['median_us']);ss.append(seed);seeds.append(seed)
   url=r['kernel'];rel=url.split('/blob/{TAG}/',1)[1];src=W/'checkout'/rel
   assert hashlib.sha256(src.read_bytes()).hexdigest()==r['kernel_sha256']
   out=W/'comparators'/tag/(label+'.s');out.parent.mkdir(exist_ok=True);shutil.copyfile(src,out)
   comps.append(dict(label=label,path=str(out.relative_to(W)),sha256=r['kernel_sha256'],config=c,case=p.name))
 # Existing 'base' is the case study's FlyDSL-matching stock configuration. For
 # short-K cases with no base row, use the established MT32x32 seed; include
 # the shipped FlyDSL tile explicitly through the additional tile set below.
 comparators.append(dict(shape=tag,M=M,N=N,K=K,gpu=6 if shapes.index((M,N,K))<5 else 7,variants=comps))
 byhash={}
 def add(c,origin):
  h=hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest();byhash.setdefault(h,dict(id='c'+h[:16],shape=tag,M=M,N=N,K=K,config=c,origin=origin,config_sha256=h))
 for s in ss:add(s['config'],s['label'])
 # Preserve two seed families if they have different PLR, layout or memory hints.
 family={}
 for s in ss:
  c=copy.deepcopy(s['config'])
  for key in ['MatrixInstruction','DepthU','LocalSplitU','PrefetchGlobalRead','TileProcessingStrategy','GlobalSplitU','UniformSummationOrder','PostLoopStoreInNll']:c.pop(key,None)
  family.setdefault(json.dumps(c,sort_keys=True),s)
 tiles=[(16,16),(16,32),(32,16),(32,32),(16,64),(64,16),(32,64),(64,32)]
 if N>=128:tiles += [(64,64),(128,32),(128,64),(128,96)]
 for s in ss:
  mi=s['config']['MatrixInstruction'];tiles.append((16*mi[5]*mi[7],16*mi[6]*mi[8]))
 for mt0,mt1 in sorted(set(tiles)):
  for wg0,wg1 in [(1,1),(2,1),(1,2),(2,2),(4,1),(1,4)]:
   if mt0%(16*wg0) or mt1%(16*wg1):continue
   for seed in family.values():
    for du,lsu,pgr,mode in itertools.product([128,256,512,1024],[1,2,4],[1,2],['StreamK','None']):
     c=copy.deepcopy(seed['config']);c.update(MatrixInstruction=[16,16,128,1,1,mt0//(16*wg0),mt1//(16*wg1),wg0,wg1],DepthU=du,LocalSplitU=lsu,PrefetchGlobalRead=pgr,TileProcessingStrategy=mode,GlobalSplitU=0 if mode=='StreamK' else 1,UniformSummationOrder=False)
     add(c,'tile-grid:'+seed['label'])
 # Fixed seed geometry probes for split-U legality. Multi-buffer requires a
 # reducer; record CPU legality now, and do not time incomplete standalone calls.
 for seed in ss:
  for gsu in [2,4,8,16]:
   c=copy.deepcopy(seed['config']);c.update(TileProcessingStrategy='None',GlobalSplitU=gsu);add(c,'gsu-legality:'+seed['label'])
 (W/'specs'/f'{tag}-candidates.json').write_text(json.dumps(list(byhash.values()),indent=2)+'\n')
 print(tag,len(byhash),len(family),flush=True)
(W/'specs/seeds.json').write_text(json.dumps(seeds,indent=2)+'\n');(W/'specs/comparators.json').write_text(json.dumps(comparators,indent=2)+'\n')
