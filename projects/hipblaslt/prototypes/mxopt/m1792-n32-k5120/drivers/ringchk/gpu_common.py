# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import collections,json,os,shutil,subprocess as sp,time,datetime
R=Path('/dev/shm/rkayaith-ringchk-20261215');DEADLINE=datetime.datetime(2026,12,16,3,40,tzinfo=datetime.timezone.utc).timestamp()
class Runner:
 def __init__(self,g):
  assert g in (5,6);self.deadline=(datetime.datetime(2026,12,15,19,54,30,tzinfo=datetime.timezone.utc).timestamp() if g==3 else DEADLINE);self.g=g;self.W=R/f'gpu{g}/workspace';self.rec=json.loads((self.W/'results/resource.json').read_text());self.C=self.rec['container'];self.B=Path('/sys/bus/pci/devices')/self.rec['bdf'];self.owned=set();os.chdir(self.W)
  d=json.loads(sp.check_output(['docker','inspect',self.C]))[0];assert d['Config']['Labels']['task']=='round8/ringchk';assert str(self.W) in [m['Source'] for m in d['Mounts']]
 def snapshot(self):
  self.owned.update(int(x) for x in sp.check_output(['docker','top',self.C,'-eo','pid'],text=True).split()[1:]);ps=[]
  for d in json.loads(sp.check_output(['amd-smi','process','-g',str(self.g),'--json'])):
   for x in d.get('process_list',[]):
    q=x.get('process_info')
    if isinstance(q,dict):ps.append(dict(pid=q['pid'],ours=q['pid'] in self.owned,vram=q['memory_usage']['vram_mem']['value'],gfx_ns=q['usage']['gfx']['value']))
  return dict(t=time.time(),busy=int((self.B/'gpu_busy_percent').read_text()),vram=int((self.B/'mem_info_vram_used').read_text()),procs=ps,root_free=shutil.disk_usage('/').free)
 def idle(self):
  while True:
   assert time.time()<self.deadline,'stop deadline reached';s=self.snapshot();assert s['root_free']>=50*2**30,'root space below 50GiB'
   if s['busy']==0 and s['vram']<400000000 and all(p['vram']==0 for p in s['procs'] if not p['ours']):return s
   time.sleep(5)
 def invoke(self,args,env,log):
  p=self.W/log;p.parent.mkdir(parents=True,exist_ok=True);ss=[self.idle()]
  cmd=['docker','exec']+sum((['-e',k+'='+str(v)] for k,v in env.items()),[])+[self.C,'bash','-c','source patches/env.sh; exec "$@"','tunedrows',*args]
  with p.open('w') as f:
   proc=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT)
   while proc.poll() is None:
    if time.time()>=self.deadline:
     sp.run(['docker','stop','-t','10',self.C],check=True);proc.wait();raise RuntimeError('deadline: own container stopped')
    ss.append(self.snapshot());time.sleep(.5)
  ss.append(self.idle());foreign=collections.defaultdict(list);vmax=0
  for s in ss:
   for q in s['procs']:
    if not q['ours']:vmax=max(vmax,q['vram']);foreign[q['pid']].append(q['gfx_ns'])
  growth=max([max(x)-min(x) for x in foreign.values()] or [0]);gate=dict(rc=proc.returncode,foreign_vram_max=vmax,foreign_gfx_growth=growth,pass_=proc.returncode==0 and vmax==0 and growth==0,samples=ss)
  p.with_suffix('.gate.json').write_text(json.dumps(gate,indent=2)+'\n');return proc.returncode,gate
 def env(self,M,N,K,slots,full=False):
  return dict(ASMLAB_T=N,ASMLAB_H1=K,ASMLAB_H2=M,RT_XROT=1,RT_SLOTS=slots,RT_BUS=self.rec['bdf'][5:7],RT_REPEAT=20 if full else 2,RT_STRESS=300 if full else 0,HSA_COREDUMP_PATTERN='/venv/cores/gpucore.%p.gpu')
 def capture(self,M,N,K):
  cap=f'results/cap/hipbmm-{N}_{K}_{M}'
  if not (R/f'gpu{self.g}/venv/captures'/f'hipbmm-{N}_{K}_{M}'/'caps').exists():
   rc,_=self.invoke(['bash','patches/capture.sh',cap,'hipbmm'],self.env(M,N,K,4),f'results/{M}_{N}_{K}-capture.log');assert rc==0,'capture failed'
  return cap

def spec(r,label=None,grid=None,source=None):
 s=r['resolved'];M,N,K=(r[k] for k in ['M','N','K']);a,b=s['MacroTile0'],s['MacroTile1'];tiles=((M+a-1)//a)*((N+b-1)//b);grid=tiles if grid is None else grid
 cfg=r.get('config',{});xcc=cfg.get('WorkGroupMappingXCC',1);wgm=cfg.get('WorkGroupMapping',1);word=0 if xcc==-1 else ((1<<30 if s['TileProcessingStrategy']=='StreamK' else 0)|(max(1,xcc)<<16)|wgm);block=s['NumThreads'];code='/sweep/'+r['source'] if source is None else source;label=r['id'] if label is None else label
 if s['TileProcessingStrategy']=='StreamK':extra=f'block={block},info0=0,sk={M}/{N}/{K}/{a}/{b}/{s["DepthU"]}/{int(bool(s["UniformSummationOrder"]))}/{grid}'
 else:extra=f'block={block},info0=1,nosk=1'
 return f'{label}=plain:{code}:{grid}:{word}:{extra}'
