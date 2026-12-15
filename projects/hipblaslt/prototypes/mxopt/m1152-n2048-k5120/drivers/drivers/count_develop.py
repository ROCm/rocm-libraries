# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Sequential host-side batches with full rotation, exact bytes, three paired orders, and activity gates."""
from pathlib import Path
import json,os,subprocess as sp,time,shutil,statistics as st,sys
W=Path(__file__).resolve().parents[1];os.chdir(W)
C='rkayaith-aiter-custom-hipblaslt-image-conv2048-develop-gpu4';B=Path('/sys/bus/pci/devices/0000:85:00.0');OWN=set()
c=json.loads(sp.check_output(['docker','inspect',C]))[0];assert c['Config']['Labels']['task']=='round8/conv2048'
manifest_path=sys.argv[1] if len(sys.argv)>1 else 'specs/manifest.json'
if manifest_path.endswith('chain-manifest.json'):
 gate=W/'results/experiment-preparation-required.pid'
 if gate.exists():
  while (Path('/proc')/gate.read_text().strip()).exists():time.sleep(5)
  assert 'EXPERIMENTS_PREPARED' in (W/'results/prepare-experiments-final.log').read_text(),'quoted-experiment source preparation failed'
rows=json.loads((W/manifest_path).read_text())
(W/'results/idle').mkdir(parents=True,exist_ok=True);(W/'results/validation').mkdir(parents=True,exist_ok=True)
def disk():
 import datetime
 end=datetime.datetime.fromisoformat((W/'results/gpu-grant-end.txt').read_text().strip())
 if datetime.datetime.now(datetime.timezone.utc) >= end:
  raise RuntimeError('GPU 4 authorization expired at '+end.isoformat())
 free=shutil.disk_usage('/').free
 if free<50*2**30:raise RuntimeError('PAUSED: root below 50 GiB: '+str(free))
def snapshot():
 d=json.loads(sp.check_output(['amd-smi','process','-g','4','--json']));OWN.update(int(x) for x in sp.check_output(['docker','top',C,'-eo','pid'],text=True).split()[1:]);p=[]
 for g in d:
  for r in g.get('process_list',[]):
   q=r.get('process_info')
   if isinstance(q,dict):p.append(dict(pid=q['pid'],ours=q['pid'] in OWN,vram=q['memory_usage']['vram_mem']['value'],gfx_ns=q['usage']['gfx']['value']))
 return dict(t=time.time(),busy=int((B/'gpu_busy_percent').read_text()),vram=int((B/'mem_info_vram_used').read_text()),procs=p)
def idle(s):return s['busy']==0 and s['vram']<400000000 and all(q['vram']==0 for q in s['procs'] if not q['ours'])
def wait_idle():
 while True:
  disk();s=snapshot()
  if idle(s):return s
  time.sleep(5)
def invoke(args,env,log):
 cmd=['docker','exec']+sum((['-e',k+'='+str(v)] for k,v in env.items()),[])+[C,'bash','-c','source patches/env.sh; exec "$@"','batch',*args]
 with open(W/log,'w') as f:
  p=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT);(W/'results/owned-batch-child-pid.txt').write_text(str(p.pid)+'\n');ss=[]
  while p.poll() is None:ss.append(snapshot());time.sleep(1)
 return p.returncode,ss
def record_matches(d,variants):
 return all(v['spec'] in d.get('argv',[]) and (v['spec'].split('=')[1].split(':')[1]=='prod' or not v.get('sha256') or d.get('variants',{}).get(v['label'],{}).get('source_sha256')==v['sha256']) for v in variants)
r=rows[0]
env=dict(ASMLAB_T=r['N'],ASMLAB_H1=r['K'],ASMLAB_H2=r['M'],RT_XROT=1,RT_SLOTS=1,RT_BUS='85',RT_COUNT_GRAPHS=1)
variants=r['variants']
specs=sum((['--v',v['spec']] for v in variants),[])
before=wait_idle()
ret,ss=invoke(['python','patches/count_rt.py','once','results/cap/hipbmm-'+r['shape'],'--out',f'results/graph-counts-{r["id"]}.json',*specs],env,'results/graph-counts.log')
after=wait_idle();ss=[before,*ss,after]
foreign={};vmax=0
for s in ss:
 for p in s['procs']:
  if not p['ours']:vmax=max(vmax,p['vram']);foreign.setdefault(p['pid'],[]).append(p['gfx_ns'])
growth=max([max(v)-min(v) for v in foreign.values()] or [0]);own_max=max(sum(p['ours'] and p['vram']>0 for p in s['procs']) for s in ss)
g=dict(returncode=ret,foreign_vram_max=vmax,foreign_gfx_ns_growth=growth,own_workload_pids_max=own_max,pass_=ret==0 and vmax==0 and growth==0 and own_max<=1)
(W/f'results/graph-counts-{r["id"]}-gate.json').write_text(json.dumps(g,indent=2)+'\n')
assert g['pass_'],g
print('GRAPH_COUNTS_DONE',flush=True)
