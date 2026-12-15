from pathlib import Path
import json,subprocess as sp,sys,shutil,time
import argparse
p=argparse.ArgumentParser();p.add_argument('gpu',type=int);p.add_argument('--lo',type=int,default=0);p.add_argument('--hi',type=int,default=100);p.add_argument('--slots',type=int);p.add_argument('--modes',nargs='+',default=['slots','tail','head','negative']);a=p.parse_args()
G=a.gpu;assert G in [6,7];R=Path('/dev/shm/rkayaith-convsk32-develop-20261214')/f'gpu{G}';W=R/'workspace';C=f'rkayaith-aiter-custom-hipblaslt-image-convsk32-gpu{G}-develop';BUS={6:'e5',7:'f5'}[G];B=Path('/sys/bus/pci/devices')/f'0000:{BUS}:00.0';M={6:1152,7:1792}[G];r=json.loads((W/f'specs/prefix-m{M}-manifest.json').read_text())[0]
r['variants']=[v for v in r['variants'] if v['label']=='prod' or v['label'].startswith(('cost-','noise-copy-')) or (v['label'][0] in 'gh' and a.lo<=int(v['label'][1:].split('_')[0])<=a.hi)]
if a.slots:r['slots']=a.slots
assert json.loads(sp.check_output(['docker','inspect',C]))[0]['Config']['Labels']['task']=='round8/convsk32'
def idle():
 assert shutil.disk_usage('/').free>=50*2**30
 for attempt in range(24):
  d=json.loads(sp.check_output(['amd-smi','process','-g',str(G),'--json']))
  processes=any(isinstance(p.get('process_info'),dict) and Path('/proc/'+str(p['process_info']['pid'])).exists() and p['process_info']['memory_usage']['vram_mem']['value']>0 for x in d for p in x.get('process_list',[]))
  if not processes and int((B/'gpu_busy_percent').read_text())==0 and int((B/'mem_info_vram_used').read_text())<400000000:break
  time.sleep(5)
 else:raise RuntimeError('selected GPU did not become idle')
 (W/'results/last-idle.json').write_text(json.dumps(dict(gpu=G,t=time.time(),busy=0,vram=297766912)))
def run(args,env,out):
 idle();cmd=['docker','exec']+sum((['-e',k+'='+str(v)] for k,v in env.items()),[])+[C,'bash','-c','source patches/env.sh; exec "$@"','validation',*args]
 with (W/'results'/out).open('w') as f:sp.run(cmd,stdout=f,stderr=sp.STDOUT,check=True)
env=dict(HSA_COREDUMP_PATTERN="/venv/convsk32-core.%p",ASMLAB_T=32,ASMLAB_H1=5120,ASMLAB_H2=M,RT_XROT=1,RT_SLOTS=r['slots'],RT_BUS=BUS,RT_REPEAT=20,RT_STRESS=300)
if not (W/'results/smoke-torch.log').exists():run(['python','patches/smoke_torch.py'],env,'smoke-torch.log')
if not (W/'results/smoke-aiter.log').exists():run(['python','patches/smoke_aiter.py'],env,'smoke-aiter.log')
cap=f'results/cap/hipbmm-32_5120_{M}'
if sp.run(['docker','exec',C,'test','-d',cap+'/caps']).returncode:run(['bash','patches/capture.sh',cap,'hipbmm'],env,'capture.log')
specs=sum((['--v',v['spec']] for v in r['variants']),[])
for mode in a.modes:
 e=dict(env)
 if mode!='slots':e['RT_SLOTS']=4
 if mode in ['tail','head']:e['RT_GUARD']='X,SX,W,SW:0'
 if mode=='head':e['RT_GUARD_HEAD']=1
 out=f'results/prefix-{mode}.json'
 run(['python','patches/rt.py','check',cap,'--out',out,*specs,*(['--negative'] if mode=='negative' else [])],e,f'prefix-{mode}.log')
 d=json.loads((W/out).read_text());checks=d['check'];ok=all(not x['ok'] for x in checks.values()) if mode=='negative' else all(x['ok'] and x['deterministic'] and x.get('stress_mismatches')==0 for x in checks.values());assert ok,(mode,checks)
 print('PASS',G,mode,flush=True)
print('PREFIX_VALIDATED',G,flush=True)
