# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Sequential host-side batches with full rotation, exact bytes, three paired orders, and activity gates."""
from pathlib import Path
import json,os,subprocess as sp,time,shutil,statistics as st,sys
W=Path(__file__).resolve().parents[1];os.chdir(W)
C='rkayaith-aiter-custom-hipblaslt-image-conv2048-develop-gpu3';B=Path('/sys/bus/pci/devices/0000:75:00.0');OWN=set()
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
 end=datetime.datetime.fromisoformat((W/'results/gpu3-grant-end.txt').read_text().strip())
 if datetime.datetime.now(datetime.timezone.utc) >= end:
  raise RuntimeError('GPU 4 authorization expired at '+end.isoformat())
 free=shutil.disk_usage('/').free
 if free<50*2**30:raise RuntimeError('PAUSED: root below 50 GiB: '+str(free))
def snapshot():
 d=json.loads(sp.check_output(['amd-smi','process','-g','3','--json']));OWN.update(int(x) for x in sp.check_output(['docker','top',C,'-eo','pid'],text=True).split()[1:]);p=[]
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
 cmd=['docker','exec']+sum((['-e',k+'='+str(v)] for k,v in env.items()),[])+[C,'bash','-c','source patches/env.sh; source patches/env_gpu3.sh; exec "$@"','batch',*args]
 with open(W/log,'w') as f:
  p=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT);(W/'results/gpu3-owned-batch-child-pid.txt').write_text(str(p.pid)+'\n');ss=[]
  while p.poll() is None:ss.append(snapshot());time.sleep(1)
 return p.returncode,ss
def record_matches(d,variants):
 return all(v['spec'] in d.get('argv',[]) and (v['spec'].split('=')[1].split(':')[1]=='prod' or not v.get('sha256') or d.get('variants',{}).get(v['label'],{}).get('source_sha256')==v['sha256']) for v in variants)
for r in rows:
 disk();sh=r['shape'];tag=r.get('id',sh);env=dict(ASMLAB_T=r['N'],ASMLAB_H1=r['K'],ASMLAB_H2=r['M'],RT_XROT=1,RT_SLOTS=r['slots'],RT_BUS='75',RT_REPEAT=20,RT_STRESS=300,HSA_COREDUMP_PATTERN="/venv/casefix-cores/gpucore.%p.gpu")
 cap='results/cap/hipbmm-'+sh
 wait_idle()
 # Captures remain in this container's task-owned /venv tmpfs, so all 48 fit above the root-disk floor.
 test=sp.run(['docker','exec',C,'test','-d',cap+'/caps']).returncode
 if test:
  ret,_=invoke(['bash','patches/capture.sh',cap,'hipbmm'],env,f'results/capture-{sh}.log')
  if ret:raise RuntimeError('capture failed '+sh)
 variants=[v for v in r['variants'] if not v.get('not_remeasured')]
 specs=sum((['--v',v['spec']] for v in variants),[])
 base=['python','patches/rt.py','check',cap,'--out'];required={v['label'] for v in variants}|{'flydsl'}
 for mode in ['full','tail','head','negative']:
  out=f'results/validation/{tag}-{mode}.json'
  if (W/out).exists() and json.loads((W/out).read_text()).get('validation_pass') and record_matches(json.loads((W/out).read_text()),variants):continue
  wait_idle();e=dict(env,RT_SLOTS=r['slots'] if mode=='full' else 4)
  if mode not in ['full','negative']:e['RT_GUARD']='X,SX,W,SW:0'
  if mode=='head':e['RT_GUARD_HEAD']=1
  ret,_=invoke(base+[out]+specs+(['--negative'] if mode=='negative' else []),e,f'results/validation/{tag}-{mode}.log')
  if ret:raise RuntimeError('validation failed '+tag+' '+mode+'; see retained log')
  d=json.loads((W/out).read_text());checks=d['check'];assert set(checks)==required,(required,checks)
  ok=all(not v['ok'] for v in checks.values()) if mode=='negative' else all(v['ok'] and v['deterministic'] and v.get('stress_mismatches')==0 for v in checks.values())
  if not ok:raise RuntimeError('validation checks failed '+tag+' '+mode)
  d['validation_pass']=True;tmp=W/(out+'.accepted.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(W/out)
 if os.environ.get('VALIDATE_ONLY')=='1':
  print('VALIDATED',tag,flush=True);continue
 variants=[v for v in variants if not v['label'].endswith('_off')]
 specs=sum((['--v',v['spec']] for v in variants),[])
 rest=next((v['spec'].split('=',1)[1] for v in reversed(variants) if v['label']!='prod'), 'plain:prod:0:0')
 args=specs+['--v','sacL='+rest,'--v','sacR='+rest];labels=[v['label'] for v in variants]+['flydsl'];long=r.get('sustained_required',False)
 for phase in range(2):
  med=[];power=[];spreads=[];norders=3
  for i in range(6):
   if i>=norders:break
   ls=labels if i<3 else list(reversed(labels));j=i%3;order=ls[j:]+ls[:j];order=sum((['sacL','prod','sacR'] if n=='prod' else [n] for n in order),[])
   out=f'results/{tag}-'+('long' if long else 'std')+f'-r{i+1}.json';gate=out.replace('.json','-gate.json');mode='ptime' if long else 'time';runner='patches/sustained_named.py' if long else 'patches/rt.py'
   if (W/out).exists() and (W/gate).exists() and json.loads((W/gate).read_text()).get('pass_'):
    d=json.loads((W/out).read_text())
    if d.get('slots')==r['slots'] and record_matches(d,variants):
     med.append(d['timing']['flydsl']['median_us']);power.append(d['telemetry']['power_w']['max']);spreads.append(abs(d['timing']['sacL']['median_us']-d['timing']['sacR']['median_us']));norders=6 if max(spreads)>1 else 3;continue
   for attempt in range(1,21):
    before=wait_idle();e=dict(env,RT_ORDER=','.join(order));ret,ss=invoke(['python',runner,mode,cap,'--out',out,'--num','30',*args],e,out.replace('.json',f'-attempt{attempt}.log'));time.sleep(3)
    after=wait_idle();ss=[before,*ss,after];foreign={};vmax=0
    for s in ss:
     for p in s['procs']:
      if not p['ours']:vmax=max(vmax,p['vram']);foreign.setdefault(p['pid'],[]).append(p['gfx_ns'])
    growth=max([max(v)-min(v) for v in foreign.values()] or [0]); own_max=max(sum(p['ours'] and p['vram']>0 for p in s['procs']) for s in ss);g=dict(returncode=ret,foreign_vram_max=vmax,foreign_gfx_ns_growth=growth,own_workload_pids_max=own_max,pass_=ret==0 and vmax==0 and growth==0 and own_max<=1)
    (W/(gate.replace('.json',f'-attempt{attempt}.jsonl'))).write_text(''.join(json.dumps(s)+'\n' for s in ss))
    if ret==0:
     d=json.loads((W/out).read_text());ft=d['timing']['flydsl']['median_us'];drift=abs(ft/st.median(med)-1) if med else 0;g['flydsl_drift']=drift;g['pass_'] &= drift<=.02 and set(d['timing'])==set(order) and all(v['ok'] and v['deterministic'] and v.get('stress_mismatches')==0 for v in d['check'].values())
    (W/gate).write_text(json.dumps(g,indent=2)+'\n')
    if g['pass_']:med.append(ft);power.append(d['telemetry']['power_w']['max']);spreads.append(abs(d['timing']['sacL']['median_us']-d['timing']['sacR']['median_us']));norders=6 if max(spreads)>1 else 3;print('PASS',tag,i+1,'sustained' if long else 'standard',flush=True);break
    if ret:raise RuntimeError('timing runner failed '+tag+' '+out)
    if (W/out).exists():(W/out).rename(W/out.replace('.json',f'-discard{attempt}.json'))
   else:raise RuntimeError('twenty gated attempts failed '+tag)
  if not long and max(power)>=1330:long=True;print('POWER_CAP_REPEAT',tag,flush=True);continue
  break
 with (W/'STATUS.md').open('a') as f:f.write('Measured '+tag+': '+str(norders)+' gated paired orders, full rotation, strict/determinism/stress/negative/head-tail validation; '+('3 s sustained.' if long else 'standard windows.')+'\n')
 print('SHAPE_DONE',tag,flush=True)
print('BATCH_DONE',len(rows),flush=True)
