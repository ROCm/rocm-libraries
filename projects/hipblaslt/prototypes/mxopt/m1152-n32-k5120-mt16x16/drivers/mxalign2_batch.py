# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,os,subprocess as sp,time,shutil,sys
w=Path(__file__).resolve().parents[1];os.chdir(w);c=os.environ['MXALIGN2_CONTAINER'];physical=3
record=json.loads(sp.check_output(['docker','inspect',c]))[0];assert record['Config']['Labels']['task']=='round8/mxalign2';assert any(m['Source']==str(w) and m['Destination']=='/workspace' for m in record['Mounts'])
bus=os.environ['MXALIGN2_BUS'];b=Path('/sys/bus/pci/devices')/('0000:'+bus+':00.0')
for name in ['validation','idle']:(w/'results'/name).mkdir(parents=True,exist_ok=True)
def snapshot():
 own={int(p) for p in sp.check_output(['docker','top',c,'-eo','pid'],text=True).split()[1:]};data=json.loads(sp.check_output(['amd-smi','process','-g',str(physical),'--json']));procs=[]
 for g in data:
  for r in g.get('process_list',[]):
   q=r.get('process_info')
   if isinstance(q,dict):procs.append(dict(pid=q['pid'],ours=q['pid'] in own,vram=q['memory_usage']['vram_mem']['value'],gfx_ns=q['usage']['gfx']['value']))
 return dict(t=time.time(),busy=int((b/'gpu_busy_percent').read_text()),vram=int((b/'mem_info_vram_used').read_text()),procs=procs)
def idle():
 while True:
  assert time.time()<1797378900,'reservation expired';assert shutil.disk_usage('/').free>=50*2**30
  s=snapshot()
  if s['busy']==0 and s['vram']<400000000 and all(p['vram']==0 for p in s['procs'] if not p['ours']):return s
  time.sleep(5)
def invoke(args,env,log):
 before=idle();cmd=['docker','exec']+sum((['-e',k+'='+str(v)] for k,v in env.items()),[])+[c,'bash','-c','source patches/env.sh; exec "$@"','mxalign2',*args]
 with (w/log).open('w') as f:
  p=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT);samples=[before]
  while p.poll() is None:samples.append(snapshot());time.sleep(1)
 samples.append(idle());foreign={};vmax=0
 for s in samples:
  for q in s['procs']:
   if not q['ours']:vmax=max(vmax,q['vram']);foreign.setdefault(q['pid'],[]).append(q['gfx_ns'])
 growth=max([max(v)-min(v) for v in foreign.values()] or [0]);gate=dict(returncode=p.returncode,physical_gpu=3,bus=bus,foreign_vram_max=vmax,foreign_gfx_ns_growth=growth,pass_=p.returncode==0 and vmax==0 and growth==0)
 (w/(log+'.gate.json')).write_text(json.dumps(gate,indent=2)+'\n');(w/(log+'.samples.json')).write_text(json.dumps(samples)+'\n');assert gate['pass_'],(log,gate)
 return gate
for s in json.loads((w/'specs/mt16.json').read_text()):
 tag=s['id'];cap='results/cap/hipbmm-'+s['shape'];env=dict(ASMLAB_T=s['N'],ASMLAB_H1=s['K'],ASMLAB_H2=s['M'],RT_XROT=1,RT_SLOTS=s['slots'],RT_BUS=bus,RT_REPEAT=20,RT_STRESS=300)
 if not (w/cap/'caps').exists():invoke(['bash','patches/capture.sh',cap,'hipbmm'],env,f'results/{tag}-capture.log')
 variants=s['variants'];vs=sum((['--v',v['spec']] for v in variants),[])
 for mode in ['full','head','tail','negative']:
  out=f'results/validation/{tag}-{mode}.json'
  if (w/out).exists() and json.loads((w/out).read_text()).get('validation_pass'):continue
  e=dict(env)
  if mode!='full':e['RT_SLOTS']=4
  if mode in ['head','tail']:e['RT_GUARD']='X,SX,W,SW:0'
  if mode=='head':e['RT_GUARD_HEAD']=1
  previous_gate=w/(out.replace('.json','.log')+'.gate.json')
  if not (w/out).exists() or not previous_gate.exists() or not json.loads(previous_gate.read_text())['pass_']:
   invoke(['python','patches/rt.py','check',cap,'--out',out,*vs,*(['--negative'] if mode=='negative' else [])],e,out.replace('.json','.log'))
  d=json.loads((w/out).read_text());assert set(d['check'])=={v['label'] for v in variants}|{'flydsl'}
  assert all(not x['ok'] for x in d['check'].values()) if mode=='negative' else all(x['ok'] and x['deterministic'] and x.get('stress_mismatches')==0 for x in d['check'].values()),(out,d['check'])
  d['validation_pass']=True;tmp=w/(out+'.accepted.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(w/out);print('VALIDATED',tag,mode,flush=True)
 labels=[v['label'] for v in variants]+['flydsl'];last=next(v['spec'].split('=',1)[1] for v in variants if v['label']=='d08_p1');args=vs+['--v','sacL='+last,'--v','sacR='+last]
 for i in range(3):
  out=f'results/{tag}-std-r{i+1}.json'
  if (w/out).exists() and (w/(out+'.gate.json')).exists():continue
  order=labels[i:]+labels[:i];order=sum((['sacL','prod','sacR'] if l=='prod' else [l] for l in order),[]);e=dict(env,RT_ORDER=','.join(order))
  gate=invoke(['python','patches/rt.py','time',cap,'--out',out,'--num','30',*args],e,out.replace('.json','.log'));d=json.loads((w/out).read_text());assert set(d['timing'])==set(order);assert all(x['ok'] and x['deterministic'] and x.get('stress_mismatches')==0 for x in d['check'].values());(w/(out+'.gate.json')).write_text(json.dumps(gate,indent=2)+'\n');print('TIMED',tag,i+1,flush=True)
 print('SHAPE_DONE',tag,flush=True)
print('BATCH_DONE',flush=True)
