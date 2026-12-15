# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import hashlib,json,statistics as st,sys,subprocess as sp
from gpu_common import Runner
runner=Runner(int(sys.argv[1]));W=runner.W
for r in json.loads(Path(sys.argv[2]).read_text()):
 tag=r['id'];M,N,K=(r[k] for k in ['M','N','K']);cap=runner.capture(M,N,K);variants=r['variants'];validation={};keep=[]
 for v in variants:
  good=True;checks={}
  for mode in ['full','tail','head','negative']:
   dest=f'results/validation/{tag}-{v["label"]}-{mode}.json';e=runner.env(M,N,K,r['slots'] if mode=='full' else 4,True)
   if mode in ['tail','head']:e['RT_GUARD']='X,SX,W,SW:0'
   if mode=='head':e['RT_GUARD_HEAD']=1
   args=['python','patches/rt.py','check',cap,'--out',dest,'--v',v['spec']]+(['--negative'] if mode=='negative' else [])
   cached=False
   if (W/dest).exists() and (W/dest).with_suffix('.gate.json').exists():
    old=json.loads((W/dest).read_text());oldv=old.get('variants',{}).get(v['label'],{});source=W/v['spec'].split(':')[1].removeprefix('/workspace/')
    cached=old.get('argv')==args[1:] and (v['label']=='prod' or oldv.get('source_sha256')==hashlib.sha256(source.read_bytes()).hexdigest())
   if cached:rc=0;gate=json.loads((W/dest).with_suffix('.gate.json').read_text())
   else:rc,gate=runner.invoke(args,e,dest.replace('.json','.log'))
   if rc==0 and gate['pass_']:
    d=json.loads((W/dest).read_text());c=d['check'];ok=all(not x['ok'] for x in c.values()) if mode=='negative' else all(x['ok'] and x['deterministic'] and x.get('stress_mismatches')==0 for x in c.values())
   else:ok=False
   checks[mode]=dict(pass_=ok,file=dest,rc=rc);good &= ok
   if not ok and mode != "full":break
  validation[v['label']]=checks
  if good:keep.append(v)
  print('VALIDATION',tag,v['label'],good,flush=True)
 (W/'results'/f'{tag}-validation-summary.json').write_text(json.dumps(validation,indent=2)+'\n')
 if any(not all(q['pass_'] for q in checks.values()) for label,checks in validation.items() if not label.startswith('noring-')):raise RuntimeError('a current chain row failed full validation')

 tuned=next((v for v in keep if v['label']=='base_p1'),None)
 if tuned is None:raise RuntimeError('chain base failed full validation')
 # Historical tuned medians stay fixed, but measure their exact kernels here so
 # base's delta against the preceding tuned row is paired within this run too.
 manifest=r
 for v in manifest['variants']:
  if v['label'].startswith(('old_tuned','old_xcc8')) and all(q['label']!=v['label'] for q in keep):
   keep.append(v)
 r['variants']=keep
 (W/'specs'/('run-'+tag+'.json')).write_text(json.dumps([r],indent=2)+'\n')
 specs=sum((['--v',v['spec']] for v in keep),[])+['--v','sacL='+tuned['spec'].split('=',1)[1],'--v','sacR='+tuned['spec'].split('=',1)[1]]
 labels=[v['label'] for v in keep]+['flydsl'];long=r.get('sustained_required',False);accepted=[];noise=[]
 for phase in range(2):
  accepted=[];noise=[];power=[];orders=3
  for i in range(6):
   if i>=orders:break
   rotated=labels[i%3:]+labels[:i%3];rotated=list(reversed(rotated)) if i>=3 else rotated
   order=sum((['sacL','prod','sacR'] if n=='prod' else [n] for n in rotated),[]);dest=f'results/{tag}-'+('long' if long else 'std')+f'-r{i+1}.json'
   for attempt in range(1,21):
    e=runner.env(M,N,K,r['slots'],True);e.update(RT_ORDER=','.join(order));args=['python','patches/rt.py','ptime' if long else 'time',cap,'--out',dest,'--num','30',*specs]
    rc,gate=runner.invoke(args,e,dest.replace('.json',f'-attempt{attempt}.log'))
    if rc:raise RuntimeError('paired timing failed '+dest)
    d=json.loads((W/dest).read_text());t=d['timing'];drift={n:abs(v['median_us']/st.median(q['timing'][n]['median_us'] for q in accepted)-1) if accepted else 0 for n,v in t.items()};ok=gate['pass_'] and set(t)==set(order) and max(drift.values())<=.02
    gate['all_kernel_drift']=drift;gate['pass_']=ok;(W/dest).with_suffix('.gate.json').write_text(json.dumps(gate,indent=2)+'\n')
    if ok:accepted.append(d);noise.append(abs(t['sacL']['median_us']-t['sacR']['median_us']));power.append(d['telemetry']['power_w']['max']);orders=6 if max(noise)>1 else 3;break
    (W/dest).rename(W/dest.replace('.json',f'-discard{attempt}.json'))
   else:raise RuntimeError('20 gated paired attempts failed')
  if not long and max(power)>=1330:long=True;continue
  break
 summary=dict(shape=[M,N,K],gpu=runner.g,screen_gpu=r.get('screen_gpu',runner.g),slots=r['slots'],mode='sustained' if long else 'standard',orders=len(accepted),max_power_w=max(power),duplicate_noise_us=max(noise),variants={},validation=validation)
 for v in keep:
  n=v['label'];base=[d['timing']['base_p1']['median_us'] for d in accepted];times=[d['timing'][n]['median_us'] for d in accepted];ds=[x-y for x,y in zip(times,base)]
  summary['variants'][n]=dict(median_us=st.median(times),per_order_us=times,paired_delta_base_us=st.median(ds),paired_delta_base_pct=100*st.median((x-y)/y for x,y in zip(times,base)),paired_delta_spread_us=max(ds)-min(ds),spec=v['spec'],sha256=v.get('sha256'),config=v.get('config'))
 for n in ['flydsl']:
  times=[d['timing'][n]['median_us'] for d in accepted];base=[d['timing']['base_p1']['median_us'] for d in accepted];ds=[x-y for x,y in zip(times,base)];summary['variants'][n]=dict(median_us=st.median(times),per_order_us=times,paired_delta_base_us=st.median(ds),paired_delta_base_pct=100*st.median((x-y)/y for x,y in zip(times,base)),paired_delta_spread_us=max(ds)-min(ds))
 (W/'results'/f'{tag}-paired-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 with (W/'STATUS.md').open('a') as f:f.write(f'\nCompleted {tag}: {len(accepted)} paired orders, {len(keep)} fully validated variants; {summary["mode"]} timer.\n')

 print('PAIRED_DONE',tag,flush=True)
