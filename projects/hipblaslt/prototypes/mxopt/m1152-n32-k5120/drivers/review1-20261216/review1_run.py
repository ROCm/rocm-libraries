# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,statistics as st,sys
from gpu_common import Runner
runner=Runner(int(sys.argv[1]));W=runner.W
rows=json.loads((W/'specs/manifest.json').read_text())
if len(sys.argv)>2:rows=[r for r in rows if r['id']==sys.argv[2]]
for r in rows:
 tag=r['id'];M,N,K=(r[k] for k in ['M','N','K']);cap=runner.capture(M,N,K);variants=r['variants'];specs=sum((['--v',v['spec']] for v in variants),[]);validation={}
 for mode in ['full','tail','head','negative']:
  dest=f'results/review1/validation/{tag}-{mode}.json';e=runner.env(M,N,K,r['slots'] if mode=='full' else 4,True)
  if mode in ['tail','head']:e['RT_GUARD']='X,SX,W,SW:0'
  if mode=='head':e['RT_GUARD_HEAD']=1
  args=['python','patches/rt.py','check',cap,'--out',dest,*specs]+(['--negative'] if mode=='negative' else [])
  rc,gate=runner.invoke(args,e,dest.replace('.json','.log'))
  assert rc==0 and gate['pass_'],(tag,mode,rc)
  d=json.loads((W/dest).read_text());c=d['check'];ok=all(not x['ok'] for x in c.values()) if mode=='negative' else all(x['ok'] and x['deterministic'] and x.get('stress_mismatches')==0 for x in c.values())
  validation[mode]=dict(pass_=ok,file=dest,checks={n:x['ok'] for n,x in c.items()});print('VALIDATED',tag,mode,ok,flush=True)
  if not ok:
   (W/'results/review1'/f'{tag}-validation-summary.json').write_text(json.dumps(validation,indent=2)+'\n');raise RuntimeError('validation failed '+tag+' '+mode)
 (W/'results/review1'/f'{tag}-validation-summary.json').write_text(json.dumps(validation,indent=2)+'\n')
 if __import__('os').environ.get('FMTALL_VALIDATE_ONLY')=='1':continue
 noisecheck=next(v for v in variants if v['label']=='old--base_p1');specs+=['--v','sacL='+noisecheck['spec'].split('=',1)[1],'--v','sacR='+noisecheck['spec'].split('=',1)[1]];labels=[v['label'] for v in variants]+['flydsl'];accepted=[];noise=[];long=False
 for phase in range(2):
  for cohort in range(1,6):
   accepted=[];noise=[];power=[];orders=3;files=[]
   try:
    for i in range(6):
     if i>=orders:break
     rotated=labels[(i%3)*len(labels)//3:]+labels[:(i%3)*len(labels)//3];rotated=list(reversed(rotated)) if i>=3 else rotated;order=sum((['sacL','prod','sacR'] if n=='prod' else [n] for n in rotated),[]);dest=f'results/review1/{tag}-'+('long' if long else 'std')+f'-c{cohort}-r{i+1}.json'
     for attempt in range(1,6):
      e=runner.env(M,N,K,r['slots'],False);e['RT_ORDER']=','.join(order);args=['python','patches/rt.py','ptime' if long else 'time',cap,'--out',dest,'--num','30',*specs]
      rc,gate=runner.invoke(args,e,dest.replace('.json',f'-attempt{attempt}.log'));assert rc==0,(dest,rc)
      d=json.loads((W/dest).read_text());t=d['timing'];drift={n:abs(v['median_us']/st.median(q['timing'][n]['median_us'] for q in accepted)-1) if accepted else 0 for n,v in t.items()};ok=gate['pass_'] and set(t)==set(order) and max(drift.values())<=.02
      gate.update(all_kernel_drift=drift,pass_=ok);(W/dest).with_suffix('.gate.json').write_text(json.dumps(gate,indent=2)+'\n')
      if ok:accepted.append(d);files.append(dest);noise.append(abs(t['sacL']['median_us']-t['sacR']['median_us']));power.append(d['telemetry']['power_w']['max']);orders=6 if max(noise)>1 else 3;break
      (W/dest).rename(W/dest.replace('.json',f'-discard{attempt}.json'))
     else:raise RuntimeError('paired cohort drift gate failed')
   except RuntimeError:
    (W/'results/review1'/f'{tag}-cohort{cohort}-rejected.json').write_text(json.dumps(dict(files=files,reason='five consecutive complete-set drift gates failed'),indent=2)+'\n');continue
   break
  else:raise RuntimeError('five complete paired cohorts failed')
  if not long and max(power)>=1330:long=True;continue
  break
 summary=dict(shape=[M,N,K],gpu=runner.g,slots=r['slots'],mode='sustained' if long else 'standard',orders=len(accepted),accepted_files=files,cohort=cohort,max_power_w=max(power),duplicate_noise_us=max(noise),variants={},validation=validation)
 for n in [*labels,'sacL','sacR']:
  ts=[d['timing'][n]['median_us'] for d in accepted];summary['variants'][n]=dict(median_us=st.median(ts),per_order_us=ts)
 (W/'results/review1'/f'{tag}-paired-summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('PAIRED_DONE',tag,flush=True)
