from pathlib import Path
import json,statistics as st,subprocess as sp,sys,time
G=int(sys.argv[1]);assert G in [6,7];M={6:1152,7:1792}[G];root=Path('/dev/shm/rkayaith-convsk32-develop-20261214');W=root/f'gpu{G}/workspace';tag=json.loads((W/f'specs/prefix-m{M}-manifest.json').read_text())[0]['id'];audit=[]
for attempt in range(12):
 sp.run([sys.executable,str(root/'control/batch.py'),str(G)],check=True)
 paths=[W/f'results/{tag}-std-r{i}.json' for i in [1,2,3]];ds=[json.loads(p.read_text()) for p in paths];bad={}
 for k in ds[0]['timing']:
  ts=[d['timing'][k]['median_us'] for d in ds];drift=max(ts)/min(ts)-1
  if drift>.02:bad[k]=dict(times_us=ts,drift=drift)
 if not bad:
  (W/'results/all-kernel-drift-audit.json').write_text(json.dumps(dict(pass_=True,attempts=attempt+1,rejected=audit,max_drift=max(max(d['timing'][k]['median_us'] for d in ds)/min(d['timing'][k]['median_us'] for d in ds)-1 for k in ds[0]['timing'])),indent=2)+'\n');print('ALL_KERNEL_DRIFT_PASS',G,flush=True);break
 scores=[sum(abs(v['times_us'][i]/st.median(v['times_us'])-1) for v in bad.values()) for i in range(3)];worst=max(range(3),key=lambda i:scores[i]);p=paths[worst];record=dict(attempt=attempt+1,rejected_order=worst+1,drift=bad);audit.append(record)
 rejected=list(range(3)) if (attempt+1)%4==0 else [worst]
 record['refreshed_orders']=[i+1 for i in rejected]
 serial=time.time_ns()
 for i in rejected:
  p=paths[i]
  if p.exists():p.rename(p.with_name(p.stem+f'-drift-reject{serial}.json'))
  gate=p.with_name(p.stem+'-gate.json')
  if gate.exists():gate.rename(gate.with_name(gate.stem+f'-drift-reject{serial}.json'))
 (W/'results/drift-rejections-current.json').write_text(json.dumps(audit,indent=2)+'\n')
 print('DRIFT_RETRY',G,[i+1 for i in rejected],list(bad),flush=True)
else:raise RuntimeError('2% inter-process timing drift persists after twelve retries')
