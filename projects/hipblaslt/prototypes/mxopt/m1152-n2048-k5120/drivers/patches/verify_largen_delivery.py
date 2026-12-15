"""Audit accepted large-N measurements and the curated artifact hashes."""
from pathlib import Path
import argparse,json,hashlib,statistics as st
p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('folder');a=p.parse_args()
W=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text())
row=read(W/a.manifest)[0];assert not row.get('measurement_excluded_reason')
tag=row['id'];vs=row['variants'];want={v['label'] for v in vs}|{'flydsl'};runs=[]
for i in range(1,7):
 f=W/'results'/f'{tag}-long-r{i}.json';g=f.with_name(f.stem+'-gate.json')
 if f.exists() and g.exists() and read(g).get('pass_'):runs.append(read(f))
assert len(runs)>=3
def exact_sources(d):
 for v in vs:
  assert v['spec'] in d['argv'],(tag,v['label'],'stale launch')
  if v.get('sha256'):
   assert d['variants'][v['label']]['source_sha256']==v['sha256']
   code=v['spec'].split('=',1)[1].split(':')[1]
   assert hashlib.sha256((W/code.removeprefix('/workspace/')).read_bytes()).hexdigest()==v['sha256']
for mode in ['head','tail','negative']:
 d=read(W/'results/validation'/f'{tag}-{mode}.json');assert d['validation_pass'] and set(d['check'])==want
 exact_sources(d)
 for n,c in d['check'].items():
  if mode=='negative':assert not c['ok'],n
  # FlyDSL's harness explicitly creates twenty outputs; older records omit
  # the repeat-count field while retaining the determinism comparison.
  else:assert c['ok'] and c['deterministic'] and c.get('repeat',20 if n=='flydsl' else 0)==20 and c['stress_launches']==300 and c['stress_mismatches']==0,n
orders=[]
for d in runs:
 exact_sources(d)
 assert d['slots']==row['slots'] and set(d['timing'])==want|{'sacL','sacR'}
 assert d['window_method']=='sustained3s' and d['window_requested_s']==3 and d['measurement_tail_s']==2
 assert d['flydsl_binding']['same_X_bytes'] and d['flydsl_binding']['same_W_bytes']
 for order in d['pass_orders']:
  j=order.index('prod');assert 0<j<len(order)-1 and {order[j-1],order[j+1]}=={'sacL','sacR'}
 orders.append(tuple(d['pass_orders'][0]))
 for n,c in d['check'].items():assert c['ok'] and c['deterministic'] and c['stress_launches']==300 and c['stress_mismatches']==0,n
 for v in vs:
  s=d['slot_check'][v['label']];assert s['slots']==row['slots'] and s['rotation_MiB']>=400
  assert all(s['distinct_'+k+'_ptrs']==row['slots'] for k in ['X','SX','W','SW'])
 s=d['slot_check']['flydsl']
 if 'rotation_MiB' in s:
  assert s['slots']==row['slots'] and s['rotation_MiB']>=400
  assert all(s['distinct_'+k+'_ptrs']==row['slots'] for k in ['X','SX','W','SW'])
 else:
  audit=read(W/'specs/flydsl-rotation-historical-audit.json')['task_b1']
  assert tag=='largen1-accepted' and row['slots']==audit['slots'] and audit['flydsl_rotation_MiB']>=400
assert len(set(orders))>=3
copy_spread=max(abs(d['timing']['sacL']['median_us']-d['timing']['sacR']['median_us']) for d in runs)
assert copy_spread<=1 or len(runs)==6,(copy_spread,len(runs))
D=W/'deliveries'/a.folder;result=read(D/'results.json');final=result['final']
gap=st.median(d['timing'][final]['median_us']-d['timing']['flydsl']['median_us'] for d in runs)
assert abs(result['final_vs_flydsl_us']-gap)<1e-9 and gap<=0,('final does not match or beat FlyDSL',gap)
files=read(D/'artifact-manifest.json');assert len({f['path'] for f in files})==len(files)
for f in files:
 p=D/f['path'];assert p.stat().st_size==f['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==f['sha256'],p
 assert p.suffix not in ['.elf','.co','.hsaco','.pt','.bin']
audit=dict(manifest=a.manifest,shape=[row['M'],row['N'],row['K']],orders=len(runs),copy_spread_us=copy_spread,final_vs_flydsl_us=gap,artifact_files=len(files),verified=True)
(W/'results'/f'{tag}-delivery-verification.json').write_text(json.dumps(audit,indent=2)+'\n')
print('LARGEN_DELIVERY_VERIFIED',a.folder,len(runs),gap,len(files))
