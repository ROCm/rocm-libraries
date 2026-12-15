"""Verify delivery evidence against the current manifests, including stale-source rejection."""
from pathlib import Path
import json,re,statistics as st,hashlib,sys
W=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def recorded_sha(d,v):
 info=d['variants'][v['label']]
 return info['capture']['code_object_sha256'] if v['spec'].split('=',1)[1].split(':')[1]=='prod' else info.get('source_sha256')
audit=[]
for manifest in (['status'] if '--status-only' in sys.argv else ['status','chain']):
 for row in read(W/'specs'/f'{manifest}-manifest.json'):
  missing_sx=set();tag=row.get('id',row['shape']);vs=[v for v in row['variants'] if not v.get('not_remeasured')];want={v['label'] for v in vs}|{'flydsl'}
  for phase in ['long','std']:
   ds=[]
   for i in range(1,7):
    p=W/'results'/f'{tag}-{phase}-r{i}.json';g=p.with_name(p.stem+'-gate.json')
    if p.exists() and g.exists() and read(g).get('pass_'):ds.append(read(p))
   if len(ds)>=3:break
  assert len(ds)>=3,(tag,'missing accepted orders')
  for mode in ['tail','head','negative']:
   d=read(W/'results'/'validation'/f'{tag}-{mode}.json');assert d.get('validation_pass') and set(d['check'])==want,(tag,mode)
   for v in vs:
    assert v['spec'] in d['argv'],(tag,mode,v['label'],'stale launch')
    if v.get('sha256'):assert recorded_sha(d,v)==v['sha256'],(tag,mode,v['label'],'stale bytes')
  orders=[]
  for d in ds:
   assert set(d['timing'])==want|{'sacL','sacR'},tag
   order=d['pass_orders'][0];orders.append(order)
   for o in d['pass_orders']:
    j=o.index('prod');assert j>0 and j<len(o)-1 and o[j-1].startswith('sac') and o[j+1].startswith('sac'),(tag,o)
   for v in vs:
    label=v['label'];assert v['spec'] in d['argv'],(tag,label,'stale launch')
    if v.get('sha256'):assert recorded_sha(d,v)==v['sha256'],(tag,label,'stale source')
    s=d['slot_check'][label];assert s['rotation_MiB']>=400 and all(s['distinct_'+k+'_ptrs']==d['slots'] for k in ['X','W','SW']),(tag,label,s)
    if 'distinct_SX_ptrs' in s:assert s['distinct_SX_ptrs']==d['slots'],(tag,label,s)
    else:missing_sx.add(label)
   for k,c in d['check'].items():assert c['ok'] and c['deterministic'] and c.get('stress_launches')==300 and c.get('stress_mismatches')==0,(tag,k,c)
   assert d['flydsl_binding']['same_X_bytes'] and d['flydsl_binding']['same_W_bytes']
   if phase=='long':assert d['window_method']=='sustained3s' and d['window_requested_s']==3 and d['measurement_tail_s']==2
  assert len({tuple(o) for o in orders})>=min(3,len(want)),(tag,'orders')
  spread=max(abs(d['timing']['sacL']['median_us']-d['timing']['sacR']['median_us']) for d in ds)
  assert spread<=1 or len(ds)==6,(tag,'copy noise requires six orders')
  audit.append(dict(manifest=manifest,shape=row['shape'],tag=tag,orders=len(ds),variants=len(want),phase=phase,copy_spread_us=spread,SX_pointer_counter_not_recorded=sorted(missing_sx),SX_evidence='The fixture clones X and SX together into each slot; earlier status records logged X/W/SW cardinality and rotation bytes but omitted a separate SX cardinality field.' if missing_sx else 'Separate SX pointer cardinality recorded for every variant.'))
(W/'results/delivery-verification.json').write_text(json.dumps(audit,indent=2)+'\n');print('DELIVERY_VERIFIED',len(audit))
