# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import hashlib,json,statistics as st,sys
W=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text())
out=[]
for c in read(W/'specs/comparators.json'):
 if len(sys.argv)>1 and c['shape'] not in sys.argv[1:]:continue
 tag=c['shape'];paths=list((W/'incoming').glob(f'gpu*/results/{tag}-paired-summary.json'));assert len(paths)==1,(tag,paths)
 p=paths[0];s=read(p);root=p.parents[1];g=s['gpu'];assert g in range(2,8) and root.name==f'gpu{g}'
 assert s['orders'] in [3,6] and (s['duplicate_noise_us']<=1 or s['orders']==6)
 assert s['mode']=='sustained' or s['max_power_w']<1330
 prefix='long' if s['mode']=='sustained' else 'std'
 runs=[read(root/'results'/f'{tag}-{prefix}-r{i+1}.json') for i in range(s['orders'])]
 for i,r in enumerate(runs):
  assert set(r['software']['mapped_hipblaslt_sha256'].values())=={'0bece06b809bab5905759a4ccf51a726ff2d204405dbc23e701a704a3bcbfcf0'}
  assert r['software']['aiter']=='78f416704fa989cc9db3765bcdccc10f89e8afb8' and r['software']['flydsl']=='0.4.0'
  gate=read(root/'results'/f'{tag}-{prefix}-r{i+1}.gate.json');assert gate['pass_'] and gate['foreign_vram_max']==0 and gate['foreign_gfx_growth']==0
  assert max(gate['all_kernel_drift'].values())<=.02
  for v in r['slot_check'].values():assert v['rotation_MiB']>=400,(tag,v)
  assert len(r['pass_orders'])==4
  if s['mode']=='standard':assert len(r['raw'])==4 and all(len(samples)==30 for order in r['raw'] for samples in order.values())
  else:assert all(len(windows)==2 for windows in r['ptime'].values())
 for n,v in s['variants'].items():
  times=[r['timing'][n]['median_us'] for r in runs];assert times==v['per_order_us'];assert abs(st.median(times)-v['median_us'])<1e-9
  if n!='flydsl':
   ds=[x-r['timing']['current_tuned']['median_us'] for x,r in zip(times,runs)];assert abs(st.median(ds)-v['paired_delta_tuned_us'])<1e-9
   assert abs(max(ds)-min(ds)-v['paired_delta_spread_us'])<1e-9
 val=read(root/'results'/f'{tag}-validation-summary.json');manifest=read(root/'specs'/f'{tag}-finalists.json')[0]
 mode0={r['id']:r for r in map(json.loads,(root/'results'/f'{tag}-mode0-generation.jsonl').read_text().splitlines())}
 finalists=[]
 for n,v in s['variants'].items():
  if n=='flydsl':continue
  names=[n,n+'p0'] if n.startswith('c') and n!='current_tuned' else [n]
  for label in names:
   assert set(val[label])=={'full','tail','head','negative'} and all(v['pass_'] for v in val[label].values()),(tag,label)
   for mode,check in val[label].items():
    record=read(root/check['file']);gate=read((root/check['file']).with_suffix('.gate.json'));assert gate['pass_']
    for result in record['check'].values():
     if mode=='negative':assert not result['ok']
     else:assert result['ok'] and result['deterministic'] and result['stress_mismatches']==0
   if label.endswith('p0'):
    source=next(v for v in manifest['variants'] if v['label']==label)['sha256'];gr=next(r for r in mode0.values() if r.get('source_sha256')==source);assert gr['resolved']['PostLoopStoreInNll']==0
   v0=next(v for v in manifest['variants'] if v['label']==label)
   if v0.get('sha256'):
    src=v0['spec'].split(':')[1];local=W/src.removeprefix('/sweep/') if src.startswith('/sweep/') else root/src.removeprefix('/workspace/')
    assert hashlib.sha256(local.read_bytes()).hexdigest()==v0['sha256'],(tag,label)
  if len(names)==2:finalists.append(n)
 calls=read(root/'results'/f'{tag}-calls.json');assert len(calls)==3 and all(c['kernels_per_call']>0 for c in calls)
 out.append(dict(shape=tag,gpu=g,orders=s['orders'],validated_finalists=finalists,mode=s['mode']))
(W/'results/final-audit.json').write_text(json.dumps(dict(pass_=True,shapes=out),indent=2)+'\n');print('FINAL_AUDIT_PASS',len(out))
