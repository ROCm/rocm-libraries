# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Independent CPU audit of a packaged case study and its paired arithmetic."""
from pathlib import Path
import gzip,hashlib,json,statistics as st,sys
C=Path(sys.argv[1]).resolve();E=C/'drivers/tunedrows-20261215';d=json.loads((C/'results.json').read_text());s=d['shapes'][0];m=json.loads((E/'manifest.json').read_text());q=json.loads((E/'paired-summary.json').read_text());old=json.loads(gzip.decompress((E/'historical-v16-results.json.gz').read_bytes()))['shapes'][0]
root=next(p for p in C.parents if (p/'projects/hipblaslt/prototypes/mxopt').is_dir());mode='long' if q['mode']=='sustained' else 'std';runs=[]
for i in range(q['orders']):
 r=json.loads(gzip.decompress((E/'raw'/f'{m["id"]}-{mode}-r{i+1}.json.gz').read_bytes()));gate=json.loads(gzip.decompress((E/'raw'/f'{m["id"]}-{mode}-r{i+1}.gate.json.gz').read_bytes()));assert gate['pass_'] and max(gate['all_kernel_drift'].values())<=.02;assert r['slots']==m['slots'] and r['shape']==[m['N'],m['M'],m['K']]
 for v in m['variants']:
  assert v['spec'] in r['argv']
  if v['label']!='prod':assert r['variants'][v['label']]['source_sha256']==v['sha256']
 runs.append(r)
for path,h in runs[0]['software']['script_sha256'].items():
 assert hashlib.sha256((E/Path(path).name).read_bytes()).hexdigest()==h
assert len(runs)>=3 and s['rotation_mib']>=400
for mode_ in ['1','0']:
 rows=s['rows_by_plsin'][mode_];olds=old.get('rows_by_plsin',{}).get(mode_,old['rows']);assert len(rows)==len(olds);prev='prod'
 for i,(r,o) in enumerate(zip(rows,olds)):
  if i:
   for k in ['opt','variant','params','mxopts','description']:
    assert r.get(k)==o.get(k),(m['id'],i,k)
  name='tuned_p'+mode_ if i==0 else r['label']+'_p'+mode_;vs=[x['timing'][name]['median_us'] for x in runs];bs=[x['timing'][prev]['median_us'] for x in runs];fs=[x['timing']['flydsl']['median_us'] for x in runs]
  assert abs(r['median_us']-st.median(vs))<1e-10;assert r['per_order_us']==vs
  assert abs(r['delta_prev_us']-st.median(x-y for x,y in zip(vs,bs)))<1e-10
  assert abs(r['delta_prev_pct']-100*st.median((x-y)/y for x,y in zip(vs,bs)))<1e-10
  assert abs(r['delta_flydsl_us']-st.median(x-y for x,y in zip(vs,fs)))<1e-10
  path=root/r['kernel'].split('/{TAG}/')[1];assert path.suffix=='.s' and path.is_file();assert hashlib.sha256(path.read_bytes()).hexdigest()==r['kernel_sha256']
  if i:
   expected=o['kernel_sha256'] if mode_=='1' or old.get('rows_by_plsin') else o.get('kernel_plsin0_sha256') or o.get('both_mode_kernel_sha256',{}).get('0')
   if expected:assert r['kernel_sha256']==expected
  prev=name
for r in json.loads((E/'accepted-identity.json').read_text()):assert r['sha256']==r['original_sha256'] and r['assemble_ok']
for r in json.loads((E/'new-tuned-generator-identity.json').read_text()):assert r['sha256']==r['original_sha256'] and r['assemble_ok']
size=sum(p.stat().st_size for p in C.rglob('*') if p.is_file());largest=max(p.stat().st_size for p in C.rglob('*') if p.is_file());assert largest<10*2**20
print('PASS',m['id'],f'{size/2**20:.2f} MiB',q['orders'],'orders','both modes')
