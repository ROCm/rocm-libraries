# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Independent CPU audit of the mixed-run tuned-row integration."""
from pathlib import Path
import gzip,hashlib,json,statistics as st,subprocess as sp,sys
C=Path(sys.argv[1]).resolve();E=C/'drivers/tilesearch-tunedrows-20261215';s=json.loads((C/'results.json').read_text())['shapes'][0];old=json.loads(gzip.decompress((E/'historical-v16-results.json.gz').read_bytes()))['shapes'][0];w=json.loads((E/'winner.json').read_text());q=json.loads((E/'paired-summary.json').read_text());root=next(p for p in C.parents if (p/'projects/hipblaslt/prototypes/mxopt').is_dir());key='_'.join(str(s[k]) for k in ['M','N','K']);mode='long' if q['mode']=='sustained' else 'std'
def load(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Shape metadata, default, final comparison, and chain-run evidence stay untouched.
assert {k:v for k,v in s.items() if k not in ['rows','rows_by_plsin','timing_sources','tuned_timing_noise_us']}=={k:v for k,v in old.items() if k not in ['rows','rows_by_plsin']}
runs=[load(E/f'{key}-{mode}-r{i}.json.gz') for i in range(1,4)]
for i,r in enumerate(runs,1):
 g=load(E/f'{key}-{mode}-r{i}.gate.json.gz');assert g['pass_'] and max(g['all_kernel_drift'].values())<=.02;assert r['shape']==[s['N'],s['M'],s['K']] and r['slots']==q['slots'];assert w['spec'] in r['argv'];assert r['variants'][w['label']]['source_sha256']==w['sha256']
 for path,h in r['software']['script_sha256'].items():
  candidates=[p for p in (E/'harness').rglob('*') if p.is_file()]
  if not any(sha(p)==h for p in candidates):
   assert h=='c02c7b065749beff4a2d6eaa0f250b18d126a7fa062d9bb06b9d8d596fc796e6' and path=='/workspace/patches/rt.py'
   inventory=load(E/'harness-source-inventory.json');assert any(x['sha256']==h for x in inventory['records']);assert h in (E/'README.md').read_text()
ts=[r['timing'][w['label']]['median_us'] for r in runs];ds=[r['timing']['prod']['median_us'] for r in runs];fs=[r['timing']['flydsl']['median_us'] for r in runs]
r=s['rows'][0];assert r['timing_source']=='tilesearch m13-29 paired run';assert r['median_us']==st.median(ts)==w['median_us'] and r['per_order_us']==ts==w['per_order_us'];assert r['delta_prev_us']==st.median(x-y for x,y in zip(ts,ds));assert r['delta_flydsl_us']==st.median(x-y for x,y in zip(ts,fs));assert r['params']==dict(w['config'],PostLoopStoreInNll=1) and not r['mxopts'] and r['opt'] is None
restored=C.name in {'m4096-n32-k1280','m8192-n32-k1280','m25600-n32-k6144','m1152-n2048-k5120'}
for mode_,rows in [('1',s['rows']),*s.get('rows_by_plsin',{}).items()]:
 olds=old['rows'] if rows is s['rows'] else old['rows_by_plsin'][mode_];assert len(rows)==len(olds)+(1 if restored else 0)
 for i,r in enumerate(rows):
  assert sha(root/r['kernel'].split('/{TAG}/')[1])==r['kernel_sha256']
  if not i:
   assert r['kernel_sha256']==(w['sha256'] if mode_=='1' else w['plsin0_sha256']);continue
  o=olds[i-1 if restored else i]
  if i==1:
   prevkeys=[k for k in o if k.startswith(('delta_prev','paired_prev','paired_previous'))];excluded=set(prevkeys)|{'historical_v16_previous_comparison','delta_prev_us','delta_prev_pct','delta_prev_kind','delta_prev_timing_sources','delta_prev_status'}
   if restored:
    excluded|={'label','display_label','original_label','row_kind','description','timing_source'}
    assert r['label']=='chain_base' and r['display_label']=='Chain base' and r['original_label']==o['label'] and r['row_kind']=='chain_base'
    assert r['description']=="Chain base: the chain's starting kernel; "+o['description']
    assert r['timing_source']=='mxopt-v16 chain paired run'
   assert {k:v for k,v in r.items() if k not in excluded}=={k:v for k,v in o.items() if k not in excluded};assert r['historical_v16_previous_comparison']=={k:o[k] for k in prevkeys};assert r['delta_prev_kind']=='cross-run median difference';assert r['delta_prev_us']==(o['median_us']-w['median_us'] if mode_=='1' else None)
  else:assert r==o,(C.name,i)
  assert r['kernel_sha256']==o['kernel_sha256'];assert r['median_us']==o['median_us']
  if r.get('kernel_plsin0'):assert sha(root/r['kernel_plsin0'].split('/{TAG}/')[1])==r['kernel_plsin0_sha256']
for mode_,h in [('1',w['sha256']),('0',w['plsin0_sha256'])]:
 label=w['label']+('p0' if mode_=='0' else '')
 for check,info in q['validation'][label].items():
  assert info['pass_'];p=E/'validation'/(Path(info['file']).name+'.gz');d=load(p)
  if check!='negative':assert d['variants'][label]['source_sha256']==h
  if check=='full':
   v=d['check'][label];assert v['ok'] and v['deterministic'] and v['repeat']==20 and v['stress_launches']==300 and v['stress_mismatches']==0
for r in load(E/'accepted-identity.json')+load(E/'new-tuned-generator-identity.json'):assert r['sha256']==r['original_sha256'] and r['assemble_ok']
files=[p for p in C.rglob('*') if p.is_file()];size=sum(p.stat().st_size for p in files);assert size<100*2**20 and max(p.stat().st_size for p in files)<10*2**20
# Every original artifact outside the two tuned sources, table, and JSON stays byte-identical.
P='projects/hipblaslt/prototypes/mxopt/'+C.name+'/'
for path in sp.check_output(['git','-C',str(root),'ls-tree','-r','--name-only','mxopt-v16','--',P],text=True).splitlines():
 if path.endswith(('RESULTS.md','results.json')) or (not restored and path in [s['rows'][0]['kernel'].split('/{TAG}/')[1],s['rows'][0]['kernel_plsin0'].split('/{TAG}/')[1]]):continue
 assert (root/path).read_bytes()==sp.check_output(['git','-C',str(root),'show','mxopt-v16:'+path]),path
print('PASS',C.name,f'{size/2**20:.2f} MiB','v16 default/chain exact; paired tuned arithmetic; both-mode identity/validation')
