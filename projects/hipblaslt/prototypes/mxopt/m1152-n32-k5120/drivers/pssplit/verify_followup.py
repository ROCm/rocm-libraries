# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Audit published chain values independently against the raw paired orders."""
from pathlib import Path
import gzip,hashlib,json,statistics as st,subprocess as sp,sys
W=Path(__file__).resolve().parents[1];CO=W/'checkout';base='mxopt-v18'
for case in (sys.argv[1:] or ['m1152-n32-k5120','m1792-n32-k5120']):
 C=CO/'projects/hipblaslt/prototypes/mxopt'/case;E=C/'drivers/pssplit';d=json.loads((C/'results.json').read_text());s=d['shapes'][0];original=json.loads(sp.check_output(['git','-C',str(CO),'show',base+':'+str((C/'results.json').relative_to(CO))]))['shapes'][0]
 assert s['default_us']==original['default_us'] and s['default_kernel']==original['default_kernel']
 assert s['rows'][0]==original['rows'][0],'historical tuned row changed'
 runs=[json.loads(gzip.decompress((E/'raw'/f'{case}-std-r{i}.json.gz').read_bytes())) for i in [1,2,3]]
 for i in [1,2,3]:
  gate=json.loads(gzip.decompress((E/'raw'/f'{case}-std-r{i}.gate.json.gz').read_bytes()));assert gate['pass_'] and max(gate['all_kernel_drift'].values())<=.02
 for mode,rows in s['rows_by_plsin'].items():
  assert len(rows)==len(original['rows'])
  opts=[];seen=set()
  for i,r in enumerate(rows):
   path=CO/r['kernel'].split('/{TAG}/',1)[1];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['kernel_sha256']
   if i==0:continue
   name=r['timing_label'];previous=('old_tuned_v17_p'+mode if i==1 else rows[i-1]['timing_label'])
   times=[x['timing'][name]['median_us'] for x in runs];deltas=[x['timing'][name]['median_us']-x['timing'][previous]['median_us'] for x in runs]
   assert abs(r['median_us']-st.median(times))<1e-12 and r['per_order_us']==times
   assert abs(r['delta_prev_us']-st.median(deltas))<1e-12
   pct=st.median((x['timing'][name]['median_us']/x['timing'][previous]['median_us']-1)*100 for x in runs);assert abs(r['delta_prev_pct']-pct)<1e-10
   fly=st.median(x['timing'][name]['median_us']-x['timing']['flydsl']['median_us'] for x in runs);assert abs(r['delta_flydsl_us']-fly)<1e-12
   if r['label'] not in ['splitk-xcd-colocation','specialized-prologue','direct-epilogue-entry','kernarg-preload-loads']:
    old=next(x for x in original['rows'] if x['label']==r['label']);expected=old['kernel_sha256'] if mode=='1' else old['kernel_plsin0_sha256'];assert expected==r['kernel_sha256']
   added=[x for x in r['mxopts'] if x not in rows[i-1]['mxopts']];removed=[x for x in rows[i-1]['mxopts'] if x not in r['mxopts']];assert len(added)+len(removed)+bool(r['params'])==1
   if r['opt']:assert r['opt'] not in seen;seen.add(r['opt'])
   if r['label']=='splitk-xcd-colocation':assert r['config']['WorkGroupMappingXCC']==8 and '(required by partial-store-scope)' in r['description'] and rows[i+1]['label']=='partial-store-scope'
   elif r['label'] in ['prologue-trim','lds-ring','splitk-reducer-store','AIHPBLAS-5998-preshuffle','preshuffle-to-registers','k-loop-unroll','specialized-prologue','direct-epilogue-entry','kernarg-preload-loads']:assert r['config']['WorkGroupMappingXCC']==1
   for phase in ['full','head','tail','negative']:
    p=E/'validation'/f'{case}-{name}-{phase}.json.gz';q=json.loads(gzip.decompress(p.read_bytes()));gate=json.loads(gzip.decompress((E/'validation'/f'{case}-{name}-{phase}.gate.json.gz').read_bytes()));assert gate['pass_'] and gate['foreign_vram_max']==0 and gate['foreign_gfx_growth']==0;assert q['variants'][name]['source_sha256']==r['kernel_sha256'];checks=q['check'];assert all(not x['ok'] for x in checks.values()) if phase=='negative' else all(x['ok'] and x['deterministic'] and x['stress_mismatches']==0 for x in checks.values())
   for raw in runs:assert raw['variants'][name]['source_sha256']==r['kernel_sha256']
 for raw in runs:
  assert all(q['ok'] and q['deterministic'] and q.get('stress_mismatches')==0 for q in raw['check'].values())
  assert all(q.get('stress_launches')==300 for q in raw['check'].values())
  for p,h in raw['software']['script_sha256'].items():assert hashlib.sha256((E/Path(p).name).read_bytes()).hexdigest()==h,(p,h)
 assert all(r['scan']['sites']==0 for r in json.loads((E/'new-rows-hazards.json').read_text()))
 size=sum(p.stat().st_size for p in C.rglob('*') if p.is_file());assert size<100*2**20
 print('PASS',case,len(s['rows'])-1,'fresh chain rows, both modes, three paired orders;',f'{size/2**20:.2f} MiB')
print('PACKAGE_VERIFICATION_PASS')
