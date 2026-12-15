# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU verification of the full-chain, same-process m13 paired results."""
from pathlib import Path
import json,hashlib,statistics as st
E=Path(__file__).resolve().parent;C=E.parents[1];d=json.loads((C/'results.json').read_text());s=d['shapes'][0];m=d['review1_full_20261215'];assert m['physical_gpu'] in [2,4,5] and m['kernels_unchanged']
runs=[json.loads(p.read_text()) for p in sorted((E/'timing').glob('*-r[123].json'))];assert len(runs)==3
labels={r['label']+'_p'+mode for mode,rows in s['rows_by_plsin'].items() for r in rows}|{'prod','flydsl','sacL','sacR'}
assert all(set(x['timing'])==labels and int(x['software']['physical_gpu'])==m['physical_gpu'] for x in runs)
for p in (E/'timing').glob('*-gate.json'):
 g=json.loads(p.read_text());assert g['pass_'] and max(g['all_kernel_drift'].values())<=.02 and g['foreign_vram_max']==0 and g['foreign_gfx_ns_growth']==0
for label in labels:
 vals=[x['timing'][label]['median_us'] for x in runs];assert max(abs(v/st.median(vals)-1) for v in vals)<=.02,(label,vals)
for mode,rows in s['rows_by_plsin'].items():
 prev='prod';previous=None
 for r in rows:
  label=r['label']+'_p'+mode;vals=[x['timing'][label]['median_us'] for x in runs];old=[x['timing'][prev]['median_us'] for x in runs]
  assert r['physical_gpu']==m['physical_gpu'] and r['measurement_set']=='review1-full-20261215'
  assert r['paired_prev_median_us']==st.median(old)
  if previous:assert previous['median_us']==r['paired_prev_median_us']
  assert r['paired_previous_label']==prev and r['per_order_us']==vals and r['median_us']==st.median(vals)
  assert r['paired_prev_by_order']==[v-p for v,p in zip(vals,old)] and r['delta_prev_us']==st.median(r['paired_prev_by_order'])
  assert r['delta_prev_pct']==100*r['delta_prev_us']/st.median(old)
  assert r['delta_flydsl_us']==st.median(v-x['timing']['flydsl']['median_us'] for v,x in zip(vals,runs))
  rel=r['kernel'].split('/{TAG}/')[1];p=C/rel[rel.index('/kernels/')+1:];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['kernel_sha256']
  if previous:
   changes=len(set(r['mxopts'])^set(previous['mxopts']))+bool(r.get('params'));assert changes==1,(r['label'],changes)
  for x in runs:
   assert x['variants'][label]['source_sha256']==r['kernel_sha256']
   q=x['check'][label];assert q['ok'] and q['deterministic'] and q['repeat']==20 and q['stress_launches']==300 and q['stress_mismatches']==0
  previous=r;prev=label
assert s['default_us']==st.median(x['timing']['prod']['median_us'] for x in runs)
assert s['flydsl_us']==st.median(x['timing']['flydsl']['median_us'] for x in runs)
assert s['rotation_mib']>=400 and hashlib.sha256((C/'kernels/default.disasm').read_bytes()).hexdigest()==s['default_kernel_sha256']
assert all(p.stat().st_size<10*2**20 for p in C.rglob('*') if p.is_file());assert sum(p.stat().st_size for p in C.rglob('*') if p.is_file())<100*2**20
print('PASS',C.name,'full paired rows, 2% drift, source identity, strict checks, rotation, artifact limits')
