# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Verify retained alignment source, strict checks and paired evidence without a GPU."""
from pathlib import Path
import json,hashlib,statistics as st
C=Path(__file__).resolve().parents[2];E=Path(__file__).resolve().parent;d=json.loads((C/'results.json').read_text())
if 'review1_full_20261215' in d:d=json.loads((E.parent/'review1-full-20261215/previous-results.json').read_text())
s=d['shapes'][0];a=d['alignment_20261215'];runs=[json.loads(p.read_text()) for p in sorted((E/'timing').glob('*-r[123].json'))];assert len(runs)==3
for p in (E/'timing').glob('*-gate.json'):assert json.loads(p.read_text())['pass_']
for mode,rows in s['rows_by_plsin'].items():
 previous=None
 for r in rows:
  rel=r['kernel'].split('/{TAG}/')[1];idx=rel.index('/kernels/');p=C/rel[idx+1:];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['kernel_sha256'],p
  if previous is not None:
   added=set(r['mxopts'])-set(previous['mxopts']);removed=set(previous['mxopts'])-set(r['mxopts']);assert len(added)+len(removed)+bool(r.get('params'))==1,(r['label'],added,removed,r.get('params'))
  previous=r
 for r in a['rows_by_plsin'][mode]:
  label=r['label']+'_p'+mode;vals=[x['timing'][label]['median_us'] for x in runs];assert r['per_order_us']==vals and r['median_us']==st.median(vals)
  assert r['delta_prev_us']==st.median(r['paired_prev_by_order']);assert r['delta_flydsl_us']==st.median(v-x['timing']['flydsl']['median_us'] for v,x in zip(vals,runs))
  for run in runs:
   q=run['check'][label];assert q['ok'] and q['deterministic'] and q['stress_launches']==300 and q['stress_mismatches']==0
for p in (E/'validation').glob('*.json'):
 v=json.loads(p.read_text());assert v['validation_pass']
 assert all(not q['ok'] for q in v['check'].values()) if 'negative' in p.name else all(q['ok'] and q['deterministic'] and q['stress_mismatches']==0 for q in v['check'].values())
assert all(x['pass_'] for x in json.loads((E/'hazards.json').read_text()))
i=json.loads((E/'generation-identity.json').read_text());assert i['pass_'] and i['all_off_identical'] and i['all_baseline_matches_accepted'];assert all(x['identical'] for x in i['new_rows_restore_old_epilogue_bytes'])
assert hashlib.sha256((C/'kernels/default.disasm').read_bytes()).hexdigest()==s['default_kernel_sha256']
assert all(x['pass_'] for x in json.loads((E/'prefix-proof.json').read_text()))
assert all(p.stat().st_size<10*2**20 for p in C.rglob('*') if p.is_file());assert sum(p.stat().st_size for p in C.rglob('*') if p.is_file())<100*2**20
print('PASS',C.name,'source hashes, one-feature steps, paired data, full validation, hazards, identities, artifact limits')
