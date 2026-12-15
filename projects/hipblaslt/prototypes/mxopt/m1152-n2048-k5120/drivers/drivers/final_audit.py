"""Audit final report identities and paired values before delivery."""
from pathlib import Path
import json,hashlib,statistics as st,os
w=Path(__file__).resolve().parents[1];tag=os.environ.get('CONV_FINAL_TAG','combined242');kernel_dir=os.environ.get('CONV_KERNELS','combined242-kernels');d=json.loads((w/'results.json').read_text());r=d['shapes'][0]['rows'];ds=[json.loads((w/f'evidence/remote-results/{tag}-long-r{i}.json').read_text()) for i in (1,2,3)]
assert len(r)==25 and len(d['hacks'])==23
for i,q in enumerate(r):
 p=w/kernel_dir/f"{q['label']}-plsin1.s";assert hashlib.sha256(p.read_bytes()).hexdigest()==q['kernel_sha256']
 for m in (0,1):assert hashlib.sha256((w/kernel_dir/f"{q['label']}-plsin{m}.s").read_bytes()).hexdigest()==q['both_mode_kernel_sha256'][str(m)]
 prev=f'g{i-1}' if i else 'prod'
 for key,value in [('median_us',st.median(x['timing'][f'g{i}']['median_us'] for x in ds)),('delta_prev_us',st.median(x['timing'][f'g{i}']['median_us']-x['timing'][prev]['median_us'] for x in ds)),('paired_hand_gap_us',st.median(x['timing'][f'g{i}']['median_us']-x['timing'][f'h{i}']['median_us'] for x in ds))]:assert abs(q[key]-value)<1e-12,(i,key)
 assert '{TAG}' in q['kernel']
assert [p['name'] for p in d['proposals']]==['accumulator-zero-init'] and not d['affected_chains'] and d['mxopt_base_tag']=='mxopt-v13'
assert all(json.loads((w/f'evidence/remote-results/{tag}-long-r{i}-gate.json').read_text())['pass_'] for i in (1,2,3))
for label in ds[0]['timing']:
 values=[x['timing'][label]['median_us'] for x in ds]
 assert max(values)/min(values)-1 <= .02, (label, values)
assert d['validation']['per_kernel_inter_run_variation']['pass_']

assert len(json.loads((w/'evidence/sourcev13accum-accepted-identity.json').read_text()))==416
assert len(json.loads((w/'evidence/sourcev13accum-prefix-checks.json').read_text()))==24
assert all(x['pass_'] for x in json.loads((w/'evidence/sourcev13accum-prefix-checks.json').read_text()))
assert len(d['measured_intermediate_attribution'])==3
assert json.loads((w/'evidence/standalone50-identity.json').read_text())['pass_']
assert len(d['validation']['kernels_per_call'])==79
assert all(x['kernel_nodes']==x['calls']==1 for x in d['validation']['kernels_per_call'].values())
assert json.loads((w/'evidence/sourcev13accum-source-identity.json').read_text())['files']==3640
print('PASS report identities,25rows,50kernel hashes,23hacks,416acceptedoutputs,24prefixes')
