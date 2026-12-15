# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Verify packaged develop measurements and kernels using retained paired orders."""
from pathlib import Path
import json,hashlib,statistics as st,math
root=Path(__file__).resolve().parent.parent
load=lambda p:json.loads(p.read_text());data=load(root/'results.json');shape=data['shapes'][0]
assert len(data['shapes'])==1 and data['all_off_identical']
assert set(('agent','mxopt_base_tag','squashed_candidate','commits','shapes','hacks','proposals','affected_chains','validation','all_off_identical','accepted_outputs_identical'))<=data.keys()
raw=[load(root/p) for p in shape['raw_results']];assert len(raw)==3
for p in shape['raw_results']:assert load((root/p).with_name(Path(p).stem+'-gate.json'))['pass_']
med=lambda k:st.median(r['timing'][k]['median_us'] for r in raw)
pair=lambda a,b:[r['timing'][a]['median_us']-r['timing'][b]['median_us'] for r in raw]
close=lambda a,b:math.isclose(a,b,rel_tol=0,abs_tol=1e-9)
assert close(shape['default_us'],med('prod')) and close(shape['flydsl_us'],med('flydsl'))
url_prefix='https://github.com/rkayaith/rocm-libraries/blob/{TAG}/'
case=shape['case_study'];case_prefix='projects/hipblaslt/prototypes/mxopt/'+case+'/'
def file_for_url(url):
 assert url.startswith(url_prefix+case_prefix),url
 return root/url[len(url_prefix+case_prefix):]
def hash_of(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert hash_of(file_for_url(shape['default_kernel']))==shape['default_kernel_sha256']
specs=load(root/'drivers/specs/generation.json');count=0
for mode in [1,0]:
 rows=shape['rows_by_plsin'][str(mode)];previous='prod'
 assert [r['label'] for r in rows]==[r['label'] for r in shape['rows']]
 for i,row in enumerate(rows):
  assert set(('opt','variant','params','mxopts','description','kernel','kernel_sha256','median_us','delta_prev_us','delta_prev_pct','delta_flydsl_us','required_by','required_by_evidence'))<=row.keys()
  assert isinstance(row['description'],str) and row['description'] and '\n' not in row['description']
  assert row['post_loop_store_in_nll_mode']==mode
  label=f'd{i:02d}_p{mode}';digest=hash_of(file_for_url(row['kernel']));assert digest==row['kernel_sha256'];assert all(r['variants'][label]['source_sha256']==digest for r in raw)
  spec=next(s for s in specs if s['label']==row['label'] and s['mode']==mode);assert hash_of(root/spec['kernel'])==spec['sha256']==digest;assert spec['config']==row['config']
  assert close(row['median_us'],med(label));delta=st.median(pair(label,previous));assert close(row['delta_prev_us'],delta);assert close(row['delta_prev_pct'],100*delta/med(previous));assert close(row['delta_flydsl_us'],st.median(pair(label,'flydsl')))
  assert row['per_order_us']==[r['timing'][label]['median_us'] for r in raw] and row['paired_prev_by_order']==pair(label,previous) and row['paired_flydsl_by_order']==pair(label,'flydsl')
  previous=label;count+=1
 assert hash_of(file_for_url(shape['stock_develop_tuned_kernel'][str(mode)]))==raw[0]['variants'][f'tuned_p{mode}']['source_sha256']
 assert close(shape['stock_develop_tuned_us'][str(mode)],med(f'tuned_p{mode}'))
for mode in ['full','head','tail','negative']:assert load(root/f'drivers/validation/{mode}.json')['validation_pass']
assert count==len(specs) and shape['rows']==shape['rows_by_plsin']['1']
assert (root/'kernels/tuned-plsin1.s').read_bytes()==file_for_url(shape['rows'][0]['kernel']).read_bytes()
print('PASS',case,count,'row/modes, 3 paired orders, all required fields and source hashes')
