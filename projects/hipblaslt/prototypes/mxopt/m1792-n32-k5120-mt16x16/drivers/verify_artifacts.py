# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Verify aligned row sources, configs and same-GPU paired measurement records."""
from pathlib import Path
import json,hashlib,math,statistics as st
root=Path(__file__).resolve().parent.parent;load=lambda p:json.loads(p.read_text());d=load(root/'results.json');s=d['shapes'][0];case=s['case_study'];prefix='https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/'+case+'/'
raw=[load(root/path) for path in s['raw_results']];assert len(raw)==3
for path in s['raw_results']:assert load((root/path).with_name(Path(path).stem+'-gate.json'))['pass_']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def file(url):assert url.startswith(prefix),url;return root/url[len(prefix):]
close=lambda a,b:math.isclose(a,b,rel_tol=0,abs_tol=1e-9)
med=lambda k:st.median(r['timing'][k]['median_us'] for r in raw)
pair=lambda a,b:[r['timing'][a]['median_us']-r['timing'][b]['median_us'] for r in raw]
assert close(s['default_us'],med('prod')) and close(s['flydsl_us'],med('flydsl'));assert sha(file(s['default_kernel']))==s['default_kernel_sha256']
specs=load(root/'drivers/specs/generation.json');count=0
for mode in [1,0]:
 prev='prod';rows=s['rows_by_plsin'][str(mode)];assert [r['label'] for r in rows]==[r['label'] for r in s['rows']];assert len(rows)==9
 for i,row in enumerate(rows):
  key=f'd{i:02d}_p{mode}';assert row['timing_label']==key;assert 'prologue-trim.mt16' not in row['mxopts'];assert row['opt']!='prologue-trim';source=file(row['kernel']);digest=sha(source);assert digest==row['kernel_sha256'];assert all(r['variants'][key]['source_sha256']==digest for r in raw)
  spec=next(q for q in specs if q['label']==row['label'] and q['mode']==mode);assert spec['config']==row['config'];assert sha(root/spec['kernel'])==spec['sha256']==digest
  assert close(row['median_us'],med(key));delta=st.median(pair(key,prev));assert close(row['delta_prev_us'],delta);assert close(row['delta_prev_pct'],100*delta/med(prev));assert close(row['delta_flydsl_us'],st.median(pair(key,'flydsl')))
  assert row['per_order_us']==[r['timing'][key]['median_us'] for r in raw] and row['paired_prev_by_order']==pair(key,prev);prev=key;count+=1
for mode in ['full','head','tail','negative']:assert load(root/f'drivers/validation/mxalign2-{mode}.json')['validation_pass']
assert s['rows']==s['rows_by_plsin']['1'];assert count==len(specs)==18;assert not list((root/'kernels').rglob('*lean*epilogue*'));assert not list((root/'kernels').rglob('prologue_trim-plsin*.s'))
print('PASS',case,count,'row/modes, exact hashes/configs, 3 paired orders and full validation')
