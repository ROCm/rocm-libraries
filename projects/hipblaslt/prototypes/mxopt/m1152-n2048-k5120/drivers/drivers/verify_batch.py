"""Audit complete retained evidence against the immutable batch manifest."""
from pathlib import Path
import json,sys
w=Path(__file__).resolve().parents[1];tag=sys.argv[1]
spec=json.loads((w/'specs'/f'{tag}.json').read_text())[0]
root=w/'evidence/remote-results';variants=spec['variants'];expected={v['label'] for v in variants}|{'flydsl'}
records={}
for mode in ['full','head','tail','negative']:
 p=root/'validation'/f'{tag}-{mode}.json';d=json.loads(p.read_text());assert d['validation_pass'];assert set(d['check'])==expected
 assert d['slots']==(26 if mode=='full' else 4)
 for v in variants:
  if v.get('sha256'):assert d['variants'][v['label']]['source_sha256']==v['sha256'],(mode,v['label'])
 for label,c in d['check'].items():
  if mode=='negative':assert not c['ok'],label
  else:assert c['ok'] and c['deterministic'] and c['stress_mismatches']==0,label
 records[mode]=dict(pass_=True,slots=d['slots'],callables=len(expected))
for order in range(1,4):
 d=json.loads((root/f'{tag}-long-r{order}.json').read_text());g=json.loads((root/f'{tag}-long-r{order}-gate.json').read_text());assert g['pass_']
 expected_timing={v['label'] for v in variants if not v['label'].endswith('_off')}|{'flydsl','sacL','sacR'}
 assert set(d['timing'])==expected_timing
 for v in variants:
  if not v['label'].endswith('_off') and v.get('sha256'):assert d['variants'][v['label']]['source_sha256']==v['sha256']
 records[f'order{order}']=dict(pass_=True,callables=len(expected_timing),gate=g)
runs=[json.loads((root/f'{tag}-long-r{i}.json').read_text()) for i in range(1,4)]
variation={}
for label in runs[0]['timing']:
 values=[run['timing'][label]['median_us'] for run in runs]
 variation[label]=dict(values_us=values,relative_spread=max(values)/min(values)-1)
assert all(v['relative_spread'] <= .02 for v in variation.values()),variation
records['per_kernel_variation']=dict(pass_=True,threshold=.02,kernels=variation)
(w/'evidence'/f'{tag}-batch-audit.json').write_text(json.dumps(records,indent=2)+'\n')
print('BATCH_AUDIT_PASS',tag,len(expected))
