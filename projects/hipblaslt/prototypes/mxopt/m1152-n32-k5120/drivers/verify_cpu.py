"""Recheck the v12 integration bytes, own binaries and retained hazard evidence."""
from pathlib import Path
from collections import Counter
import json,hashlib
W=Path(__file__).resolve().parents[1];R=W/'evidence/review1';read=lambda p:json.loads(p.read_text())
accepted=read(R/'v12-accepted/records.json');assert len(accepted)==278 and all(q['match'] for q in accepted)
n128=read(R/'v12-n128/records.json');assert len(n128)==60
for q in n128:
 p=W/'checkout/projects/hipblaslt/prototypes/mxopt/m1152-n128-k5120/kernels/generated'/f'{q["label"]}-plsin{q["mode"]}.s';assert hashlib.sha256(p.read_bytes()).hexdigest()==q['sha256']
key=lambda q:(q['M'],q['label'],q['mode'])
for name,ref in [('own',W/'generated/records.json'),('alloff',W/'evidence/all-off-v11-reference/records.json')]:
 rows=read(R/f'v12-{name}/records.json');assert {key(q):q['sha256'] for q in rows}=={key(q):q['sha256'] for q in read(ref)}
 if name=='own':
  assert len(rows)==78
  for q in rows:
   p=R/'v12-own'/f'm{q["M"]}'/f'{q["label"]}-plsin{q["mode"]}.s';assert p.with_suffix('.o').exists() and p.with_suffix('.hsaco').exists()
scans={r['kernel']:r['scan'] for r in read(W/'evidence/hazards.json')}
signature=lambda s:Counter((h['text'].split()[0],tuple(sorted(h['need'].items()))) for h in s['hits'])
for q in read(W/'generated/records.json'):
 scan=scans[f'generated/m{q["M"]}/{q["label"]}-plsin{q["mode"]}.s'];baseline=scans[f'generated/m{q["M"]}/base-plsin{q["mode"]}.s']
 if q['label'] not in ['tuned','base']:assert not signature(scan)-signature(baseline)
d=read(W/'evidence/cpu-checks.json');integration=read(W/'evidence/final-integration.json');d.update(accepted_kernels=338,accepted_base_tag='mxopt-v12',accepted_base_sha=integration['base_sha'],source_sha=integration['source_only_cut'],integration_candidate=integration['base_sha'],n128_note='All60accepted v12 N128 outputs match exact recorded assembly.',own_reproduction_records='evidence/review1/v12-own/records.json',accepted_reproduction_records='evidence/review1/v12-accepted/records.json',all_off_comparisons_to_v11=16)
(W/'evidence/cpu-checks.json').write_text(json.dumps(d,indent=2)+'\n');print('CPU_PASS 338accepted 78own 16alloff; binary identity and hazards')
