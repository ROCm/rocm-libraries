"""Summarize separately validated, matched controls; never combine different sets."""
from pathlib import Path
import json,statistics as st,sys
w=Path(__file__).resolve().parents[1]
root=w/'evidence/remote-results'
for tag in sys.argv[1:]:
 runs=[root/f'{tag}-long-r{i}.json' for i in range(1,4)]
 gates=[root/f'{tag}-long-r{i}-gate.json' for i in range(1,4)]
 if not all(p.exists() for p in runs+gates):
  print('INCOMPLETE',tag);continue
 ds=[json.loads(p.read_text()) for p in runs]
 assert all(json.loads((root/f'{tag}-long-r{i}-gate.json').read_text())['pass_'] for i in range(1,4))
 rows=[]
 for l in ds[0]['timing']:
  if not l.startswith('g'):continue
  med=lambda k:st.median(d['timing'][k]['median_us'] for d in ds)
  pair=lambda k:[d['timing'][l]['median_us']-d['timing'][k]['median_us'] for d in ds]
  h='h'+l[1:];n='n'+l[1:]
  r=dict(label=l,median_us=med(l),hand_us=med(h),paired_hand_gap_us=st.median(pair(h)),paired_hand_gaps_us=pair(h))
  if n in ds[0]['timing']:r.update(native_control_us=med(n),paired_control_delta_us=st.median(pair(n)),paired_control_deltas_us=pair(n))
  rows.append(r)
 out=dict(tag=tag,orders=3,rows=rows,noise_us=max(abs(d['timing']['sacL']['median_us']-d['timing']['sacR']['median_us']) for d in ds))
 (w/'evidence'/f'{tag}-control-summary.json').write_text(json.dumps(out,indent=2)+'\n')
 print(tag,rows)
