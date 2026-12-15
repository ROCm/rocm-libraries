"""Audit adjacent actual instruction replacement stages measured in one set."""
from pathlib import Path
import json,statistics as st
w=Path(__file__).resolve().parents[1];root=w/'evidence/remote-results';records=[]
for tag,row in [('handprobe251gpu3',6),('handprobe252gpu3',8),('handprobe253gpu3',5)]:
 number=tag.removeprefix('handprobe').removesuffix('gpu3')
 audit=json.loads((w/'evidence'/f'{tag}-batch-audit.json').read_text());assert all(r.get('pass_',True) for r in audit.values())
 runs=[json.loads((root/f'{tag}-long-r{i}.json').read_text()) for i in (1,2,3)]
 path=[f'h{number}0',f'g{number}2',f'g{number}1',f'g{number}0',f'n{number}0']
 transitions=[]
 for a,b in zip(path,path[1:]):
  values=[d['timing'][b]['median_us']-d['timing'][a]['median_us'] for d in runs]
  transitions.append(dict(before=a,after=b,paired_us=st.median(values),per_order_us=values))
 total=[d['timing'][path[-1]]['median_us']-d['timing'][path[0]]['median_us'] for d in runs]
 error=[sum(t['per_order_us'][i] for t in transitions)-total[i] for i in range(3)]
 assert max(map(abs,error))<1e-12
 records.append(dict(tag=tag,row=row,path=path,transitions=transitions,native_hand_gap_us=st.median(total),native_hand_gaps_us=total,telescope_error_us=error,metadata_residual_us=transitions[-1]['paired_us'],explanation='Each adjacent stage is an actual executable replacement, fully validated in this same run. Per-order timing differences telescope without assuming that independent instruction costs add. The complete native-body stage is a metadata/scaffolding calibration, not a standalone attribution of the gap.'))
(w/'evidence/review3-calibrated-regions.json').write_text(json.dumps(records,indent=2)+'\n')
for r in records:print(r['tag'],r['native_hand_gap_us'],r['metadata_residual_us'],[t['paired_us'] for t in r['transitions']])
