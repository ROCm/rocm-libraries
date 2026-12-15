"""Inspect complete, gated paired run sets without mixing revisions."""
from pathlib import Path
import json,sys,statistics as st
w=Path(__file__).resolve().parents[1];tag=sys.argv[1];n=int(sys.argv[2]) if len(sys.argv)>2 else 20
root=w/'evidence/remote-results';ds=[]
for i in range(1,4):
 p=root/f'{tag}-long-r{i}.json';g=root/f'{tag}-long-r{i}-gate.json'
 assert json.loads(g.read_text())['pass_'];ds.append(json.loads(p.read_text()))
med=lambda l:st.median(d['timing'][l]['median_us'] for d in ds)
paired=lambda a,b: [d['timing'][a]['median_us']-d['timing'][b]['median_us'] for d in ds]
rows=[]
for i in range(n):
 l=f'g{i}';h=f'h{i}';prev=f'g{i-1}' if i else 'prod';v=paired(l,h)
 rows.append(dict(label=l,median_us=med(l),hand_us=med(h),paired_hand_gap_us=st.median(v),paired_hand_gaps_us=v,hand_gap_spread_us=max(v)-min(v),delta_prev_us=st.median(paired(l,prev)),delta_prev_pct=st.median((d['timing'][l]['median_us']/d['timing'][prev]['median_us']-1)*100 for d in ds),delta_flydsl_us=st.median(paired(l,'flydsl'))))
out=dict(tag=tag,default_us=med('prod'),flydsl_us=med('flydsl'),rows=rows,noise_us=max(abs(x) for x in paired('sacL','sacR')),max_power_w=max(d['telemetry']['power_w']['max'] for d in ds))
(w/'evidence'/f'{tag}-summary.json').write_text(json.dumps(out,indent=2)+'\n')
for r in rows:print(r['label'],f"{r['median_us']:.4f}",f"previous {r['delta_prev_us']:+.4f}",f"hand {r['paired_hand_gap_us']:+.4f}")
