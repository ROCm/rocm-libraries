"""Keep accepted paired screening results separate from the final optimization chain."""
from pathlib import Path
import argparse,json,statistics as st
p=argparse.ArgumentParser();p.add_argument('prefix');p.add_argument('folder');a=p.parse_args();W=Path(__file__).resolve().parents[1];D=W/'deliveries'/a.folder;D.mkdir(parents=True,exist_ok=True)
lines=['# Generated-kernel screening','','All numbers below use the same complete CI ROCm installation, TheRock torch, GPU 5, full operand rotation and paired sustained replay as the final chain. A candidate is included only after its source hashes, every-slot strict comparison, determinism, stress, activity gates and separate guards passed in at least three variant orders. Each table is a separate paired batch; compare its deltas within that table.'];records=[]
for mp in sorted((W/'specs').glob(a.prefix+'*-manifest.json')):
 rows=json.loads(mp.read_text())
 if len(rows)!=1:continue
 row=rows[0]
 if row.get('measurement_excluded_reason'):continue
 tag=row['id'];ds=[]
 for i in range(1,7):
  f=W/'results'/f'{tag}-long-r{i}.json';g=f.with_name(f.stem+'-gate.json')
  if f.exists() and g.exists() and json.loads(g.read_text()).get('pass_'):ds.append(json.loads(f.read_text()))
 if len(ds)<3:continue
 copy_spread=max(abs(d['timing']['sacL']['median_us']-d['timing']['sacR']['median_us']) for d in ds)
 if copy_spread>1 and len(ds)<6:continue
 if not all(all(v['spec'] in d['argv'] and (not v.get('sha256') or d['variants'][v['label']]['source_sha256']==v['sha256']) for v in row['variants']) for d in ds):continue
 if not all((W/'results/validation'/f'{tag}-{mode}.json').exists() and json.loads((W/'results/validation'/f'{tag}-{mode}.json').read_text()).get('validation_pass') for mode in ['head','tail','negative']):continue
 for d in ds:
  assert d['slots']==row['slots'] and d['window_method']=='sustained3s'
  assert d['window_requested_s']==3 and d['measurement_tail_s']==2
  for v in row['variants']:
   s=d['slot_check'][v['label']];assert s['rotation_MiB']>=400
   assert all(s['distinct_'+k+'_ptrs']==s['slots'] for k in ['X','SX','W','SW'])
  if 'rotation_MiB' in d.get('slot_check',{}).get('flydsl',{}):
   s=d['slot_check']['flydsl'];assert s['slots']==row['slots'] and s['rotation_MiB']>=400
   assert all(s['distinct_'+k+'_ptrs']==s['slots'] for k in ['X','SX','W','SW'])
  else:
   # Earlier B1 records used this same ten-slot compact-scale fixture.
   audit=json.loads((W/'specs/flydsl-rotation-historical-audit.json').read_text())
   assert a.prefix=='largen1' and row['slots']==audit['task_b1']['slots']
   assert audit['task_b1']['flydsl_rotation_MiB']>=400
  assert all(c['ok'] and c['deterministic'] and c['stress_mismatches']==0 for c in d['check'].values())
 med=lambda n:st.median(d['timing'][n]['median_us'] for d in ds)
 delta=lambda n:st.median(d['timing'][n]['median_us']-d['timing']['prod']['median_us'] for d in ds)
 lines+=['',f'## {tag} ({len(ds)} orders)','','| Candidate | µs | Paired Δ vs default µs |','|---|---:|---:|']
 data=[]
 for v in row['variants']:
  n=v['label'];lines.append(f'| {n} | {med(n):.3f} | {delta(n):.3f} |');data.append(dict(label=n,median_us=med(n),paired_vs_default_us=delta(n)))
 lines.append(f'| FlyDSL (vLLM config) | {med("flydsl"):.3f} | {delta("flydsl"):.3f} |');records.append(dict(tag=tag,runs=len(ds),manifest=str(mp.relative_to(W)),variants=data,flydsl_us=med('flydsl'),flydsl_paired_vs_default_us=delta('flydsl')))
(D/'SCREENING.md').write_text('\n'.join(lines)+'\n');(D/'screening.json').write_text(json.dumps(records,indent=2)+'\n');print('SCREENING_SUMMARIZED',len(records),flush=True)
