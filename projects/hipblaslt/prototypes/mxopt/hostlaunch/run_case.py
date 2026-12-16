#!/usr/bin/env python3
"""Run the control gate, then only a qualifying whole-chain paired set."""
import json,statistics,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);gpu=sys.argv[2];case=sys.argv[3]
python=root/'generator-venv/bin/python'
subprocess.run([str(python),str(root/'classify_launches.py'),str(root),'--case',case],check=True)
rows=json.loads((root/f'{case}-classifications.json').read_text())
ready=all(q['classification']=='identical recorded fields' and q['validation'].get('pass_') for q in rows)
out=root/'timing'/case;out.mkdir(parents=True,exist_ok=True)
if not ready:
 (out/'gate.json').write_text(json.dumps(dict(pass_=False,reason='launch comparison or validation failed',rows=[{k:q.get(k) for k in ['row','mode','classification','differences']} for q in rows if q['classification']!='identical recorded fields' or not q['validation'].get('pass_')]),indent=2)+'\n');sys.exit(2)
controls=[]
for order in range(3):
 with (out/f'controls-r{order}.log').open('w') as log:
  p=subprocess.run(['bash',str(root/'launch_timing.sh'),gpu,case,str(order),'controls'],stdout=log,stderr=subprocess.STDOUT)
 if p.returncode:sys.exit(p.returncode)
 controls.append(json.loads((out/f'controls-r{order}.json').read_text()))
base=json.loads((root/'accepted-baselines.json').read_text())[case];numbers={}
for name,meta in controls[0]['metadata'].items():
 accepted=base['baselines'][name];assert meta['sha256']==accepted['sha256'],(name,meta,accepted)
 values=[q['medians_us'][name] for q in controls];now=statistics.median(values);old=accepted['accepted_us'];tolerance=max(old*.02,base['noise_us']) if old is not None else None
 numbers[name]=dict(current_us=now,accepted_us=old,tolerance_us=tolerance,delta_us=now-old if old is not None else None,within_tolerance=abs(now-old)<=tolerance if old is not None else None,run_drift_pct=(max(values)-min(values))/min(values)*100)
pass_=all(q['within_tolerance'] is True and q['run_drift_pct']<=2 for q in numbers.values()) and all(abs(q['noise_copy_gap_us'])<=1 for q in controls)
record=dict(pass_=pass_,available_controls_pass=all(q['within_tolerance'] is not False and q['run_drift_pct']<=2 for q in numbers.values()),numbers=numbers,physical_gpu=gpu,reason=None if pass_ else 'missing accepted medians or control reproduction miss; chain remains gated')
(out/'gate.json').write_text(json.dumps(record,indent=2)+'\n');print('CONTROL_GATE',case,record,flush=True)
if not pass_:sys.exit(2)
for order in range(3):
 with (out/f'chain-r{order}.log').open('w') as log:
  p=subprocess.run(['bash',str(root/'launch_timing.sh'),gpu,case,str(order),'chain'],stdout=log,stderr=subprocess.STDOUT)
 if p.returncode:sys.exit(p.returncode)
chains=[json.loads((out/f'chain-r{i}.json').read_text()) for i in range(3)]
drift={name:(max(v)-min(v))/min(v)*100 for name in chains[0]['metadata'] if (v:=[q['medians_us'][name] for q in chains])}
chain_pass=all(v<=2 for v in drift.values()) and all(abs(q['noise_copy_gap_us'])<=1 for q in chains)
(out/'chain-gate.json').write_text(json.dumps(dict(pass_=chain_pass,run_drift_pct=drift,noise_copy_gap_us=[q['noise_copy_gap_us'] for q in chains]),indent=2)+'\n')
if not chain_pass:sys.exit(2)
print('CASE_DONE',case,flush=True)
