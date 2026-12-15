"""Copy only reviewable reports, source modifications, and replay evidence into the authorized sparse clone."""
from pathlib import Path
import json,hashlib,shutil,sys,re
W=Path(__file__).resolve().parents[1];repo=W.parent/'chaincap-b/rocm-libraries';dest=repo/'projects/hipblaslt/prototypes/mxfp8-proto/casefix'
assert json.loads((W/'results/complete-chain.json').read_text())['complete']
assert len(json.loads((W/'results/delivery-verification.json').read_text()))==58
files=set()
for base in ['specs','patches','asmlab']:
 for p in (W/base).rglob('*'):
  if p.name=='run_largen2_pipeline_after_screen.py':continue  # scratch PID coordination, not reproduction tooling
  if p.is_file() and not (base=='specs' and p.name.startswith('largen')) and '__pycache__' not in p.parts and '.git' not in p.parts and (p.suffix in ['.py','.json','.s','.cpp','.h','.sh','.md'] or p.name in ['LICENSE','CMakeLists.txt'] or p.name.startswith('Dockerfile')):files.add(p)
for manifest in ['status','chain']:
 for row in json.loads((W/'specs'/f'{manifest}-manifest.json').read_text()):
  for v in row['variants']:
   if v.get('not_remeasured'):continue
   code=v['spec'].split('=',1)[1].split(':')[1]
   if code.startswith('/workspace/kernels/'):
    p=W/code.removeprefix('/workspace/');assert p.is_file();files.add(p)
for p in (W/'results').rglob('*'):
 if not p.is_file() or p.suffix not in ['.json','.jsonl','.log','.gz']:continue
 if p.name.startswith(('transfer-','step0-export','largen','b1-after-a','owned-')) or p.name in ['full-ci-file-manifest.json']:continue
 if '/cap/' in str(p) and p.suffix!='.json':continue
 if re.search(r'-(?:std|long)-r[1-6]\.json$',p.name):
  gate=p.with_name(p.stem+'-gate.json')
  if not gate.exists() or not json.loads(gate.read_text()).get('pass_'):continue
 files.add(p)
for name in ['README.md','ENVIRONMENT.md','RESULTS.md','STATUS.md','status-table.json','results.json']:files.add(W/name)
files.add(W/'results/full-ci-file-manifest.json.gz')
manifest=[]
for p in sorted(files):
 rel=p.relative_to(W);target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target);manifest.append(dict(path=str(rel),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(dest/'specs/delivery-files.json').write_text(json.dumps(manifest,indent=2)+'\n');print('CURATED',len(manifest),sum(x['bytes'] for x in manifest))
