"""Archive this task's reports, replay evidence and actual hazard modifications for transfer."""
from pathlib import Path
import tarfile,sys,json,hashlib,shutil,time,io,re
W=Path(__file__).resolve().parents[1];label=sys.argv[1];assert shutil.disk_usage('/').free>=100*2**30
files=set()
for base in ['specs','results/validation','patches','kernels/largen1','kernels/largen2','deliveries']:
 p=W/base
 if p.exists():files.update(q for q in p.rglob('*') if q.is_file() and q.suffix in ['.json','.jsonl','.s','.log','.py','.sh','.md'] or (q.is_file() and q.name.startswith('Dockerfile')))
# Export only our actual modifications referenced by the active validated manifests.
for name in ['status-manifest.json','chain-manifest.json']:
 for row in json.loads((W/'specs'/name).read_text()):
  for v in row['variants']:
   if v.get('not_remeasured'):continue
   code=v['spec'].split('=',1)[1].split(':')[1]
   if code.startswith('/workspace/kernels/'):
    p=W/code.removeprefix('/workspace/')
    assert p.is_file(),str(p)
    files.add(p)
for p in (W/'results').glob('*'):
 if p.is_file() and p.suffix in ['.json','.log'] and not p.name.startswith(('transfer-','step0-export')) and p.name!='full-ci-file-manifest.json':files.add(p)
for name in ['README.md','STATUS.md','ENVIRONMENT.md','RESULTS.md','status-table.json','results.json']:
 p=W/name
 if p.is_file():files.add(p)
for p in (W/'asmlab').rglob('*'):
 if p.is_file() and '.git' not in p.parts and (p.suffix in ['.py','.cpp','.h','.md','.sh'] or p.name in ['CMakeLists.txt','LICENSE']):files.add(p)
# Retain capture metadata and its file hashes; raw tensors stay in the task-owned tmpfs.
capfiles=list((W/'results/cap').rglob('*.json'));files.update(capfiles)
snapshots={}
for p in sorted(files):
 if re.search(r'-(?:std|long)-r[1-6]\.json$',p.name):
  g=p.with_name(p.stem+'-gate.json')
  if not g.exists() or not json.loads(g.read_text()).get('pass_'):continue
 snapshots[p]=p.read_bytes()
manifest=[dict(path=str(p.relative_to(W)),bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for p,b in snapshots.items()]
mp=W/'results'/('transfer-artifact-manifest-'+label+'.json');mp.write_text(json.dumps(dict(utc=time.time(),files=manifest),indent=2)+'\n');snapshots[mp]=mp.read_bytes()
output=W/'results'/('transfer-'+label+'.tar.gz')
with tarfile.open(output,'w:gz') as t:
 for p,b in snapshots.items():
  info=tarfile.TarInfo(str(p.relative_to(W)));info.size=len(b);info.mode=0o644;info.mtime=int(time.time());t.addfile(info,io.BytesIO(b))
print('EXPORTED',output.name,output.stat().st_size,'files',len(snapshots),flush=True)
