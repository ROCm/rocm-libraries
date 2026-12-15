"""Record source revisions and exact working-tree content without GPU initialization."""
from pathlib import Path
import json,hashlib,subprocess as sp,time
W=Path(__file__).resolve().parents[1]
def git(p,args):
 r=sp.run(['git','-C',str(p),*args],text=True,capture_output=True);return dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
def source(p):
 files=[]
 for q in p.rglob('*'):
  if q.is_file() and not any(x in q.parts for x in ['.git','__pycache__']):
   files.append(dict(path=str(q.relative_to(p)),bytes=q.stat().st_size,sha256=hashlib.sha256(q.read_bytes()).hexdigest()))
 files.sort(key=lambda r:r['path']);return dict(root=str(p),head=git(p,['rev-parse','HEAD']),status=git(p,['status','--porcelain=v1','--untracked-files=all']),diff=git(p,['diff','HEAD','--binary']),files=files,tree_manifest_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
d=dict(utc=time.time(),aiter=source(Path('/env/sources/aiter')),asmlab=source(W/'asmlab'),task_harness=source(W/'patches'))
(W/'specs/source-provenance.json').write_text(json.dumps(d,indent=2)+'\n');print('SOURCE_PROVENANCE_RECORDED',flush=True)
