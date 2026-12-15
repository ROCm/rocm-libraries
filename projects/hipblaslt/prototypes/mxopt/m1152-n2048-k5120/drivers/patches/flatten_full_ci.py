"""Flatten the complete checksum-verified CI artifact set with pinned TheRock tools."""
from pathlib import Path
import hashlib,json,sys
W=Path(__file__).resolve().parents[1]
T=W.parents[1]/'round7/env/therock-tools'
sys.path.insert(0,str(T))
from _therock_utils.artifacts import ArtifactPopulator
from _therock_utils.archive_util import open_archive_for_read
records=json.loads((W/'results/full-ci-download-checksums.json').read_text())
inputs=[]
for r in records:
 p=W/'environment/artifacts'/r['name']
 with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha256']
 with open_archive_for_read(p) as tf:
  first=tf.next();assert first.name=='artifact_manifest.txt'
  roots=tf.extractfile(first).read().decode().splitlines()
 r['artifact_roots']=roots
 inputs.append(p)
ArtifactPopulator(output_path=W/'environment/rocm-ci',flatten=True)(*inputs)
(W/'results/full-ci-flatten-inputs.json').write_text(json.dumps(records,indent=2)+'\n')
files={};symlinks={};total=0
for p in sorted((W/'environment/rocm-ci').rglob('*')):
 key=str(p.relative_to(W/'environment/rocm-ci'))
 if p.is_symlink():symlinks[key]=str(p.readlink())
 elif p.is_file():
  with p.open('rb') as f:files[key]=hashlib.file_digest(f,'sha256').hexdigest()
  total+=p.stat().st_size
record=dict(files=files,symlinks=symlinks,regular_file_bytes=total,archives=len(records),tools_files={n:hashlib.sha256((T/n).read_bytes()).hexdigest() for n in ['_therock_utils/artifacts.py','_therock_utils/archive_util.py','_therock_utils/pattern_match.py']})
(W/'results/full-ci-file-manifest.json').write_text(json.dumps(record,indent=2)+'\n')
print('FLATTENED',len(records),'archives',len(files),'files',total,'bytes',flush=True)
