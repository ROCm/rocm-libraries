"""Populate only the full pinned CI ROCm prefix, backed by task-owned tmpfs."""
from pathlib import Path
import hashlib,json,sys,subprocess
W=Path('/workspace');sys.path.insert(0,'/env/therock-tools')
from _therock_utils.artifacts import ArtifactPopulator
records=json.loads((W/'results/full-ci-download-checksums.json').read_text())
archives=[]
for r in records:
 p=W/'environment/artifacts'/r['name']
 with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha256'],p
 archives.append(p)
assert not Path('/opt/rocm-7.2.3').exists()
P=Path('/opt/rocm');assert P.is_dir() and not P.is_symlink()
ArtifactPopulator(output_path=P,flatten=True)(*archives)
expected=json.loads((W/'results/full-ci-file-manifest.json').read_text())
for n,h in expected['files'].items():
 with (P/n).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,n
for n,target in expected['symlinks'].items():assert str((P/n).readlink())==target,(n,target)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
r=dict(ci_run=46930039836,therock='38faae63e02b7050279a6897528409631a50b700',rocm='10.3.0.dev0',prefix='/opt/rocm',archives=len(records),installed_files=len(expected['files']),manifest_sha256=sha(W/'results/full-ci-file-manifest.json'),libamdhip64_sha256=sha(P/'lib/libamdhip64.so'),libhipblaslt_sha256=sha(P/'lib/libhipblaslt.so'),versions={})
for label,cmd in [('hipcc',['/opt/rocm/bin/hipcc','--version']),('clang',['/opt/rocm/llvm/bin/clang','--version'])]:
 o=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);r['versions'][label]=dict(returncode=o.returncode,output=o.stdout)
(W/'results/full-ci-install-audit.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2),flush=True)
