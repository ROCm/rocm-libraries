"""Download and verify every generic/gfx950 component archive from the pinned CI run."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,urllib.request,shutil,sys
W=Path(__file__).resolve().parents[1]
D=W/'environment/artifacts';D.mkdir(parents=True,exist_ok=True)
items=json.loads((W/'specs/ci-selected-artifacts.json').read_text())
base='https://therock-ci-artifacts-external.s3.amazonaws.com/'
def fetch(row):
 name=row['key'].split('/')[-1];dest=D/name
 url=base+row['key'];sha_url=url+'.sha256sum'
 expected=urllib.request.urlopen(sha_url,timeout=60).read().decode().split()[0]
 (D/(name+'.sha256sum')).write_text(expected+'  '+name+'\n')
 if not dest.exists() or dest.stat().st_size!=row['size']:
  with urllib.request.urlopen(url,timeout=120) as src,(D/(name+'.part')).open('wb') as out:shutil.copyfileobj(src,out)
  (D/(name+'.part')).rename(dest)
 with dest.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
 assert actual==expected,(name,actual,expected)
 print('VERIFIED',name,dest.stat().st_size,flush=True)
 return dict(url=url,sha256sum_url=sha_url,sha256=actual,size_bytes=dest.stat().st_size,name=name)
with ThreadPoolExecutor(max_workers=8) as pool:records=list(pool.map(fetch,items))
(W/'results/full-ci-download-checksums.json').write_text(json.dumps(records,indent=2)+'\n')
url=base+'ROCm-rocm-libraries/46930039836-linux/manifests/therock_manifest.json'
(D/'therock_manifest.json').write_bytes(urllib.request.urlopen(url).read())
print('ALL_ARCHIVES_VERIFIED',len(records),flush=True)

# Download the selected prebuilt framework wheel into this same task.
r=json.loads((W/'specs/selected-torch-wheel.json').read_text())
d=W/'environment/wheels';d.mkdir(parents=True,exist_ok=True)
from urllib.parse import unquote
p=d/unquote(r['url'].split('/')[-1])
if not p.exists():
 with urllib.request.urlopen(r['url'],timeout=120) as src,p.open('wb') as out:shutil.copyfileobj(src,out)
with p.open('rb') as stream:r['sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
(W/'results/torch-wheel.json').write_text(json.dumps(r,indent=2)+'\n')
