"""No timing: verify the framework loads only native ROCm files from the full CI prefix."""
from pathlib import Path
import json,subprocess,hashlib,sys,importlib.metadata
W=Path('/workspace');record=dict(python=sys.version,checks={},versions={})
try:
 import torch
 record['versions'].update(torch=torch.__version__,torch_hip=torch.version.hip)
 record['checks']['gpu_visible']=torch.cuda.device_count()==1
 x=torch.ones(8,device='cuda');assert x.sum().item()==8
 record['checks']['gpu_tensor']=True
 import rocm_sdk
 record['versions']['rocm_python']=rocm_sdk.__version__
 paths=[]
 for line in Path('/proc/self/maps').read_text().splitlines():
  if '/' not in line:continue
  p=Path(line.split()[-1])
  if p.exists() and (str(p).startswith('/opt/rocm') or '_rocm_sdk' in str(p)):
   resolved=p.resolve();assert resolved.is_relative_to(Path('/opt/rocm')),resolved
   paths.append(str(resolved))
 record['mapped_ci_libraries']=sorted(set(paths))
 for name in ['libamdhip64.so','libhipblaslt.so']:
  p=Path('/opt/rocm/lib')/name
  with p.open('rb') as f:record[name+'_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
 p=Path(torch.__file__).parent/'lib/libtorch_hip.so'
 if not p.exists():p=Path(torch.__file__).parent/'lib/libtorch_cuda.so'
 r=subprocess.run(['ldd',str(p)],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);record['ldd']=r.stdout
 assert 'not found' not in r.stdout,r.stdout
 assert not Path('/opt/rocm-7.2.3').exists()
 record['checks']['old_rocm_absent']=True;record['pass']=True
except Exception as e:
 import traceback
 record.update(pass_=False,error=repr(e),traceback=traceback.format_exc());print(record['traceback'],flush=True)
(W/'results/torch-smoke-gpu3.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2),flush=True)
if not record.get('pass'):raise SystemExit(1)
