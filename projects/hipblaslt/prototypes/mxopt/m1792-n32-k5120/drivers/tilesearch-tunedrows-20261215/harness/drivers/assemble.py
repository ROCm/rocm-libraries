# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import concurrent.futures,subprocess,json,sys,time
W=Path(__file__).resolve().parents[1];sys.path.insert(0,str(W/'patches'));import hazscan
out=W/'results/assembly.jsonl';done={}
if out.exists():done={r['sha256']:r for r in map(json.loads,out.read_text().splitlines())}
def check(p):
 h=p.stem;obj=W/'results'/f'{h}.o';r=subprocess.run(['/opt/rocm/llvm/bin/clang','-x','assembler','-target','amdgcn-amd-amdhsa','-mcpu=gfx950','-mcode-object-version=4','-c',str(p),'-o',str(obj)],capture_output=True,text=True);obj.unlink(missing_ok=True)
 return dict(sha256=h,source=str(p.relative_to(W)),rc=r.returncode,diagnostic=r.stderr,hazards=hazscan.scan(p))
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool,out.open('a',buffering=1) as f:
 for i,r in enumerate(pool.map(check,[p for p in (W/'kernels').glob('*.s') if p.stem not in done])):
  f.write(json.dumps(r)+'\n')
  if i%100==0:print(i,flush=True)
print('ASSEMBLY_DONE',flush=True)
