# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only warming of the existing assembly cache; flags and bytes match lab.assemble."""
from pathlib import Path
import concurrent.futures,hashlib,json,os,re,subprocess as sp,sys,tempfile
A=Path('/sweep');W=Path('/workspace');cache=W/'results/build';cache.mkdir(exist_ok=True)
tmp=W/'results/precompiletmp';tmp.mkdir(exist_ok=True)
def compile_source(p,force=False):
 src=p.read_bytes();tid=re.search(rb'^\s*\.amdgcn_target\s+"([^"]+)"',src,re.M);triple=tid.group(1).decode().rsplit('-',1)[0].rstrip('-') if tid else 'amdgcn-amd-amdhsa';flags=['-x','assembler','-target',triple,'-mcpu=gfx950']
 if not re.search(rb'^\s*\.amdhsa_code_object_version',src,re.M):flags.append('-mcode-object-version=4')
 key=hashlib.sha256(src+' '.join(flags).encode()).hexdigest()[:16];name=f'{p.stem}.{key}.hsaco';dst=cache/name
 if dst.exists() and not force:return dict(source=p.stem,file=name,cached=True,hsaco_sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
 with tempfile.TemporaryDirectory(dir=tmp) as d:
  obj=Path(d)/'k.o';out=Path(d)/'k.hsaco';sp.run(['/opt/rocm/llvm/bin/clang',*flags,'-c',str(p),'-o',str(obj)],check=True,capture_output=True);sp.run(['/opt/rocm/llvm/bin/ld.lld','-shared',str(obj),'-o',str(out)],check=True,capture_output=True)
  h=hashlib.sha256(out.read_bytes()).hexdigest();os.replace(out,dst)
 return dict(source=p.stem,file=name,cached=False,hsaco_sha256=h)
# Known runtime source/code-object pair: proves the CPU-only route emits identical bytes.
test=compile_source(A/'kernels/7f121ce8ab878410bb36234c6b00ab36ec5ef445ca3c34d3a4478ad6c70b4ece.s',True);assert test['hsaco_sha256']=='7e78e036b3cc63525801e28b5d024a62f6c108e49cdc2bf99c4764e2eb797c01',test
(W/'results/precompile-test.json').write_text(json.dumps(test,indent=2)+'\n')
tags=sys.argv[1:] or json.loads((W/'specs/assigned-shapes.json').read_text());sources=set()
for tag in tags:
 for r in map(json.loads,(A/'results'/f'{tag}-generation.jsonl').read_text().splitlines()):
  if r.get('source'):sources.add(A/r['source'])
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool,(W/'results/precompile.jsonl').open('w',buffering=1) as out:
 for i,r in enumerate(pool.map(compile_source,sorted(sources))):
  out.write(json.dumps(r)+'\n')
  if i%100==0:print('PRECOMPILED',i,len(sources),flush=True)
print('PRECOMPILE_DONE',len(sources),flush=True)
