#!/usr/bin/env python3
import os,sys,json,hashlib
from pathlib import Path
root=Path(sys.argv[1]);sys.path.insert(0,str(root/'workspace/checkout/projects/hipblaslt/tensilelite'))
from tensilelite.LibraryIO import parseLibraryLogicFile
from tensilelite.Common.Capabilities import makeIsaInfoMap
from tensilelite.Common.Types import DebugConfig,IsaVersion
from tensilelite.Toolchain.Component import Assembler
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
isa=IsaVersion(9,5,0);asm=Assembler(root/'prefix/llvm/bin/clang','4');caps=makeIsaInfoMap([isa],str(root/'prefix/llvm/bin/clang++'));results=[]
for case in sorted((root/'workspace/libraries').glob('*/generation.json')):
 gens=json.loads(case.read_text());by_index={g['row']*2+1-g['mode']:g for g in gens}
 for logic in sorted((case.parent/'logic').glob('*.yaml')):
  data=parseLibraryLogicFile(str(logic),asm,False,True,False,caps,True)
  for sol in data[3]:
   g=by_index[sol['SolutionIndex']];e,source=KernelWriterAssembly(asm,DebugConfig()).getSourceFileString(sol.getKernels()[0]);digest=hashlib.sha256(source.encode()).hexdigest()
   r=dict(case=g['case'],row=g['row'],mode=g['mode'],accepted_sha256=g['accepted_sha256'],normal_sha256=digest,identical=e==0 and digest==g['accepted_sha256']);results.append(r)
   if not r['identical']:print('ROUNDTRIP_MISMATCH',r,flush=True)
summary=dict(rows=len(results),identical=sum(r['identical'] for r in results),pass_=len(results)==484 and all(r['identical'] for r in results),records=results)
(root/'cpu-roundtrip.json').write_text(json.dumps(summary,indent=2)+'\n');print('ROUNDTRIP',summary['rows'],summary['identical'],summary['pass_'],flush=True)
