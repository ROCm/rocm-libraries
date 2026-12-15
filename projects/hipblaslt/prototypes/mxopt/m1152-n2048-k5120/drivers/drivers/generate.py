# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Generate MT128x96 rows directly through the pinned TensileLite writer."""
from pathlib import Path
import os,sys,json,copy,hashlib,subprocess
os.environ['GENOVERHEAD_FASTPATH']='0'
W=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(os.environ.get('CONV_SOURCE_ROOT', next((p for p in W.parents if (p/'projects/hipblaslt/tensilelite/tensilelite/KernelWriterAssembly.py').is_file()), W/'checkout')))/'projects/hipblaslt/tensilelite'))
sys.path.append('/opt/rocm/share/hipblaslt/tensilelite')
from tensilelite.SolutionStructs import Solution,ProblemType
from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.Toolchain.Component import Assembler
from tensilelite.Common.Types import DebugConfig,IsaVersion
from tensilelite.Common.Capabilities import makeIsaInfoMap
isa=IsaVersion(9,5,0); assembler=Assembler(Path('/opt/rocm/llvm/bin/clang'),'4');caps=makeIsaInfoMap([isa],'/opt/rocm/llvm/bin/clang++')
rows=json.loads((W/'specs/chain.json').read_text()) if (W/'specs/chain.json').exists() else [dict(label='base',mxopts=[],params={})]
if os.environ.get('CONV_PARAMETER_ONLY') == '1': rows=[r for r in rows if r['label'] in ('tuned','store_hint')]
if os.environ.get('CONV_ALL_OFF') == '1': rows=[dict(r,mxopts=[]) for r in rows]
if 'CONV_LAST' in os.environ: rows=rows[:int(os.environ['CONV_LAST'])+1]
if 'CONV_ALLOWED' in os.environ:
 allowed=set(os.environ['CONV_ALLOWED'].split(',')); rows=[r for r in rows if {x.split('.')[0] for x in r['mxopts']} <= allowed]
records=[]
for M in (1152,):
 config=json.loads((W/'specs/config.json').read_text())
 for row in rows:
  config.update(row['params'])
  if os.environ.get('CONV_ONLY') and row['label'] not in os.environ['CONV_ONLY'].split(','): continue
  if 'AIHPBLAS-5999-compact-scales.n2048' in row['mxopts']:
   config['ProblemType']=copy.deepcopy(config['ProblemType']); config['ProblemType']['MXBlockFreeA']=32
  for mode in (1,0):
   c=copy.deepcopy(config);c.update(PostLoopStoreInNll=mode,MxOpts=row['mxopts'],MxDescriptorM=M,MxDescriptorN=2048)
   if os.environ.get('CONV_AFC') == '1':c['ActivationFuncCall']=True
   c.update(matrixInstructionToMIParameters(c['MatrixInstruction'],isa,64,ProblemType(c['ProblemType'],False),[16,16,1],caps))
   sol=Solution(c,False,True,False,assembler,caps,srcName='convmt16');assert sol.get('Valid'),sol.get('RejectReason')
   err,asm=KernelWriterAssembly(assembler,DebugConfig(printSolutionRejectionReason=True)).getSourceFileString(sol.getKernels()[0]);assert not err,err
   out=W/os.environ.get('CONV_OUTPUT','generated');out.mkdir(parents=True,exist_ok=True);path=out/f"{row['label']}-plsin{mode}.s";path.write_text(asm)
   subprocess.run(['/opt/rocm/llvm/bin/clang','-x','assembler','-target','amdgcn-amd-amdhsa','-mcpu=gfx950','-c',str(path),'-o','/tmp/convmt16-check.o'],check=True,capture_output=True)
   records.append(dict(M=M,label=row['label'],mode=mode,resolved_mode=sol.get('PostLoopStoreInNll'),sha256=hashlib.sha256(asm.encode()).hexdigest(),params=c))
   print(M,row['label'],mode,records[-1]['sha256'],flush=True)
(W/'evidence'/os.environ.get('CONV_RECORD','generation.json')).write_text(json.dumps(records,indent=2,default=str)+'\n')
