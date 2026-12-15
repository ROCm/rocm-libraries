# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import os,sys,json,hashlib,copy,subprocess,argparse
os.environ['GENOVERHEAD_FASTPATH']='0'
W=Path(__file__).resolve().parents[1]
repository=Path(os.environ['CONV_SOURCE_ROOT']) if 'CONV_SOURCE_ROOT' in os.environ else next(p for p in W.parents if (p/'projects/hipblaslt/tensilelite/tensilelite/KernelWriterAssembly.py').is_file())
source_root=repository/'projects/hipblaslt/tensilelite'
assert (source_root/'tensilelite/KernelWriterAssembly.py').is_file(), source_root
sys.path.insert(0,str(source_root))
from tensilelite.SolutionStructs import Solution,ProblemType
from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.Toolchain.Component import Assembler
from tensilelite.Common.Types import DebugConfig,IsaVersion
from tensilelite.Common.Capabilities import makeIsaInfoMap
isa=IsaVersion(9,5,0);assembler=Assembler(Path('/opt/rocm/llvm/bin/clang'),'4');caps=makeIsaInfoMap([isa],'/opt/rocm/llvm/bin/clang++')
p=argparse.ArgumentParser();p.add_argument('--output',default='generated');p.add_argument('--no-assemble',action='store_true');p.add_argument('--record',default='generated-records.json');a=p.parse_args();(W/a.output).mkdir(parents=True,exist_ok=True)
config=json.loads((W/'specs/config.json').read_text());rows=json.loads((W/'specs/rows.json').read_text());records=[]
for row in rows:
 if os.environ.get('CONV_LABELS') and row['label'] not in os.environ['CONV_LABELS'].split(','):continue
 if 'CONV_ALLOWED' in os.environ and not {x.split('.')[0] for x in row['mxopts']} <= set(os.environ['CONV_ALLOWED'].split(',')):continue
 if os.environ.get('CONV_ALL_OFF') == '1':row=dict(row,mxopts=[])
 for mode in [1,0]:
  c=copy.deepcopy(config);c.update(row['params']);c.update(PostLoopStoreInNll=mode,MxOpts=row['mxopts'],MxDescriptorM=1152,MxDescriptorN=128)
  c.update(matrixInstructionToMIParameters(c['MatrixInstruction'],isa,64,ProblemType(c['ProblemType'],False),[16,16,1],caps))
  sol=Solution(c,False,True,False,assembler,caps,srcName='convsk128');assert sol.get('Valid'),sol.get('RejectReason')
  k=sol.getKernels()[0];err,asm=KernelWriterAssembly(assembler,DebugConfig(printSolutionRejectionReason=True)).getSourceFileString(k);assert not err,err
  f=W/a.output/f"{row['label']}-plsin{mode}.s";f.write_text(asm)
  if not a.no_assemble:
   proc=subprocess.run(['/opt/rocm/llvm/bin/clang','-x','assembler','-target','amdgcn-amd-amdhsa','-mcpu=gfx950','-c',str(f),'-o','/tmp/convsk128-check.o'],capture_output=True,text=True);assert proc.returncode==0,proc.stderr
   link=subprocess.run(['/opt/rocm/llvm/bin/ld.lld','-shared','/tmp/convsk128-check.o','-o','/tmp/convsk128-check.hsaco'],capture_output=True,text=True);assert link.returncode==0,link.stderr
  records.append(dict(label=row['label'],mode=mode,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),params=c,macro_tile=[k['MacroTile0'],k['MacroTile1']],threads=k['NumThreads']));print(row['label'],mode,records[-1]['sha256'],flush=True)
(W/a.record).parent.mkdir(parents=True,exist_ok=True)
(W/a.record).write_text(json.dumps(records,indent=2,default=str)+'\n')
