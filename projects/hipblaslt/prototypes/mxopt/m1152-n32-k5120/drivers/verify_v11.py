# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Regenerate the exact configs recorded by all accepted develop case studies."""
from pathlib import Path
import os,sys,json,copy,hashlib,subprocess as sp
W=Path(__file__).resolve().parents[1];root=Path(os.environ.get('CONV_SOURCE_ROOT',W/'checkout'));expected=Path(os.environ.get('CONV_EXPECTED_ROOT',W/'evidence/v11-reference'));out=Path(os.environ.get('CONV_VERIFY_OUT',W/'verification/v11'));out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/'projects/hipblaslt/tensilelite'))
from tensilelite.SolutionStructs import Solution,ProblemType
from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.Toolchain.Component import Assembler
from tensilelite.Common.Types import DebugConfig,IsaVersion
from tensilelite.Common.Capabilities import makeIsaInfoMap
isa=IsaVersion(9,5,0);assembler=Assembler(Path('/opt/rocm/llvm/bin/clang'),'4');caps=makeIsaInfoMap([isa],'/opt/rocm/llvm/bin/clang++');records=[]
allowed=set(os.environ['CONV_ALLOWED'].split(',')) if 'CONV_ALLOWED' in os.environ else None
for artifact in sorted((expected/'projects/hipblaslt/prototypes/mxopt').glob('*/results.json')):
 d=json.loads(artifact.read_text())
 for shape in d['shapes']:
  for row in shape['rows']:
   
   if 'config' not in row:continue
   config=row['config'];config=copy.deepcopy(config);config['MxOpts']=[x.replace('k-loop-unroll4','k-loop-unroll') for x in config['MxOpts']];opts=config['MxOpts']
   if allowed is not None and not {x.split('.')[0].replace('k-loop-unroll4','k-loop-unroll') for x in opts}<=allowed:continue
   for mode in [1,0]:
    c=copy.deepcopy(config);c['PostLoopStoreInNll']=mode
    c.update(matrixInstructionToMIParameters(c['MatrixInstruction'],isa,64,ProblemType(c['ProblemType'],False),[16,16,1],caps))
    sol=Solution(c,False,True,False,assembler,caps,srcName='verify-v11');assert sol.get('Valid'),sol.get('RejectReason')
    err,asm=KernelWriterAssembly(assembler,DebugConfig()).getSourceFileString(sol.getKernels()[0]);assert not err
    ref=artifact.parent/'kernels/generated'/f'{row["label"]}-plsin{mode}.s';p=out/artifact.parent.name/ref.name;p.parent.mkdir(exist_ok=True);p.write_text(asm)
    r=dict(case=artifact.parent.name,label=row['label'],mode=mode,sha256=hashlib.sha256(asm.encode()).hexdigest(),expected_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),match=asm.encode()==ref.read_bytes());records.append(r);print(json.dumps(r),flush=True)
(out/'records.json').write_text(json.dumps(records,indent=2)+'\n');assert all(r['match'] for r in records);print('V11_IDENTICAL',len(records),flush=True)
