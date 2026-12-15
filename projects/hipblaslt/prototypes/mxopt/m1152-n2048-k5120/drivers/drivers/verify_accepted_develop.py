# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
import copy, hashlib, json, os, sys
from pathlib import Path
W=Path(__file__).resolve().parents[1]; R=W.parent
root=Path(os.environ.get('MXBASE_ROOT', W/'checkout'))
expected_root=Path(os.environ.get('MXBASE_EXPECTED_ROOT', W/'checkout'))
sys.path.insert(0,str(root/'projects/hipblaslt/tensilelite'))
sys.path.append('/opt/rocm/share/hipblaslt/tensilelite')
from tensilelite.SolutionStructs import Solution, ProblemType
from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.Toolchain.Component import Assembler
from tensilelite.Common.Types import DebugConfig, IsaVersion
from tensilelite.Common.Capabilities import makeIsaInfoMap
isa=IsaVersion(9,5,0); assembler=Assembler(Path('/opt/rocm/llvm/bin/clang'),'4');caps=makeIsaInfoMap([isa],'/opt/rocm/llvm/bin/clang++')

records=[]
for case in ('m4096-n32-k1280','m8192-n32-k1280','m4096-n128-k1280','m5120-n32-k2048','m25600-n32-k6144','m1152-n32-k5120-mt16x16','m1792-n32-k5120-mt16x16','m1152-n512-k5120','m1152-n128-k5120','m1152-n32-k5120','m1792-n32-k5120'):
 data=json.loads((expected_root/'projects/hipblaslt/prototypes/mxopt'/case/'results.json').read_text());shape=data['shapes'][0]
 configs={}
 if case=='m1152-n128-k5120':
  case_drivers=expected_root/'projects/hipblaslt/prototypes/mxopt'/case/'drivers'
  base_config=json.loads((case_drivers/'specs/config.json').read_text())
  configs={r['label']:dict(base_config,**r['params'],MxOpts=r['mxopts'],MxDescriptorM=1152,MxDescriptorN=128) for r in json.loads((case_drivers/'specs/rows.json').read_text())}
 for row in shape['rows']:
  for mode in (1,0):
   c=copy.deepcopy(configs[row['label']] if configs else row['config']);c['PostLoopStoreInNll']=mode
   c['MxOpts']=[x.replace('k-loop-unroll4','k-loop-unroll') for x in c.get('MxOpts',[])]
   if len(c['MatrixInstruction'])==9:c.update(matrixInstructionToMIParameters(c['MatrixInstruction'],isa,64,ProblemType(c['ProblemType'],False),[16,16,1],caps))
   sol=Solution(c,False,True,False,assembler,caps,srcName='conv2048');assert sol.get('Valid'),(case,row['label'],mode,sol.get('RejectReason'))
   err,asm=KernelWriterAssembly(assembler,DebugConfig(printSolutionRejectionReason=True)).getSourceFileString(sol.getKernels()[0]);assert not err,err
   spec=(dict(kernel=row['kernel'] if mode else row['plsin0_kernel']) if configs else next(q for q in row['post_loop_store_in_nll'] if q['requested']==mode) if row.get('post_loop_store_in_nll') else dict(kernel=row['kernel'] if mode else row['kernel_plsin0']))
   expected=expected_root/spec['kernel'].split('/{TAG}/',1)[1]
   out=W/'verification'/os.environ.get('MXBASE_RUN','tip')/case;out.mkdir(parents=True,exist_ok=True);(out/expected.name).write_text(asm)
   record=dict(case=case,label=row['label'],mode=mode,sha256=hashlib.sha256(asm.encode()).hexdigest(),expected_sha256=hashlib.sha256(expected.read_bytes()).hexdigest(),match=asm.encode()==expected.read_bytes());records.append(record);print(json.dumps(record),flush=True)
(W/'verification'/f"{os.environ.get('MXBASE_RUN','tip')}.json").write_text(json.dumps(records,indent=2)+'\n')
assert all(x['match'] for x in records),[x for x in records if not x['match']]
print(f'PASS {len(records)} byte-identical kernels',flush=True)
