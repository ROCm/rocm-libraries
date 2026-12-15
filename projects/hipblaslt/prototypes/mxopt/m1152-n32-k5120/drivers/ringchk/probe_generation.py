# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
import copy,hashlib,json,os,sys,traceback,subprocess,io,contextlib
from pathlib import Path
W=Path(__import__('os').environ.get('PSSPLIT_GENERATION_ROOT',str(Path(__file__).resolve().parents[1])))
root=Path(sys.argv[1]);run=sys.argv[2];off=sys.argv[3]=='off'
os.environ['GENOVERHEAD_FASTPATH']='0'
sys.path.insert(0,str(root/'projects/hipblaslt/tensilelite'))
from tensilelite.SolutionStructs import Solution,ProblemType
from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.Toolchain.Component import Assembler
from tensilelite.Common.Types import DebugConfig,IsaVersion
from tensilelite.Common.Capabilities import makeIsaInfoMap
isa=IsaVersion(9,5,0);assembler=Assembler(Path('/opt/rocm/llvm/bin/clang'),'4');caps=makeIsaInfoMap([isa],'/opt/rocm/llvm/bin/clang++')
output=W/'generation'/run;output.mkdir(parents=True,exist_ok=True)
cache={};records=[]
for r in json.loads(Path(os.environ.get('DEVPORT_SPEC_FILE',str(W/'specs/accepted.json'))).read_text()):
 if os.environ.get('DEVPORT_CASE_FILTER') and r['case']!=os.environ['DEVPORT_CASE_FILTER']:continue
 if not off and r['kind']!='accepted':continue
 c=copy.deepcopy(r['config'])
 if off:
  for key in ['MxOpts','MxDescriptorM','MxDescriptorN']:c.pop(key,None)
  c['ProblemType']['MXBlockFreeA']=1
 key=hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
 rr={k:v for k,v in r.items() if k!='config'};rr.update(config_sha256=key)
 if key not in cache:
  result={}
  try:
   cc=copy.deepcopy(c)
   if len(cc['MatrixInstruction']) == 9:cc.update(matrixInstructionToMIParameters(cc['MatrixInstruction'],isa,64,ProblemType(cc['ProblemType'],False),[16,16,1],caps))
   capture=io.StringIO()
   with contextlib.redirect_stdout(capture):
    s=Solution(cc,False,True,False,assembler,caps,srcName='devport')
   result['generation_diagnostics']=capture.getvalue()
   result['resolved']={k:s.get(k) for k in ['PostLoopStoreInNll','_PostLoopStoreInNll','MIArchVgpr','MacroTile0','MacroTile1','DepthU','NumThreads','MXScaleVgprInterleave','WorkGroupMappingXCC','TileProcessingStrategy','UniformSummationOrder']}
   if not s.get('Valid'):result.update(status='rejected',error=str(s.get('RejectReason')) if s.get('RejectReason') else result['generation_diagnostics'].strip())
   else:
    error=0; asm=KernelWriterAssembly(assembler,DebugConfig(printSolutionRejectionReason=True))._getKernelSource(s.getKernels()[0])
    if error:result.update(status='failed',error=str(error))
    else:
     p=output/(r['case']+'--'+r['label']+'--plsin'+str(r['mode'])+'.s');p.write_text(asm);result.update(status='generates',kernel=str(p.relative_to(W)),sha256=hashlib.sha256(asm.encode()).hexdigest())
     result['symbol']=next((l.strip().split()[1] for l in asm.splitlines() if l.strip().startswith('.amdgpu_hsa_kernel ')),None)
     check=subprocess.run(['/opt/rocm/llvm/bin/clang','-x','assembler','-target','amdgcn-amd-amdhsa','-mcpu=gfx950','-c',str(p),'-o',str(output/'assemble-check.o')],capture_output=True,text=True)
     result['assemble_ok']=check.returncode==0
     if check.returncode:result['assemble_error']=check.stderr[-4000:]
  except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
  cache[key]=result
 rr.update(cache[key]);rr['original_kernel']=r.get('kernel');rr['original_sha256']=r.get('sha256');records.append(rr)
 print(json.dumps({k:rr.get(k) for k in ['case','label','mode','status','error','assemble_ok']}),flush=True)
 (output/'records.json').write_text(json.dumps(records,indent=2)+'\n')
print('COMPLETE',run,len(records),'distinct',len(cache),flush=True)
