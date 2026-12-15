# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Stock develop Solution legality first; successful sources are never edited."""
from pathlib import Path
import sys,os,json,copy,contextlib,io,traceback,hashlib,subprocess,time
W=Path(__file__).resolve().parents[1];S=Path(os.environ.get('TILESEARCH_SOURCE_ROOT',str(W)));sys.path.insert(0,str(W.parent/'tilesearch/rocisa-develop'));sys.path.insert(0,str(Path(os.environ.get('BASEREQ_GENERATOR_ROOT',str(W/'checkout')))/'projects/hipblaslt/tensilelite'))
os.environ['GENOVERHEAD_FASTPATH']='0'
from tensilelite.SolutionStructs import Solution,ProblemType
from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.Toolchain.Component import Assembler
from tensilelite.Common.Types import DebugConfig,IsaVersion
from tensilelite.Common.Capabilities import makeIsaInfoMap
isa=IsaVersion(9,5,0);assembler=Assembler(Path('/opt/rocm/llvm/bin/clang'),'4');caps=makeIsaInfoMap([isa],'/opt/rocm/llvm/bin/clang++')
def serial(x):
 if hasattr(x,'toChar'):return x.toChar()
 if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [serial(v) for v in x]
 if isinstance(x,(str,int,float,bool)) or x is None:return x
 return str(x)
tag=sys.argv[1];rows=json.loads((W/'specs'/f'{tag}-candidates.json').read_text());out=W/'results'/f'{tag}-generation.jsonl';done={}
if out.exists():
 for l in out.read_text().splitlines():
  r=json.loads(l);done[r['id']]=r
start=time.monotonic()
with out.open('a',buffering=1) as f:
 for idx,row in enumerate(rows):
  if row['id'] in done:continue
  r={k:v for k,v in row.items() if k!='config'};c=copy.deepcopy(row['config']);buf=io.StringIO()
  try:
   with contextlib.redirect_stdout(buf),contextlib.redirect_stderr(buf):
    c.update(matrixInstructionToMIParameters(c['MatrixInstruction'],isa,64,ProblemType(c['ProblemType'],False),[16,16,c['LocalSplitU']],caps));s=Solution(c,False,True,False,assembler,caps,srcName='tilesearch')
    r['valid']=bool(s.get('Valid'));r['reason']=serial(s.get('RejectReason'));r['resolved']={k:serial(s.get(k)) for k in ['MacroTile0','MacroTile1','MIWaveTile','MIWaveGroup','NumThreads','DepthU','LocalSplitU','PrefetchGlobalRead','PrefetchLocalRead','TileProcessingStrategy','GlobalSplitU','UniformSummationOrder','WorkGroupMapping','WorkGroupMappingXCC','PostLoopStoreInNll','ActivationFuncCall']}
    if r['valid'] and c['GlobalSplitU']<=1:
     err,asm=KernelWriterAssembly(assembler,DebugConfig(printSolutionRejectionReason=True)).getSourceFileString(s.getKernels()[0]);r['writer_error']=err
     if not err:
      h=hashlib.sha256(asm.encode()).hexdigest();p=W/'kernels'/f'{h}.s';p.parent.mkdir(exist_ok=True);p.write_text(asm);r.update(source=str(p.relative_to(W)),source_sha256=h)
     else:r['writer_diagnostic']=asm[:4000]
    elif r['valid']:r['not_generated']='Multi-buffer GSU>1 needs a reducer; legality-only probe.'
  except (Exception,SystemExit) as e:r.update(exception=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
  r['diagnostic']=buf.getvalue();f.write(json.dumps(r)+'\n')
  if idx%50==0:print(tag,idx,'elapsed',round(time.monotonic()-start,1),flush=True)
print('GENERATION_DONE',tag,len(rows),'elapsed',time.monotonic()-start,flush=True)
