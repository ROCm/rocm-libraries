"""Use the shipped CI TensileLite generator to change wave layout or store vector width of the selected generated tile."""
from pathlib import Path
import sys,json,hashlib,argparse
sys.path.insert(0,'/opt/rocm/share/hipblaslt/tensilelite')
from tensilelite.SolutionStructs import Solution,ProblemType
from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.Toolchain.Component import Assembler
from tensilelite.Common.Types import DebugConfig,IsaVersion
from tensilelite.Common.Capabilities import makeIsaInfoMap
p=argparse.ArgumentParser();p.add_argument('--name',default='eightwave');p.add_argument('--waves',choices=['2x2','2x4','4x2'],default='2x4');p.add_argument('--svw',type=int,default=4);p.add_argument('--remap',type=int,default=0);p.add_argument('--lean',action='store_true');p.add_argument('--override',action='append',default=[]);p.add_argument('--directory',default='largen1');p.add_argument('--tile',choices=['256x256','128x256','256x128','128x128'],default='256x256');a=p.parse_args();W=Path(__file__).resolve().parents[1]
isa=IsaVersion(9,5,0);assembler=Assembler(Path('/opt/rocm/llvm/bin/clang'),'4');caps=makeIsaInfoMap([isa],'/opt/rocm/llvm/bin/clang++')
g0,g1=map(int,a.waves.split('x'));mt0,mt1=map(int,a.tile.split('x'));config=dict(ISA=[9,5,0],KernelLanguage='Assembly',CodeObjectVersion='4',ProblemType=dict(OperationType='GEMM',DataType='F8',DestDataType='B',ComputeDataType='S',TransposeA=True,TransposeB=False,HighPrecisionAccumulate=True,UseBeta=True,Batched=True,StridedBatched=True,UseBias=1,UseScaleAB='Scalar',UseScaleAlphaVec=1,ActivationType='hipblaslt_all',ActivationComputeDataType='S',SupportUserArgs=True,MXBlockA=32,MXBlockB=32,MXBlockFreeA=1,MXBlockFreeB=1,DataTypeMXSA='E8',DataTypeMXSB='E8'),MatrixInstruction=[16,16,128,1,1,mt0//16//g0,mt1//16//g1,g0,g1],DepthU=128,UseSubtileImpl=True,SourceSwap=False,TileProcessingStrategy='StreamK',WorkAssignment='StaticGrid',UniformSummationOrder=False,GlobalSplitU=0,DirectToLdsA=True,DirectToLdsB=True,DirectToVgprA=False,DirectToVgprB=False,PrefetchGlobalRead=2,PrefetchLocalRead=0,UnrollMajorLDSA=True,UnrollMajorLDSB=True,GlobalReadVectorWidthA=16,GlobalReadVectorWidthB=16,StoreVectorWidth=a.svw,StoreRemapVectorWidth=a.remap,ScheduleIterAlg=3,WorkGroupMapping=0,NonTemporalA=0,NonTemporalB=0,NonTemporalC=0,NonTemporalD=0,AssertSummationElementMultiple=32,WavefrontSize=64)
if a.lean:config['ProblemType'].update(UseBeta=False,UseBias=0,UseScaleAB='None',UseScaleAlphaVec=0,ActivationType='none')
for item in a.override:
 key,value=item.split('=',1);config[key]=json.loads(value)
D=W/'kernels'/a.directory/'generated';D.mkdir(parents=True,exist_ok=True);(D/(a.name+'-config.json')).write_text(json.dumps(config,indent=2)+'\n')
config.update(matrixInstructionToMIParameters(config['MatrixInstruction'],isa,64,ProblemType(config['ProblemType'],False),[16,16,1],caps))
s=Solution(config,False,True,False,assembler,caps,srcName='casefix '+a.name)
print('GENERATED_SOLUTION',a.name,s.get('Valid'),s.get('RejectReason'),{k:s.get(k) for k in ['MacroTile0','MacroTile1','NumThreads','MIWaveTile','MIWaveGroup','StoreVectorWidth','TileProcessingStrategy','WorkAssignment']},flush=True)
assert s['Valid']
k=s.getKernels()[0];writer=KernelWriterAssembly(assembler,DebugConfig(printSolutionRejectionReason=True));err,text=writer.getSourceFileString(k);assert not err,(err,text[:3000])
f=D/(a.name+'.s');f.write_text(text)
def serial(x):
 if hasattr(x,'toChar'):return x.toChar()
 if hasattr(x,'_state'):return serial(x._state)
 if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [serial(v) for v in x]
 if isinstance(x,(str,int,float,bool)) or x is None:return x
 return str(x)
(D/(a.name+'-state.json')).write_text(json.dumps(serial(s._state),indent=2)+'\n');(D/(a.name+'-provenance.json')).write_text(json.dumps(dict(config=config,source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),generator_root='/opt/rocm/share/hipblaslt/tensilelite',baseline_solution_index=45066,baseline_tile=[256,256,128],specialized_epilogue=a.lean,specialization_requires=dict(beta=0,bias_pointer=0,scaleA_pointer=0,scaleB_pointer=0,scale_alpha_vector_pointer=0,activation='none') if a.lean else None,goal='Match FlyDSL wave layout or whole-line output stores using existing generated-kernel parameters; retain the generated K loop and epilogue.'),indent=2)+'\n');print('GENERATED_SOURCE',f,hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
