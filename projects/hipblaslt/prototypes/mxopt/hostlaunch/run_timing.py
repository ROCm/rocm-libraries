#!/usr/bin/env python3
"""Complete solution-index calls in the mandatory paired graph timer."""
import os,json,sys,time,statistics,ctypes,hashlib
from pathlib import Path
import overlay_sdk
import torch,fixture
from monitor import Monitor
import aiter
from aiter.ops.shuffle import shuffle_weight,shuffle_scale
root=Path(sys.argv[1]);case=sys.argv[2];order=int(sys.argv[3]);phase=sys.argv[4]
ctypes.CDLL(None).asmlab_arm(0)
fixture.setup_environment();aiter.hipb_create_extension()
groups=json.loads((root/'workspace/libraries'/case/'indices.json').read_text())
if phase=='controls':groups=[g for g in groups if g['row'] in (0,1,max(g['row'] for g in groups))]
else:groups=[g for g in groups if g['row']>=1]
for g in groups:
 co=root/'overlays'/case/'lib/hipblaslt/library/gfx950'/g['code_object_file']
 assert hashlib.sha256(co.read_bytes()).hexdigest()==g['code_object_sha256']
 assert g['normal_source_sha256']==g['sha256']
x,w,sw=fixture.logical_inputs('probe','flydsl');xq=torch.empty_like(x,dtype=torch.float8_e4m3fn);sx=torch.empty((fixture.T,fixture.H1//32),device='cuda',dtype=torch.uint8)
aiter.dynamic_per_group_scaled_quant(xq,x,sx,group_size=32,shuffle_scale=False)
ref=fixture.dequant(xq,sx).float()@fixture.dequant(w,sw).float().T
pw=shuffle_weight(w,(16,16));hsx=shuffle_scale(sx);hsw=shuffle_scale(sw);csw=torch.zeros_like(sw);csw.flatten()[:sw[::32].numel()].copy_(sw[::32].contiguous().flatten())
# Minimum unique input allocation is the plain X/SX/W/SW set; each row reads its own matching layout.
bps=sum(t.numel()*t.element_size() for t in (xq,sx,w,sw));ns=min(96,max(4,json.loads((root/'accepted-baselines.json').read_text())[case].get('slots') or -(-400*2**20//bps)));assert ns*bps>=400*2**20,(ns,bps)
slots=[dict(X=xq.clone(),SX=hsx.clone(),FSX=sx.clone(),W=w.clone(),PW=pw.clone(),SW=hsw.clone(),CSW=csw.clone(),FSW=sw[::32].contiguous().clone(),Y=torch.empty_like(ref,dtype=torch.bfloat16)) for _ in range(ns)]
mode=aiter.HipblasLtMatmulScaleMode.BLK32_UE8M0_32_8_EXT
kernels={};metadata={}
for g in groups:
 name=f"row{g['row']:02d}-p{g['mode']}";pre=any(o.startswith('AIHPBLAS-5998-preshuffle') for o in g['config'].get('MxOpts',[]));compact=g['config']['ProblemType'].get('MXBlockFreeA',1)==32 or any(o.startswith('AIHPBLAS-5999-compact-scales') for o in g['config'].get('MxOpts',[]))
 def make(i,g=g,pre=pre,compact=compact):
  r=slots[i]
  def call():
   os.environ['MXOPT_AIHPBLAS_5999_COMPACT_SCALES_HOST']='1' if compact else '0'
   return torch.ops.aiter.hipb_mm(r['X'],(r['PW'] if pre else r['W']).mT,solution_index=g['solution_index'],out=r['Y'],out_dtype=torch.bfloat16,bias=None,scaleA=r['SX'],scaleB=r['CSW'] if compact else r['SW'],scaleA_mode=mode,scaleB_mode=mode)
  return call
 kernels[name]=make;metadata[name]={k:g[k] for k in ['row','mode','solution_index','sha256','label','code_object_file','code_object_sha256','normal_source_sha256']}
def flymake(i):
 r=slots[i]
 def call():
  aiter.gemm_a8w8_blockscale_bpreshuffle(r['X'],r['PW'],r['FSX'].view(torch.float8_e8m0fnu),r['FSW'].view(torch.float8_e8m0fnu),r['Y'].dtype,out=r['Y']);return r['Y']
 return call
kernels['flydsl']=flymake;noise_name=next(iter(kernels));kernels['noise-copy']=kernels[noise_name]
keys=list(kernels);keys=keys[order%len(keys):]+keys[:order%len(keys)];kernels={k:kernels[k] for k in keys}
checks={};graphs={};node_counts={}
for name,make in kernels.items():
 calls=[make(i) for i in range(ns)];checks[name]=[fixture.strict_check(c(),ref) for c in calls];gold=calls[0]().clone();det=all(torch.equal(calls[0](),gold) for _ in range(20));assert all(c['ok'] for c in checks[name]) and det,(name,checks[name],det)
 torch.cuda.synchronize();graph=torch.cuda.CUDAGraph(keep_graph=True)
 with torch.cuda.graph(graph):outs=[c() for _ in range(2) for c in calls]
 hip=ctypes.CDLL('libamdhip64.so');n=ctypes.c_size_t();raw_graph=ctypes.c_void_p(graph.raw_cuda_graph())
 assert hip.hipGraphGetNodes(raw_graph,None,ctypes.byref(n))==0
 nodes=(ctypes.c_void_p*n.value)();assert hip.hipGraphGetNodes(raw_graph,nodes,ctypes.byref(n))==0
 counts={}
 for node in nodes:
  kind=ctypes.c_int();assert hip.hipGraphNodeGetType(ctypes.c_void_p(node),ctypes.byref(kind))==0
  key={0:'kernel',1:'memcpy',2:'memset'}.get(kind.value,str(kind.value));counts[key]=counts.get(key,0)+1
 node_counts[name]={k:v/(2*ns) for k,v in counts.items()};graph.instantiate()
 graphs[name]=(graph,2*ns)
 print('GRAPH_READY',name,flush=True)
bus={4:'85',5:'95',6:'e5',7:'f5'}[int(os.environ['ROCR_VISIBLE_DEVICES'])];os.environ['RT_MON_DT']='0.05'
perpass={k:[] for k in kernels}
with Monitor(bus) as mon:
 for pas in range(4):
  for name in keys if pas%2==0 else keys[::-1]:
   graph,ncall=graphs[name]
   for _ in range(5):graph.replay()
   ev=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(30)]
   for start,end in ev:
    start.record()
    for _ in range(5):graph.replay()
    end.record();end.synchronize()
   perpass[name].append(statistics.median(start.elapsed_time(end)*1000/(5*ncall) for start,end in ev))
summary=mon.summary();powerlimited=summary['power_w']['max']>=.95*summary['cap_w']['median'];windows=[]
if powerlimited:
 perpass={k:[] for k in kernels}
 for reverse in (False,True):
  for name in keys[::-1] if reverse else keys:
   graph,ncall=graphs[name];vals=[]
   with Monitor(bus) as window:
    deadline=time.monotonic()+3;begin=time.monotonic()
    while time.monotonic()<deadline:
     start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
     for _ in range(5):graph.replay()
     end.record();end.synchronize()
     if time.monotonic()-begin>=1:vals.append(start.elapsed_time(end)*1000/(5*ncall))
   perpass[name].append(statistics.median(vals));windows.append(dict(name=name,reverse=reverse,samples=window.samples,summary=window.summary()))
medians={k:statistics.median(v) for k,v in perpass.items()}
mapped=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if any(q in line for q in ('libhipblaslt.so','libamdhip64.so','libhsa-runtime64.so','libamd_comgr.so','libhiprtc.so','librocblas.so','libtensilelite-host.so'))})
assert {str(Path(p).resolve()) for p in mapped if 'libhipblaslt.so' in p}=={str((root/'overlays'/case/'lib/libhipblaslt.so').resolve())},mapped
assert all(Path(p).resolve().is_relative_to(Path(os.environ['ROCM_PATH'])) or Path(p).resolve().is_relative_to(root/'overlays'/case) for p in mapped),mapped
out=root/'timing'/case;out.mkdir(parents=True,exist_ok=True)
r=dict(case=case,phase=phase,order=order,physical_gpu=os.environ['ROCR_VISIBLE_DEVICES'],slots=ns,input_bytes_min=ns*bps,medians_us=medians,pass_medians=perpass,noise_source=noise_name,noise_copy_gap_us=medians['noise-copy']-medians[noise_name],metadata=metadata,nodes_per_call=node_counts,checks=checks,timer='sustained' if powerlimited else 'standard',power=summary,power_samples=mon.samples,windows=windows,mapped_libraries=mapped)
(out/f'{phase}-r{order}.json').write_text(json.dumps(r,indent=2)+'\n');print('TIMING_DONE',medians,flush=True)
