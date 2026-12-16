#!/usr/bin/env python3
"""Capture and validate one complete AITER hipb_mm solution-index invocation."""
import argparse,ctypes,json,os,struct,hashlib
from pathlib import Path
import overlay_sdk
import torch,fixture
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('case');p.add_argument('row',type=int);p.add_argument('mode',type=int);p.add_argument('--smoke',action='store_true');a=p.parse_args()
records=json.loads((a.root/'workspace/libraries'/a.case/'indices.json').read_text());g=next(g for g in records if g['row']==a.row and g['mode']==a.mode)
out=a.root/'validation'/a.case/f'row{a.row:02d}-p{a.mode}';out.mkdir(parents=True,exist_ok=True)
shim=ctypes.CDLL(None);shim.asmlab_arm(0)
fixture.setup_environment()
import aiter
from aiter.ops.shuffle import shuffle_scale,shuffle_weight
x,w,sw=fixture.logical_inputs('probe','flydsl'); xq=torch.empty_like(x,dtype=torch.float8_e4m3fn);sx=torch.empty((fixture.T,fixture.H1//32),device='cuda',dtype=torch.uint8)
aiter.dynamic_per_group_scaled_quant(xq,x,sx,group_size=32,shuffle_scale=False)
ref=fixture.dequant(xq,sx).float()@fixture.dequant(w,sw).float().T
mx=g['config'].get('MxOpts',[]);pre=any(o.startswith('AIHPBLAS-5998-preshuffle') for o in mx);compact=g['config']['ProblemType'].get('MXBlockFreeA',1)==32 or any(o.startswith('AIHPBLAS-5999-compact-scales') for o in g['config'].get('MxOpts',[]))
w=shuffle_weight(w,(16,16)) if pre else w
if compact:
 compact_sw=sw[::32].contiguous()
 sw=torch.zeros_like(sw);sw.flatten()[:compact_sw.numel()].copy_(compact_sw.flatten())
 os.environ['MXOPT_AIHPBLAS_5999_COMPACT_SCALES_HOST']='1'
else:sw=shuffle_scale(sw)
sx=shuffle_scale(sx)
mode=aiter.HipblasLtMatmulScaleMode.BLK32_UE8M0_32_8_EXT
aiter.hipb_create_extension();slot_count=2 if a.smoke else 4
slots=[dict(X=xq.clone(),SX=sx.clone(),W=w.clone(),SW=sw.clone(),Y=torch.empty_like(ref,dtype=torch.bfloat16)) for _ in range(slot_count)]
def call(i=0):
 r=slots[i];return torch.ops.aiter.hipb_mm(r['X'],r['W'].mT,solution_index=g['solution_index'],out=r['Y'],out_dtype=torch.bfloat16,bias=None,scaleA=r['SX'],scaleB=r['SW'],scaleA_mode=mode,scaleB_mode=mode)
record={k:g[k] for k in ['case','row','mode','label','solution_index','kernel_name','sha256','code_object_file','code_object_sha256','normal_source_sha256']};record.update(pre=pre,compact=compact,prefix=os.environ['ROCM_PATH'],gpu=os.environ['ROCR_VISIBLE_DEVICES'])
try:
 y=call();torch.cuda.synchronize();gold=y.clone();checks=[fixture.strict_check(call(i),ref) for i in range(slot_count)]
 shim.asmlab_arm(1);y=call();torch.cuda.synchronize();shim.asmlab_arm(0)
 det=all(torch.equal(call(i%slot_count),gold) for i in range(2 if a.smoke else 20));stress=sum(not torch.equal(call(i%slot_count),gold) for i in range(0 if a.smoke else 300));torch.cuda.synchronize()
 negative_saved=slots[0]['SW'];slots[0]['SW']=torch.roll(negative_saved,1);negative=fixture.strict_check(call(),ref);slots[0]['SW']=negative_saved
 from guard_copy import guard_copy
 guards={}
 if not a.smoke:
  originals=slots[0].copy()
  for head in (False,True):
   if head:os.environ['RT_GUARD_HEAD']='1'
   else:os.environ.pop('RT_GUARD_HEAD',None)
   slots[0]={key:guard_copy(t,0) for key,t in originals.items()};guards['head' if head else 'tail']=fixture.strict_check(call(),ref)
  slots[0]=originals
 record.update(negative=negative,negative_rejected=not negative['ok'],guards=guards)
 record['roles']={key:dict(ptr=t.data_ptr(),shape=list(t.shape),stride=list(t.stride()),nbytes=t.numel()*t.element_size()) for key,t in slots[0].items()}
 record.update(checks=checks,deterministic=det,stress_mismatches=stress,pass_=all(c['ok'] for c in checks) and det and stress==0 and not negative['ok'] and all(c['ok'] for c in guards.values()))
 mapped=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if any(s in line for s in ['libamdhip64.so','libhipblaslt.so','libhsa-runtime64.so','libamd_comgr.so','libhiprtc.so','librocblas.so','libtensilelite-host.so'])})
 assert all(Path(q).resolve().is_relative_to(Path(os.environ['ROCM_PATH'])) or (Path(q).resolve().is_relative_to(a.root/'overlays'/a.case) and ('libhipblaslt.so' in q or 'libtensilelite-host.so' in q)) for q in mapped),mapped
 hipb={str(Path(q).resolve()) for q in mapped if 'libhipblaslt.so' in q}
 assert hipb=={str((a.root/'overlays'/a.case/'lib/libhipblaslt.so').resolve())},hipb
 record['mapped_libraries']=mapped
except Exception as e:
 record.update(pass_=False,error=repr(e));shim.asmlab_arm(0)
(out/'result.json').write_text(json.dumps(record,indent=2)+'\n');print('HOST_ROW',json.dumps(record),flush=True)
