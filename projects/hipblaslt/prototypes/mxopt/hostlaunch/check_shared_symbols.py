#!/usr/bin/env python3
"""Verify native dispatch keeps colliding symbols distinct in one process."""
import ctypes,hashlib,json,os,sys
from pathlib import Path
import overlay_sdk
import torch,fixture,aiter
from aiter.ops.shuffle import shuffle_weight,shuffle_scale
root=Path(sys.argv[1]);case=sys.argv[2];fixture.setup_environment();shim=ctypes.CDLL(None);shim.asmlab_arm(0)
groups=json.loads((root/'workspace/libraries'/case/'indices.json').read_text())
x,w,sw=fixture.logical_inputs('probe','flydsl');xq=torch.empty_like(x,dtype=torch.float8_e4m3fn);sx=torch.empty((fixture.T,fixture.H1//32),device='cuda',dtype=torch.uint8);aiter.dynamic_per_group_scaled_quant(xq,x,sx,group_size=32,shuffle_scale=False)
ref=fixture.dequant(xq,sx).float()@fixture.dequant(w,sw).float().T;pw=shuffle_weight(w,(16,16));hsx=shuffle_scale(sx);hsw=shuffle_scale(sw);csw=torch.zeros_like(sw);csw.flatten()[:sw[::32].numel()].copy_(sw[::32].contiguous().flatten());y=torch.empty_like(ref,dtype=torch.bfloat16);aiter.hipb_create_extension();mode=aiter.HipblasLtMatmulScaleMode.BLK32_UE8M0_32_8_EXT;checks=[]
for reverse in (False,True):
 for g in groups[::-1] if reverse else groups:
  compact=g['config']['ProblemType'].get('MXBlockFreeA',1)==32 or any(o.startswith('AIHPBLAS-5999-compact-scales') for o in g['config'].get('MxOpts',[]));pre=any(o.startswith('AIHPBLAS-5998-preshuffle') for o in g['config'].get('MxOpts',[]));os.environ['MXOPT_AIHPBLAS_5999_COMPACT_SCALES_HOST']='1' if compact else '0'
  z=torch.ops.aiter.hipb_mm(xq,(pw if pre else w).mT,solution_index=g['solution_index'],out=y,out_dtype=torch.bfloat16,bias=None,scaleA=hsx,scaleB=csw if compact else hsw,scaleA_mode=mode,scaleB_mode=mode);torch.cuda.synchronize();check=fixture.strict_check(z,ref);assert check['ok'],(g['row'],g['mode'],reverse,check)
  checks.append(dict(row=g['row'],mode=g['mode'],reverse=reverse,check=check))
(root/'shared-symbol-checks').mkdir(exist_ok=True);(root/'shared-symbol-checks'/f'{case}.json').write_text(json.dumps(dict(case=case,pass_=True,rows=len(groups),checks=checks,physical_gpu=os.environ['ROCR_VISIBLE_DEVICES']),indent=2)+'\n');print('SHARED_SYMBOL_DISPATCH_PASS',case,len(groups),flush=True)
