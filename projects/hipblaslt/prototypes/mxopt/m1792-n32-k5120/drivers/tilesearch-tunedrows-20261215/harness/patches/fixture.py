"""Probe fixture for plain AITER GEMM calls; PyTorch Y[N,M]=X[N,K]@W[M,K].T."""
import os,torch
T=int(os.environ.get('ASMLAB_T','32'));H1=int(os.environ.get('ASMLAB_H1','5120'));H2=int(os.environ.get('ASMLAB_H2','1152'))
ROTATION_BYTES=400*2**20
def slots():return -(-ROTATION_BYTES//(H1*H2))
def setup_environment():
 os.environ['HIP_ONLINE_TUNING']='0'
 assert torch.cuda.device_count()==1
 torch.set_default_dtype(torch.bfloat16);torch.set_num_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cuda.preferred_blas_library('hipblas')
def _quant_blocks(w,block_rows):
 n,k=w.shape;blocks=w.view(n//block_rows,block_rows,k//32,32)
 amax=blocks.abs().amax(dim=(1,3)).clamp(min=torch.finfo(torch.float32).tiny)
 bits=(torch.ceil(torch.log2(amax/448.0))+127.0).clamp(0,254)
 values=blocks*torch.exp2(127.0-bits)[:,None,:,None]
 return values.view(n,k).to(torch.float8_e4m3fn),bits.to(torch.uint8).repeat_interleave(block_rows,0)
def logical_inputs(data,backend):
 assert data=='probe'
 torch.manual_seed(0);x=torch.randn(T,H1,device='cuda',dtype=torch.bfloat16)*.5
 g=torch.Generator(device='cuda').manual_seed(1234)
 ex=torch.randint(-4,5,(T,H1//32),device='cuda',generator=g).float()
 x=(x.float().view(T,H1//32,32)*torch.exp2(ex)[:,:,None]).view(T,H1).to(torch.bfloat16)
 rows=32 if backend=='flydsl' else 1
 ew=torch.randint(-4,5,(H2//rows,H1//32),device='cuda',generator=g).float().repeat_interleave(rows,0)
 w=torch.randn(H2,H1,device='cuda',dtype=torch.float32)*.05
 w=(w.view(H2,H1//32,32)*torch.exp2(ew)[:,:,None]).view(H2,H1)
 wq,ws=_quant_blocks(w,rows);return x,wq,ws
def dequant(x,scales):return (x.float().view(*x.shape[:-1],x.shape[-1]//32,32)*torch.exp2(scales.float()-127)[...,None]).view(x.shape).to(torch.bfloat16)
def build(backend,data,nslots,solution_index=-1):
 import aiter
 from aiter.ops.shuffle import shuffle_weight,shuffle_scale
 x,w,sw=logical_inputs(data,backend)
 xq=torch.empty_like(x,dtype=torch.float8_e4m3fn);sx=torch.empty((T,H1//32),device='cuda',dtype=torch.uint8)
 aiter.dynamic_per_group_scaled_quant(xq,x,sx,group_size=32,shuffle_scale=False)
 reference=dequant(xq,sx).float()@dequant(w,sw).float().T
 if backend=='hipbmm':
  hsx=shuffle_scale(sx);hws=shuffle_scale(sw)
  aiter.hipb_create_extension()
  mode=aiter.HipblasLtMatmulScaleMode.BLK32_UE8M0_32_8_EXT
  rs=[dict(X=xq.clone(),SX=hsx.clone(),W=w.clone(),SW=hws.clone()) for _ in range(nslots)]
  def make(r):
   def call():return torch.ops.aiter.hipb_mm(r['X'],r['W'].mT,solution_index=solution_index,bias=None,out_dtype=torch.bfloat16,scaleA=r['SX'],scaleB=r['SW'],scaleA_mode=mode,scaleB_mode=mode)
   return call
 elif backend=='flydsl':
  pw=shuffle_weight(w,(16,16));cs=sw[::32].contiguous()
  rs=[dict(X=xq.clone(),SX=sx.clone(),W=pw.clone(),SW=cs.clone()) for _ in range(nslots)]
  def make(r):
   def call():
    out=torch.empty((T,H2),device='cuda',dtype=torch.bfloat16)
    aiter.gemm_a8w8_blockscale_bpreshuffle(r['X'],r['W'],r['SX'].view(torch.float8_e8m0fnu),r['SW'].view(torch.float8_e8m0fnu),out.dtype,out=out)
    return out
   return call
 else:raise ValueError(backend)
 return [make(r) for r in rs],lambda i:rs[i],reference,dict(backend=backend,data=data,solution_index=solution_index,call='plain AITER; shipped config table')
def strict_check(out,ref):
 o=out.float();err=(o-ref).abs();rel=((o-ref).norm()/ref.norm()).item();rms=ref.pow(2).mean().sqrt();bound=ref.abs()*2**-7+rms*2**-10;bad=int((err>bound).sum().item())
 return dict(ok=bool(out.shape==ref.shape and torch.isfinite(o).all().item() and rel<5e-3 and bad==0),rel_l2=rel,bad_elems=bad,max_err_over_bound=(err/bound).max().item())
