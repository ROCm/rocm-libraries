# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Hand-only combined loop controls; no production assembly patching."""
from pathlib import Path
import re,json,hashlib,subprocess
w=Path(__file__).resolve().parents[1];m=json.loads((w/'review3develop.json').read_text())[0];vs=[m['variants'][0]];records=[]
out=w/'handprobe110-kernels';out.mkdir(exist_ok=True)
for row,stem in ((6,'e2t'),(8,'e2d')):
 h=next(v for v in m['variants'] if v['label']==f'h{row}')
 text=(w/'handprobe88-kernels'/f'{stem}-serial-scales.s').read_text()
 # Retain real scale reads in their native serialized position. Row6 still
 # computes its complete per-tile panel addresses, while row8 caches them.
 adds=('v_and_b32 v208, 63, v0\nv_lshlrev_b32 v208, 2, v208\nv_lshrrev_b32 v209, 6, v0\nv_mul_u32_u24 v209, 5120, v209\nv_add_u32 v208, v208, v209\nv_and_b32 v210, 63, v0\nv_lshlrev_b32 v210, 2, v210\nv_add_u32 v210, 65536, v210\n' if row==6 else '')
 adds+='v_add_u32 v211, 0, v200\nv_add_u32 v212, 0, v202\n'
 marks=list(re.finditer(r'/\* K tile (\d+) \*/',text));pre=text[:marks[0].start()];tiles=[]
 for j,mark in enumerate(marks):
  k=int(mark[1]);body=text[mark.start():marks[j+1].start() if j+1<len(marks) else len(text)]
  body=re.sub(r'(s_waitcnt[^\n]*\n(?:s_barrier\n)?)',lambda z:z[0]+adds,body,count=1)
  if k<6:
   pattern=r's_add_u32 m0,[^\n]*\ns_nop[^\n]*\nbuffer_load_dwordx4[^\n]*// B\([^\n]*\n'
   loads=re.findall(pattern,body);assert len(loads)==6
   ordered=[loads[i] for i in (0,3,1,4,2,5)]
   if row==8:
    body=re.sub(pattern,'',body);body=re.sub(r'(v_mfma_scale[^\n]*\n)',lambda z:z[0]+''.join(ordered),body,count=1)
   else:
    it=iter(ordered);body=re.sub(pattern,lambda z:next(it),body)
   if row==6:body=re.sub(r'(v_mfma_scale[^\n]*\n)',lambda z:z[0]+'s_barrier // combined native WAR\n',body,count=1)
  tiles.append(body)
 text=pre+''.join(tiles)
 # Move the exact24 tile0 B operand reads behind publication. Scale seed reads
 # have already been moved by the serialized-scale parent.
 a=text.index('s_waitcnt vmcnt('+('24' if row==6 else '22')+')\n');b=text.index('/* K tile 0 */',a)
 pre=text[:b];tail=text[b:];pattern=r'^ds_read_b128[^\n]*\n';reads=re.findall(pattern,pre[a:],flags=re.M);assert len(reads)==24
 pre=pre[:a]+re.sub(pattern,'',pre[a:],flags=re.M);pre=pre.replace('s_waitcnt vmcnt('+('24' if row==6 else '22')+')','s_waitcnt vmcnt(0)')
 # These reads use v200/v202, unchanged by the first tile's publication.
 first=tail.index('s_barrier\n')+len('s_barrier\n');tail=tail[:first]+''.join(reads)+'s_waitcnt lgkmcnt(0) // native startup B readiness\n'+tail[first:]
 if row==8:
  i=tail.index('\n',tail.index('v_mfma_scale'))+1;tail=tail[:i]+'s_barrier // combined native startup WAR\n'+tail[i:]
 text=pre+tail
 # Same dynamic load stream with the native20-body loop footprint.
 begin=text.index('label_N8_Loop:\n')+len('label_N8_Loop:\n');end=text.index('s_sub_u32 s97, s97, 1',begin);last=text.index('/* K tile 18 */',end)
 text=text[:begin]+text[begin:end]*3+text[last:]
 p=out/f'{stem}-combined-loop.s';p.write_text(text)
 subprocess.run(['/opt/rocm/llvm/bin/clang','-x','assembler','-target','amdgcn-amd-amdhsa','-mcpu=gfx950','-c',str(p),'-o','/tmp/conv2048-handprobe110.o'],capture_output=True,check=True)
 label=f'g{1100+row}';hc='h'+label[1:];v=h.copy();v.update(label=hc,spec=hc+'='+h['spec'].split('=',1)[1]);vs.append(v)
 vs.append(dict(label=label,spec=label+'='+h['spec'].split('=',1)[1].replace(h['spec'].split(':')[1],'/workspace/handprobe110-kernels/'+p.name),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 records.append(dict(label=label,row=row,parent=f'{stem}-serial-scales',description='Combined real current-scale serialization, native B issue order/grouping, native remaining per-tile frame arithmetic count, WAR barriers, startup full publication/operand placement, and20-body unroll. Frame arithmetic uses dead destinations and therefore models count/dependencies rather than all real native address dependencies. Prologue, epilogue and LDS placement remain hand; no additive cost claim.'))
m.update(id='handprobe110',variants=vs);(w/'handprobe110.json').write_text(json.dumps([m],indent=2)+'\n');(w/'evidence/handprobe110-source.json').write_text(json.dumps(records,indent=2)+'\n');print('COMPILED',len(records))
