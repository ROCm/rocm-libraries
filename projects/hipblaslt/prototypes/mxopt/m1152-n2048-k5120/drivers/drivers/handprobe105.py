# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Diagnostic hand-only physical register costs; production is untouched."""
from pathlib import Path
import re,json,hashlib,subprocess
w=Path(__file__).resolve().parents[1]
def rename(t,m):
 # Resolve each changing assembler VGPR alias before applying the bijection.
 aliases={};resolved=[]
 for line in t.splitlines(True):
  z=re.match(r'\s*\.set (vgpr\w+),\s*(\d+)',line)
  if z:aliases[z[1]]=int(z[2])
  if re.match(r'^\s*(?:v_|s_|buffer_|ds_)\S+',line):
   def alias(x):
    e=x[1]
    for key,val in aliases.items():e=re.sub(r'\b'+key+r'\b',str(val),e)
    assert re.fullmatch(r'[\d +():-]+',e),e
    vals=[eval(z,{'__builtins__':{}},{}) for z in e.split(':')]
    return f'v[{vals[0]}:{vals[1]}]' if len(vals)==2 else 'v'+str(vals[0])
   a,sep,b=line.partition('//');line=re.sub(r'v\[(vgpr[^]\n]+)\]',alias,a)+sep+b
  resolved.append(line)
 t=''.join(resolved)
 def f(x):
  if x[1]:
   a,b=map(int,x[1].split(':'));new=[m[i] for i in range(a,b+1)];assert new==list(range(new[0],new[0]+len(new))),(x[0],new);return f'v[{new[0]}:{new[-1]}]'
  return 'v'+str(m[int(x[2])])
 # Instruction operands only: metadata/comments retain reference annotations.
 ls=[]
 for l in t.splitlines(True):
  if re.match(r'^\s*(?:v_|s_|buffer_|ds_)\S+',l):
   a,sep,b=l.partition('//');l=re.sub(r'\bv(?:\[(\d+:\d+)\]|(\d+))(?![\w:])',f,a)+sep+b
  ls.append(l)
 return ''.join(ls)

manifest=json.loads((w/'review3develop.json').read_text())[0];vs=[manifest['variants'][0]];rs=[]
h=next(v for v in manifest['variants'] if v['label']=='h23');base=(w/'reference-hand/direct_entry_trim_byte.s').read_text()
out=w/'handprobe105-kernels';out.mkdir(exist_ok=True)
for number,full in enumerate((False,True)):
 m={}
 for a,b,n in ((20,12,32),(160,208,32),(224,68,32)):
  m.update({a+i:b+i for i in range(n)})
 if full:
  m.update({52+i:100+i for i in range(96)})

 for i in range(256):
  if i not in m and i not in m.values():m[i]=i
 unused=[i for i in range(256) if i not in m];free=[i for i in range(256) if i not in m.values()];m.update(zip(unused,free));assert len(set(m.values()))==256
 text=rename(base,m);inverse={v:k for k,v in m.items()}
 def operands(t):
  return [l.split('//')[0].strip() for l in t.splitlines() if re.match(r'^\s*(?:v_|s_|buffer_|ds_)\S+',l)]
 assert operands(rename(text,inverse))==operands(rename(base,{i:i for i in range(256)}))
 p=out/('final-'+('weights-and-B' if full else 'weights')+'.s');p.write_text(text)
 subprocess.run(['/opt/rocm/llvm/bin/clang','-x','assembler','-target','amdgcn-amd-amdhsa','-mcpu=gfx950','-c',str(p),'-o','/tmp/conv2048-handprobe105.o'],capture_output=True,check=True)
 label='g'+str(950+number);hc='h'+label[1:]
 v=h.copy();v.update(label=hc,spec=hc+'='+h['spec'].split('=',1)[1]);vs.append(v)
 vs.append(dict(label=label,spec=label+'='+h['spec'].split('=',1)[1].replace(h['spec'].split(':')[1],'/workspace/handprobe105-kernels/'+p.name),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 rs.append(dict(label=label,full=full,mapping=m,inverse_instructions=len(operands(rename(base,{i:i for i in range(256)}))),description='Bijective physical VGPR assignment to match final native weight banks'+(' and B operand bank' if full else '')+'; all aliases resolved first; complete resolved inverse matches.'))
manifest.update(id='handprobe105',variants=vs);(w/'handprobe105.json').write_text(json.dumps([manifest],indent=2)+'\n');(w/'evidence/handprobe105-source.json').write_text(json.dumps(rs,indent=2)+'\n');print('COMPILED',len(rs))
