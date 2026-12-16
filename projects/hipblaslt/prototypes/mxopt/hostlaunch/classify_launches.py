#!/usr/bin/env python3
import argparse,hashlib,json,re,struct
from pathlib import Path
import yaml
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--case');a=p.parse_args();root=a.root
specs=json.loads((root/'launch-specs.json').read_text());results=[]
def canon(n):return re.sub(r'[^a-z0-9]','',n.lower())
for ix in sorted((root/'workspace/libraries').glob('*/indices.json')):
 for g in json.loads(ix.read_text()):
  if a.case and g['case']!=a.case:continue
  out=root/'validation'/g['case']/f"row{g['row']:02d}-p{g['mode']}"
  status=json.loads((out/'result.json').read_text()) if (out/'result.json').exists() else {}
  r={k:g[k] for k in ['case','row','mode','label','sha256','solution_index']};r['validation']=status
  candidates=([g['launch_spec']] if g.get('launch_spec') else specs.get(g['case'],{}).get(g['sha256'],[]))
  # Labels/source paths are provenance, while the suffix defines the launch contract.
  contracts={c.split('=',1)[1].split(':',2)[0]+':'+c.split('=',1)[1].split(':',2)[2] for c in candidates}
  if not candidates:r.update(classification='blocked',reason='no accepted launch record for these source bytes');results.append(r);continue
  if len(contracts)!=1:r.update(classification='blocked',reason='ambiguous accepted launch records',candidates=candidates);results.append(r);continue
  spec=candidates[0];r['accepted_spec']=spec
  body=spec.split('=',1)[1];layout,path,grid,word,*extra=body.split(':');fields={}
  for token in ','.join(extra).split(','):
   if '=' in token:key,value=token.split('=',1);fields[key]=value
  expected={'kernelinfo0':int(fields.get('info0','0'),0),'kernelinfo1':int(word,0),'numwg':int(grid)}
  if 'sk' in fields:
   m,n,k,mt0,mt1,du,u,*skg=map(int,fields['sk'].split('/'));skgrid=skg[0] if skg else int(grid)
   tiles=((m+mt0-1)//mt0)*((n+mt1-1)//mt1);iters=(k+du-1)//du
   if iters in (10,20,40):magic,shift={10:(0xcccccccd,3),20:(0xcccccccd,4),40:(0xcccccccd,5)}[iters]
   else:shift=max(0,(iters-1).bit_length()-1);magic=min(0xffffffff,-(-(1<<(32+shift))//iters))
   sktiles=min(skgrid,tiles) if tiles%skgrid else skgrid
   expected.update(iterspertile=iters,magicnumberiterspertile=magic,magicshiftiterspertile=shift|((1<<29) if u else 0),skitersperwg=(sktiles*iters//skgrid)//max(1,256//du)*max(1,256//du),skgrid=skgrid,sktiles=sktiles)
  for key,value in fields.items():
   if key.startswith('arg.'):expected[canon(key[4:])]=int(value,0)
  captures=sorted(out.glob('caps/*/meta.json'),key=lambda p:p.stat().st_mtime)
  if not captures:r.update(classification='cannot launch',reason=status.get('error') or 'no actual GEMM captured');results.append(r);continue
  meta=json.loads(captures[-1].read_text());raw=(captures[-1].parent/'kernarg.bin').read_bytes()
  expected_module=root/'overlays'/g['case']/'lib/hipblaslt/library/gfx950'/g.get('code_object_file','missing')
  module=Path(meta.get('module_path','missing'))
  binary_identity=module.resolve()==expected_module.resolve() and module.is_file() and hashlib.sha256(module.read_bytes()).hexdigest()==g.get('code_object_sha256')
  r['binary_identity_pass']=binary_identity
  r['code_object_file']=g.get('code_object_file');r['code_object_sha256']=g.get('code_object_sha256')
  source=(ix.parent/'generated'/f"row{g['row']:02d}-plsin{g['mode']}.s").read_text();args=yaml.safe_load(source.split('.amdgpu_metadata')[1].split('.end_amdgpu_metadata')[0])['amdhsa.kernels'][0]['.args']
  actual={canon(x['.name']):int.from_bytes(raw[x['.offset']:x['.offset']+x['.size']],'little') for x in args}
  differences={key:dict(expected=value,actual=actual.get(key)) for key,value in expected.items() if key in actual and actual[key]!=value}
  if not binary_identity:differences['code_object_identity']=dict(expected=str(expected_module),actual=str(module))
  if meta['grid']!=[int(grid),1,1]:differences['grid']=dict(expected=[int(grid),1,1],actual=meta['grid'])
  if meta['block']!=[int(fields.get('block','256')),1,1]:differences['block']=dict(expected=[int(fields.get('block','256')),1,1],actual=meta['block'])
  if meta['name']!=g['kernel_name']:differences['kernel_name']=dict(expected=g['kernel_name'],actual=meta['name'])
  r.update(classification='differs' if differences else 'identical recorded fields',differences=differences,actual_launch=dict(name=meta['name'],grid=meta['grid'],block=meta['block'],kernarg_size=meta['kernarg_size'],words=actual,kernarg_hex=raw.hex(),module_path=meta.get('module_path')))
  (out/'classification.json').write_text(json.dumps(r,indent=2)+'\n');results.append(r)
(root/(a.case+'-classifications.json' if a.case else 'launch-classifications.json')).write_text(json.dumps(results,indent=2)+'\n')
counts={k:sum(r['classification']==k for r in results) for k in sorted({r['classification'] for r in results})};print('CLASSIFICATION',counts)
