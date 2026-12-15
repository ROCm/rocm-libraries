"""Audit available valid-output experiments behind case-study prose, including omitted sweep endpoints."""
from pathlib import Path
import json,hashlib,re,runpy
W=Path(__file__).resolve().parents[1];P=W.parents[1];saved={p:p.read_bytes() for p in [W/'specs/chain-manifest-draft.json',W/'specs/chain-label-map.json'] if p.exists()};ns=runpy.run_path(str(W/'patches/inventory_chains.py'));convert=ns['spec_record'];remote=ns['remote']
for p,b in saved.items():p.write_bytes(b)
target={(1152,32,5120):0,(1152,128,5120):1,(1152,512,5120):2,(1152,2048,5120):3,(1792,32,5120):4,(4096,32,1280):5,(8192,32,1280):5,(4096,128,1280):6,(5120,32,2048):7,(25600,32,6144):8}
studies=['round7/remeasure','round8/m32b','round8/m128b','round8/m128c','round8/n2048b','round8/n512c','round8/nt2048','round8/n2048b/rocm-libraries/projects/hipblaslt/prototypes/mxfp8-proto/n2048','round8/n2048b/rocm-libraries/projects/hipblaslt/prototypes/mxfp8-proto/n2048/n2048b','round8/rotgap','round8/widerow','round8/s25600b','round8/m0fix/s4096b','round8/m0fix/s5120','round8/m0fix/m4096n128']
found={};excluded=[]
for study_dir in studies:
 root=P/study_dir/'results';study=study_dir.split('/')[-1]
 for f in root.glob('*.json'):
  if f.name.endswith('.checkpoint.json') or f.name.startswith(('dg','dx','slotdev')):continue
  try:d=json.loads(f.read_text())
  except:continue
  if not isinstance(d,dict) or not isinstance(d.get('variants'),dict) or not (d.get('timing') or d.get('summary')):continue
  d['timing']=d.get('timing') or d['summary']
  man=d.get('manifest',{});shape=d.get('descriptor_shape')
  if isinstance(d.get('shape'),dict):shape=d['shape'].get('hipblaslt_MNK')
  if not shape and isinstance(man,dict) and all(k in man for k in ['m','n','k']):shape=[man[k] for k in ['m','n','k']]
  if not shape and isinstance(d.get('shape'),list) and len(d['shape'])==3:
   n,m,k=d['shape'];shape=[m,n,k]
  if not shape and study=='s25600b':shape=[25600,32,6144]
  if not shape or tuple(shape) not in target:continue
  ci=target[tuple(shape)];m,n,k=shape;vv={v['label']:v for v in man.get('variants',[]) if isinstance(v,dict)} if isinstance(man,dict) else {}
  argv=d.get('argv',[]);specs={a.split('=',1)[0]:a for i,a in enumerate(argv) if i and argv[i-1]=='--v'}
  checks=d.get('checks',d.get('check',{}))
  for name,meta in d['variants'].items():
   check=checks.get(name,{})
   if not isinstance(check,dict) or not check.get('ok') or name.startswith(('fly','sac','dg')) or name=='prod':continue
   v=vv.get(name,{})
   if v.get('diag') or v.get('expect_fail'):continue
   if 'source' not in meta and 'code' not in v and name not in specs:continue
   qlabel='exp_'+study+'_'+name+'_'+hashlib.sha256(str(f.relative_to(P)).encode()).hexdigest()[:6]
   if study in ['s25600b','n2048b','n2048'] and not meta.get('source'):continue
   if study in ['s25600b','n2048b','n2048']:
    cm=meta['capture'];q=dict(label=name,code=meta.get('source'),capture=cm['dir'],layout='pc' if '@pc' in next((a for a in argv if a.startswith(name+'=')), '') else 'p' if '@p' in next((a for a in argv if a.startswith(name+'=')), '') else 'plain',kind='hand-patched assembly',launch=dict(grid=cm['grid'],block=cm['block'],args={'kernel info0':0,'kernel info1':meta.get('magic_shift_word',0)}))
   elif name in specs:q=dict(label=name,spec=specs[name],sha256=meta.get('source_sha256'),kind=v.get('kind','hand-patched assembly'))
   elif v:q=dict(v)
   else:
    if not meta.get('source'):continue
    cm=meta['capture'];q=dict(label=name,code=meta['source'],capture=cm['dir'],layout=meta.get('features',meta.get('layout','plain')) or 'plain',kind='hand-patched assembly',launch=meta.get('reconstructed_launch',{}).get('settings') or dict(grid=cm['grid'],block=cm['block'],args={'kernel info0':1}))
   try:q=convert(q,meta,study,qlabel)
   
   except Exception as e:excluded.append(dict(file=str(f.relative_to(P)),label=name,reason=type(e).__name__+': '+str(e)));continue
   if not q:continue
   if study in ['s25600b','n2048b','n2048']:
    layout=meta.get('layout') or q['spec'].split('=',1)[1].split(':')[0];code=remote(meta['source'],study);cap=remote(meta['capture']['dir'],study);grid=meta['capture']['grid'][0];block=meta['capture']['block'][0];original_spec=specs.get(name,'');parts=original_spec.split('=',1)[-1].split(':')
    if study in ['n2048b','n2048'] and len(parts)>3:grid=int(parts[3])
    q['spec']=f'{qlabel}={layout}:{code}:{grid}:0:asis=1,asisgrid=1,block={block},cap={cap}'
   if study=='n512c' and 'info0=' not in q['spec']:q['spec']+=',info0=1' if len(q['spec'].split(':'))>4 else ':info0=1'
   if q.get('not_remeasured'):excluded.append(dict(file=str(f.relative_to(P)),label=name,reason=q['not_remeasured']));continue
   rest=q['spec'].split('=',1)[1];key=(tuple(shape),q.get('sha256'),rest)
   r=found.setdefault(key,dict(**q,case=ci,M=m,N=n,K=k,shape=f'{n}_{k}_{m}',historical_records=[]))
   r['historical_records'].append(dict(file=str(f.relative_to(P)),label=name,median_us=d['timing'].get(name,{}).get('median_us'),comparators={z:t.get('median_us') for z,t in d['timing'].items() if isinstance(t,dict)}))
# Two retained four-stage-ring ablations have bounds/hazard-fixed source ledgers and valid-output checks.
for v in json.loads((P/'round8/r512fix/specs/diagnostics.json').read_text()):
 label='exp_r512fix_'+v['tag'];q=convert(dict(label=v['tag'],spec=v['spec'],sha256=v['sha256'],kind='hand-patched assembly'),{},'r512fix',label)
 r=dict(**q,case=2,M=1152,N=512,K=5120,shape='512_5120_1152',historical_records=[dict(file='round8/r512fix/specs/diagnostics.json',label=v['tag'],median_us=None,comparators={})]);found[(tuple([1152,512,5120]),q['sha256'],q['spec'].split('=',1)[1])]=r
(W/'specs/experiment-candidates.json').write_text(json.dumps(list(found.values()),indent=2)+'\n');(W/'specs/experiment-excluded.json').write_text(json.dumps(excluded,indent=2)+'\n')
print('Valid-output unique candidates',len(found));print('Per case',{i:sum(r['case']==i for r in found.values()) for i in range(9)})
