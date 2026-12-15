"""Resolve historical records to immutable remote inputs without copying captures or assembly."""
from pathlib import Path
import json,re,math
P=Path(__file__).resolve().parents[3];W=Path(__file__).resolve().parents[1]
OUT=[];SOURCE={};MAP={};fix=json.loads((P/'round8/m0fix/host/fix-audit.json').read_text())
def read(f):return json.loads((P/f).read_text())
def remote(p,study):
 p=str(p)
 if p.startswith('/prototypes/'):return p
 if '/tmp/gap-prototype-20261201/round7/' in p:return '/prototypes/round7/'+p.split('/tmp/gap-prototype-20261201/round7/')[1]
 if p.startswith('/workspace/'):p=p[len('/workspace/'):]
 return '/prototypes/round7/'+study+'/'+p

def spec_record(v,meta,study,label):
 if v.get('backend')=='flydsl' or v.get('expect_fail') or v.get('diag'):return None
 if label=='prod':return dict(label=label,spec='prod=plain:prod:0:0',kind='shipped library')
 if 'spec' in v:
  spec=v['spec'];parts=spec.split('=',1)[1].split(':');parts[1]=remote(parts[1],study) if parts[1]!='prod' else 'prod';spec=label+'='+':'.join(parts)
  sha=v.get('fixed_sha256') or v.get('sha256') or v.get('actual_sha256') or v.get('ledger_sha256') or v.get('source_sha256');kind=v.get('kind','hand-patched assembly')
 else:
  code=v.get('code');cap=v.get('capture');layout=v.get('layout','plain');launch=v.get('launch') or meta.get('reconstructed_launch',{}).get('settings',{}); cm=meta.get('capture',{})
  grid=launch.get('grid',cm.get('grid',[0]))[0];block=launch.get('block',cm.get('block',[256]))[0];args=launch.get('args',{});word=args.get('kernel info1',0);extras=[]
  if code:
   sha=meta.get('source_sha256');code=remote(code,study)
   if not sha:
    a=next((x for x in fix if remote(x['fixed'],study)==code),None)
    sha=a['fixed_sha256'] if a else None
   sk=launch.get('streamk')
   if sk:extras.append('sk='+'/'.join(str(int(sk[k])) for k in ['m','n','k','mt0','mt1','du'])+'/'+str(int(sk.get('uniform',False)))+'/'+str(sk.get('grid',grid)))
   extras+=['block='+str(block),'info0='+str(args.get('kernel info0',0))]
   for k,val in args.items():
    if k not in ['kernel info1','kernel info0'] and (k!='numWG' or int(val)!=int(grid)):extras.append('arg.'+k.replace(' ','_')+'='+str(val))
   spec=f'{label}={layout}:{code}:{grid}:{word}:'+','.join(extras)
  else:
   sha=None;spec=f'{label}=plain:prod:0:0:cap='+remote(cap,study)
  kind=v.get('kind','hand-patched assembly' if code else 'generated (TensileLite)')
 result=dict(label=label,spec=spec,sha256=sha,kind=kind,historical_label=v.get('label',v.get('tag')))
 if ':prod:' not in spec and not sha:result['not_remeasured']='exact assembly SHA256 absent from historical records'
 return result

def group(case,key,f,study=None,labels=None):
 d=read(f);study=study or f.split('/')[1];records=d.get('manifest',d) if isinstance(d,dict) else d
 if isinstance(records,dict):vs=records['variants'];m,n,k=[records.get(a,records.get(a.upper())) for a in ['m','n','k']]
 else:vs=records; n,k,m=map(int,vs[0]['shape'].split('_'))
 metas=d.get('variants',{}) if isinstance(d,dict) and isinstance(d.get('variants'),dict) else {}
 vv=[];lookup={}
 if isinstance(vs,dict):vs=list(vs.values())
 for v in vs:
  if isinstance(v,str):v={'label':v.split('=')[0],'spec':v}
  old=v.get('label',v.get('tag')); label=key+'_'+old
  if old in ['prod','flydsl'] or old.startswith(('fly','sac')):continue
  if labels and old not in labels:continue
  q=spec_record(v,metas.get(old,{}),study,label)
  if q:vv.append(q);lookup[old]=label
 if not vv:return {}
 smallest=k*(m+n)+(k//32)*(n+m//32)
 r=dict(id='case'+str(case)+'-'+key,case=case,shape=f'{n}_{k}_{m}',M=m,N=n,K=k,slots=max(4,math.ceil(400*2**20/smallest)),variants=[dict(label='prod',spec='prod=plain:prod:0:0',kind='shipped library'),*vv],source_record=f)
 OUT.append(r);SOURCE[key]=r;return lookup

for ci,s in [(0,'m32'),(1,'m128'),(2,'m512'),(4,'s1792')]:MAP[str(ci)+'-initial']=group(ci,'init'+s,'round7/remeasure/results/chain-'+s+'-repeat1.json')
for ci,key,file in [(0,'m32','chain1152'),(4,'m1792','chain1792'),(0,'s5','s5f'),(4,'large1792','l1792')]:MAP[key]=group(ci,key,'round8/m32b/results/'+file+'-r1.json')
for ci,key,file in [(0,'nt32','m32-1152'),(4,'nt1792','m32-1792')]:MAP[key]=group(ci,key,'round8/ntstores/results/'+file+'-r1.json')
MAP['m128b']=group(1,'m128b','round8/m128b/results/chain-r1.json');MAP['m128c']=group(1,'m128c','round8/m128c/results/chain-r1.json')
for key,file in [('b512','chain'),('cont512','continuation')]:MAP[key]=group(2,key,'round8/r512fix/specs/'+file+'.json',study='r512fix')
for r in read('round8/chaincap-b/specs/manifest.json'):
 if r['shape']!='2048_5120_1152' or r['id'].startswith('rotgap-times'):continue
 key=r['id'];vs=[]
 for v in r['variants']:
  if v['label']=='prod':continue
  q=dict(v);q['spec']=q['spec'].replace('/workspace/fixed/','/prototypes/round7/chaincap-b/fixed/');q=spec_record(q,{},'chaincap-b',key+'_'+v['label']);vs.append(q)
 r={**r,'variants':[dict(label='prod',spec='prod=plain:prod:0:0',kind='shipped library'),*vs],'case':3,'id':'case3-'+key,'source_record':'round8/chaincap-b/specs/manifest.json'}
 OUT.append(r);MAP[key]={v['historical_label']:v['label'] for v in vs}
for r in read('round8/chaincap-a/specs/manifest-fixed.json'):
 if r['tag']!='n32':continue
 key='n25600';vs=[]
 # fixed filename embeds original hash, exact fixed hash comes from chaincap-a results ledger.
 ledger=read('round8/chaincap-a/specs/hazard-audit.json');md={remote(x.get('fixed',x['original']),'chaincap-a'):x.get('fixed_sha256',x['original_sha256']) for x in ledger}
 for s in r['variants']:
  old=s.split('=')[0]
  if old=='prod':continue
  s=s.replace('/workspace/fixed/','/prototypes/round7/chaincap-a/fixed/')
  q=spec_record(dict(label=old,spec=s,sha256=md.get(s.split('=')[1].split(':')[1]),kind='generated (TensileLite)' if old=='tuned' else 'hand-patched assembly'),{},'chaincap-a',key+'_'+old);vs.append(q)
 OUT.append(dict(id='case8-'+key,case=8,shape=r['shape'],M=r['M'],N=r['N'],K=r['K'],slots=r['slots'],variants=[dict(label='prod',spec='prod=plain:prod:0:0',kind='shipped library'),*vs],source_record='round8/chaincap-a/specs/manifest-fixed.json'));MAP[key]={v['historical_label']:v['label'] for v in vs}
for ci,study in [(5,'s4096b'),(6,'m4096n128'),(7,'s5120')]:
 fn='final-r4.json' if study=='s5120' else 'final-r3.json';f='round8/m0fix/'+study+'/results/'+fn
 if not (P/f).exists():f+=' .checkpoint.json'.replace(' ','')
 d=read(f); man=read('round8/m0fix/'+study+'/man/'+fn); d['manifest']=man; tmp=W/'specs'/('historical-'+study+'.json');tmp.write_text(json.dumps(d)); MAP[study]=group(ci,study,str(tmp.relative_to(P)),study=study)
for ci,key,f,study in [(5,'short4096','fin1-32_1280_4096','shortk2'),(5,'short8192','fin1-32_1280_8192','shortk2'),(7,'short5120','fin3-32_2048_5120','shortk')]:
 d=read('round8/'+study+'/results/'+f+'.json');vv=[];n,m,k=d['shape']
 for i,s in enumerate(d['argv']):
  if i==0 or d['argv'][i-1]!='--v':continue
  old=s.split('=')[0]
  if old in ['prod','sacL','sacR']:continue
  q=spec_record(dict(label=old,spec=s,sha256=d['variants'].get(old,{}).get('source_sha256')),{},study,key+'_'+old);vv.append(q)
 smallest=k*(m+n)+(k//32)*(n+m//32)
 OUT.append(dict(id='case'+str(ci)+'-'+key,case=ci,shape=f'{n}_{k}_{m}',M=m,N=n,K=k,slots=max(4,math.ceil(400*2**20/smallest)),variants=[dict(label='prod',spec='prod=plain:prod:0:0',kind='shipped library'),*vv],source_record='round8/'+study+'/results/'+f+'.json'));MAP[key]={v['historical_label']:v['label'] for v in vv}
d=read('round8/casefix/specs/historical-s4096-final-1.json');d['manifest']=dict(m=4096,n=32,k=1280,variants=[dict(label=k,code=v.get('source'),capture=v['capture']['dir'],layout=v.get('features','plain'),kind='hand-patched assembly' if v.get('source') else 'generated (TensileLite)',launch=dict(block=v['capture']['block'],grid=v['capture']['grid'],args={'kernel info0':1})) for k,v in d['variants'].items()]);tmp=W/'specs/historical-s4096-resolved.json';tmp.write_text(json.dumps(d));MAP['s4096']=group(5,'s4096',str(tmp.relative_to(P)),study='s4096')
(W/'specs/chain-manifest-draft.json').write_text(json.dumps(OUT,indent=2)+'\n');(W/'specs/chain-label-map.json').write_text(json.dumps(MAP,indent=2)+'\n')
print('Groups',len(OUT),'variants',sum(len(r['variants']) for r in OUT));print('missing hashes',[(r['id'],v['label']) for r in OUT for v in r['variants'] if v.get('not_remeasured')])
