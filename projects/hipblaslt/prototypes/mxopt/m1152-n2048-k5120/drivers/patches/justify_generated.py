"""Match generated-baseline hazard patterns to actual shipped CI kernel examples."""
from pathlib import Path
import json,os,re,hashlib
import hazscan
W=Path('/workspace');shipped={};examples=[]
def canonical(text):
 text=re.sub(r'\b([sva])\[(\d+):(\d+)\]',lambda m:m[1]+'['+str(int(m[3])-int(m[2])+1)+' regs]',text)
 text=re.sub(r'\b([sva])\d+\b',r'\1REG',text)
 text=re.sub(r'(?<![a-zA-Z_])(?:0x[0-9a-fA-F]+|\d+)(?![a-zA-Z_])','#',text)
 return text.strip()
def patterns(scan):
 for h in scan['hits']:
  for rule,(addr,producer,distance) in h['producer'].items():
   key=(rule,canonical(producer),canonical(h['text']),distance,h['need'][rule]);yield key,dict(rule=rule,producer=producer,consumer=h['text'],distance=distance,required=h['need'][rule],address=h['addr'])
for shape in ['32_5120_1152','32_6144_25600','128_1280_4096','512_1280_4096']:
 cap=W/'results/cap'/('hipbmm-'+shape)
 if not cap.exists():continue
 meta=json.loads(next((cap/'caps').glob('*/meta.json')).read_text());obj=W/meta['code_object'];os.environ['HZ_SYM']=meta['name'];scan=hazscan.scan(obj)
 for key,p in patterns(scan):shipped.setdefault(key,dict(**p,shape=shape,kernel=meta['name'],code_object_sha256=hashlib.sha256(obj.read_bytes()).hexdigest()))
 examples.append(dict(shape=shape,kernel=meta['name'],scan=scan));print('SHIPPED_SCANNED',shape,scan['sites'],flush=True)
os.environ.pop('HZ_SYM',None)
audits=[]
for filename in ['status','chain']:
 p=W/'specs'/f'{filename}-manifest.json';rows=json.loads(p.read_text())
 for row in rows:
  for v in row['variants']:
   if not v.get('hazard_justification') or v.get('not_remeasured'):continue
   src=Path(v['spec'].split('=')[1].split(':')[1]);scan=hazscan.scan(src);hits=list(patterns(scan));match=[];missing=[]
   for key,h in hits:
    if key in shipped:match.append(dict(source=h,shipped_example=shipped[key]))
    else:missing.append(h)
   audit=dict(shape=row['shape'],label=v['label'],source=str(src),sha256=v['sha256'],matched=len(match),unmatched=len(missing),examples=match,unmatched_patterns=missing)
   if missing:
    dst=W/'kernels/hazard-fixed'/f"{row['shape']}-{v['label']}-generated.s";dst.parent.mkdir(parents=True,exist_ok=True)
    v['original_spec']=v['spec'];v['original_sha256']=v['sha256'];v['hazard_fix']=hazscan.fix(src,dst);assert not v['hazard_fix']['remaining'];v['spec']=v['spec'].replace(str(src),str(dst));v['sha256']=hashlib.sha256(dst.read_bytes()).hexdigest();v['hazard_scan_after']=0;v.pop('hazard_justification',None);v['generated_hazard_policy']='unmatched generated patterns padded; exact generated parent retained in lineage'
   else:v['hazard_justification']='each normalized producer/consumer/distance/required-wait pattern has an actual shipped CI kernel example in results/generated-hazard-justification.json'
   audits.append(audit);print('GENERATED_AUDIT',v['label'],len(match),len(missing),flush=True)
 tmp=p.with_suffix('.verified.tmp');tmp.write_text(json.dumps(rows,indent=2)+'\n');tmp.replace(p)
(W/'results/generated-hazard-justification.json').write_text(json.dumps(dict(shipped=examples,candidates=audits),indent=2)+'\n')
print('JUSTIFICATION_DONE',len(audits),flush=True)
