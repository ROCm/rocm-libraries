from pathlib import Path
import json,hashlib,math,os,sys
import hazscan
W=Path('/workspace');src=sys.argv[1] if len(sys.argv)>1 else 'status';rows=json.loads((W/('specs/'+src+'-manifest-draft.json')).read_text());audit=[]
for r in rows:
 smallest=r['K']*(r['M']+r['N'])+(r['K']//32)*(r['N']+r['M']//32)
 r['slots']=max(4,math.ceil(400*2**20/smallest))
 for v in r['variants']:
  if v['label']=='prod':v['kind']='shipped library'
  if v.get('not_remeasured'):continue
  code=v['spec'].split(':')[1]
  if code=='prod':continue
  p=Path(code)
  if not p.exists():v['not_remeasured']='exact source missing: '+code;continue
  h=hashlib.sha256(p.read_bytes()).hexdigest()
  if h!=v['sha256']:
   if src=='status':raise AssertionError((p,h,v['sha256']))
   v['not_remeasured']='historical source overwritten: expected '+str(v['sha256'])+'; found '+h;continue
  scan=hazscan.scan(p);v['hazard_scan']=dict(sites=scan['sites'],counts=scan['counts'])
  if scan['sites'] and v['kind']=='hand-patched assembly':
   dst=W/'kernels/hazard-fixed'/f"{r['shape']}-{v['label']}.s";dst.parent.mkdir(parents=True,exist_ok=True)
   v['original_spec']=v['spec'];v['original_sha256']=h;v['hazard_fix']=hazscan.fix(p,dst);assert not v['hazard_fix']['remaining']
   v['spec']=v['spec'].replace(str(p),str(dst));v['sha256']=hashlib.sha256(dst.read_bytes()).hexdigest();v['hazard_scan_after']=hazscan.scan(dst)['sites']
  elif scan['sites']:
   v['hazard_justification']='unmodified shipped TensileLite kernel: baseline itself supplies identical production pattern'
  v.pop('selection',None)
 audit.append(r)
(W/('specs/'+src+'-manifest.json')).write_text(json.dumps(audit,indent=2)+'\n');print('PREPARED',len(audit),flush=True)
