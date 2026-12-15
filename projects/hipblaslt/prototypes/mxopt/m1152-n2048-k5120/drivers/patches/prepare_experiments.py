"""Resolve quoted-experiment sources and combine them with each shape's existing paired chain."""
from pathlib import Path
import json,hashlib,math,fnmatch
import hazscan
W=Path('/workspace');chains=json.loads((W/'specs/chain-manifest.json').read_text());candidates=json.loads((W/'specs/experiment-candidates.json').read_text());aliases=[]
selectors=[q for ss in json.loads((W/'specs/quote-associations.json').read_text()).values() for q in ss]
def requested(c):
 return any(c['case']==s['source_case'] and any(fnmatch.fnmatchcase(h['file'],s['file']) and (s['labels'] is None or h['label'] in s['labels'] or h['label']==s['base']) for h in c['historical_records']) for s in selectors)
candidates=[c for c in candidates if requested(c)]
print('QUOTED_EXPERIMENT_SELECTION',len(candidates),flush=True)
# Idempotent restart: retain the original chain manifest.
cache={}
for r in chains:
 for v in r['variants']:
  if v['label'].startswith('exp_') and v.get('hazard_scan'):
   cache[v.get('original_sha256',v['sha256'])]=v
backup=W/'specs/chain-manifest-before-experiments.json'
if backup.exists():chains=json.loads(backup.read_text())
else:backup.write_text(json.dumps(chains,indent=2)+'\n')
def key(v):return (v.get('original_sha256',v.get('sha256')),v.get('original_spec',v['spec']).split('=',1)[1])
for row in chains:
 known={key(v):v['label'] for v in row['variants'] if not v.get('not_remeasured')}
 for c in [x for x in candidates if x['shape']==row['shape']]:
  entry=dict(candidate=c['label'],historical_records=c['historical_records'],shape=row['shape']);k=key(c)
  if k in known:entry['measured_label']=known[k];aliases.append(entry);continue
  v={k:v for k,v in c.items() if k not in ['case','M','N','K','shape','historical_records']};p=Path(v['spec'].split('=',1)[1].split(':')[1])
  if str(p)=='prod':entry['not_remeasured']='historical generated selection has no immutable code-object association';aliases.append(entry);continue
  if not p.exists():entry['not_remeasured']='exact source missing: '+str(p);aliases.append(entry);continue
  h=hashlib.sha256(p.read_bytes()).hexdigest()
  if h!=v['sha256']:entry['not_remeasured']='historical source overwritten: expected '+str(v['sha256'])+'; found '+h;aliases.append(entry);continue
  prior=cache.get(h)
  if prior:
   v['hazard_scan']=prior['hazard_scan']
   if prior.get('hazard_fix'):
    dst=Path(prior['spec'].split('=',1)[1].split(':')[1]);assert hashlib.sha256(dst.read_bytes()).hexdigest()==prior['sha256'];v['original_spec']=v['spec'];v['original_sha256']=h;v['hazard_fix']=prior['hazard_fix'];v['spec']=v['spec'].replace(str(p),str(dst));v['sha256']=prior['sha256'];v['hazard_scan_after']=[];v['kind']='hand-patched assembly'
   row['variants'].append(v);known[k]=v['label'];entry['measured_label']=v['label'];aliases.append(entry);continue
  scan=hazscan.scan(p);v['hazard_scan']=dict(sites=scan['sites'],counts=scan['counts'])
  if scan['sites']:
   dst=W/'kernels/hazard-fixed'/f"{row['shape']}-{v['label']}.s";dst.parent.mkdir(parents=True,exist_ok=True);v['original_spec']=v['spec'];v['original_sha256']=h;v['hazard_fix']=hazscan.fix(p,dst);assert not v['hazard_fix']['remaining'];v['spec']=v['spec'].replace(str(p),str(dst));v['sha256']=hashlib.sha256(dst.read_bytes()).hexdigest();v['hazard_scan_after']=[];v['kind']='hand-patched assembly'
  row['variants'].append(v);known[k]=v['label'];entry['measured_label']=v['label'];aliases.append(entry)
 print('EXPERIMENT_SHAPE',row['shape'],len(row['variants']),flush=True)
(W/'specs/experiment-aliases.json').write_text(json.dumps(aliases,indent=2)+'\n')
# Stage through a sibling because Docker writes may be owned by root.
p=W/'specs/chain-manifest-with-experiments.tmp';p.write_text(json.dumps(chains,indent=2)+'\n');p.replace(W/'specs/chain-manifest.json')
print('EXPERIMENTS_PREPARED',len(aliases),sum('measured_label' in x for x in aliases),sum(len(r['variants']) for r in chains),flush=True)
