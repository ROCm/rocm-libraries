"""Preserve historical logical numWG separately from the physical launch grid."""
from pathlib import Path
import json
W=Path(__file__).resolve().parents[1]
changes=json.loads((W/'specs/launch-numwg-corrections.json').read_text());lookup={v['label']:v for v in changes};p=W/'specs/chain-manifest.json';rows=json.loads(p.read_text());audit=[]
for r in rows:
 for v in r['variants']:
  if v['label'] not in lookup:continue
  c=lookup[v['label']];arg=c['argument'];old=v['spec'];parts=old.split(':');opts=parts[-1].split(',')
  if arg in opts:continue
  assert len(parts)==5 and not any(x.startswith('arg.numWG=') for x in opts)
  parts[-1]+=','+arg;v['spec']=':'.join(parts)
  audit.append(dict(shape=r['shape'],label=v['label'],old_spec=old,new_spec=v['spec'],historical_record=c['historical_record'],reason='Inventory incorrectly dropped logical numWG when it differs from physical grid; retain exact historical argument.'))
q=p.with_suffix('.corrected.tmp');q.write_text(json.dumps(rows,indent=2)+'\n');q.replace(p)
(W/'results/launch-numwg-fix.json').write_text(json.dumps(audit,indent=2)+'\n');print('NUMWG_CORRECTED',len(audit))
