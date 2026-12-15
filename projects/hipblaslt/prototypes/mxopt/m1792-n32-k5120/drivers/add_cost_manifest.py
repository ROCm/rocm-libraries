from pathlib import Path
import json
W=Path(__file__).resolve().parents[1]
for r in json.loads((W/'specs/hand-costs.json').read_text()):
 M=r['M'];p=W/f'specs/prefix-m{M}-manifest.json';m=json.loads(p.read_text())[0];hand=next(v for v in reversed(m['variants']) if v['label'].startswith('h'));label=r['label'];parts=hand['spec'].split(':');parts[0]=label+'='+parts[0].split('=',1)[1];parts[1]='/workspace/'+r['path'];m['variants']=[v for v in m['variants'] if v['label']!=label]+[dict(label=label,spec=':'.join(parts),sha256=r['sha256'],description=r['description'])];p.write_text(json.dumps([m],indent=2)+'\n')
