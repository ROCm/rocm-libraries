"""Use our new capture of the identical generated kernel when an old raw capture was deleted."""
from pathlib import Path
import json,hashlib,yaml
import lab
from launch_bridge import elf_metadata
W=Path('/workspace');p=W/'specs/chain-manifest.json';rows=json.loads(p.read_text());sh='2048_5120_1152';own='results/cap/hipbmm-'+sh
# Load metadata only: no tensor allocation, kernel launch or timing.
r=json.loads((W/'results/validation'/f'{sh}-tail.json').read_text())['variants']['prod']['capture']
co=W/own/'co'/Path(r['code_object']).name;elf=lab.unbundle(co)
old=next(k for k in elf_metadata(elf)['amdhsa.kernels'] if k['.name']==r['kernel'])
fields=lambda m:[(a['.name'],a['.offset'],a['.size'],a['.value_kind']) for a in m['.args']]
audit=[]
for row in rows:
 for v in row['variants']:
  if 'regen-w8x8' not in v['spec'] or v.get('not_remeasured'):continue
  parts=v['spec'].split(':');opts=dict(x.split('=',1) for x in parts[4].split(',') if '=' in x)
  assert not Path(opts['cap'],'roles.json').exists(),opts['cap']
  src=Path(parts[1]);assert hashlib.sha256(src.read_bytes()).hexdigest()==v['sha256']
  new=yaml.safe_load(src.read_text().split('.amdgpu_metadata',1)[1].split('.end_amdgpu_metadata',1)[0])['amdhsa.kernels'][0]
  assert new['.name']==old['.name'] and fields(new)==fields(old),(v['label'],'kernel or argument layout differs')
  assert int(parts[2])==r['grid'][0]==192 and r['block']==[256,1,1]
  before=v['spec'];v['spec']=before.replace('cap='+opts['cap'],'cap='+own)
  audit.append(dict(label=v['label'],old_spec=before,new_spec=v['spec'],source_sha256=v['sha256'],kernel=old['.name'],argument_layout=fields(new),fresh_capture_co_sha256=r['code_object_sha256'],reason='Deleted historical capture selected the identical generated kernel with the same metadata argument ABI, grid, block and matrix dimensions as our new full-CI default capture. Only fresh captured pointers/data replace the missing allocation snapshot.'))
q=p.with_suffix('.capture-fixed.tmp');q.write_text(json.dumps(rows,indent=2)+'\n');q.replace(p)
(W/'results/deleted-capture-fix.json').write_text(json.dumps(audit,indent=2)+'\n');print('CAPTURE_REFERENCES_FIXED',len(audit))
