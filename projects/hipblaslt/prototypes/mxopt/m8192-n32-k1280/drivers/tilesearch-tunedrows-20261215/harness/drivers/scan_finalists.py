# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import hashlib,json,sys
W=Path('/workspace');sys.path.insert(0,str(W/'patches'));import hazscan
manifest=json.loads((W/sys.argv[1]).read_text());records=[]
for r in manifest:
 for v in r['variants']:
  p=v['spec'].split(':')[1]
  if p=='prod':continue
  p=Path(p);records.append(dict(shape=r['id'],label=v['label'],sha256=hashlib.sha256(p.read_bytes()).hexdigest(),scan=hazscan.scan(p)))
 (W/'results'/f'{r["id"]}-finalist-hazards.json').write_text(json.dumps(records,indent=2)+'\n')
print('SCANNED',len(records))
