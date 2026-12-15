# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json
import hazscan
W=Path(__file__).resolve().parents[1]
records=[]
for path in sorted((W/'generated').glob('m*/*.s')):
    result=hazscan.scan(path)
    record={'kernel':str(path.relative_to(W)), 'scan':result}
    records.append(record)
    print(path.parent.name,path.name,result['sites'],flush=True)
(W/'evidence/hazards.json').write_text(json.dumps(records,indent=2)+'\n')
