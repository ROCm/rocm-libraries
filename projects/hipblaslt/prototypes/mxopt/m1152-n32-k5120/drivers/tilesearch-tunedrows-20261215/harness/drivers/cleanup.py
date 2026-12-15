# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Stop only this task's idle containers after all assigned summaries exist."""
from pathlib import Path
import datetime,json,subprocess as sp,sys
from gpu_common import Runner
for g in map(int,sys.argv[1:]):
 runner=Runner(g);w=runner.W
 ap=w/'specs/assigned-shapes.json'
 assigned=json.loads(ap.read_text()) if ap.exists() else [p.name.removesuffix('-finalists.json') for p in (w/'specs').glob('*-finalists.json')]
 assert assigned,(g,'no assigned shape evidence')
 for tag in assigned:
  # GPU7's first shape was explicitly transferred to GPU5 for fresh paired runs.
  if g==7 and tag=='4096_32_1280':continue
  assert (w/'results'/f'{tag}-paired-summary.json').exists(),(g,tag)
  assert (w/'results'/f'{tag}-calls.json').exists(),(g,tag)
 before=runner.idle()
 sp.run(['docker','stop','-t','10',runner.C],check=True,capture_output=True)
 info=json.loads(sp.check_output(['docker','inspect',runner.C]))[0]
 assert not info['State']['Running']
 b=runner.B
 after=dict(busy=int((b/'gpu_busy_percent').read_text()),vram=int((b/'mem_info_vram_used').read_text()))
 assert after['busy']==0 and after['vram']<400000000
 record=dict(gpu=g,container=runner.C,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),before=before,after=after,running=False,task_label=info['Config']['Labels']['task'])
 (w/'results/cleanup.json').write_text(json.dumps(record,indent=2)+'\n')
 print('OWN_CONTAINER_STOPPED',g,runner.C,after)
