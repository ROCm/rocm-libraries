# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,subprocess as sp,time,shutil,datetime
R=Path('/dev/shm/rkayaith-basereq-20261215');rows=[]
for g in [2,3]:
 w=R/f'gpu{g}/workspace';r=json.loads((w/'results/resource.json').read_text());c=r['container'];d=json.loads(sp.check_output(['docker','inspect',c]))[0];assert d['Config']['Labels']['task']=='round8/basereq';assert str(w) in [m['Source'] for m in d['Mounts']]
 sp.run(['docker','stop','-t','10',c],check=True);d=json.loads(sp.check_output(['docker','inspect',c]))[0];assert not d['State']['Running'];b=Path('/sys/bus/pci/devices')/r['bdf'];ps=json.loads(sp.check_output(['amd-smi','process','-g',str(g),'--json']));busy=int((b/'gpu_busy_percent').read_text());vr=int((b/'mem_info_vram_used').read_text());assert busy==0 and vr<400000000
 for dev in ps:
  for p in dev.get('process_list',[]):
   q=p.get('process_info')
   if isinstance(q,dict):assert q['memory_usage']['vram_mem']['value']==0 and q['usage']['gfx']['value']==0
 rows.append(dict(gpu=g,container=c,running=False,bdf=r['bdf'],busy_percent=busy,vram_bytes=vr,processes=ps))
free=shutil.disk_usage('/').free;assert free>=50*2**30;now=datetime.datetime.now(datetime.timezone.utc);assert now<datetime.datetime(2026,12,15,23,45,tzinfo=datetime.timezone.utc)
r=dict(released_at=now.isoformat(),gpus=rows,root_free_gib=free/2**30,remaining_gpu_needs=[]);(R/'cleanup.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
