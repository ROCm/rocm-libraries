# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,subprocess as sp,shutil
R=Path('/dev/shm/rkayaith-convsk32-develop-20261214');S=Path('/dev/shm/rkayaith-devbase-20261214/shared');old=Path('/dev/shm/rkayaith-convsk32-20261214')
assert shutil.disk_usage('/').free>=50*2**30
for gpu,bdf in [(6,'0000:e5:00.0'),(7,'0000:f5:00.0')]:
 name=f'rkayaith-aiter-custom-hipblaslt-image-convsk32-gpu{gpu}';c=json.loads(sp.check_output(['docker','inspect',name]))[0];assert c['Config']['Labels']['task']=='round8/convsk32'
 bus=Path('/sys/bus/pci/devices')/bdf;assert int((bus/'gpu_busy_percent').read_text())==0 and int((bus/'mem_info_vram_used').read_text())<400000000
 data=json.loads(sp.check_output(['amd-smi','process','-g',str(gpu),'--json']));assert not any(p.get('process_info',{}).get('memory_usage',{}).get('vram_mem',{}).get('value',0)>0 for x in data for p in x.get('process_list',[]) if isinstance(p.get('process_info'),dict))
 sp.run(['docker','stop',name],check=True)
 root=R/f'gpu{gpu}';w=root/'workspace';v=root/'venv';w.mkdir(parents=True);v.mkdir();(w/'results').mkdir();(w/'specs').mkdir();(w/'drivers').mkdir()
 for d in ['patches','asmlab','kernels','reference-hand','hand-costs']:shutil.copytree(old/f'gpu{gpu}/workspace'/d,w/d,symlinks=True)
 for d in ['specs']:shutil.copytree(old/f'gpu{gpu}/workspace'/d,w/d,dirs_exist_ok=True)
 shutil.copyfile(old/f'gpu{gpu}/workspace/drivers/install_environment.py',w/'drivers/install_environment.py')
 shutil.copyfile(Path('/dev/shm/rkayaith-devbase-20261214/workspace/results/develop-installed-manifest.json'),w/'results/develop-installed-manifest.json')
 args=['docker','create','--name',name+'-develop','--label','workspace=aiter-custom-hipblaslt-image','--label','task=round8/convsk32','--user','root','--ipc=host','--security-opt','seccomp=unconfined']
 for device in c['HostConfig']['Devices']:args+=['--device',device['PathOnHost']]
 args+=['--group-add','video','--group-add','render']
 for e in c['Config']['Env']:
  if e.startswith(('ROCR_VISIBLE_DEVICES=','HIP_VISIBLE_DEVICES=','DEVBASE_GPU=','RT_BUS=')):args+=['-e',e]
 args+=['-e','DEVBASE_ENV=develop']
 for src,dst,mode in [(w,'/workspace','rw'),(v,'/venv','rw'),(S/'env','/env','ro'),(S/'venv/archives','/venv/archives','ro'),(S/'develop-rocm','/opt/rocm','ro')]:args+=['-v',f'{src}:{dst}:{mode}']
 args+=['-w','/workspace',c['Image'],'sleep','infinity'];sp.run(args,check=True);sp.run(['docker','start',name+'-develop'],check=True)
 (w/'results/container-audit.json').write_bytes(sp.check_output(['docker','inspect',name+'-develop']));(w/'results/ownership.json').write_text(json.dumps(dict(physical_gpu=gpu,bdf=bdf,container=name+'-develop',develop_prefix=str(S/'develop-rocm'),free_root=shutil.disk_usage('/').free)))
