# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Create the task's private develop runtime after the n15-17 queue ends."""
from pathlib import Path
import subprocess as s,json,shutil
r=Path('/dev/shm/rkayaith-conv2048-develop-20261214');shared=Path('/dev/shm/rkayaith-devbase-20261214/shared');name='rkayaith-aiter-custom-hipblaslt-image-conv2048-develop-gpu4';gpu=4;bdf='0000:85:00.0';bus=Path('/sys/bus/pci/devices')/bdf
assert shutil.disk_usage('/').free>=50*2**30
assert s.run(['docker','inspect',name],stdout=s.DEVNULL,stderr=s.DEVNULL).returncode!=0
assert int((bus/'gpu_busy_percent').read_text())==0 and int((bus/'mem_info_vram_used').read_text())<400000000
processes=json.loads(s.check_output(['amd-smi','process','-g',str(gpu),'--json']));assert not any(isinstance(p.get('process_info'),dict) for g in processes for p in g.get('process_list',[])),processes
props=dict(l.split()[:2] for l in Path('/sys/class/kfd/kfd/topology/nodes/7/properties').read_text().splitlines());assert int(props['location_id'])==int('8500',16)
card=next((bus/'drm').glob('card*')).name;uuid='GPU-'+format(int(props['unique_id']),'016x');render='renderD'+props['drm_render_minor']
args=['docker','create','--name',name,'--label','workspace=aiter-custom-hipblaslt-image','--label','task=round8/conv2048','--user','root','--ipc=host','--security-opt','seccomp=unconfined','--device','/dev/kfd','--device','/dev/dri/'+card,'--device','/dev/dri/'+render,'--group-add','video','--group-add','render','-e','ROCR_VISIBLE_DEVICES='+uuid,'-e','HIP_VISIBLE_DEVICES=0','-e','DEVBASE_GPU=4','-e','RT_BUS=85']
for src,dst,mode in [(r/'workspace','/workspace','rw'),(r/'venv','/venv','rw'),(shared/'venv/archives','/venv/archives','ro'),(shared/'env','/env','ro'),(shared/'develop-rocm','/opt/rocm','ro')]:args+=['-v',f'{src}:{dst}:{mode}']
args+=['-w','/workspace','sha256:04d8773313bfc2661b799a554a024c67d0109964c7cddc2fc3bb5fc4f7e5fcb8','sleep','infinity'];s.run(args,check=True);s.run(['docker','start',name],check=True)
record=json.loads(s.check_output(['docker','inspect',name]))[0];assert record['Config']['Labels']['task']=='round8/conv2048';(r/'workspace/results/container-develop-gpu4.json').write_text(json.dumps(record,indent=2)+'\n');print('CREATED',name,uuid,render)
