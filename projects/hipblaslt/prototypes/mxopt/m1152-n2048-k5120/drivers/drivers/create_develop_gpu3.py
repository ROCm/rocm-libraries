# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Create the additionally granted GPU3 runtime with private writable caches."""
from pathlib import Path
import subprocess as sp,json,shutil,time
r=Path('/dev/shm/rkayaith-conv2048-develop-20261214');shared=Path('/dev/shm/rkayaith-devbase-20261214/shared');name='rkayaith-aiter-custom-hipblaslt-image-conv2048-develop-gpu3';gpu=3;bus=Path('/sys/bus/pci/devices/0000:75:00.0')
assert shutil.disk_usage('/').free>=50*2**30
assert sp.run(['docker','inspect',name],stdout=sp.DEVNULL,stderr=sp.DEVNULL).returncode!=0
assert int((bus/'gpu_busy_percent').read_text())==0 and int((bus/'mem_info_vram_used').read_text())<400000000
def foreign_snapshot():
 processes=json.loads(sp.check_output(['amd-smi','process','-g',str(gpu),'--json']))
 return {p['process_info']['pid']:(p['process_info']['memory_usage']['vram_mem']['value'],p['process_info']['usage']['gfx']['value']) for g in processes for p in g.get('process_list',[]) if isinstance(p.get('process_info'),dict)}
before=foreign_snapshot();time.sleep(2);after=foreign_snapshot()
assert all(vram==0 for vram,gfx in [*before.values(),*after.values()]),(before,after)
assert all(after[pid][1]==before[pid][1] for pid in before.keys() & after.keys()),(before,after)
assert int((bus/'gpu_busy_percent').read_text())==0
(r/'workspace/results/gpu3-create-idle.json').write_text(json.dumps(dict(before=before,after=after),indent=2)+'\n')
for p in Path('/sys/class/kfd/kfd/topology/nodes').glob('*/properties'):
 props=dict(l.split()[:2] for l in p.read_text().splitlines())
 if int(props.get('location_id','0'))==int('7500',16):break
else:raise AssertionError('GPU3 KFD topology unavailable')
card=next((bus/'drm').glob('card*')).name;uuid='GPU-'+format(int(props['unique_id']),'016x');render='renderD'+props['drm_render_minor']
venv=r/'venv-gpu3-final';assert not venv.exists()
clone="from pathlib import Path;import subprocess;dst=Path('/task/venv-gpu3-final');dst.mkdir();[subprocess.run(['cp','-al','/task/venv/'+p,str(dst)],check=True) for p in ('bin','include','lib','lib64','pyvenv.cfg')]"
with (r/'workspace/results/gpu3-venv-clone-final.log').open('w') as log:
 sp.run(['docker','run','--rm','--label','task=round8/conv2048','-v',str(r)+':/task','sha256:04d8773313bfc2661b799a554a024c67d0109964c7cddc2fc3bb5fc4f7e5fcb8','python3','-c',clone],check=True,stdout=log,stderr=sp.STDOUT)
args=['docker','create','--name',name,'--label','workspace=aiter-custom-hipblaslt-image','--label','task=round8/conv2048','--user','root','--ipc=host','--security-opt','seccomp=unconfined','--device','/dev/kfd','--device','/dev/dri/'+card,'--device','/dev/dri/'+render,'--group-add','video','--group-add','render','-e','ROCR_VISIBLE_DEVICES='+uuid,'-e','HIP_VISIBLE_DEVICES=0','-e','DEVBASE_GPU=3','-e','RT_BUS=75']
for src,dst,mode in [(r/'workspace','/workspace','rw'),(venv,'/venv','rw'),(shared/'venv/archives','/venv/archives','ro'),(shared/'env','/env','ro'),(shared/'develop-rocm','/opt/rocm','ro')]:args+=['-v',f'{src}:{dst}:{mode}']
args+=['-w','/workspace','sha256:04d8773313bfc2661b799a554a024c67d0109964c7cddc2fc3bb5fc4f7e5fcb8','sleep','infinity'];sp.run(args,check=True);sp.run(['docker','start',name],check=True)
record=json.loads(sp.check_output(['docker','inspect',name]))[0];(r/'workspace/results/container-develop-gpu3.json').write_text(json.dumps(record,indent=2)+'\n');print('CREATED',name,uuid,render)
