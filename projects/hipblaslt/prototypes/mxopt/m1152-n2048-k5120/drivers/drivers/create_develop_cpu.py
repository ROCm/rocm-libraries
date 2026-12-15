# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import subprocess as s,json,shutil
r=Path('/dev/shm/rkayaith-conv2048-develop-20261214');shared=Path('/dev/shm/rkayaith-devbase-20261214/shared');name='rkayaith-aiter-custom-hipblaslt-image-conv2048-develop-cpu'
assert shutil.disk_usage('/').free>=50*2**30
assert s.run(['docker','inspect',name],stdout=s.DEVNULL,stderr=s.DEVNULL).returncode!=0
args=['docker','create','--name',name,'--label','task=round8/conv2048','--user','root','--ipc=host','--security-opt','seccomp=unconfined']
for src,dst,mode in [(r/'workspace','/workspace','rw'),(r/'venv','/venv','rw'),(shared/'venv/archives','/venv/archives','ro'),(shared/'env','/env','ro'),(shared/'develop-rocm','/opt/rocm','ro'),(shared,str(shared),'ro')]:args+=['-v',f'{src}:{dst}:{mode}']
args+=['-w','/workspace','sha256:04d8773313bfc2661b799a554a024c67d0109964c7cddc2fc3bb5fc4f7e5fcb8','sleep','infinity']
s.run(args,check=True);s.run(['docker','start',name],check=True)
