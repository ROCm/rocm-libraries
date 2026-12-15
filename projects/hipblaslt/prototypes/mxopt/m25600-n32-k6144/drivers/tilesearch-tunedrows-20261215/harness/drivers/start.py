# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,shutil,subprocess as sp,sys,time
from gpu_common import R,DEADLINE
A=R/'workspace';shared=Path(sys.argv[1]);prefix=Path(sys.argv[2]);archives=Path(sys.argv[3]);envroot=Path(sys.argv[4]);manifest=Path(sys.argv[5]);image='sha256:04d8773313bfc2661b799a554a024c67d0109964c7cddc2fc3bb5fc4f7e5fcb8'
assert shutil.disk_usage('/').free>=50*2**30
for g in (list(map(int,sys.argv[6:])) or [6,7]):
 assert g in range(2,8)
 dev=next(d for d in json.loads(sp.check_output(['amd-smi','list','--json'])) if int(d['gpu'])==g);bdf=dev['bdf'];pci=Path('/sys/bus/pci/devices')/bdf
 while True:
  assert time.time()<DEADLINE,'grant deadline reached'
  busy=int((pci/'gpu_busy_percent').read_text());vram=int((pci/'mem_info_vram_used').read_text());procs=json.loads(sp.check_output(['amd-smi','process','-g',str(g),'--json']));active=any(isinstance(p.get('process_info'),dict) and p['process_info']['memory_usage']['vram_mem']['value']>0 for d in procs for p in d.get('process_list',[]))
  (A/'results'/f'gpu{g}-preflight.json').write_text(json.dumps(dict(t=time.time(),busy=busy,vram=vram,processes=procs),indent=2)+'\n')
  if busy==0 and vram<400000000 and not active:break
  time.sleep(5)
 nodes=[]
 for p in Path('/sys/class/kfd/kfd/topology/nodes').glob('*/properties'):
  d=dict(x.split()[:2] for x in p.read_text().splitlines())
  if int(d.get('location_id',-1))==int(bdf[5:7]+bdf[8:10],16):nodes.append(d)
 assert len(nodes)==1;uuid='GPU-'+format(int(nodes[0]['unique_id']),'016x');D=R/f'gpu{g}';D.mkdir(exist_ok=True);(D/'venv').mkdir(exist_ok=True);W=D/'workspace';W.mkdir(exist_ok=True)
 for n in ['patches','asmlab','drivers']:shutil.copytree(A/n,W/n,dirs_exist_ok=True)
 for n in ['specs','results']:(W/n).mkdir(exist_ok=True)
 for n in ['python-packages.json','aiter-source-reference-hashes.json','aiter-source-reference.json']:shutil.copyfile(A/'specs'/n,W/'specs'/n)
 shutil.copyfile(manifest,W/'results/develop-installed-manifest.json');(W/'STATUS.md').write_text('# tilesearch GPU'+str(g)+'\n')
 C=f'rkayaith-aiter-custom-hipblaslt-image-tilesearch-gpu{g}';assert sp.run(['docker','inspect',C],stdout=sp.DEVNULL,stderr=sp.DEVNULL).returncode!=0
 drm=list((pci/'drm').iterdir());card=next(p.name for p in drm if p.name.startswith('card'));render=next(p.name for p in drm if p.name.startswith('render'))
 cmd=['docker','create','--name',C,'--label','workspace=aiter-custom-hipblaslt-image','--label','task=round8/tilesearch','--user','root','--device','/dev/kfd','--device','/dev/dri/'+card,'--device','/dev/dri/'+render,'--group-add','video','--group-add','render','--ipc=host','--security-opt','seccomp=unconfined','-e','ROCR_VISIBLE_DEVICES='+uuid,'-e','HIP_VISIBLE_DEVICES=0','-e','DEVBASE_ENV=develop']
 for src,dst,access in [(W,'/workspace','rw'),(D/'venv','/venv','rw'),(archives,'/venv/archives','ro'),(prefix,'/opt/rocm','ro'),(envroot,'/env','ro'),(A,'/sweep','ro')]:cmd+=['-v',f'{src}:{dst}:{access}']
 cmd+=['-w','/workspace',image,'sleep','infinity'];sp.run(cmd,check=True)
 audit=json.loads(sp.check_output(['docker','inspect',C]))[0];assert audit['Config']['Labels']['task']=='round8/tilesearch';assert str(W) in [m['Source'] for m in audit['Mounts']]
 rec=dict(gpu=g,bdf=bdf,uuid=uuid,container=C,workspace=str(W),preflight=dict(processes=procs,busy=0,vram=int((pci/'mem_info_vram_used').read_text())));(W/'results/resource.json').write_text(json.dumps(rec,indent=2)+'\n');(W/'results/container-inspect.json').write_text(json.dumps(audit,indent=2)+'\n');sp.run(['docker','start',C],check=True)
 with (W/'results/install.log').open('w') as f:
  p=sp.Popen(['docker','exec',C,'bash','-c','set -e; python3 -m venv /venv; source patches/env.sh; python -m pip install --no-cache-dir setuptools wheel; python drivers/install_environment.py; mkdir -p /venv/captures; ln -s /venv/captures results/cap; bash asmlab/shim/build.sh; python patches/smoke_torch.py; python patches/smoke_aiter.py; echo INSTALL_DONE'],stdout=f,stderr=sp.STDOUT)
 print('STARTED',g,C,p.pid,flush=True)
