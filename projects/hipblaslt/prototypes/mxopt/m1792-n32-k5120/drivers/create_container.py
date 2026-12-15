from pathlib import Path
import json,subprocess as sp,shutil
R=Path('/dev/shm/rkayaith-convsk32-20261214');S=Path('/dev/shm/rkayaith-devbase-20261214/shared');D=Path('/dev/shm/rkayaith-devbase-20261214/workspace')
assert shutil.disk_usage('/').free>=50*2**30
for gpu,bdf,node in [(6,'0000:e5:00.0',8),(7,'0000:f5:00.0',6)]:
 root=R/f'gpu{gpu}';w=root/'workspace';v=root/'venv';name=f'rkayaith-aiter-custom-hipblaslt-image-convsk32-gpu{gpu}'
 assert not root.exists() and sp.run(['docker','inspect',name],stdout=sp.DEVNULL,stderr=sp.DEVNULL).returncode!=0
 bus=Path('/sys/bus/pci/devices')/bdf;assert int((bus/'gpu_busy_percent').read_text())==0 and int((bus/'mem_info_vram_used').read_text())==297766912
 data=json.loads(sp.check_output(['amd-smi','process','-g',str(gpu),'--json']));assert not any(isinstance(p.get('process_info'),dict) for x in data for p in x.get('process_list',[])),data
 props=dict(l.split()[:2] for l in (Path('/sys/class/kfd/kfd/topology/nodes')/str(node)/'properties').read_text().splitlines());minor=props['drm_render_minor'];uuid='GPU-'+format(int(props['unique_id']),'016x');card=next((bus/'drm').glob('card*')).name
 w.mkdir(parents=True);v.mkdir();(w/'results').mkdir();(w/'specs').mkdir();(w/'drivers').mkdir();(w/'kernels').mkdir()
 for d in ['patches','asmlab']:shutil.copytree(D/d,w/d,symlinks=True)
 shim=w/'asmlab/shim/libasmlab_shim.so'
 if shim.exists():shim.unlink()
 for n in ['install_environment.py']:shutil.copy2(D/'drivers'/n,w/'drivers'/n)
 for n in ['python-packages.json','aiter-source-reference-hashes.json']:shutil.copy2(D/'specs'/n,w/'specs'/n)
 shutil.copy2(D/'results/branch-installed-manifest.json',w/'results/branch-installed-manifest.json')
 args=['docker','create','--name',name,'--label','workspace=aiter-custom-hipblaslt-image','--label','task=round8/convsk32','--user','root','--ipc=host','--security-opt','seccomp=unconfined','--device','/dev/kfd','--device','/dev/dri/'+card,'--device','/dev/dri/renderD'+minor,'--group-add','video','--group-add','render','-e','ROCR_VISIBLE_DEVICES='+uuid,'-e','HIP_VISIBLE_DEVICES=0','-e','DEVBASE_GPU='+str(gpu),'-e','RT_BUS='+bdf.split(':')[1],'-e','DEVBASE_ENV=branch']
 for src,dst,access in [(w,'/workspace','rw'),(v,'/venv','rw'),(S/'env','/env','ro'),(S/'venv/archives','/venv/archives','ro'),(S/'rocm','/opt/rocm','ro')]:args+=['-v',f'{src}:{dst}:{access}']
 args+=['-w','/workspace','sha256:04d8773313bfc2661b799a554a024c67d0109964c7cddc2fc3bb5fc4f7e5fcb8','sleep','infinity'];sp.run(args,check=True);sp.run(['docker','start',name],check=True)
 (w/'results/container-audit.json').write_bytes(sp.check_output(['docker','inspect',name]));(w/'results/ownership.json').write_text(json.dumps(dict(physical_gpu=gpu,bdf=bdf,uuid=uuid,render_minor=minor,container=name,branch_prefix=str(S/'rocm'),free_root=shutil.disk_usage('/').free)))
