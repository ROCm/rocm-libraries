from pathlib import Path
import json,subprocess as sp,shutil,time
R=Path('/dev/shm/rkayaith-convsk32-develop-20261214');audit={'containers':{},'gpus':{}}
for G in [6,7]:
 W=R/f'gpu{G}/workspace';d=json.loads((W/'results/all-kernel-drift-audit.json').read_text());assert d['pass_'] and d['max_drift']<=.02
 M={6:1152,7:1792}[G];tag=json.loads((W/f'specs/prefix-m{M}-manifest.json').read_text())[0]['id'];assert tag==f'convsk32-review1-final8-m{M}'
 assert all((W/f'results/{tag}-std-r{i}.json').exists() for i in [1,2,3])
 runs=[json.loads((W/f'results/{tag}-std-r{i}.json').read_text()) for i in [1,2,3]];actual=max(max(x['timing'][k]['median_us'] for x in runs)/min(x['timing'][k]['median_us'] for x in runs)-1 for k in runs[0]['timing']);assert actual<=.02 and abs(actual-d['max_drift'])<1e-12
 C=f'rkayaith-aiter-custom-hipblaslt-image-convsk32-gpu{G}-develop';info=json.loads(sp.check_output(['docker','inspect',C]))[0]
 assert info['Config']['Labels']['task']=='round8/convsk32';assert any(x['Source']==str(W) for x in info['Mounts']),info['Mounts']
 for p in sp.check_output(['docker','top',C,'-eo','pid,comm'],text=True).splitlines()[1:]:assert not any(x in p for x in ['python','rt.py']),p
 sp.run(['docker','stop',C],check=True,stdout=sp.DEVNULL)
 audit['containers'][C]=json.loads(sp.check_output(['docker','inspect',C]))[0]['State']
for G,BUS in [(6,'e5'),(7,'f5')]:
 B=Path('/sys/bus/pci/devices')/f'0000:{BUS}:00.0'
 for i in range(10):
  busy=int((B/'gpu_busy_percent').read_text());vram=int((B/'mem_info_vram_used').read_text())
  if busy==0 and vram<400000000:break
  time.sleep(2)
 assert busy==0 and vram<400000000,(G,busy,vram)
 audit['gpus'][str(G)]={'busy_percent':busy,'vram_bytes':vram,'processes':json.loads(sp.check_output(['amd-smi','process','-g',str(G),'--json']))}
audit['root_free_bytes']=shutil.disk_usage('/').free;assert audit['root_free_bytes']>=50*2**30;audit['remote_artifacts_retained']=True;audit['timestamp']=time.time()
(R/'control/final-stop-audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))
