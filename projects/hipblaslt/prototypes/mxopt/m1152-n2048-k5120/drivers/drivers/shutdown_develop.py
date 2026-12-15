"""Stop only this task's containers after its owned GPU queues finish."""
from pathlib import Path
import json,subprocess as sp,shutil,time
w=Path('/dev/shm/rkayaith-conv2048-develop-20261214/workspace')
for pid in (2003363,2044995,2060891):
 p=Path('/proc')/str(pid)/'cmdline'
 if p.exists():
  cmd=p.read_bytes().replace(b'\0',b' ').decode()
  assert 'conv2048-queue' not in cmd,(pid,cmd)
def snapshot(gpu,bdf):
 p=Path('/sys/bus/pci/devices')/bdf
 return dict(gpu=gpu,bdf=bdf,busy=int((p/'gpu_busy_percent').read_text()),vram=int((p/'mem_info_vram_used').read_text()),processes=json.loads(sp.check_output(['amd-smi','process','-g',str(gpu),'--json'])))
record=dict(before=[snapshot(3,'0000:75:00.0'),snapshot(4,'0000:85:00.0')],containers=[])
for suffix in ('gpu3','gpu4','cpu'):
 name='rkayaith-aiter-custom-hipblaslt-image-conv2048-develop-'+suffix
 d=json.loads(sp.check_output(['docker','inspect',name]))[0]
 assert d['Config']['Labels']['task']=='round8/conv2048'
 assert d['Config']['Labels']['workspace']=='aiter-custom-hipblaslt-image'
 if d['State']['Running']:sp.run(['docker','stop',name],check=True)
 end=json.loads(sp.check_output(['docker','inspect',name]))[0]
 assert not end['State']['Running']
 record['containers'].append(dict(name=name,id=end['Id'],running=False))
time.sleep(3)
record['after']=[snapshot(3,'0000:75:00.0'),snapshot(4,'0000:85:00.0')]
assert all(x['busy']==0 and x['vram']<400000000 for x in record['after'])
record['root_free_bytes']=shutil.disk_usage('/').free
assert record['root_free_bytes']>=50*2**30
record['pass_']=True
p=w/'evidence/shutdown-develop.json';p.write_text(json.dumps(record,indent=2)+'\n');print('PASS owned containers stopped; GPUs3/4 idle; root floor',record['root_free_bytes'])
