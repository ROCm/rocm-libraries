# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import gzip,hashlib,json,re,shutil
W=Path(__file__).resolve().parents[1];A=W/'artifacts';A.mkdir(exist_ok=True)
mapping={};entries=[]
for relative in ['patches/env.sh','patches/capture.sh','patches/rt.py','patches/capture.py','patches/fixture.py','patches/launch_bridge.py','patches/sustained.py','patches/hazscan.py','asmlab/scripts/lab.py','asmlab/scripts/capture.py','asmlab/scripts/fixture.py','asmlab/scripts/elfcode.py','asmlab/scripts/replay.py','asmlab/shim/build.sh','asmlab/shim/asmlab_shim.map','asmlab/shim/asmlab_shim.cpp']:
 p=W/relative;dst=A/relative;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
 entries.append(dict(original=relative,packed=relative,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size))
for p in (W/'patches/revisions').glob('*.py'):
 dst=A/p.relative_to(W);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
 entries.append(dict(original=str(p.relative_to(W)),packed=str(p.relative_to(W)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size))
for top in ['results','specs','incoming','drivers','harness-revisions']:
 for p in (W/top).rglob('*'):
  if not p.is_file() or p.is_symlink() or any(x in p.parts for x in ['__pycache__','build','cap']):continue
  if p.suffix not in ['.py','.json','.jsonl','.md','.log']:continue
  rel=p.relative_to(W);dst=A/rel;dst.parent.mkdir(parents=True,exist_ok=True)
  keep=p.suffix in ['.py','.md'] or p.name.endswith('-paired-summary.json') or p.name in ['final-summary.json','final-audit.json','cpu-inventory.json','assembly-audit.json','provenance-cpu.json']
  if keep:shutil.copyfile(p,dst)
  else:
   dst=dst.with_name(dst.name+'.gz')
   with gzip.GzipFile(filename=str(dst),mode='wb',mtime=0) as f:f.write(p.read_bytes())
  mapping[str(rel)]=str(dst.relative_to(W));entries.append(dict(original=str(rel),packed=str(dst.relative_to(A)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size))
kernels={}
for sp in (W/'incoming').glob('gpu*/results/*-paired-summary.json'):
 s=json.loads(sp.read_text());root=sp.parents[1];tag='_'.join(map(str,s['shape']));manifest=json.loads((root/'specs'/f'{tag}-finalists.json').read_text())[0];wanted=set(s['variants'])|{n+'p0' for n in s['variants'] if n.startswith('c') and n!='current_tuned'}
 for v in manifest['variants']:
  if v['label'] not in wanted or not v.get('sha256'):continue
  src=v['spec'].split(':')[1];p=W/src.removeprefix('/sweep/') if src.startswith('/sweep/') else root/src.removeprefix('/workspace/');h=hashlib.sha256(p.read_bytes()).hexdigest();assert h==v['sha256']
  dst=A/'kernels'/f'{h}.s';dst.parent.mkdir(exist_ok=True);shutil.copyfile(p,dst);kernels[h]=dict(path=str(dst.relative_to(A)),bytes=dst.stat().st_size)
report=(W/'RESULTS.md').read_text()
for original,packed in sorted(mapping.items(),key=lambda x:len(x[0]),reverse=True):report=report.replace(']('+original+')',']('+packed+')')
report=report.replace('](specs/)','](artifacts/specs/)').replace('](results/)','](artifacts/results/)')
report+='\nThe compact evidence package is [artifacts/](artifacts/). It retains all exact attempted configurations, successful/rejected generation ledgers, raw screened and paired timings, validation and GPU gates, the used capture/timing harness and shim sources, and plain assembly for every timed generated or comparator source and each finalist’s validated other mode. Other raw sweep sources remain task scratch and can be regenerated from the recorded configurations and stock revision.\n'
(W/'RESULTS.md').write_text(report);(A/'RESULTS.md').write_text(report.replace('](artifacts/',']('))
(A/'manifest.json').write_text(json.dumps(dict(files=entries,kernels=kernels),indent=2)+'\n')
for p in A.rglob('*'):
 if p.is_file():assert p.stat().st_size<=10*2**20,(p,p.stat().st_size)
size=sum(p.stat().st_size for p in A.rglob('*') if p.is_file());assert size<100*2**20,size
links=re.findall(r'\]\(([^)]+)\)',report)
for target in links:
 if not target.startswith(('http','/','#')):assert (W/target).exists(),target
print('PACK_PASS',len(entries),'data files',len(kernels),'plain sources',round(size/2**20,2),'MiB')
