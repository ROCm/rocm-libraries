import json
from pathlib import Path
r=Path(__file__).resolve().parent;hashes=json.loads((r/'accepted-kernel-hashes.json').read_text());out={}
def sha(url):return hashes.get(url.split('/prototypes/mxopt/',1)[-1])
for p in (r/'checkout/projects/hipblaslt/prototypes/mxopt').glob('*/results.json'):
 sh=json.loads(p.read_text())['shapes'][0];rows=sh['rows'];case=p.parent.name;bs={}
 for i,row in enumerate(rows):
  for mode in (1,0):
   target=row['kernel'] if mode else row.get('kernel_plsin0') or row.get('plsin0_kernel') or row['kernel'].replace('plsin1','plsin0')
   digest=sha(target);val=row.get('median_us') if mode else row.get('plsin0_us')
   if val is None and not mode:
    for other in sh.get('rows_by_plsin',{}).get('0',[]):
     if other.get('kernel')==target and sha(other['kernel'])==digest:val=other.get('median_us');break
   bs[f'row{i:02d}-p{mode}']=dict(sha256=digest,accepted_us=val)
 out[case]=dict(noise_us=sh.get('noise_us') or 0,slots=sh.get('slots') or json.loads(p.read_text()).get('validation',{}).get('rotated_slots'),baselines=bs)
(r/'accepted-baselines.json').write_text(json.dumps(out,indent=2)+'\n')
