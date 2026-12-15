"""Independently prototype B2 persistent next-tile prefetch with DP controls."""
from pathlib import Path
import json,hashlib,subprocess as sp,sys,shutil
import hazscan
W=Path(__file__).resolve().parents[1];assert shutil.disk_usage('/').free>=100*2**30
D=W/'kernels/largen2/generated';variants=[]
for name,pap in [('regen4-lean-dp',0),('regen4-lean-pap-dp',1)]:
 cmd=[sys.executable,str(W/'patches/generate_largen_variants.py'),'--name',name,'--waves','2x2','--lean','--directory','largen2','--override','TileProcessingStrategy="DataParallel"']
 if pap:cmd+=['--override','PrefetchAcrossPersistent=1']
 sp.run(cmd,check=True,cwd=W)
 src=D/(name+'.s');raw=D/(name+'-betapad.s');raw.write_text(src.read_text().replace('.set sgprSkPartialIdx, sgprBeta+0','.set sgprSkPartialIdx, sgprBetapad+0'))
 q=D/(name+'-fixed.s');audit=hazscan.fix(raw,q);assert audit['remaining']==0
 audit.update(parent_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),output_sha256=hashlib.sha256(q.read_bytes()).hexdigest(),generator_correction='Use allocated betapad alias for partial index')
 (D/(name+'-hazard-audit.json')).write_text(json.dumps(audit,indent=2)+'\n')
 for label,code in [(name,q),(name+'-alpha',D/(name+'-alpha.s'))]:
  if code!=q:sp.run([sys.executable,str(W/'patches/generated_source_patch.py'),str(q),str(code),'--alpha-one'],check=True,cwd=W)
  n=label.replace('-','_');variants.append(dict(label=n,spec=n+'=plain:/workspace/'+str(code.relative_to(W))+':3200:8196:block=256,info0=0,nosk=1',sha256=hashlib.sha256(code.read_bytes()).hexdigest()))
row=json.loads((W/'specs/largen2-corrected-manifest.json').read_text())[0]
row.update(id='largen2-pipeline',variants=[v for v in row['variants'] if v['label'] in ['prod','regen4_dtl','regen4_dtl_alpha','regen4_dtl_lean','regen4_lean','regen4_lean_alpha']]+variants+[v for v in row['variants'] if v['label']=='regen4_dtl_lean_alpha'])
(W/'specs/largen2-pipeline-manifest.json').write_text(json.dumps([row],indent=2)+'\n')
print('B2_PIPELINE_PREPARED',len(row['variants']),flush=True)
