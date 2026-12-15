from pathlib import Path
import json,subprocess as sp,sys
G=int(sys.argv[1]);assert G in (6,7);M={6:1152,7:1792}[G];R=Path(f'/dev/shm/rkayaith-convsk32-develop-20261214/gpu{G}/workspace');manifest=json.loads((R/f'specs/prefix-m{M}-manifest.json').read_text())[0]
specs=sum((['--v',v['spec']] for v in manifest['variants'] if v['label'].startswith('g') and v['label']!='g0'),[])
# validate_prefix already checked ownership/idle; repeat its idle function here.
code=Path('/dev/shm/rkayaith-convsk32-develop-20261214/control/validate_prefix.py').read_text().split('env=dict(ASMLAB_T=')[0];sys.argv=[sys.argv[0],str(G)];scope={};exec(code,scope);scope['idle']()
cmd=['docker','exec','-e','ASMLAB_T=32','-e','ASMLAB_H1=5120','-e',f'ASMLAB_H2={M}','-e','RT_XROT=1','-e','RT_SLOTS=4','-e','RT_REPEAT=20','-e','RT_STRESS=300',f'rkayaith-aiter-custom-hipblaslt-image-convsk32-gpu{G}-develop','bash','-c','source patches/env.sh; exec "$@"','scalar','python','patches/scalar_rt.py','check',f'results/cap/hipbmm-32_5120_{M}','--out','results/scalar-scales.json',*specs]
with (R/'results/scalar-scales.log').open('w') as f:sp.run(cmd,stdout=f,stderr=sp.STDOUT,check=True)
d=json.loads((R/'results/scalar-scales.json').read_text());assert all(v['ok'] and v['deterministic'] and v['stress_mismatches']==0 for k,v in d['check'].items());print('SCALAR_SCALES_PASS',G,flush=True)
