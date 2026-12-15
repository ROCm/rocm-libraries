"""Generate the second study independently from its own full-CI capture."""
from pathlib import Path
import subprocess as sp,json,hashlib,struct,sys,shutil
from launch_bridge import elf_metadata,canonical
import hazscan
W=Path(__file__).resolve().parents[1];assert shutil.disk_usage('/').free>=100*2**30
assert (W/'results/largen1-complete.json').exists(), 'Finish B1 before starting B2'
C=W/'results/cap/hipbmm-8192_6144_25600';roles=json.loads((C/'roles.json').read_text());selected=[]
for candidate in sorted((C/'caps').glob('*/meta.json'),key=lambda q:int(q.parent.name)):
 raw=candidate.with_name('kernarg.bin').read_bytes();words=struct.unpack_from(f'<{len(raw)//8}Q',raw)
 if any(roles['Y']['ptr']<=v<roles['Y']['ptr']+roles['Y']['nbytes'] for v in words):selected.append((candidate,raw))
assert selected
cap,ka=selected[-1];m=json.loads(cap.read_text());sys.path.insert(0,str(W/'asmlab/scripts'));import lab;co=Path(m['code_object']);co=co if co.exists() else C/'co'/co.name;assert co.resolve().is_relative_to(C.resolve());elf=lab.unbundle(co)
md=next(x for x in elf_metadata(elf)['amdhsa.kernels'] if x['.name']==m['name']);args={canonical(x['.name']):x for x in md['.args']}
get=lambda n:struct.unpack_from('<I',ka,args[canonical(n)]['.offset'])[0]
word=get('kernel info1');info0=get('kernel info0');assert struct.unpack_from('<f',ka,args['alpha']['.offset'])[0]==1
(W/'specs/largen2-default-capture.json').write_text(json.dumps(dict(meta=m,arguments={n:get(n) for n in ['Gemm info','kernel info0','kernel info1','numWG','ItersPerTile','MagicNumberItersPerTile','MagicShiftItersPerTile','SKItersPerWG','skGrid','skTiles']},parent_elf_sha256=hashlib.sha256(elf.read_bytes()).hexdigest(),native_capture=str(C.relative_to(W))),indent=2)+'\n')
D=W/'kernels/largen2/generated';D.mkdir(parents=True,exist_ok=True)
generated=[('regen4',False,False,'2x2'),('regen4-lean',True,False,'2x2'),('regen4-dtl',False,True,'2x2'),('regen4-dtl-lean',True,True,'2x2'),('eightwave-lean',True,False,'2x4'),('half',False,False,'2x2'),('half-lean',True,False,'2x2'),('half-dtl',False,True,'2x2'),('half-dtl-lean',True,True,'2x2')]
vs=[dict(label='prod',spec='prod=plain:prod:0:0')]
def add(n,q,block=256):
 vs.append(dict(label=n.replace('-','_'),spec=n.replace('-','_')+'=plain:/workspace/'+str(q.relative_to(W))+':'+str(m['grid'][0])+':'+str(word)+':block='+str(block)+',info0='+str(info0)+',nosk=1',sha256=hashlib.sha256(q.read_bytes()).hexdigest()))
for name,lean,dtl,waves in generated:
 cmd=[sys.executable,str(W/'patches/generate_largen_variants.py'),'--directory','largen2','--name',name,'--waves',waves]
 if name.startswith('half'):cmd+=['--tile','128x256']
 if lean:cmd+=['--lean']
 if dtl:cmd+=['--override','DirectToLds=1']
 sp.run(cmd,check=True,cwd=W);src=D/(name+'.s');raw=src
 if lean:
  raw=D/(name+'-betapad.s');raw.write_text(src.read_text().replace('.set sgprSkPartialIdx, sgprBeta+0','.set sgprSkPartialIdx, sgprBetapad+0'))
 q=D/(name+'-fixed.s');audit=hazscan.fix(raw,q);assert audit['remaining']==0
 audit.update(parent_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),output_sha256=hashlib.sha256(q.read_bytes()).hexdigest(),generator_correction='Lean kernels use the allocated sgprBetapad for the partial-index alias.')
 (D/(name+'-hazard-audit.json')).write_text(json.dumps(audit,indent=2)+'\n');add(name,q,512 if waves=='2x4' else 256)
patches=[('regen4-dtl-fixed','regen4-dtl-alpha',['--alpha-one']),('regen4-lean-fixed','regen4-lean-alpha',['--alpha-one']),('regen4-lean-fixed','regen4-lean-sc1nt',['--store-sc1nt']),('regen4-lean-alpha','regen4-lean-alpha-sc1nt',['--store-sc1nt']),('regen4-fixed','regen4-alpha',['--alpha-one']),('regen4-alpha','regen4-alpha-sc1nt',['--store-sc1nt']),('regen4-dtl-lean-fixed','regen4-dtl-lean-alpha',['--alpha-one']),('regen4-dtl-lean-alpha','regen4-dtl-lean-alpha-sc1nt',['--store-sc1nt'])]
for parent,name in [('half-fixed','half-alpha'),('half-lean-fixed','half-lean-alpha'),('half-dtl-fixed','half-dtl-alpha'),('half-dtl-lean-fixed','half-dtl-lean-alpha'),('eightwave-lean-fixed','eightwave-lean-alpha')]:patches.append((parent,name,['--alpha-one']))
for parent,name,flags in patches:
 q=D/(name+'.s');sp.run([sys.executable,str(W/'patches/generated_source_patch.py'),str(D/(parent+'.s')),str(q),*flags],check=True,cwd=W);add(name,q,512 if name.startswith('eightwave') else 256)
row=dict(id='largen2-screen',shape='8192_6144_25600',M=25600,N=8192,K=6144,slots=3,sustained_required=True,variants=vs)
(W/'specs/largen2-screen-manifest.json').write_text(json.dumps([row],indent=2)+'\n');print('B2_PREPARED',len(vs),flush=True)
