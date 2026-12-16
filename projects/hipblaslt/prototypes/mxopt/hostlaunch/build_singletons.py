#!/usr/bin/env python3
"""Build each accepted source through normal library creation, then combine its records.

Each isolated build prevents normal symbol-based deduplication from discarding an
mxopt row. Only serialized library placement changes; generated sources are hashed
against the accepted files. No source or code-object bytes are patched.
"""
import argparse,concurrent.futures,copy,hashlib,json,os,shutil,subprocess,sys,zlib
from pathlib import Path
import msgpack,yaml
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cases',nargs='*');p.add_argument('--worker',action='store_true');p.add_argument('--jobs',type=int,default=8);a=p.parse_args();root=a.root
if a.worker:
 sys.path.insert(0,str(root/'workspace/checkout/projects/hipblaslt/tensilelite'))
 from tensilelite.create_library.run import main
 job=Path(a.cases[0]);prefix=Path(os.environ['ROCM_PATH'])
 sys.exit(main([str(job/'logic'),str(job/'build'),'HIP','--architecture','gfx950','--no-enumerate','--library-format','msgpack','--code-object-version','4','--cxx-compiler',str(prefix/'bin/amdclang++'),'--c-compiler',str(prefix/'bin/amdclang'),'--assembler',str(prefix/'llvm/bin/clang'),'--jobs','1','--verbose','0','--keep-build-tmp']))
cases=a.cases or [p.parent.name for p in sorted((root/'workspace/libraries').glob('*/indices.json'))]
jobs=[];gens_by_case={}
for case in cases:
 src=root/'workspace/libraries'/case;gens=json.loads((src/'indices.json').read_text());gens_by_case[case]=gens
 documents=[yaml.safe_load(p.read_text()) for p in sorted((src/'logic').glob('*.yaml'))]
 seen=set()
 for g in gens:
  if g['sha256'] in seen:continue
  seen.add(g['sha256']);job=root/'workspace/singletons'/case/g['sha256'];job.mkdir(parents=True,exist_ok=True)
  index=g['row']*2+1-g['mode']
  for document in documents:
   found=[s for s in document['Solutions'] if s['SolutionIndex']==index]
   if found:break
  assert len(found)==1,(case,index)
  doc=copy.deepcopy(document);doc['Solutions']=found
  (job/'logic').mkdir(exist_ok=True);(job/'logic/gfx950.yaml').write_text(yaml.safe_dump(doc,sort_keys=False))
  jobs.append((case,g,job))
def build(job):
 case,g,path=job
 if not (path/'identity.json').exists():
  with (path/'build.log').open('w') as log:
   subprocess.run([sys.executable,str(Path(__file__).resolve()),str(root),str(path),'--worker'],stdout=log,stderr=subprocess.STDOUT,check=True)
  sources=list((path/'build').rglob('*.s'))
  matching=[p for p in sources if hashlib.sha256(p.read_bytes()).hexdigest()==g['sha256']]
  assert matching,(case,g['row'],g['mode'],'normal build emitted wrong source',[(str(p),hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources])
  dats=list((path/'build/library/gfx950').glob('TensileLibrary_F*.dat.zlib'));assert len(dats)==1
  data=msgpack.unpackb(zlib.decompress(dats[0].read_bytes()),raw=False,strict_map_key=False);assert len(data['solutions'])==1
  sol=data['solutions'][0];co=dats[0].with_name(dats[0].name.replace('.dat.zlib','.co'));assert co.is_file(),(str(co),list(co.parent.iterdir()))
  target=root/'overlays'/case/'lib/hipblaslt/library/gfx950'/('mxopt-'+g['sha256']+'.co');shutil.copyfile(co,target)
  (path/'identity.json').write_text(json.dumps(dict(accepted_sha256=g['sha256'],normal_source_sha256=g['sha256'],code_object_sha256=hashlib.sha256(co.read_bytes()).hexdigest(),code_object_file=target.name,solution=sol),indent=2)+'\n')
 print('SINGLETON_BUILT',case,g['row'],g['mode'],flush=True)
 return job
with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:list(pool.map(build,jobs))
for case,gens in gens_by_case.items():
 library=root/'overlays'/case/'lib/hipblaslt/library/gfx950';identities={g['sha256']:json.loads((root/'workspace/singletons'/case/g['sha256']/'identity.json').read_text()) for g in gens}
 for dat in library.glob('TensileLibrary_F*.dat.zlib'):
  original=dat.read_bytes();backup=dat.with_suffix(dat.suffix+'.before-singletons');backup.write_bytes(original) if not backup.exists() else None
  data=msgpack.unpackb(zlib.decompress(original),raw=False,strict_map_key=False)
  for i,old in enumerate(data['solutions']):
   g=next(g for g in gens if g['solution_index']==old['index']);identity=identities[g['sha256']];new=copy.deepcopy(identity['solution'])
   new['index']=old['index'];new['libraryLogicIndex']=old['libraryLogicIndex'];new['mxoptHostCodeObject']=identity['code_object_file'];data['solutions'][i]=new
   assert new['kernelName']==g['kernel_name'];g['code_object_file']=identity['code_object_file'];g['code_object_sha256']=identity['code_object_sha256'];g['normal_source_sha256']=identity['normal_source_sha256']
  dat.write_bytes(zlib.compress(msgpack.packb(data,use_bin_type=True)))
 (root/'workspace/libraries'/case/'indices.json').write_text(json.dumps(gens,indent=2)+'\n')
 manifest=dict(case=case,rows=len(gens),unique_sources=len(identities),normal_build_source_identity_pass=True,records=[{k:g[k] for k in ['row','mode','solution_index','sha256','normal_source_sha256','kernel_name','code_object_file','code_object_sha256']} for g in gens])
 (root/'workspace/libraries'/case/'singleton-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('CASE_SINGLETONS_READY',case,len(gens),flush=True)
