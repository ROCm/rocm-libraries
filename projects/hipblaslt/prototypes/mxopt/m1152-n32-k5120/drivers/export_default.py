from pathlib import Path
import json,shutil,subprocess as sp,sys
G=int(sys.argv[1]);assert G in (6,7)
for G,M in [(G,{6:1152,7:1792}[G])]:
 R=Path(f'/dev/shm/rkayaith-convsk32-develop-20261214/gpu{G}');W=R/'workspace';C=f'rkayaith-aiter-custom-hipblaslt-image-convsk32-gpu{G}-develop'
 d=json.loads((W/f'results/convsk32-prefix-m{M}-std-r1.json').read_text())['variants']['prod']['capture'];O=W/'results/default-export';O.mkdir(exist_ok=True)
 (O/'default-meta.json').write_text(json.dumps(d,indent=2)+'\n');src=W/d['code_object'];shutil.copyfile(src,O/'default.co')
 base='/workspace/results/default-export/';llvm='/opt/rocm/llvm/bin/'
 sp.run(['docker','exec',C,llvm+'clang-offload-bundler','--unbundle','--type=o','--input='+base+'default.co','--output='+base+'default-gfx950.co','--targets=hipv4-amdgcn-amd-amdhsa--gfx950'],check=True)
 symbols=sp.check_output(['docker','exec',C,llvm+'llvm-readelf','-sW',base+'default-gfx950.co'],text=True)
 matches=[line.split() for line in symbols.splitlines() if line.split() and line.split()[-1]==d['kernel']]
 assert matches and all(x[1:]==matches[0][1:] for x in matches) and matches[0][3]=='FUNC'
 start,size=int(matches[0][1],16),int(matches[0][2])
 if size==0:
  following=[int(x[1],16) for line in symbols.splitlines() if len(x:=line.split())>=8 and x[3]=='FUNC' and x[6]==matches[0][6] and int(x[1],16)>start]
  assert following;size=min(following)-start
 assert size>0
 (O/'default-range.json').write_text(json.dumps(dict(symbol=d['kernel'],start_address=start,size_bytes=size,stop_address=start+size,range_method='symbol size or next function in same section; includes alignment padding for zero-size symbols'),indent=2)+'\n')
 with (O/'default.disasm').open('w') as f:sp.run(['docker','exec',C,llvm+'llvm-objdump','-d','--mcpu=gfx950','--start-address='+str(start),'--stop-address='+str(start+size),base+'default-gfx950.co'],stdout=f,check=True)
 print('EXPORTED',G,flush=True)
