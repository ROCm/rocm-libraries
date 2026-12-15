from pathlib import Path
import json,hashlib,torch,fixture,importlib.metadata
fixture.setup_environment()
original=fixture.logical_inputs
fixture.logical_inputs=lambda data,backend:original(data,'flydsl')
record={'versions':{k:importlib.metadata.version(k) for k in ('torch','triton','flydsl')},'checks':{}}
for backend in ('hipbmm','flydsl'):
 calls,roles,ref,info=fixture.build(backend,'probe',2)
 outputs=[f() for f in calls];torch.cuda.synchronize()
 checks=[fixture.strict_check(o,ref) for o in outputs]
 assert all(c['ok'] for c in checks),checks
 assert all(len({roles(i)[r].data_ptr() for i in range(2)})==2 for r in ('X','SX','W','SW'))
 record['checks'][backend]=checks
 record[backend+'_inputs']={r:hashlib.sha256(roles(0)[r].contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest() for r in ('X','SX','W','SW')}
record['mapped_libraries']=sorted({str(Path(l.split()[-1]).resolve()) for l in Path('/proc/self/maps').read_text().splitlines() if '/' in l and ('rocm' in l or 'hipblas' in l)})
record['jit_modules']=[str(p) for p in Path('/venv/cache-gpu3/aiter').rglob('*.so')]
assert record['jit_modules']
record['pass']=True
Path('/workspace/results/aiter-smoke-gpu3.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2),flush=True)
