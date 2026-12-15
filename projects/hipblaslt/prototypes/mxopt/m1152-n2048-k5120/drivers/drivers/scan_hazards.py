from pathlib import Path
import importlib.util,json,concurrent.futures,sys,os
W=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('hazscan',(W/'drivers/hazscan.py' if (W/'drivers/hazscan.py').exists() else W.parent/'bigstore/patches/hazscan.py'));hz=importlib.util.module_from_spec(spec);spec.loader.exec_module(hz)
def run(p):
 out=hz.scan(p)
 (W/'evidence'/os.environ.get('CONV_HAZARDS','hazards')/f'{p.stem}.json').write_text(json.dumps(out,indent=2))
 return p.name,out['sites'],out['counts'],out['warnings']
(W/'evidence'/os.environ.get('CONV_HAZARDS','hazards')).mkdir(exist_ok=True)
with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
 for result in pool.map(run,sorted((W/os.environ.get('CONV_KERNELS','generated')).glob('*.s'))):print(result,flush=True)
