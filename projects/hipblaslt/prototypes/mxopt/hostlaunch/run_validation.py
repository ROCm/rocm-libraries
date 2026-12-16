#!/usr/bin/env python3
import argparse,json,subprocess,concurrent.futures,datetime
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cases',nargs='+');p.add_argument('--smoke',action='store_true');p.add_argument('--rows',nargs='+',type=int);p.add_argument('--gpus',nargs='+',type=int,default=[4,5,6,7]);a=p.parse_args()
queues=[[] for _ in range(len(a.gpus))];i=0
for case in a.cases:
 for g in json.loads((a.root/'workspace/libraries'/case/'indices.json').read_text()):
  if a.rows is None or g['row'] in a.rows:queues[i%len(a.gpus)].append((case,g['row'],g['mode']));i+=1
def run(gpu,queue):
 for case,row,mode in queue:
  if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime(2026,12,16,23,30,tzinfo=datetime.timezone.utc):return
  out=a.root/'validation'/case/f'row{row:02d}-p{mode}';out.mkdir(parents=True,exist_ok=True)
  import shutil
  shutil.rmtree(out/'caps',ignore_errors=True)
  for old in ['result.json','process.json','classification.json']:(out/old).unlink(missing_ok=True)
  cmd=['bash',str(a.root/'launch_rows.sh'),str(gpu),case,str(row),str(mode)]+(['--smoke'] if a.smoke else [])
  with (out/'run.log').open('w') as log:
   try:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=120)
   except subprocess.TimeoutExpired:(out/'process.json').write_text(json.dumps({'error':'120s timeout'})+'\n');continue
  (out/'process.json').write_text(json.dumps({'exit_code':r.returncode})+'\n')
  print('ROW_FINISHED',gpu,case,row,mode,r.returncode,flush=True)
with concurrent.futures.ThreadPoolExecutor(len(a.gpus)) as pool:
 futures=[pool.submit(run,a.gpus[i],q) for i,q in enumerate(queues)]
 for f in futures:f.result()
