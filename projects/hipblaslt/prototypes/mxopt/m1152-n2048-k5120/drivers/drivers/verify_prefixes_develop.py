# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Verify archived owning prefixes without invoking Git outside the checkout."""
from pathlib import Path
import json,os,subprocess as sp,sys,hashlib
w=Path(__file__).resolve().parents[1];records=[]
for row in json.loads((w/'specs/review3-v11-prefixes.json').read_text()):
 sha=row['sha'];env=dict(os.environ,CONV_SOURCE_ROOT=str(w/'prefix-source'/sha),CONV_ALLOWED=','.join(x.replace('aihpblas','AIHPBLAS') for x in row['allowed']),CONV_OUTPUT='prefix-kernels/'+sha,CONV_RECORD='prefix-'+sha+'.json')
 log=w/'evidence'/('prefix-'+sha+'.log')
 with log.open('w') as f:r=sp.run([sys.executable,str(w/'drivers/generate.py')],env=env,stdout=f,stderr=sp.STDOUT)
 rec=dict(sha=sha,subject=row['subject'],pass_=False)
 if r.returncode:rec['error']=log.read_text()[-2000:]
 else:
  entries=json.loads((w/'evidence'/env['CONV_RECORD']).read_text());bad=[]
  for v in entries:
   p=w/os.environ.get('CONV_PREFIX_EXPECTED','develop-kernels')/f"{v['label']}-plsin{v['mode']}.s";expected=hashlib.sha256(p.read_bytes()).hexdigest()
   if v['sha256']!=expected:bad.append(dict(label=v['label'],mode=v['mode'],actual=v['sha256'],expected=expected))
  rec.update(pass_=not bad,kernels=len(entries),mismatches=bad)
 records.append(rec);(w/'evidence'/os.environ.get('CONV_PREFIX_RECORD','review3-v11-prefix-checks.json')).write_text(json.dumps(records,indent=2)+'\n');print('PASS' if rec['pass_'] else 'FAIL',row['subject'],rec.get('kernels'),flush=True)
print('PREFIX_SUMMARY',sum(r['pass_'] for r in records),len(records),flush=True)

assert records and all(r['pass_'] for r in records), [r for r in records if not r['pass_']]
