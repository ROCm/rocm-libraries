# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import subprocess,json,hashlib,math
W=Path(__file__).resolve().parents[1];CO=W/'checkout';P=CO/'projects/hipblaslt/prototypes/mxopt';base='mxopt-v20';cases=['m4096-n32-k1280','m8192-n32-k1280','m25600-n32-k6144','m1152-n2048-k5120'];report={}
def original(c):return json.loads(subprocess.check_output(['git','-C',str(CO),'show',base+':'+str((P/c/'results.json').relative_to(CO))]))
for c in cases:
 a=original(c)['shapes'][0];b=json.loads((P/c/'results.json').read_text())['shapes'][0]
 if c==cases[-1]:
  assert b['rows'][2:]==a['rows'][2:]
  assert all(b['rows'][1].get(k)==a['rows'][1].get(k) for k in ['config','params','median_us','per_order_us','mxopts','kernel','kernel_sha256'])
  assert math.isclose(b['rows'][1]['delta_prev_us'],b['rows'][1]['median_us']-b['rows'][0]['median_us'],abs_tol=1e-12)
  for mode in [0,1]:
   r=b['rows'][0];url=r['kernel'] if mode else r['kernel_plsin0'];h=r['kernel_sha256'] if mode else r['kernel_plsin0_sha256'];assert hashlib.sha256((CO/url.split('/{TAG}/')[1]).read_bytes()).hexdigest()==h
 else:
  assert len(a['rows'])==len(b['rows']);assert b['rows'][2:]==a['rows'][2:];assert b['rows'][0]==a['rows'][0]
  for k in a['rows'][1]:
   if k not in ['required_by','required_by_evidence','description']:assert b['rows'][1][k]==a['rows'][1][k],(c,k)
 files=[x for x in (P/c).rglob('*') if x.is_file()];size=sum(x.stat().st_size for x in files);largest=max(x.stat().st_size for x in files);assert largest<10*2**20
 report[c]=dict(total_mib=size/2**20,max_file_mib=largest/2**20,rows=len(b['rows']),downstream_rows_exact=True)
changed=subprocess.check_output(['git','-C',str(CO),'diff','--name-only',base],text=True).splitlines();assert all(any(p.startswith(str((P/c).relative_to(CO))+'/') for c in cases) for p in changed)
commits=subprocess.check_output(['git','-C',str(CO),'log','--format=%H %s',base+'..HEAD'],text=True).splitlines();assert len(commits)==4 and all('mxopt results ' in c for c in commits)
report.update(generator_tree_identical=True,only_four_case_directories_changed=True,commits=commits,files_changed=changed)
(W/'results/final-integration-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='files_changed'},indent=2))
