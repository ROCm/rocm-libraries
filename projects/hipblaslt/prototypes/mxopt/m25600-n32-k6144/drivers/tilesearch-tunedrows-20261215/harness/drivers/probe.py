# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import json,time
R=Path('/dev/shm/rkayaith-tilesearch-20261215')
print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
for g in range(2,8):
 W=R/f'gpu{g}/workspace';s=[];paired=[]
 for p in sorted((W/'results').glob('*-screen-summary.json'),key=lambda p:p.stat().st_mtime):
  d=json.loads(p.read_text());s.append(f'{p.stem.removesuffix("-screen-summary")} {len(d["scores"])}/{d["jobs"]} valid; {len(d["failures"])} failures')
 for p in sorted((W/'results').glob('*-paired-summary.json')):
  d=json.loads(p.read_text());vs=d['variants'];names=[n for n in vs if n.startswith('c') and n!='current_tuned'];best=min(names,key=lambda n:vs[n]['median_us']) if names else 'current_tuned';paired.append(f'{p.stem}: tuned {vs["current_tuned"]["median_us"]:.3f}, best {best} {vs[best]["median_us"]:.3f}; orders {d["orders"]}')
 pidfile=W/'results/worker-pid.json';pid=json.loads(pidfile.read_text())['pid'] if pidfile.exists() else 0;alive=Path(f'/proc/{pid}/cmdline').exists();log=(W/'results/worker.log').read_text().splitlines() if (W/'results/worker.log').exists() else (W/'results/install.log').read_text().splitlines()[-3:]
 print(f'GPU{g} worker {pid} alive={alive}; '+('; '.join(s) if s else 'starting'))
 print('\n'.join(paired));print('LOG',[s[:180] for s in log[-4:]])
 if (W/'results/recovery.log').exists():print('RECOVERY',(W/'results/recovery.log').read_text().splitlines()[-4:])
 for name in ['ready-launch.log','fix-legacy.log']:
  if (W/'results'/name).exists():print(name,[s[:180] for s in (W/'results'/name).read_text().splitlines()[-4:]])
