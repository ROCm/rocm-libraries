# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from pathlib import Path
import concurrent.futures,subprocess,sys
W=Path(__file__).resolve().parents[1]
def run(p):
 tag=p.name.removesuffix('-candidates.json')
 with (W/'results'/f'{tag}-generate.log').open('a') as f:return tag,subprocess.run([sys.executable,str(W/'drivers/generate.py'),tag],stdout=f,stderr=subprocess.STDOUT).returncode
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 for tag,rc in pool.map(run,[p for p in sorted((W/'specs').glob('*-candidates.json')) if not p.name.startswith('4096_32')]):print(tag,rc,flush=True)
