# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Measure value-preserving hand resource and scalar-fold placement costs."""
from pathlib import Path
import hashlib,json,re
W=Path(__file__).resolve().parents[1];D=W/'hand-costs';D.mkdir(exist_ok=True);records=[]
for M,suffix in [(1152,'nt32_d'),(1792,'nt1792_p')]:
 base=(W/f'reference-hand/32_5120_{M}-{suffix}-alt.s').read_text()
 a=base.index('s_lshl_b32 s20, s16, 12');b=base.index('/* scale panels for the whole split',a);resource=base[a:b]
 a=base.index('s_waitcnt lgkmcnt(0) // scalar scales');b=a+re.search(r's_waitcnt vmcnt\(\d+\) // partial 1 landed',base[a:]).start();fold=base[a:b]
 for label,moveres,movefold in [('late-resources',True,False),('early-fold',False,True),('late-resources-early-fold',True,True)]:
  text=base
  if moveres:text=text.replace(resource,'',1)
  if movefold:text=text.replace(fold,'',1)
  target=text.index('s_nop 7 // MFMA results -> accvgpr reads')
  text=text[:target]+(resource if moveres else '')+(fold if movefold else '')+text[target:]
  p=D/f'm{M}-{label}.s';p.write_text(text)
  records.append(dict(M=M,label='cost-'+label,path=str(p.relative_to(W)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),description='Hand-only value-preserving placement probe: '+('move workspace/flag/output SRD and D-coordinate setup to ring exit; ' if moveres else '')+('move scalar scale folding from after peer loads to ring exit on all workgroups; ' if movefold else '')+'match the generated placements without modifying generated assembly.'))
(W/'specs/hand-costs.json').write_text(json.dumps(records,indent=2)+'\n')
