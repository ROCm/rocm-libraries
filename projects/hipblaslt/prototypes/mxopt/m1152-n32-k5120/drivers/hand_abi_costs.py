# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Measure the generated entry's preserved D/stride ABI using hand-only probes."""
from pathlib import Path
import hashlib,json
W=Path(__file__).resolve().parents[1];records=[];M=1152
for suffix,source in [('output-abi',W/'reference-hand/32_5120_1152-nt32_d-alt.s'),('joint-placement-output-abi',W/'hand-costs/m1152-late-resources-early-fold.s')]:
 text=source.read_text()
 cache=''.join(f'v_mov_b32 v{208+i}, s{s}\n' for i,s in enumerate([48,49,52,53]))
 restore=''.join(f'v_readfirstlane_b32 s{s}, v{208+i}\n' for i,s in enumerate([48,49,52,53]))
 mark='s_waitcnt lgkmcnt(0) // kernargs\n';assert text.count(mark)==1;text=text.replace(mark,mark+cache,1)
 mark='s_lshl_b32 s20, s16, 12';assert text.count(mark)==1;text=text.replace(mark,restore+mark,1)
 path=W/'hand-costs'/f'm{M}-{suffix}.s';path.write_text(text)
 records.append(dict(M=M,label='cost-'+suffix,path=str(path.relative_to(W)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),description='Value-preserving hand-only probe: cache D pointer and two strides in four VGPRs after kernargs and recover them before D/workspace resources, matching the generated native-ABI preservation; '+('includes measured late resource and early scalar fold placements.' if suffix.startswith('joint') else 'other hand placements unchanged.')))
for suffix,source in [('early-accumulator-zero',W/'reference-hand/32_5120_1152-nt32_d-alt.s'),('all-placement-output-abi',W/'hand-costs/m1152-joint-placement-output-abi.s')]:
 text=source.read_text();zeros=''.join(f'v_accvgpr_write acc{i}, 0\n' for i in range(16));assert text.count(zeros)==1;text=text.replace(zeros,'',1)
 mark='/* scale panels for the whole split';assert text.count(mark)==1;text=text.replace(mark,zeros+mark,1)
 path=W/'hand-costs'/f'm{M}-{suffix}.s';path.write_text(text)
 records.append(dict(M=M,label='cost-'+suffix,path=str(path.relative_to(W)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),description='Value-preserving hand-only probe: initialize the same16accumulators before scale/activation seed issue, matching generated placement; '+('includes output-ABI caching, late resources and early scalar fold.' if suffix.startswith('all') else 'other hand placements unchanged.')))
(W/'specs/hand-abi-costs.json').write_text(json.dumps(records,indent=2)+'\n')
