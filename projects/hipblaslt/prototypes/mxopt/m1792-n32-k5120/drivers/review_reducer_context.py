# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Pair trim controls in the generated predecessor's late reducer context."""
from pathlib import Path
import hashlib, json, subprocess as sp
import hazscan

W = Path(__file__).resolve().parent
records = json.loads((W / 'specs/hand-row-probes.json').read_text())
hazards = []
for M in [1792]:
    for transformed in [False, True]:
        name = 'predecessor-' + ('map-split-index-' if transformed else '') + 'four-peer-context'
        source = W / 'hand-costs' / f'm{M}-{name}.s'
        t = source.read_text()
        mark = 's_mov_b32 s96, 0                                   // reduce state\n'
        assert t.count(mark) == 1
        t = t.replace(mark, mark + 's_branch label_TE_Skip // probe: native post-loop before late partial publication, like generated predecessor\n', 1)
        p = source.with_name(f'm{M}-{name}-late-reducer.s')
        p.write_text(t)
        sp.run(['/opt/rocm/llvm/bin/clang', '-x', 'assembler', '-target', 'amdgcn-amd-amdhsa', '-mcpu=gfx950', '-c', str(p), '-o', str(p.with_suffix('.o'))], check=True)
        sp.run(['/opt/rocm/llvm/bin/ld.lld', '-shared', str(p.with_suffix('.o')), '-o', str(p.with_suffix('.hsaco'))], check=True)
        scan = hazscan.scan(p)
        assert scan['sites'] == 0, (p, scan)
        r = dict(M=M, label='cost-row-' + name + '-late-reducer', path=str(p.relative_to(W)), sha256=hashlib.sha256(p.read_bytes()).hexdigest(), row=4, description='Use the existing guarded late partial/reducer path after native post-loop setup instead of early tail publication; match generated predecessor reducer position and fixed four-peer count. ' + ('Apply exact generated map/split-index trim.' if transformed else 'Keep original mapping and split-index loop.'))
        records.append(r)
        hazards.append(dict(**r, scan=scan))
(W / 'specs/hand-row-probes.json').write_text(json.dumps(records, indent=2) + '\n')
(W / 'evidence/review1/reducer-context-hand-hazards.json').write_text(json.dumps(hazards, indent=2) + '\n')
print('LATE_REDUCER_PROBES', len(hazards), 'TOTAL', len(records))
