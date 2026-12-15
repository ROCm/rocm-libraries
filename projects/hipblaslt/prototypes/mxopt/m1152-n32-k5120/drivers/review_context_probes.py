# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Hand-only controls for predecessor resources and direct-entry placement."""
from pathlib import Path
import hashlib, json, re, subprocess as sp
import hazscan

W = Path(__file__).resolve().parent
D = W / 'hand-costs'
records = json.loads((W / 'specs/hand-row-probes.json').read_text())
hazards = []

def add(m, name, text, row, description):
    p = D / f'm{m}-{name}.s'
    p.write_text(text)
    sp.run(['/opt/rocm/llvm/bin/clang', '-x', 'assembler', '-target', 'amdgcn-amd-amdhsa', '-mcpu=gfx950', '-c', str(p), '-o', str(p.with_suffix('.o'))], check=True)
    sp.run(['/opt/rocm/llvm/bin/ld.lld', '-shared', str(p.with_suffix('.o')), '-o', str(p.with_suffix('.hsaco'))], check=True)
    scan = hazscan.scan(p)
    assert scan['sites'] == 0, (name, scan)
    record = dict(M=m, label='cost-row-' + name, path=str(p.relative_to(W)), sha256=hashlib.sha256(p.read_bytes()).hexdigest(), row=row, description=description)
    records.append(record)
    hazards.append(dict(**record, scan=scan))

for M in [1152]:
    hand = json.loads((W / f'specs/hand-m{M}.json').read_text())
    original = lambda i: (W.parent / 'kernels/hand' / Path(hand[i+1]['kernel_path']).name).read_text()
    for transformed in [False, True]:
        t = (D / f'm{M}-predecessor-map-split-index.s').read_text() if transformed else original(4)
        for prefix in ['TE', 'TL']:
            a = t.index('s_mov_b32 s98, 0', t.index('label_' + prefix + '_Split:'))
            b = t.index('label_' + prefix + '_NDone:', a) + len('label_' + prefix + '_NDone:\n')
            t = t[:a] + 's_mov_b32 s98, 4 // predecessor context: generated reducer already fixes four peers\n' + t[b:]
        add(M, 'predecessor-' + ('map-split-index-' if transformed else '') + 'four-peer-context', t, 4, 'Match the generated predecessor fixed four-peer count, replacing the hand independent peer-count loop; ' + ('also apply exact generated tile mapping and split-index division.' if transformed else 'retain original tile mapping and split-index loop.'))
    t = (D / f'm{M}-register-no-bridge.s').read_text()
    assert t.count('.amdhsa_accum_offset 256') == 1 and t.count('.amdhsa_next_free_vgpr 272') == 1
    t = t.replace('.amdhsa_accum_offset 256', '.amdhsa_accum_offset 240', 1).replace('.amdhsa_next_free_vgpr 272', '.amdhsa_next_free_vgpr 256', 1)
    t = re.sub(r'(\.vgpr_count:\s*)256', r'\g<1>240', t)
    add(M, 'register-no-bridge-generated-vgpr-context', t, 9, 'Retain the nineteen ordered native-to-FP address shifts, remove redundant saves, and match generated predecessor 240 vector plus 16 accumulator register allocation. Exact ring path uses at most v239; fixed successor remains 256 plus 16.')
    # h12 already places resources early; generated direct entry keeps those resources
    # at ring exit and caches D/strides in VGPRs across its native argument ABI.
    t = (D / f'm{M}-direct-late-resources.s').read_text()
    a = t.index('s_waitcnt lgkmcnt(0) // scalar scales')
    b = a + re.search(r's_waitcnt vmcnt\(\d+\) // all 4 partials', t[a:]).start()
    fold = t[a:b]
    t = t[:a] + t[b:]
    a = t.index('s_nop 7 // MFMA results -> accvgpr reads')
    t = t[:a] + fold + t[a:]
    add(M, 'direct-generated-resource-fold-placement', t, 12, 'Jointly match generated ring-exit resource setup and scalar folding on every workgroup, instead of hand entry resources and final-arrival-only fold; exact instructions, compute and outputs retained.')
    cache = ''.join(f'v_mov_b32 v{208+i}, s{s}\n' for i, s in enumerate([48,49,52,53]))
    restore = ''.join(f'v_readfirstlane_b32 s{s}, v{208+i}\n' for i, s in enumerate([48,49,52,53]))
    mark = 's_waitcnt lgkmcnt(0) // kernargs\n'
    assert t.count(mark) == 1
    t = t.replace(mark, mark + cache, 1)
    mark = 's_lshl_b32 s20, s16, 12'
    assert t.count(mark) == 1
    t = t.replace(mark, restore + mark, 1)
    add(M, 'direct-generated-resource-fold-output-abi', t, 12, 'Joint ring-exit resource/fold placement plus four-VGPR D-pointer/stride preservation matching generated direct entry; interaction measured on exact hand direct row, rather than borrowed from a later final row.')

(W / 'specs/hand-row-probes.json').write_text(json.dumps(records, indent=2) + '\n')
(W / 'evidence/review1/context-hand-hazards.json').write_text(json.dumps(hazards, indent=2) + '\n')
print('CONTEXT_PROBES', len(hazards), 'TOTAL', len(records))
