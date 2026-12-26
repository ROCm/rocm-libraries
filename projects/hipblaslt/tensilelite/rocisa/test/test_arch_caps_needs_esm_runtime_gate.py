# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4 (bucket-B straggler): NeedsEsmRuntimeGate mirrors the gfx1200 ESMRuntimeGate gate.

gfx1200 (Navi4, (12,0)) needs the Expert-Scheduling-Mode runtime gate: when ESM is on, the kernel
emits an extra runtime check (see KernelWriterAssembly / Signature, keyed on
ExpertSchedulingMode > 0 && ESMRuntimeGate). SolutionStructs/Solution.py used to set ESMRuntimeGate
from tuple(state["ISA"])[:2] == (12, 0); it now reads the NeedsEsmRuntimeGate archCap.

Minor-wide (12,0), distinct from gfx1250 (12,5). This is a version-gated (mirror) cap,
byte-identical to the old literal by construction. The A/B harness is gfx1250-only (cap False),
so the gfx1200 True branch is covered here instead.

archCapsForIsa is pure (no init/setKernel/assembler needed), so the cap is checked directly.
"""

import pytest

import rocisa

# isa, expected NeedsEsmRuntimeGate (True only on gfx1200 (12,0), minor-wide)
_CASES = [
    ((9, 4, 2),  0),
    ((9, 5, 0),  0),
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((12, 0, 0), 1),  # gfx1200: ESM runtime gate
    ((12, 0, 1), 1),  # (12,0) is minor-wide
    ((12, 5, 0), 0),  # gfx1250 is (12,5), not gated
    ((12, 5, 1), 0),
]


@pytest.mark.parametrize("isa, expected", _CASES, ids=lambda v: str(v))
def test_needs_esm_runtime_gate_mirrors_gfx1200(isa, expected):
    caps = rocisa.archCapsForIsa(isa)
    assert caps["NeedsEsmRuntimeGate"] == expected, (
        f"NeedsEsmRuntimeGate on gfx{isa} = {caps['NeedsEsmRuntimeGate']}, "
        f"expected {expected} (True only on gfx1200 (12,0))"
    )
