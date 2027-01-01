# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4/③ LDS no-op atomic gate: NeedsLdsNoopAtomic mirrors the (12,5) literal.

AsmMemoryHelpers.isLdsNoopAtomicIsa used to test tuple(kernel["ISA"][:2]) == (12, 5)
to decide whether a kernel emits the LDS no-op atomic that orders a DS store against
a later tensor access of the same LDS bytes (a gfx125x memory-ordering quirk). It now
reads the NeedsLdsNoopAtomic archCap from initArchCaps (rocisa hardware_caps.hpp).

This is a version-gated (mirror) cap, so by construction its value equals the old
literal on every arch. gfx1250 is covered by the byte-identical A/B harness; this test
covers the equivalence on the arches the harness cannot reach, asserting the cap is
true for gfx1250 (12.5.0 and 12.5.1) and false everywhere else.
"""

import os
import shutil

import pytest

import rocisa


def _assembler():
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    search_path = os.pathsep.join([
        os.path.join(rocm_path, "bin"),
        os.path.join(rocm_path, "lib", "llvm", "bin"),
    ])
    return shutil.which("amdclang++", path=search_path) or "amdclang++"


# isa, wavefront, expected NeedsLdsNoopAtomic (== (isa[:2] == (12, 5)))
#
# The list is the canonical membership of this cap: exactly the gfx125x targets. The
# boundary cases are deliberate -- they pin that the gate is the *tuple* (12, 5) and
# nothing weaker, so a future miswrite (e.g. minor == 5, or major == 12, or
# major == 12 and minor >= 5) is caught:
#   - (11, 5, x): minor == 5 but major 11  -> 0  (not "minor == 5")
#   - (12, 0, x): major 12 but minor 0      -> 0  (not "major == 12")
#   - (12, 6, 0): major 12, minor 6         -> 0  (not "(12, minor >= 5)")
_CASES = [
    ((9, 0, 0),  64, 0),  # gfx900
    ((9, 0, 10), 64, 0),  # gfx90a
    ((9, 4, 2),  64, 0),  # gfx942
    ((9, 5, 0),  64, 0),  # gfx950
    ((10, 3, 0), 32, 0),  # gfx1030
    ((11, 0, 0), 32, 0),  # gfx1100
    ((11, 0, 1), 32, 0),  # gfx1101
    ((11, 5, 0), 32, 0),  # gfx1150: minor == 5, major 11 -> excluded
    ((11, 5, 1), 32, 0),  # gfx1151: minor == 5, major 11 -> excluded
    ((11, 7, 0), 32, 0),  # gfx1170
    ((12, 0, 0), 32, 0),  # gfx1200: major 12, minor 0 -> excluded
    ((12, 0, 1), 32, 0),  # gfx1201: major 12, minor 0 -> excluded
    ((12, 5, 0), 32, 1),  # gfx1250: the only (12, 5) that needs it
    ((12, 5, 1), 32, 1),  # gfx1251: same 12.5 ordering quirk
    ((12, 6, 0), 32, 0),  # synthetic 12.6 boundary probe -> excluded
]


@pytest.mark.parametrize("isa, wavefront, expected", _CASES, ids=lambda v: str(v))
def test_needs_lds_noop_atomic_mirrors_12_5(isa, wavefront, expected):
    ri = rocisa.rocIsa.getInstance()
    prev = ri.getKernel()
    ri.init(isa, _assembler(), False)
    ri.setKernel(isa, wavefront)
    try:
        caps = ri.getArchCaps()
        assert caps["NeedsLdsNoopAtomic"] == expected, (
            f"NeedsLdsNoopAtomic on gfx{isa} = {caps['NeedsLdsNoopAtomic']}, "
            f"expected {expected} (must mirror the old (12,5) isLdsNoopAtomicIsa gate)"
        )
    finally:
        ri.setKernel(tuple(prev.isa), prev.wavefrontSize)
