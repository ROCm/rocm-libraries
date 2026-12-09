# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4/5 SRD num_records encoding: PacksSrdNumRecordsIntoSrd1 mirrors the (12,5) literal.

gfx125x packs the low 7 bits of a buffer descriptor's num_records into Srd+1[31:25]
(a 25-bit split encoding). The SRD shift / ShadowLimit-restore / null-check paths
(KernelWriterAssembly._shiftSrdImpl, .vecSrdNonNullMask, KernelWriter
restoreShadowLimitSrd, StreamK.shiftSrd) used to gate that repacking on
self.states.version[:2] == (12, 5); they now read the PacksSrdNumRecordsIntoSrd1
archCap from initArchCaps (rocisa hardware_caps.hpp).

This is a version-gated (mirror) cap, so by construction it equals the old literal on
every arch. gfx1250 is covered by the byte-identical A/B harness; this test covers the
equivalence on the arches the harness cannot reach, asserting the cap is true for
gfx1250 (12.5.0 / 12.5.1) and false everywhere else.
"""

import os
import shutil

import pytest

import rocisa

# isa, wavefront, expected PacksSrdNumRecordsIntoSrd1 (== (isa[:2] == (12, 5)))
_CASES = [
    ((9, 0, 10), 64, 0),
    ((9, 4, 2),  64, 0),
    ((9, 5, 0),  64, 0),
    ((10, 3, 0), 32, 0),
    ((11, 0, 0), 32, 0),
    ((11, 7, 0), 32, 0),
    ((12, 0, 0), 32, 0),
    ((12, 0, 1), 32, 0),
    ((12, 5, 0), 32, 1),  # gfx1250
    ((12, 5, 1), 32, 1),  # gfx1251: same 12.5 SRD encoding
]


def _assembler():
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    search_path = os.pathsep.join([
        os.path.join(rocm_path, "bin"),
        os.path.join(rocm_path, "lib", "llvm", "bin"),
    ])
    return shutil.which("amdclang++", path=search_path) or "amdclang++"


@pytest.mark.parametrize("isa, wavefront, expected", _CASES, ids=lambda v: str(v))
def test_packs_srd_num_records_mirrors_12_5(isa, wavefront, expected):
    ri = rocisa.rocIsa.getInstance()
    prev = ri.getKernel()
    ri.init(isa, _assembler(), False)
    ri.setKernel(isa, wavefront)
    try:
        caps = ri.getArchCaps()
        assert caps["PacksSrdNumRecordsIntoSrd1"] == expected, (
            f"PacksSrdNumRecordsIntoSrd1 on gfx{isa} = {caps['PacksSrdNumRecordsIntoSrd1']}, "
            f"expected {expected} (must mirror the old (12,5) SRD num_records gate)"
        )
    finally:
        ri.setKernel(tuple(prev.isa), prev.wavefrontSize)
