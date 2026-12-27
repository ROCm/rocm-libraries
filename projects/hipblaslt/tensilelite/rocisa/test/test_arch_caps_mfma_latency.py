# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat2 latency/hazard archCaps mirror the ISA version literals they replace.

These six caps were sunk into initArchCaps (rocisa hardware_caps.hpp) from
scattered ``kernel['ISA'] == IsaVersion(...)`` / ``getMFMAIssueLatency`` version
checks.  Each is a version-gated (mirror) cap, so its value on every arch must
equal the original literal by construction:

  MFMASmallTypeFastIssue  : {9,4,0},{9,4,1},{9,4,2},{9,5,0}  (CDNA3/4 fast issue)
  MFMAF8HalfDivisor       : {9,5,0}                          (gfx950 f8 mi_divisor 2)
  MFMAF16LatencyHalfM     : {9,5,0}                          (gfx950 f16 miLatency M/2)
  MFMAF64x4MiDependency   : {9,0,10} -> 4 else 0             (gfx90a double 4x4x4x4 gap)
  HasMiVALUInstrDataHazard: {12,5,0}                         (gfx1250 miVALU hazard)
  HasMxDependentLrWait    : {12,5,0}                         (gfx1250 MX dependent LR wait)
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


# isa, wavefront, expected values for the six caps (by construction == original literals)
_CASES = [
    # gfx90a: only the double-4x4x4x4 dependency gap (value 4)
    ((9, 0, 10), 64, dict(MFMASmallTypeFastIssue=0, MFMAF8HalfDivisor=0, MFMAF16LatencyHalfM=0,
                          MFMAF64x4MiDependency=4, HasMiVALUInstrDataHazard=0, HasMxDependentLrWait=0)),
    # gfx942 (CDNA3): small-type fast issue only
    ((9, 4, 2), 64, dict(MFMASmallTypeFastIssue=1, MFMAF8HalfDivisor=0, MFMAF16LatencyHalfM=0,
                         MFMAF64x4MiDependency=0, HasMiVALUInstrDataHazard=0, HasMxDependentLrWait=0)),
    # gfx950 (CDNA4): small-type fast issue + f8 half divisor + f16 half-M latency
    ((9, 5, 0), 64, dict(MFMASmallTypeFastIssue=1, MFMAF8HalfDivisor=1, MFMAF16LatencyHalfM=1,
                         MFMAF64x4MiDependency=0, HasMiVALUInstrDataHazard=0, HasMxDependentLrWait=0)),
    # gfx1250 (CDNA5): the two gfx1250 hazards only
    ((12, 5, 0), 32, dict(MFMASmallTypeFastIssue=0, MFMAF8HalfDivisor=0, MFMAF16LatencyHalfM=0,
                          MFMAF64x4MiDependency=0, HasMiVALUInstrDataHazard=1, HasMxDependentLrWait=1)),
    # gfx1200 (RDNA4): none of these facts apply
    ((12, 0, 0), 32, dict(MFMASmallTypeFastIssue=0, MFMAF8HalfDivisor=0, MFMAF16LatencyHalfM=0,
                          MFMAF64x4MiDependency=0, HasMiVALUInstrDataHazard=0, HasMxDependentLrWait=0)),
]


@pytest.mark.parametrize("isa, wavefront, expected", _CASES)
def test_mfma_latency_hazard_arch_caps(isa, wavefront, expected):
    ri = rocisa.rocIsa.getInstance()
    prev = ri.getKernel()
    ri.init(isa, _assembler(), False)
    ri.setKernel(isa, wavefront)
    try:
        caps = ri.getArchCaps()
        for name, want in expected.items():
            assert caps[name] == want, f"{name} on gfx{isa}: got {caps[name]}, want {want}"
    finally:
        ri.setKernel(tuple(prev.isa), prev.wavefrontSize)
