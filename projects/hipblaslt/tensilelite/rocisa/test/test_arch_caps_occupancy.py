# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4/M2 occupancy-model archCaps mirror the ISA version literals they replace.

These three caps were sunk into initArchCaps (rocisa hardware_caps.hpp) from the
``version[0] == ...`` / ``version in (...)`` checks in KernelWriterAssembly's
getVgprOccupancy / getOccupancy.  Each is a version-gated (mirror) cap, so its
value on every arch must equal the original literal by construction:

  UsesLegacyOccupancyModel   : version[0]==10 or version[:2] in {(11,7),(12,5)}
  UsesWave64OccupancyDivisor : UsesLegacyOccupancyModel or version[0]==12
  SharesLdsPoolAcrossWGP     : version[0]==11

The gfx10 / gfx11 / gfx117x cases below are exactly the arches the gfx1250-only
A/B regression harness cannot reach, so this unit test is their complete
validation (the point of mirror caps: correctness by construction + unit test).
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


# isa, wavefront, expected values for the three occupancy caps
# (by construction == original KernelWriterAssembly literals)
_CASES = [
    # gfx90a / gfx942 / gfx950 (CDNA): modern model, per-workgroup LDS pool
    ((9, 0, 10), 64, dict(UsesLegacyOccupancyModel=0, UsesWave64OccupancyDivisor=0, SharesLdsPoolAcrossWGP=0, SkipsOccupancyVgprLimit=0, UsesModeledVgprOccupancyLimit=0)),
    ((9, 4, 2),  64, dict(UsesLegacyOccupancyModel=0, UsesWave64OccupancyDivisor=0, SharesLdsPoolAcrossWGP=0, SkipsOccupancyVgprLimit=0, UsesModeledVgprOccupancyLimit=0)),
    ((9, 5, 0),  64, dict(UsesLegacyOccupancyModel=0, UsesWave64OccupancyDivisor=0, SharesLdsPoolAcrossWGP=0, SkipsOccupancyVgprLimit=0, UsesModeledVgprOccupancyLimit=0)),
    # gfx1030 (gfx10): legacy model + wave64 divisor, no shared WGP pool
    ((10, 3, 0), 32, dict(UsesLegacyOccupancyModel=1, UsesWave64OccupancyDivisor=1, SharesLdsPoolAcrossWGP=0, SkipsOccupancyVgprLimit=0, UsesModeledVgprOccupancyLimit=0)),
    # gfx1100 (gfx11, non-117x): modern model, WGP shares the LDS pool (2x) and caps VGPR to the model
    ((11, 0, 0), 32, dict(UsesLegacyOccupancyModel=0, UsesWave64OccupancyDivisor=0, SharesLdsPoolAcrossWGP=1, SkipsOccupancyVgprLimit=0, UsesModeledVgprOccupancyLimit=1)),
    # gfx117x: legacy model + wave64 divisor + shared WGP pool + caps VGPR + skips the occupancy VGPR limit
    ((11, 7, 0), 32, dict(UsesLegacyOccupancyModel=1, UsesWave64OccupancyDivisor=1, SharesLdsPoolAcrossWGP=1, SkipsOccupancyVgprLimit=1, UsesModeledVgprOccupancyLimit=1)),
    ((11, 7, 1), 32, dict(UsesLegacyOccupancyModel=1, UsesWave64OccupancyDivisor=1, SharesLdsPoolAcrossWGP=1, SkipsOccupancyVgprLimit=1, UsesModeledVgprOccupancyLimit=1)),
    # gfx1200 (gfx12, non-12.5): modern model, gfx12 keeps the wave64 divisor and skips the occupancy VGPR limit
    ((12, 0, 0), 32, dict(UsesLegacyOccupancyModel=0, UsesWave64OccupancyDivisor=1, SharesLdsPoolAcrossWGP=0, SkipsOccupancyVgprLimit=1, UsesModeledVgprOccupancyLimit=0)),
    # gfx1250 (gfx12.5): legacy model + wave64 divisor, per-workgroup LDS pool, skips the occupancy VGPR limit
    ((12, 5, 0), 32, dict(UsesLegacyOccupancyModel=1, UsesWave64OccupancyDivisor=1, SharesLdsPoolAcrossWGP=0, SkipsOccupancyVgprLimit=1, UsesModeledVgprOccupancyLimit=0)),
]


@pytest.mark.parametrize("isa, wavefront, expected", _CASES)
def test_occupancy_model_arch_caps(isa, wavefront, expected):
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
