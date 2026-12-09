# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cat4: single-source the standalone CUOccupancy arch table on rocisa pure cap functions.

OccupancyMeasure._arch_caps_for_kernel used to hand-maintain the
(physical_vgpr, physical_sgpr, device_lds, max_waves_per_simd) constants per ISA and
whitelist which ISAs the wave64 occupancy formula applies to. Both are now sourced from
rocisa:

  * rocisa.archCapsForIsa(isa) / rocisa.regCapsForIsa(isa) recompute the caps purely from
    the ISA version (same initArchCaps/initRegisterCaps used at init time) with NO
    init()/setKernel()/assembler required -- this is what lets the custom-kernel fallback
    work for an ISA the singleton was never setKernel'd for.
  * archCap HasWave64CUOccupancyModel replaces the gfx9 / gfx1250 whitelist (True only on
    the arches whose ceil(numThreads/256) wave64 slot model is validated).

This test pins both: the pure functions are callable without any init, the new cap is
True exactly on gfx9 + gfx1250, and the four derived values match rocisa for the
supported arches (the single source of truth for OccupancyMeasure).
"""

import pytest

import rocisa


# isa, expected HasWave64CUOccupancyModel (True on gfx9 family and gfx1250 only)
_CAP_CASES = [
    ((9, 0, 6),  1),
    ((9, 0, 8),  1),
    ((9, 0, 10), 1),
    ((9, 4, 2),  1),
    ((9, 5, 0),  1),
    ((10, 3, 0), 0),
    ((11, 0, 0), 0),
    ((11, 7, 0), 0),
    ((12, 0, 0), 0),
    ((12, 0, 1), 0),
    ((12, 5, 0), 1),  # gfx1250
    ((12, 5, 1), 1),  # gfx1251: same 12.5 wave64 occupancy model
]


# isa -> (physical_vgpr, physical_sgpr, device_lds, max_waves_per_simd) that
# OccupancyMeasure._arch_caps_for_kernel derives from the rocisa caps:
#   physical_vgpr = MaxVgpr * (2 if ArchAccUnifiedRegs else 1)
#   physical_sgpr = PhysicalMaxSgpr
#   device_lds    = DeviceLDS
#   max_waves     = MaxWavesPerSimd
_DERIVED_CASES = [
    ((9, 0, 6),  (256,  800,  65536, 10)),  # non-unified gfx9
    ((9, 0, 8),  (256,  800,  65536, 10)),
    ((9, 0, 10), (512,  800,  65536,  8)),  # gfx90a: ArchAccUnifiedRegs, 64 KB LDS
    ((9, 4, 2),  (512,  800,  65536,  8)),  # gfx942
    ((9, 5, 0),  (512,  800, 163840,  8)),  # gfx950: 160 KB LDS
    ((12, 5, 0), (1024, 800, 327680, 10)),  # gfx1250: MaxVgpr=1024, 320 KB LDS
]


@pytest.mark.parametrize("isa, expected", _CAP_CASES, ids=lambda v: str(v))
def test_has_wave64_cu_occupancy_model_cap(isa, expected):
    """Pure archCapsForIsa needs no init/setKernel and gates gfx9 + gfx1250 only."""
    caps = rocisa.archCapsForIsa(isa)
    assert caps["HasWave64CUOccupancyModel"] == expected, (
        f"HasWave64CUOccupancyModel on gfx{isa} = {caps['HasWave64CUOccupancyModel']}, "
        f"expected {expected} (True only where the wave64 CUOccupancy formula is validated)"
    )


@pytest.mark.parametrize("isa, expected", _DERIVED_CASES, ids=lambda v: str(v))
def test_arch_caps_for_kernel_derived_values(isa, expected):
    """The four CUOccupancy inputs OccupancyMeasure derives must match rocisa exactly."""
    archCaps = rocisa.archCapsForIsa(isa)
    regCaps = rocisa.regCapsForIsa(isa)

    physical_vgpr = regCaps["MaxVgpr"] * (2 if archCaps.get("ArchAccUnifiedRegs") else 1)
    physical_sgpr = regCaps["PhysicalMaxSgpr"]
    device_lds = archCaps["DeviceLDS"]
    max_waves = archCaps["MaxWavesPerSimd"]

    assert (physical_vgpr, physical_sgpr, device_lds, max_waves) == expected, (
        f"derived caps on gfx{isa} = "
        f"{(physical_vgpr, physical_sgpr, device_lds, max_waves)}, expected {expected}"
    )


def test_pure_cap_functions_need_no_init():
    """archCapsForIsa / regCapsForIsa must work without ever calling init()/setKernel()."""
    # These are pure (ISA in -> caps out); calling them in isolation must not raise.
    archCaps = rocisa.archCapsForIsa((9, 5, 0))
    regCaps = rocisa.regCapsForIsa((9, 5, 0))
    assert archCaps["DeviceLDS"] == 163840
    assert regCaps["MaxVgpr"] == 256
    assert archCaps["ArchAccUnifiedRegs"] == 1
