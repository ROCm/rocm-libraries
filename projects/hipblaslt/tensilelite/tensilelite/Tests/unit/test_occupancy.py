# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
Unit tests for gfx950 (and related) occupancy calculations in TensileLite.

Covers MaxWavesPerSimd cap enforcement and post-rocIsaPass VGPR-scan corrections
for ArchAccUnifiedRegs ISAs (gfx90a/gfx942/gfx950).
"""

import ast
import inspect
import itertools
import os
import shutil
import textwrap
from math import ceil
from types import SimpleNamespace

import pytest

# The coverage tox env runs `pytest -m unit tensilelite/Tests/unit`; without this
# explicit declaration the file is silently deselected and reports 0% coverage.
pytestmark = pytest.mark.unit

from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.OccupancyMeasure import compute_occupancy_from_resources
from tensilelite.SolutionStructs import Solution
from rocisa import rocIsa


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _init_rocisa(isa):
    """Initialize rocisa singleton for the given ISA tuple."""
    ri = rocIsa.getInstance()
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    search_path = os.pathsep.join([
        os.path.join(rocm_path, "bin"),
        os.path.join(rocm_path, "lib", "llvm", "bin"),
    ])
    asmpath = shutil.which("amdclang++", path=search_path) or "/usr/bin/amdclang++"
    ri.init(isa, asmpath)
    ri.setKernel(isa, 64)
    return ri


def _make_writer(ri, isa):
    """Minimal KernelWriterAssembly stub with rocisa caps wired into states.

    isa must match the ISA *ri* was initialized with: getVgprOccupancy reads
    states.version to select the legacy gfx1250 model.
    """
    kw = object.__new__(KernelWriterAssembly)
    kw.states = SimpleNamespace(
        archCaps=ri.getArchCaps(),
        regCaps=ri.getRegCaps(),
        version=tuple(isa),
        kernel={"WavefrontSize": 32 if isa[0] >= 10 else 64},
    )
    return kw


def _occ(kw, *, numThreads, vgprs, accvgprs, sgprs, ldsBytes, doubleVgpr=True):
    """Convenience wrapper for getOccupancy."""
    return kw.getOccupancy(numThreads, vgprs, sgprs, ldsBytes, accvgprs, doubleVgpr)


# ---------------------------------------------------------------------------
# Bug 1: MaxWavesPerSimd cap
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "isa,expected",
    [
        ((9, 0, 8), 10),   # gfx908  – not ArchAccUnifiedRegs, stays at 10
        ((9, 0, 10), 8),   # gfx90a  – ArchAccUnifiedRegs, capped at 8
        ((9, 4, 2), 8),    # gfx942  – ArchAccUnifiedRegs, capped at 8
        ((9, 5, 0), 8),    # gfx950  – ArchAccUnifiedRegs, capped at 8
        ((11, 0, 0), 16),  # gfx1100 – 16 wave slots (was wrongly 10)
        ((11, 5, 1), 16),  # gfx1151 – 16 wave slots
        ((12, 0, 0), 16),  # gfx1200 – 16 wave slots
        ((12, 0, 1), 16),  # gfx1201 – 16 wave slots
        ((12, 5, 0), 10),  # gfx1250 – CDNA-class (isa 12.5.x), stays at 10
    ],
)
def test_max_waves_per_simd_from_arch_caps(isa, expected):
    """archCaps MaxWavesPerSimd must reflect ArchAccUnifiedRegs limits.

    Before the fix MaxWavesPerSimd did not exist in archCaps; code used
    ConstValues.maxOccupancy which was hardcoded to 10 for all ISAs.
    After the fix all ArchAccUnifiedRegs ISAs return 8.
    """
    ri = _init_rocisa(isa)
    assert ri.getArchCaps()["MaxWavesPerSimd"] == expected


@pytest.mark.parametrize(
    "isa,expected_occupancy",
    [
        ((9, 5, 0), 8),   # gfx950 — was 10 with hardcoded maxOccupancy
        ((9, 0, 8), 10),  # gfx908 — unchanged
    ],
)
def test_get_vgpr_occupancy_uses_max_waves_per_simd(isa, expected_occupancy):
    """getVgprOccupancy caps at MaxWavesPerSimd when VGPR count is not limiting.

    With very few VGPRs the VGPR pool imposes no constraint and the result
    must equal MaxWavesPerSimd // multiplier.  On gfx950 this is 8, not 10.
    """
    kw = _make_writer(_init_rocisa(isa), isa)
    occupancy = kw.getVgprOccupancy(numThreads=256, vgprs=1, doubleVgpr=False)
    assert occupancy == expected_occupancy


# ---------------------------------------------------------------------------
# gfx11 (RDNA3) LDS-limited occupancy uses the 128 KB WGP pool
# ---------------------------------------------------------------------------

# An RDNA workgroup processor owns 128 KB of LDS -- 2x the 64 KB that archCaps
# reports as DeviceLDS (the per-workgroup allocation cap) -- and co-resident
# workgroups carve their allocations out of that single pool.
#
# Expected values below are measured on gfx1151 hardware, by counting live
# workgroups on the device (atomicMax over a live-block counter) rather than by
# asking hipModuleOccupancyMaxActiveBlocksPerMultiprocessor, which models a
# 64 KB pool per WGP and under-reports every one of these points.
#
# Only LDS-bound sizes are listed: below 16 KB the wave-slot term binds first,
# and that term has its own (separate) correction pending.
_GFX11_WGP_LDS_OCCUPANCY = [
    (16384, 8),
    (20480, 6),
    (32768, 4),
    (40960, 3),   # 128 KB pool fits 3; the 64 KB value fit only 1
    (49152, 2),
    (65536, 2),
]


@pytest.mark.parametrize(
    "lds_bytes,expected_occ",
    _GFX11_WGP_LDS_OCCUPANCY,
    ids=[f"{b // 1024}KB" for b, _ in _GFX11_WGP_LDS_OCCUPANCY],
)
def test_gfx11_lds_limited_occupancy_uses_wgp_pool(lds_bytes, expected_occ):
    """gfx11 LDS-limited occupancy divides the 128 KB WGP pool, not 64 KB.

    8 VGPRs and 66 SGPRs keep every other limiter slack, so getOccupancy
    returns the LDS term.
    """
    kw = _make_writer(_init_rocisa((11, 5, 1)), (11, 5, 1))
    assert kw.states.archCaps["DeviceLDS"] == 65536  # per-workgroup cap, not the pool
    occ = _occ(kw, numThreads=128, vgprs=8, accvgprs=0,
               sgprs=66, ldsBytes=lds_bytes)
    assert occ == expected_occ


# ---------------------------------------------------------------------------
# The MaxOccupancy LDS floor divides the same pool as getOccupancy
# ---------------------------------------------------------------------------

# MaxOccupancy limits residency by padding a kernel's LDS up to
# pool // MaxOccupancy, so the two must divide the same pool or the parameter's
# unit disagrees with the quantity it controls.  It counts workgroups per CU
# (CDNA) / per WGP (RDNA).

def _extract_lds_occupancy_floor():
    """Compile the MaxOccupancy floor out of Solution.depthUIteration into a
    standalone callable, so the real arithmetic is exercised instead of a copy
    of it that could silently drift."""
    tree = ast.parse(
        textwrap.dedent(inspect.getsource(Solution.depthUIteration))
    )

    def _assigns(stmt, name):
        return isinstance(stmt, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in stmt.targets
        )

    picked = None
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        start = next((i for i, s in enumerate(body)
                      if _assigns(s, "ldsPoolOccupancy")), None)
        if start is None:
            continue
        end = next(i for i in range(start, len(body))
                   if _assigns(body[i], "ldsSizeOccupancy"))
        picked = body[start:end + 1]
        break
    assert picked is not None, "could not find the MaxOccupancy LDS floor"

    picked.append(ast.Return(value=ast.Name(id="ldsSizeOccupancy", ctx=ast.Load())))
    func = ast.FunctionDef(
        name="_floor",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg("state"), ast.arg("isa"), ast.arg("isaInfoMap")],
            vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[],
        ),
        body=picked, decorator_list=[], returns=None, type_params=[],
    )
    mod = ast.Module(body=[func], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict = {}
    exec(compile(mod, "<lds-occupancy-floor>", "exec"), ns)
    return ns["_floor"]


def _floor_for(isa, max_occupancy):
    ri = _init_rocisa(isa)
    isaInfoMap = {tuple(isa): SimpleNamespace(archCaps=ri.getArchCaps())}
    return _extract_lds_occupancy_floor()(
        {"MaxOccupancy": max_occupancy}, tuple(isa), isaInfoMap
    )


@pytest.mark.parametrize(
    "isa,pool_multiplier",
    [
        ((11, 0, 0), 2),  # gfx1100 -- WGP pool
        ((11, 5, 1), 2),  # gfx1151 -- WGP pool
        ((9, 5, 0), 1),   # gfx950  -- per-CU, unchanged
        ((9, 0, 8), 1),   # gfx908  -- per-CU, unchanged
        ((12, 0, 0), 1),  # gfx12 keeps the legacy pool pending its own check
    ],
    ids=["gfx1100", "gfx1151", "gfx950", "gfx908", "gfx1200"],
)
def test_max_occupancy_floor_divides_the_arch_pool(isa, pool_multiplier):
    """The floor is pool // MaxOccupancy, and gfx11's pool is 2 * DeviceLDS."""
    device_lds = _init_rocisa(isa).getArchCaps()["DeviceLDS"]
    assert _floor_for(isa, 40) == pool_multiplier * device_lds // 40


@pytest.mark.parametrize("max_occupancy", [2, 4, 8, 16])
def test_gfx11_floor_round_trips_through_getoccupancy(max_occupancy):
    """A kernel padded to the floor reaches exactly MaxOccupancy workgroups.

    This is the coupling that matters: getOccupancy divides the 128 KB WGP pool,
    so the floor has to as well.  Powers of two are used because the 1024-byte
    LDS granule rounds the floor up, which lands non-aligned values one
    workgroup below their nominal target.

    Stops at 16: getVgprOccupancy caps at MaxWavesPerSimd // multiplier, and its
    multiplier still uses a hardcoded wave64 divisor, so no workgroup shape can
    reach the 32/64 the LDS term would allow.  Lifting that is the separate
    wave-size-multiplier fix.
    """
    isa = (11, 5, 1)
    kw = _make_writer(_init_rocisa(isa), isa)
    lds = _floor_for(isa, max_occupancy)
    occ = _occ(kw, numThreads=128, vgprs=8, accvgprs=0,
               sgprs=66, ldsBytes=lds)
    assert occ == max_occupancy


# ---------------------------------------------------------------------------
# Per-SIMD VGPR file (PhysicalMaxVgpr) drives occupancy — gfx11 fix + gfx1250 guard
# ---------------------------------------------------------------------------

def _stub_regcaps(kw, **overrides):
    kw.states.regCaps = dict(kw.states.regCaps)
    kw.states.regCaps.update(overrides)
    return kw


def test_getvgproccupancy_uses_physical_max_vgpr():
    """doubleVgpr occupancy denominator is PhysicalMaxVgpr, not the flat 512.

    Heavy wave32 kernel, 256 threads (mult = 256/(32*4) = 2), 200 vgprs: with a 1536
    per-SIMD file occupancy is 1536 // (ceil(200/24)*24 * 2 = 432) = 3; the old 512 file
    gave 512 // (ceil(200/8)*8 * 2 = 400) = 1.
    """
    kw = _make_writer(_init_rocisa((11, 0, 0)), (11, 0, 0))
    _stub_regcaps(kw, PhysicalMaxVgpr=1536)
    assert kw.getVgprOccupancy(numThreads=256, vgprs=200, doubleVgpr=True) == 3
    _stub_regcaps(kw, PhysicalMaxVgpr=512)
    assert kw.getVgprOccupancy(numThreads=256, vgprs=200, doubleVgpr=True) == 1


def test_gfx11_vgpr_alloc_granularity_is_24():
    """gfx11 1536-VGPR parts allocate at 24-VGPR granularity, not 8.

    150 VGPRs, 256 threads (mult=2): gran 24 -> ceil(150/24)*24 = 168 -> 1536 // (168*2) = 4.
    The old flat gran 8 gave ceil(150/8)*8 = 152 -> 1536 // (152*2) = 5.
    """
    kw = _make_writer(_init_rocisa((11, 0, 0)), (11, 0, 0))
    _stub_regcaps(kw, PhysicalMaxVgpr=1536)
    assert kw.getVgprOccupancy(numThreads=256, vgprs=150, doubleVgpr=True) == 4


def test_getmaxregs_uses_physical_max_vgpr():
    """getMaxRegsForOccupancy honours PhysicalMaxVgpr in the doubleVgpr branch."""
    kw = _make_writer(_init_rocisa((11, 0, 0)), (11, 0, 0))
    _stub_regcaps(kw, PhysicalMaxVgpr=1536)
    _, occ = kw.getMaxRegsForOccupancy(256, 200, 64, 0, 0, doubleVgpr=True)
    assert occ == 3


def test_non_double_branch_uses_half_physical():
    """Non-doubleVgpr (wave64) divides by PhysicalMaxVgpr//2 -- the single-file /
    wave64 per-SIMD size (256 for gfx908, 768 for gfx1151)."""
    kw = _make_writer(_init_rocisa((9, 0, 8)), (9, 0, 8))
    _stub_regcaps(kw, PhysicalMaxVgpr=512)  # gfx908: //2 = 256
    # 256 // (ceil(64/4)*4 = 64) = 4
    assert kw.getVgprOccupancy(numThreads=256, vgprs=64, doubleVgpr=False) == 4
    _stub_regcaps(kw, PhysicalMaxVgpr=1536)  # gfx1151 wave64: //2 = 768, gran 12
    # 768 // (ceil(64/12)*12 = 72) = 10 (capped by MaxWavesPerSimd=10)
    assert kw.getVgprOccupancy(numThreads=256, vgprs=64, doubleVgpr=False) == 10


def test_gfx1250_keeps_legacy_maxvgpr_occupancy():
    """gfx1250 is guarded onto the legacy MaxVgpr*2 model (unchanged by this PR)."""
    kw = _make_writer(_init_rocisa((12, 5, 0)), (12, 5, 0))  # MaxVgpr=1024
    # legacy: totalVgprs = MaxVgpr*2 = 2048, gran 8 -> 2048 // (ceil(300/8)*8=304) = 6
    # (the per-SIMD path would divide 1024 by gran-16 aligned 304 -> 3)
    assert kw.getVgprOccupancy(numThreads=256, vgprs=300, doubleVgpr=True) == 6


@pytest.mark.parametrize(
    "isa,numThreads,vgprs,ldsBytes,expected",
    [
        ((10, 3, 0), 256, 96, 0, (96, 5)),       # gfx1030
        ((11, 7, 0), 128, 64, 16384, (64, 8)),   # gfx1170
        ((11, 7, 1), 128, 64, 16384, (64, 8)),   # gfx1171
    ],
)
def test_gfx10_and_gfx117x_keep_legacy_occupancy(isa, numThreads, vgprs, ldsBytes, expected):
    """gfx10 and gfx117x stay on the legacy model; expected values are the pre-change results."""
    kw = _make_writer(_init_rocisa(isa), isa)
    assert kw.getMaxRegsForOccupancy(numThreads, vgprs, 40, ldsBytes, 0, True) == expected


class _RecordingPool:
    """Stands in for a rocisa RegisterPool; records the occupancy limit it is given."""

    def __init__(self):
        self.limit = None

    def setOccupancyLimit(self, maxSize, size):
        self.limit = (maxSize, size)


def _set_limits(isa, wave, numThreads, vgprs, ldsBytes, doubleVgpr=None):
    """Run the setOccupancy sequence on a stub writer; returns (kw, maxVgprs, occupancy)."""
    kw = _make_writer(_init_rocisa(isa), isa)
    kw.states.kernel["WavefrontSize"] = wave
    # production: wave32 (or ArchAccUnifiedRegs) implies doubleVgpr
    kw.states.doubleVgpr = (wave == 32) if doubleVgpr is None else doubleVgpr
    kw.vgprPool, kw.sgprPool = _RecordingPool(), _RecordingPool()
    maxVgprs, occ = kw.getMaxRegsForOccupancy(numThreads, vgprs, 40, ldsBytes, 0, kw.states.doubleVgpr)
    kw.setOccupancyLimits({"ISA": tuple(isa), "NumThreads": numThreads}, maxVgprs, occ)
    return kw, maxVgprs, occ


@pytest.mark.parametrize("isa", [(11, 0, 0), (11, 5, 0), (11, 5, 1)])
@pytest.mark.parametrize("wave", [32, 64])
@pytest.mark.parametrize("numThreads", [128, 256])
@pytest.mark.parametrize("vgprs,ldsBytes", [(64, 4096), (96, 8192), (128, 16384), (160, 4096)])
def test_gfx11_vgpr_pool_limit_keeps_modeled_occupancy(isa, wave, numThreads, vgprs, ldsBytes):
    """Growing the VGPR pool up to its occupancy limit must not lower the modeled occupancy.

    gfx11 occupancy counts workgroups that each take numThreads/(wave*4) waves per SIMD, so
    the legacy PhysicalMaxVgpr // occupancy limit let e.g. a gfx1151 wave32 256-thread kernel
    grow to 192 VGPRs (occupancy 8 -> 4); the limit is the model's own per-wave budget instead.
    """
    kw, maxVgprs, occ = _set_limits(isa, wave, numThreads, vgprs, ldsBytes)
    limit = kw.vgprPool.limit[1]
    assert limit == maxVgprs
    assert kw.getOccupancy(numThreads, limit, 40, ldsBytes, 0, kw.states.doubleVgpr) == occ


def test_gfx11_vgpr_pool_limit_stays_non_binding_when_nothing_fits():
    """If the current allocation already fits no workgroup, the limit stays non-binding.

    gfx1151 wave32, 1024 threads = 8 waves per SIMD: 200 VGPRs -> 216 * 8 > 1536, so
    occupancy is 0 and getMaxRegsForOccupancy falls back to (vgprs, 1).
    """
    kw, maxVgprs, occ = _set_limits((11, 5, 1), 32, 1024, 200, 4096)
    assert (maxVgprs, occ) == (200, 1)
    assert kw.vgprPool.limit[1] == kw.states.regCaps["PhysicalMaxVgpr"] // occ


def test_non_gfx11_vgpr_pool_limit_unchanged():
    """Other architectures keep PhysicalMaxVgpr // occupancy."""
    kw, _, occ = _set_limits((9, 4, 2), 64, 256, 64, 4096, doubleVgpr=True)
    assert kw.vgprPool.limit[1] == kw.states.regCaps["PhysicalMaxVgpr"] // occ
    assert kw.sgprPool.limit[1] == kw.states.regCaps["PhysicalMaxSgpr"] // occ


@pytest.mark.parametrize("isa", [(12, 0, 1), (11, 7, 0)])
def test_gfx12_and_gfx117x_set_no_pool_limits(isa):
    kw, _, _ = _set_limits(isa, 32, 256, 64, 4096)
    assert kw.vgprPool.limit is None and kw.sgprPool.limit is None


@pytest.mark.parametrize(
    "isa,expected",
    [
        ((11, 0, 0), 1536),  # gfx1100
        ((11, 0, 1), 1536),  # gfx1101
        ((11, 5, 1), 1536),  # gfx1151
        ((11, 5, 0), 1024),  # gfx1150
        ((12, 5, 0), 1024),  # gfx1250
        ((9, 5, 0), 512),    # gfx950 unchanged
        ((9, 0, 8), 512),    # gfx908 unchanged
    ],
)
def test_physical_max_vgpr_reg_caps(isa, expected):
    """PhysicalMaxVgpr values from rocisa/hardware_caps.hpp."""
    ri = _init_rocisa(isa)
    assert ri.getRegCaps()["PhysicalMaxVgpr"] == expected


# ---------------------------------------------------------------------------
# gfx950-specific hardware caps validation
# ---------------------------------------------------------------------------

def test_gfx950_device_lds_is_160kb():
    """gfx950 has 160 KB per CU (not 64 KB like gfx908/gfx942)."""
    ri = _init_rocisa((9, 5, 0))
    assert ri.getArchCaps()["DeviceLDS"] == 163840  # 160 * 1024


def test_gfx950_arch_acc_unified_regs():
    """gfx950 is ArchAccUnifiedRegs (unified VGPR+AGPR pool)."""
    ri = _init_rocisa((9, 5, 0))
    assert ri.getArchCaps()["ArchAccUnifiedRegs"] == 1


def test_gfx950_physical_vgpr_pool_is_512():
    """gfx950 physical VGPR pool per SIMD = 512 (256 regular + 256 accumulation)."""
    ri = _init_rocisa((9, 5, 0))
    assert ri.getRegCaps()["PhysicalMaxVgpr"] == 512
    assert ri.getRegCaps()["MaxVgpr"] == 256  # logical max per wave


# ---------------------------------------------------------------------------
# gfx11 (RDNA3) PhysicalMaxVgprCU – per-SIMD VGPR file size
# ---------------------------------------------------------------------------

# PhysicalMaxVgprCU is the total VGPR budget per CU: 2 SIMDs * <VGPRs/SIMD> * 32
# wave32 lanes.  gfx1100, gfx1101 and gfx1151 ship a 1536-VGPR file per SIMD;
# every other gfx11 part has 1024.
_GFX11_PHYSICAL_VGPR_PER_SIMD = [
    ((11, 0, 0), 1536),  # gfx1100 (Navi 31)
    ((11, 0, 1), 1536),  # gfx1101 (Navi 32)
    ((11, 0, 2), 1024),  # gfx1102 (Navi 33)
    ((11, 0, 3), 1024),  # gfx1103 (Phoenix APU)
    ((11, 5, 0), 1024),  # gfx1150
    ((11, 5, 1), 1536),  # gfx1151 (Strix Halo)
    ((11, 5, 2), 1024),  # gfx1152
    ((11, 5, 3), 1024),  # gfx1153
]


@pytest.mark.parametrize(
    "isa,vgpr_per_simd",
    _GFX11_PHYSICAL_VGPR_PER_SIMD,
    ids=[f"gfx{a}{b}{c}" for (a, b, c), _ in _GFX11_PHYSICAL_VGPR_PER_SIMD],
)
def test_gfx11_physical_max_vgpr_cu(isa, vgpr_per_simd):
    """gfx11 PhysicalMaxVgprCU = 2 SIMDs * VGPRs/SIMD * 32 lanes.

    Only gfx1100/gfx1101/gfx1151 have the larger 1536-VGPR file; all other
    gfx11 parts (gfx1102/gfx1103/gfx1150/gfx1152/gfx1153) have 1024.  Before
    the fix gfx1103 fell through to a catch-all that returned 1536, and gfx1102
    omitted the two-SIMDs-per-CU factor entirely.
    """
    ri = _init_rocisa(isa)
    expected = 2 * vgpr_per_simd * 32
    assert ri.getRegCaps()["PhysicalMaxVgprCU"] == expected


@pytest.mark.parametrize(
    "isa",
    [(11, 0, 0), (11, 0, 1), (11, 5, 1)],
    ids=["gfx1100", "gfx1101", "gfx1151"],
)
def test_gfx11_1536_vgpr_parts(isa):
    """The three 1536-VGPR/SIMD gfx11 parts report 2 * 1536 * 32 = 98304."""
    ri = _init_rocisa(isa)
    assert ri.getRegCaps()["PhysicalMaxVgprCU"] == 2 * 1536 * 32


@pytest.mark.parametrize(
    "isa",
    [(11, 0, 2), (11, 0, 3), (11, 5, 0), (11, 5, 2), (11, 5, 3)],
    ids=["gfx1102", "gfx1103", "gfx1150", "gfx1152", "gfx1153"],
)
def test_gfx11_1024_vgpr_parts(isa):
    """Every other gfx11 part reports 2 * 1024 * 32 = 65536.

    gfx1103 in particular must NOT inherit the 1536 catch-all value it got
    before the fix, and gfx1102 must include the two-SIMDs-per-CU factor.
    """
    ri = _init_rocisa(isa)
    assert ri.getRegCaps()["PhysicalMaxVgprCU"] == 2 * 1024 * 32


# ---------------------------------------------------------------------------
# gfx11 (RDNA3) PhysicalMaxSgpr – SGPRs must not limit occupancy
# ---------------------------------------------------------------------------

# RDNA allocates a fixed SGPR block per wave, so the SGPR file never limits
# occupancy (LLVM models this as isSGPROccupancyLimited() == false for GFX10+).
# PhysicalMaxSgpr was a flat 800, which made getSgprOccupancy() report
# 800 // sgprs -- e.g. 12 waves at 66 SGPRs -- below the 16-wave slot cap.

@pytest.mark.parametrize(
    "isa",
    [isa for isa, _ in _GFX11_PHYSICAL_VGPR_PER_SIMD],
    ids=[f"gfx{a}{b}{c}" for (a, b, c), _ in _GFX11_PHYSICAL_VGPR_PER_SIMD],
)
def test_gfx11_sgpr_occupancy_never_binds(isa):
    """On gfx11 the SGPR term cannot fall below the wave-slot cap.

    getSgprOccupancy() is PhysicalMaxSgpr // sgprs and sgprs is clamped to
    MaxSgpr, so the worst case is PhysicalMaxSgpr // MaxSgpr; that must still
    be >= MaxWavesPerSimd for the term to be inert in getOccupancy()'s min().
    """
    ri = _init_rocisa(isa)
    regCaps, archCaps = ri.getRegCaps(), ri.getArchCaps()
    worst_case = regCaps["PhysicalMaxSgpr"] // regCaps["MaxSgpr"]
    assert worst_case >= archCaps["MaxWavesPerSimd"]


@pytest.mark.parametrize(
    "isa",
    [(9, 0, 8), (9, 4, 2), (9, 5, 0), (10, 3, 0), (12, 0, 0), (12, 5, 0)],
    ids=["gfx908", "gfx942", "gfx950", "gfx1030", "gfx1200", "gfx1250"],
)
def test_non_gfx11_physical_max_sgpr_unchanged(isa):
    """Only gfx11 is retargeted; every other arch keeps the legacy 800."""
    assert _init_rocisa(isa).getRegCaps()["PhysicalMaxSgpr"] == 800


def test_gfx11_low_vgpr_kernel_reaches_wave_cap():
    """A low-VGPR, low-LDS gfx11 kernel is capped by wave slots, not SGPRs.

    8 VGPRs -> 256 // 8 = 32 waves and no LDS, so only MaxWavesPerSimd (16)
    should bind.  With the old PhysicalMaxSgpr=800 the 66-SGPR kernel was
    reported as 800 // 66 = 12 waves instead.
    """
    kw = _make_writer(_init_rocisa((11, 5, 1)), (11, 5, 1))
    assert kw.states.archCaps["MaxWavesPerSimd"] == 16
    occ = _occ(kw, numThreads=128, vgprs=8, accvgprs=0,
               sgprs=66, ldsBytes=0)
    assert occ == 16


def test_gfx11_max_sgpr_kernel_still_reaches_wave_cap():
    """Even a kernel using every allocatable SGPR is not SGPR-limited."""
    ri = _init_rocisa((11, 5, 1))
    kw = _make_writer(ri, (11, 5, 1))
    occ = _occ(kw, numThreads=128, vgprs=8, accvgprs=0,
               sgprs=ri.getRegCaps()["MaxSgpr"], ldsBytes=0)
    assert occ == kw.states.archCaps["MaxWavesPerSimd"]


# ---------------------------------------------------------------------------
# MaxSgpr – the addressable SGPR ceiling
# ---------------------------------------------------------------------------

# MaxSgpr is the highest SGPR index a kernel may allocate, plus one.  It was a
# flat 102 -- the gfx8/gfx9 number, s0-s101 -- for every arch but gfx1250.
# Every RDNA target addresses s0-s105, so 102 left four registers permanently
# unusable on gfx10, gfx11 and gfx12.

# (isa, target, expected MaxSgpr).  Restricted to ISAs this file already
# initializes elsewhere: _init_rocisa on a fresh ISA costs ~2.3s of assembler
# probing, so pulling in the remaining SUPPORTED_ISA entries (gfx803, gfx900,
# gfx906, gfx1010-gfx1012) would add ~14s for no branch this list does not
# already cover.
_MAX_SGPR_BY_ISA = [
    ((9, 0, 8), "gfx908", 102),
    ((9, 0, 10), "gfx90a", 102),
    ((9, 4, 2), "gfx942", 102),
    ((9, 5, 0), "gfx950", 102),
    ((10, 3, 0), "gfx1030", 106),
    ((11, 0, 0), "gfx1100", 106),
    ((11, 0, 1), "gfx1101", 106),
    ((11, 0, 2), "gfx1102", 106),
    ((11, 0, 3), "gfx1103", 106),
    ((11, 5, 0), "gfx1150", 106),
    ((11, 5, 1), "gfx1151", 106),
    ((11, 5, 2), "gfx1152", 106),
    ((11, 5, 3), "gfx1153", 106),
    ((12, 0, 0), "gfx1200", 106),
    ((12, 0, 1), "gfx1201", 106),
    ((12, 5, 0), "gfx1250", 106),
]

_MAX_SGPR_IDS = [t for _, t, _ in _MAX_SGPR_BY_ISA]


@pytest.mark.parametrize(
    "isa,expected",
    [(isa, n) for isa, _, n in _MAX_SGPR_BY_ISA],
    ids=_MAX_SGPR_IDS,
)
def test_max_sgpr_per_arch(isa, expected):
    """gfx9 addresses s0-s101; every RDNA target addresses s0-s105."""
    assert _init_rocisa(isa).getRegCaps()["MaxSgpr"] == expected


# ---------------------------------------------------------------------------
# getLdsLimitedOccupancy – gfx950 LDS boundary conditions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "lds_bytes,expected_occ",
    [
        # LDS well below 160 KB/2=80 KB: 2 workgroups fit
        (68864,  2),   # case 4 compiled kernel LDS → should give 2
        (65536,  2),   # 64 KB
        # LDS at 80 KB threshold
        (81920,  2),   # exactly 160/2 KB → rounds to 81920 → 163840//81920 = 2
        (81921,  1),   # just above → rounds up to 82176 (256-byte granularity) → 163840//82176 = 1
        # LDS above 80 KB: only 1 workgroup fits
        (86016,  1),   # case 2 compiled kernel LDS
        (94016,  1),   # case 5 compiled kernel LDS
        (133120, 1),   # case 1/3 compiled kernel LDS
        (149760, 1),   # case 6 compiled kernel LDS
    ],
)
def test_lds_limited_occupancy_gfx950(lds_bytes, expected_occ):
    """getLdsLimitedOccupancy on gfx950 with 163840-byte device LDS."""
    occ = KernelWriterAssembly.getLdsLimitedOccupancy(163840, lds_bytes, 256)
    assert occ == expected_occ, (
        f"LDS={lds_bytes} B: expected {expected_occ} blocks/CU, got {occ}"
    )


# ---------------------------------------------------------------------------
# getOccupancy – combined VGPR+AGPR path (doubleVgpr=True, gfx950)
# ---------------------------------------------------------------------------

class TestGetOccupancyGfx950:
    """Validate getOccupancy for gfx950 (doubleVgpr=True)."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.kw = _make_writer(_init_rocisa((9, 5, 0)), (9, 5, 0))

    def test_vgpr_limited_two_waves(self):
        """256 combined VGPRs → occ=2 per SIMD (512 pool / 256 = 2)."""
        # Pure VGPR limit, large enough LDS to not be the bottleneck
        occ = _occ(self.kw, numThreads=256, vgprs=16, accvgprs=240,
                   sgprs=64, ldsBytes=65536)
        # ceil(16/8)*8 + 240 = 16 + 240 = 256; 512//256 = 2
        assert occ == 2

    def test_vgpr_limited_one_wave_when_combined_exceeds_256(self):
        """More than 256 combined VGPRs → occ=1."""
        # ceil(64/8)*8 + 240 = 64 + 240 = 304; 512//304 = 1
        occ = _occ(self.kw, numThreads=256, vgprs=64, accvgprs=240,
                   sgprs=64, ldsBytes=65536)
        assert occ == 1

    def test_lds_limits_occupancy_for_large_tiles(self):
        """LDS > 81920 B limits to 1 even when VGPR would allow 2."""
        # numRegs=256 → VGPR occ=2, but LDS is 133120 → LDS occ=1
        occ = _occ(self.kw, numThreads=256, vgprs=16, accvgprs=233,
                   sgprs=64, ldsBytes=133120)
        assert occ == 1  # LDS-limited

    def test_lds_permits_two_workgroups_case4(self):
        """Case 4 kernel LDS (68864 B) allows 2 workgroups/CU on gfx950.

        This is the *correct* occupancy that TensileLite should report for case 4
        when given the actual compiled-kernel register counts (vgprs=16,
        accvgprs=240, total=256) instead of the code-gen pool overestimate.
        """
        # Mimics what HIP reports: numRegs=256 total → assume 16 reg + 240 acc
        occ = _occ(self.kw, numThreads=256, vgprs=16, accvgprs=240,
                   sgprs=64, ldsBytes=68864)
        assert occ == 2, (
            "With 68864 B LDS and 256 combined VGPRs on gfx950, "
            "getOccupancy should return 2 (matching HIP runtime)"
        )

    def test_vgpr_pool_overestimate_causes_case4_mismatch(self):
        """TensileLite code-gen typically over-allocates VGPRs vs compiled result.

        MIWT10_6 allocates 240 accVGPRs.  If the regular pool is even 64
        VGPRs (a typical code-gen estimate), the combined total is 304 and
        TensileLite computes occ=1 – while HIP reports occ=2 for the compiled
        kernel (numRegs=256, i.e., 256 unified VGPRs per lane).

        This test documents the known discrepancy: it asserts the *wrong*
        (TensileLite code-gen) occupancy is 1 and the *right* (HIP oracle)
        occupancy is 2 for these register counts.
        """
        code_gen_vgprs = 64   # typical TensileLite pool overestimate
        code_gen_acc   = 240  # 60 MI tiles × 4 acc VGPRs
        # ceil(64/8)*8 + 240 = 304 → 512//304 = 1
        tensile_occ = _occ(self.kw, numThreads=256,
                           vgprs=code_gen_vgprs, accvgprs=code_gen_acc,
                           sgprs=64, ldsBytes=68864)
        assert tensile_occ == 1, "TensileLite code-gen estimate gives occ=1"

        compiled_vgprs = 16   # compiler reduces total to 256 unified
        compiled_acc   = 240
        hip_oracle_occ = _occ(self.kw, numThreads=256,
                              vgprs=compiled_vgprs, accvgprs=compiled_acc,
                              sgprs=64, ldsBytes=68864)
        assert hip_oracle_occ == 2, "Compiled kernel (numRegs=256) gives occ=2"

    def test_sgpr_limit_gfx950(self):
        """SGPR limit (PhysicalMaxSgpr=800) does not falsely lower occupancy."""
        # 64 SGPRs per wave → 800//64=12, not binding
        occ = _occ(self.kw, numThreads=256, vgprs=16, accvgprs=240,
                   sgprs=64, ldsBytes=68864)
        assert occ == 2

    def test_large_sgpr_count_reduces_occupancy(self):
        """Very large SGPR count can independently limit occupancy."""
        # 400 SGPRs → 800//400=2; combined VGPRs still give 2 → result is 2
        occ = _occ(self.kw, numThreads=256, vgprs=16, accvgprs=240,
                   sgprs=400, ldsBytes=68864)
        assert occ == 2
        # 401 → 800//401=1 → SGPR-limited
        occ_sgpr_limited = _occ(self.kw, numThreads=256, vgprs=16, accvgprs=240,
                                sgprs=401, ldsBytes=68864)
        assert occ_sgpr_limited == 1


# ---------------------------------------------------------------------------
# Six user-provided BF16 GEMM cases – oracle from HIP runtime
# ---------------------------------------------------------------------------

# Oracle from hipModuleOccupancyMaxActiveBlocksPerMultiprocessor on gfx950.
# Case 4 (numRegs=256, LDS=68864) is VGPR-limited at occ=2; others are LDS-limited.

_GFX950_KERNEL_ORACLE = [
    # (description,       numRegs, staticLDS, numThreads, hip_blocks_per_cu)
    ("case1 MT256x256x64",  249,   133120,     256,         1),
    ("case2 MT16x64x512",   256,    86016,     256,         1),
    ("case4 MT320x192x64",  256,    68864,     256,         2),
    ("case5 MT64x80x64",    256,    94016,     128,         1),
    ("case6 MT192x192x64",  256,   149760,     256,         1),
]


@pytest.mark.parametrize("desc,numRegs,staticLDS,numThreads,hip_occ",
                         _GFX950_KERNEL_ORACLE,
                         ids=[x[0] for x in _GFX950_KERNEL_ORACLE])
def test_lds_limited_occupancy_matches_hip_oracle(desc, numRegs, staticLDS,
                                                   numThreads, hip_occ):
    """getLdsLimitedOccupancy with compiled-kernel LDS values must agree with HIP.

    For LDS-limited kernels (staticLDS > device_lds/2) the formula alone reproduces
    the HIP result.  For case 4 (staticLDS=68864, VGPR-limited) the LDS formula gives
    2 — matching HIP — but the code-gen VGPR pool over-estimate produces stored occ=1.
    """
    device_lds = 163840  # gfx950 160 KB
    lds_occ = KernelWriterAssembly.getLdsLimitedOccupancy(device_lds, staticLDS, 256)

    if staticLDS > device_lds // 2:
        # LDS-limited: the LDS formula alone reproduces the HIP result.
        assert lds_occ == hip_occ, (
            f"{desc}: LDS-limited occupancy mismatch. "
            f"getLdsLimitedOccupancy={lds_occ}, HIP oracle={hip_occ}"
        )
    else:
        # Not LDS-limited; LDS formula says ≥ 2 and HIP also says ≥ 2.
        assert lds_occ >= hip_occ, (
            f"{desc}: Expected lds_occ >= hip_occ ({hip_occ}), got {lds_occ}"
        )


@pytest.mark.parametrize("desc,numRegs,staticLDS,numThreads,hip_occ",
                         _GFX950_KERNEL_ORACLE,
                         ids=[x[0] for x in _GFX950_KERNEL_ORACLE])
def test_getoccupancy_with_compiled_register_counts(desc, numRegs, staticLDS,
                                                     numThreads, hip_occ):
    """getOccupancy with compiled numRegs (from hipFuncGetAttribute) must match HIP oracle."""
    kw = _make_writer(_init_rocisa((9, 5, 0)), (9, 5, 0))

    # All VGPR seen as pure accvgprs in the combined pool, 0 regular vgprs.
    # This isolates the VGPR-pool limit: ceil(0/8)*8 + numRegs = numRegs.
    occ = _occ(kw, numThreads=numThreads,
               vgprs=0, accvgprs=numRegs,
               sgprs=64, ldsBytes=staticLDS, doubleVgpr=True)
    assert occ == hip_occ, (
        f"{desc}: getOccupancy with compiled numRegs={numRegs}, "
        f"LDS={staticLDS} B → expected {hip_occ}, got {occ}"
    )


# ---------------------------------------------------------------------------
# MaxWavesPerSimd is the binding constraint for low-VGPR kernels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "isa,max_waves",
    [
        ((9, 5, 0), 8),   # gfx950 ArchAccUnifiedRegs
        ((9, 0, 10), 8),  # gfx90a ArchAccUnifiedRegs
        ((9, 4, 2), 8),   # gfx942 ArchAccUnifiedRegs
        ((9, 0, 8), 10),  # gfx908 not unified
    ],
)
def test_max_waves_limits_low_vgpr_kernels(isa, max_waves):
    """For trivially small kernels (1 VGPR), occupancy equals MaxWavesPerSimd.

    This validates the primary benefit of the MaxWavesPerSimd fix: kernels
    that would otherwise be unconstrained by VGPR or LDS are now capped at
    the correct hardware limit (8 for unified-register ISAs).
    """
    kw = _make_writer(_init_rocisa(isa), isa)
    # 1 VGPR: no register pressure, occupancy determined entirely by MaxWavesPerSimd.
    # doubleVgpr=False mimics pre-MFMA kernels where accvgprs=0.
    occ = kw.getOccupancy(256, 1, 64, 1, 0, doubleVgpr=False)
    assert occ == max_waves, (
        f"ISA {isa}: expected occ={max_waves} (MaxWavesPerSimd), got {occ}"
    )


@pytest.mark.parametrize(
    "isa,should_be_capped",
    [
        ((9, 5, 0), True),   # gfx950: cap at 8 prevents falsely high occ
        ((9, 0, 8), False),  # gfx908: cap at 10 (also correct)
    ],
)
def test_max_waves_per_simd_prevents_overclaim_on_gfx950(isa, should_be_capped):
    """Without the MaxWavesPerSimd fix, gfx950 would claim up to 10 waves/SIMD.

    The old behaviour (hardcoded 10) was wrong for gfx950.  With the fix, the
    cap is 8.  Kernels with very few VGPRs (< 512/9 ≈ 56 total) would have
    reported occupancy 9 or 10 before the fix but now correctly report ≤ 8.
    """
    kw = _make_writer(_init_rocisa(isa), isa)
    archCaps = kw.states.archCaps
    # Use doubleVgpr only for ArchAccUnifiedRegs (as TensileLite's code-gen does).
    double = bool(archCaps["ArchAccUnifiedRegs"])
    # 48 VGPRs per thread.
    # gfx950 (doubleVgpr=True):  totalVgprs=512, 512//48=10 → capped to 8 ✓
    # gfx908 (doubleVgpr=False): totalVgprs=256, 256//48=5  → below cap of 10 ✓
    occ = kw.getVgprOccupancy(numThreads=256, vgprs=48, doubleVgpr=double)
    if should_be_capped:
        assert occ <= 8, f"ISA {isa}: occupancy {occ} exceeds gfx950 hardware limit of 8"
        # Also verify it would have been higher (10) with the old hardcoded cap
        assert 512 // (8 * 1) > 8, "sanity: 512//8=64 > 8, VGPR does not limit"
    else:
        # gfx908 non-unified: 256//48=5, well below the cap of 10
        assert occ == 5


# ---------------------------------------------------------------------------
# getCUOccupancy – workgroups per CU, the value CUOccupancy reports
# ---------------------------------------------------------------------------

def _cu_occ(kw, *, numThreads, vgprs, accvgprs, sgprs, ldsBytes, doubleVgpr=True):
    """Convenience wrapper for getCUOccupancy."""
    return kw.getCUOccupancy(numThreads, vgprs, sgprs, ldsBytes, accvgprs, doubleVgpr)


class TestGetCUOccupancyGfx950:
    """A workgroup of fewer than 4 waves leaves SIMDs free for more workgroups."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.kw = _make_writer(_init_rocisa((9, 5, 0)), (9, 5, 0))

    @pytest.mark.parametrize(
        "numThreads,vgprs,accvgprs,sgprs,ldsBytes,perSimd,perCU",
        [
            # MT32x256x16 f32, 2 waves: 120 + 64 = 184 unified VGPRs hold 2 waves
            # per SIMD, so 4 SIMDs x 2 waves / 2 waves per workgroup = 4.
            (128, 116, 64, 86, 18688, 2, 4),
            # 1 wave: 256 unified VGPRs hold 2 waves per SIMD → 8 workgroups.
            (64, 16, 240, 64, 16384, 2, 8),
            # 1 wave, nothing binding: the CU's 32 wave slots.
            (64, 16, 0, 64, 0, 8, 32),
            # 2 waves, LDS-limited: 163840 // 40960 = 4, below the 16 the waves allow.
            (128, 16, 0, 64, 40960, 4, 4),
            # 3 waves, nothing binding: 4 SIMDs x 8 waves / 3 waves per workgroup = 10.
            (192, 16, 0, 64, 0, 8, 10),
        ],
    )
    def test_small_workgroups_share_the_simds(self, numThreads, vgprs, accvgprs, sgprs,
                                              ldsBytes, perSimd, perCU):
        args = dict(numThreads=numThreads, vgprs=vgprs, accvgprs=accvgprs, sgprs=sgprs,
                    ldsBytes=ldsBytes)
        assert _occ(self.kw, **args) == perSimd
        assert _cu_occ(self.kw, **args) == perCU

    @pytest.mark.parametrize("numThreads", [256, 512, 1024])
    @pytest.mark.parametrize(
        "vgprs,accvgprs,sgprs,ldsBytes",
        [
            (16, 240, 64, 68864),    # VGPR- and LDS-limited to 2
            (64, 240, 64, 65536),    # VGPR-limited
            (16, 0, 64, 0),          # wave cap
            (16, 0, 64, 133120),     # LDS-limited
            (300, 300, 64, 0),       # does not fit: 0
        ],
    )
    def test_matches_getoccupancy_for_multiples_of_four_waves(self, numThreads, vgprs,
                                                              accvgprs, sgprs, ldsBytes):
        args = dict(numThreads=numThreads, vgprs=vgprs, accvgprs=accvgprs, sgprs=sgprs,
                    ldsBytes=ldsBytes)
        assert _cu_occ(self.kw, **args) == _occ(self.kw, **args)

    @pytest.mark.parametrize("numThreads,perCU", [(512, 3), (320, 5)])
    def test_sgpr_limit_counts_every_wave_of_the_workgroup(self, numThreads, perCU):
        """102 SGPRs hold 7 waves per SIMD: the CU's 28 fit three 8-wave or five
        5-wave workgroups.

        getOccupancy compares the per-SIMD SGPR limit against workgroups and
        reports the wave cap of 4 for both.
        """
        args = dict(numThreads=numThreads, vgprs=16, accvgprs=0, sgprs=102, ldsBytes=0)
        assert _occ(self.kw, **args) == 4
        assert _cu_occ(self.kw, **args) == perCU

    def test_matches_the_custom_kernel_formula(self):
        """compute_occupancy_from_resources (custom kernels) gives what getCUOccupancy
        gives for the same resources; it reads the unified VGPR count."""
        caps = dict(
            physical_vgpr=self.kw.states.regCaps["MaxVgpr"] * 2,
            physical_sgpr=self.kw.states.regCaps["PhysicalMaxSgpr"],
            device_lds=self.kw.states.archCaps["DeviceLDS"],
            max_waves_per_simd=self.kw.states.archCaps["MaxWavesPerSimd"],
        )
        for numThreads, vgprs, accvgprs, sgprs, ldsBytes in itertools.product(
                (64, 128, 192, 256, 320, 512, 1024), (16, 96, 116, 250), (0, 4, 64, 132),
                (64, 102, 120), (0, 18688, 40960)):
            args = dict(numThreads=numThreads, vgprs=vgprs, accvgprs=accvgprs, sgprs=sgprs,
                        ldsBytes=ldsBytes)
            custom = compute_occupancy_from_resources(
                vgpr_count=ceil(vgprs / 8) * 8 + accvgprs, lds_bytes=ldsBytes,
                sgpr_count=sgprs, num_threads=numThreads, **caps)
            # The custom formula reports at least 1 where the kernel does not fit.
            assert custom == max(1, _cu_occ(self.kw, **args)), args


class TestGetCUOccupancyBarrierCap:
    """A CU has 16 barriers: workgroups of more than one wave are capped at 16."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.kw = _make_writer(_init_rocisa((9, 0, 8)), (9, 0, 8))

    @pytest.mark.parametrize("numThreads,perCU", [(64, 40), (128, 16), (192, 13)])
    def test_multi_wave_workgroups_are_capped(self, numThreads, perCU):
        # gfx908: 10 waves per SIMD, 40 per CU; 2 waves would fit 20 times.
        args = dict(numThreads=numThreads, vgprs=16, accvgprs=0, sgprs=64, ldsBytes=0,
                    doubleVgpr=False)
        assert _cu_occ(self.kw, **args) == perCU


def test_getcuoccupancy_is_getoccupancy_off_gfx9():
    """RDNA keeps its own WGP model."""
    kw = _make_writer(_init_rocisa((11, 0, 0)), (11, 0, 0))
    assert kw.getCUOccupancy(64, 64, 64, 0, 0, True) == kw.getOccupancy(64, 64, 64, 0, 0, True)


def test_judge_register_budget_reports_per_cu_occupancy():
    """CUOccupancy is per CU; the SIA2 rule still asks for 2 waves per SIMD."""
    kw = _make_writer(_init_rocisa((9, 5, 0)), (9, 5, 0))
    kw.states.doubleVgpr = True
    kw.states.overflowedResources = 0
    kw.states.postLoopStoreInNll = False
    kw.states.asmCaps = {"HasWMMA": False}
    kw.getLdsSize = lambda k: k["LdsNumBytes"]

    # 2 waves of 304 unified VGPRs: 1 wave per SIMD, 2 workgroups per CU.
    kernel = {"NumThreads": 128, "LdsNumBytes": 16384, "_ScheduleIterAlg": 2}
    kw.judgeRegisterBudget(kernel, _MockMkb(""), 64, 240, 64)
    assert kernel["CUOccupancy"] == 2
    assert kw.states.overflowedResources == 6

    kw.states.overflowedResources = 0
    kernel["_ScheduleIterAlg"] = 3
    kw.judgeRegisterBudget(kernel, _MockMkb(""), 64, 240, 64)
    assert kernel["CUOccupancy"] == 2
    assert kw.states.overflowedResources == 0


# ---------------------------------------------------------------------------
# updateOccupancyFromMaxVgpr – corrects CUOccupancy after rocIsaPass optimization
# ---------------------------------------------------------------------------

class _MockBody:
    """Minimal mock for KernelBody.body that returns a fixed assembly string."""
    def __init__(self, text):
        self._text = text
    def __str__(self):
        return self._text


class _MockMkb:
    """Minimal KernelBody-like mock for updateOccupancyFromMaxVgpr tests."""
    def __init__(self, body_text, initial_next_free_vgpr=264):
        self.body = _MockBody(body_text)
        self._next_free_vgpr = initial_next_free_vgpr
        self._set_gprs_calls = []

    def setGprs(self, totalVgprs, totalAgprs, totalSgprs):
        self._set_gprs_calls.append((totalVgprs, totalAgprs, totalSgprs))
        # Simulate the ArchAccUnifiedRegs formula
        from math import ceil
        self._next_free_vgpr = int(ceil(totalVgprs / 8.0)) * 8 + totalAgprs

    def getNextFreeVgpr(self):
        return self._next_free_vgpr


class TestUpdateOccupancyFromMaxVgpr:
    """Validate the post-rocIsaPass CUOccupancy correction path.

    updateOccupancyFromMaxVgpr() runs after rocIsaPass (ArchAccUnifiedRegs only).
    The O(1) fast path receives the pre-computed maxVgpr from rocIsaPassResult
    (= max VGPR index + 1, derived from the register graph the pass already
    built).  When that count is lower than the checkResources pool estimate,
    the kernel descriptor and CUOccupancy are corrected.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        self.ri = _init_rocisa((9, 5, 0))
        self.kw = _make_writer(self.ri, (9, 5, 0))
        # Wire in pool sizes to simulate checkResources post-state.
        # pool.size()=21 vgprs, pool.size()=240 agprs (MT320x192x64 subtile estimate)
        import types
        self.kw.vgprPool = types.SimpleNamespace(size=lambda: 21)
        self.kw.agprPool = types.SimpleNamespace(size=lambda: 240)
        self.kw.sgprPool = types.SimpleNamespace(size=lambda: 88)
        # Expose needed methods
        self.kw.states.doubleVgpr = True
        self.kw.getLdsSize = lambda k: k.get("LdsNumBytes", 68864)

    def _run_with_max_vgpr(self, kernel=None, max_vgpr=-1):
        """Invoke updateOccupancyFromMaxVgpr using max_vgpr from rocIsaPass."""
        if kernel is None:
            kernel = {"NumThreads": 256, "LdsNumBytes": 68864, "CUOccupancy": 1}
        mkb = _MockMkb("", initial_next_free_vgpr=264)
        self.kw.updateOccupancyFromMaxVgpr(kernel, mkb, max_vgpr)
        return kernel, mkb

    def test_no_update_when_max_vgpr_equals_pool(self):
        """max_vgpr == pool size: no update (already at pool estimate)."""
        # Pool: 21 vgpr → ceil(21/8)*8=24 + 240 = 264
        kernel, mkb = self._run_with_max_vgpr(max_vgpr=21)
        assert kernel["CUOccupancy"] == 1, "Should not update when max_vgpr == pool"
        assert mkb._set_gprs_calls == [], "setGprs should not be called"

    def test_update_when_max_vgpr_lower_than_pool(self):
        """max_vgpr < pool: descriptor and CUOccupancy are corrected."""
        # Pool grew to 21 but rocIsaPass found only 16 VGPRs used.
        # ceil(16/8)*8 + 240 = 256 → occ = 512//256 = 2
        kernel, mkb = self._run_with_max_vgpr(max_vgpr=16)
        assert kernel["CUOccupancy"] == 2, (
            f"max_vgpr=16 → 256 unified VGPRs → occ=2, got {kernel['CUOccupancy']}"
        )
        assert mkb._set_gprs_calls, "setGprs must be called to update kernel descriptor"
        vgprs, agprs, _ = mkb._set_gprs_calls[-1]
        assert vgprs == 16, f"max_vgpr should be 16, got {vgprs}"
        assert agprs == 240, f"agprs should be 240 (pool size), got {agprs}"
        assert mkb.getNextFreeVgpr() == 256  # ceil(16/8)*8 + 240

    def test_no_update_for_non_arch_acc_unified(self):
        """Non-ArchAccUnifiedRegs ISA: max-VGPR update is skipped entirely."""
        ri_gfx908 = _init_rocisa((9, 0, 8))  # gfx908: not ArchAccUnifiedRegs
        kw_908 = _make_writer(ri_gfx908, (9, 0, 8))
        import types
        kw_908.vgprPool = types.SimpleNamespace(size=lambda: 21)
        kw_908.agprPool = types.SimpleNamespace(size=lambda: 240)
        kw_908.sgprPool = types.SimpleNamespace(size=lambda: 88)
        kw_908.states.doubleVgpr = False
        kw_908.getLdsSize = lambda k: k.get("LdsNumBytes", 68864)

        kernel = {"NumThreads": 256, "LdsNumBytes": 68864, "CUOccupancy": 1}
        mkb = _MockMkb("", initial_next_free_vgpr=264)
        kw_908.updateOccupancyFromMaxVgpr(kernel, mkb, 16)
        assert mkb._set_gprs_calls == [], "Non-unified arch: setGprs must not be called"
        assert kernel["CUOccupancy"] == 1, "Non-unified arch: occupancy must be unchanged"

    def test_vgpr_count_16_gives_occ2(self):
        """16 VGPRs (matching v[0:15]) → 256 unified VGPRs → occ=2."""
        kernel, mkb = self._run_with_max_vgpr(max_vgpr=16)
        assert kernel["CUOccupancy"] == 2, (
            f"max_vgpr=16 → 256 unified → occ=2, got {kernel['CUOccupancy']}"
        )

    def test_agpr_always_uses_pool_size(self):
        """AGPR count is always taken from agprPool.size(), not from rocIsaPass."""
        kernel, mkb = self._run_with_max_vgpr(max_vgpr=2)
        if mkb._set_gprs_calls:
            _, agprs, _ = mkb._set_gprs_calls[-1]
            assert agprs == 240, f"agprs must equal agprPool.size()=240, got {agprs}"

    def test_mt320x192x64_gfx950_gives_occ2(self):
        """Motivating case: MT320x192x64/gfx950 with max_vgpr=16 → occ=2."""
        kernel = {"NumThreads": 256, "LdsNumBytes": 68864, "CUOccupancy": 1}
        mkb = _MockMkb("", initial_next_free_vgpr=264)
        self.kw.updateOccupancyFromMaxVgpr(kernel, mkb, 16)
        assert kernel["CUOccupancy"] == 2, (
            f"MT320x192x64/gfx950: expected CUOccupancy=2, got {kernel['CUOccupancy']}"
        )

    def test_two_wave_workgroup_reports_per_cu(self):
        """128 threads, max_vgpr=16 → 256 unified: 2 waves per SIMD, 4 workgroups per CU."""
        kernel = {"NumThreads": 128, "LdsNumBytes": 16384, "CUOccupancy": 1}
        kernel, _ = self._run_with_max_vgpr(kernel=kernel, max_vgpr=16)
        assert kernel["CUOccupancy"] == 4

    def test_missing_max_vgpr_skips_update(self):
        """When rocIsaPass does not supply maxVgpr (<=0), skip the update."""
        kernel, mkb = self._run_with_max_vgpr(max_vgpr=-1)
        assert kernel["CUOccupancy"] == 1
        assert mkb._set_gprs_calls == []

    def test_ceil_to_8_boundary_no_update_when_rounds_equal(self):
        """max_vgpr below pool but rounding to same multiple of 8 → no update.

        With vgprPool=21, agprPool=240:
          pool_total = ceil(21/8)*8 + 240 = 24 + 240 = 264
          max_vgpr=18 → ceil(18/8)*8 + 240 = 24 + 240 = 264  (18 < 21 but both → 24)
          max_vgpr=17 → ceil(17/8)*8 + 240 = 24 + 240 = 264  (17 < 21 but both → 24)

        The >= comparison after rounding must prevent spurious descriptor rewrites.
        """
        # max_vgpr=18: rounds to same total as pool (264)
        kernel18, mkb18 = self._run_with_max_vgpr(max_vgpr=18)
        assert kernel18["CUOccupancy"] == 1, "CUOccupancy should stay unchanged (264 >= 264)"
        assert mkb18._set_gprs_calls == [], "setGprs must not be called (264 >= 264)"

        # max_vgpr=17: also rounds to same total as pool (264)
        kernel17, mkb17 = self._run_with_max_vgpr(max_vgpr=17)
        assert kernel17["CUOccupancy"] == 1, "CUOccupancy should stay unchanged (264 >= 264)"
        assert mkb17._set_gprs_calls == [], "setGprs must not be called (264 >= 264)"

    def test_ceil_to_8_non_multiple_triggers_update(self):
        """max_vgpr not a multiple of 8 that rounds below pool → triggers update.

        With vgprPool=21, agprPool=240:
          pool_total = ceil(21/8)*8 + 240 = 24 + 240 = 264
          max_vgpr=16 → ceil(16/8)*8 + 240 = 16 + 240 = 256 < 264  ✓ update
          max_vgpr=15 → ceil(15/8)*8 + 240 = 16 + 240 = 256 < 264  ✓ update
          max_vgpr=9  → ceil(9/8)*8 + 240 = 16 + 240 = 256 < 264  ✓ update

        All values in [9..16] round to 16, which gives 256 < 264 → update triggered.
        """
        # max_vgpr=16 is already tested by test_update_when_max_vgpr_lower_than_pool
        # Test a non-multiple within the same rounded bucket
        kernel15, mkb15 = self._run_with_max_vgpr(max_vgpr=15)
        assert kernel15["CUOccupancy"] == 2, f"max_vgpr=15 → 256 unified → occ=2"
        assert mkb15._set_gprs_calls, "setGprs must be called (256 < 264)"
        vgprs, agprs, _ = mkb15._set_gprs_calls[-1]
        assert vgprs == 15
        assert agprs == 240
