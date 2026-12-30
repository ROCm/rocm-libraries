# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Single-wave gfx950 subtile kernels carry no s_barrier and no wave-id arithmetic.

A wave executes in program order, so with one wave in the workgroup an s_barrier only orders it
against waves that do not exist. The ordering a barrier was paired with comes from separate
s_waitcnt instructions, which stay:

  * a local read of data a direct-to-LDS buffer_load wrote is preceded by s_waitcnt vmcnt;
  * an LDS overwrite after a local read is preceded by s_waitcnt lgkmcnt(0).

Every wave id of a single-wave workgroup is 0, so the LDS write bases and the global-read
partition are set directly instead of being derived from the thread serial.

Covered here:

  * the helper pair in KernelWriterModules and the subtile instruction emitter;
  * the emitted assembly of the single-wave MXFP8 kernels (MT16x16, MI16x16x128, WG16x4x1,
    DepthU 256/1024, PGR 1-3, PLR 0-2, StreamK and DataParallel, swizzled A on and off,
    epilogue on and off): no s_barrier line and no wave-id shift;
  * multi-wave kernels keep every barrier and their wave-id arithmetic (the counts were measured
    before the change);
  * a single-wave dual-period MXFP8 kernel keeps its barriers: the half-disjoint schedule anchors
    its checks on them;
  * the s_waitcnt vmcnt / lgkmcnt line counts of the single-wave kernels equal the ones measured
    before the change, so no wait went away with the barrier.

CPU-only. No GPU and no hardware access.
"""

import functools
import os
import re
import sys
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit

_UNIT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_UNIT_DIR, "..", "..", "..")))
sys.path.insert(0, os.path.join(_UNIT_DIR, "characterization", "_codegen"))

from rocisa.instruction import SBarrier  # noqa: E402
from tensilelite.Components.Subtile.InstructionEmitter import InstructionEmitter  # noqa: E402
from tensilelite.KernelWriterModules import (  # noqa: E402
    subtileNeedsBarrier, workgroupBarrier, workgroupNeedsBarrier)

_DESIGNED = os.path.join(_UNIT_DIR, "characterization", "_codegen", "data", "test_data", "_designed", "gfx950")

_BARRIER = re.compile(r"^\s*s_barrier\b", re.MULTILINE)
_VMCNT = re.compile(r"^\s*s_waitcnt\b.*\bvmcnt\(", re.MULTILINE)
_LGKMCNT = re.compile(r"^\s*s_waitcnt\b.*\blgkmcnt\(", re.MULTILINE)
_WAVE_ID = re.compile(r"^\s*v_lshrrev_b32\b.*//\s*Wave Id\s*$", re.MULTILINE)
# A single wave has base 0 for A and the region offset (also 0 when the region starts the LDS) for the rest.
_FOLDED_BASE = re.compile(r"^\s*s_mov_b32 s\[sgprLocalWriteBaseAddr(\w+)\], (?:0|0x[0-9a-f]+)\s*//\s*single wave, base\b",
                          re.MULTILINE)

_SINGLE_WAVE_CONFIG = "mxf8_subtile_single_wave.yaml"

# Config file, problem group -> (kernels in the group, vmcnt waits, lgkmcnt waits) summed over the
# group. Measured on the tree before the barrier was dropped; the barrier count was 60, 152, 306
# and 232 there. Groups 1-3 are re-measured with the epilogue vector loads hoisted into the
# pre-loop: each kernel gains three kernarg lgkmcnt waits and loses two vmcnt waits.
_SINGLE_WAVE = {
    (_SINGLE_WAVE_CONFIG, 0): (4, 98, 144),
    (_SINGLE_WAVE_CONFIG, 1): (4, 84, 274),  # 2 kernels issue their A loads before the kernarg wait: a drain and a wait each.
    (_SINGLE_WAVE_CONFIG, 2): (4, 150, 376),  # PGR 3 preloop: 1 wait became 3 in two kernels.
    (_SINGLE_WAVE_CONFIG, 3): (4, 162, 364),
}

# Config file, problem group -> (WG threads, s_barrier lines of its only kernel).
_MULTI_WAVE = {
    ("mxf8_subtile_beta_off.yaml", 0): (256, 103),
    ("mxf8_subtile_beta_off.yaml", 1): (256, 103),
    ("mxf8_swizzle_subtile.yaml", 0): (256, 9),
    ("mxf8_swizzle_subtile.yaml", 3): (256, 11),  # dual-period: the half-disjoint schedule has two barriers per body.
}

# One-wave dual-period kernel: keeps the barriers it had before the change.
_DUAL_PERIOD_SINGLE_WAVE = (_SINGLE_WAVE_CONFIG, 4)
_DUAL_PERIOD_BARRIERS = 11


@functools.lru_cache(maxsize=None)
def _emit(config, group, count):
    """Emit one problem group. Cached: each call costs a full solution derivation."""
    from config_harness import emit_kernels_from_config
    results = emit_kernels_from_config(
        os.path.join(_DESIGNED, config), limit=8, arch="gfx950",
        problem_index=group, expected_fork_count=count)
    assert len(results) == count
    for base, _, err in results:
        assert err == 0, f"kernel {base!r} failed to emit: {err}"
    return [src for _, src, _ in results]


def _case_id(case):
    return f"{case[0].split('.')[0]}-g{case[1]}"


def _group(case):
    return _emit(case[0], case[1], _SINGLE_WAVE[case][0])


def _workgroup_threads(asm):
    dims = re.search(r"_WG(\d+)_(\d+)_(\d+)", asm)
    assert dims, "kernel name carries no WorkGroup"
    return int(dims.group(1)) * int(dims.group(2)) * int(dims.group(3))


@pytest.mark.parametrize("case", list(_SINGLE_WAVE), ids=_case_id)
def test_single_wave_kernels_emit_no_barrier(case):
    for asm in _group(case):
        assert _workgroup_threads(asm) == 64
        assert "s_barrier" not in re.sub(r"//.*", "", asm)


@pytest.mark.parametrize("case", list(_SINGLE_WAVE), ids=_case_id)
def test_single_wave_kernels_keep_every_wait(case):
    kernels = _group(case)
    _, vmcnt, lgkmcnt = _SINGLE_WAVE[case]
    assert sum(len(_VMCNT.findall(asm)) for asm in kernels) == vmcnt
    assert sum(len(_LGKMCNT.findall(asm)) for asm in kernels) == lgkmcnt


@pytest.mark.parametrize("case", list(_SINGLE_WAVE), ids=_case_id)
def test_single_wave_local_reads_still_follow_a_vmcnt_wait(case):
    """The first local read after the prefetch is behind a vmcnt wait: the barrier never provided it."""
    for asm in _group(case):
        lines = asm.split("\n")
        loop = next(i for i, line in enumerate(lines) if line.startswith("label_SkipPreloopGR:"))
        first_read = next(i for i in range(loop, len(lines)) if re.match(r"^\s*ds_read", lines[i]))
        assert any(_VMCNT.match(line) for line in lines[loop:first_read])


@pytest.mark.parametrize("case", list(_MULTI_WAVE), ids=_case_id)
def test_multi_wave_kernels_keep_their_barriers(case):
    threads, barriers = _MULTI_WAVE[case]
    (asm,) = _emit(case[0], case[1], 1)
    assert _workgroup_threads(asm) == threads
    assert len(_BARRIER.findall(asm)) == barriers


def test_single_wave_dual_period_kernel_keeps_its_barriers():
    (asm,) = _emit(*_DUAL_PERIOD_SINGLE_WAVE, 1)
    assert _workgroup_threads(asm) == 64
    assert len(_BARRIER.findall(asm)) == _DUAL_PERIOD_BARRIERS


def _assert_wave_id_folded(asm):
    assert not _WAVE_ID.findall(asm)
    assert {"A", "B"} <= set(_FOLDED_BASE.findall(asm))


@pytest.mark.parametrize("case", list(_SINGLE_WAVE), ids=_case_id)
def test_single_wave_kernels_fold_the_wave_id(case):
    for asm in _group(case):
        _assert_wave_id_folded(asm)


def test_single_wave_dual_period_kernel_folds_the_wave_id():
    # The fold only needs wave id 0, so it applies even where the barriers stay.
    (asm,) = _emit(*_DUAL_PERIOD_SINGLE_WAVE, 1)
    _assert_wave_id_folded(asm)


@pytest.mark.parametrize("case", list(_MULTI_WAVE), ids=_case_id)
def test_multi_wave_kernels_keep_the_wave_id_arithmetic(case):
    (asm,) = _emit(case[0], case[1], 1)
    assert _WAVE_ID.findall(asm)
    assert not _FOLDED_BASE.findall(asm)


class _Kernel(dict):
    """Just enough of a kernel mapping: item access and get."""


def _kernel(numThreads, waveSize=64, subtile=True, cluster=False, tdm=False, dualPeriod=False):
    return _Kernel(NumThreads=numThreads, WavefrontSize=waveSize, UseSubtileImpl=subtile, ClusterBarrier=cluster,
                   enableTDMA=tdm, enableTDMB=tdm, _DualPeriodMXFP8=dualPeriod)


def _isBarrier(item):
    return isinstance(item, SBarrier)


def _barrierCount(module):
    return sum(1 for item in module.flatitems() if _isBarrier(item))


def test_helper_drops_the_barrier_of_a_single_wave_subtile_workgroup():
    assert _barrierCount(workgroupBarrier(_kernel(64), "x")) == 0


def test_helper_keeps_the_barrier_of_a_multi_wave_workgroup():
    barrier = workgroupBarrier(_kernel(256), "x")
    assert _isBarrier(barrier)
    assert "s_barrier" in str(barrier)
    assert "x" in str(barrier)


def test_helper_keeps_the_barrier_of_a_single_wave_cluster_kernel():
    assert _isBarrier(workgroupBarrier(_kernel(64, cluster=True)))


def test_helper_keeps_the_barrier_of_a_single_wave_tdm_kernel():
    assert _isBarrier(workgroupBarrier(_kernel(32, waveSize=32, tdm=True)))


def test_helper_keeps_the_barrier_of_a_single_wave_dual_period_kernel():
    kernel = _kernel(64, dualPeriod=True)
    assert subtileNeedsBarrier(kernel)
    assert _isBarrier(workgroupBarrier(kernel))


def test_helper_keeps_the_barrier_of_a_single_wave_non_subtile_kernel():
    assert _isBarrier(workgroupBarrier(_kernel(64, subtile=False)))


def test_helper_attaches_the_memory_token():
    barrier = workgroupBarrier(_kernel(256), "x", [1])
    assert _isBarrier(barrier)
    assert barrier.getMemToken() is not None


def test_workgroup_needs_barrier_conditions():
    assert not workgroupNeedsBarrier(_kernel(64))
    assert workgroupNeedsBarrier(_kernel(128))
    assert workgroupNeedsBarrier(_kernel(64, cluster=True))
    assert not workgroupNeedsBarrier(_kernel(32, waveSize=32))


@pytest.mark.parametrize("threads,tdm,dualPeriod,expected",
                         [(64, False, False, 0), (256, False, False, 1), (64, True, False, 1), (64, False, True, 1)])
def test_emitter_sync_follows_the_workgroup_size(threads, tdm, dualPeriod, expected):
    kernel = _kernel(threads, tdm=tdm, dualPeriod=dualPeriod)
    emitted = InstructionEmitter.emit_sync(SimpleNamespace(kernel=kernel))
    assert len(emitted) == expected
    assert all(_isBarrier(item) for item in emitted)


@pytest.mark.parametrize("threads,expected", [(64, 0), (256, 1)])
def test_subtile_pap_prefetch_sync_follows_the_workgroup_size(monkeypatch, threads, expected):
    """The next-tile prefetch sync of the subtile PAP path, through the real emitter."""
    import test_data_parallel_static as pap
    wrapperKernel = pap._pap_wrapper_kernel
    monkeypatch.setattr(pap, "_pap_wrapper_kernel",
                        lambda **kwargs: wrapperKernel(**{**kwargs, "NumThreads": threads, "WavefrontSize": 64}))
    barriers = [item for item in pap._pap_items(monkeypatch, dp_only=True, subtile=True) if _isBarrier(item)]
    assert len(barriers) == expected
    assert all("Subtile PAP: sync before next-tile prefetch" in str(item) for item in barriers)
