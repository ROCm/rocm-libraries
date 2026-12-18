# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Single-wave gfx950 subtile kernels carry no s_barrier.

A wave executes in program order, so with one wave in the workgroup an s_barrier only orders it
against waves that do not exist. The ordering a barrier was paired with comes from separate
s_waitcnt instructions, which stay:

  * a local read of data a direct-to-LDS buffer_load wrote is preceded by s_waitcnt vmcnt;
  * an LDS overwrite after a local read is preceded by s_waitcnt lgkmcnt(0).

Covered here:

  * the helper pair in KernelWriterModules and the subtile instruction emitter;
  * the emitted assembly of the single-wave MXFP8 kernels (MT16x16, MI16x16x128, WG16x4x1,
    DepthU 256/512/1024, PGR 1-3, PLR 0-2, StreamK and DataParallel, swizzled A on and off,
    epilogue on and off): no s_barrier line at all;
  * multi-wave kernels keep every barrier (the counts were measured before the change);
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

_DESIGNED = os.path.join(_UNIT_DIR, "characterization", "_codegen", "data", "test_data", "_designed", "gfx950")

_BARRIER = re.compile(r"^\s*s_barrier\b", re.MULTILINE)
_VMCNT = re.compile(r"^\s*s_waitcnt\b.*\bvmcnt\(", re.MULTILINE)
_LGKMCNT = re.compile(r"^\s*s_waitcnt\b.*\blgkmcnt\(", re.MULTILINE)

# Config file, problem group -> (kernels in the group, s_barrier lines, vmcnt waits, lgkmcnt waits)
# summed over the group. Measured on the tree before the barrier was dropped.
_PROGRESSIVE = "mxf8_subtile_progressive_wait.yaml"
_SINGLE_WAVE = {
    (_PROGRESSIVE, 0): (6, 82, 139, 206),
    (_PROGRESSIVE, 1): (6, 82, 139, 206),
    (_PROGRESSIVE, 2): (6, 220, 115, 398),
    (_PROGRESSIVE, 3): (6, 220, 115, 398),
    (_PROGRESSIVE, 4): (4, 306, 146, 376),
    (_PROGRESSIVE, 5): (2, 82, 47, 150),
    (_PROGRESSIVE, 6): (4, 232, 162, 364),
}

# Config file, problem group -> (WG threads, s_barrier lines of its only kernel).
_MULTI_WAVE = {
    ("mxf8_subtile_beta_off.yaml", 0): (256, 103),
    ("mxf8_subtile_beta_off.yaml", 1): (256, 103),
    ("mxf8_swizzle_subtile.yaml", 0): (256, 9),
    ("mxf8_swizzle_subtile.yaml", 3): (256, 11),   # dual-period: the half-disjoint schedule has two barriers per body
}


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


def _single_wave_cases():
    return list(_SINGLE_WAVE)


def _case_id(case):
    return f"{case[0].split('.')[0]}-g{case[1]}"


def _group(case):
    count = _SINGLE_WAVE[case][0]
    return _emit(case[0], case[1], count)


def _workgroup_threads(asm):
    dims = re.search(r"_WG(\d+)_(\d+)_(\d+)", asm)
    assert dims, "kernel name carries no WorkGroup"
    return int(dims.group(1)) * int(dims.group(2)) * int(dims.group(3))


@pytest.mark.parametrize("case", _single_wave_cases(), ids=_case_id)
def test_single_wave_kernels_emit_no_barrier(case):
    for asm in _group(case):
        assert _workgroup_threads(asm) == 64
        assert not _BARRIER.findall(asm)
        assert "s_barrier" not in re.sub(r"//.*", "", asm)


@pytest.mark.parametrize("case", _single_wave_cases(), ids=_case_id)
def test_single_wave_kernels_keep_every_wait(case):
    kernels = _group(case)
    count, _, vmcnt, lgkmcnt = _SINGLE_WAVE[case]
    assert len(kernels) == count
    assert sum(len(_VMCNT.findall(asm)) for asm in kernels) == vmcnt
    assert sum(len(_LGKMCNT.findall(asm)) for asm in kernels) == lgkmcnt


@pytest.mark.parametrize("case", _single_wave_cases(), ids=_case_id)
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


class _Kernel(dict):
    """Just enough of a kernel mapping: item access and get."""


def _kernel(numThreads, waveSize=64, subtile=True, cluster=False, tdm=False):
    return _Kernel(NumThreads=numThreads, WavefrontSize=waveSize, UseSubtileImpl=subtile, ClusterBarrier=cluster,
                   enableTDMA=tdm, enableTDMB=tdm)


def _isBarrier(item):
    from rocisa.instruction import SBarrier
    return isinstance(item, SBarrier)


def _barrierCount(module):
    return sum(1 for item in module.flatitems() if _isBarrier(item))


def test_helper_drops_the_barrier_of_a_single_wave_subtile_workgroup():
    from tensilelite.KernelWriterModules import subtileBarrier
    assert _barrierCount(subtileBarrier(_kernel(64), "x")) == 0


def test_helper_keeps_the_barrier_of_a_multi_wave_workgroup():
    from tensilelite.KernelWriterModules import subtileBarrier
    barrier = subtileBarrier(_kernel(256), "x")
    assert _isBarrier(barrier)
    assert "s_barrier" in str(barrier)
    assert "x" in str(barrier)


def test_helper_keeps_the_barrier_of_a_single_wave_cluster_kernel():
    from tensilelite.KernelWriterModules import subtileBarrier
    assert _isBarrier(subtileBarrier(_kernel(64, cluster=True)))


def test_helper_keeps_the_barrier_of_a_single_wave_tdm_kernel():
    from tensilelite.KernelWriterModules import subtileBarrier
    assert _isBarrier(subtileBarrier(_kernel(32, waveSize=32, tdm=True)))


def test_helper_keeps_the_barrier_of_a_single_wave_non_subtile_kernel():
    from tensilelite.KernelWriterModules import subtileBarrier
    assert _isBarrier(subtileBarrier(_kernel(64, subtile=False)))


def test_helper_attaches_the_memory_token():
    from tensilelite.KernelWriterModules import subtileBarrier
    barrier = subtileBarrier(_kernel(256), "x", [1])
    assert _isBarrier(barrier)
    assert barrier.getMemToken() is not None


def test_workgroup_needs_barrier_matches_the_sync_threads_condition():
    from tensilelite.KernelWriterModules import workgroupNeedsBarrier
    assert not workgroupNeedsBarrier(_kernel(64))
    assert workgroupNeedsBarrier(_kernel(128))
    assert workgroupNeedsBarrier(_kernel(64, cluster=True))
    assert not workgroupNeedsBarrier(_kernel(32, waveSize=32))


@pytest.mark.parametrize("threads,tdm,expected", [(64, False, 0), (256, False, 1), (64, True, 1)])
def test_emitter_sync_follows_the_workgroup_size(threads, tdm, expected):
    from tensilelite.Components.Subtile.InstructionEmitter import InstructionEmitter
    emitted = InstructionEmitter.emit_sync(SimpleNamespace(kernel=_kernel(threads, tdm=tdm)))
    assert len(emitted) == expected
    assert all(_isBarrier(item) for item in emitted)
