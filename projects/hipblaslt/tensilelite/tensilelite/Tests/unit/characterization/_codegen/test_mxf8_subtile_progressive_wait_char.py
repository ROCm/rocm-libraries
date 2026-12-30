# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 MXFP8 subtile progressive first wait characterization.

Drives ``data/_designed/gfx950/mxf8_subtile_progressive_wait.yaml`` through the config-driven
emit harness. A PGR1 MXFP8 subtile kernel issues its pre-loop prefetch in the main loop's own
issue order and waits only until the loads its first local reads need have landed, instead of
draining every prefetch load. The checks are on the emitted assembly text:

  * the pre-loop prefetch is the main loop's first K buffer loads, instruction for instruction;
  * the first ``s_waitcnt vmcnt(N)`` leaves in flight the loads issued after the last load the
    first local reads need (the scale loads, or the B chunk read ahead at PLR >= 2), plus the
    hoisted epilogue loads that every run-time path issues behind the prefetch;
  * PGR 2 and 3 kernels keep the full ``vmcnt(0)`` drain and carry no trace of the new wait.

CPU-only. No GPU and no hardware access.
"""

import functools
import os
import re

import pytest

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_ARCH = "gfx950"

_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "data",
    "test_data",
    "_designed",
    "gfx950",
    "mxf8_subtile_progressive_wait.yaml",
)

(_EPI_OFF, _EPI_OFF_SWZ, _EPI_ON_SWZ, _EPI_ON, _CONTROL_PGR23,
 _ONE_BIAS_TYPE, _LOOKAHEAD, _LOCAL_SPLIT_U, _ODD_WAVE_TILE,
 _EPI_OFF_1020, _EPI_OFF_SWZ_1020, _EPI_ON_SWZ_1020, _EPI_ON_1020) = range(13)

# Problem group -> (number of kernels, vector loads of the hoisted epilogue block that every run-time
# path issues). With several BiasTypes the bias load sits behind a compare chain that falls through
# without loading when the run-time type matches none, so only the ScaleAlphaVec load counts; a
# single BiasType loads its bias unconditionally.
_FORKS = {
    _EPI_OFF: (6, 0),
    _EPI_OFF_SWZ: (6, 0),
    _EPI_ON_SWZ: (6, 1),
    _EPI_ON: (6, 1),
    _CONTROL_PGR23: (4, 1),
    _ONE_BIAS_TYPE: (2, 2),
    _LOOKAHEAD: (6, 1),
    _LOCAL_SPLIT_U: (4, 1),
    _ODD_WAVE_TILE: (2, 0),
    _EPI_OFF_1020: (6, 0),
    _EPI_OFF_SWZ_1020: (6, 0),
    _EPI_ON_SWZ_1020: (6, 1),
    _EPI_ON_1020: (6, 1),
}
_GATED = (_EPI_OFF, _EPI_OFF_SWZ, _EPI_ON_SWZ, _EPI_ON, _ONE_BIAS_TYPE, _LOOKAHEAD,
          _LOCAL_SPLIT_U, _ODD_WAVE_TILE, _EPI_OFF_1020, _EPI_OFF_SWZ_1020, _EPI_ON_SWZ_1020, _EPI_ON_1020)

_LOAD = re.compile(r"^\s*(buffer_load\w*)\s+(.*?)(?://.*)?$")
_M0_ADD = re.compile(r"^\s*s_add_u32\s+m0,\s*(.*?)(?://.*)?$")
_SGPR_MOV = re.compile(r"^\s*s_mov_b32\s+(s\d+),\s*(\S+?)\s*(?://.*)?$")
_VMCNT = re.compile(r"^\s*s_waitcnt\s+vmcnt\((\d+)\)")


@functools.lru_cache(maxsize=None)
def _emit(problem_index):
    """Emit one problem group. Cached: each call costs a full solution derivation."""
    return emit_kernels_from_config(
        _CONFIG, limit=8, arch=_ARCH,
        problem_index=problem_index,
        expected_fork_count=_FORKS[problem_index][0],
    )


def _kernels(problem_index):
    results = _emit(problem_index)
    assert len(results) == _FORKS[problem_index][0]
    for base, _, err in results:
        assert err == 0, f"kernel {base!r} failed to emit: {err}"
    return [src for _, src, _ in results]


def _cases(groups):
    return [(group, index) for group in groups for index in range(_FORKS[group][0])]


def _case_ids(cases):
    return [f"g{group}k{index}" for group, index in cases]


def _pgr(asm):
    return int(re.search(r"_PGR(\d)_", asm).group(1))


def _loads(lines, begin, end):
    """Buffer loads of ``lines[begin:end]`` with the LDS base and SGPR offset each one uses."""
    loads, m0, sgprs = [], None, {}
    for i in range(begin, end):
        match = _M0_ADD.match(lines[i])
        if match:
            m0 = match.group(1).strip()
            continue
        match = _SGPR_MOV.match(lines[i])
        if match:
            sgprs[match.group(1)] = match.group(2)
            continue
        match = _LOAD.match(lines[i])
        if not match:
            continue
        operands = " ".join(match.group(2).split())
        soffset = re.search(r"\],\s*(s\d+)\s+offen", operands)
        key = (match.group(1), operands, m0, sgprs.get(soffset.group(1)) if soffset else None)
        loads.append((key, i))
    return loads


def _index(lines, predicate, start=0):
    return next(i for i in range(start, len(lines)) if predicate(lines[i]))


def _prologue(asm):
    """The pre-loop prefetch loads, the main loop's loads and the first wait after the prefetch.

    A kernel that issues its first A loads before the kernarg wait keeps the generic copy of them
    ahead of the PRELOOP region, behind the label the early path skips.
    """
    lines = asm.split("\n")
    pre = _index(lines, lambda line: "PRELOOP start" in line)
    skip = _index(lines, lambda line: line.startswith("label_SkipPreloopGR:"), pre)
    first_wait = _index(lines, lambda line: _VMCNT.match(line), skip)
    loop = _index(lines, lambda line: line.startswith("label_LoopBeginL:"), skip)
    loop_end = _index(lines, lambda line: "label_LoopBeginL" in line and "s_cbranch" in line, loop)
    prefetch = _loads(lines, pre, skip)
    generic = next((i for i in range(pre) if lines[i].startswith("label_PreloopGenericWeightLoads:")), None)
    if generic is not None:
        prefetch = _loads(lines, generic, pre) + prefetch
    return lines, prefetch, _loads(lines, loop, loop_end), skip, first_wait


def _guaranteed_hoisted_loads(lines, begin, end):
    """Loads between the prefetch and the first wait that every run-time path issues.

    Mirrors the hoist block: each BiasType load sits between its HoistLoad_Bias label and the
    HoistLoad_Bias_End label, and a type matching none skips them all, so none of those count. A
    single-BiasType kernel has no such labels. Everything else in the block is straight-line.
    """
    count, in_branch = 0, False
    for line in lines[begin:end]:
        if line.startswith("label_HoistLoad_Bias_End:"):
            in_branch = False
        elif line.startswith("label_HoistLoad_Bias"):
            in_branch = True
        if _LOAD.match(line) and not in_branch:
            count += 1
    return count


_LOADS_PER_B_CHUNK = 2


def _expected_in_flight(prefetch, lookahead):
    """Prefetch loads after the last load the pre-loop local reads need.

    The scale reads cover every sub-iteration, so the later scale load is always needed. A
    lookahead of two or more reads the next chunks of A and B ahead as well; B follows A in the
    issue order, so the last B load of the last chunk read is the latest such load.
    """
    needed = [n for n, (key, _) in enumerate(prefetch) if "SrdMX" in key[1]]
    assert len(needed) == 2, "expected one load for each of the two scales"
    if lookahead >= 2:
        b_loads = [n for n, (key, _) in enumerate(prefetch) if "SrdB:" in key[1]]
        needed.append(b_loads[_LOADS_PER_B_CHUNK * lookahead - 1])
    return len(prefetch) - 1 - max(needed)


@pytest.mark.parametrize("group,index", _cases(_GATED), ids=_case_ids(_cases(_GATED)))
def test_prefetch_is_the_main_loops_issue_order(group, index):
    asm = _kernels(group)[index]
    assert _pgr(asm) == 1
    _, prefetch, loop, _, _ = _prologue(asm)
    assert prefetch
    assert [key for key, _ in prefetch] == [key for key, _ in loop][: len(prefetch)]
    # A small DepthU unrolls the loop over both LDS buffers; entry is at the first copy.
    assert len(loop) % len(prefetch) == 0


@pytest.mark.parametrize("group,index", _cases(_GATED), ids=_case_ids(_cases(_GATED)))
def test_first_wait_leaves_the_tail_of_the_prefetch_in_flight(group, index):
    asm = _kernels(group)[index]
    lines, prefetch, _, skip, first_wait = _prologue(asm)
    hoisted = _guaranteed_hoisted_loads(lines, skip, first_wait)
    assert hoisted == _FORKS[group][1]

    vmcnt = int(_VMCNT.match(lines[first_wait]).group(1))
    in_flight = _expected_in_flight(prefetch, int(re.search(r"_PLR(\d)_", asm).group(1)))
    assert in_flight > 0
    assert vmcnt == in_flight + hoisted
    assert f"trailing={hoisted}" in lines[first_wait]


@pytest.mark.parametrize("group,index", _cases(_GATED), ids=_case_ids(_cases(_GATED)))
def test_no_other_vector_memory_op_sits_before_the_first_wait(group, index):
    """Stores and non-buffer loads between the prefetch and the wait would break the count."""
    lines, _, _, skip, first_wait = _prologue(_kernels(group)[index])
    for line in lines[skip:first_wait]:
        assert not re.match(r"^\s*(buffer_store|global_|flat_|scratch_)", line), line


@pytest.mark.parametrize("group,index", _cases((_CONTROL_PGR23,)), ids=_case_ids(_cases((_CONTROL_PGR23,))))
def test_deeper_prefetch_keeps_the_full_drain(group, index):
    asm = _kernels(group)[index]
    assert _pgr(asm) in (2, 3)
    assert "trailing=" not in asm
    waits = [_VMCNT.match(line).group(1) for line in asm.split("\n") if "// Wait GR" in line]
    if _pgr(asm) == 2:
        assert waits[0] == "0"
        return
    # PGR 3 issues all three stages first: the waits that follow keep the stages a route enters with in flight,
    # and the NLL route drains in full.
    assert waits[0] != "0" and waits[1] != "0" and waits[2] == "0"
