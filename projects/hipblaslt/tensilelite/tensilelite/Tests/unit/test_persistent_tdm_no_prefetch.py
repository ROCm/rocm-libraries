# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""TDM loads without a global-read prefetch (TDMInst 3, PrefetchGlobalRead 0) on persistent
StaticGrid kernels (DataParallel, StreamK), gfx1250.

A non-persistent kernel takes the combination; a persistent one used to require
PrefetchGlobalRead 1 or 2. A StaticGrid kernel builds everything a tile's loads depend
on (the TDM descriptors, the K offset, the stagger offsets, the loop counter) after the
tile head, so without a prefetch nothing is carried from one tile into the next, and

- its unroll loop is the loop of the non-persistent kernel;
- the first local read of a tile waits for that tile's first load and a barrier;
- the tail loop puts the local read pointers back where the next tile expects them;
- a tile ends with its LDS reads drained and a barrier before the next tile loads.

All of it is checked on emitted kernels, which are assembled for gfx1250 and the
gfx1250-strict stepping.
"""

import copy
import re

import pytest

from persistent_static_grid_helpers import (  # noqa: F401  (target is a fixture)
    _MODES, _NON_PERSISTENT, _PROBLEMS, _assemble, _derive, _emit, _index, _instructions, _scratch,
    target)

pytestmark = pytest.mark.unit

_NO_PREFETCH_PROBLEMS = dict(
    _PROBLEMS,
    bf16=dict(ProblemType={"DataType": "B", "DestDataType": "B"}, mi=[16, 16, 32, 1, 1, 2, 2, 2, 2]),
)
_VARIANTS = {
    "default": {},
    "ScheduleIterAlg3": dict(ScheduleIterAlg=3),
    "ScheduleIterAlg4": dict(ScheduleIterAlg=4),
    "PrefetchLocalRead0": dict(PrefetchLocalRead=0),
    "TDMFuse1": dict(TDMFuse=1),
    "TDMFuse2": dict(TDMFuse=2),
    "NoTailLoop": dict(NoTailLoop=True),
    "StaggerU0": dict(StaggerU=0),
    "DepthU512": dict(DepthU=512),
    "PrefetchGL2": dict(PrefetchGL2=1),
}
_CASES = [(mode, problem, variant) for mode in _MODES for problem in _NO_PREFETCH_PROBLEMS
          for variant in _VARIANTS]
_IDS = ["%s-%s-%s" % case for case in _CASES]


def _generate(target, assembler, capsys, mode, problem, variant=None, **extra):
    overrides = dict(_MODES[mode] if mode else _NON_PERSISTENT, ScheduleIterAlg=0, HalfPLR=0,
                     PrefetchGlobalRead=0, **copy.deepcopy(_NO_PREFETCH_PROBLEMS[problem]))
    overrides.update(_VARIANTS[variant] if variant else {})
    overrides.update(extra)
    solution, out = _derive(target, assembler, capsys, **overrides)
    assert solution["Valid"], out
    assert solution["PrefetchGlobalRead"] == 0 and solution["TDMInst"] == 3
    assert solution["enableTDMA"] and solution["enableTDMB"]
    if mode:
        assert solution["TileProcessingStrategy"] == mode and solution["WorkAssignment"] == "StaticGrid"
    else:
        assert solution["TileProcessingStrategy"] == "None"
    return (solution,) + _emit(solution, assembler)


@pytest.mark.parametrize("mode,problem,variant", _CASES, ids=_IDS)
def test_persistent_tdm_kernel_without_prefetch(target, assembler, capsys, tmp_path, mode, problem, variant):
    solution, writer, source, named = _generate(target, assembler, capsys, mode, problem, variant)
    _, _, _, namedFlat = _generate(target, assembler, capsys, None, problem, variant)
    lines, linesFlat = _instructions(named), _instructions(namedFlat)

    tile = _index(lines, "PersistentLoopStart")
    begin, end = _index(lines, "LoopBeginL"), _index(lines, "LoopEndL")
    close = _index(lines, "PersistentLoopClose")
    assert tile < begin < end < close

    # The unroll loop: the non-persistent loop.
    flatLoop = linesFlat[_index(linesFlat, "LoopBeginL"):_index(linesFlat, "LoopEndL")]
    assert _scratch(lines[begin:end]) == _scratch(flatLoop)

    # No load is issued before the tile head, and every TDM descriptor a load uses is
    # built after it: nothing a tile's loads depend on survives from the previous tile.
    loads = [i for i, line in enumerate(lines) if line.startswith("tensor_load_to_lds")]
    assert loads and loads[0] > tile
    owners = {m.group(1) for i in loads for m in [re.match(r"tensor_load_to_lds s\[sgprtdm(\w+)Group0:", lines[i])]}
    assert owners
    for owner in sorted(owners):
        init = "s_mov_b32 s[sgprtdm%sGroup0+0], 1" % owner
        assert init in lines[tile:loads[0]], "the %s descriptor is not rebuilt per tile" % owner
        assert init not in lines[:tile]
    # So are the loop counter and, for StreamK, the K range it starts from.
    setup = lines[tile:loads[0]]
    assert [line for line in setup if re.match(r"s_\w+ s\[sgprLoopCounterL\],", line)]
    if mode == "StreamK":
        assert [line for line in setup
                if line.startswith("s_sub_u32 s[sgprLoopCounterL], s[sgprStreamKLocalEnd], s[sgprStreamKLocalStart]")]

    # The first local read of a tile comes after its first load has landed and a barrier.
    firstRead = next(i for i in range(loads[0], len(lines)) if lines[i].startswith("ds_load"))
    between = lines[loads[0]:firstRead]
    wait = between.index("s_wait_tensorcnt 0")
    assert "s_barrier_wait -1" in between[wait:]
    assert not [line for line in lines[tile:loads[0]] if line.startswith("ds_")]

    # The tail loop advances the local read pointers and takes the advance back, for the next tile.
    if "label_TailLoopEndL:" in lines and not solution["NoTailLoop"]:
        afterTail = lines[_index(lines, "TailLoopEndL"):_index(lines, "SkipTailLoopL")]
        for tc in "AB":
            restore = "v_sub_nc_u32 v[vgprLocalReadAddr%s], v[vgprLocalReadAddr%s], " % (tc, tc)
            assert [line for line in afterTail if line.startswith(restore)], "LocalReadAddr%s is not restored" % tc

    # A tile ends with its LDS reads drained and a barrier, then the back-edge; nothing
    # touches LDS in between, so the next tile's first load cannot overtake a read.
    tail = lines[close + 1:]
    assert tail[0].startswith("s_cmp_ge_u32 ") and tail[1] == "s_cbranch_scc1 label_StaticGrid_CloseDone"
    assert tail[2:5] == ["s_wait_dscnt 0", "s_barrier_signal -1", "s_barrier_wait -1"]
    backEdge = next(i for i, line in enumerate(tail) if line.startswith("s_setpc_b64"))
    assert "label_PersistentLoopStart" in "".join(tail[:backEdge])
    assert not [line for line in tail[:backEdge] if line.startswith(("ds_", "tensor_"))]
    heads = [i for i, line in enumerate(lines) if "label_PersistentLoopStart" in line and i > tile]
    assert heads and min(heads) > close

    assert writer.sgprPool.size() <= writer.states.regCaps["MaxSgpr"]
    _assemble(tmp_path, source, target[0])


@pytest.mark.parametrize("mode,peak", [("DataParallel", 92), ("StreamK", 97)])
def test_mx_sgpr_peak_without_prefetch(target, assembler, capsys, mode, peak, record_property):
    """The tight kernels are the MX ones. Without a prefetch a DataParallel kernel holds what
    it holds with PrefetchGlobalRead 1, a StreamK kernel one SGPR more; both stay under the limit."""
    _, writer, _, _ = _generate(target, assembler, capsys, mode, "mxf8")
    record_property("sgpr_peak", writer.sgprPool.size())
    assert writer.sgprPool.size() == peak <= writer.states.regCaps["MaxSgpr"]


@pytest.mark.parametrize("extra,reason", [
    (dict(StreamK=4), "TDMInst=3 with WorkAssignment=DynamicWorkQueue requires PrefetchGlobalRead in (1, 2)"),
    (dict(StreamK=5), "TDMInst=3 with WorkAssignment=Hybrid requires PrefetchGlobalRead in (1, 2)"),
    (dict(StreamK=3, StreamKForceDPOnly=1, PrefetchAcrossPersistent=1, AssertSummationElementMultiple=256),
     "PrefetchAcrossPersistent requires PGR >= 1"),
    (dict(StreamK=3, StreamKForceDPOnly=0, ClusterDim=[2, 1], StaggerU=0),
     "StreamK spatial clustering requires PrefetchGlobalRead in (1,2) without UseSubtileImpl"),
    # Any work-group cluster needs a prefetch: without one the first tensor load sits in the
    # unroll loop and the cluster barrier pass has no run-up to pair its first-load wait with.
    (dict(StreamK=3, StreamKForceDPOnly=1, ClusterDim=[2, 1], StaggerU=0),
     "ClusterDim != [1, 1] requires PrefetchGlobalRead >= 1"),
], ids=["DynamicWorkQueue", "Hybrid", "PrefetchAcrossPersistent", "StreamK-cluster", "DataParallel-cluster"])
def test_no_prefetch_stays_rejected_where_a_prefetch_is_required(target, assembler, capsys, extra, reason):
    accepted, out = _derive(target, assembler, capsys, PrefetchGlobalRead=1, **extra)
    assert accepted["Valid"], out
    solution, out = _derive(target, assembler, capsys, PrefetchGlobalRead=0, **extra)
    assert not solution["Valid"]
    assert "reject: " + reason in out


_GPU_CONFIG = "tensilelite/Tests/common/streamk/gfx1250/core/sk_tdm_pgr0.yaml"


@pytest.mark.parametrize("problem", [0, 1], ids=["f8", "mxf8"])
def test_gpu_config_generates_every_fork(problem):
    """The GPU test config: no fork is rejected or dropped at code generation, so a
    hardware run covers all of them."""
    from char_paths import resolve_tensile_path
    from config_harness import emit_kernels_from_config

    path = resolve_tensile_path(_GPU_CONFIG)
    # 2 MatrixInstructions x PrefetchLocalRead 0/1 x ScheduleIterAlg 0/4 x StreamK/DataParallel
    results = emit_kernels_from_config(path, limit=16, arch="gfx1250", problem_index=problem,
                                       expected_fork_count=16)
    assert len(results) == 16
    assert all(error == 0 for _, _, error in results), [name for name, _, error in results if error]
    assert all("label_PersistentLoopStart:" in source for _, source, _ in results)
