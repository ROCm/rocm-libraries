# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Global-read and instruction prefetch rules of persistent StaticGrid kernels (DataParallel,
StreamK) on gfx1250.

TDMInst 3 takes PrefetchGlobalRead 0, as in a non-persistent kernel; the other work assignments
and the features that need a prefetch still reject it. An explicit absolute instruction prefetch
is rejected on every persistent kernel.
"""

import pytest

from test_halfplr_streamk_rejects import _derive, _gp_gfx1250  # noqa: F401  (_gp_gfx1250 is a fixture)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("_gp_gfx1250")]

_MODES = {
    "DataParallel": dict(StreamK=3, StreamKForceDPOnly=1),
    "StreamK": dict(StreamK=3, StreamKForceDPOnly=0),
}
_GPU_CONFIG = "tensilelite/Tests/common/streamk/gfx1250/core/sk_tdm_pgr0.yaml"


@pytest.mark.parametrize("mode", _MODES)
def test_static_grid_tdm_accepts_no_prefetch(gfx1250_iim, assembler, capsys, mode):
    solution, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=0, PrefetchGlobalRead=0, **_MODES[mode])
    assert solution["Valid"], out
    assert solution["TileProcessingStrategy"] == mode and solution["WorkAssignment"] == "StaticGrid"
    assert solution["PrefetchGlobalRead"] == 0 and solution["TDMInst"] == 3
    assert solution["enableTDMA"] and solution["enableTDMB"]


@pytest.mark.parametrize("extra,reason", [
    (dict(StreamK=4), "TDMInst=3 with WorkAssignment=DynamicWorkQueue requires PrefetchGlobalRead in (1, 2)"),
    (dict(StreamK=5), "TDMInst=3 with WorkAssignment=Hybrid requires PrefetchGlobalRead in (1, 2)"),
    (dict(StreamK=3, StreamKForceDPOnly=1, PrefetchAcrossPersistent=1, AssertSummationElementMultiple=256),
     "PrefetchAcrossPersistent requires PGR >= 1"),
    (dict(StreamK=3, StreamKForceDPOnly=0, ClusterDim=[2, 1], StaggerU=0),
     "StreamK spatial clustering requires PrefetchGlobalRead in (1,2) without UseSubtileImpl"),
    (dict(StreamK=3, StreamKForceDPOnly=1, ClusterDim=[2, 1], StaggerU=0),
     "ClusterDim != [1, 1] requires PrefetchGlobalRead >= 1"),
], ids=["DynamicWorkQueue", "Hybrid", "PrefetchAcrossPersistent", "StreamK-cluster", "DataParallel-cluster"])
def test_no_prefetch_stays_rejected_where_a_prefetch_is_required(gfx1250_iim, assembler, capsys, extra, reason):
    accepted, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=0, PrefetchGlobalRead=1, **extra)
    assert accepted["Valid"], out
    solution, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=0, PrefetchGlobalRead=0, **extra)
    assert not solution["Valid"]
    assert "reject: " + reason in out


@pytest.mark.parametrize("problem", [0, 1], ids=["f8", "mxf8"])
def test_gpu_config_generates_every_fork(problem):
    """No fork of the GPU config is rejected or dropped, so a hardware run covers all of them."""
    from char_paths import resolve_tensile_path
    from config_harness import emit_kernels_from_config

    # 2 MatrixInstructions x PrefetchLocalRead 0/1 x ScheduleIterAlg 0/4 x StreamK/DataParallel
    results = emit_kernels_from_config(resolve_tensile_path(_GPU_CONFIG), limit=16, arch="gfx1250",
                                       problem_index=problem, expected_fork_count=16)
    assert len(results) == 16
    assert all(error == 0 for _, _, error in results), [name for name, _, error in results if error]


@pytest.mark.parametrize("mode", _MODES)
def test_explicit_absolute_instruction_prefetch_is_rejected(gfx1250_iim, assembler, capsys, mode):
    solution, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=0, SwInstructionPrefetch=2, **_MODES[mode])
    assert not solution["Valid"]
    assert ("reject: SwInstructionPrefetch=2 (Absolute) is not supported on persistent kernels "
            "(TileProcessingStrategy=%s)" % mode) in out
