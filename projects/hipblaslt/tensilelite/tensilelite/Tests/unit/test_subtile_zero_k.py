# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check empty contractions in complete, assembled gfx950 kernels."""
from pathlib import Path
import re

import pytest

from config_harness import assert_assembles, emit_kernels_from_config

pytestmark = pytest.mark.unit
_CONFIGS = Path(__file__).resolve().parents[1] / "common/gemm/gfx950"


def _instructions(config):
    [(name, source, error)] = emit_kernels_from_config(
        _CONFIGS / config, limit=1, arch="gfx950", canonical=False, expected_fork_count=1)
    assert error == 0, name
    assert_assembles(source, name)
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    return [op for line in source.splitlines() if (op := line.split("//", 1)[0].strip())]


def test_no_tail_empty_slice_zeroes_accumulators_before_input_prefetch():
    ops = _instructions("subtile_mxfp4_swizzlea.yaml")
    branch = ops.index("s_cbranch_scc0 label_SubtileHasIterations")
    assert ops[branch - 1] == "s_cmp_eq_u32 s[sgprLoopCounterL], 0"
    hot = ops.index("label_SubtileHasIterations:")
    empty = ops[branch + 1:hot]
    # The 32x128 tile uses 16 accumulator registers per lane.
    assert empty == [f"v_accvgpr_write acc{i}, 0" for i in range(16)] + ["s_branch label_SkipToEnd"]
    input_read = next(i for i, op in enumerate(ops) if op.startswith("buffer_load") and "sgprSrdA:" in op)
    assert hot < input_read < ops.index("label_SkipToEnd:")


def test_streamk_tail_only_workgroup_runs_the_postloop_store():
    ops = _instructions("subtile_mxfp4_mt320x256_plsin_weave.yaml")
    # The scheduler visits each output tile even at K=0.
    loop_count = ops.index("s_sub_u32 s[sgprLoopCounterL], s[sgprStreamKLocalEnd], s[sgprStreamKLocalStart]")
    assert ops[loop_count + 1:loop_count + 3] == [
        "s_cmp_eq_u32 s[sgprSizesSum+0], 0",
        "s_cselect_b32 s[sgprLoopCounterL], 0, s[sgprLoopCounterL]",
    ]
    # Only a workgroup that skips the whole main loop must cancel its fused NLL store.
    cancel = ops.index("s_cmov_b32 s[sgprPostLoopFusedStore], 0")
    assert ops[cancel - 1] == "s_cmp_eq_u32 s[sgprLoopCounterL], 0"
    assert ops[cancel + 1].startswith("s_cbranch_scc0 ")
    assert any("label_SkipToEnd" in op for op in ops[cancel + 2:cancel + 7])
