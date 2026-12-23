# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""InitCIterWmma zeroes the accumulators in every unrolled loop it skips initC for.

With InitCIterWmma=1, initC skips its v_mov when the unrolled loop will run: the
loop's first iteration is cloned (RegionClonePass) with C = 0 on each accumulator's
first WMMA. AdaptiveGemmNTAB=1 emits one loop body per NT combination
(label_LoopBeginL_NTA0_NTB0, ...); each needs its clone, or the first WMMA of that
body accumulates onto whatever the prologue left in the accumulator VGPRs.
"""
from pathlib import Path
import re

import pytest
import yaml

from config_harness import assert_assembles, emit_kernels_from_config

pytestmark = pytest.mark.unit
_CONFIG = Path(__file__).resolve().parents[1] / "common/gemm/gfx12/agntab_coverage_gfx1250.yaml"
_TN = 1  # BenchmarkProblems index of the TN group


def _operands(text):
    ops, depth, cur = [], 0, ""
    for ch in text:
        depth += (ch == "[") - (ch == "]")
        if ch == "," and depth == 0:
            ops.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return ops + [cur.strip()]


@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    config = yaml.safe_load(_CONFIG.read_text())
    forks = config["BenchmarkProblems"][_TN][1]["ForkParameters"]
    overrides = {"ScheduleIterAlg": [0, 4], "AdaptiveGemm": [0], "AdaptiveGemmNTAB": [0, 1],
                 "InitCIterWmma": [1]}
    for fork in forks:
        for key in fork.keys() & overrides.keys():
            fork[key] = overrides[key]
    path = tmp_path_factory.mktemp("iciw") / "agntab_iciw.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    results = emit_kernels_from_config(path, limit=4, arch="gfx1250", canonical=False,
                                       problem_index=_TN, expected_fork_count=4)
    assert len(results) == 4
    return results


def test_every_skipped_initc_loop_starts_from_zero(kernels):
    bodies = set()
    for name, source, error in kernels:
        assert error == 0, (name, error)
        assert_assembles(source, name)
        ntab = int(re.search(r"_AGNTAB([01])_", source).group(1))
        lines = [line.split("//", 1)[0].strip() for line in source.splitlines()]
        assert "label_skipInitCVmov:" in lines, name
        loops = [line[:-1] for line in lines if re.fullmatch(r"label_LoopBeginL\w*:", line)]
        assert len(loops) == (3 if ntab else 1), (name, loops)
        bodies.add(ntab)
        for loop in loops:
            clone = next((i for i, line in enumerate(lines)
                          if re.fullmatch(r"label_InitCIterWmma_%s_\d+:" % loop, line)), None)
            assert clone is not None, "%s: %s has no InitCIterWmma clone" % (name, loop)
            # The clone sits right before its loop, after the loop-entry guard, and ends
            # in a branch to the copied iteration's remainder.
            end = next(i for i in range(clone, len(lines)) if lines[i].startswith("s_branch"))
            assert lines.index(loop + ":") > end, (name, loop)
            heads = {}
            for line in lines[clone:end]:
                if line.startswith("v_wmma"):
                    ops = _operands(line.split(None, 1)[1])
                    heads.setdefault(ops[0], ops[3].split()[0])
            assert heads, (name, loop)
            assert set(heads.values()) == {"0"}, (name, loop, heads)
    assert bodies == {0, 1}
