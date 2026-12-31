# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import os
import re

import pytest

from codegen_harness import emit_kernels_from_logic


pytestmark = pytest.mark.unit

_LOGIC = os.path.join(
    os.path.dirname(__file__), "data", "test_data", "_logic", "gfx942", "F8NHS_TN_tail_reload.yaml"
)


@pytest.fixture(scope="module")
def tail_reload_source():
    results = emit_kernels_from_logic(_LOGIC, canonical=False)
    assert len(results) == 1
    _base, source, error = results[0]
    assert error == 0
    name = source[source.index(".globl ") :].split(None, 2)[1]
    assert "_MT32x16x512_" in name and "_GRVWA16_GRVWB16_" in name
    return source


@pytest.mark.parametrize("tc", ["A", "B"])
def test_tail_reload_bound_is_the_buffer_limit(tail_reload_source, tc):
    """ROCM-35314: the tail loop keeps its wide loads, whose range check zeroes any dword that
    crosses the end of the tensor, and then re-reads byte by byte every load tile in which some
    lane's load crosses that end. The end has to come from the buffer limit (Srd+2), which
    follows the leading dimension. rows * (SizeL % DepthU) is the end of a packed tile: with
    8-bit data, k = 1 and lda = 2 it misses the tile holding row M-2, and that row reads zero."""
    source = tail_reload_source
    check = source.index("label_CheckAddr%s:" % tc)
    bound = re.search(r"^v_cmp_lt_i32 s\[\d+:\d+\], v\d+, (s\d+)", source[check:], re.M)
    assert bound is not None
    reg = bound[1]

    start = source.index("/* find the last element location for %s */" % tc.lower())
    end = source.index("label_LoadA:", start)
    writes = re.findall(r"^(s_\w+) %s, ([^/\n]*)" % reg, source[start:end], re.M)
    assert writes, "%s is not set where the last element is located" % reg
    op, operands = writes[-1]
    srcs = [s.strip() for s in operands.split(",")]
    assert op == "s_sub_u32" and srcs[0] == "s[sgprSrd%s+2]" % tc, writes
    assert int(srcs[1]) >= 0
