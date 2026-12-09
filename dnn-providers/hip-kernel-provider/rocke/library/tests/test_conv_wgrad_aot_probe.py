# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The gfx950 wgrad AOT builder must build a ``grouped=1`` implicit-GEMM
instance on a grouped probe problem.

The kernel builder derives grouped vs ungrouped IR from the problem it is
handed (``groups > 1``), not from the instance's ``grouped`` field. An
ungrouped probe therefore packaged ``grouped=1`` instances as ungrouped
binaries, which the host still admitted for grouped graphs: every group read
and wrote group 0's slab, and the two-stage split-K path diverged from every
other candidate.
"""

from types import SimpleNamespace

import pytest

from builders.common.convolution_backward_filter import _implicit_gemm_probe


@pytest.mark.parametrize(
    ("grouped", "group_merge", "groups"),
    [(0, 1, 1), (1, 1, 2), (1, 4, 4), (1, 8, 8)],
)
def test_probe_groupedness_matches_instance(grouped, group_merge, groups):
    probe = _implicit_gemm_probe(
        SimpleNamespace(grouped=grouped, group_merge=group_merge)
    )
    assert probe.groups == groups
    assert probe.C % probe.groups == 0 and probe.K % probe.groups == 0
