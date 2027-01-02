# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused GEMM+RS (FusedA2A: GemmRS) dispatch-order remap characterization."""

import functools
import os
import re

import pytest

from config_harness import assert_assembles, emit_kernels_from_config

pytestmark = pytest.mark.unit

_ARCH = "gfx1250"
_FUSED_RS = os.path.normpath(os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, "common", "comm", "gfx1250", "fused_rs.yaml"))

# Comments on the remap's own instructions; the first two are on every remap.
_REMAP_MARKERS = ("FusedRSDst = dst if PUSH else -1",
                  "FusedTotalWGs = NumWorkGroups0 * NumWorkGroups1 (counter3 election target)",
                  "WorkGroup0 = m * Cs + peer x", "WorkGroup1 = band * Ck + peer y",
                  "FusedMyRank, FusedW", "bands = N1 / Ck",
                  "R = N0 / Cs (dispatch units per band)", "u = cy*R ...", "... + cx (cluster dispatch index)",
                  "u = wg1*N0 ...", "... + wg0 (dispatch index)")
_BRANCH = re.compile(r"^(s_(c?branch|setpc|swappc|endpgm)|\S+:$)")


@functools.cache
def _emit(cluster_dim):
    results = emit_kernels_from_config(_FUSED_RS, limit=8, arch=_ARCH, cluster_dim=cluster_dim,
                                       size_group_index=1 if cluster_dim else 0)
    assert results and all(err == 0 for _b, _s, err in results), [(b, e) for b, _s, e in results]
    return results


@pytest.mark.parametrize("cluster_dim", [None, (2, 2), (4, 2), (2, 4)])
def test_fused_rs_gfx1250_wg_remap(cluster_dim):
    for base, src, _err in _emit(cluster_dim):
        assert_assembles(src, base)
        lines = [(ln.split("//")[0].strip(), ln.partition("//")[2].strip()) for ln in src.splitlines()]
        idx = [i for i, (code, comment) in enumerate(lines) if code and comment in _REMAP_MARKERS]
        found = [lines[i][1] for i in idx]
        for marker in _REMAP_MARKERS[:2]:
            assert found.count(marker) == 1, f"{base}: {marker!r} x{found.count(marker)}"
        window = [code for code, _c in lines[idx[0]:idx[-1] + 1] if code]
        assert not [c for c in window if _BRANCH.match(c)], f"{base}: branch or label inside the remap"
        assert "s_sendmsg_rtn_b32" not in src, f"{base}: ClusterAIDMapping remap emitted"

