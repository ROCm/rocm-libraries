# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1250 fused GEMM+RS (FusedA2A: GemmRS) PUSH pass and SDMA handshake characterization."""

import pytest

from config_harness import assert_assembles
from test_fused_rs_remap_gfx1250_char import _emit

pytestmark = pytest.mark.unit

# ATOMIC DW0 and COPY_SUBWIN DW12 with their scope fields at SCOPE_SYS.
_PACKET_CONSTANTS = ("0x1e30000a", "0xc0c0000")
# One copy per store variant (full and edge tiles).
_MARKERS = (
    "FusedRSDst < 0? (own segment)",
    "fused-RS: last WG of the band?",
    "fused-RS: no -> no COPY",
    "pre-op == tokenTiles-1? (this card's last packet to dst_rank)",
    "not the last submitter for dst_rank -> skip the queue-tail ATOMICs",
    "poll self flag[lane] low dword (system scope, sc0 sc1)",
    "poll the outbound counter (system scope, sc0 sc1)",
    "clear self flag[lane] (system scope, sc0 sc1)",
    "clear the outbound counter (system scope, sc0 sc1)",
    "fused-RS: W == 1 -> nothing to drain",
)


@pytest.mark.parametrize("cluster_dim", [None, (2, 2), (4, 2), (2, 4)])
def test_fused_rs_gfx1250_push(cluster_dim):
    for base, src, _err in _emit(cluster_dim):
        assert_assembles(src, base)
        counts = {m: src.count(m) for m in _MARKERS}
        assert min(counts.values()) == max(counts.values()) > 0, f"{base}: {counts}"
        missing = [m for m in _PACKET_CONSTANTS if m not in src]
        assert not missing, f"{base}: missing {missing}"
