# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The last NLL's PAP group waits for the other waves' reads of its bank (gfx1250 TDM).

In a PLR0 kernel the PAP group issues between the two NLLs and refills the bank
the first NLL read. Every wave's reads of that bank must complete before any
wave's TDM write lands there, so a barrier has to separate the first NLL's last
LDS read from the group's tensor_load_to_lds. CPU-only emitted asm.
"""

import pytest

from test_PrefetchAcrossPersistent import _NO_MX_EMIT, _emit_asm, _gp_gfx1250  # noqa: F401  (fixture)

pytestmark = pytest.mark.unit


def test_plr0_streamk_pap_group_issues_after_a_barrier(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    _, asm = _emit_asm(gfx1250_iim, assembler, PrefetchAcrossPersistent=1,
                       **dict(_NO_MX_EMIT, PrefetchLocalRead=0, StreamKForceDPOnly=0))
    assert asm, "rejected or not emitted: %r" % capsys.readouterr().out
    lines = [line.split("//", 1)[0].strip() for line in asm.splitlines()]
    skip = lines.index("label_PersistentSkipPrefetch:")
    issue = max(i for i in range(skip) if lines[i].startswith("tensor_load_to_lds"))
    lastRead = max(i for i in range(issue) if lines[i].startswith("ds_load"))
    assert lines.index("label_LoopEndL:") < lastRead, "the PAP group is not in the NLL"
    assert any(lines[i].startswith("s_barrier_wait") for i in range(lastRead, issue)), \
        "the PAP tensor_load_to_lds can overwrite LDS another wave is still reading"
