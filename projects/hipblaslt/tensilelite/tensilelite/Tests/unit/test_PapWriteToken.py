# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The NLL's PAP group waits for all waves' reads of the bank it writes (gfx1250 TDM).

In a PLR0 PGR2 kernel the PAP group refills the bank the previous NLL read,
not the one the loop's last TDM issue filled for the last NLL. Its
tensor_load_to_lds must be tagged with that bank and come after an
s_wait_dscnt 0 and a barrier that follow the last LDS read before it.
test_classic_pap_tags_its_loads_with_the_bank_they_write covers the tag for
every PLR. A spatial cluster keeps its tensor token behind the cluster
handoff. CPU-only emitted asm.
"""

import re

import pytest

from test_PrefetchAcrossPersistent import _NO_MX_EMIT, _emit_asm, _gp_gfx1250  # noqa: F401  (fixture)

pytestmark = pytest.mark.unit


def _bank(line):
    return re.search(r"sync LDS(\d+)", line).group(1)


def test_plr0_pap_group_issues_after_the_reads_of_its_bank(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    _, asm = _emit_asm(gfx1250_iim, assembler, PrefetchAcrossPersistent=1,
                       **dict(_NO_MX_EMIT, StreamKForceDPOnly=0, PrefetchLocalRead=0))
    assert asm, "rejected or not emitted: %r" % capsys.readouterr().out
    lines = asm.splitlines()
    code = [line.split("//", 1)[0].strip() for line in lines]
    find = lambda pred, lo=0, hi=len(code): [i for i in range(lo, hi) if pred(code[i])]

    loop_end = code.index("label_LoopEndL:")
    skip = code.index("label_PersistentSkipPrefetch:")
    block = find(lambda c: c.startswith("s_cbranch_scc1 label_PersistentSkipPrefetch"), hi=skip)[-1]
    issue = find(lambda c: c.startswith("tensor_load_to_lds"), block, skip)[-1]
    loop_issue = find(lambda c: c.startswith("tensor_load_to_lds"), hi=loop_end)[-1]
    assert _bank(lines[issue]) != _bank(lines[loop_issue]), \
        "the PAP group is tagged with the bank the last NLL reads"

    last_read = find(lambda c: c.startswith("ds_load"), hi=issue)[-1]
    wait = find(lambda c: c == "s_wait_dscnt 0", last_read, issue)
    assert wait, "no s_wait_dscnt 0 after the last LDS read before the PAP group"
    assert find(lambda c: c.startswith("s_barrier_wait"), wait[0], issue), \
        "no barrier between the last LDS read and the PAP group"


def test_cluster_pap_group_syncs_once_behind_the_cluster_handoff(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    """A PLR0 spatial-cluster PAP group keeps its tensor token: the cluster
    handoff's barrier and cluster sync are the only ones ahead of its issue."""
    _, asm = _emit_asm(gfx1250_iim, assembler, PrefetchAcrossPersistent=1, ClusterDim=[2, 2],
                       ForceDisableShadowInit=True, ClusterLocalRead=0,
                       **dict(_NO_MX_EMIT, PrefetchLocalRead=0))
    assert asm, "rejected or not emitted: %r" % capsys.readouterr().out
    block = asm[asm.index("Do not prefetch a reservation twice"):asm.index("label_PersistentSkipPrefetch:")]
    block = block[:block.rindex("tensor_load_to_lds")]
    assert re.findall(r"s_barrier_(?:signal|wait) -[13]", block) == [
        "s_barrier_signal -1", "s_barrier_wait -1", "s_barrier_signal -3", "s_barrier_wait -3"]
