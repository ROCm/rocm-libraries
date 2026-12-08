# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Every PAP group waits for all waves' reads of the LDS bank it writes (gfx1250 TDM).

A PAP group refills the bank the loop trip before it read. Each of its
tensor_load_to_lds must come after a barrier that follows every wave's reads of
that bank: walking back from the issue to the trip's own TDM issue, a read of
the bank must sit before an s_wait_dscnt that covers it, ahead of an
s_barrier_wait. The bank written is the trip's TDM bank, flipped by each
descriptor bank swap in between. CPU-only emitted asm.
"""

import re

import pytest

from test_PrefetchAcrossPersistent import _NO_MX_EMIT, _RAP_NO_MX, _emit_asm, _gp_gfx1250  # noqa: F401  (fixture)

pytestmark = pytest.mark.unit

_SK = dict(_NO_MX_EMIT, StreamKForceDPOnly=0)
_CASES = {
    "pgr2_plr0": dict(_SK, PrefetchLocalRead=0),
    "pgr2_plr0_dp": dict(_SK, PrefetchLocalRead=0, StreamKForceDPOnly=1),
    "pgr2_plr1": dict(_SK, PrefetchLocalRead=1),
    "pgr2_plr2": dict(_SK, PrefetchLocalRead=2),
    "pgr1_plr0": dict(_SK, PrefetchGlobalRead=1, PrefetchLocalRead=0),
    "pgr1_plr2": dict(_SK, PrefetchGlobalRead=1, PrefetchLocalRead=2),
    "fuse1_plr0": dict(_SK, PrefetchLocalRead=0, TDMFuse=1),
    "cluster_plr1": dict(_NO_MX_EMIT, PrefetchLocalRead=1, ClusterDim=[2, 2], ForceDisableShadowInit=True,
                         ClusterLocalRead=0),
    "rap_plr1": dict(_RAP_NO_MX, PrefetchLocalRead=1),
    "halfplr": dict(_NO_MX_EMIT, PrefetchLocalRead=1, HalfPLR=1, StreamKForceDPOnly=1),
}


def _unfenced_reads(asm):
    lines = asm.splitlines()
    code = [line.split("//", 1)[0].strip() for line in lines]
    banks = lambda i: set(re.findall(r"sync LDS(\d+)", lines[i].partition("//")[2]))
    # HalfPLR loop copies enter a shared PAP body; check the path into each entry.
    issues = [i for i, c in enumerate(code) if c.startswith("s_cbranch_scc1 label_HalfPlrPAPEntry_")]
    group = None
    for i, c in enumerate(code):
        if "Do not prefetch a reservation twice" in lines[i]:
            group = i
        elif c.startswith(("label_PersistentSkipPrefetch", "label_HalfPlrPrefetchAcrossPersistent")):
            group = None
        elif c.startswith("tensor_load_to_lds") and group is not None and "HalfPlrPAPEntry" not in asm:
            issues.append(i)
            group = None
    assert issues, "no PAP group emitted"
    bad = []
    for issue in issues:
        reads, flipped, fence, outstanding = [], set(), 0, 0
        for i in range(issue - 1, -1, -1):
            c = code[i]
            if c.startswith("tensor_load_to_lds"):
                tensor = re.search(r"sgprtdm(\w+?)Group0", c).group(1)
                written = {str(int(b) ^ (tensor in flipped)) for b in banks(i)}
                bad += [i + 1 for i in reads if banks(i) & written]
                break
            flip = re.match(r"s_xor_b32 s\[sgprtdm(\w+?)Group0\+1\]", c) or \
                ("Do swap" in lines[i] and re.match(r"s_add_i32 s\[sgprtdm(\w+?)Group0\+1\]", c))
            if flip:
                flipped ^= {flip.group(1)}
            elif c.startswith("ds_load") and (fence < 2 or outstanding > 0):
                reads.append(i)
                outstanding -= fence == 2
            elif fence == 0 and c.startswith("s_barrier_wait"):
                fence = 1
            elif fence == 1 and c.startswith("s_wait_dscnt"):
                fence, outstanding = 2, int(c.split()[1], 0)
    return bad


@pytest.mark.parametrize("case", sorted(_CASES))
def test_pap_group_issues_after_the_reads_of_its_bank(_gp_gfx1250, gfx1250_iim, assembler, capsys, case):
    _, asm = _emit_asm(gfx1250_iim, assembler, PrefetchAcrossPersistent=1, **_CASES[case])
    assert asm, "rejected or not emitted: %r" % capsys.readouterr().out
    assert not _unfenced_reads(asm), \
        "a PAP tensor_load_to_lds can overwrite LDS another wave is still reading (asm lines %s)" % _unfenced_reads(asm)
