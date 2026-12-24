# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""K-step ring refills: the refill offset, the staged gate in group_lr_gr, and
the instruction scheduler spreading a staged slot's loads over its reads."""

from rocisa.container import DSModifiers, MUBUFModifiers, sgpr, vgpr
from rocisa.instruction import BufferLoadB128, DSLoadB128, SBarrier, SMovB32, SWaitCnt

from tensilelite.Components.Subtile.InstructionPredicates import _isBufferLoad, _isDsRead
from tensilelite.Components.Subtile.InstructionScheduler import _interleaveReadsAndLoads
from tensilelite.Components.Subtile.LogicalScheduler import (
    Dep, GRPlacement, LRPlacement, LogicalScheduler, MFMATileRange, ReadGranularity,
    SchedulerConfig, WaitLROp,
)


def _config():
    return SchedulerConfig(
        numMFMATilesM=8, numMFMATilesN=8, numSubIterK=4,
        lrA=ReadGranularity(mn=8, k=1), lrB=ReadGranularity(mn=8, k=1),
        grA=ReadGranularity(mn=8, k=1), grB=ReadGranularity(mn=8, k=1),
        pgr=1, plr=1, kRing={'A': 2})


def _scheduler(cfg):
    sched = LogicalScheduler.__new__(LogicalScheduler)
    sched.config = cfg
    return sched


def _lr(tensor, k):
    return LRPlacement(tensor=tensor, mtIteration=0,
                       tiles=MFMATileRange(k, k + 1, 0, 8), subIterK_slot=0)


def _gr(tensor, k, mt=0):
    return GRPlacement(tensor=tensor, mtIteration=mt,
                       tiles=MFMATileRange(k, k + 1, 0, 8), subIterK_slot=0)


def test_ring_refill_leads_by_the_ring_plus_the_local_read_prefetch():
    assert _config().kRingLead('A') == 3


def test_the_last_slots_refill_overwrites_the_next_macro_tiles_first_k_step():
    cfg = _config()
    # Slot 3 loads K step 3 + 3 = 6, K step 2 of macro tile 1, into the slot
    # of its K step 0, which slot 3 of macro tile 0 reads (PLR1).
    assert cfg.kRingTarget('A', 1, 2) == (1, 0)
    lower = {('A', 1): [(3, 0, 8, 0, 1)]}
    sched = _scheduler(cfg)
    assert sched._has_lr_conflict(lower, 'A', 1, 2, 0, 8, 2, 3)
    assert not sched._has_lr_conflict(lower, 'A', 1, 3, 0, 8, 2, 3)


def _slot():
    """Slot 0 under PLR1: it reads K step 1 of A, B and SA, refills A's slot
    of K step 1 with K step 3, and reloads B behind its own reads."""
    lrA, lrB, lrSA = _lr('A', 1), _lr('B', 1), _lr('SA', 1)
    grA, grB = _gr('A', 3), _gr('B', 0, mt=1)
    grA.deps = [Dep(ref=lrA, mt_offset=0)]
    grB.deps = [Dep(ref=lrB, mt_offset=0)]
    return [lrA, lrB, lrSA], [grA, grB]


def test_a_ring_gr_is_gated_on_its_own_reads_and_the_rest_on_every_read():
    lrs, grs = _slot()
    assert _scheduler(_config())._stagedGates(lrs, grs) == [0, 2]


def test_without_a_ring_tensor_nothing_is_staged():
    lrs, grs = _slot()
    cfg = _config()
    cfg.kRing = None
    assert _scheduler(cfg)._stagedGates(lrs, grs) is None


def test_stages_out_of_issue_order_are_not_staged():
    lrs, grs = _slot()
    # B issues first (_gr_sort_key) but would wait behind A's later stage.
    assert _scheduler(_config())._stagedGates(lrs, list(reversed(grs))) is None


def test_staged_chain_opens_each_stage_with_a_read_wait_and_barrier():
    lrs, grs = _slot()
    sched = _scheduler(_config())
    sched._chainSplit(lrs, grs, sched._stagedGates(lrs, grs))
    lrA, lrB, lrSA = lrs
    grA, grB = grs
    order = [lrA, grA, lrB, lrSA, grB]
    for prev, node in zip(order, order[1:]):
        assert [d.ref for d in node.deps] == [prev]
    for gr in grs:
        assert isinstance(gr.preOps[0], WaitLROp) and gr.preOps[0].has_sync
        assert gr.staged


def _read(i):
    return DSLoadB128(dst=vgpr(4 * i, 4), src=vgpr(200), ds=DSModifiers(offset=16 * i))


def _load(i):
    return BufferLoadB128(dst=vgpr(100 + i, 4), vaddr=vgpr(201), saddr=sgpr(0, 4), soffset=0,
                          mubuf=MUBUFModifiers(offen=True))


def _path(insts):
    return list(enumerate(insts))


def test_a_staged_sections_loads_spread_over_the_reads_behind_its_barrier():
    head = [SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1), SBarrier()]
    loads = [x for i in range(2) for x in (SMovB32(dst=sgpr(4), src=i), _load(i))]
    reads = [_read(i) for i in range(4)]
    path = _path([_read(9)] + head + loads + reads)
    mixed = [inst for _, inst in _interleaveReadsAndLoads(path)]
    # The first section and the opening wait and barrier stay in front.
    assert mixed[:3] == [path[0][1]] + head
    kinds = ['r' if _isDsRead(x) else 'l' if _isBufferLoad(x) else 's' for x in mixed[3:]]
    assert kinds == ['r', 's', 'l', 'r', 'r', 's', 'l', 'r']


def test_a_path_whose_late_sections_hold_only_loads_is_unchanged():
    head = [SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1), SBarrier()]
    path = _path([_read(0), _read(1)] + head + [_load(0), _load(1)])
    assert _interleaveReadsAndLoads(path) is None
