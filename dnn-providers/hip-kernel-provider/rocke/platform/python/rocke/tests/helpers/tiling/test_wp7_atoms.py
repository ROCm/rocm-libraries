# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""WP7 atoms: the LDS-DMA ring mover, the ring pipeline, KPack.join, the permlane epilogue and the
reader's row permutation and offset gate. CPU only."""

from __future__ import annotations

import contextlib

import pytest

from rocke.core.ir import F16
from rocke.tiling.copy import AsyncLdsTileCopy, MmaOperandReader
from rocke.tiling.epilogue import AccLayout, PermlaneWideStore
from rocke.tiling.lds_conflict import NumBuilder
from rocke.tiling.lds_tile import make_lds_tile
from rocke.tiling.mma_atom import KPack
from rocke.tiling.pipeline import RingPipeline, RingPlacement
from rocke.tiling.swizzle import XorSwizzle


class Num(NumBuilder):
    def readfirstlane(self, v):
        return v


def f8_slot(rows):
    return make_lds_tile(rows, 64, F16, XorSwizzle(128, 0, 0))


@pytest.mark.parametrize("rows,dma_waves", [(256, 4), (128, 2), (64, 2), (256, 8)])
def test_async_copy_fills_the_slot_in_the_swizzled_layout(rows, dma_waves):
    """Every lane of every DMA wave: the LDS byte it writes holds the global chunk that the tile's
    swizzle stores there. The slot is covered once."""
    tile = f8_slot(rows)
    K_bytes = 4096
    mover = AsyncLdsTileCopy(tile, K_bytes, dma_waves, "gfx950", stages=2)
    written = {}
    for wave in range(dma_waves):
        for lane in range(64):
            b = Num(0)
            lrow, lchunk = mover.lane_coords(b, lane)
            bound = mover.bind(b, (lrow, lchunk), "rsrc", 0, wave, 0)
            for voff, lds_const in bound.plan:
                # the DMA writes lane `lane` at lds_const + 16 * lane
                lds_byte = lds_const + 16 * lane
                g_row, g_byte = divmod(voff, K_bytes)
                row, phys = divmod(lds_byte, tile.cols * 2)
                assert row == g_row
                assert phys // 16 == tile.physical_chunk(row, g_byte // 16)
                written[lds_byte] = (g_row, g_byte)
    assert len(written) == rows * tile.swizzle.chunks
    assert max(written) + 16 == mover.slot_bytes


def test_async_copy_needs_the_lds_dma_instruction():
    with pytest.raises(ValueError, match="gfx942"):
        AsyncLdsTileCopy(f8_slot(64), 4096, 2, "gfx942", stages=2)


class Rec:
    """Records the ring pipeline's sync ops and the role guards."""

    def __init__(self):
        self.log = []

    def const_i32(self, v):
        return v

    def div(self, a, b):
        return ("div", a, b)

    def mod(self, a, b):
        return ("mod", a, b)

    def add(self, a, b):
        return ("add", a, b)

    def smin(self, a, b):
        return ("smin", a, b)

    def s_waitcnt(self, *, vmcnt=-1, lgkmcnt=-1, expcnt=-1):
        self.log.append(("wait", vmcnt, lgkmcnt))

    def sync_lds_only(self):
        self.log.append("barrier")

    @contextlib.contextmanager
    def scf_if(self, cond):
        self.log.append(("if", cond))
        yield
        self.log.append("endif")


@pytest.mark.parametrize("stages,ops", [(2, 4), (3, 8), (4, 6)])
def test_ring_waits_and_order(stages, ops):
    b = Rec()
    ring = RingPipeline(b, "gfx950", stages, ops)
    ring.prologue(lambda slot: [lambda slot=slot: b.log.append(("dma", slot))])
    cur, nxt = ring.begin_trip("kiv", "step")
    left = ring.place_dma([lambda: b.log.append(("dma", "next"))])
    assert left == []  # pre: issued now
    ring.run_trip([], lambda accs: [lambda: b.log.append("mfma")], ["acc"])
    ring.drain()
    prologue = [("dma", s) for s in range(stages - 1)]
    assert b.log == prologue + [
        ("wait", (stages - 2) * ops, -1),
        "barrier",
        ("dma", "next"),
        "mfma",
        ("wait", 0, -1),
    ]


def test_ring_role_guards_the_dma_of_the_issuing_waves():
    b = Rec()
    ring = RingPipeline(b, "gfx950", 2, 4, role_test=lambda: "is_dma_wave")
    ring.prologue(lambda slot: [lambda: b.log.append("dma")])
    assert b.log == [("if", "is_dma_wave"), "dma", "endif"]


def test_ring_placement_is_checked():
    with pytest.raises(ValueError):
        RingPlacement(dma_pos="middle")
    with pytest.raises(ValueError):
        RingPlacement(dma_spread=2.0)


def test_kpack_joins_two_reads():
    class B:
        def vec_concat(self, x, y):
            return (x, y)

    kp = KPack(16, 32)
    assert kp.reads_per_operand == 2
    assert kp.join(B(), ["lo", "hi"]) == ("lo", "hi")
    with pytest.raises(ValueError):
        kp.join(B(), ["lo"])


def test_permlane_row_permutation_swaps_bits_2_and_3():
    b = NumBuilder(0)
    perm = [PermlaneWideStore.row_permutation(b, r) for r in range(16)]
    assert sorted(perm) == list(range(16))
    for r in range(16):
        expect = (r & 3) | ((r >> 3) & 1) << 2 | ((r >> 2) & 1) << 3
        assert perm[r] == expect


def test_permlane_support_comes_from_the_arch_domain_table():
    assert PermlaneWideStore.supported("gfx950")
    assert not PermlaneWideStore.supported("gfx942")
    with pytest.raises(ValueError, match="odd"):
        PermlaneWideStore(AccLayout(3, 4), 4096, F16)


def test_reader_row_permutation_and_offset_gate():
    tile = f8_slot(128)
    plain = MmaOperandReader(tile)
    perm = MmaOperandReader(tile, row_perm=PermlaneWideStore.row_permutation)
    for lane in range(64):
        p = PermlaneWideStore.row_permutation(NumBuilder(0), lane % 16)
        assert perm.lane_offsets(NumBuilder(0), lane)[0] == tile.element(p, lane // 16)
        assert plain.lane_offsets(NumBuilder(0), lane)[0] == tile.element(
            lane % 16, lane // 16
        )
    with pytest.raises(ValueError, match="ds_read"):
        plain.read(
            NumBuilder(0), "lds", 0, 0, lds_base=32768
        )  # 64 KiB: past the 16-bit field


@pytest.mark.parametrize("shift,left", [(0, 1), (1, 1), (0, 0)])
def test_async_copy_other_swizzles(shift, left):
    tile = make_lds_tile(64, 64, F16, XorSwizzle(128, shift, left))
    mover = AsyncLdsTileCopy(tile, 4096, 2, "gfx950", stages=2)
    seen = set()
    for wave in range(2):
        for lane in range(64):
            b = Num(0)
            bound = mover.bind(b, mover.lane_coords(b, lane), "rsrc", 0, wave, 0)
            for voff, lds_const in bound.plan:
                row, phys = divmod(lds_const + 16 * lane, 128)
                g_row, g_byte = divmod(voff, 4096)
                assert row == g_row and phys // 16 == tile.physical_chunk(
                    row, g_byte // 16
                )
                seen.add((row, phys))
    assert len(seen) == 64 * 8


def test_async_copy_refuses_a_swizzle_an_op_moves():
    with pytest.raises(ValueError, match="period"):  # period 16 rows, an op covers 8
        AsyncLdsTileCopy(
            make_lds_tile(64, 64, F16, XorSwizzle(128, 1, 0)), 4096, 2, "gfx950", 2
        )


class OpsRec(Num):
    def __init__(self):
        super().__init__(0)
        self.issued = []

    def sext(self, v, t):
        return v

    def smem_ptr_add(self, base, off):
        return base + off

    def async_buffer_load_lds(self, rsrc, dst, voff, soffset, dwords, coherency):
        self.issued.append((dst, voff, soffset, dwords))


def test_async_copy_ops_slot_and_k_terms():
    tile = f8_slot(128)
    mover = AsyncLdsTileCopy(tile, 4096, 2, "gfx950", stages=3)
    b = OpsRec()
    bound = mover.bind(b, mover.lane_coords(b, 5), "rsrc", 0, 1, 1000)
    for run in bound.ops(b, 2, 192):
        run()
    assert len(b.issued) == mover.ops_per_wave
    for (dst, voff, soffset, dwords), (v, lds_const) in zip(b.issued, bound.plan):
        assert dst == 1000 + 2 * mover.slot_bytes + lds_const
        assert (voff, soffset, dwords) == (v, 192 * 2, 4)


class RingRec(Rec):
    @contextlib.contextmanager
    def _ctx(self, tag):
        self.log.append(tag)
        yield
        self.log.append("end " + tag)

    def scf_if_else(self, cond, result_types):
        rec = self

        class Branch:
            results = ["merged"]

            def __enter__(self):
                rec.log.append(("ifelse", cond))
                return rec._ctx("then"), rec._ctx("else")

            def __exit__(self, *a):
                rec.log.append("end ifelse")

        return Branch()

    def scf_yield(self, *vals):
        self.log.append("yield")


class Acc:
    type = "acc"


def _trip(placement, role=None, n_mfma=8, n_dma=2):
    b = RingRec()
    ring = RingPipeline(b, "gfx950", 2, n_dma, placement, role_test=role)
    ring.prologue(lambda s: [])
    b.log.clear()
    ring.begin_trip("k", "s")
    dma = ring.place_dma([lambda i=i: b.log.append(f"D{i}") for i in range(n_dma)])
    accs = ring.run_trip(
        dma,
        lambda acc: [lambda j=j: b.log.append(f"M{j}") for j in range(n_mfma)],
        [Acc()],
    )
    return b.log, accs


def test_ring_mix_spreads_the_dma_like_the_control():
    log, _ = _trip(RingPlacement("mix", 0.5))
    body = log[log.index("barrier") + 1 :]
    # per = max(1, int(8 * 0.5) // 2) = 2: a DMA op after MFMA 2 and 4
    assert body == ["M0", "M1", "D0", "M2", "M3", "D1", "M4", "M5", "M6", "M7"]


def test_ring_post_issues_after_the_last_mfma():
    log, _ = _trip(RingPlacement("post"))
    body = log[log.index("barrier") + 1 :]
    assert body == [f"M{j}" for j in range(8)] + ["D0", "D1"]


def test_ring_role_branch_runs_the_dma_in_the_issuing_waves_only():
    log, accs = _trip(RingPlacement("mix", 0.5), role=lambda: "dma_wave")
    assert accs == ["merged"]
    then = log[log.index("then") + 1 : log.index("end then")]
    other = log[log.index("else") + 1 : log.index("end else")]
    assert [x for x in then if x.startswith("D")] == ["D0", "D1"]
    assert [x for x in other if x.startswith("D")] == []
    assert [x for x in other if x.startswith("M")] == [f"M{j}" for j in range(8)]


def test_offset_gate_boundary():
    tile = f8_slot(128)

    class B(NumBuilder):
        def smem_load_vN(self, lds, idx, dtype, n):
            return idx

    reader = MmaOperandReader(tile)
    assert reader.read(B(0), "lds", 0, 0, lds_base=32767) == 32767  # 65534 bytes: fits
    with pytest.raises(ValueError, match="ds_read"):
        reader.read(B(0), "lds", 0, 0, lds_base=32768)


def test_join_kpack_has_no_split():
    with pytest.raises(ValueError, match="join"):
        KPack(16, 32).split(None, None, None)
    with pytest.raises(ValueError, match="permutation"):
        KPack(16, 32).permutation(4)


def test_permlane_support_ignores_target_features():
    assert PermlaneWideStore.supported("gfx950:sramecc+:xnack-")


def test_atom_dma_f8_guards():
    from rocke.helpers.tiling.kernels.tiling_gemm_atom_dma_f8 import build_atom_dma_f8
    from rocke.tiling.device import DeviceProfile

    dev = DeviceProfile(256, 8)
    with pytest.raises(ValueError, match="dma_waves"):
        build_atom_dma_f8(
            1024, 1024, 1024, device=dev, tile_m=256, tile_n=256, dma_waves=16
        )
    with pytest.raises(ValueError, match="placement"):
        build_atom_dma_f8(
            1024, 1024, 1024, device=dev, dma_pos="mix", placement=RingPlacement("post")
        )


# -- MidBarrierRing (the plr2 loop form of the f16 DMA kernel) -------------------------------------
class MidRec(RingRec):
    def sub(self, a, b):
        return ("sub", a, b)

    def s_setprio(self, level):
        self.log.append(("prio", level))


def _mid(role=None, prio=0, placement=None, n_dma=3):
    from rocke.tiling.pipeline import MidBarrierRing

    b = MidRec()
    ring = MidBarrierRing(b, "gfx950", n_dma, placement, role_test=role, prio=prio)
    reads = lambda slot, kk: (b.log.append(("read", kk)), [f"g{kk}"])[1]  # noqa: E731
    stream = lambda vals: lambda accs: [  # noqa: E731
        lambda j=j: b.log.append(f"M{vals[0]}.{j}") for j in range(4)
    ]
    dma = lambda slot: [
        lambda i=i: b.log.append(f"D{i}") for i in range(n_dma)
    ]  # noqa: E731
    return b, ring, reads, stream, dma


def test_mid_barrier_ring_prologue_and_trip_order():
    b, ring, reads, stream, dma = _mid()
    first = ring.prologue(lambda s: [lambda: b.log.append(("slab", s))], reads)
    assert first == ["g0"]
    assert b.log == [("slab", 0), ("wait", 0, -1), "barrier", ("slab", 1), ("read", 0)]
    b.log.clear()
    with ring.steady():
        accs, nxt = ring.trip("k", "s", [Acc()], first, reads, stream, dma)
    assert nxt == ["g0"]
    # read group 1 | MFMA group 0 | wait slab t+1 (nothing newer in flight) | barrier |
    # read group 0 of t+1 | MFMA group 1 with the DMA of slab t+2 spread over the whole stream
    assert b.log == [
        ("read", 1),
        "Mg0.0",
        "Mg0.1",
        "Mg0.2",
        "Mg0.3",
        ("wait", 0, -1),
        "barrier",
        ("read", 0),
        "Mg1.0",
        "D0",
        "Mg1.1",
        "D1",
        "Mg1.2",
        "D2",
        "Mg1.3",
    ]
    b.log.clear()
    ring.drain()
    assert b.log == [("wait", 0, -1)]


def test_mid_barrier_ring_peeled_trips_wait_once_and_drain_nothing():
    b, ring, reads, stream, dma = _mid()
    first = ring.prologue(lambda s: [], reads)
    b.log.clear()
    _, first = ring.trip("k", "s", [Acc()], first, reads, stream, None, read_next=True)
    _, last = ring.trip("k", "s", [Acc()], first, reads, stream, None, read_next=False)
    ring.drain()
    assert last is None
    assert [x for x in b.log if isinstance(x, tuple) and x[0] == "wait"] == [
        ("wait", 0, -1)
    ]
    assert not any(isinstance(x, str) and x.startswith("D") for x in b.log)


def test_mid_barrier_ring_role_and_priority():
    b, ring, reads, stream, dma = _mid(role=lambda: "dma_wave", prio=2)
    first = ring.prologue(lambda s: [lambda: b.log.append("slab")], reads)
    assert b.log[:3] == [("if", "dma_wave"), "slab", "endif"]
    b.log.clear()
    accs, _ = ring.trip("k", "s", [Acc()], first, reads, stream, dma)
    assert accs == ["merged"]
    # Priority wraps MFMA group 0, and group 1 with its DMA branch; the wait and barrier sit outside.
    first_on, first_off = b.log.index(("prio", 2)), b.log.index(("prio", 0))
    assert b.log[first_on + 1 : first_off] == ["Mg0.0", "Mg0.1", "Mg0.2", "Mg0.3"]
    second_on = b.log.index(("prio", 2), first_off)
    assert b.log[first_off + 1 : second_on] == [("wait", 0, -1), "barrier", ("read", 0)]
    assert b.log[second_on + 1] == ("ifelse", "dma_wave")
    assert b.log[-1] == ("prio", 0) and b.log[-2] == "end ifelse"
    assert b.log.count(("prio", 2)) == 2 and b.log.count(("prio", 0)) == 2
    then = b.log[b.log.index("then") + 1 : b.log.index("end then")]
    other = b.log[b.log.index("else") + 1 : b.log.index("end else")]
    assert [x for x in then if x.startswith("D")] == ["D0", "D1", "D2"]
    assert [x for x in other if x.startswith("D")] == []


def test_mid_barrier_ring_rejects_a_trip_that_is_not_a_steady_state():
    from rocke.tiling.sync import WaitError

    b, ring, reads, stream, dma = _mid()
    first = ring.prologue(lambda s: [], reads)
    with pytest.raises(WaitError, match="steady state"):
        with ring.steady():
            ring.trip(
                "k", "s", [Acc()], first, reads, stream, None
            )  # no DMA: the ring drains


def test_atom_dma_f16_guards():
    from rocke.helpers.tiling.kernels.tiling_gemm_atom_dma import build_atom_dma
    from rocke.tiling.device import DeviceProfile

    dev = DeviceProfile(256, 8)
    with pytest.raises(ValueError, match="DeviceProfile"):
        build_atom_dma(1024, 1024, 1024)
    with pytest.raises(ValueError, match="plr2"):
        build_atom_dma(1024, 1024, 1024, device=dev, schedule="plr2", stages=3)
    with pytest.raises(ValueError, match="plr2"):
        build_atom_dma(1024, 1024, 1024, device=dev, schedule="plr2", tile_k=32)
    with pytest.raises(ValueError, match="slabs"):
        build_atom_dma(1024, 1024, 64, device=dev, schedule="plr2")
    with pytest.raises(ValueError, match="peel"):
        build_atom_dma(1024, 1024, 1024, device=dev, peel=True)
    with pytest.raises(ValueError, match="dma_waves"):
        build_atom_dma(1024, 1024, 1024, device=dev, dma_waves=8)
    with pytest.raises(ValueError, match="schedule"):
        build_atom_dma(1024, 1024, 1024, device=dev, schedule="pp")


# -- PingPongRing (the pingpong loop form of the f16 DMA kernel) -----------------------------------
def _pp(stages=2, lag_issues=True, dma_first=True, n_dma=2, role=None, prio=0):
    from rocke.tiling.pipeline import PingPongPlacement, PingPongRing

    b = MidRec()
    ring = PingPongRing(
        b,
        "gfx950",
        stages,
        n_dma,
        lag_issues,
        PingPongPlacement(dma_first),
        role_test=role,
        prio=prio,
    )
    read = lambda: (b.log.append("read"), ["ops"])[1]  # noqa: E731
    stream = lambda ops: lambda accs: [lambda: b.log.append("M")]  # noqa: E731
    dma = lambda: [lambda: b.log.append("D")]  # noqa: E731
    return b, ring, read, stream, dma


@pytest.mark.parametrize("stages", [2, 3, 4])
def test_pingpong_lead_and_lag_waits(stages):
    b, ring, read, stream, dma = _pp(stages)
    ring.prologue(lambda s: [lambda: b.log.append("P")])
    keep = (stages - 2) * 2
    assert b.log == ["P"] * (stages - 1) + [("wait", keep, -1), "barrier"]
    b.log.clear()
    with ring.steady("lead"):
        ring.lead_trip(["acc"], read, stream, dma)
    assert b.log == ["D", "read", "barrier", "M", ("wait", keep, -1), "barrier"]
    b.log.clear()
    ring.lag_head(read, dma)
    with ring.steady("lag"):
        ring.lag_trip(["acc"], ["ops"], read, stream, dma)
    ring.lag_tail(["acc"], ["ops"], stream)
    ring.drain("lag")
    assert b.log == [
        "D", "barrier", "read", ("wait", keep, -1), "barrier",  # head
        "D", "M", "barrier", "read", ("wait", keep, -1), "barrier",  # trip
        "M",  # tail
    ] + ([("wait", 0, -1)] if stages > 2 else [])  # fmt: skip
    # stages=2: the trip's wait already drained the ring, so the drain emits nothing.


def test_pingpong_read_first_and_lead_only_dma():
    b, ring, read, stream, dma = _pp(
        stages=3, lag_issues=False, dma_first=False, role=lambda: "lead_wave"
    )
    ring.prologue(lambda s: [])
    b.log.clear()
    with ring.steady("lead"):
        ring.lead_trip(["acc"], read, stream, dma)
    # read first, then the DMA of the lead waves, guarded; then the two barriers of the trip
    assert b.log == [
        "read", ("if", "lead_wave"), "D", "endif", "barrier", "M", ("wait", 2, -1), "barrier",
    ]  # fmt: skip
    b.log.clear()
    # The lag waves issued no DMA: their ledger is empty and they wait for nothing.
    ring.lag_head(read, dma)
    with ring.steady("lag"):
        ring.lag_trip(["acc"], ["ops"], read, stream, dma)
    ring.drain("lag")
    assert b.log == ["barrier", "read", "barrier", "M", "barrier", "read", "barrier"]


def test_pingpong_priority_wraps_every_mfma_stream():
    b, ring, read, stream, dma = _pp(stages=2, prio=1)
    ring.prologue(lambda s: [])
    b.log.clear()
    ring.lead_trip(["acc"], read, stream, dma)
    ring.lag_trip(["acc"], ["ops"], read, stream, dma)
    ring.lag_tail(["acc"], ["ops"], stream)
    ms = [i for i, x in enumerate(b.log) if x == "M"]
    assert len(ms) == 3
    for i in ms:
        assert b.log[i - 1] == ("prio", 1) and b.log[i + 1] == ("prio", 0)


def test_pingpong_lead_only_needs_a_role():
    from rocke.tiling.pipeline import PingPongRing

    with pytest.raises(ValueError, match="role_test"):
        PingPongRing(MidRec(), "gfx950", 3, 2, lag_issues=False)


def test_ledger_fork_continues_the_parent_serials():
    from rocke.tiling.sync import Counter, SyncLedger

    led = SyncLedger("gfx950")
    t0 = led.issue(Counter.VM, 4, ring="slab")
    a, b = led.fork(), led.fork(inherit=False)
    assert a.pending(Counter.VM) == [t0] and b.pending(Counter.VM) == []
    ta, tb = a.issue(Counter.VM, 1), b.issue(Counter.VM, 1)
    assert ta.serial == tb.serial == t0.serial + 1
    assert led.pending(Counter.VM) == [t0]  # the parent is unchanged


def test_atom_dma_pingpong_guards():
    from rocke.helpers.tiling.kernels.tiling_gemm_atom_dma import build_atom_dma
    from rocke.tiling.device import DeviceProfile

    dev = DeviceProfile(256, 8)
    with pytest.raises(ValueError, match="8k waves"):
        build_atom_dma(1024, 1024, 1024, device=dev, schedule="pingpong")
    pp = dict(device=dev, schedule="pingpong", waves_m=4, waves_n=2)
    with pytest.raises(ValueError, match="dma_waves"):
        build_atom_dma(1024, 1024, 1024, dma_waves=2, **pp)
    with pytest.raises(ValueError, match="pp_order"):
        build_atom_dma(1024, 1024, 1024, pp_order="late", **pp)
    with pytest.raises(ValueError, match="pp_order"):
        build_atom_dma(1024, 1024, 1024, device=dev, pp_order="read_first")
    with pytest.raises(ValueError, match="dma_pos"):
        build_atom_dma(1024, 1024, 1024, dma_pos="mix", **pp)


def test_ring_guard_op_wraps_each_dma_op():
    log, accs = _trip(RingPlacement("mix", 0.5, guard="op"), role=lambda: "dma_wave")
    body = log[log.index("barrier") + 1 :]
    assert accs != ["merged"]  # one stream, no branch with results
    assert body == [
        "M0", "M1", ("if", "dma_wave"), "D0", "endif",
        "M2", "M3", ("if", "dma_wave"), "D1", "endif",
        "M4", "M5", "M6", "M7",
    ]  # fmt: skip
    with pytest.raises(ValueError, match="guard"):
        RingPlacement(guard="wave")
