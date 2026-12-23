# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU checks of the gfx950 bf16 MLA decode main kernel: admission, kernel name,
LDS layout (from the kernel's own layout functions), the compiled resources (no scratch, one
workgroup per CU, MFMA count bounds), the inline-asm DMA wait protocol replayed over the
compiled instruction stream, and the launch refusal of ``sm_scale <= 0``.

The numeric lane is ``test_mla_decode_gfx950_numeric.py``.
"""

from __future__ import annotations

import functools
import re
import tempfile
import unittest
from pathlib import Path

from dispatch.mla.decode import mla_decode_plan
from tests import _mla_decode_isa as _isa
from kernels.mla._mla_decode_common import (
    MlaDecodeSpec,
    decode_block,
    decode_grid,
    mla_decode_signature,
)
from kernels.mla.mla_decode_gfx950 import (
    BN,
    K_STEPS,
    SLOT_BYTES,
    V_TILES,
    _Pipe,
    build_mla_decode_fwd_gfx950,
    id_lds_bytes,
    lds_bytes,
    nope_byte,
    nope_elem,
    ops_per_step,
    rope_byte,
    rope_xor,
    supports_mla_decode_gfx950,
    two_stage,
)

_SPECS = {
    "h64": MlaDecodeSpec("gfx950", 64),
    "h128_hpw32": MlaDecodeSpec("gfx950", 128, heads_per_wave=32),
    "h128_hpw16": MlaDecodeSpec("gfx950", 128),
    "h128_w8": MlaDecodeSpec("gfx950", 128, waves=8),
    # The layouts the plan ships (lazy threshold, bf16 partials included), by dispatch.
    "plan_h64": mla_decode_plan("gfx950", 64, 8, 8192, 256).spec,
    "plan_h128_narrow": mla_decode_plan("gfx950", 128, 1, 512, 256).spec,
    "plan_h128_wide": mla_decode_plan("gfx950", 128, 32, 8192, 256).spec,
}


class TestAdmission(unittest.TestCase):
    def test_shipped_variants_are_admitted(self):
        for name, spec in _SPECS.items():
            with self.subTest(name):
                ok, why = supports_mla_decode_gfx950(spec)
                self.assertTrue(ok, why)

    def test_refusals_name_the_reason(self):
        cases = [
            (MlaDecodeSpec("gfx942", 64), "gfx950 only"),
            (MlaDecodeSpec("gfx950", 64, waves=2), "waves"),
            (MlaDecodeSpec("gfx950", 64, waves=1), "waves"),
            (MlaDecodeSpec("gfx950", 64, block_n=16), "block_n"),
            (MlaDecodeSpec("gfx950", 64, kv_slots=5), "LDS"),
            # layouts that spill registers to scratch, and knobs the kernel does not have
            (MlaDecodeSpec("gfx950", 64, kv_nt=True), "kv_nt"),
            (
                MlaDecodeSpec("gfx950", 256, heads_per_wave=32, waves=8),
                "waves=8 with heads_per_wave=32",
            ),
            (
                MlaDecodeSpec(
                    "gfx950",
                    128,
                    heads_per_wave=32,
                    kv_slots=3,
                    lazy_tau=8.0,
                    route="streamk",
                ),
                "spills",
            ),
        ]
        for spec, word in cases:
            with self.subTest(spec.kernel_name()):
                ok, why = supports_mla_decode_gfx950(spec)
                self.assertFalse(ok)
                self.assertIn(word, why)
                with self.assertRaisesRegex(ValueError, word):
                    build_mla_decode_fwd_gfx950(spec)

    def test_ring_fits_the_lds(self):
        self.assertEqual(SLOT_BYTES, 32 * (1024 + 32 + 128))
        self.assertEqual(
            lds_bytes(_SPECS["h64"]), 4 * 37888 + id_lds_bytes(_SPECS["h64"])
        )
        self.assertLessEqual(lds_bytes(_SPECS["h64"]), 163840)

    def test_grid_and_block(self):
        self.assertEqual(decode_grid(_SPECS["h128_hpw16"], 5, 3), (2, 5, 3))
        self.assertEqual(decode_grid(_SPECS["h128_hpw32"], 5, 3), (1, 5, 3))
        self.assertEqual(decode_block(_SPECS["h64"]), (256, 1, 1))
        self.assertEqual(decode_grid(_SPECS["h128_w8"], 5, 3), (1, 5, 3))
        self.assertEqual(decode_block(_SPECS["h128_w8"]), (512, 1, 1))


class TestKernelDef(unittest.TestCase):
    def test_name_and_abi(self):
        for name, spec in _SPECS.items():
            with self.subTest(name):
                k = build_mla_decode_fwd_gfx950(spec)
                self.assertEqual(k.name, spec.kernel_name())
                sig = mla_decode_signature(spec)
                self.assertEqual(len(k.params), len(sig))


# ---------------------------------------------------------------------------
# LDS layout: a model of the documented swizzle, run through the LDS predictor
# ---------------------------------------------------------------------------


def _predict(opcode: str, addrs: list[int], width: int):
    from rocke.analysis.lds import LdsAccess, predict_lds_conflicts

    acc = tuple(
        LdsAccess(access_id=i, lane=i, lds_byte_address=a, access_width_bytes=width)
        for i, a in enumerate(addrs)
    )
    return predict_lds_conflicts(
        target="gfx950", opcode=opcode, wave_size=64, accesses=acc
    )


class TestLdsLayout(unittest.TestCase):
    """The K ``ds_read_b128`` and the V ``ds_read_b64_tr_b16`` of every k-step / tile
    are bank-conflict free for the layout the DMA writes. The addresses come from the
    kernel module's own layout functions (``nope_byte``, ``rope_byte``) and the slot geometry it
    shares with the emitter, so a change of the pad or the rope swizzle is checked here.
    """

    def test_regions_tile_the_slot(self):
        """Nope rows (padded stride) first, then the rope rows, to the end of the slot; every
        rope row is a permutation of its own 128 B."""
        self.assertLessEqual(nope_byte(BN - 1, 63) + 16, rope_byte(0, 0))
        self.assertEqual(rope_byte(BN - 1, 0) // 128 * 128 + 128, SLOT_BYTES)
        for r in range(BN):
            row0 = rope_byte(r, 0) // 128 * 128
            self.assertEqual(
                sorted(rope_byte(r, c) for c in range(8)),
                [row0 + 16 * c for c in range(8)],
            )

    def test_rope_xor_is_the_row_pair_index(self):
        """Rows ``2 i`` and ``2 i + 1`` share the XOR ``i & 7`` (the emitter runs the same
        expression on IR values)."""
        for row in range(BN):
            self.assertEqual(rope_xor(row), (row >> 1) & 7)

    def test_k_nope_reads(self):
        for k in range(16):
            for tb in range(2):
                addrs = [
                    nope_byte(16 * tb + lane % 16, 4 * k + lane // 16)
                    for lane in range(64)
                ]
                self.assertEqual(
                    _predict("ds_read_b128", addrs, 16).conflict_groups, ()
                )

    def test_k_rope_reads(self):
        for kk in range(2):
            addrs = [rope_byte(lane % 16, 4 * kk + lane // 16) for lane in range(64)]
            self.assertEqual(_predict("ds_read_b128", addrs, 16).conflict_groups, ())

    def test_v_transpose_reads(self):
        for n in range(32):
            for blk in range(2):
                addrs = []
                for lane in range(64):
                    r = 16 * blk + 4 * (lane // 16) + (lane // 4) % 4
                    # the emitter's V address (``v0`` plus the tile immediate): lane half
                    # ``j_half`` picks the chunk, ``v_half`` the 8 B inside it
                    chunk = 2 * n + (lane % 4) // 2
                    addrs.append(2 * nope_elem(r, chunk, 4 * (lane % 2)))
                self.assertEqual(_predict("ds_read_b64", addrs, 8).conflict_groups, ())


# ---------------------------------------------------------------------------
# Compiled resources
# ---------------------------------------------------------------------------


def _compiled(name: str):
    """The :class:`HsacoAnalysis` (with the disassembly) of the compiled kernel ``_SPECS[name]``,
    or skip where the compiler tools are missing."""
    return _compiled_spec(_SPECS[name])


@functools.lru_cache(maxsize=None)
def _compiled_spec(spec: MlaDecodeSpec):
    """The same for any spec."""
    from rocke.analysis.isa import analyze_hsaco
    from rocke.tests.comgr import compile_kernel_or_skip

    art = compile_kernel_or_skip(build_mla_decode_fwd_gfx950(spec), arch="gfx950")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mla_decode.hsaco"
        path.write_bytes(bytes(art.hsaco))
        try:
            return analyze_hsaco(path, keep_text=True)
        except (FileNotFoundError, RuntimeError) as exc:  # pragma: no cover
            raise unittest.SkipTest(f"HSACO introspection unavailable: {exc}")


class TestCompiledResources(unittest.TestCase):
    """One workgroup per CU (LDS ring), no scratch, the registers recorded.

    ``analyze_hsaco`` reports the unified VGPR+AGPR file as ``vgpr_count``."""

    VGPRS_PER_SIMD = 512

    @classmethod
    def setUpClass(cls):
        cls.res = {n: _compiled(n).resources for n in _SPECS}
        cls.isa = {n: _compiled(n).isa for n in _SPECS}

    def test_no_scratch_no_spill(self):
        for name, r in self.res.items():
            with self.subTest(name):
                self.assertEqual(r.scratch_bytes, 0)
                self.assertEqual(r.raw.get("vgpr_spill_count", 0), 0)
                self.assertEqual(r.raw.get("sgpr_spill_count", 0), 0)

    def test_the_admitted_neighbours_of_the_refused_layouts_do_not_spill(self):
        """Admission refuses the layouts that spill (see ``supports_mla_decode_gfx950``); the
        ones next to them stay admitted and clean."""
        for spec in (
            MlaDecodeSpec(
                "gfx950", 128, heads_per_wave=32, kv_slots=3, route="streamk"
            ),
            MlaDecodeSpec(
                "gfx950", 128, heads_per_wave=32, lazy_tau=8.0, route="streamk"
            ),
            MlaDecodeSpec("gfx950", 128, heads_per_wave=32, kv_slots=3, lazy_tau=8.0),
        ):
            with self.subTest(spec.kernel_name()):
                ok, why = supports_mla_decode_gfx950(spec)
                self.assertTrue(ok, why)
                r = _compiled_spec(spec).resources
                self.assertEqual(r.scratch_bytes, 0)
                self.assertEqual(r.raw.get("vgpr_spill_count", 0), 0)

    def test_mfma_count_bounds(self):
        """Bounds, not a pin: at least the scores and the P.V of every step of one loop
        (``K_STEPS`` score MFMAs per token block and head tile, ``V_TILES`` for P.V), and not
        more than the loops (main and tail, the peeled step, the prologue) can hold."""
        for name, isa in self.isa.items():
            with self.subTest(name):
                tiles = _SPECS[name].heads_per_wave // 16
                per_step = (2 * K_STEPS + V_TILES) * tiles
                self.assertGreaterEqual(isa.mfma, per_step)
                self.assertLessEqual(isa.mfma, 6 * per_step)

    def test_lds_is_the_ring(self):
        for name, r in self.res.items():
            with self.subTest(name):
                self.assertEqual(r.lds_bytes, lds_bytes(_SPECS[name]))

    def test_waves_per_simd_fit_the_register_file(self):
        """Declared occupancy: 4 waves per workgroup, one per SIMD, 512 registers; 8
        waves, two per SIMD, 256 registers each."""
        for name, r in self.res.items():
            with self.subTest(name):
                per_simd = _SPECS[name].waves // 4
                self.assertLessEqual(r.vgpr_count, self.VGPRS_PER_SIMD // per_simd)
                self.assertEqual(r.max_flat_workgroup_size, _SPECS[name].threads())


# ---------------------------------------------------------------------------
# The inline-asm DMA wait protocol, replayed over the compiled instruction stream
# ---------------------------------------------------------------------------
#
# The KV tiles and their token ids are copied to LDS by inline asm the compiler does not
# track, so every wait in the pipeline is an explicit, counted ``s_waitcnt vmcnt(n)``
# (``_Pipe``). A wait that is too large is a data race that shows up only now and then on a
# device. This replays the memory operations of the compiled prologue and main loop(s) in
# issue order, retires them in order the way ``vmcnt`` does (all but the ``n`` most recent
# when a wait is reached), and checks, with the operations the backend actually emitted and
# placed (query loads included):
#   1. the DMA of tile ``t`` is issued only after the copy of tile ``t``'s token ids retired;
#   2. at the top barrier of step ``u`` the DMA of the tile the step reads (``u`` or, in the
#      two-stage step, ``u + 1``) retired.

_VMCNT = _isa.VMCNT


def _stream(text: str) -> list:
    return _isa.parse_listing(text)


def _events(stream: list, lo: int, hi: int) -> list:
    """Vector-memory operations, vmcnt waits and barriers of ``[lo, hi]``, in address order."""
    ev = []
    for addr, t, _ in stream:
        if not lo <= addr <= hi:
            continue
        op = t.split()[0]
        if op == "global_load_lds_dword":
            ev.append(("ids", 0))
        elif op == "global_load_lds_dwordx4":
            ev.append(("rope" if ", off" in t else "row", 0))
        elif op.startswith(("global_", "buffer_", "flat_")) and (
            "load" in op or "store" in op
        ):
            ev.append(("other", 0))
        elif op == "s_waitcnt" and _VMCNT.search(t):
            ev.append(("wait", int(_VMCNT.search(t).group(1))))
        elif op == "s_barrier":
            ev.append(("barrier", 0))
    return ev


def _loops(stream: list) -> list:
    """Address ranges of the loops that issue token-id copies, outermost, in program order."""
    return _isa.loops_issuing(stream, lambda t: t.split()[0] == "global_load_lds_dword")


def _replay(prologue, loops, order, *, lead, rows, with_rope, bump=0) -> list:
    """Violations of the two rules above for the executed loop sequence ``order`` (indices
    into ``loops``) after ``prologue``; ``bump`` raises every loop's top wait (a planted bug).
    """
    ops = retired = cur = step = 0
    ids_op, groups, bad = [], [], []
    per_group = rows + (1 if with_rope else 0)

    def run(events, top_barrier_of=None):
        nonlocal ops, retired, cur
        # the wait that guards the top barrier is the last wait before the first barrier
        first_barrier = next(
            (i for i, e in enumerate(events) if e[0] == "barrier"), None
        )
        top_wait = None
        if top_barrier_of is not None and first_barrier is not None:
            top_wait = max(
                i for i, e in enumerate(events[:first_barrier]) if e[0] == "wait"
            )
        for i, (kind, n) in enumerate(events):
            if kind == "ids":
                ids_op.append(ops)
                ops += 1
            elif kind in ("row", "rope"):
                if kind == "rope" and not with_rope:
                    continue
                if cur == 0:
                    t = len(groups)
                    groups.append([])
                    if t >= len(ids_op) or ids_op[t] >= retired:
                        bad.append(f"DMA of tile {t} issued before its ids retired")
                groups[-1].append(ops)
                ops += 1
                cur = (cur + 1) % per_group
            elif kind == "other":
                ops += 1
            elif kind == "wait":
                retired = max(retired, ops - (n + (bump if i == top_wait else 0)))
            elif (
                kind == "barrier" and i == first_barrier and top_barrier_of is not None
            ):
                tile = top_barrier_of + lead
                done = tile < len(groups) and len(groups[tile]) == per_group
                if not done or groups[tile][-1] >= retired:
                    bad.append(
                        f"step {top_barrier_of}: DMA of tile {tile} not retired at the barrier"
                    )

    run(prologue)
    for k in order:
        run(loops[k], top_barrier_of=step)
        step += 1
    return bad


class TestDmaWaitProtocol(unittest.TestCase):
    NAMES = (
        "h64",
        "h128_hpw32",
        "h128_hpw16",
        "h128_w8",
        "plan_h64",
        "plan_h128_narrow",
        "plan_h128_wide",
    )
    STEADY = 12  # iterations: past the ring depth plus the id lead

    def setUp(self):
        if len(_SPECS) < 4:  # pragma: no cover
            self.skipTest("no specs")

    def _parts(self, name):
        stream = _stream(_compiled(name).objdump_text)
        loops = _loops(stream)
        first_ids = next(
            a for a, t, _ in stream if t.split()[0] == "global_load_lds_dword"
        )
        prologue = _events(stream, first_ids, loops[0][0] - 1)
        return prologue, [_events(stream, lo, hi) for lo, hi in loops]

    def _orders(self, nloops):
        """Executed loop sequences, the steady-state one last."""
        if nloops == 1:
            return [[0], [0] * self.STEADY]
        return [[1], [0, 1], [0] * self.STEADY + [1]]

    def test_waits_cover_what_the_loop_reads(self):
        for name in self.NAMES:
            spec = _SPECS[name]
            prologue, loops = self._parts(name)
            lead = 1 if two_stage(spec) else 0
            rows = BN // spec.waves
            for with_rope in (True, False):
                if not with_rope and spec.waves != 8:
                    continue  # with 4 waves per tile every wave issues the rope rows
                for order in self._orders(len(loops)):
                    with self.subTest(name=name, with_rope=with_rope, order=order[:3]):
                        bad = _replay(
                            prologue,
                            loops,
                            order,
                            lead=lead,
                            rows=rows,
                            with_rope=with_rope,
                        )
                        self.assertEqual(bad, [])

    def test_a_larger_top_wait_is_caught(self):
        """Planted bug: every loop's top wait allows one more operation in flight. The replay must
        flag it for the operation set the kernel counts (a wave without rope rows at 8 waves).
        """
        for name in self.NAMES:
            spec = _SPECS[name]
            prologue, loops = self._parts(name)
            lead = 1 if two_stage(spec) else 0
            rows = BN // spec.waves
            counted = (
                spec.waves != 8
            )  # the counted model: rope rows in the op count at 4 waves
            # only the steady state (the prologue drains the ring before the first steps)
            for order in self._orders(len(loops))[-1:]:
                with self.subTest(name=name, order=order[:3]):
                    bad = _replay(
                        prologue,
                        loops,
                        order,
                        lead=lead,
                        rows=rows,
                        with_rope=counted,
                        bump=1,
                    )
                    self.assertTrue(
                        bad, "a wait one larger than the model must be flagged"
                    )

    def test_the_emitted_wait_is_within_the_pipeline_model(self):
        """The loop's top wait is not larger than ``_Pipe.wait`` for the operations a step issues,
        and the loop issues exactly the operations ``ops_per_step`` counts."""
        for name in self.NAMES:
            spec = _SPECS[name]
            _prologue, loops = self._parts(name)
            gw = spec.waves
            for ev in loops:
                kinds = [k for k, _ in ev]
                with self.subTest(name=name):
                    self.assertEqual(kinds.count("ids"), 1)
                    self.assertEqual(kinds.count("row"), BN // gw)
                    self.assertEqual(kinds.count("rope"), 1)
                    counted = 1 + BN // gw + (1 if gw == 4 else 0)
                    self.assertEqual(counted, ops_per_step(spec))
                    first_barrier = kinds.index("barrier")
                    top = max(
                        i for i, k in enumerate(kinds[:first_barrier]) if k == "wait"
                    )
                    pipe = _Pipe(
                        spec.slots() - 1,
                        ops_per_step(spec),
                        1 if two_stage(spec) else 0,
                    )
                    self.assertLessEqual(ev[top][1], pipe.wait)


class TestLaunchRefusal(unittest.TestCase):
    """The kernel takes the running max on raw scores and scales afterwards, so it is only
    right for ``sm_scale > 0``: the launch path refuses anything else before touching a device.
    """

    def test_runner_refuses_a_non_positive_scale(self):
        from builders.mla.mla_decode_runner import run_mla_decode
        from builders.mla.ref_mla_decode import make_decode_problem

        p = make_decode_problem([40], 64, seed=1)
        for bad in (0.0, -0.0416, float("nan"), float("inf")):
            with self.subTest(sm_scale=bad):
                with self.assertRaisesRegex(ValueError, "sm_scale"):
                    run_mla_decode(
                        "gfx950", p["q"], p["kv"], p["kv_indptr"], p["kv_indices"], bad
                    )


if __name__ == "__main__":
    unittest.main()
