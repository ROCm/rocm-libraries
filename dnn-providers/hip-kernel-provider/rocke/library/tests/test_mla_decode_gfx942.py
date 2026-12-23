# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU lane for the gfx942 bf16 MLA decode main kernel: admission (a function of the spec
alone) and the compiler check of every compile path, naming, launch geometry, the LDS layout (from
the kernel's own layout functions), what the compiled code object declares (resources,
instruction-count bounds) and the direct-to-LDS copy wait protocol replayed over the
compiled instruction stream.

Nothing here launches a kernel; the numeric lane is
``test_mla_decode_gfx942_numeric.py``.
"""

from __future__ import annotations

import dataclasses
import functools
import shutil
import tempfile
import types
from pathlib import Path

import pytest

from kernels.mla._mla_decode_common import (
    MLA_DECODE_ARGS,
    MlaDecodeSpec,
    decode_block,
    decode_grid,
    mla_decode_signature,
)
from dispatch.mla.decode import mla_decode_plan
from kernels.mla.mla_decode_gfx942 import (
    DMA_PER_TILE,
    build_mla_decode_fwd_gfx942,
    compiler_refusal,
    nope_byte,
    rope_byte,
    supports_mla_decode_gfx942,
    swizzle,
)
from rocke.tests.compiler_tools import require_tools_or_skip
from tests import _mla_decode_isa as _isa

SLOT_BYTES = 16 * 1152
LDS_PER_CU = 65536

# (H, heads_per_wave, kv_slots)
VARIANTS = [(64, 16, 2), (64, 16, 3), (128, 16, 2), (128, 32, 2), (128, 32, 3)]


def _spec(H=64, hpw=16, slots=2, **kw):
    return MlaDecodeSpec(
        arch="gfx942", num_heads=H, heads_per_wave=hpw, kv_slots=slots, **kw
    )


class TestAdmission:
    @pytest.mark.parametrize("H,hpw,slots", VARIANTS)
    def test_variants_admitted(self, H, hpw, slots):
        ok, why = supports_mla_decode_gfx942(_spec(H, hpw, slots))
        assert ok, why

    def test_arch_default_slots_fit(self):
        ok, why = supports_mla_decode_gfx942(
            MlaDecodeSpec(arch="gfx942", num_heads=128)
        )
        assert ok, why

    @pytest.mark.parametrize(
        "spec,needle",
        [
            (MlaDecodeSpec(arch="gfx950", num_heads=64), "gfx942 only"),
            (_spec(block_n=32), "block_n"),
            (MlaDecodeSpec(arch="gfx942", num_heads=64, waves=2), "waves"),
            (_spec(slots=4), "kv_slots"),
        ],
    )
    def test_refusals_name_the_reason(self, spec, needle):
        ok, why = supports_mla_decode_gfx942(spec)
        assert not ok
        assert needle in why

    def test_build_refuses_an_unadmitted_spec(self):
        with pytest.raises(ValueError, match="gfx942 only"):
            build_mla_decode_fwd_gfx942(MlaDecodeSpec(arch="gfx950", num_heads=64))

    def test_three_slots_is_the_deepest_ring_in_lds(self):
        assert 3 * SLOT_BYTES <= LDS_PER_CU < 4 * SLOT_BYTES


class TestGeometry:
    def test_block_is_four_waves(self):
        assert decode_block(_spec()) == (256, 1, 1)

    @pytest.mark.parametrize("H,hpw,groups", [(64, 16, 1), (128, 16, 2), (128, 32, 1)])
    def test_grid_is_head_groups_by_batch_by_split(self, H, hpw, groups):
        assert decode_grid(_spec(H, hpw), 5, 7) == (groups, 5, 7)

    def test_kernel_name_is_the_specs(self):
        for H, hpw, slots in VARIANTS:
            spec = _spec(H, hpw, slots)
            assert build_mla_decode_fwd_gfx942(spec).name == spec.kernel_name()

    def test_params_follow_the_shared_abi(self):
        kernel = build_mla_decode_fwd_gfx942(_spec())
        assert [p.name for p in kernel.params] == [a.name for a in MLA_DECODE_ARGS]
        assert [s["name"] for s in mla_decode_signature(_spec())] == [
            a.name for a in MLA_DECODE_ARGS
        ]


# The layouts the plan ships (lazy threshold, bf16 partials, non-temporal loads for big pools).
PLANNED = {
    "plan_h64": mla_decode_plan("gfx942", 64, 8, 8192, 304).spec,
    "plan_h128_narrow": mla_decode_plan("gfx942", 128, 1, 512, 304).spec,
    "plan_h128_wide": mla_decode_plan("gfx942", 128, 32, 2048, 304).spec,
    "plan_h128_nt": mla_decode_plan("gfx942", 128, 32, 8192, 304).spec,
}


def _analysis(H, hpw, slots):
    return _analysis_spec(_spec(H, hpw, slots))


@functools.lru_cache(maxsize=None)
def _analysis_spec(spec):
    """The :class:`HsacoAnalysis` (with the disassembly) of the compiled kernel, or
    skip where the compiler tools are missing."""
    try:
        from rocke.analysis.isa import analyze_hsaco
        from rocke.helpers.compile import compile_kernel
        from rocke.runtime.comgr import loaded_compiler_info
    except ImportError as exc:  # pragma: no cover - environment-dependent
        require_tools_or_skip(f"comgr/resource tools unavailable: {exc}")
    compiler = loaded_compiler_info()
    if compiler is None or compiler.llvm_version is None:
        require_tools_or_skip("no queryable comgr")
    ok, why = supports_mla_decode_gfx942(spec)
    if not ok:
        pytest.skip(why)
    art = compile_kernel(
        build_mla_decode_fwd_gfx942(spec), arch="gfx942", capture_ir_text=False
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mla_decode.hsaco"
        path.write_bytes(bytes(art.hsaco))
        try:
            analysis = analyze_hsaco(path, keep_text=True)
        except (FileNotFoundError, RuntimeError) as exc:  # pragma: no cover
            require_tools_or_skip(f"HSACO introspection unavailable: {exc}")
    return analysis


def _compiled(H, hpw, slots):
    """``(resources, isa stats)`` of the compiled kernel."""
    analysis = _analysis(H, hpw, slots)
    return analysis.resources, analysis.isa


def _instructions(text: str) -> list[str]:
    """Mnemonic plus operands of every instruction of an ``llvm-objdump -d`` listing."""
    out = []
    for line in text.splitlines():
        body = line.split("//")[0].strip()
        if body and body[0].isalpha() and not body.endswith(":") and " " in body + " ":
            out.append(" ".join(body.split()))
    return out


@pytest.mark.parametrize("H,hpw,slots", VARIANTS)
class TestCompiledKernel:
    def test_no_scratch(self, H, hpw, slots):
        res, _ = _compiled(H, hpw, slots)
        assert res.scratch_bytes == 0

    def test_lds_is_the_ring(self, H, hpw, slots):
        res, _ = _compiled(H, hpw, slots)
        assert res.lds_bytes == slots * SLOT_BYTES <= LDS_PER_CU

    def test_registers_fit_one_workgroup_per_cu(self, H, hpw, slots):
        """Four waves, one per SIMD: the unified file holds 512 registers per
        lane (256 architectural + 256 AGPR), and ``vgpr_count`` is their total."""
        res, _ = _compiled(H, hpw, slots)
        assert res.vgpr_count <= 512
        assert res.max_flat_workgroup_size == 256

    def test_mfma_count_bounds(self, H, hpw, slots):
        """Bounds, not a pin: at least one step's MFMAs (68 per head tile: 36 score + 32 PV)
        and not more than twice the main and the masked tail loop, each unrolled by the ring
        depth, with room for the scores of tile 0 and what the backend peels."""
        _, isa = _compiled(H, hpw, slots)
        tiles = hpw // 16
        assert 68 * tiles <= isa.mfma <= 4 * slots * 68 * tiles

    def test_kv_tile_goes_through_direct_lds_loads(self, H, hpw, slots):
        """18 instructions per tile, whole tiles only: at least one per step of
        both unrolled loops (the prologue's tiles, and any the backend peels, come
        on top); the K/V tile never touches a VGPR. The only LDS writes are the
        partial staged through LDS in the epilogue (at least one per head tile and
        group)."""
        _, isa = _compiled(H, hpw, slots)
        assert isa.buffer_load_lds % DMA_PER_TILE == 0
        assert isa.buffer_load_lds >= DMA_PER_TILE * 2 * slots
        assert 8 * (hpw // 16) <= isa.ds_write <= 16 * 64 * (hpw // 16)


@pytest.mark.parametrize("H,hpw,slots", [v for v in VARIANTS if v[2] == 3])
def test_prologue_wait_covers_tile_zero_in_the_emitted_order(H, hpw, slots):
    """The prologue waits for tile 0 with ``s_waitcnt vmcnt(18)``, which retires every
    vector-memory operation but the 18 most recent. That is tile 0 only if the 18
    operations issued last before the wait are tile 1's direct-to-LDS loads (and tile
    0's 18 precede them), in the instruction order the backend emitted, whatever the
    IR order was: an op placed behind tile 1 (a query load, an id load) would make the
    wait a no-op for tile 0, and the QK would read stale LDS."""
    ins = _instructions(_analysis(H, hpw, slots).objdump_text)
    wait = next(
        i for i, t in enumerate(ins) if t.startswith("s_waitcnt") and "vmcnt(18)" in t
    )
    vmem = [
        t
        for t in ins[:wait]
        if t.startswith(("global_load", "buffer_load", "global_store", "buffer_store"))
    ]
    dma = [t.startswith("buffer_load") and t.endswith(" lds") for t in vmem]
    assert len(dma) >= 36
    assert all(
        dma[-36:]
    ), "tile 0 or tile 1 DMA is not the last 36 memory ops before the wait"
    # Tile 1's DMA is issued under a branch that skips it when the range has one tile:
    # the skipped path must wait for everything (vmcnt(0)).
    assert any(
        t.startswith("s_waitcnt") and "vmcnt(0)" in t for t in ins[wait : wait + 60]
    )


def _dma_lines(spec):
    from rocke.analysis.isa import analyze_hsaco
    from rocke.helpers.compile import compile_kernel

    art = compile_kernel(
        build_mla_decode_fwd_gfx942(spec), arch="gfx942", capture_ir_text=False
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "k.hsaco"
        path.write_bytes(bytes(art.hsaco))
        text = analyze_hsaco(path, keep_text=True).objdump_text
    return [
        t
        for t in _instructions(text)
        if t.startswith("buffer_load") and t.endswith(" lds")
    ]


def test_bf16_partials_leave_as_8_byte_stores_and_keep_the_budget():
    """``partial_dtype="bf16"`` turns the 32 16 B partial stores per head tile into 8 B
    stores and changes nothing else about the kernel's resources."""
    if shutil.which("llvm-objdump") is None:
        require_tools_or_skip("llvm-objdump missing")
    from rocke.analysis.isa import analyze_hsaco
    from rocke.helpers.compile import compile_kernel

    def stores(spec):
        art = compile_kernel(
            build_mla_decode_fwd_gfx942(spec), arch="gfx942", capture_ir_text=False
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "k.hsaco"
            path.write_bytes(bytes(art.hsaco))
            an = analyze_hsaco(path, keep_text=True)
        ins = _instructions(an.objdump_text)
        return (
            sum(t.startswith("global_store_dwordx4") for t in ins),
            sum(t.startswith("global_store_dwordx2") for t in ins),
            an.resources,
        )

    for H, hpw in ((64, 16), (128, 32)):
        x4_f32, x2_f32, res_f32 = stores(_spec(H, hpw, 3))
        x4_bf16, x2_bf16, res_bf16 = stores(_spec(H, hpw, 3, partial_dtype="bf16"))
        # the 16 B partial stores turn into 8 B ones (how many is the store pattern's business)
        assert x4_bf16 < x4_f32 and x2_bf16 > x2_f32
        assert res_bf16.scratch_bytes == 0
        assert res_bf16.lds_bytes == res_f32.lds_bytes
        assert res_bf16.vgpr_count <= res_f32.vgpr_count + 4


def test_kv_nt_marks_every_tile_load_non_temporal():
    """``kv_nt`` puts the non-temporal bits on every direct-to-LDS tile load and
    nothing else changes about their count; the default policy sets none."""
    if shutil.which("llvm-objdump") is None:
        require_tools_or_skip("llvm-objdump missing")
    plain = _dma_lines(_spec(128, 32, 3))
    nt = _dma_lines(dataclasses.replace(_spec(128, 32, 3), kv_nt=True))
    assert plain and len(plain) == len(nt)
    assert not any(" nt" in t or " sc" in t for t in plain)
    assert all(" nt" in t and " sc0" in t for t in nt)


# ---------------------------------------------------------------------------
# Admission is a function of the spec; the compiler is checked where it compiles
# ---------------------------------------------------------------------------


class TestCompilerRefusal:
    def test_admission_does_not_look_at_the_loaded_compiler(self, monkeypatch):
        """The IR of every admitted spec is the same whatever COMGR is loaded, so admission (and
        with it dispatch and the IR goldens) must not change with it."""
        import rocke.runtime.comgr as comgr

        wide = _spec(128, 32, 3, lazy_tau=32.0)
        before = supports_mla_decode_gfx942(wide)
        old = types.SimpleNamespace(llvm_version=(20, 0, 0))
        monkeypatch.setattr(comgr, "loaded_compiler_info", lambda: old)
        assert supports_mla_decode_gfx942(wide) == before == (True, "")

    @pytest.mark.parametrize(
        "major,refused",
        [(20, True), (21, True), (22, False), (24, False), (None, False)],
    )
    def test_agpr_pinned_accumulator_needs_a_backend_that_honours_it(
        self, major, refused
    ):
        assert bool(compiler_refusal(_spec(128, 32, 3), major)) is refused
        assert not compiler_refusal(
            _spec(128, 16, 3), major
        )  # no AGPR pinning at 16 heads
        assert not compiler_refusal(_spec(64, 16, 2), major)

    @pytest.mark.parametrize("major,refused", [(20, True), (21, True), (22, False)])
    def test_every_compile_path_refuses_by_the_loaded_compiler(
        self, monkeypatch, major, refused
    ):
        """The builder is where every compile of a decode kernel starts (the runner, the dispatch
        candidate's ``build``): it refuses a spec the loaded compiler cannot compile, before any IR is
        emitted."""
        import builders.mla.mla_decode_runner as runner
        import kernels.mla.mla_decode_gfx942 as mod
        from dispatch.mla import MLA_REGISTRY

        spec = _spec(128, 32, 3, lazy_tau=32.0)
        monkeypatch.setattr(mod, "loaded_llvm_major", lambda: major)
        candidate = MLA_REGISTRY.get("mla_decode_fwd_gfx942")
        if refused:
            for build in (
                build_mla_decode_fwd_gfx942,
                lambda s: candidate.build(s, "gfx942"),
                lambda s: runner.main_kernel_builder("gfx942")(s),
            ):
                with pytest.raises(ValueError, match="agpr_alloc"):
                    build(spec)
        else:
            assert build_mla_decode_fwd_gfx942(spec).name == spec.kernel_name()
        # a layout that does not pin AGPRs builds whatever the compiler
        assert build_mla_decode_fwd_gfx942(_spec(64, 16, 2)).name


class TestLazyThresholdAdmission:
    """``lazy_tau > 0`` is what the plan ships; the layouts it combines with (three slots, 32 heads
    per wave) are admitted and covered by the numeric lane."""

    @pytest.mark.parametrize("H,hpw,slots", VARIANTS)
    @pytest.mark.parametrize("tau", [8.0, 32.0])
    def test_admitted(self, H, hpw, slots, tau):
        ok, why = supports_mla_decode_gfx942(_spec(H, hpw, slots, lazy_tau=tau))
        assert ok, why

    @pytest.mark.parametrize("name", sorted(PLANNED))
    def test_planned_layouts_are_admitted_and_budgeted(self, name):
        spec = PLANNED[name]
        assert spec.lazy_tau > 0 and spec.partial_dtype == "bf16"
        ok, why = supports_mla_decode_gfx942(spec)
        assert ok, why
        an = _analysis_spec(spec)
        assert an.resources.scratch_bytes == 0
        assert an.resources.vgpr_count <= 512
        assert an.resources.lds_bytes == spec.slots() * SLOT_BYTES <= LDS_PER_CU


# ---------------------------------------------------------------------------
# LDS layout from the kernel's own functions
# ---------------------------------------------------------------------------


def _predict(addrs, width=16):
    from rocke.analysis.lds import LdsAccess, predict_lds_conflicts

    acc = tuple(
        LdsAccess(access_id=i, lane=i, lds_byte_address=a, access_width_bytes=width)
        for i, a in enumerate(addrs)
    )
    return predict_lds_conflicts(
        target="gfx942", opcode="ds_read_b128", wave_size=64, accesses=acc
    )


class TestLdsLayout:
    """The K ``ds_read_b128`` (one 16 B granule of row ``lane % 16``) and the V ``ds_read_b128``
    (granule ``lane % 16 + 16 G`` of token row ``4 (lane // 16) + j``) are conflict free for the
    swizzle the DMA writes. The addresses come from the kernel module's ``nope_byte`` /
    ``rope_byte`` / ``swizzle``, so a change of the swizzle is checked here."""

    def test_swizzle_swaps_bits_one_and_two(self):
        """``sw(r) = r0 | r2 << 1 | r1 << 2`` of the low three bits (the emitter runs the same
        expression on IR values)."""
        for row in range(64):
            r = row & 7
            want = (r & 1) | (((r >> 2) & 1) << 1) | (((r >> 1) & 1) << 2)
            assert swizzle(row) == want

    def test_the_layout_is_a_permutation_of_each_row(self):
        for row in range(16):
            assert sorted(nope_byte(row, g) for g in range(64)) == [
                row * 1024 + 16 * g for g in range(64)
            ]
            assert sorted(rope_byte(row, g) for g in range(8)) == [
                row * 128 + 16 * g for g in range(8)
            ]

    def test_k_nope_reads(self):
        for pp in range(16):
            h = pp % 2
            addrs = [
                nope_byte(lane % 16, (pp // 2) * 8 + lane // 16 + 4 * h)
                for lane in range(64)
            ]
            assert _predict(addrs).conflict_groups == ()

    def test_k_rope_reads(self):
        for h in range(2):
            addrs = [rope_byte(lane % 16, lane // 16 + 4 * h) for lane in range(64)]
            assert _predict(addrs).conflict_groups == ()

    def test_v_reads(self):
        for grp in range(4):
            for j in range(4):
                addrs = [
                    nope_byte(4 * (lane // 16) + j, lane % 16 + 16 * grp)
                    for lane in range(64)
                ]
                assert _predict(addrs).conflict_groups == ()


# ---------------------------------------------------------------------------
# The direct-to-LDS copy wait protocol, replayed over the compiled instruction stream
# ---------------------------------------------------------------------------
#
# The tile loads go global -> LDS through ``buffer_load ... lds``, which the backend does not
# order against the ``ds_read`` of another slot: the waits are explicit (``s_waitcnt vmcnt``).
# This replays the vector-memory operations of the compiled prologue and loops in issue order,
# retires them in order the way ``vmcnt`` does (all but the ``n`` most recent when a wait is
# reached), and checks, with the operations the backend actually placed (query loads included):
#   1. at the prologue barrier (three slots) tile 0 retired;
#   2. at the top barrier of step ``u`` the tile the step reads retired (``u + 1`` in the
#      software-pipelined three-slot step, ``u`` in the two-slot step);
#   3. the epilogue, which reuses the ring for staging, starts behind a ``vmcnt(0)``.
# The prologue test above pins the ``vmcnt(18)`` itself; this one covers the loops.


def _dma(t: str) -> bool:
    return t.startswith("buffer_load") and "lds" in t.split()


def _events(stream: list, lo: int, hi: int) -> list:
    ev = []
    for addr, t, _ in stream:
        if not lo <= addr <= hi:
            continue
        op = t.split()[0]
        if _dma(t):
            ev.append(("dma", 0))
        elif op.startswith(("global_", "buffer_", "flat_")):
            ev.append(("other", 0))
        elif op == "s_waitcnt" and _isa.VMCNT.search(t):
            ev.append(("wait", int(_isa.VMCNT.search(t).group(1))))
        elif op == "s_barrier":
            ev.append(("barrier", 0))
    return ev


def _drop_branch_duplicates(events: list) -> list:
    """The three-slot prologue waits ``vmcnt(18)`` when the range has a second tile and ``vmcnt(0)``
    when it has not (two branches, one after the other in the listing): keep the first.
    """
    out = []
    for i, e in enumerate(events):
        if (
            e[0] == "wait"
            and e[1] == 0
            and i
            and events[i - 1][0] == "wait"
            and events[i - 1][1] > 0
        ):
            continue
        out.append(e)
    return out


def _step_chunks(events: list) -> tuple[list, list]:
    """``(prologue, chunks)`` of the kernel's events (from its first load on): a chunk is a loop
    step, the events from the wait that guards a barrier up to the next such wait, kept when
    the step issues one tile copy; the prologue is everything before the first step. (Loops
    are not found by address range: the backend lays blocks out so that a loop's range can
    swallow the epilogue.) Steps of the unrolled main loop and of the masked tail loop are all
    returned; each repeats itself in steady state."""
    barriers = [i for i, e in enumerate(events) if e[0] == "barrier"]
    starts = [i - 1 if i and events[i - 1][0] == "wait" else i for i in barriers]
    chunks = []
    for k, st in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(events)
        chunk = events[st:end]
        if sum(e[0] == "dma" for e in chunk) == DMA_PER_TILE:
            # cut behind the copy: what follows (the last step's tail runs into the epilogue)
            # is not part of the step's protocol, and ignoring it only makes the check stricter
            last = max(j for j, e in enumerate(chunk) if e[0] == "dma")
            chunks.append((st, chunk[: last + 1]))
    first = chunks[0][0] if chunks else len(events)
    return events[:first], [c for _, c in chunks]


def _replay(prologue, chunk, *, lead, repeats=12, mode=None) -> list:
    """Violations when ``chunk`` (one loop step) runs ``repeats`` times after ``prologue``.
    ``mode`` plants a bug in the step's top wait (the wait right before the barrier):
    ``"tile"`` one tile's copies more left in flight, ``"drop"`` no wait."""
    ops = retired = cur = step = 0
    groups, bad = [], []

    def run(events, in_loop):
        nonlocal ops, retired, cur, step
        for i, (kind, n) in enumerate(events):
            if kind == "dma":
                if cur == 0:
                    groups.append([])
                groups[-1].append(ops)
                ops += 1
                cur = (cur + 1) % DMA_PER_TILE
            elif kind == "other":
                ops += 1
            elif kind == "wait":
                top = i + 1 < len(events) and events[i + 1][0] == "barrier"
                if in_loop and top and mode == "tile":
                    n += DMA_PER_TILE
                elif in_loop and top and mode == "drop":
                    n = 63
                retired = max(retired, ops - n)
            elif kind == "barrier" and (in_loop or lead == 1):
                tile = step + lead if in_loop else 0
                done = tile < len(groups) and len(groups[tile]) == DMA_PER_TILE
                if not done or groups[tile][-1] >= retired:
                    bad.append(
                        f"barrier {step if in_loop else 'prologue'}: tile {tile} not retired"
                    )
                if in_loop:
                    step += 1

    run(prologue, False)
    for _ in range(repeats):
        run(chunk, True)
    return bad


class TestDmaWaitProtocol:
    NAMES = [
        "v_64_16_2",
        "v_64_16_3",
        "v_128_16_2",
        "v_128_32_2",
        "v_128_32_3",
        *sorted(PLANNED),
    ]

    @staticmethod
    def _spec_of(name):
        if name.startswith("v_"):
            _, H, hpw, slots = name.split("_")
            return _spec(int(H), int(hpw), int(slots))
        return PLANNED[name]

    def _parts(self, name):
        spec = self._spec_of(name)
        stream = _isa.parse_listing(_analysis_spec(spec).objdump_text)
        first = next(
            a
            for a, t, _ in stream
            if t.split()[0].startswith(("global_load", "buffer_load"))
        )
        events = _events(stream, first, 1 << 62)
        prologue, chunks = _step_chunks(events)
        assert chunks, "no loop step issues a tile copy"
        return spec, stream, _drop_branch_duplicates(prologue), chunks

    @pytest.mark.parametrize("name", NAMES)
    def test_waits_cover_what_the_loops_read(self, name):
        spec, _stream, prologue, chunks = self._parts(name)
        lead = 1 if spec.slots() == 3 else 0
        for chunk in chunks:
            assert _replay(prologue, chunk, lead=lead) == []

    @pytest.mark.parametrize("name", NAMES)
    @pytest.mark.parametrize("mode", ["tile", "drop"])
    def test_a_weaker_step_wait_is_caught(self, name, mode):
        """Planted bug: every step-top wait lets a tile's copies (or everything) stay in flight;
        the replay must flag it in the steady state (the prologue drains the ring before the
        first steps)."""
        spec, _stream, prologue, chunks = self._parts(name)
        lead = 1 if spec.slots() == 3 else 0
        assert all(_replay(prologue, c, lead=lead, mode=mode) for c in chunks)

    @pytest.mark.parametrize("name", NAMES)
    def test_the_epilogue_waits_for_every_copy_before_it_reuses_the_ring(self, name):
        _spec, stream, _prologue, _chunks = self._parts(name)
        texts = [t for _, t, _ in stream]
        last = max(i for i, t in enumerate(texts) if t == "s_barrier")
        wait = next(t for t in reversed(texts[:last]) if t.startswith("s_waitcnt"))
        assert "vmcnt(0)" in wait, wait
