# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""LDS budget-vs-allocation equality for the gfx942 dense prefill kernel.

``_lds_bytes`` (the budget consulted by ``supports_attention_dense``) and the
builder's ``smem_alloc`` calls are two INDEPENDENT re-derivations of the same
footprint. Nothing previously compared them: there was no gfx942 test that read the
emitted LDS pool size at all. That is a live drift vector, and the
:class:`Gfx942AttentionDenseSpec` promotion of ``lds_row_pad`` / ``v_row_pad`` to
sweepable knobs widens it -- ``v_row_pad`` in particular is read in exactly two
places, the budget in ``_lds_bytes`` and the ``V_lds`` allocation in the builder, and
if those two ever disagree the gate passes a config whose real allocation overflows
the 64 KB LDS. An over-budget kernel does not fail loudly: it reaches comgr and dies
with an opaque ``CODEGEN_BC_TO_RELOCATABLE`` abort, or (worse, when the model
UNDER-counts by less than the slack) compiles and stomps memory.

The assertion is therefore the strong form: for every legal spec in the cohort,
``_lds_bytes(spec)`` must EQUAL the ``addrspace(3) global [N x i8]`` pool actually
emitted -- not merely "the two sites read the same field".

``_lds_pool_bytes`` is PORTED from the gfx950 ``test_attention_dense_d64_lds.py``
rather than imported: that file is a gfx950 test with an 18-case x 3-flavor golden
behind it and is not ours to touch, and a cross-test import would couple the two
arches' suites. The regex is four lines; the duplication is cheaper than the coupling.

Pure text lowering -- no GPU and no comgr required. Like its sibling this file lives
under ``library/tests/``, which ``platform/tests/run_all.py`` does not collect; run it
with the library lane:

    cd rocke/library
    PYTHONPATH=../platform/python:. python -m pytest \\
        tests/test_attention_dense_gfx942_lds.py
"""

import dataclasses
import itertools
import operator
import re
import tempfile
from pathlib import Path

import pytest
from rocke.core.ir import I32, I64

from kernels.common.attention_arch import attention_lds_capacity_bytes
from kernels.gfx942 import attention_dense as _dense
from kernels.gfx942.attention_dense import (
    Gfx942AttentionDenseSpec,
    build_attention_dense,
    supports_attention_dense,
    _DEFAULT_LDS_ROW_PAD,
    _QKLA_O_STAGE_WAVE,
    _QKLA_Q_STAGE_WAVE,
    _check_qkla_staging,
    _k_row_bytes,
    _k_slot_bytes,
    _kswz_key,
    _lds_bytes,
    _lds_row_stride,
    _qkla_k_read_bases,
    _qkla_k_read_elem,
    _qkla_vt_read_base,
    _qkla_vt_read_elem,
    _qkla_vt_read_pack,
    _qkla_vt_store_base,
    _qkla_vt_store_elem,
    _vswz_key,
)

from ._dense_ir_integer_walk import walk_ops

_POOL_RE = re.compile(r"addrspace\(3\)\s+global\s+\[(\d+) x i8\]")
_CAPACITY = attention_lds_capacity_bytes("gfx942")


def _spec(**kw) -> Gfx942AttentionDenseSpec:
    base = dict(
        batch=1,
        seqlen_q=2048,
        seqlen_kv=2048,
        num_query_heads=16,
        num_kv_heads=4,
        head_size=128,
        causal=True,
        dtype="fp16",
        block_n=64,
    )
    base.update(kw)
    return Gfx942AttentionDenseSpec(**base)


@pytest.mark.parametrize("head", [0, 129, 256])
def test_lds_probe_rejects_undefined_head_size(head):
    spec = _spec()
    object.__setattr__(
        spec, "head_size", head
    )  # direct budget probe, not __post_init__
    with pytest.raises(ValueError, match=f"head_size={head} is outside"):
        _lds_bytes(spec)


def _lower(spec) -> str:
    from rocke.core.lower_llvm import (
        _lower_kernel_to_llvm_python,
        _resolve_llvm_flavor,
    )

    return _lower_kernel_to_llvm_python(
        build_attention_dense(spec, arch="gfx942"),
        arch="gfx942",
        llvm_flavor=_resolve_llvm_flavor(),
    )


def _lds_pool_bytes(spec) -> int:
    """Size of the unified ``addrspace(3)`` smem pool this spec emits.

    Ported from the gfx950 ``test_attention_dense_d64_lds.py`` helper. Asserts there
    is EXACTLY one pool global: the whole point of comparing against ``_lds_bytes`` is
    that the model accounts for the entire footprint, and a second allocation the
    model knows nothing about would otherwise be silently ignored by a ``search``.
    """
    pools = _POOL_RE.findall(_lower(spec))
    assert len(pools) == 1, (
        f"expected exactly one addrspace(3) smem pool in the lowered IR, found "
        f"{len(pools)}: {pools} -- _lds_bytes models a single unified pool"
    )
    return int(pools[0])


# --------------------------------------------------------------------------- #
# the cohort
# --------------------------------------------------------------------------- #
# Tuning variants -- now plain field overrides on the spec itself. Every knob that
# can move the LDS footprint appears at its default AND at a non-default value, plus
# both cfvst states (cfvst switches V between the transposed [dim, token+v_row_pad]
# layout and the natural [token, dim] one, i.e. it selects WHICH of the two pads is
# live) and a block_m variant (the footprint is block_m-invariant; that invariance is
# itself worth pinning, since a builder that started sizing LDS from block_m would
# silently escape the budget check).
# The qk_lookahead scope on the _spec() base: BF16 D128 persistent KDB + VPF + diag
# split, K row pad 0, on the xcd_local decode (NP 304, Hq 32, Hkv 8).
_QKLA = dict(
    use_cfvst=True,
    persistent=True,
    num_persistent=304,
    persist_decode="xcd_local",
    num_query_heads=32,
    num_kv_heads=8,
    block_m=256,
    lds_num_buffers=2,
    v_reg_prefetch=True,
    causal_diag_split=True,
    lds_row_pad=0,
    qk_lookahead=True,
)

_TUNING_VARIANTS = (
    dict(),
    dict(lds_row_pad=0),
    dict(lds_row_pad=16),
    dict(v_row_pad=0),
    dict(v_row_pad=32),
    dict(lds_row_pad=0, v_row_pad=0),
    dict(lds_row_pad=16, v_row_pad=16),
    dict(use_cfvst=False),
    dict(use_cfvst=True),
    # KDB/VPF are legal only on persistent BF16 D128 CFVST at BN64.
    # Keep these within the filtered cohort and ensure anti-vacuity catches drift.
    dict(use_cfvst=True, persistent=True, lds_num_buffers=2),
    dict(use_cfvst=True, persistent=True, v_reg_prefetch=True),
    dict(use_cfvst=True, persistent=True, lds_num_buffers=2, v_reg_prefetch=True),
    # qk_lookahead (two K and two V^T slots), in its scope on the xcd_local decode.
    dict(_QKLA),
    dict(use_cfvst=False, v_row_pad=32),
    dict(block_m=128),
)


def _cohort():
    """Legal specs across D64/D128 x bf16/fp16 x block_n x tuning override.

    Filtered through ``supports_attention_dense`` at COLLECTION time so the suite has
    no skipped cases: an out-of-scope combination (cfvst forced on at D64, an
    over-budget pad) simply is not a case. The ``spec.lds_k_group_pad`` axis is in
    here too -- it is the D64 K pad, the mutually-exclusive sibling of ``lds_row_pad``,
    and it feeds the same ``_lds_bytes`` branch.
    """
    cases = []
    for d, dtype, block_n, kpad in itertools.product(
        (64, 128), ("bf16", "fp16"), (32, 64, 128), (0, 8)
    ):
        if kpad and d != 64:
            continue  # inert at D128; keeps the cohort from tripling for nothing
        for kw in _TUNING_VARIANTS:
            spec = _spec(
                head_size=d,
                dtype=dtype,
                block_n=block_n,
                lds_k_group_pad=kpad,
                **kw,
            )
            ok, _ = supports_attention_dense(spec, arch="gfx942")
            if not ok:
                continue
            ident = f"d{d}-{dtype}-bn{block_n}-kpad{kpad}-" + (
                "default" if not kw else "-".join(f"{k}{v}" for k, v in kw.items())
            )
            cases.append(pytest.param(spec, id=ident))
    return cases


_COHORT = _cohort()


@pytest.mark.parametrize("spec", _COHORT)
def test_lds_budget_equals_the_emitted_allocation(spec):
    """``_lds_bytes`` must equal the pool the builder actually allocates, and fit.

    The equality is the drift guard: the budget and the allocation are separate
    re-derivations and the gate in ``supports_attention_dense`` trusts the budget, so
    an under-count admits a config whose real allocation overflows LDS.

    The capacity check that follows closes the loop -- gate reads the model, model
    equals the allocation, allocation is within capacity -- so that supports()
    accepting really does imply the emitted kernel fits. Both live in one case (one
    lowering serves both) with distinct messages, so the two failure modes stay
    distinguishable.
    """
    expected = _lds_bytes(spec)
    actual = _lds_pool_bytes(spec)
    assert actual == expected, (
        f"LDS budget/allocation drift: _lds_bytes says {expected} B, the emitted "
        f"addrspace(3) pool is {actual} B (delta {actual - expected}). The budget is "
        f"what supports_attention_dense gates on, so an under-count admits a config "
        f"that overflows LDS at compile time"
    )
    assert actual <= _CAPACITY, (
        f"supports_attention_dense accepted a config whose emitted LDS pool is "
        f"{actual} B, past the gfx942 capacity of {_CAPACITY} B"
    )


def test_cohort_is_not_vacuous():
    """Anti-vacuity for the two tests above.

    Both are trivially true over an empty or degenerate cohort, so pin that the cohort
    really spans the axes it claims: both head sizes, both dtypes, several block_n,
    both cfvst states, non-default values of BOTH pads, and enough distinct footprints
    that the equality is not being satisfied by one constant.
    """
    assert len(_COHORT) >= 60, f"cohort collapsed to {len(_COHORT)} cases"
    specs = [p.values[0] for p in _COHORT]
    assert {s.head_size for s in specs} == {64, 128}
    assert {s.dtype for s in specs} == {"bf16", "fp16"}
    assert {s.block_n for s in specs} >= {32, 64, 128}
    assert {s.resolved_use_cfvst() for s in specs} == {False, True}
    assert {s.persistent for s in specs} == {False, True}
    assert any(
        s.dtype == "bf16"
        and s.head_size == 128
        and s.resolved_use_cfvst()
        and s.lds_num_buffers == 2
        and s.persistent
        and s.block_n == 64
        for s in specs
    ), "cohort must exercise the BF16 D128 CFVST KDB allocation"
    assert any(
        sp.dtype == "bf16"
        and sp.head_size == 128
        and sp.resolved_use_cfvst()
        and sp.lds_num_buffers == 1
        and sp.v_reg_prefetch
        and sp.persistent
        and sp.block_n == 64
        for sp in specs
    ), "cohort must exercise V register prefetch without K double buffering"
    assert any(
        sp.dtype == "bf16"
        and sp.head_size == 128
        and sp.resolved_use_cfvst()
        and sp.lds_num_buffers == 2
        and sp.v_reg_prefetch
        and sp.persistent
        and sp.block_n == 64
        for sp in specs
    ), "cohort must exercise the combined KDB + VPF pipeline"
    assert any(
        sp.qk_lookahead and sp.dtype == "bf16" and sp.head_size == 128 for sp in specs
    ), "cohort must exercise the qk_lookahead two-V^T-slot allocation"
    assert {s.lds_row_pad for s in specs} > {_DEFAULT_LDS_ROW_PAD}
    # v_row_pad is tri-state: None ("ask the policy") is its shipped default.
    assert {s.v_row_pad for s in specs} > {None}
    sizes = {_lds_bytes(s) for s in specs}
    assert len(sizes) >= 10, f"cohort produces only {len(sizes)} distinct footprints"


# --------------------------------------------------------------------------- #
# the specific drift vector: v_row_pad is read in TWO places
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pad", [0, 4, 16, 32])
def test_v_row_pad_moves_budget_and_allocation_by_the_same_amount(pad):
    """``v_row_pad`` is read at exactly two sites -- the ``_lds_bytes`` budget and the
    ``V_lds`` allocation in the builder -- and this pins that they move TOGETHER.

    Delta form rather than absolute, so it stays honest if the rest of the footprint
    changes: on the cfvst path V is ``[D, block_n + v_row_pad]``, so a pad delta of
    ``dp`` must move both numbers by exactly ``D * dp * 2`` bytes and nothing else.
    """
    # The cfvst path: v_row_pad is live. Hold the swizzle off so the pad varies
    # independently: an explicit non-pow2 pad with the swizzle on is rejected (the mask
    # would address out of bounds) -- exactly the pad/swizzle decoupling
    # use_v_swizzle exists for.
    base = _spec(head_size=128, dtype="fp16", v_row_pad=0, use_v_swizzle=False)
    alt = dataclasses.replace(base, v_row_pad=pad)
    assert base.resolved_use_cfvst(), "premise: this config takes the cfvst path"
    expect = base.head_size * pad * 2
    assert _lds_bytes(alt) - _lds_bytes(base) == expect
    assert _lds_pool_bytes(alt) - _lds_pool_bytes(base) == expect


@pytest.mark.parametrize("pad", [0, 16, 32])
def test_v_row_pad_is_inert_on_the_naive_v_path(pad):
    """Counterpart: with cfvst off, V keeps the natural [token, dim] async-DMA layout
    and ``v_row_pad`` must not reach the allocation at all. Without this the pair of
    tests could both pass on a builder that applied the pad unconditionally while the
    budget did the same -- consistent, but wrong for the D64 layout the DMA needs."""
    # naive V (cfvst is policy-off at D64)
    base = _spec(head_size=64, dtype="bf16", v_row_pad=0)
    alt = dataclasses.replace(base, v_row_pad=pad)
    assert not base.resolved_use_cfvst(), "premise: this config is naive-V"
    assert _lds_pool_bytes(alt) == _lds_pool_bytes(base)
    assert _lds_bytes(alt) == _lds_bytes(base)


@pytest.mark.parametrize("pad", [0, 16, 32])
def test_lds_row_pad_is_inert_on_the_packed_d64_path(pad):
    """``lds_row_pad`` is the per-ROW K pad and only D128 (one row per DMA
    instruction) can carry it; D64 packs two rows per instruction and needs a
    contiguous stride, so it pads between row-GROUPS via ``spec.lds_k_group_pad``
    instead. The two are mutually exclusive and merely happen to share the value 8 --
    which is exactly the kind of coincidence a sweep breaks. Pinned on the ALLOCATION,
    not just the model."""
    base = _lds_pool_bytes(_spec(head_size=64, dtype="fp16", lds_row_pad=0))
    alt = _spec(head_size=64, dtype="fp16", lds_row_pad=pad)
    assert _lds_pool_bytes(alt) == base
    assert _lds_bytes(alt) == base


@pytest.mark.parametrize("pad", [0, 8, 16])
def test_k_group_pad_grows_the_allocation_by_one_pad_per_row_group(pad):
    """The D64 K row-group pad reaches the real allocation, one pad per DMA group.

    Mirrors the gfx950 sibling's assertion (``NBUF * (block_n // 2) * pad * 2``) for
    the gfx942 single-buffer body: NBUF=1 here, so the growth over the unpadded layout
    is ``(block_n // rows_per_instr) * pad * 2`` bytes on the K tile only -- V is
    untouched. Asserted against the emitted pool so a builder that computed the group
    stride differently from ``_k_group_stride`` would be caught.
    """
    from kernels.gfx942.attention_dense import _rows_per_instr

    block_n = 64
    base = _lds_pool_bytes(
        _spec(head_size=64, dtype="bf16", block_n=block_n, lds_k_group_pad=0)
    )
    grown = _lds_pool_bytes(
        _spec(head_size=64, dtype="bf16", block_n=block_n, lds_k_group_pad=pad)
    )
    expect = (block_n // _rows_per_instr(64)) * pad * 2
    assert grown - base == expect, (
        f"D64 block_n={block_n} lds_k_group_pad={pad}: LDS grew {grown - base} B, "
        f"expected {expect} (one pad per K row-group, V untouched)"
    )


def test_capacity_boundary_allocation_is_exactly_capacity():
    """The gate is ``> capacity``, so a config landing on EXACTLY 65536 B is accepted.

    bn128 / D128 / bf16 at ``lds_row_pad=0`` is that config: K and V are each
    128*128*2 = 32768 B. Its emitted pool must be exactly the capacity -- if the
    allocation were even one byte larger than the model, this is the case where the
    gate's boundary would admit an overflow. The complementary supports()-side
    assertion lives in ``test_attention_dense_gfx942.py``.
    """
    spec = _spec(block_n=128, head_size=128, dtype="bf16", lds_row_pad=0)
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    assert _lds_bytes(spec) == _CAPACITY
    assert _lds_pool_bytes(spec) == _CAPACITY


def test_bf16_d128_kdb_and_vpf_have_independent_lds_footprints():
    """KDB allocates one additional K slot; VPF adds no LDS slot.
    V LDS remains single-buffered for every mode.
    """
    cfvst = _spec(
        dtype="bf16",
        head_size=128,
        block_n=64,
        lds_row_pad=8,
        use_cfvst=True,
        persistent=True,
        num_persistent=304,
        lds_num_buffers=1,
        v_reg_prefetch=False,
    )
    kdb = dataclasses.replace(cfvst, lds_num_buffers=2)
    vpf = dataclasses.replace(cfvst, v_reg_prefetch=True)
    both = dataclasses.replace(kdb, v_reg_prefetch=True)
    for spec in (cfvst, kdb, vpf, both):
        ok, why = supports_attention_dense(spec, arch="gfx942")
        assert ok, why
    assert _lds_bytes(cfvst) == _lds_pool_bytes(cfvst) == 33792
    assert _lds_bytes(kdb) == _lds_pool_bytes(kdb) == 51200
    assert _lds_bytes(vpf) == _lds_pool_bytes(vpf) == 33792
    assert _lds_bytes(both) == _lds_pool_bytes(both) == 51200
    extra_k_slot = 64 * (128 + 8) * 2
    assert _lds_pool_bytes(kdb) - _lds_pool_bytes(cfvst) == extra_k_slot
    assert _lds_pool_bytes(both) - _lds_pool_bytes(vpf) == extra_k_slot
    assert _lds_pool_bytes(vpf) == _lds_pool_bytes(cfvst)
    assert _lds_pool_bytes(both) == _lds_pool_bytes(kdb)


def _compiled_lds_bytes(kernel) -> int:
    """``group_segment_fixed_size`` of ``kernel`` compiled for gfx942. A host without
    comgr for gfx942 or the HSACO tools skips, and fails instead under
    ``ROCKE_REQUIRE_COMPILER_TOOLS=1`` (the compiler-tools CTest entry); a compile
    error is the kernel's and fails. Same reader as
    ``test_attention_tiled_3d_reduce_lds._compiled_lds_bytes``, ported rather than
    imported for the reason the module docstring gives for ``_lds_pool_bytes``."""
    from rocke.analysis.isa import analyze_hsaco
    from rocke.tests.comgr import compile_kernel_or_skip
    from rocke.tests.compiler_tools import require_hsaco_tools, require_tools_or_skip

    require_hsaco_tools()
    art = compile_kernel_or_skip(kernel, arch="gfx942")
    with tempfile.NamedTemporaryFile(suffix=".hsaco") as fh:
        fh.write(bytes(art.hsaco))
        fh.flush()
        try:
            lds = analyze_hsaco(Path(fh.name)).resources.lds_bytes
        except (FileNotFoundError, RuntimeError) as e:  # pragma: no cover
            require_tools_or_skip(f"HSACO introspection tool unavailable: {e}")
    assert lds is not None, "no group_segment_fixed_size in the HSACO metadata"
    return lds


def test_qk_lookahead_lds_budget_is_what_comgr_allocates():
    """The qk_lookahead code object allocates exactly ``_lds_bytes`` (64 KiB): the
    Q transpose (V^T slot 1) and the O store (K slots) reuse the K and V^T slots,
    so codegen adds no LDS beyond the budget the gate checks."""
    spec = _spec(dtype="bf16", head_size=128, block_n=64, **_QKLA)
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    lds = _compiled_lds_bytes(build_attention_dense(spec, arch="gfx942"))
    assert lds == _lds_bytes(spec) == _CAPACITY == 64 * 1024


def test_qk_lookahead_adds_one_v_slot_over_kdb_vpf():
    """qk_lookahead keeps KDB's two K slots and adds a second V^T slot: exactly one
    V^T slot over the same KDB + VPF spec without it, filling the 64 KiB LDS."""
    qkla = _spec(dtype="bf16", head_size=128, block_n=64, **_QKLA)
    kdbvpf = dataclasses.replace(
        qkla, qk_lookahead=False, persist_decode="bt_hkv_minor"
    )
    for spec in (qkla, kdbvpf):
        ok, why = supports_attention_dense(spec, arch="gfx942")
        assert ok, why
    k_slot = 64 * (128 + 0) * 2  # block_n rows of D + lds_row_pad 0, bf16
    v_slot = 128 * (64 + qkla.resolved_v_row_pad()) * 2  # D rows of block_n + pad
    assert _lds_bytes(kdbvpf) == _lds_pool_bytes(kdbvpf) == 2 * k_slot + v_slot
    assert _lds_bytes(qkla) == _lds_pool_bytes(qkla) == 2 * k_slot + 2 * v_slot
    assert _lds_bytes(qkla) == 64 * 1024


# --------------------------------------------------------------------------- #
# qk_lookahead LDS layout: the builder's own address helpers, on Python ints
# --------------------------------------------------------------------------- #
class _Ints:
    """The integer builder ops the qk_lookahead LDS helpers emit, on Python ints
    (every operand here is non-negative and far below 2**31)."""

    const_i32 = staticmethod(int)
    add = staticmethod(operator.add)
    mul = staticmethod(operator.mul)
    xor = staticmethod(operator.xor)
    shl = staticmethod(operator.lshift)
    lshr = staticmethod(operator.rshift)
    land = staticmethod(operator.and_)


_I = _Ints()


def _qkla_geometry():
    """The shipped qk_lookahead spec and the LDS geometry the builder reads from it."""
    spec = _spec(dtype="bf16", head_size=128, block_n=64, **_QKLA)
    ok, why = supports_attention_dense(spec, arch="gfx942")
    assert ok, why
    v_ldrow = spec.block_n + spec.resolved_v_row_pad()
    return spec, dict(
        waves=spec.block_m // 32,
        D=spec.head_size,
        BN=spec.block_n,
        LDROW=_lds_row_stride(spec),
        V_LDROW=v_ldrow,
        K_BUFS=spec.lds_num_buffers,
        MASK=v_ldrow // 4 - 1,
    )


def test_qk_lookahead_k_reads_hit_what_the_k_dma_wrote():
    """The K DMA writer and the qk_lookahead K reader, both from the builder's
    helpers: each row's swizzle is a bijection on its D columns, and every 16 B
    read returns the K row and the dims the paired b128 Q layout pairs it with
    (row ``nsub * 32 + lane_m``, dims ``16t + 8 * lane_h .. +7``), in either slot.

    Writer: a one-dword DMA lands lane ``l``'s 4 bytes at the row base plus ``4l``
    (the hardware's LDS-DMA placement), and the lane fetched logical column
    ``2l ^ _kswz_key(row)`` (``_async_load_rows``)."""
    _, g = _qkla_geometry()
    written = {}  # LDS element -> (slot, row, dim)
    for kbuf, row in itertools.product(range(g["K_BUFS"]), range(g["BN"])):
        row_byte = _k_slot_bytes(_I, kbuf, g["BN"], g["LDROW"]) + _k_row_bytes(
            _I, row, g["LDROW"]
        )
        dims = []
        for lane in range(64):
            dim = (2 * lane) ^ _kswz_key(_I, row)
            for i in range(2):
                written[(row_byte + 4 * lane) // 2 + i] = (kbuf, row, dim + i)
                dims.append(dim + i)
        assert sorted(dims) == list(range(g["D"])), (kbuf, row)
    slot_elems = g["BN"] * g["LDROW"]
    assert sorted(written) == list(range(g["K_BUFS"] * slot_elems))
    reads = 0
    for kbuf, lane_m, lane_h in itertools.product(
        range(g["K_BUFS"]), range(32), range(2)
    ):
        bases = _qkla_k_read_bases(_I, kbuf, lane_m, lane_h, g["BN"], g["LDROW"])
        for t, nsub in itertools.product(range(g["D"] // 16), range(g["BN"] // 32)):
            e = _qkla_k_read_elem(_I, bases, t, nsub, g["LDROW"])
            assert e % 8 == 0, "a ds_read_b128 needs a 16 B aligned address"
            want = [
                (kbuf, nsub * 32 + lane_m, 16 * t + 8 * lane_h + i) for i in range(8)
            ]
            assert [written[e + i] for i in range(8)] == want, (kbuf, lane_m, t, nsub)
            reads += 1
    assert reads == g["K_BUFS"] * 64 * (g["D"] // 16) * (g["BN"] // 32)


def test_qk_lookahead_v_reads_hit_what_both_v_stores_wrote():
    """The two V^T writers and the PV reader, from the builder's helpers. V(0) is
    stored by ``_cfvst_store_v`` at index ``[slot, dim, token ^ (key(dim) << 2)]``
    and V(j+1) by ``v_store_steps`` at the flat element the qk_lookahead store
    helpers build: both must give the same element for every (slot, dim, token),
    one per element of the slot. Every PV read then returns V^T row
    ``dt * 32 + lane_m``, tokens ``kk * 8 + 4 * lane_h .. +3``.

    Writer coverage: wave ``w``, lane ``l``, item ``it`` hold dims ``2l, 2l+1`` at
    tokens ``2w + it * 2 * waves`` and the next one (``publish_prefetched_v``)."""
    _, g = _qkla_geometry()
    D, BN, V_LDROW, waves, mask = g["D"], g["BN"], g["V_LDROW"], g["waves"], g["MASK"]
    written = {}  # LDS element -> (slot, dim, token)
    for slot, wave, lane, r in itertools.product(
        range(2), range(waves), range(64), range(2)
    ):
        dim, w2 = 2 * lane + r, 2 * wave
        base = _qkla_vt_store_base(_I, slot, dim, w2, D, V_LDROW, mask)
        sw = _vswz_key(_I, dim, mask, True) << 2
        for it in range(BN // (2 * waves)):
            c = it * 2 * waves
            e = _qkla_vt_store_elem(_I, base, c)
            for i in range(2):
                token = w2 + c + i
                assert e + i == (slot * D + dim) * V_LDROW + (token ^ sw), (dim, token)
                written[e + i] = (slot, dim, token)
    assert sorted(written) == list(range(2 * D * V_LDROW))
    for slot, lane_m, lane_h in itertools.product(range(2), range(32), range(2)):
        rb = _qkla_vt_read_base(_I, slot, lane_m, 4 * lane_h, D, V_LDROW, mask)
        for kk, dt in itertools.product(range(BN // 8), range(D // 32)):
            e = _qkla_vt_read_elem(_I, _qkla_vt_read_pack(_I, rb, kk), dt, V_LDROW)
            want = [(slot, dt * 32 + lane_m, kk * 8 + 4 * lane_h + i) for i in range(4)]
            assert [written[e + i] for i in range(4)] == want, (slot, lane_m, kk, dt)


def test_qk_lookahead_staging_fits_the_slots_it_reuses():
    """Q staging (per wave, in V^T slot 1) and O staging (per wave, in the K slots)
    fill their slots exactly at the shipped geometry, and the builder's check
    refuses a geometry where they would overflow: more waves, or one K slot."""
    spec, g = _qkla_geometry()
    args = (g["waves"], g["D"], g["BN"], g["LDROW"], g["V_LDROW"], g["K_BUFS"])
    _check_qkla_staging(*args)
    assert g["waves"] * _QKLA_Q_STAGE_WAVE == g["D"] * g["V_LDROW"]
    assert g["waves"] * _QKLA_O_STAGE_WAVE == g["K_BUFS"] * g["BN"] * g["LDROW"]
    with pytest.raises(ValueError, match="Q staging"):
        _check_qkla_staging(2 * g["waves"], *args[1:])
    with pytest.raises(ValueError, match="O staging"):
        _check_qkla_staging(*args[:5], 1)


def test_qk_lookahead_builder_runs_the_staging_check(monkeypatch):
    """The builder calls the staging check on the spec's own geometry: with the gate
    bypassed, block_m 512 (16 waves) is refused there instead of emitting stores
    past V^T slot 1."""
    spec, _ = _qkla_geometry()
    monkeypatch.setattr(_dense, "supports_attention_dense", lambda s, arch: (True, ""))
    with pytest.raises(ValueError, match="Q staging needs 16384 elements"):
        build_attention_dense(dataclasses.replace(spec, block_m=512), arch="gfx942")


def test_qk_lookahead_k_lds_byte_offsets_widen_an_i32_product():
    """The K LDS byte offsets of the qk_lookahead DMA (row and slot terms) are i32
    products zero-extended to i64 once, and the largest stays inside the 64 KiB
    LDS, so the i32 multiply cannot wrap before the widening."""
    spec, g = _qkla_geometry()
    row_bytes, slot_bytes = 2 * g["LDROW"], 2 * g["BN"] * g["LDROW"]
    seen = {row_bytes: 0, slot_bytes: 0}
    kernel = build_attention_dense(spec, arch="gfx942")
    for op in walk_ops(kernel.body):
        if op.name != "arith.zext":
            continue
        src = op.operands[0]
        if src.op is None or src.op.name != "arith.mul":
            continue
        consts = [
            o.op.attrs["value"]
            for o in src.op.operands
            if o.op is not None and o.op.name == "arith.constant"
        ]
        for c in consts:
            if c in seen:
                assert src.type == I32 and op.results[0].type == I64, op
                seen[c] += 1
    assert all(seen.values()), seen
    largest = (g["K_BUFS"] - 1) * slot_bytes + (g["BN"] - 1) * row_bytes + row_bytes
    assert largest <= _CAPACITY < 2**31
