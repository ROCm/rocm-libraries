# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Every LDS alignment claim in the emitted LLVM IR must be true.

All smem allocations of a kernel live in one 16-byte aligned pool global, each
at a byte offset chosen by the pool layout. An access through a segment emits
``align N``; LLVM treats a false alignment claim as undefined behaviour. These
tests build kernels that mix element types and vector widths with several
buffers live at once (so segments sit at non-zero offsets), lower them, and
walk the IR: for every addrspace(3) load or store, ``N`` must divide the
access's byte offset from the pool base, and the pool must be at least
``N``-aligned. Each check runs per engine: on the Python engine everywhere,
and on the C++ engine where its binding is built, whose IR must also be
byte-identical to the Python engine's and whose refusals must be the same.
A vector store also claims a width: the value it stores must have that many
lanes, and the builder and the verifier refuse one that does not. The f32
epilogue store emits an f32 access, so it refuses a value that does not hold
f32 with a TypeError; ``smem_store_f16`` records an f16 store, so it refuses a
value that does not hold f16 the same way. Both refuse a value with no type
first. A one-lane vector stored with ``n=1`` is one element in the LLVM IR and
in the HIP source, which hipcc compiles.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable

import pytest
from rocke.core.ir import (
    BF16,
    F16,
    F32,
    F64,
    FP8E4M3,
    I32,
    I64,
    IRBuilder,
    KernelDef,
    PtrType,
    Value,
)
from rocke.core.ir_serialize import parse
from rocke.core.lower_llvm import LLVM_FLAVOR_LLVM20
from rocke.core.verify import verify
from rocke.tests.engines import (
    BACKEND_LANES,
    ENGINES,
    assert_backend_lane_rejects,
    assert_engine_rejects,
    assert_refused_everywhere,
    lower_hip_with_engine,
    lower_with_engine,
)
from rocke.tests.lanes import BUILD_VARIANT, skip_until

_ARCH = "gfx942"

_POOL_RE = re.compile(
    r"^(@smem_pool\.\S+) = internal unnamed_addr addrspace\(3\) global "
    r"\[\d+ x i8\] poison, align (\d+)$"
)
_SEG_RE = re.compile(
    r"^\s*(%\S+) = getelementptr inbounds i8, ptr addrspace\(3\) (@\S+), i32 (\d+)$"
)
_GEP_RE = re.compile(
    r"^\s*(%\S+) = getelementptr inbounds (.+?), ptr addrspace\(3\) (\S+), (.*)$"
)
_ACCESS_RE = re.compile(r"ptr addrspace\(3\) (%\S+|@\S+), align (\d+)")

_SCALAR_BYTES = {"i8": 1, "half": 2, "bfloat": 2, "float": 4, "i32": 4, "double": 8}


def _array_type(ty: str) -> tuple[list[int], int]:
    """``[4 x [8 x half]]`` -> ([4, 8], 2): dimensions and element bytes."""
    dims = [int(d) for d in re.findall(r"\[(\d+) x ", ty)]
    elem = ty.replace("[", " ").replace("]", " ").split()[-1]
    return dims, _SCALAR_BYTES[elem]


def _gep_offset(ty: str, indices: str) -> int:
    """Byte offset of a typed GEP whose indices are all constants."""
    idx = [int(i) for i in re.findall(r"i32 (-?\d+)", indices)]
    assert len(idx) == indices.count("i32"), f"non-constant GEP index: {indices}"
    dims, elem_bytes = _array_type(ty)
    strides = []
    stride = elem_bytes
    for d in reversed(dims):
        strides.append(stride)
        stride *= d
    strides.append(stride)  # the leading index steps over the whole array
    strides.reverse()
    return sum(i * s for i, s in zip(idx, strides))


def _alignment_violations(ll: str) -> list[str]:
    """Each addrspace(3) access whose ``align N`` its address does not honour."""
    pool_align = 0
    offset: dict[str, int] = {}  # pointer name -> byte offset from the pool
    bad: list[str] = []
    for line in ll.splitlines():
        m = _POOL_RE.match(line)
        if m:
            offset[m.group(1)] = 0
            pool_align = int(m.group(2))
            continue
        m = _SEG_RE.match(line)
        if m:
            offset[m.group(1)] = offset[m.group(2)] + int(m.group(3))
            continue
        m = _GEP_RE.match(line)
        if m:
            name, ty, base, indices = m.groups()
            offset[name] = offset[base] + _gep_offset(ty, indices)
            continue
        m = _ACCESS_RE.search(line)
        if m:
            ptr, align = m.group(1), int(m.group(2))
            if offset[ptr] % align or pool_align % align:
                bad.append(
                    f"{line.strip()}  (byte offset {offset[ptr]}, pool align "
                    f"{pool_align})"
                )
    return bad


def _f16_then_f32x4():
    """A one-element f16 buffer, then an f32 buffer written as <4 x float>.

    The f16 store happens before and after the vector traffic, so both
    buffers are live together and the f32 one cannot share offset 0.
    """
    b = IRBuilder("lds_align_f16_f32x4")
    out = b.param("out", PtrType(F32, "global"))
    zero = b.const_i32(0)
    half_buf = b.smem_alloc(F16, [1], name_hint="h")
    float_buf = b.smem_alloc(F32, [8], name_hint="f")
    h = b.trunc_f32_to_f16(b.const_f32(1.0))
    b.smem_store_f16(half_buf, [zero], h)
    v = b.global_load_vN(out, zero, F32, 4, align=16)
    b.smem_store_vN(float_buf, [b.const_i32(4)], v, 4)
    w = b.smem_load_vN(float_buf, zero, dtype=F32, n=4)
    b.global_store_vN(out, zero, w, 4)
    b.smem_store_f16(half_buf, [zero], h)
    b.ret()
    return b.kernel


def _f16_then_f64x2():
    """A one-element f16 buffer, then an f64 buffer written as <2 x double>."""
    b = IRBuilder("lds_align_f16_f64x2")
    out = b.param("out", PtrType(F64, "global"))
    zero = b.const_i32(0)
    half_buf = b.smem_alloc(F16, [1], name_hint="h")
    double_buf = b.smem_alloc(F64, [4], name_hint="d")
    h = b.trunc_f32_to_f16(b.const_f32(1.0))
    b.smem_store_f16(half_buf, [zero], h)
    v = b.global_load_vN(out, zero, F64, 2, align=16)
    b.smem_store_vN(double_buf, [b.const_i32(2)], v, 2)
    w = b.smem_load_vN(double_buf, zero, dtype=F64, n=2)
    b.global_store_vN(out, zero, w, 2)
    b.smem_store_f16(half_buf, [zero], h)
    b.ret()
    return b.kernel


def _several_live_buffers():
    """Odd-sized f16 / f32 / fp8 buffers, all live, each read with a vector.

    Covers 8-wide f16, the f32 epilogue ops, and 8-wide fp8 loads, with
    buffer sizes that are not multiples of 16 bytes so the element rule
    alone would leave later segments under-aligned.
    """
    b = IRBuilder("lds_align_several_live")
    out = b.param("out", PtrType(F32, "global"))
    zero = b.const_i32(0)
    small = b.smem_alloc(F16, [3], name_hint="s")
    halves = b.smem_alloc(F16, [2, 8], name_hint="hv")
    floats = b.smem_alloc(F32, [5, 4], name_hint="fv")
    bytes_ = b.smem_alloc(FP8E4M3, [24], name_hint="bv")
    h = b.trunc_f32_to_f16(b.const_f32(1.0))
    b.smem_store_f16(small, [b.const_i32(2)], h)
    hv = b.smem_load_vN(halves, zero, zero, dtype=F16, n=8)
    b.smem_store_vN(halves, [b.const_i32(1), zero], hv, 8)
    fv = b.smem_load_vN_f32(floats, b.const_i32(1), zero, n=4)
    b.smem_store_vN_f32(floats, [b.const_i32(3), zero], fv, 4)
    bv = b.smem_load_vN(bytes_, b.const_i32(8), dtype=FP8E4M3, n=8)
    b.smem_store_vN(bytes_, [b.const_i32(16)], bv, 8)
    b.global_store_vN(out, zero, fv, 4)
    b.smem_store_f16(small, [zero], h)
    b.ret()
    return b.kernel


def _f16_then_f32x8():
    """A one-element f16 buffer, then an f32 buffer moved as <8 x float>.

    An 8-wide f32 access is 32 bytes, wider than the 16-byte pool, so it can
    claim only the pool alignment.
    """
    b = IRBuilder("lds_align_f16_f32x8")
    out = b.param("out", PtrType(F32, "global"))
    zero = b.const_i32(0)
    half_buf = b.smem_alloc(F16, [1], name_hint="h")
    float_buf = b.smem_alloc(F32, [16], name_hint="f")
    h = b.trunc_f32_to_f16(b.const_f32(1.0))
    b.smem_store_f16(half_buf, [zero], h)
    v = b.global_load_vN(out, zero, F32, 8, align=32)
    b.smem_store_vN(float_buf, [b.const_i32(8)], v, 8)
    w = b.smem_load_vN(float_buf, zero, dtype=F32, n=8)
    b.global_store_vN(out, zero, w, 8)
    b.smem_store_f16(half_buf, [zero], h)
    b.ret()
    return b.kernel


_KERNELS = [_f16_then_f32x4, _f16_then_f64x2, _several_live_buffers, _f16_then_f32x8]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("build", _KERNELS)
def test_every_lds_alignment_claim_holds(engine, build):
    ll = lower_with_engine(
        build(), _ARCH, engine=engine, llvm_flavor=LLVM_FLAVOR_LLVM20
    )
    assert "@smem_pool." in ll
    # The kernels place at least one segment at a non-zero offset, otherwise
    # the check below would only ever see offset 0.
    assert any(_SEG_RE.match(line) for line in ll.splitlines())
    assert _alignment_violations(ll) == []


@pytest.mark.parametrize("engine", ENGINES)
def test_vector_access_moves_its_segment_to_the_vector_alignment(engine):
    """The f32 segment after a 2-byte f16 buffer lands at 16, not 4."""
    ll = lower_with_engine(
        _f16_then_f32x4(), _ARCH, engine=engine, llvm_flavor=LLVM_FLAVOR_LLVM20
    )
    segs = [m.group(3) for m in map(_SEG_RE.match, ll.splitlines()) if m]
    assert segs and set(segs) == {"16"}
    assert "store <4 x float>" in ll and "align 16" in ll


@pytest.mark.parametrize("engine", ENGINES)
def test_eight_wide_fp8_load_claims_eight_bytes(engine):
    """An 8 x fp8 load is 8 bytes wide, so it claims 8-byte alignment."""
    ll = lower_with_engine(
        _several_live_buffers(), _ARCH, engine=engine, llvm_flavor=LLVM_FLAVOR_LLVM20
    )
    assert re.search(
        r"load <8 x i8>, ptr addrspace\(3\) \S+, align 8$", ll, re.MULTILINE
    )


@pytest.mark.parametrize("engine", ENGINES)
def test_access_wider_than_the_pool_claims_the_pool_alignment(engine):
    """A 32-byte <8 x float> load or store claims 16 bytes, not 32.

    The pool is 16-byte aligned, so no segment can promise more; the claim
    is capped rather than the kernel refused (the attention backward kernel
    with the slices dK / dV sink reads its partials this way).
    """
    ll = lower_with_engine(
        _f16_then_f32x8(), _ARCH, engine=engine, llvm_flavor=LLVM_FLAVOR_LLVM20
    )
    accesses = re.findall(
        r"(load|store) <8 x float>.*ptr addrspace\(3\) \S+, align (\d+)$",
        ll,
        re.MULTILINE,
    )
    assert sorted(accesses) == [("load", "16"), ("store", "16")]
    segs = [m.group(3) for m in map(_SEG_RE.match, ll.splitlines()) if m]
    assert segs == ["16"]


def _with_store_align(
    align: object, build: Callable[[], KernelDef] = _f16_then_f32x8
) -> KernelDef:
    """The kernel ``build`` returns (by default the <8 x float> store kernel),
    with its one vector store's ``align`` attribute set to ``align`` -- as
    serialized or hand-written IR may carry it."""
    kernel = build()
    stores = [op for op in kernel.body.ops if op.name == "tile.smem_store_vN"]
    assert len(stores) == 1
    stores[0].attrs["align"] = align
    return kernel


@pytest.mark.parametrize("engine", ENGINES)
def test_a_recorded_store_alignment_is_the_claim_printed(engine):
    """A ``tile.smem_store_vN`` that records ``align 4`` claims 4 bytes, even
    where its access width (16 bytes, the claim of the load beside it) would
    allow more: the recorded claim is what the store promises, so it is what
    each engine prints."""
    kernel = _with_store_align(4, build=_f16_then_f32x4)
    ll = lower_with_engine(kernel, _ARCH, engine=engine, llvm_flavor=LLVM_FLAVOR_LLVM20)
    accesses = re.findall(
        r"(load|store) <4 x float>.*ptr addrspace\(3\) \S+, align (\d+)$",
        ll,
        re.MULTILINE,
    )
    assert sorted(accesses) == [("load", "16"), ("store", "4")]
    segs = [m.group(3) for m in map(_SEG_RE.match, ll.splitlines()) if m]
    assert segs == ["16"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("align", [24, 12, 0, -16])
def test_a_store_alignment_that_is_not_a_power_of_two_is_refused(engine, align):
    """The pool cap must not turn an invalid claim (24 bytes) into a valid
    one (16): each engine refuses the store with the same message, the C++
    engine with ROCKE_ERR_VALUE."""
    assert_engine_rejects(
        _with_store_align(align),
        _ARCH,
        engine=engine,
        error_type=ValueError,
        message=(
            f"tile.smem_store_vN failed - align={align}, "
            "expected a positive power of two"
        ),
        llvm_flavor=LLVM_FLAVOR_LLVM20,
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("align", "kind"), [(True, "bool"), (24.0, "float"), (8.0, "float")]
)
def test_a_store_alignment_that_is_not_an_integer_is_refused(engine, align, kind):
    """A bool or float ``align`` is the wrong kind of value: each engine
    refuses it with the same message, rather than read it as an integer
    (``True`` as 1, ``8.0`` as 8) or treat it as missing; Python raises
    TypeError and the C++ engine reports ROCKE_ERR_TYPE."""
    assert_engine_rejects(
        _with_store_align(align),
        _ARCH,
        engine=engine,
        error_type=TypeError,
        message=f"tile.smem_store_vN failed - align={kind}, expected an integer",
        llvm_flavor=LLVM_FLAVOR_LLVM20,
    )


@pytest.mark.parametrize("lane", BACKEND_LANES)
@pytest.mark.parametrize(
    ("align", "error_type", "message"),
    [
        (
            24,
            ValueError,
            "tile.smem_store_vN failed - align=24, expected a positive power of two",
        ),
        (
            True,
            TypeError,
            "tile.smem_store_vN failed - align=bool, expected an integer",
        ),
    ],
)
def test_every_backend_lane_reports_an_invalid_store_alignment(
    monkeypatch, lane, align, error_type, message
):
    """Through ``lower_kernel_to_llvm``, each backend lane reports the refusal
    as its caller should see it: the C++ engine's error in the strict C++
    lane, the Python engine's exact exception everywhere else."""
    assert_backend_lane_rejects(
        monkeypatch,
        lane,
        _with_store_align(align),
        _ARCH,
        error_type=error_type,
        message=message,
        llvm_flavor=LLVM_FLAVOR_LLVM20,
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("align", [32, 2**32, 2**62])
def test_a_valid_store_alignment_wider_than_the_pool_is_still_capped(engine, align):
    """Any power of two above the pool alignment is capped to 16, including
    values too wide for a 32-bit integer: the cap must apply before the value
    is narrowed, or 2**32 would wrap to 0 and emit ``align 0``."""
    kernel = _with_store_align(align)
    ll = lower_with_engine(kernel, _ARCH, engine=engine, llvm_flavor=LLVM_FLAVOR_LLVM20)
    assert re.search(r"store <8 x float>.*, align 16$", ll, re.MULTILINE)


def _load_then_store(vector: str, vec: int) -> str:
    """Serialized IR that loads ``vec<{vector}>`` (``vec`` elements) from an
    LDS buffer and stores it to global memory -- a shape serialized or
    hand-written IR may carry even where the builder admits no such width."""
    elem = vector.split("x")[0]
    return f"""ckdsl.ir v1
kernel @lds_odd_width {{
  params {{
    %out : ptr<{elem},global>
  }}
  region @entry {{
    %c1 : i32 = arith.constant (  ) {{ ity = s:"i32", value = i:0 }}
    %buf : smem<{elem}, [16]> = tile.smem_alloc (  )
    %v : vec<{vector}> = tile.smem_load_vN ( %buf, %c1 ) {{ elem_type = s:"{elem}", rank = i:1, vec = i:{vec} }}
    memref.global_store_vN ( %out, %c1, %v ) {{ align = i:1, elem_type = s:"{elem}", vec = i:{vec} }}
    cf.return (  )
  }}
}}
"""


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("vector", "vec", "llvm_vector", "claim"),
    [
        ("f32x3", 3, "<3 x float>", 4),
        ("f16x6", 6, "<6 x half>", 2),
        ("fp8e4m3x12", 12, "<12 x i8>", 1),
        # Widths no builder emits: a 6-byte and a 3-byte load still claim only
        # their element width, not a fraction of 12 bytes.
        ("f16x3", 3, "<3 x half>", 2),
        ("i8x3", 3, "<3 x i8>", 1),
        ("f32x6", 6, "<6 x float>", 4),
    ],
)
def test_a_load_whose_width_is_not_a_power_of_two_claims_its_element_width(
    engine, vector, vec, llvm_vector, claim
):
    """A load whose byte width is not a power of two guarantees only element
    alignment, whatever its element type; both engines emit the same IR."""
    kernel = parse(_load_then_store(vector, vec))
    ll = lower_with_engine(kernel, _ARCH, engine=engine, llvm_flavor=LLVM_FLAVOR_LLVM20)
    assert re.search(
        rf"load {re.escape(llvm_vector)}, ptr addrspace\(3\) \S+, align {claim}$",
        ll,
        re.MULTILINE,
    )


def _padded_f16_tile_copy():
    """An f16 tile whose rows are 12 elements, read and written 8 wide.

    Row 1 starts 24 bytes in, so an 8-wide (16-byte) access there is only
    8-byte aligned: gcd(8, 12) = 4 elements.
    """
    b = IRBuilder("lds_align_padded_rows")
    zero = b.const_i32(0)
    tile = b.smem_alloc(F16, [2, 12], name_hint="t")
    row = b.smem_load_vN(tile, zero, zero, dtype=F16, n=8)
    b.smem_store_vN(tile, [b.const_i32(1), zero], row, 8)
    b.ret()
    return b.kernel


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("store_align", ["recorded", "absent"])
def test_a_padded_tile_bounds_the_vector_claim_by_its_row_starts(engine, store_align):
    """A vector access into a tile whose innermost dimension is not a multiple
    of its width claims only what every row start guarantees, whether the
    store's ``align`` was recorded by the builder or is absent (serialized or
    hand-written IR takes the same bound)."""
    kernel = _padded_f16_tile_copy()
    [store] = [op for op in kernel.body.ops if op.name == "tile.smem_store_vN"]
    assert store.attrs["align"] == 8
    if store_align == "absent":
        del store.attrs["align"]
    ll = lower_with_engine(kernel, _ARCH, engine=engine, llvm_flavor=LLVM_FLAVOR_LLVM20)
    accesses = re.findall(
        r"(load|store) <8 x half>.*ptr addrspace\(3\) \S+, align (\d+)$",
        ll,
        re.MULTILINE,
    )
    assert sorted(accesses) == [("load", "8"), ("store", "8")]
    assert _alignment_violations(ll) == []


def _padded_f32_tile_copy():
    """An f32 tile whose rows are 6 elements, read and written 4 wide by the
    f32 epilogue ops.

    Row 1 starts 24 bytes in, so a 4-wide (16-byte) access there is only
    8-byte aligned: gcd(4, 6) = 2 elements.
    """
    b = IRBuilder("lds_align_padded_f32_rows")
    zero = b.const_i32(0)
    tile = b.smem_alloc(F32, [2, 6], name_hint="t")
    row = b.smem_load_vN_f32(tile, zero, zero, n=4)
    b.smem_store_vN_f32(tile, [b.const_i32(1), zero], row, 4)
    b.ret()
    return b.kernel


@pytest.mark.parametrize("engine", ENGINES)
def test_a_padded_tile_bounds_the_f32_epilogue_claims_by_its_row_starts(engine):
    """``smem_load_vN_f32`` / ``smem_store_vN_f32`` into a tile whose
    innermost dimension is not a multiple of their width claim only what
    every row start guarantees, as ``smem_load_vN`` / ``smem_store_vN`` do;
    both engines emit the same IR."""
    ll = lower_with_engine(
        _padded_f32_tile_copy(), _ARCH, engine=engine, llvm_flavor=LLVM_FLAVOR_LLVM20
    )
    accesses = re.findall(
        r"(load|store) <4 x float>.*ptr addrspace\(3\) \S+, align (\d+)$",
        ll,
        re.MULTILINE,
    )
    assert sorted(accesses) == [("load", "8"), ("store", "8")]
    assert _alignment_violations(ll) == []


def _f32_epilogue_copy_through_an_f16_tile():
    """An f16 tile whose rows are 12 halves (24 bytes), read and written 4 f32
    wide (16 bytes) by the f32 epilogue ops, as a kernel that reuses an f16 LDS
    ring to stage f32 values does.

    Row 1 starts 24 bytes in, so a 16-byte access there is only 8-byte
    aligned: gcd(16, 24) bytes.
    """
    b = IRBuilder("lds_align_f32_epilogue_f16_rows")
    zero = b.const_i32(0)
    tile = b.smem_alloc(F16, [2, 12], name_hint="t")
    row = b.smem_load_vN_f32(tile, zero, zero, n=4)
    b.smem_store_vN_f32(tile, [b.const_i32(1), zero], row, 4)
    b.ret()
    return b.kernel


@pytest.mark.parametrize("engine", ENGINES)
def test_an_f32_epilogue_access_bounds_its_claim_by_the_rows_of_any_tile(engine):
    """The f32 epilogue ops may access a tile of another element type, which
    their indices address in its own elements: the claim is bounded by the
    tile's row starts in bytes, not in f32 elements; both engines emit the
    same IR."""
    ll = lower_with_engine(
        _f32_epilogue_copy_through_an_f16_tile(),
        _ARCH,
        engine=engine,
        llvm_flavor=LLVM_FLAVOR_LLVM20,
    )
    accesses = re.findall(
        r"(load|store) <4 x float>.*ptr addrspace\(3\) \S+, align (\d+)$",
        ll,
        re.MULTILINE,
    )
    assert sorted(accesses) == [("load", "8"), ("store", "8")]
    assert _alignment_violations(ll) == []


@pytest.mark.parametrize("engine", ENGINES)
def test_a_distributed_store_claims_its_element_width(engine):
    """smem_store_distributed writes one element at a time, so each store
    claims the stored element's width (4 bytes for f32), not a fixed 2."""
    b = IRBuilder("lds_align_distributed_f32")
    out = b.param("out", PtrType(F32, "global"))
    zero = b.const_i32(0)
    half_buf = b.smem_alloc(F16, [1], name_hint="h")
    float_buf = b.smem_alloc(F32, [4], name_hint="f")
    h = b.trunc_f32_to_f16(b.const_f32(1.0))
    b.smem_store_f16(half_buf, [zero], h)
    values = b.global_load_vN(out, zero, F32, 4, align=16)
    b.smem_store_distributed(float_buf, {}, values)
    reloaded = b.smem_load_vN(float_buf, zero, dtype=F32, n=4)
    b.global_store_vN(out, zero, reloaded, 4)
    b.smem_store_f16(half_buf, [zero], h)
    b.ret()
    ll = lower_with_engine(
        b.kernel, _ARCH, engine=engine, llvm_flavor=LLVM_FLAVOR_LLVM20
    )
    claims = re.findall(
        r"store float \S+, ptr addrspace\(3\) \S+, align (\d+)$", ll, re.MULTILINE
    )
    assert claims == ["4"] * 4
    assert _alignment_violations(ll) == []


@pytest.mark.parametrize("engine", ENGINES)
def test_an_eight_byte_element_segment_is_aligned_to_its_width(engine):
    """A segment of 8-byte elements is 8-byte aligned even when no typed
    access claims it (here it is only address-taken), for i64 as for f64."""
    b = IRBuilder("lds_align_i64_address_taken")
    out = b.param("out", PtrType(I32, "global"))
    zero = b.const_i32(0)
    half_buf = b.smem_alloc(F16, [1], name_hint="h")
    wide_buf = b.smem_alloc(I64, [2], name_hint="w")
    h = b.trunc_f32_to_f16(b.const_f32(1.0))
    b.smem_store_f16(half_buf, [zero], h)
    address = b.trunc(b.smem_addr_of(wide_buf), I32)
    b.global_store_vN(out, zero, address, 1)
    b.smem_store_f16(half_buf, [zero], h)
    b.ret()
    ll = lower_with_engine(
        b.kernel, _ARCH, engine=engine, llvm_flavor=LLVM_FLAVOR_LLVM20
    )
    segs = [m.group(3) for m in map(_SEG_RE.match, ll.splitlines()) if m]
    assert segs == ["8"]


def _f16_then_one_f32_vector_store(lanes: int) -> KernelDef:
    """A one-element f16 buffer, then an f32 buffer written at element 1 by
    one whole-value ``tile.smem_store`` of a ``<lanes x float>`` value.
    ``smem_store_vN`` refuses a vector whose lanes are not its ``n``, so the
    kernel is serialized IR, as hand-written IR may still carry it."""
    return parse(
        f"""ckdsl.ir v1
kernel @lds_align_f16_one_f32x{lanes} {{
  params {{
    %out : ptr<f32,global>
  }}
  region @entry {{
    %c1 : i32 = arith.constant (  ) {{ ity = s:"i32", value = i:0 }}
    %h2 : smem<f16, [1]> = tile.smem_alloc (  )
    %f3 : smem<f32, [12]> = tile.smem_alloc (  )
    %c4 : f32 = arith.constant (  ) {{ ity = s:"f32", value = f:1.0 }}
    %t5 : f16 = arith.trunc_f32_to_f16 ( %c4 )
    tile.smem_store ( %h2, %c1, %t5 ) {{ elem_type = s:"f16", rank = i:1 }}
    %v6 : vec<f32x{lanes}> = memref.global_load_vN ( %out, %c1 ) {{ align = i:4, elem_type = s:"f32", vec = i:{lanes} }}
    %c7 : i32 = arith.constant (  ) {{ ity = s:"i32", value = i:1 }}
    tile.smem_store ( %f3, %c7, %v6 ) {{ elem_type = s:"vec<f32x{lanes}>", rank = i:1 }}
    tile.smem_store ( %h2, %c1, %t5 ) {{ elem_type = s:"f16", rank = i:1 }}
    cf.return (  )
  }}
}}
"""
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("lanes", [3, 4])
def test_a_whole_value_store_claims_element_alignment(engine, lanes):
    """A vector stored whole (``tile.smem_store``, which records no
    ``align``) claims only its 4-byte element, whatever its width: a
    ``<4 x float>`` at f32 element 1 sits at byte 4 of its segment, so a
    16-byte claim would be false there. The segment stays at byte 4. Both
    engines emit the same IR."""
    kernel = _f16_then_one_f32_vector_store(lanes)
    ll = lower_with_engine(kernel, _ARCH, engine=engine, llvm_flavor=LLVM_FLAVOR_LLVM20)
    assert re.search(
        rf"store <{lanes} x float> \S+, ptr addrspace\(3\) \S+, align 4$",
        ll,
        re.MULTILINE,
    )
    segs = [m.group(3) for m in map(_SEG_RE.match, ll.splitlines()) if m]
    assert segs == ["4"]
    assert _alignment_violations(ll) == []


@pytest.mark.parametrize(
    ("lanes", "n"), [(4, 2), (4, 8), (2, 4), (4, 1), (3, 1), (1, 4)]
)
def test_a_store_whose_value_lanes_differ_from_n_is_refused(lanes, n):
    """The lowerings store the value as an ``n``-element vector, so a value of
    any other lane count (a scalar has one) would be stored as a type it does
    not have; for ``n=1`` that includes a wider vector, which is no longer
    stored whole. The builder adds no op."""
    b = IRBuilder(f"lds_store_f32x{lanes}_n{n}")
    out = b.param("out", PtrType(F32, "global"))
    zero = b.const_i32(0)
    buf = b.smem_alloc(F32, [16], name_hint="f")
    if lanes == 1:
        value = b.global_load(out, zero, F32)
    else:
        value = b.global_load_vN(out, zero, F32, lanes, align=4)
    ops_before = len(b.kernel.body.ops)
    with pytest.raises(ValueError) as refusal:
        b.smem_store_vN(buf, [zero], value, n)
    assert str(refusal.value) == f"smem_store_vN failed - lanes={lanes}, expected n={n}"
    assert len(b.kernel.body.ops) == ops_before


def _one_lane_vector_store() -> KernelDef:
    """A kernel that stores a one-lane f32 vector with ``smem_store_vN(n=1)``."""
    b = IRBuilder("lds_store_f32x1")
    out = b.param("out", PtrType(F32, "global"))
    zero = b.const_i32(0)
    buf = b.smem_alloc(F32, [16], name_hint="f")
    one_lane = b.vector_splat(b.global_load(out, zero, F32), 1)
    b.smem_store_vN(buf, [zero], one_lane, 1)
    b.ret()
    return b.kernel


@pytest.mark.parametrize("engine", ENGINES)
def test_a_one_lane_vector_is_a_one_element_store(engine):
    """``n=1`` takes a one-lane vector as it takes a scalar: one element. The
    verifier accepts it, the LLVM lowering stores it as ``<1 x float>``, and
    the HIP lowering stores its lane 0, since C++ converts no vector to its
    element implicitly. Both engines emit the same IR and HIP source."""
    kernel = _one_lane_vector_store()
    assert verify(kernel) == []
    ll = lower_with_engine(kernel, _ARCH, engine=engine, llvm_flavor=LLVM_FLAVOR_LLVM20)
    assert re.search(
        r"store <1 x float> \S+, ptr addrspace\(3\) \S+, align 4$", ll, re.MULTILINE
    )
    hip = lower_hip_with_engine(kernel, _ARCH, engine=engine)
    assert re.search(r"^\s*\w+_storage\[\w+\] = \w+\[0\];$", hip, re.MULTILINE)


def test_the_hip_source_of_a_one_lane_vector_store_compiles():
    """hipcc compiles the HIP source of a one-lane vector store; the source is
    the C++ engine's too (:func:`test_a_one_lane_vector_is_a_one_element_store`
    holds the two equal)."""
    if shutil.which("amdclang++") is None:
        skip_until(BUILD_VARIANT, reason="amdclang++ not found")
    from rocke.helpers.compile import compile_kernel_via_hip

    assert compile_kernel_via_hip(_one_lane_vector_store(), arch=_ARCH).hsaco


@pytest.mark.parametrize(
    ("value_line", "lanes", "vec"),
    [
        (
            (
                "%v3 : vec<f32x4> = memref.global_load_vN ( %out, %c1 ) "
                '{ align = i:4, elem_type = s:"f32", vec = i:4 }'
            ),
            4,
            2,
        ),
        ('%v3 : f32 = arith.constant (  ) { ity = s:"f32", value = f:1.0 }', 1, 4),
    ],
    ids=["vector", "scalar"],
)
def test_a_serialized_store_whose_value_lanes_differ_from_vec_is_refused(
    value_line, lanes, vec
):
    """Serialized IR reaches the verifier and the lowerings without passing
    the builder: each reports a ``tile.smem_store_vN`` whose value does not
    have ``vec`` lanes (a scalar has one), in both engines."""
    kernel = parse(
        f"""ckdsl.ir v1
kernel @lds_store_lanes {{
  params {{
    %out : ptr<f32,global>
  }}
  region @entry {{
    %c1 : i32 = arith.constant (  ) {{ ity = s:"i32", value = i:0 }}
    %buf2 : smem<f32, [16]> = tile.smem_alloc (  )
    {value_line}
    tile.smem_store_vN ( %buf2, %c1, %v3 ) {{ align = i:4, elem_type = s:"f32", rank = i:1, vec = i:{vec} }}
    cf.return (  )
  }}
}}
"""
    )
    assert_refused_everywhere(
        kernel,
        _ARCH,
        error_type=ValueError,
        message=f"tile.smem_store_vN failed - lanes={lanes}, expected vec={vec}",
        llvm_flavor=LLVM_FLAVOR_LLVM20,
    )


@pytest.mark.parametrize(("lanes", "n"), [(4, 2), (2, 4), (4, 1), (1, 4)])
def test_an_f32_epilogue_store_whose_value_lanes_differ_from_n_is_refused(lanes, n):
    """``smem_store_vN_f32`` stores its value as an ``n``-element f32 vector
    (a scalar for ``n=1``), so it refuses a value of another lane count as
    ``smem_store_vN`` does. The builder adds no op."""
    b = IRBuilder(f"lds_store_f32_epilogue_x{lanes}_n{n}")
    out = b.param("out", PtrType(F32, "global"))
    zero = b.const_i32(0)
    tile = b.smem_alloc(F32, [16], name_hint="f")
    if lanes == 1:
        value = b.global_load(out, zero, F32)
    else:
        value = b.global_load_vN(out, zero, F32, lanes, align=4)
    ops_before = len(b.kernel.body.ops)
    with pytest.raises(ValueError) as refusal:
        b.smem_store_vN_f32(tile, [zero], value, n)
    assert (
        str(refusal.value)
        == f"smem_store_vN_f32 failed - lanes={lanes}, expected n={n}"
    )
    assert len(b.kernel.body.ops) == ops_before


def test_an_f32_epilogue_store_of_a_value_not_holding_f32_is_refused():
    """``smem_store_vN_f32`` emits an f32 store, so it refuses a value of any
    other element type. The builder adds no op."""
    b = IRBuilder("lds_store_f32_epilogue_f16_value")
    out = b.param("out", PtrType(F16, "global"))
    zero = b.const_i32(0)
    tile = b.smem_alloc(F32, [16], name_hint="f")
    value = b.global_load_vN(out, zero, F16, 4, align=2)
    ops_before = len(b.kernel.body.ops)
    with pytest.raises(TypeError) as refusal:
        b.smem_store_vN_f32(tile, [zero], value, 4)
    assert (
        str(refusal.value)
        == "smem_store_vN_f32 failed - value element type='f16', expected f32"
    )
    assert len(b.kernel.body.ops) == ops_before


@pytest.mark.parametrize("value_elem", [F32, BF16])
def test_an_f16_store_of_a_value_not_holding_f16_is_refused(value_elem):
    """``smem_store_f16`` records an f16 store, so it refuses a value of any
    other element type. The builder adds no op."""
    b = IRBuilder(f"lds_store_f16_{value_elem.name}_value")
    out = b.param("out", PtrType(value_elem, "global"))
    zero = b.const_i32(0)
    tile = b.smem_alloc(F16, [16], name_hint="h")
    value = b.global_load(out, zero, value_elem)
    ops_before = len(b.kernel.body.ops)
    with pytest.raises(TypeError) as refusal:
        b.smem_store_f16(tile, [zero], value)
    assert (
        str(refusal.value)
        == f"smem_store_f16 failed - value element type='{value_elem.name}', expected f16"
    )
    assert len(b.kernel.body.ops) == ops_before


@pytest.mark.parametrize(
    ("store_name", "tile_element"),
    [("smem_store_f16", F16), ("smem_store_vN_f32", F32)],
)
def test_a_store_of_a_value_with_no_type_is_refused(store_name, tile_element):
    """A value built by hand can lack a type: ``smem_store_f16`` and
    ``smem_store_vN_f32`` refuse it as a ``TypeError`` naming its operand,
    with the operand rule's text, before they read its element type. The
    builder adds no op."""
    b = IRBuilder(f"lds_{store_name}_untyped_value")
    zero = b.const_i32(0)
    tile = b.smem_alloc(tile_element, [16], name_hint="t")
    untyped = Value("%untyped", None)
    ops_before = len(b.kernel.body.ops)
    with pytest.raises(TypeError) as refusal:
        if store_name == "smem_store_f16":
            b.smem_store_f16(tile, [zero], untyped)
        else:
            b.smem_store_vN_f32(tile, [zero], untyped, 1)
    assert str(refusal.value) == (
        f"{store_name} operand 2 failed - type=None, expected an IR type"
    )
    assert len(b.kernel.body.ops) == ops_before


def test_an_f32_epilogue_store_of_a_value_with_no_type_is_refused_past_the_builder():
    """IR edited past the builder can store a value with no type; serialized
    IR cannot spell one, so only the Python engine receives it here (the
    native test covers the C++ engine). The verifier reports it and the LLVM
    and HIP lowerings refuse it as a ``TypeError`` with the builder's text
    naming the op, before they read its element type."""
    b = IRBuilder("lds_store_f32_epilogue_untyped_value")
    zero = b.const_i32(0)
    tile = b.smem_alloc(F32, [16], name_hint="f")
    b.smem_store_vN_f32(tile, [zero], b.const_f32(1.0), 1)
    b.ret()
    (store,) = [op for op in b.kernel.body.ops if op.name == "tile.smem_store_vN_f32"]
    store.operands[-1] = Value("%untyped", None)
    assert_refused_everywhere(
        b.kernel,
        _ARCH,
        error_type=TypeError,
        message=(
            "tile.smem_store_vN_f32 operand 2 failed - type=None, "
            "expected an IR type"
        ),
        llvm_flavor=LLVM_FLAVOR_LLVM20,
        engines=("python",),
    )


@pytest.mark.parametrize(
    ("value_lines", "vec", "error_type", "message"),
    [
        (
            (
                "%v3 : vec<f16x4> = memref.global_load_vN ( %outh, %c1 ) "
                '{ align = i:2, elem_type = s:"f16", vec = i:4 }'
            ),
            4,
            TypeError,
            "tile.smem_store_vN_f32 failed - value element type='f16', expected f32",
        ),
        (
            (
                "%v3 : vec<f32x4> = memref.global_load_vN ( %out, %c1 ) "
                '{ align = i:4, elem_type = s:"f32", vec = i:4 }'
            ),
            2,
            ValueError,
            "tile.smem_store_vN_f32 failed - lanes=4, expected vec=2",
        ),
    ],
    ids=["f16-value", "lanes"],
)
def test_a_serialized_f32_epilogue_store_breaking_its_contract_is_refused(
    value_lines, vec, error_type, message
):
    """Serialized IR reaches the verifier and the lowerings without passing
    the builder: each refuses an f32 epilogue store whose value does not hold
    f32 (TypeError) or does not have ``vec`` lanes (ValueError), in both
    engines."""
    kernel = parse(
        f"""ckdsl.ir v1
kernel @lds_f32_epilogue_contract {{
  params {{
    %out : ptr<f32,global>
    %outh : ptr<f16,global>
  }}
  region @entry {{
    %c1 : i32 = arith.constant (  ) {{ ity = s:"i32", value = i:0 }}
    %buf2 : smem<f32, [16]> = tile.smem_alloc (  )
    {value_lines}
    tile.smem_store_vN_f32 ( %buf2, %c1, %v3 ) {{ elem_type = s:"f32", rank = i:1, vec = i:{vec} }}
    cf.return (  )
  }}
}}
"""
    )
    assert_refused_everywhere(
        kernel,
        _ARCH,
        error_type=error_type,
        message=message,
        llvm_flavor=LLVM_FLAVOR_LLVM20,
    )
