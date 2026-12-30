# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What the native-NCHW direct conv families share.

The forward (:mod:`kernels.common.conv_direct_nchw_fwd`) and backward-data
(:mod:`kernels.common.conv_direct_nchw_dgrad`) families use the same MFMA
tiling -- one atom from the non-grouped family's table, ``waves_m x waves_n``
waves, a ``ck``-deep channel chunk staged in LDS -- and the same problem and
arch checks; the backward-weight family
(:mod:`kernels.common.conv_direct_nchw_wgrad`) shares the problem guards and
the masked-access offset. The C++ twin is
``rocke/instance_conv_direct_nchw_common_internal.hpp``.

Most of it is host-side (spec validation and derived geometry);
:class:`NchwStageEmitter` holds the IR the forward and dgrad builders share
(LDS staging, fragment reads, the MFMA and the chunk loop).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional, Tuple

from rocke.core.ir import I64, IRBuilder, Value, VectorType
from rocke.helpers.atoms import MfmaAtom, mfma_atom
from rocke.helpers.grid import NUM_XCDS_GFX942, NUM_XCDS_GFX950
from rocke.helpers.spec import ceil_div
from rocke.helpers.split_k import num_cus

from kernels.common.conv_direct_grouped import _buf_load_vN, _io_type
from kernels.common.conv_direct_nongrouped import _ATOMS as ATOMS
from kernels.common.conv_direct_nongrouped import _I32_MAX as I32_MAX
from kernels.common.conv_direct_nongrouped import _OOB_BASE as OOB_BASE

__all__ = [
    "ALIGN",
    "ATOMS",
    "DTYPES",
    "I32_MAX",
    "OOB_BASE",
    "NchwMfmaTiling",
    "NchwStageEmitter",
    "BAKED_PROBLEM_FIELDS",
    "check_nchw_launch",
    "nchw_operand_bytes",
    "check_nchw_problem",
    "check_positive",
    "halo_vec",
    "max_operand_bytes",
    "is_valid_nchw_mfma_spec",
    "K32Mfma",
    "WideKMfma",
    "k32_mfma_reason",
    "nchw_wgrad_arch_reason",
    "ncdhw_arch_reason",
    "launch_arch_reason",
    "load_elem",
    "mfma_arch_reason",
    "mma_reason",
    "tail_end_load",
    "tail_has",
    "tail_in",
    "volume_image",
    "WideHalo",
    "NCHW_ARCH_ATOMS",
    "ARCH_XCD_CUS",
    "NCHW_DEFAULT_ATOM",
    "NCHW_DEFAULT_NUM_XCDS",
    "NCHW_DEFAULT_NUM_CUS",
    "nchw_arch_knobs",
]

#: Per arch other than gfx950: the MFMA atom it runs for each gfx950 atom of
#: the native-NCHW grids (the same output tile at half the reduction depth;
#: gfx942 has no 16x16x32 / 32x32x16 16-bit MFMA).
NCHW_ARCH_ATOMS = {
    "gfx942": {"32x32x16": "32x32x8", "16x16x32": "16x16x16"},
}
#: (XCDs, CUs) a persistent native-NCHW grid is sized for, per arch
#: (``num_xcds`` / ``num_cus`` of DirectNchwFwdSpec), from rocKE's XCD and CU
#: tables (``rocke.helpers.grid``, ``rocke.helpers.split_k.num_cus``).
#: One entry per arch: gfx942 is sized for its 304-CU / 8-XCD part, so on
#: another gfx942 part (e.g. the 228-CU / 6-XCD one ``rocke.helpers.grid``
#: lists) the persistent grid is oversized and the chiplet remap assumes the
#: wrong XCD count. That costs performance only: the persistent loop strides
#: over every tile whatever the grid, and the remap is a permutation of the
#: workgroup ids, so every output tile is still computed exactly once.
ARCH_XCD_CUS = {
    "gfx950": (NUM_XCDS_GFX950, num_cus("gfx950")),
    "gfx942": (NUM_XCDS_GFX942, num_cus("gfx942")),
}
#: Spec defaults :func:`nchw_arch_knobs` reads off a grid row that leaves them
#: out: the MFMA atom of DirectNchwFwdSpec and DirectNchwDgradSpec, and the
#: persistent-grid size (XCDs, CUs) of DirectNchwFwdSpec, gfx950's. The specs
#: take these defaults from here.
NCHW_DEFAULT_ATOM = "32x32x16"
NCHW_DEFAULT_NUM_XCDS = 8
NCHW_DEFAULT_NUM_CUS = 256
#: The families whose knobs carry an MFMA ``atom``.
_ATOM_FAMILIES = ("direct_nchw_fwd", "direct_nchw_dgrad", "direct_nchw_dgrad_fprop")


def nchw_arch_knobs(variant: str, knobs: dict, arch: str) -> dict:
    """``knobs`` of a gfx950 native-NCHW grid row, for ``arch``: its atom
    (explicit, the spec's default when absent) mapped by
    :data:`NCHW_ARCH_ATOMS`, and a persistent grid of one workgroup per gfx950
    CU resized to the arch's CUs (:data:`ARCH_XCD_CUS`). Such a row must be
    laid out for the arch's XCD count: one whose ``num_xcds`` differs raises
    ``ValueError`` rather than keep a grid sized for gfx950. gfx950 rows come
    back unchanged."""
    if arch == "gfx950":
        return dict(knobs)
    out = dict(knobs)
    if variant in _ATOM_FAMILIES:
        atom = out.get("atom", NCHW_DEFAULT_ATOM)
        out["atom"] = NCHW_ARCH_ATOMS.get(arch, {}).get(atom, atom)
    # A persistent grid of one workgroup per gfx950 CU (the spec default)
    # becomes one per CU of the arch; a row naming another size keeps it.
    if out.get("persist") and out.get("num_cus", NCHW_DEFAULT_NUM_CUS) == (
        ARCH_XCD_CUS["gfx950"][1]
    ):
        xcds, cus = ARCH_XCD_CUS[arch]
        row_xcds = out.get("num_xcds", NCHW_DEFAULT_NUM_XCDS)
        if row_xcds != xcds:
            raise ValueError(
                f"{variant} row {knobs} is a persistent grid sized for gfx950's "
                f"CUs over {row_xcds} XCDs; {arch} has {xcds}: map its XCD "
                "count in nchw_arch_knobs"
            )
        out["num_cus"] = cus
    return out


#: Storage dtypes every native-NCHW family builds.
DTYPES = ("fp16", "bf16")
#: Elements in 16 bytes of a 16-bit dtype: one aligned run along ``w``.
ALIGN = 8


def halo_vec(h: int) -> int:
    """Width (elements) of the one aligned load that covers an ``h``-wide halo:
    the smallest power of two >= ``h``, at least one dword."""
    v = 2
    while v < h:
        v *= 2
    return v


def check_positive(**knobs) -> None:
    """``ValueError`` naming the first knob that is not an integer >= 1.

    Every tile, wave and chunk knob is a divisor somewhere in the derived
    geometry, so a validator calls this before computing any of it: a zero or
    negative knob is refused with a reason instead of dividing by zero (and
    in the C++ twin, instead of a SIGFPE)."""
    for name, v in knobs.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"{name} must be a positive integer (got {v!r})")


def check_nchw_problem(p, grouped: bool = False, depth: bool = False) -> None:
    """The problem guards of every native-NCHW family: 16-bit storage, one
    group (the ``grouped`` binaries: more than one, not depthwise), stride 1
    or 2, a dilated filter at stride 1 only."""
    if p.dtype not in DTYPES:
        raise ValueError(f"unsupported dtype {p.dtype!r} (16-bit storage only)")
    if hasattr(p, "KD") and not depth:
        raise ValueError("this kernel computes a 2-D convolution")
    if grouped:
        if p.groups < 2:
            raise ValueError("grouped binaries serve groups > 1 only")
        if p.cpg < 2 or p.kpg < 2:
            raise ValueError("grouped: depthwise (1 channel per group) not served")
    elif p.groups != 1:
        raise ValueError("groups==1 only")
    if p.stride not in (1, 2):
        raise ValueError(f"stride {p.stride} not supported (1 or 2)")
    if p.is_dilated and (p.stride != 1 or min(p.dil_h, p.dil_w) < 1):
        raise ValueError("a dilated filter takes stride 1 only")


def max_operand_bytes(p, eb: int = 2) -> int:
    """Bytes of the largest operand tensor (activations, weights, output) of
    the dense problem ``p``: each must end below :data:`OOB_BASE`."""
    # A 3-D problem (DirectConvProblem3d) has a depth, its filter one too.
    d, kd, do = getattr(p, "D", 1), getattr(p, "KD", 1), getattr(p, "Do", 1)
    return max(
        eb * p.N * p.total_c * d * p.H * p.W,
        eb * p.total_c * p.total_k * kd * p.KH * p.KW,
        eb * p.N * p.total_k * do * p.Ho * p.Wo,
    )


#: The problem fields a forward or dgrad binary bakes in; N, H, W, C and K
#: are kernargs (``ConvArgs``).
BAKED_PROBLEM_FIELDS = (
    "KH",
    "KW",
    "PAD",
    "PAD_W",
    "stride",
    "dil_h",
    "dil_w",
    "groups",
    "dtype",
)

# Masked offsets are i32 byte offsets: the redirect target must be one.
assert 0 < OOB_BASE <= I32_MAX


def nchw_operand_bytes(spec, problem, eb: int = 2) -> Tuple[int, int]:
    """``(A, D)`` bytes of a forward or dgrad binary built from ``spec`` and
    launched on ``problem`` (the forward problem): forward ``X`` / ``Y``, dgrad
    ``dY`` / ``dX``. A ``depth_taps`` binary's X holds each channel once."""
    p = problem
    x = eb * p.N * p.total_c * p.H * p.W // getattr(spec, "depth_taps", 1)
    y = eb * p.N * p.total_k * p.Ho * p.Wo
    return (y, x) if spec.a_is_dy else (x, y)


def check_nchw_launch(spec, problem, *, a_bytes: int, d_bytes: int) -> None:
    """Host-side launch guard of a forward or dgrad binary built from ``spec``
    and launched on the runtime ``problem`` with the ``A_bytes`` / ``D_bytes``
    kernargs ``a_bytes`` / ``d_bytes``; ``ValueError`` with the reason when
    the launch is unsafe.

    The size kernargs must be exactly the bytes ``problem`` implies
    (:func:`nchw_operand_bytes`): larger defeats the hardware bounds check,
    smaller silently reads zeros, and the ``w_tail`` fix re-reads the element
    at ``A_bytes - 2`` as the last one of A (:func:`tail_end_load`).

    The binary takes N, H, W, C and K as kernargs, so the spec-time checks of
    ``spec.problem`` do not bound what is launched. ``problem`` must keep
    every :data:`BAKED_PROBLEM_FIELDS` value of ``spec.problem``, have
    positive extents, and pass ``spec``'s own validation with its runtime
    extents: the whole-run row alignment (``W % 8`` forward, ``Wo % 8``
    dgrad), the channel chunking, and every operand (plus the masked
    accesses' per-channel offset) ending below :data:`OOB_BASE`, which is
    below ``2**31`` -- so a masked access never lands inside a live tensor and
    no i32 byte offset wraps."""
    built = spec.problem
    for name in BAKED_PROBLEM_FIELDS:
        have, want = getattr(problem, name), getattr(built, name)
        if have != want:
            raise ValueError(
                f"launch problem {name} {have!r} differs from the binary's {want!r}"
            )
    p = problem
    check_positive(N=p.N, H=p.H, W=p.W, C=p.cpg, K=p.kpg, Ho=p.Ho, Wo=p.Wo)
    want_a, want_d = nchw_operand_bytes(spec, problem)
    for name, have, want in (
        ("A_bytes", a_bytes, want_a),
        ("D_bytes", d_bytes, want_d),
    ):
        if isinstance(have, bool) or not isinstance(have, int) or have != want:
            raise ValueError(f"{name} {have!r} != {want} implied by the problem")
    replace(spec, problem=problem).validate()


def mma_reason(
    target, arch: str, atom: str, tile: int, k: int, dtype: str
) -> Optional[str]:
    """Why ``target`` (the :class:`~rocke.core.arch.ArchTarget` of ``arch``)
    has no ``tile x tile x k`` MFMA ``atom`` with fp32 accumulation for the
    16-bit storage ``dtype``, or ``None``."""
    ab = "bf16" if dtype == "bf16" else "f16"
    if not target.mma.has_shape(
        a_dtype=ab, b_dtype=ab, c_dtype="fp32", m=tile, n=tile, k=k
    ):
        return f"missing mfma {atom} {ab} on {arch}"
    return None


def k32_mfma_reason(target, arch: str, dtype: str) -> Optional[str]:
    """Why ``target`` runs no :class:`K32Mfma` for the 16-bit ``dtype``: it
    has neither the 16x16x32 MFMA nor the 16x16x16 one the split takes (the
    reason names both atoms, as the C++ validator's does)."""
    if mma_reason(target, arch, "16x16x32", 16, 32, dtype) is None:
        return None
    if mma_reason(target, arch, "16x16x16", 16, 16, dtype) is None:
        return None
    ab = "bf16" if dtype == "bf16" else "f16"
    return f"missing mfma_f32_16x16x32_{ab} and mfma_f32_16x16x16_{ab} on {arch}"


def nchw_wgrad_arch_reason(arch: str) -> Optional[str]:
    """Why the native-NCHW wgrad kernels refuse ``arch``, or ``None``: they
    are validated on device on gfx950 and the archs :data:`NCHW_ARCH_ATOMS`
    ports the grids to (gfx942) only, so another arch that has the MFMAs and
    wave64 (e.g. gfx90a) is refused until it is."""
    if arch == "gfx950" or arch in NCHW_ARCH_ATOMS:
        return None
    ported = " and ".join(["gfx950", *sorted(NCHW_ARCH_ATOMS)])
    return f"native NCHW wgrad is validated on {ported} only (not {arch})"


class K32Mfma:
    """The ``16 x 16 x 32`` 16-bit MFMA of the native-NCHW wgrad kernels.

    ``v_mfma_f32_16x16x32_{f16,bf16}`` where ``arch`` has it (gfx950); else
    (gfx942) two ``v_mfma_f32_16x16x16`` over the halves of every lane's
    8-element fragments. Lane ``l`` of the K=32 atom holds the reduction rows
    ``8 * (l // 16) + i`` (``i < 8``), of the K=16 atom ``4 * (l // 16) + i``
    (``i < 4``): elements 0..3 of the A and B fragments are a K=16 operand
    pair over the rows ``8 * (l // 16) + 0..3``, elements 4..7 over ``+ 4..7``,
    so the two issues add every product of the K=32 one into the same
    ``4 x f32`` accumulator layout (the order of the fp32 additions differs).

    A fragment goes through :meth:`operand` (or :meth:`pack`) once, after its
    LDS read, and any number of MFMAs then take it; on the native atom both
    are the identity, so its emitted code is the K=32 kernel's.
    """

    def __init__(self, b: IRBuilder, arch: str, dtype: str):
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx(arch)
        why = k32_mfma_reason(target, arch, dtype)
        if why:
            raise ValueError(why)
        self.b = b
        self.io = _io_type(dtype)
        sfx = "bf16" if dtype == "bf16" else "f16"
        self.native = mma_reason(target, arch, "16x16x32", 16, 32, dtype) is None
        k = 32 if self.native else 16
        self._mfma = getattr(b, f"mfma_f32_16x16x{k}_{sfx}")

    def pack(self, elems):
        """The operand of 8 scalar fragment elements (reduction order)."""
        b = self.b
        if self.native:
            return b.vec_pack(list(elems), self.io)
        return b.vec_pack(list(elems[:4]), self.io), b.vec_pack(
            list(elems[4:]), self.io
        )

    def operand(self, v: Value):
        """The operand of an ``<8 x 16-bit>`` fragment: its halves as the two
        64-bit words of the vector, each bitcast to ``<4 x 16-bit>``."""
        if self.native:
            return v
        b = self.b
        words = b.vec_bitcast(v, VectorType(I64, 2))
        half = VectorType(self.io, 4)
        return tuple(b.bitcast(b.vec_extract(words, i), half) for i in range(2))

    def __call__(self, a, bv, acc: Value) -> Value:
        if self.native:
            return self._mfma(a, bv, acc)
        return self._mfma(a[1], bv[1], self._mfma(a[0], bv[0], acc))


class WideKMfma:
    """A K-packed 16-bit MFMA (``16x16x32`` or ``32x32x16``) of any ``arch``.

    ``atom`` itself where ``arch`` has it (gfx950); else (gfx942) two issues of
    the atom with half its reduction depth, over the halves of every lane's
    8-element fragments (:class:`K32Mfma` says why the sums are the same; the
    lanes of a 32x32 output tile split their rows alike).
    """

    def __init__(self, arch: str, atom: MfmaAtom):
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx(arch)
        why = [
            mma_reason(target, arch, f"{atom.m}x{atom.n}x{k}", atom.m, k, atom.dtype_in)
            for k in (atom.k, atom.k // 2)
        ]
        if all(why):
            raise ValueError(" and ".join(why))
        self.atom = atom
        self.half = why[0] and mfma_atom(atom.dtype_in, atom.m, atom.n, atom.k // 2)

    def emit(self, b: IRBuilder, a: Value, bv: Value, acc: Value) -> Value:
        """``acc`` plus the product of the ``<8 x 16-bit>`` fragments."""
        if not self.half:
            return self.atom.emit(b, a, bv, acc)

        def halves(v: Value):
            words = b.vec_bitcast(v, VectorType(I64, 2))
            half = VectorType(v.type.elem, 4)
            return [b.bitcast(b.vec_extract(words, i), half) for i in range(2)]

        for x, y in zip(halves(a), halves(bv)):
            acc = self.half.emit(b, x, y, acc)
        return acc


def ncdhw_arch_reason(arch: str) -> Optional[str]:
    """Why the native-NCDHW kernels refuse ``arch``, or ``None``: like the
    native-NCHW wgrad ones they are validated on gfx950 and the archs of
    :data:`NCHW_ARCH_ATOMS` only."""
    if arch == "gfx950" or arch in NCHW_ARCH_ATOMS:
        return None
    return " and ".join(["gfx950", *sorted(NCHW_ARCH_ATOMS)]) + " only"


def launch_arch_reason(
    target, wave_size: int, threads_per_block: int, lds_bytes: int
) -> Optional[str]:
    """Why ``target`` cannot launch a block of ``threads_per_block`` threads
    in waves of ``wave_size`` using ``lds_bytes`` of LDS, or ``None``: the
    arch checks every native-NCHW family runs after its own validation."""
    if wave_size != target.wave_size:
        return "wave size mismatch"
    if threads_per_block > target.max_threads_per_block:
        return "too many threads for arch"
    if not target.fits_lds(lds_bytes):
        return f"LDS {lds_bytes} B exceeds {target.lds_capacity_bytes} B"
    return None


def mfma_arch_reason(spec, arch: str) -> Optional[str]:
    """Why ``arch`` cannot run the already-validated :class:`NchwMfmaTiling`
    spec ``spec`` (its atom, wave size, block size or LDS), or ``None``."""
    from rocke.core.arch import ArchTarget

    target = ArchTarget.from_gfx(arch)
    return mma_reason(
        target, arch, spec.atom, spec.atom_tile, spec.atom_k, spec.problem.dtype
    ) or launch_arch_reason(
        target, spec.wave_size, spec.threads_per_block, spec.lds_bytes
    )


def is_valid_nchw_mfma_spec(spec, arch: str) -> Tuple[bool, str]:
    """``(ok, reason)`` of a forward or dgrad spec on ``arch``: the arch is
    known, ``spec.validate()`` passes, then :func:`mfma_arch_reason`."""
    from rocke.core.arch import ArchTarget

    try:
        ArchTarget.from_gfx(arch)
        spec.validate()
        why = mfma_arch_reason(spec, arch)
    except (ValueError, KeyError) as e:
        return False, str(e)
    return (False, why) if why else (True, "ok")


def tail_end_load(b: IRBuilder, dtype: str, rsrc: Value, nbytes: Value) -> Value:
    """``w_tail``: the buffer's last element, with a 2-byte load (in range).

    The range check of a multi-dword buffer load is per dword: the runs start
    at multiples of 8 columns, so with an odd width the run that ends the
    buffer has an odd count left, and the dword that holds the last element
    and the first one past the end reads zero -- the staged copy of the last
    element is zero, nothing else is lost. The kernels re-read it with this
    load after their epilogue, only in the workgroups whose tiles hold its
    products (a uniform branch; forward / dgrad walk the tiles in reverse so
    those run first, off the tail of the grid), and add them to their outputs
    (forward: Y, dgrad: dX, wgrad: their dW slice), the items by lane and the
    loads issued together. The main loop is the plain one; the fix reads no
    per-thread value from before it (the lane is ``lane_id``), which keeps
    what the main loop holds in registers as without it.
    """
    off = b.sub(nbytes, b.const_i32(2))
    if dtype == "bf16":
        return b.buffer_load_bf16(rsrc, off, b.const_i32(0))
    return b.buffer_load_f16(rsrc, off, b.const_i32(0))


def load_elem(b: IRBuilder, dtype: str, rsrc: Value, off: Value, soff: Value) -> Value:
    """One 16-bit element at byte offset ``off`` (2-byte aligned)."""
    if dtype == "bf16":
        return b.buffer_load_bf16(rsrc, off, soff)
    return b.buffer_load_f16(rsrc, off, soff)


def tail_has(b: IRBuilder, base: Value, size: int, count: Value) -> Value:
    """Whether the tile ``base .. base + size - 1`` holds index ``count - 1``."""
    last = b.sub(count, b.const_i32(1))
    return b.land(b.cmp_le(base, last), b.cmp_lt(last, b.add(base, b.const_i32(size))))


def tail_in(b: IRBuilder, x: Value, n: Value) -> Value:
    """``0 <= x < n`` (``n`` a Value or an int)."""
    if isinstance(n, int):
        n = b.const_i32(n)
    return b.land(b.cmp_ge(x, b.const_i32(0)), b.cmp_lt(x, n))


class WideHalo:
    """The wide-halo geometry of the dgrad and wgrad specs (a mixin; a
    subclass carries ``halo_l`` / ``halo_r``, the window's columns left and
    right of the tile): a halo past :data:`ALIGN` columns is staged as whole
    ``ALIGN``-column runs, and the window starts :attr:`col_lead` columns
    into the far left run. The C++ twin is ``wide_halo_of``."""

    @property
    def wide_halo(self) -> bool:
        """A halo past 8 columns: whole 8-column halo runs."""
        return max(self.halo_l, self.halo_r) > ALIGN

    @property
    def halo_runs(self) -> Tuple[int, int]:
        return ceil_div(self.halo_l, ALIGN), ceil_div(self.halo_r, ALIGN)

    @property
    def col_lead(self) -> int:
        """LDS columns before window column 0 (the far left run's slack)."""
        return ALIGN * self.halo_runs[0] - self.halo_l if self.wide_halo else 0


def volume_image(
    b: IRBuilder, img: Value, planes: Value, n_stride: Value, plane: Value
) -> Value:
    """Element offset of image ``img`` = plane ``img % planes`` of volume
    ``img / planes`` in an NCDHW tensor, whose channels hold their ``planes``
    planes of ``plane`` elements one after the other (``n_stride`` =
    channels * ``plane``, one image's elements)."""
    vol = b.div(img, planes)
    d = b.sub(img, b.mul(vol, planes))
    return b.add(b.mul(b.mul(vol, planes), n_stride), b.mul(d, plane))


class NchwMfmaTiling:
    """Derived MFMA tiling of the forward and dgrad specs (a mixin for their
    frozen dataclasses). A subclass names its output-channel tile through
    :attr:`m_tiles_total` and carries ``atom``, ``wave_size``, ``tile_i``,
    ``tile_j``, ``ck``, ``waves_m``, ``waves_n`` and ``lds_pad``."""

    #: Whether A (the operand the ``w_tail`` fix re-reads) is ``dY``: the
    #: dgrad's; the forward's is ``X``.
    a_is_dy = False

    @property
    def S(self) -> int:
        return self.problem.stride

    @property
    def atom_tile(self) -> int:
        return ATOMS[self.atom][0]

    @property
    def atom_k(self) -> int:
        return ATOMS[self.atom][1]

    @property
    def frag(self) -> int:
        return ATOMS[self.atom][2]

    @property
    def acc_per_lane(self) -> int:
        return self.atom_tile * self.atom_tile // self.wave_size

    @property
    def n_col_blocks(self) -> int:
        return self.tile_j // self.atom_tile

    @property
    def m_tiles_total(self) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    @property
    def m_tiles_per_wave(self) -> int:
        return self.m_tiles_total // self.waves_m

    @property
    def rows_per_wave(self) -> int:
        return self.tile_i // self.waves_n

    @property
    def k_atoms(self) -> int:
        return self.ck // self.atom_k

    @property
    def threads_per_block(self) -> int:
        return self.waves_m * self.waves_n * self.wave_size

    @property
    def c_stride(self) -> int:
        return self.ck + self.lds_pad

    @staticmethod
    def _halo_vec(h: int) -> int:
        return halo_vec(h)

    def check_tiling(self, m_name: str, m_tile: int) -> Tuple[int, int]:
        """The tile / wave / chunk checks both families run once the problem
        guards pass, in their shared order; ``m_name`` / ``m_tile`` is the
        output-channel tile (``tile_k`` forward, ``tile_c`` dgrad). Returns
        ``(atom_tile, atom_k)``."""
        check_positive(
            tile_i=self.tile_i,
            tile_j=self.tile_j,
            **{m_name: m_tile},
            ck=self.ck,
            waves_m=self.waves_m,
            waves_n=self.waves_n,
            wave_size=self.wave_size,
        )
        if self.atom not in ATOMS:
            raise ValueError(f"unknown atom {self.atom!r}")
        t = self.atom_tile
        if self.tile_j % t or self.tile_j % ALIGN:
            raise ValueError(f"tile_j must be a multiple of {t} and {ALIGN}")
        if m_tile % t:
            raise ValueError(f"{m_name} must be a multiple of {t}")
        if self.m_tiles_total % self.waves_m:
            raise ValueError(f"{m_name} / atom not divisible by waves_m")
        if self.tile_i % self.waves_n:
            raise ValueError("tile_i not divisible by waves_n")
        if self.ck % self.atom_k or self.ck % ALIGN:
            raise ValueError(f"ck must be a multiple of {self.atom_k} and {ALIGN}")
        if self.stage_group not in (1, 2, 4, 8) or self.ck % self.stage_group:
            raise ValueError("stage_group must be 1/2/4/8 and divide ck")
        if self.lds_pad < 0 or self.lds_pad % ALIGN:
            raise ValueError(f"lds_pad must be a non-negative multiple of {ALIGN}")
        return t, self.atom_k


class NchwStageEmitter:
    """The IR the forward and dgrad builders share: X / W LDS staging (unit
    passes, row decode, W fragment-slot metadata, the prefetching loads and
    their commit to LDS), the LDS fragment reads, the MFMA and the channel
    chunk loop. The C++ twin is ``rocke_dnchw::NchwStage``.

    ``spec`` is a validated :class:`NchwMfmaTiling`; the builder owns the
    window layout (which X units exist and where they land in LDS), the tap
    order of its MFMA chain and the epilogue. "X" is the staged activation
    operand (``X`` forward, ``dY`` dgrad) and ``M`` the output-channel
    dimension (``K`` forward, ``C`` dgrad); the reduction runs over the other.
    """

    EB = 2

    def __init__(
        self,
        b: IRBuilder,
        spec: NchwMfmaTiling,
        *,
        tid: Value,
        c0: Value,
        c1: Value,
        c_eb: Value,
        oob: Value,
        x_rsrc: Value,
        w_rsrc: Value,
        X_smem: Value,
        W_smem: Value,
        x_stride: Value,
    ) -> None:
        self.b = b
        self.spec = spec
        self.dtype = spec.problem.dtype
        self.io = _io_type(self.dtype)
        self.tid, self.c0, self.c1, self.c_eb, self.oob = tid, c0, c1, c_eb, oob
        self.x_rsrc, self.w_rsrc = x_rsrc, w_rsrc
        self.X_smem, self.W_smem = X_smem, W_smem
        # Elements between consecutive reduction channels of the X operand.
        self.x_stride = x_stride
        self.x_units: list[tuple] = []
        self.w_meta: list[tuple] = []
        self.x_chunk_bytes: Optional[Value] = None
        self.w_chunk_bytes: Optional[Value] = None
        # Tails, set by a builder that has them (dgrad). ``x_rem`` (w_tail):
        # per X unit, the row's columns left from its first load column; the
        # commit zeroes the elements at or past it. ``x_grp`` / ``w_red_in``
        # (c_tail / c_mask): per X unit its channel group, per W slot its
        # first chunk-relative reduction channel; the loads of channels at or
        # past the reduction extent take the out-of-bounds offset (c_mask:
        # every X channel load on its own).
        self.x_rem: Optional[list] = None
        self.x_grp: Optional[list] = None
        self.w_red_in: Optional[list] = None
        self.c_mask = False
        # W source form (stage_w / stage_w_rows / stage_w_runs): "frag" a
        # repacked [M][KH][KW][R] filter, one fragment load per slot; "rows" /
        # "runs" the graph's own filter (w_kcyx), see those methods. ``w_dsts``
        # holds, per W unit of those, the LDS slots it commits to.
        self.w_mode = "frag"
        self.w_dsts: list = []
        self.w_row_step: Optional[list] = None
        # "rows" form with c_mask: mask every row of a unit on its own (the
        # reduction extent is no multiple of FRAG).
        self.w_row_mask = False

    # ---- staging metadata ---------------------------------------------------
    def unit_passes(self, n_units: int):
        """``(u, in_tile)`` per pass of the block over ``n_units`` units;
        ``in_tile`` is None when every pass is full."""
        b, threads = self.b, self.spec.threads_per_block
        out = []
        for j in range(ceil_div(n_units, threads)):
            u = b.add(self.tid, b.const_i32(j * threads)) if j else self.tid
            in_tile = b.cmp_lt(u, b.const_i32(n_units)) if n_units % threads else None
            out.append((u, in_tile))
        return out

    def row_meta(self, u, n_inner, *, row0, h_bound, img, row_w, bands=None):
        """Split ``u`` = (channel group, window row, inner) with inner fastest;
        returns ``(inner, row, group, ok_h, src)``, ``src`` the element offset
        of the group's first channel at window row ``row``. ``bands`` =
        ``(tile_i, dil_h)`` stages a dilated filter's row bands: window row
        ``row`` is input row ``row0 + (row // tile_i) * dil_h + row % tile_i``."""
        b, c0 = self.b, self.c0
        lds_h, g = self.spec.lds_h, self.spec.stage_group
        inner = b.mod(u, b.const_i32(n_inner)) if n_inner > 1 else c0
        rest = b.div(u, b.const_i32(n_inner)) if n_inner > 1 else u
        row = b.mod(rest, b.const_i32(lds_h))
        grp = b.div(rest, b.const_i32(lds_h))
        if bands is not None:
            # Band row // TI (filter row) of the dilated filter, row % TI in it.
            ti, dh = bands
            band = b.div(row, b.const_i32(ti)) if ti > 1 else row
            h = b.add(row0, b.mul(band, b.const_i32(dh)))
            if ti > 1:
                h = b.add(h, b.mod(row, b.const_i32(ti)))
        else:
            h = b.add(row0, row)
        ok_h = b.land(b.cmp_ge(h, c0), b.cmp_lt(h, h_bound))
        ch0 = b.mul(grp, b.const_i32(g))
        src = b.add(b.add(img, b.mul(ch0, self.x_stride)), b.mul(h, row_w))
        return inner, row, grp, ok_h, src

    def stage_w(
        self,
        m_base: Value,
        m_total: Value,
        red_total: Value,
        *,
        m_row_off: Optional[Value] = None,
        red_in: Optional[list] = None,
        flip: bool = False,
    ) -> None:
        """W fragment-slot metadata: slot ``g`` holds lane ``g % WAVE``'s
        ``FRAG`` reduction channels of (tap, m tile, k atom); the source is
        ``[M][KH][KW][R]`` (R the reduction dimension, ``red_total`` its
        stride). ``m_row_off`` (grouped) offsets the source row by the group's
        first output channel; ``red_in`` collects each slot's first
        chunk-relative reduction channel (the channel-tail masks). ``flip``
        reads tap ``(r, s)`` from source tap ``(KH-1-r, KW-1-s)`` (the filter
        rotated by 180 degrees)."""
        b, sp = self.b, self.spec
        THREADS, WAVE = sp.threads_per_block, sp.wave_size
        KATOMS, M_TILES = sp.k_atoms, sp.m_tiles_total
        AT, AK, FRAG = sp.atom_tile, sp.atom_k, sp.frag
        N_TAPS = sp.problem.KH * sp.problem.KW
        W_SLOTS = N_TAPS * M_TILES * KATOMS * WAVE
        for j in range(ceil_div(W_SLOTS, THREADS)):
            g = b.add(self.tid, b.const_i32(j * THREADS))
            g_lane = b.mod(g, b.const_i32(WAVE))
            rest = b.div(g, b.const_i32(WAVE))
            katom = b.mod(rest, b.const_i32(KATOMS))
            rest2 = b.div(rest, b.const_i32(KATOMS))
            m_tile = b.mod(rest2, b.const_i32(M_TILES))
            tap = b.div(rest2, b.const_i32(M_TILES))
            m_out = b.add(
                m_base,
                b.add(b.mul(m_tile, b.const_i32(AT)), b.mod(g_lane, b.const_i32(AT))),
            )
            r_in = b.add(
                b.mul(katom, b.const_i32(AK)),
                b.mul(b.div(g_lane, b.const_i32(AT)), b.const_i32(FRAG)),
            )
            if red_in is not None:
                red_in.append(r_in)
            valid = b.cmp_lt(m_out, m_total)
            lds_idx = b.mul(g, b.const_i32(FRAG))
            if W_SLOTS % THREADS:
                in_tile = b.cmp_lt(g, b.const_i32(W_SLOTS))
                valid = b.land(valid, in_tile)
                lds_idx = b.select(in_tile, lds_idx, b.const_i32(sp.lds_w_elems))
            m_row = b.add(m_row_off, m_out) if m_row_off is not None else m_out
            m_taps = b.mul(m_row, b.const_i32(N_TAPS))
            if flip:
                tap = b.sub(b.const_i32(N_TAPS - 1), tap)
            elems = b.add(b.mul(b.add(m_taps, tap), red_total), r_in)
            self.w_meta.append(
                (b.select(valid, b.mul(elems, self.c_eb), self.oob), lds_idx)
            )
        # Byte step of one chunk along the reduction, in each operand: emitted
        # once, so a builder that stages a later tile from inside a branch
        # reuses the values of the first call.
        if self.x_chunk_bytes is None:
            CK = sp.ck
            self.x_chunk_bytes = b.mul(b.mul(b.const_i32(CK), self.x_stride), self.c_eb)
            self.w_chunk_bytes = b.const_i32(CK * self.EB)

    def stage_w_rows(
        self,
        m_base: Value,
        m_total: Value,
        *,
        row_off: Optional[Value] = None,
        red_in: Optional[list] = None,
        flip: bool = False,
    ) -> None:
        """W metadata of a ``[R][M][KH][KW]`` source read in place (``w_kcyx``:
        the dgrad's KCYX filter, or the forward's filter seen from the
        transposed problem): a unit is ``FRAG`` consecutive reduction rows of
        the chunk times one 8-element run of the tile's contiguous ``m_tile *
        taps`` span, ``FRAG`` 16-byte loads transposed in registers into the
        fragments of its 8 (m, tap) positions. ``row_off`` (grouped) is the
        group's first source row; ``flip`` as in :meth:`stage_w`.
        ``M * KH * KW`` must be a multiple of 8 (aligned rows)."""
        b, sp = self.b, self.spec
        WAVE = sp.wave_size
        KATOMS, M_TILES = sp.k_atoms, sp.m_tiles_total
        AT, AK, FRAG = sp.atom_tile, sp.atom_k, sp.frag
        N_TAPS = sp.problem.KH * sp.problem.KW
        VR = M_TILES * AT * N_TAPS // ALIGN
        UNITS = (sp.ck // FRAG) * VR
        fill = not self.w_dsts
        self.w_mode = "rows"
        span = b.mul(m_total, b.const_i32(N_TAPS))
        for u, in_tile in self.unit_passes(UNITS):
            v = b.mod(u, b.const_i32(VR))
            r0 = b.mul(b.div(u, b.const_i32(VR)), b.const_i32(FRAG))
            if red_in is not None:
                red_in.append(r0)
            pos = b.add(
                b.mul(m_base, b.const_i32(N_TAPS)), b.mul(v, b.const_i32(ALIGN))
            )
            valid = b.cmp_lt(pos, span)
            if in_tile is not None:
                valid = b.land(valid, in_tile)
            row = b.add(row_off, r0) if row_off is not None else r0
            elems = b.add(b.mul(row, span), pos)
            self.w_meta.append(
                (b.select(valid, b.mul(elems, self.c_eb), self.oob), None)
            )
            if not fill:
                continue
            # Position e: m = (8v + e) // taps, tap (8v + e) % taps; rows
            # r0 .. r0 + FRAG - 1 are one fragment (lane_hi, k atom).
            katom = b.div(r0, b.const_i32(AK))
            lane_hi = b.div(b.mod(r0, b.const_i32(AK)), b.const_i32(FRAG))
            dsts = []
            for e in range(ALIGN):
                q = b.add(b.mul(v, b.const_i32(ALIGN)), b.const_i32(e))
                m_l = b.div(q, b.const_i32(N_TAPS))
                tap = b.mod(q, b.const_i32(N_TAPS))
                if flip:
                    tap = b.sub(b.const_i32(N_TAPS - 1), tap)
                m_tile = b.div(m_l, b.const_i32(AT))
                g_lane = b.add(
                    b.mod(m_l, b.const_i32(AT)), b.mul(lane_hi, b.const_i32(AT))
                )
                slot = b.add(b.mul(tap, b.const_i32(M_TILES)), m_tile)
                slot = b.add(b.mul(slot, b.const_i32(KATOMS)), katom)
                d = b.mul(
                    b.add(b.mul(slot, b.const_i32(WAVE)), g_lane), b.const_i32(FRAG)
                )
                if in_tile is not None:
                    d = b.select(in_tile, d, b.const_i32(sp.lds_w_elems))
                dsts.append(d)
            self.w_dsts.append(dsts)
        if self.x_chunk_bytes is None:
            CK = sp.ck
            self.x_chunk_bytes = b.mul(b.mul(b.const_i32(CK), self.x_stride), self.c_eb)
            self.w_chunk_bytes = b.mul(b.const_i32(CK * N_TAPS * self.EB), m_total)
        if self.w_row_step is None:
            self.w_row_step = [None] + [
                b.mul(m_total, b.const_i32(i * N_TAPS * self.EB))
                for i in range(1, FRAG)
            ]

    def stage_w_runs(
        self,
        m_base: Value,
        m_total: Value,
        red_total: Value,
        *,
        m_row_off: Optional[Value] = None,
        red_in: Optional[list] = None,
        c_mask: bool = False,
    ) -> None:
        """W metadata of an ``[M][R][KH][KW]`` source read in place (``w_kcyx``:
        the forward's KCYX filter): a unit is one lane's ``FRAG`` reduction
        channels of (m tile, k atom) over every tap -- a contiguous run of
        ``FRAG * taps`` elements, ``taps`` FRAG-wide loads -- committed as one
        fragment per tap. ``c_mask``: the run is read element by element
        (2-byte loads), the channels at or past the reduction extent taking
        the out-of-bounds offset."""
        b, sp = self.b, self.spec
        WAVE = sp.wave_size
        KATOMS = sp.k_atoms
        AT, AK, FRAG = sp.atom_tile, sp.atom_k, sp.frag
        N_TAPS = sp.problem.KH * sp.problem.KW
        UNITS = sp.m_tiles_total * KATOMS * WAVE
        fill = not self.w_dsts
        self.w_mode = "runs_cm" if c_mask else "runs"
        for u, in_tile in self.unit_passes(UNITS):
            g_lane = b.mod(u, b.const_i32(WAVE))
            rest = b.div(u, b.const_i32(WAVE))
            katom = b.mod(rest, b.const_i32(KATOMS))
            m_tile = b.div(rest, b.const_i32(KATOMS))
            m_out = b.add(
                m_base,
                b.add(b.mul(m_tile, b.const_i32(AT)), b.mod(g_lane, b.const_i32(AT))),
            )
            r_in = b.add(
                b.mul(katom, b.const_i32(AK)),
                b.mul(b.div(g_lane, b.const_i32(AT)), b.const_i32(FRAG)),
            )
            if red_in is not None:
                red_in.append(r_in)
            valid = b.cmp_lt(m_out, m_total)
            if in_tile is not None:
                valid = b.land(valid, in_tile)
            if fill:
                # LDS slot of tap t: fragment slot (t, m tile, k atom, lane).
                dsts = [
                    (
                        b.mul(b.add(u, b.const_i32(t * UNITS)), b.const_i32(FRAG))
                        if t
                        else b.mul(u, b.const_i32(FRAG))
                    )
                    for t in range(N_TAPS)
                ]
                if in_tile is not None:
                    dump = b.const_i32(sp.lds_w_elems)
                    dsts = [b.select(in_tile, d, dump) for d in dsts]
                self.w_dsts.append(dsts)
            m_row = b.add(m_row_off, m_out) if m_row_off is not None else m_out
            elems = b.mul(b.add(b.mul(m_row, red_total), r_in), b.const_i32(N_TAPS))
            self.w_meta.append(
                (b.select(valid, b.mul(elems, self.c_eb), self.oob), None)
            )
        if self.x_chunk_bytes is None:
            CK = sp.ck
            self.x_chunk_bytes = b.mul(b.mul(b.const_i32(CK), self.x_stride), self.c_eb)
            self.w_chunk_bytes = b.const_i32(CK * N_TAPS * self.EB)

    def w_thunks(self, w_offs, cw: Value, left: Optional[Value] = None) -> list:
        """The W loads of one chunk as deferred emitters, in issue order (the
        form :attr:`w_mode` says); ``w_offs`` the units' (masked) offsets,
        ``cw`` the chunk's byte offset, ``left`` the reduction channels left
        from the chunk's first one (``runs_cm``)."""
        b, dtype, c0 = self.b, self.dtype, self.c0
        FRAG, EB = self.spec.frag, self.EB
        mode = self.w_mode
        if mode == "frag":
            return [
                (
                    lambda off=off: _buf_load_vN(
                        b, dtype, self.w_rsrc, b.add(off, cw), c0, FRAG // 2
                    )
                )
                for off in w_offs
            ]
        if mode == "rows":
            step = self.w_row_step

            def row_load(ui, off, i):
                if i and self.w_row_mask:
                    keep = b.cmp_lt(b.add(self.w_red_in[ui], b.const_i32(i)), left)
                    off = b.select(keep, off, self.oob)
                a = b.add(b.add(off, cw), step[i]) if i else b.add(off, cw)
                return _buf_load_vN(b, dtype, self.w_rsrc, a, c0, ALIGN // 2)

            return [
                (lambda ui=ui, off=off, i=i: row_load(ui, off, i))
                for ui, off in enumerate(w_offs)
                for i in range(FRAG)
            ]
        N_TAPS = self.spec.problem.KH * self.spec.problem.KW
        if mode == "runs":
            return [
                (
                    lambda off=off, t=t: _buf_load_vN(
                        b,
                        dtype,
                        self.w_rsrc,
                        (
                            b.add(b.add(off, cw), b.const_i32(t * FRAG * EB))
                            if t
                            else b.add(off, cw)
                        ),
                        c0,
                        FRAG // 2,
                    )
                )
                for off in w_offs
                for t in range(N_TAPS)
            ]
        # runs_cm: channel c of a unit out of bounds (zero) at or past ``left``.
        out = []
        for ui, off in enumerate(w_offs):
            for c in range(FRAG):
                o_c = off
                if c:
                    keep = b.cmp_lt(b.add(self.w_red_in[ui], b.const_i32(c)), left)
                    o_c = b.select(keep, off, self.oob)
                for t in range(N_TAPS):
                    out.append(
                        lambda o_c=o_c, c=c, t=t: load_elem(
                            b,
                            dtype,
                            self.w_rsrc,
                            (
                                b.add(
                                    b.add(o_c, cw), b.const_i32((c * N_TAPS + t) * EB)
                                )
                                if c or t
                                else b.add(o_c, cw)
                            ),
                            c0,
                        )
                    )
        return out

    def commit_w(self, ws, w_meta=None) -> None:
        """Store one chunk's W loads to LDS (the form :attr:`w_mode` says).
        ``w_meta``: the slots of the first staged tile (a builder that stages
        a later tile from inside a branch keeps those), default
        :attr:`w_meta`. The ``rows`` / ``runs`` slots do not depend on the
        tile and are those of the first call."""
        b, c0, io = self.b, self.c0, self.io
        FRAG = self.spec.frag
        mode = self.w_mode
        if mode == "frag":
            for (_, lds_idx), v in zip(self.w_meta if w_meta is None else w_meta, ws):
                b.smem_store_vN(self.W_smem, [c0, lds_idx], v, FRAG)
            return
        if mode == "rows":
            # Position e of the FRAG rows -> one fragment (its channels the rows).
            for ui, dsts in enumerate(self.w_dsts):
                rows_v = ws[ui * FRAG : (ui + 1) * FRAG]
                for e, d in enumerate(dsts):
                    vals = [b.vec_extract(rv, e) for rv in rows_v]
                    b.smem_store_vN(self.W_smem, [c0, d], b.vec_pack(vals, io), FRAG)
            return
        N_TAPS = self.spec.problem.KH * self.spec.problem.KW
        if mode == "runs":
            # Run element c * taps + t -> the fragment of tap t, channel c.
            for ui, dsts in enumerate(self.w_dsts):
                run = ws[ui * N_TAPS : (ui + 1) * N_TAPS]
                for t, d in enumerate(dsts):
                    vals = []
                    for c in range(FRAG):
                        e = c * N_TAPS + t
                        vals.append(b.vec_extract(run[e // FRAG], e % FRAG))
                    b.smem_store_vN(self.W_smem, [c0, d], b.vec_pack(vals, io), FRAG)
            return
        # runs_cm: one element per (channel c, tap t).
        per = FRAG * N_TAPS
        for ui, dsts in enumerate(self.w_dsts):
            run = ws[ui * per : (ui + 1) * per]
            for t, d in enumerate(dsts):
                vals = [run[c * N_TAPS + t] for c in range(FRAG)]
                b.smem_store_vN(self.W_smem, [c0, d], b.vec_pack(vals, io), FRAG)

    # ---- prefetch and commit ------------------------------------------------
    def issue_loads(self, cx: Value, cw: Value, ch=None, red_total=None):
        """The global loads of one chunk: ``G`` runs per X unit, one fragment
        per W slot; ``cx`` / ``cw`` are the chunk's byte offsets. With the
        channel tails, ``ch`` is the chunk and ``red_total`` the reduction
        extent: groups / fragments at or past it read zero."""
        b, dtype, c0 = self.b, self.dtype, self.c0
        G, EB, FRAG = self.spec.stage_group, self.EB, self.spec.frag
        oob = self.oob
        x_offs = [u[0] for u in self.x_units]
        w_offs = [m[0] for m in self.w_meta]
        x_keep = None
        if ch is not None:
            # Channels left from this chunk's first one.
            left = b.sub(red_total, b.mul(ch, b.const_i32(self.spec.ck)))
            if self.c_mask:
                # Per channel load: channel grp*G + e of the chunk.
                x_keep = []
                for grp in self.x_grp:
                    cc = b.mul(grp, b.const_i32(G)) if G > 1 else grp
                    x_keep.append(
                        [
                            b.cmp_lt(b.add(cc, b.const_i32(e)) if e else cc, left)
                            for e in range(G)
                        ]
                    )
            else:
                g_left = b.div(left, b.const_i32(G)) if G > 1 else left
                x_offs = [
                    b.select(b.cmp_lt(grp, g_left), o, oob)
                    for o, grp in zip(x_offs, self.x_grp)
                ]
            w_offs = [
                b.select(b.cmp_lt(ri, left), o, oob)
                for o, ri in zip(w_offs, self.w_red_in)
            ]
        xs = []
        for ui, (u_off, unit) in enumerate(zip(x_offs, self.x_units)):
            width = unit[3]
            for e in range(G):
                off = u_off
                if x_keep is not None:
                    off = b.select(x_keep[ui][e], u_off, oob)
                a = (
                    b.add(off, b.add(cx, b.mul(self.x_stride, b.const_i32(e * EB))))
                    if e
                    else b.add(off, cx)
                )
                if width == 1:
                    v = (
                        b.buffer_load_bf16(self.x_rsrc, a, c0)
                        if dtype == "bf16"
                        else b.buffer_load_f16(self.x_rsrc, a, c0)
                    )
                    v = b.vec_pack([v], self.io)
                else:
                    v = _buf_load_vN(b, dtype, self.x_rsrc, a, c0, width // 2)
                xs.append(v)
        ws = [f() for f in self.w_thunks(w_offs, cw, left if ch is not None else None)]
        return xs, ws

    def commit(self, xs, ws) -> None:
        """Store one chunk's loads to LDS: X as ``G``-wide channel vectors at
        each unit's destinations, W fragments at their slots."""
        b, c0, io = self.b, self.c0, self.io
        G, FRAG = self.spec.stage_group, self.spec.frag
        x_rem = self.x_rem
        i = 0
        if x_rem is not None:
            zero = b.vec_extract(b.zero_vec(io, 2), 0)
        for ui, (_off, elems, dsts, _width) in enumerate(self.x_units):
            runs = xs[i : i + G]
            i += G
            for e, d in zip(elems, dsts):
                vals = [b.vec_extract(r, e) for r in runs]
                if x_rem is not None:
                    # Row column (first load column + e) at or past the row
                    # end: zero.
                    keep = b.cmp_lt(b.const_i32(e), x_rem[ui])
                    vals = [b.select(keep, v, zero) for v in vals]
                if G == 1:
                    b.smem_store_vN(self.X_smem, [c0, d], vals[0], 1)
                else:
                    b.smem_store_vN(self.X_smem, [c0, d], b.vec_pack(vals, io), G)
        self.commit_w(ws)

    # ---- LDS reads and MFMA -------------------------------------------------
    def read_bases(
        self, wave_m, wave_n, lane, lane_col, lane_hi, x_row_elems: int, x_lead: int = 0
    ):
        """``(x_base, w_base)``: a lane's first X / W fragment element.
        ``x_row_elems`` is the window positions one wave's rows span;
        ``x_lead`` the elements the X window starts into the LDS buffer."""
        b, sp = self.b, self.spec
        FRAG = sp.frag
        x_base = b.add(
            b.mul(
                b.add(b.mul(wave_n, b.const_i32(x_row_elems)), lane_col),
                b.const_i32(sp.c_stride),
            ),
            b.mul(lane_hi, b.const_i32(FRAG)),
        )
        if x_lead:
            x_base = b.add(x_base, b.const_i32(x_lead))
        w_base = b.add(
            b.mul(
                wave_m,
                b.const_i32(sp.m_tiles_per_wave * sp.k_atoms * sp.wave_size * FRAG),
            ),
            b.mul(lane, b.const_i32(FRAG)),
        )
        self.x_base, self.w_base = x_base, w_base
        return x_base, w_base

    def read_w(self, tap: int, mt: int, katom: int) -> Value:
        sp = self.spec
        off = (
            ((tap * sp.m_tiles_total + mt) * sp.k_atoms + katom)
            * sp.wave_size
            * sp.frag
        )
        return self._read(self.W_smem, self.w_base, off)

    def read_x(self, off: int) -> Value:
        """The X fragment ``off`` elements past the lane's base."""
        return self._read(self.X_smem, self.x_base, off)

    def _read(self, smem, base, off: int) -> Value:
        b = self.b
        return b.smem_load_vN(
            smem,
            self.c0,
            b.add(base, b.const_i32(off)),
            dtype=self.io,
            n=self.spec.frag,
        )

    def mfma(self, a: Value, bv: Value, acc: Value) -> Value:
        b = self.b
        kind = "bf16" if self.dtype == "bf16" else "f16"
        return getattr(b, f"mfma_f32_{self.spec.atom}_{kind}")(a, bv, acc)

    # ---- channel chunk loop -------------------------------------------------
    def chunk_loop(
        self,
        n_acc: int,
        red_total: Value,
        emit_mfmas,
        *,
        iv_name: str,
        pin_prefetch=False,
        c_tail=False,
        split=None,
    ) -> list[Value]:
        """The reduction loop over ``ck``-deep chunks: chunk ``c`` is committed
        to LDS while chunk ``c + 1``'s loads are in flight, then
        ``emit_mfmas(accs)`` updates the ``n_acc`` accumulators in place.
        ``c_tail``: ``ceil(red_total / ck)`` chunks, the loads past
        ``red_total`` masked (:meth:`issue_loads`). ``split`` = ``(index,
        count)``: only the ``index``-th of ``count`` equal runs of the chunks
        (``c_tail``: rounded up). Returns the final accumulators."""
        b, c0, c1 = self.b, self.c0, self.c1
        CK = self.spec.ck
        red = red_total if c_tail else None
        first = c0
        if split is None:
            xs0, ws0 = self.issue_loads(c0, c0, c0 if c_tail else None, red)
        else:
            per = CK * split[1]
            n_split = b.div(
                b.add(red_total, b.const_i32(per - 1)) if c_tail else red_total,
                b.const_i32(per),
            )
            first = b.mul(split[0], n_split)
            xs0, ws0 = self.issue_loads(
                b.mul(first, self.x_chunk_bytes),
                b.mul(first, self.w_chunk_bytes),
                first if c_tail else None,
                red,
            )
        n_x = len(xs0)
        zero = b.zero_vec_f32(self.spec.acc_per_lane)
        iter_args = [(f"acc{i}", zero) for i in range(n_acc)]
        iter_args += [(f"xs{i}", v) for i, v in enumerate(xs0)]
        iter_args += [(f"ws{i}", v) for i, v in enumerate(ws0)]
        if split is not None:
            n_chunks = n_split
        elif c_tail:
            n_chunks = b.div(b.add(red_total, b.const_i32(CK - 1)), b.const_i32(CK))
        else:
            n_chunks = b.smax(b.div(red_total, b.const_i32(CK)), c1)
        loop = b.scf_for_iter(
            c0, n_chunks, c1, iter_args, iv_name=iv_name, elide_trailing_barrier=False
        )
        with loop as (iv, carried):
            accs = list(carried[:n_acc])
            xs = list(carried[n_acc : n_acc + n_x])
            ws = list(carried[n_acc + n_x :])
            b.sync(fence="workgroup")
            self.commit(xs, ws)
            b.sync(fence="workgroup")
            nxt = b.add(iv if split is None else b.add(first, iv), c1)
            xs_n, ws_n = self.issue_loads(
                b.mul(nxt, self.x_chunk_bytes),
                b.mul(nxt, self.w_chunk_bytes),
                nxt if c_tail else None,
                red,
            )
            if pin_prefetch:
                b.sched_barrier(0)
            emit_mfmas(accs)
            b.scf_yield(*accs, *xs_n, *ws_n)
        return list(loop.results[:n_acc])
