# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared dataclasses, descriptors, and MFMA helpers for implicit-GEMM conv.

Internal module (underscore-prefixed).  External callers should import from
:mod:`kernels.common.conv_implicit_gemm` (forward) or
:mod:`kernels.common.conv_implicit_gemm_wgrad` (backward-weight) —
both re-export everything they consume from here.

What lives here
---------------
* :class:`ConvDataSpec`, :class:`ConvProblem`, :class:`ConvAccumulatorEpilogue`
  — problem / dtype / epilogue dataclasses shared by both directions.
* :func:`make_a_descriptor` — coordinate-transform DAG for the NHWC input
  tensor; identical for forward and wgrad (both read the same activation
  tensor).
* ``_ir_dtype``, ``_DTYPE_TO_IR`` — dtype helpers.
* MFMA-body helpers: ``_emit_mfma``, ``_emit_smem_load``,
  ``_emit_frag_smem_load``, ``_apply_accumulator_epilogue``,
  ``_choose_load_vec_for`` — the LDS-load + MFMA emission plumbing reused by
  both the forward and wgrad K-loop bodies.
* Wavelet pipeline helpers: :func:`compute_wavelet_epi_barriers`,
  :func:`build_wavelet_loaders`, :func:`emit_wavelet_kloop` — shared by
  forward, wgrad, and dgrad wavelet (gfx1250/WMMA) K-loop emission.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from rocke.core.dtypes import normalize_dtype
from rocke.core.ir import (
    BF16,
    F16,
    F32,
    I32,
    I64,
    TF32,
    IRBuilder,
    Type,
    Value,
    VectorType,
)
from rocke.helpers.io import smem_load_fragment
from rocke.helpers.magic_division import do_magic_division_dynamic
from rocke.helpers.spec import choose_load_vec
from rocke.helpers.transforms import (
    TensorDescriptor,
    DynamicTensorDescriptor,
    embed,
    embed_dynamic,
    pad,
    pad_dynamic,
    unmerge_addr64,
    unmerge_magic,
    unmerge_magic_dynamic,
)


# ---------------------------------------------------------------------
# Dtype helpers
# ---------------------------------------------------------------------

_DTYPE_TO_IR: dict = {"f16": F16, "fp16": F16, "bf16": BF16, "fp32": F32}


def _ir_dtype(dtype: str) -> Type:
    """Map a dtype string (``"fp16"``, ``"bf16"``, ``"fp32"``) to an IR ``Type``."""
    t = _DTYPE_TO_IR.get(dtype)
    if t is None:
        if _is_tf32_spelling(dtype):
            raise ValueError(
                f"{dtype!r} is a compute mode, not a storage dtype: use "
                "dtype_a='fp32', dtype_b='fp32' with mma_dtype='tf32'"
            )
        raise ValueError(
            f"unsupported conv dtype {dtype!r}; choose fp16, bf16, or fp32"
        )
    return t


def _smem_dtype_for(dtype: str) -> Optional[Type]:
    """LDS element type for a *storage* dtype; ``None`` selects the f16 path.

    Keyed on storage, never on the MMA dtype: a TF32 kernel keeps fp32 tiles in
    LDS and only reinterprets the fragment it reads (:func:`_to_mma_operand`).
    """
    return BF16 if dtype == "bf16" else F32 if dtype == "fp32" else None


def _is_tf32_spelling(dtype) -> bool:
    """Does ``dtype`` spell the logical TF32 compute mode (``tf32``, ``xf32``,
    any case)? The aliases are ``rocke.core.dtypes``'s."""
    return isinstance(dtype, str) and normalize_dtype(dtype) == "tf32"


# ---------------------------------------------------------------------
# Spec dataclasses
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class ConvDataSpec:
    """Element / accumulator dtype choice for the conv kernel.

    Layouts:
      A: NHWC, dtype_a (input activations)
      B: KYXC, dtype_b (weights)
      D: NHWK, dtype_d (output)
      accumulator: dtype_acc (always fp32)

    ``mma_dtype`` selects the matrix-core input type when it differs from the
    storage type. ``None`` (the default) means the MMA consumes ``dtype_a`` /
    ``dtype_b`` as stored. The one other value is ``"tf32"``: A and B stay
    fp32 in memory and LDS, and each fragment read from LDS is reinterpreted as
    ``vec<tf32xN>`` for the catalog's TF32 atom -- native XF32 on gfx942, BF16x3
    emulation on gfx950. The reinterpretation does not round, so gfx942 drops the
    low 13 mantissa bits in hardware and gfx950 splits the full fp32 payload.
    """

    dtype_a: str = "fp16"
    dtype_b: str = "fp16"
    dtype_d: str = "fp16"
    dtype_acc: str = "fp32"
    mma_dtype: Optional[str] = None

    @property
    def mma_a(self) -> str:
        """The dtype the MMA consumes for A."""
        return self.mma_dtype or self.dtype_a

    @property
    def mma_b(self) -> str:
        """The dtype the MMA consumes for B."""
        return self.mma_dtype or self.dtype_b

    @property
    def is_tf32(self) -> bool:
        return self.mma_dtype == "tf32"

    def mma_dtype_reason(self) -> Optional[str]:
        """Why this dtype combination cannot build, or ``None`` if it can.

        Catches the storage/compute mix-ups the byte-sizing validators cannot:
        they key on ``dtype_a == "fp32"`` and would size a ``"tf32"`` storage
        dtype as a 2-byte type.
        """
        if _is_tf32_spelling(self.dtype_a) or _is_tf32_spelling(self.dtype_b):
            return (
                "tf32 is a compute mode, not a storage dtype: use "
                "dtype_a='fp32', dtype_b='fp32' with mma_dtype='tf32'"
            )
        if self.mma_dtype is None:
            return None
        if self.mma_dtype != "tf32":
            return f"mma_dtype must be None or 'tf32', got {self.mma_dtype!r}"
        if self.dtype_a != "fp32" or self.dtype_b != "fp32":
            return (
                "mma_dtype='tf32' needs fp32 A and B storage, got "
                f"dtype_a={self.dtype_a!r}, dtype_b={self.dtype_b!r}"
            )
        # TF32 is a compute mode for fp32 convolutions (as in cuDNN and
        # MIOpen): one rule for fwd, dgrad and wgrad, so they cannot drift.
        if self.dtype_d != "fp32":
            return (
                "mma_dtype='tf32' is an fp32-convolution compute mode and needs "
                f"an fp32 output (dtype_d='fp32'), got dtype_d={self.dtype_d!r}"
            )
        return None


@dataclass(frozen=True)
class ConvProblem:
    """2-D or 3-D convolution shape parameters.

    2-D (default — ``Di`` / ``Z`` are ``None``):
      A: NHWC,  shape ``[N, Hi, Wi, C]``
      B: KYXC, shape ``[K, Y, X, C]``
      D: NHWK,  shape ``[N, Ho, Wo, K]``
      M = N*Ho*Wo,  N_gemm = K,  K_gemm = Y*X*C

     3-D (set ``Di`` and ``Z``):
       A: NDHWC, shape ``[N, Di, Hi, Wi, C]``
       B: KZYXC, shape ``[K, Z, Y, X, C]``
       D: NDHWK, shape ``[N, Do, Ho, Wo, K]``
       M = N*Do*Ho*Wo,  N_gemm = K/groups,  K_gemm = Z*Y*X*(C/groups)

    ``C`` and ``K`` are always the *total* channel counts across all groups.
    Use ``cpg`` / ``kpg`` for per-group counts.
    """

    N: int
    Hi: int
    Wi: int
    C: int
    K: int
    Y: int
    X: int
    sH: int = 1
    sW: int = 1
    pH: int = 0
    pW: int = 0
    dH: int = 1
    dW: int = 1
    groups: int = 1
    # 3-D-only fields; leave as None for 2-D convolutions.
    Di: Optional[int] = None
    Z: Optional[int] = None
    sD: Optional[int] = None
    pD: Optional[int] = None
    dD: Optional[int] = None

    def __post_init__(self) -> None:
        depth = (self.Di, self.Z, self.sD, self.pD, self.dD)
        any_set = any(v is not None for v in depth)
        all_set = all(v is not None for v in depth)
        if any_set and not all_set:
            raise ValueError(
                "3-D ConvProblem requires Di, Z, sD, pD, dD (set all or leave all as None)"
            )
        if self.groups < 1:
            raise ValueError(f"groups must be >= 1, got {self.groups}")
        if self.C % self.groups != 0:
            raise ValueError(f"C={self.C} is not divisible by groups={self.groups}")
        if self.K % self.groups != 0:
            raise ValueError(f"K={self.K} is not divisible by groups={self.groups}")

    @property
    def is_3d(self) -> bool:
        return self.Di is not None

    # ---- depth spatial output (3-D only) ----
    @property
    def Do(self) -> Optional[int]:
        if not self.is_3d:
            return None
        return (self.Di + 2 * self.pD - self.dD * (self.Z - 1) - 1) // self.sD + 1

    @property
    def Ho(self) -> int:
        return (self.Hi + 2 * self.pH - self.dH * (self.Y - 1) - 1) // self.sH + 1

    @property
    def Wo(self) -> int:
        return (self.Wi + 2 * self.pW - self.dW * (self.X - 1) - 1) // self.sW + 1

    @property
    def M(self) -> int:
        base = self.N * self.Ho * self.Wo
        return base * self.Do if self.is_3d else base

    @property
    def cpg(self) -> int:
        """Input channels per group (C / groups)."""
        return self.C // self.groups

    @property
    def kpg(self) -> int:
        """Output channels per group (K / groups)."""
        return self.K // self.groups

    @property
    def N_gemm(self) -> int:
        return self.kpg

    @property
    def K_gemm(self) -> int:
        z = self.Z if self.is_3d else 1
        return z * self.Y * self.X * self.cpg

    @property
    def is_pointwise(self) -> bool:
        """True when the conv reduces to an explicit GEMM (1x1 kernel, stride 1, no pad)."""
        hw = (
            self.Y == 1
            and self.X == 1
            and self.sH == 1
            and self.sW == 1
            and self.pH == 0
            and self.pW == 0
        )
        if not self.is_3d:
            return hw
        return hw and self.Z == 1 and self.sD == 1 and self.pD == 0

    @property
    def flops(self) -> int:
        return 2 * self.M * self.N_gemm * self.K_gemm * self.groups

    def short(self) -> str:
        g = f"G{self.groups}" if self.groups > 1 else ""
        if self.is_3d:
            return (
                f"N{self.N}D{self.Di}H{self.Hi}W{self.Wi}C{self.C}"
                f"_K{self.K}Z{self.Z}Y{self.Y}X{self.X}{g}"
            )
        return f"N{self.N}H{self.Hi}W{self.Wi}C{self.C}_K{self.K}Y{self.Y}X{self.X}{g}"


@dataclass(frozen=True)
class ConvAccumulatorEpilogue:
    """Static fp32 accumulator transform applied before the conv store.

    This is intentionally narrower than ``helpers.fuse.FusedEpilogue``:
    it runs directly on MFMA accumulator fragments inside the hand-authored
    conv instance. The default is identity, preserving the historical conv IR.
    """

    bias: float = 0.0
    scale: float = 1.0
    relu: bool = False
    clamp_min: Optional[float] = None
    clamp_max: Optional[float] = None

    def __post_init__(self) -> None:
        # Reject malformed fields here rather than coerce them downstream: a
        # truthy non-bool ``relu`` (``1``, ``"no"``) or a non-numeric bound
        # would otherwise be read differently by the two engines' bridges.
        if not isinstance(self.relu, bool):
            raise TypeError(
                f"ConvAccumulatorEpilogue.relu must be a bool, got "
                f"{type(self.relu).__name__} {self.relu!r}"
            )
        for name in ("bias", "scale", "clamp_min", "clamp_max"):
            v = getattr(self, name)
            if v is None and name in ("clamp_min", "clamp_max"):
                continue
            if isinstance(v, bool) or not isinstance(v, numbers.Real):
                raise TypeError(
                    f"ConvAccumulatorEpilogue.{name} must be a real number"
                    f"{' or None' if name.startswith('clamp') else ''}, got "
                    f"{type(v).__name__} {v!r}"
                )

    def is_identity(self) -> bool:
        return (
            self.bias == 0.0
            and self.scale == 1.0
            and not self.relu
            and self.clamp_min is None
            and self.clamp_max is None
        )

    def tag(self) -> str:
        if self.is_identity():
            return ""
        pieces: List[str] = []
        if self.bias != 0.0:
            pieces.append(f"bias{self.bias:g}")
        if self.scale != 1.0:
            pieces.append(f"scale{self.scale:g}")
        if self.relu:
            pieces.append("relu")
        if self.clamp_min is not None or self.clamp_max is not None:
            lo = "-inf" if self.clamp_min is None else f"{self.clamp_min:g}"
            hi = "inf" if self.clamp_max is None else f"{self.clamp_max:g}"
            pieces.append(f"clamp{lo}to{hi}")
        return "epi_" + "_".join(pieces)


# ---------------------------------------------------------------------
# Descriptor builders
# ---------------------------------------------------------------------


def _a_channel_decode(p: ConvProblem, *, is_3d: bool) -> List:
    """Channel-decode transforms for A's ``k_gemm`` unmerge.

    For ``groups == 1`` this is the historical single ``unmerge`` of the
    contraction index ``k`` into the spatial-filter coords plus the full input
    channel ``c`` (``dims=[.., Y, X, C]``) — byte-identical to the pre-groups
    kernel.

    For ``groups > 1`` (grouped / cardinality-grouped conv) the contraction
    index only spans the *per-group* channels ``cpg = C / groups``, so ``k``
    unmerges into ``c_in_group`` (``dims=[.., Y, X, cpg]``) and an affine
    ``embed`` recovers the absolute NHWC channel
    ``c = group * cpg + c_in_group`` from the extra ``group`` upper coord
    threaded in by the caller's block-z index. This mirrors CK Tile's
    grouped-conv per-group ``C_`` slab: the descriptor stays NHWC
    (``C = total``) and the group selects the ``[g*cpg, (g+1)*cpg)`` slab.
    ``group`` is supplied at ``A_desc.offset(..., group=g)`` for the grouped
    path only, so ``upper_names`` gains ``group`` exactly when ``groups > 1``.

    ``embed`` (not ``merge``) is used deliberately: it is one of the transform
    kinds already mirrored in the C++ engine, so the grouped descriptor lowers
    byte-identically in both engines without adding a new C++ transform kind.
    The ``0 <= c < C`` bound it emits is always true here (``group < groups`` and
    ``c_in_group < cpg``) and costs only a redundant compare on the grouped path.
    """
    if p.groups > 1:
        if is_3d:
            unmerge_into = ["z", "y", "x", "c_in_group"]
            unmerge_dims = [p.Z, p.Y, p.X, p.cpg]
        else:
            unmerge_into = ["y", "x", "c_in_group"]
            unmerge_dims = [p.Y, p.X, p.cpg]
        return [
            unmerge_magic("k", into=unmerge_into, dims=unmerge_dims),
            embed(
                upper=["group", "c_in_group"],
                into="c",
                strides=[p.cpg, 1],
                offset=0,
                lo=0,
                hi=p.C,
            ),
        ]
    if is_3d:
        return [
            unmerge_magic("k", into=["z", "y", "x", "c"], dims=[p.Z, p.Y, p.X, p.C])
        ]
    return [unmerge_magic("k", into=["y", "x", "c"], dims=[p.Y, p.X, p.C])]


def make_a_descriptor(
    p: ConvProblem, decompose_m: bool = True, dtype: str = "fp16"
) -> TensorDescriptor:
    """Build the (m, k) -> N[D]HWC linear-offset descriptor for the input.

    2-D DAG  (``p.is_3d`` is False):
      naive(NHWC):                       (n, hi, wi, c)
      + unmerge('m' -> n, ho, wo):       (hi, wi, c, m, ho, wo) intermediate
      + embed((ho, y) -> hi):            (wi, c, m, y, wo)      intermediate
      + embed((wo, x) -> wi):            (c, m, y, x)           intermediate
      + unmerge('k' -> y, x, c):         (m, k)                 user-facing
      + pad('y' lo=0 hi=Y):              boundary check
      + pad('x' lo=0 hi=X):              boundary check

    3-D DAG  (``p.is_3d`` is True):
      naive(NDHWC):                      (n, di, hi, wi, c)
      + unmerge('m' -> n, do, ho, wo)
      + embed((do, z) -> di)
      + embed((ho, y) -> hi)
      + embed((wo, x) -> wi)
      + unmerge('k' -> z, y, x, c)
      + pad('z'), pad('y'), pad('x')

    When ``decompose_m`` is ``False`` the leading ``unmerge('m' -> ...)``
    is dropped and the user-facing upper coords become ``(n, ho, wo, k)``
    directly. This is a strict win for callers that already hold ``(ho, wo)``
    cheaply (e.g. computed via shift/mask from the tile row): the default
    chain would re-decompose ``m = ho*Wo + wo`` back into ``(n, ho, wo)`` via
    two magic divisions (~10 VALU per A coord) — a pure round-trip. Feeding
    ``(n, ho, wo)`` straight in produces a bit-identical offset while skipping
    both the caller-side flatten and the descriptor-side magic unmerge.

    The ``embed`` transforms encode the convolution affine maps
    ``hi = ho*sH - pH + y*dH`` and ``wi = wo*sW - pW + x*dW``, with the
    convolution boundary check baked into the descriptor's validity predicate.
    The ``pad`` transforms add per-coord bound checks on ``y`` and ``x``: when
    ``K_gemm`` is not divisible by the block ``tile_k``, the K-loop loads past
    ``K_gemm-1`` and the unmerge produces ``y >= Y`` or ``x >= X``. Without
    these ``pad`` transforms the kernel would read valid-looking offsets that
    *cross* into adjacent weight rows and blend wrong weights into the
    accumulator.
    """
    transforms = []
    if p.is_3d:
        if decompose_m:
            transforms.append(
                unmerge_magic(
                    "m", into=["n", "do", "ho", "wo"], dims=[p.N, p.Do, p.Ho, p.Wo]
                )
            )
        transforms += [
            embed(
                upper=["do", "z"],
                into="di",
                strides=[p.sD, p.dD],
                offset=-p.pD,
                lo=0,
                hi=p.Di,
            ),
            embed(
                upper=["ho", "y"],
                into="hi",
                strides=[p.sH, p.dH],
                offset=-p.pH,
                lo=0,
                hi=p.Hi,
            ),
            embed(
                upper=["wo", "x"],
                into="wi",
                strides=[p.sW, p.dW],
                offset=-p.pW,
                lo=0,
                hi=p.Wi,
            ),
            *_a_channel_decode(p, is_3d=True),
            pad("z", lo=0, hi=p.Z),
            pad("y", lo=0, hi=p.Y),
            pad("x", lo=0, hi=p.X),
        ]
        return TensorDescriptor.naive(
            "A_ndhwc",
            lengths=[p.N, p.Di, p.Hi, p.Wi, p.C],
            dtype=_ir_dtype(dtype),
            coord_names=["n", "di", "hi", "wi", "c"],
        ).transform(*transforms)
    else:
        if decompose_m:
            transforms.append(
                unmerge_magic(upper="m", into=["n", "ho", "wo"], dims=[p.N, p.Ho, p.Wo])
            )
        transforms += [
            embed(
                upper=["ho", "y"],
                into="hi",
                strides=[p.sH, p.dH],
                offset=-p.pH,
                lo=0,
                hi=p.Hi,
            ),
            embed(
                upper=["wo", "x"],
                into="wi",
                strides=[p.sW, p.dW],
                offset=-p.pW,
                lo=0,
                hi=p.Wi,
            ),
            *_a_channel_decode(p, is_3d=False),
            # pad('y'/'x'): guard against partial K-tile overruns into adjacent weight rows.
            pad("y", lo=0, hi=p.Y),
            pad("x", lo=0, hi=p.X),
        ]
        return TensorDescriptor.naive(
            "A_nhwc",
            lengths=[p.N, p.Hi, p.Wi, p.C],
            dtype=_ir_dtype(dtype),
            coord_names=["n", "hi", "wi", "c"],
        ).transform(*transforms)


# ---------------------------------------------------------------------
# AOT kernarg block
# ---------------------------------------------------------------------


def emit_param_block(
    b: IRBuilder,
    arg_names: Sequence[Tuple[str, str]],
    *,
    declare_ptr: Optional[Callable[[str, str], Value]] = None,
) -> Dict[str, Value]:
    """Declare an AOT kernarg block in :mod:`kernels.common.conv_abi` order.

    Emitting the params from the same ordered list the launch signature is
    built from is what makes the two agree by construction — kernargs are
    packed positionally, so a hand-maintained second copy of the order is a
    silent-corruption bug waiting to happen (see the module docstring there).

    ``declare_ptr(name, kind)`` is called for every non-``i32`` entry and must
    return the declared ``Value``; the caller owns those because the
    noalias / readonly / align attributes are direction-specific. It is only
    optional for blocks that contain no pointers.

    Returns ``{name: Value}`` for every entry.
    """
    out: Dict[str, Value] = {}
    for name, kind in arg_names:
        if kind == "i32":
            out[name] = b.param(name, I32)
        elif kind == "i64":
            out[name] = b.param(name, I64)
        else:
            if declare_ptr is None:
                raise ValueError(
                    f"AOT arg {name!r} has kind {kind!r} but no declare_ptr "
                    f"callback was supplied"
                )
            out[name] = declare_ptr(name, kind)
    return out


# ---------------------------------------------------------------------
# MFMA body helpers (shared by forward and wgrad K-loop bodies)
# ---------------------------------------------------------------------


def _emit_mfma(b: IRBuilder, atom, a: Value, bv: Value, c: Value) -> Value:
    return atom.emit(b, a, bv, c)


def _emit_smem_load(
    b: IRBuilder,
    smem: Value,
    row: Value,
    col: Value,
    n: int,
    *,
    smem_dtype: Optional[Type] = None,
) -> Value:
    if smem_dtype is not None and smem_dtype is not F16:
        vec = b.smem_load_vN(smem, row, col, dtype=smem_dtype, n=n)
        return b.vec_extract(vec, 0) if (smem_dtype is F32 and n == 1) else vec
    if n == 4:
        return b.smem_load_v4_f16(smem, row, col)
    return b.smem_load_vN_f16(smem, row, col, n=n)


def _to_mma_operand(b: IRBuilder, frag: Value, data: "ConvDataSpec") -> Value:
    """Hand an fp32 LDS fragment to a TF32 MMA as ``vec<tf32xN>``.

    A bitcast: no instruction is emitted and no bit is rounded. Every other
    data spec gets ``frag`` back unchanged, so existing kernels are untouched.
    """
    if not data.is_tf32:
        return frag
    return b.bitcast(frag, VectorType(TF32, frag.type.count))


# ---------------------------------------------------------------------
# TF32 compute helpers (shared by forward, dgrad and wgrad)
# ---------------------------------------------------------------------

# Widest single LDS load a TF32 fragment is issued as (fp32 elements): 16 B,
# one ds_read_b128. Wider fragments are read as several of these.
_TF32_LDS_LOAD_MAX = 4

# Physical MFMAs one emulated logical MMA issues, per emulation recipe.
_EMULATION_MFMAS = {"bf16x3": 3}


def _mfma_issues_per_mma(op) -> int:
    """Physical MFMAs one logical ``op`` issues (3 for gfx950 BF16x3 TF32)."""
    return _EMULATION_MFMAS[op.emulation.recipe.value] if op.emulation else 1


def _load_mma_operand(
    b: IRBuilder,
    smem: Value,
    row: Value,
    col: Value,
    n: int,
    *,
    smem_dtype: Optional[Type],
    data: ConvDataSpec,
) -> Value:
    """Read one MFMA operand fragment from LDS, in the type the MMA consumes.

    Non-TF32 specs take exactly the :func:`_emit_smem_load` path they always
    did. Under TF32 the fragment is fp32 in LDS; it is read by
    :func:`~rocke.helpers.io.smem_load_fragment` in loads of at most four
    elements -- each claims only the 16-byte alignment a ``ds_read_b128``
    needs, which the validated row stride guarantees -- and then reinterpreted
    once as ``vec<tf32xN>`` (:func:`_to_mma_operand`, a free bitcast).
    """
    if not data.is_tf32:
        return _emit_smem_load(b, smem, row, col, n, smem_dtype=smem_dtype)
    frag = smem_load_fragment(
        b, smem, row, col, dtype=F32, n=n, max_elems=_TF32_LDS_LOAD_MAX
    )
    return _to_mma_operand(b, frag, data)


def _tf32_reason(spec, target, family: str, arch: str) -> Optional[str]:
    """Why ``spec`` (TF32 compute) cannot build on ``arch``, or ``None``.

    TF32 is an MFMA-only mode: no wave32 catalog has a TF32 row, and the WMMA
    phases read their fragments through a path that was never taught the
    fp32 -> tf32 reinterpretation. An MFMA arch with no TF32 row at all gets
    its own reason rather than the generic warp-tile one, so a caller can tell
    "wrong shape" from "this arch has no TF32". ``spec`` is any conv spec with
    ``warp_tile_m`` / ``warp_tile_n`` / ``warp_tile_k``.
    """
    if family != "mma":
        return f"mma_dtype='tf32' is MFMA-only; {arch} is a WMMA target"
    _shapes = sorted(
        (op.m, op.n, op.k)
        for op in target.mma.ops
        if op.family == "mma"
        and op.a_dtype == "tf32"
        and op.b_dtype == "tf32"
        and op.c_dtype == "fp32"
    )
    if not _shapes:
        return f"mma_dtype='tf32': {arch} has no TF32 MFMA atom"
    if (spec.warp_tile_m, spec.warp_tile_n, spec.warp_tile_k) not in _shapes:
        return (
            f"mma_dtype='tf32': warp_tile "
            f"{(spec.warp_tile_m, spec.warp_tile_n, spec.warp_tile_k)} is not a "
            f"TF32 atom on {arch} (have {_shapes})"
        )
    _op = target.mma.op_for_shape(
        family="mma",
        a_dtype="tf32",
        b_dtype="tf32",
        c_dtype="fp32",
        m=spec.warp_tile_m,
        n=spec.warp_tile_n,
        k=spec.warp_tile_k,
    )
    return _tf32_register_reason(spec, _op)


def _tf32_any_arch_frag_len(spec) -> Optional[int]:
    """Per-lane fragment of the TF32 atom ``spec``'s warp tile names, any arch.

    Read from the arch-agnostic ``MfmaAtom`` table, keyed by ``(m, n, k)``
    alone. That is only sound while no ``(m, n, k)`` is a TF32 atom on two
    arches with different fragment widths -- true today (gfx942's native atoms
    are K=8/4, gfx950's emulated ones K=32/16). ``test_conv_tf32_register_guard``
    asserts it against every arch catalog, so an atom that breaks it fails a
    test instead of letting an arch-free check validate the wrong width. With
    an arch in hand, :func:`_tf32_conv_spec_reason` uses the arch's own op.
    """
    from rocke.helpers.atoms import mfma_atom

    try:
        return mfma_atom(
            "tf32", spec.warp_tile_m, spec.warp_tile_n, spec.warp_tile_k
        ).a_per_lane
    except (KeyError, ValueError):
        return None


def _tf32_conv_spec_reason(
    spec, arch: Optional[str] = None, *, async_needs_k_outer: bool = False
) -> str:
    """Why ``spec``'s dtypes cannot build (on ``arch``, if given), or ``""``.

    The one TF32 gate for the dgrad and wgrad kernels, used by both their
    ``validate`` (``arch=None``) and their ``is_valid_*_spec`` (with the arch),
    so no family's rules or messages can drift from another's. Every non-TF32
    spec returns ``""`` unless it spells TF32 as a storage dtype. The forward
    kernel's gate (``conv_implicit_gemm._fwd_tf32_reason``) shares the atom and
    stride rules (:func:`_tf32_mfma_reason`).

    TF32 keeps fp32 tiles in LDS and reads each operand fragment as plain
    contiguous fp32 vectors before reinterpreting it as ``vec<tf32xN>``. That
    rules out:

    * ``lds_k_outer``: its fetch is the 16-bit transpose read
      (``ds_read_b64_tr_b16``), which has no 32-bit form;
    * ``async_dma`` where the kernel's direct load needs the K-outer tile
      (``async_needs_k_outer``, wgrad);
    * a swizzled ``lds_layout``: the fragment read is not swizzle-aware;
    * WMMA (wave32) targets and arches without a TF32 atom (:func:`_tf32_reason`);

    and requires an LDS row stride the fragment read stays aligned on
    (:func:`_tf32_lds_stride_reason`) and, for the emulated atom, a warp tile
    below the register ceiling (:func:`_tf32_register_reason`).
    """
    data = spec.data
    why = data.mma_dtype_reason()
    if why:
        return why
    if not data.is_tf32:
        return ""
    if spec.lds_k_outer:
        return (
            "mma_dtype='tf32': lds_k_outer is not supported -- the K-outer "
            "operand fetch is a 16-bit transpose read (ds_read_b64_tr_b16) with "
            "no 32-bit form, and TF32 keeps fp32 tiles in LDS"
        )
    if async_needs_k_outer and spec.async_dma:
        return (
            "mma_dtype='tf32': async_dma is not supported -- this kernel's "
            "direct global->LDS load needs the K-outer tile, which TF32 cannot use"
        )
    layout = spec.lds_layout
    if layout is not None and layout.swizzle is not None:
        return (
            "mma_dtype='tf32': a swizzled lds_layout is not supported -- the "
            "fragment is read as contiguous fp32 vectors"
        )
    return _tf32_mfma_reason(spec, arch)


def _tf32_mfma_reason(spec, arch: Optional[str] = None) -> str:
    """Why TF32 ``spec`` cannot issue its TF32 atom (on ``arch``, if given), or
    ``""``: the rules every implicit-GEMM direction shares.

    A wave64 spec, a warp tile that is a TF32 atom (on ``arch``; arch-free, on
    any arch -- :func:`_tf32_any_arch_frag_len`), the register ceiling when the
    arch is known (:func:`_tf32_reason`), and an LDS row stride the fragment
    read stays aligned on (:func:`_tf32_lds_stride_reason`). ``spec`` must be a
    TF32 spec with ``wave_size``, the warp tile and ``effective_lds_layout()``.
    """
    if spec.wave_size != 64:
        return (
            f"mma_dtype='tf32' is MFMA-only; wave_size={spec.wave_size} is a "
            "WMMA target"
        )
    if arch is None:
        frag = _tf32_any_arch_frag_len(spec)
        if frag is None:
            return (
                f"mma_dtype='tf32': warp_tile "
                f"{(spec.warp_tile_m, spec.warp_tile_n, spec.warp_tile_k)} is "
                "not a TF32 atom on any arch"
            )
    else:
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx(arch)
        family = "wmma" if target.wave_size == 32 else "mma"
        why = _tf32_reason(spec, target, family, arch)
        if why:
            return why
        frag = target.mma.op_for_shape(
            family="mma",
            a_dtype="tf32",
            b_dtype="tf32",
            c_dtype="fp32",
            m=spec.warp_tile_m,
            n=spec.warp_tile_n,
            k=spec.warp_tile_k,
        ).a_frag_len
    try:
        row = spec.effective_lds_layout().row_stride
    except ValueError as e:
        return str(e)
    # A and B share the layout, so one stride covers both tiles.
    return _tf32_lds_stride_reason(row, frag) or ""


# Emulated (BF16x3) TF32 warp tiles at or above this many fp32 accumulators per
# lane sit at the 512-VGPR ceiling once the hi/lo split temporaries are live,
# and comgr's VGPR->AGPR spill path miscompiles kernels there: one accumulator
# register comes out wrong while the same IR is correct at -O1 or with
# -amdgpu-spill-vgpr-to-agpr=0 (the same failure the direct MFMA dgrad's
# 384-VGPR preload budget avoids). Such tiles spill heavily anyway, so they are
# not worth keeping.
_TF32_EMULATED_MAX_ACC_PER_LANE = 384


def _tf32_register_reason(spec, op) -> Optional[str]:
    """Reject an emulated-TF32 warp tile that reaches the VGPR ceiling, or None.

    ``op`` is the resolved TF32 MMA op (``None`` or a native atom: no check).
    ``spec`` is any conv spec with ``tile_m/n`` and ``warp_m/n``; TF32 is
    MFMA-only, so a lane is one of 64.
    """
    if op is None or op.emulation is None:
        return None
    _acc = (spec.tile_m // spec.warp_m) * (spec.tile_n // spec.warp_n) // 64
    if _acc >= _TF32_EMULATED_MAX_ACC_PER_LANE:
        return (
            f"mma_dtype='tf32': {_acc} fp32 accumulators per lane with the "
            "BF16x3-emulated atom reach the 512-VGPR ceiling, where the "
            "VGPR->AGPR spill path miscompiles; use a smaller warp tile "
            f"(< {_TF32_EMULATED_MAX_ACC_PER_LANE} accumulators per lane)"
        )
    return None


def _tf32_lds_stride_reason(row_stride: int, frag: int) -> Optional[str]:
    """Reject an LDS row stride that would misalign a TF32 fragment read.

    A TF32 fragment is ``frag`` fp32 values read from one LDS row (2 on gfx942
    -> ``ds_read_b64``, 8 on gfx950 -> two ``ds_read_b128``; see
    :func:`_load_mma_operand`). The column offset is always a multiple of the
    fragment, so the read is aligned exactly when the row stride is. The loads
    claim ``min(frag, 4) * 4`` bytes of alignment -- at most 16, the pool's
    own alignment -- so the row stride must be a multiple of ``min(frag, 4)``
    elements; anything else would over-claim alignment. The same rule keeps
    every tile allocation a multiple of 16 bytes, so the tiles placed after
    the first one in the pool stay 16-byte aligned too.
    """
    _need = min(frag, _TF32_LDS_LOAD_MAX)
    if row_stride % _need:
        return (
            f"mma_dtype='tf32': LDS row stride {row_stride} fp32 elements is not "
            f"a multiple of {_need}, so the {frag}-wide fragment read would be "
            f"misaligned; use an lds_k_pad that keeps tile_k + pad a "
            f"multiple of {_need}"
        )
    return None


def _apply_accumulator_epilogue(
    b: IRBuilder,
    epilogue: ConvAccumulatorEpilogue,
    accs: Sequence[Value],
) -> List[Value]:
    """Apply a static fp32 epilogue to each accumulator fragment.

    The transform is scalar per accumulator lane, then packed back into the
    original vector width so the existing direct/cshuffle epilogues can consume
    the result unchanged.
    """
    if epilogue.is_identity():
        return list(accs)

    out: List[Value] = []
    c_zero = b.const_f32(0.0)
    c_bias = b.const_f32(epilogue.bias) if epilogue.bias != 0.0 else None
    c_scale = b.const_f32(epilogue.scale) if epilogue.scale != 1.0 else None
    c_clamp_min = (
        b.const_f32(epilogue.clamp_min) if epilogue.clamp_min is not None else None
    )
    c_clamp_max = (
        b.const_f32(epilogue.clamp_max) if epilogue.clamp_max is not None else None
    )

    for acc in accs:
        elems: List[Value] = []
        for i in range(acc.type.count):
            v = b.vec_extract(acc, i)
            if c_bias is not None:
                v = b.fadd(v, c_bias)
            if c_scale is not None:
                v = b.fmul(v, c_scale)
            if epilogue.relu:
                v = b.fmax(v, c_zero)
            if c_clamp_min is not None:
                v = b.fmax(v, c_clamp_min)
            if c_clamp_max is not None:
                v = b.fmin(v, c_clamp_max)
            elems.append(v)
        out.append(b.vec_pack(elems, elems[0].type))
    return out


def _emit_frag_smem_load(
    b: IRBuilder,
    src: Value,
    mn_in_atom: Value,
    k_in_atom: Value,
    atom_mn_base: Value,
    k_tile_base: Value,
    frag_len: int,
    *,
    smem_dtype: Optional[Type] = None,
) -> Value:
    """Load one ``frag_len``-wide operand fragment from a row-major LDS tile.

    Both the A LDS tile ``(block_m, block_k)`` and the B LDS tile
    ``(block_n, block_k)`` are row-major with the M/N index as the row and K as
    the column. One lane's fragment occupies a single tile row
    (``atom_mn_base + mn_in_atom``) and ``frag_len`` contiguous K columns from
    ``k_tile_base + k_in_atom`` — true for both the MFMA and WMMA layout maps,
    whose A/B fragment slots are K-contiguous. fp16 smem loads cap at 8 lanes,
    so a wider fragment (WMMA ``<16 x half>``) is assembled from 8-wide chunks.
    """
    lds_row = b.add(atom_mn_base, mn_in_atom)
    lds_col = b.add(k_tile_base, k_in_atom)
    if frag_len <= 8:
        return _emit_smem_load(
            b, src, lds_row, lds_col, frag_len, smem_dtype=smem_dtype
        )
    frag = None
    for off in range(0, frag_len, 8):
        chunk = _emit_smem_load(
            b, src, lds_row, b.add(lds_col, b.const_i32(off)), 8, smem_dtype=smem_dtype
        )
        frag = chunk if frag is None else b.vec_concat(frag, chunk)
    return frag


def _choose_load_vec_for(
    tile_m: int, tile_n: int, tile_k: int, block_size: int, dtype_a: str
) -> int:
    """Pick the widest load-vector width for the given tile geometry.

    Thin adapter over the shared :func:`rocke.helpers.spec.choose_load_vec`."""
    elem_bytes = {"fp16": 2, "bf16": 2, "fp32": 4}.get(dtype_a, 2)
    return choose_load_vec(tile_m, tile_n, tile_k, block_size, elem_bytes=elem_bytes)


def coalesced_load_reason(
    operand: str, tile_rows: int, tile_cols: int, block_size: int, load_vec: int
) -> Optional[str]:
    """Why a ``CoalescedTileLoader`` with an exact ``load_vec`` cannot copy
    this tile, or ``None`` if it can.

    The loader gives every thread the same number of ``load_vec``-wide chunks
    (``CoalescedTileLoader.vecs_per_thread``), so the chunk count must divide
    by the block size. A width chosen by the loader itself always does; an
    explicit ``vector_size_*`` is used verbatim and may not, which the builder
    only discovers mid-build. Validators call this so such a spec is rejected
    up front. C++ twin: ``rocke_conv_coalesced_load_reason``.
    """
    chunks = (tile_rows * tile_cols) // load_vec
    if chunks % block_size:
        return (
            f"{operand} load: tile {tile_rows}x{tile_cols} / {load_vec} = {chunks} "
            f"not divisible by block_size {block_size}"
        )
    return None


# One global load/store per lane moves at most 16 bytes (dwordx4): 8 x 16-bit
# or 4 x fp32 -- the top rung of every default_vector_sizes ladder.
MAX_VECTOR_BYTES = 16

# Per-dtype element size for the vector-width check. Keyed explicitly (rather
# than a fp32-vs-everything-else ternary) so a future 1- or 8-byte dtype is a
# one-line table edit here and in the C++ twin's rocke_conv_vector_width_elem_bytes,
# instead of a silent fallthrough to the 2-byte default.
_VECTOR_WIDTH_DTYPE_BYTES = {"fp16": 2, "bf16": 2, "fp32": 4}


def vector_width_reason(
    widths: Sequence[Tuple[str, Optional[int], str]],
) -> Optional[str]:
    """Why an explicit ``vector_size_*`` is wider than one 16-byte access, or
    ``None`` if every width fits.

    ``widths`` holds ``(operand, vector_size, dtype)`` triples. An unset width
    (``None``) is derived from ``default_vector_sizes``, whose per-dtype
    ladder already stops at 16 bytes; an explicit one is used verbatim, so an
    fp32 operand at width 8 (32 bytes) would otherwise pass and the AOT sweep
    would compile it next to the 16-byte kernels. C++ twin:
    ``rocke_conv_vector_width_ok``.
    """
    for operand, vec, dtype in widths:
        if vec is None:
            continue
        nbytes = vec * _VECTOR_WIDTH_DTYPE_BYTES.get(dtype, 2)
        if nbytes > MAX_VECTOR_BYTES:
            return (
                f"vector_size_{operand}={vec} x {dtype} is {nbytes} bytes "
                f"> {MAX_VECTOR_BYTES}-byte max per-lane access"
            )
    return None


# ---------------------------------------------------------------------
# Wavelet pipeline helpers (gfx1250/WMMA load/math wave specialization)
# ---------------------------------------------------------------------


def compute_wavelet_epi_barriers(epilogue: str, cshuffle_no_alias: bool) -> int:
    """Return the number of barriers the epilogue emits in the math branch.

    The load branch must mirror this count with bare ``b.sync()`` calls so
    the total barrier sequence is bit-identical in both branches (a hardware
    requirement for correct barrier pairing on gfx1250).

    Values:
      ``"default"``       → 0 (direct per-lane stores, no LDS staging).
      ``"cshuffle"``      → ``CShuffleEpilogue.compute_barrier_count(...)``
                            (3 for normal alias, 1 for no_alias).
    """
    if epilogue == "cshuffle":
        from rocke.helpers.epilogues import CShuffleEpilogue

        return CShuffleEpilogue.compute_barrier_count(
            no_alias=cshuffle_no_alias, war_barriers=2
        )
    return 0


def _build_wavelet_loaders(
    num_load_waves: int,
    wave_size: int,
    block_m: int,
    block_n: int,
    block_k: int,
    load_vec_a: int,
    load_vec_b: int,
    ir_dtype_a: Type,
    ir_dtype_b: Type,
    vector_axis_b: str = "col",
):
    """Create the load-wave :class:`~rocke.helpers.loads.CoalescedTileLoader` pair.

    Load waves handle all DRAM→register→LDS transfers in the wavelet pipeline.
    Their block_size is ``num_load_waves * wave_size`` (not the math-wave
    block_size), so the per-thread chunk arithmetic is sized correctly for the
    smaller load-only thread group.

    ``vector_axis_b`` controls the vectorisation axis for the B loader (default
    ``"col"`` for fwd/wgrad; pass ``axis_b`` from dgrad when it uses ``"row"``).

    Returns ``(a_wavelet_loader, b_wavelet_loader)``.
    """
    from rocke.helpers.loads import CoalescedTileLoader

    _load_threads = num_load_waves * wave_size

    _vec_a = CoalescedTileLoader.choose_vec(
        tile_rows=block_m,
        tile_cols=block_k,
        block_size=_load_threads,
        max_vec=load_vec_a,
    )
    a_wavelet_loader = CoalescedTileLoader(
        tile_rows=block_m,
        tile_cols=block_k,
        block_size=_load_threads,
        load_vec=_vec_a,
        elem_dtype=ir_dtype_a,
    )

    _vec_b = CoalescedTileLoader.choose_vec(
        tile_rows=block_n,
        tile_cols=block_k,
        block_size=_load_threads,
        max_vec=load_vec_b,
        vector_axis=vector_axis_b,
    )
    b_wavelet_loader = CoalescedTileLoader(
        tile_rows=block_n,
        tile_cols=block_k,
        block_size=_load_threads,
        load_vec=_vec_b,
        elem_dtype=ir_dtype_b,
        vector_axis=vector_axis_b,
    )
    return a_wavelet_loader, b_wavelet_loader


def emit_wavelet_kloop(
    b: IRBuilder,
    *,
    warp_id: Value,
    tid: Value,
    n_math_warps: int,
    math_block_size: int,
    K_iters: int,
    block_k: int,
    k_lo: Value,
    A_smem: Value,
    B_smem: Value,
    a_wavelet_loader,
    b_wavelet_loader,
    a_descriptor: Callable,
    b_descriptor: Callable,
    a_rsrc: Value,
    b_rsrc: Value,
    k_off_capture: List,
    accs: List,
    emit_mfma_phase: Callable,
    emit_epilogue_fn: Callable,
    epi_barriers: int,
    k_lo_is_zero: bool = False,
) -> None:
    """Emit the wavelet K-loop via ``scf_if_else`` for gfx1250/WMMA.

    Implements the CK Tile PR #8009 load/math wave-specialization pattern:

    * Math waves ``[0, n_math_warps)`` run WMMA exclusively (LDS reads + MMA +
      epilogue).
    * Load waves ``[n_math_warps, total_warps)`` run DRAM→register fetch +
      LDS write exclusively.

    Barrier protocol (must be bit-identical in both branches)::

        MATH: barrier_0
              for i in 0..K-2:
                WMMA(LDS)
                barrier_A   ← math done reading LDS
                barrier_B   ← wait for load to write next tile
              WMMA(LDS)     ← tail, no barriers
              epilogue      ← emits epi_barriers bare syncs

        LOAD: fetch tile 0 → regs
              store regs → LDS
              barrier_0
              for i in 0..K-2:
                fetch tile i+1 → regs   ← overlaps math WMMA
                barrier_A               ← wait for math to release LDS
                store regs → LDS
                barrier_B               ← signal LDS ready
              for _ in range(epi_barriers):
                barrier

    ``emit_epilogue_fn(final_accs)`` is called in the math branch after the
    tail WMMA; it must emit exactly ``epi_barriers`` barriers internally.
    ``k_off_capture`` is a ``[value]`` list shared with the descriptor closures.
    ``k_lo`` is the slice-start offset (0 for split_k=1, nonzero for split_k>1).
    ``tid`` is the pre-computed ``thread_id_x()`` SSA value from ``WarpGrid.bind()``;
    passing it avoids emitting a second ``thread_id_x`` instruction.
    ``k_lo_is_zero`` signals that ``k_lo`` is the constant zero so offset arithmetic
    can use bare ``b.const_i32(it * block_k)`` instead of ``b.add(k_lo, ...)``,
    preserving byte-identity with the original forward-conv inline wavelet code.
    """
    c_nmath = b.const_i32(n_math_warps)
    warp_id_s = b.readfirstlane(warp_id)
    is_math = b.cmp_lt(warp_id_s, c_nmath)

    load_tid = b.sub(tid, b.const_i32(math_block_size))

    def _wavelet_fetch(k_off: Value):
        k_off_capture[0] = k_off
        a_f = a_wavelet_loader.fetch(
            b, tid=load_tid, descriptor=a_descriptor, rsrc=a_rsrc
        )
        b_f = b_wavelet_loader.fetch(
            b, tid=load_tid, descriptor=b_descriptor, rsrc=b_rsrc
        )
        return a_f, b_f

    def _wavelet_store(a_f, b_f):
        a_wavelet_loader.store_fetched(b, smem_dst=A_smem, fetched=a_f)
        b_wavelet_loader.store_fetched(b, smem_dst=B_smem, fetched=b_f)

    def _k_at(it: int) -> Value:
        """Return the k offset SSA value for tile iteration ``it``.

        When ``k_lo_is_zero`` (forward-conv path where split_k is always 1):
          - emit bare ``b.const_i32(it * block_k)`` — no add instruction, byte-identical
            to the original inline wavelet code.
        Otherwise (wgrad/dgrad with dynamic k_lo from split-K slice):
          - ``it == 0`` → return ``k_lo`` directly.
          - ``it > 0``  → emit ``k_lo + it*block_k``.
        """
        if k_lo_is_zero:
            return b.const_i32(it * block_k)
        if it == 0:
            return k_lo
        return b.add(k_lo, b.const_i32(it * block_k))

    with b.scf_if_else(is_math) as (math_ctx, load_ctx):

        with math_ctx:
            current_accs = [v for _, v in accs]
            b.sync()  # barrier_0

            for it in range(K_iters - 1):
                k_off_capture[0] = _k_at(it)
                current_accs = emit_mfma_phase(A_smem, B_smem, current_accs)
                b.sync()  # barrier_A
                b.sync()  # barrier_B

            k_off_capture[0] = _k_at(K_iters - 1)
            current_accs = emit_mfma_phase(A_smem, B_smem, current_accs)
            emit_epilogue_fn(current_accs)

        with load_ctx:
            a_regs, b_regs = _wavelet_fetch(k_lo)
            b.s_waitcnt(vmcnt=0)
            _wavelet_store(a_regs, b_regs)
            b.s_waitcnt(lgkmcnt=0)
            b.sync()  # barrier_0

            for it in range(K_iters - 1):
                a_regs, b_regs = _wavelet_fetch(_k_at(it + 1))
                b.sync()  # barrier_A
                b.s_waitcnt(vmcnt=0)
                _wavelet_store(a_regs, b_regs)
                b.s_waitcnt(lgkmcnt=0)
                b.sync()  # barrier_B

            for _ in range(epi_barriers):
                b.sync()


def emit_wavelet_kloop_dynamic(
    b: IRBuilder,
    *,
    warp_id: Value,
    tid: Value,
    n_math_warps: int,
    math_block_size: int,
    k_lo: Value,
    k_hi: Value,
    block_k: int,
    A_smem: Value,
    B_smem: Value,
    a_wavelet_loader,
    b_wavelet_loader,
    a_descriptor: Callable,
    b_descriptor: Callable,
    a_rsrc: Value,
    b_rsrc: Value,
    k_off_capture: List,
    accs: List,
    emit_mfma_phase: Callable,
    emit_epilogue_fn: Callable,
    epi_barriers: int,
) -> None:
    """Runtime-extent variant of :func:`emit_wavelet_kloop`.

    The compile-time version peels the final tile so its trailing barrier
    pair can be omitted. That peel is not expressible against a runtime
    ``k_hi``, and guarding the barriers with ``scf_if`` is not an option: the
    math and load wave groups would then emit different barrier counts and
    the workgroup would hang at ``s_barrier``.

    Instead both loops run the *same* runtime trip count and every iteration
    emits the full barrier pair. The cost is one extra fetch+store of a tile
    at ``k >= k_hi``; its coords fall outside the descriptor's padded bounds,
    so the buffer resource returns zero and nothing ever reads it back.

    Barrier protocol — the two branches emit ``1 + 2 * K_tiles + epi_barriers``
    barriers each, which is what keeps them in lockstep::

        MATH: barrier_0                       ← tile k_lo is already in LDS
              for k in [k_lo, k_hi) step block_k:
                WMMA(LDS)                     ← consumes tile k
                barrier_A                     ← math done reading LDS
                barrier_B                     ← wait for load to write tile k+1
              epilogue                        ← emits epi_barriers bare syncs

        LOAD: fetch tile k_lo → regs, store → LDS
              barrier_0
              for k in [k_lo, k_hi) step block_k:
                fetch tile k+1 → regs         ← overlaps math's WMMA of tile k
                barrier_A                     ← wait for math to release LDS
                store regs → LDS
                barrier_B                     ← signal tile k+1 ready
              for _ in epi_barriers: barrier

    ``emit_epilogue_fn(final_accs)`` is called in the math branch after the
    loop; it must emit exactly ``epi_barriers`` barriers internally.
    ``k_lo`` / ``k_hi`` are i32 SSA values bounding this CTA's K slice
    (``k_lo`` is nonzero only on the split-K paths).
    """
    c_block_k = b.const_i32(block_k)
    c_nmath = b.const_i32(n_math_warps)
    warp_id_s = b.readfirstlane(warp_id)
    is_math = b.cmp_lt(warp_id_s, c_nmath)

    load_tid = b.sub(tid, b.const_i32(math_block_size))

    def _fetch(k_off: Value):
        k_off_capture[0] = k_off
        af = a_wavelet_loader.fetch(
            b, tid=load_tid, descriptor=a_descriptor, rsrc=a_rsrc
        )
        bf = b_wavelet_loader.fetch(
            b, tid=load_tid, descriptor=b_descriptor, rsrc=b_rsrc
        )
        return af, bf

    def _store(af, bf):
        a_wavelet_loader.store_fetched(b, smem_dst=A_smem, fetched=af)
        b_wavelet_loader.store_fetched(b, smem_dst=B_smem, fetched=bf)

    with b.scf_if_else(is_math) as (math_ctx, load_ctx):
        with math_ctx:
            b.sync()  # barrier_0

            for_m = b.scf_for_iter(k_lo, k_hi, c_block_k, accs, iv_name="k_math")
            with for_m as (k_math, m_vars):
                k_off_capture[0] = k_math
                new_accs = emit_mfma_phase(A_smem, B_smem, list(m_vars))
                b.sync()  # barrier_A
                b.sync()  # barrier_B
                b.scf_yield(*new_accs)

            emit_epilogue_fn(list(for_m.results))

        with load_ctx:
            af0, bf0 = _fetch(k_lo)
            b.s_waitcnt(vmcnt=0)
            _store(af0, bf0)
            b.s_waitcnt(lgkmcnt=0)
            b.sync()  # barrier_0

            # No carried state on this side, so a plain scf.for suffices.
            with b.scf_for(k_lo, k_hi, c_block_k, iv_name="k_load") as k_load:
                af_next, bf_next = _fetch(b.add(k_load, c_block_k))
                b.sync()  # barrier_A
                b.s_waitcnt(vmcnt=0)
                _store(af_next, bf_next)
                b.s_waitcnt(lgkmcnt=0)
                b.sync()  # barrier_B

            for _ in range(epi_barriers):
                b.sync()


# -----------------------------------------------------------------------
# Dynamic (AOT) descriptor builders — shared by all conv directions
# -----------------------------------------------------------------------


def mul_u24(b: IRBuilder, x: Value, y: Value) -> Value:
    """``x * y`` for operands known to be non-negative and below 2**24.

    Masking both operands to 24 bits lets the backend select the full-rate
    ``v_mul_u32_u24`` instead of the quarter-rate ``v_mul_lo_u32``; the masks
    themselves fold away. Only for K-loop terms whose bound the host enforces
    (``conv_args.MUL24_REDUCTION_LIMIT``) -- a wider operand loses its high bits.
    """
    c24 = b.const_i32(0xFFFFFF)
    return b.mul(b.land(x, c24), b.land(y, c24))


def magic_divmod(
    b: IRBuilder, val: Value, mult, shift, dim, *, u24: bool = False
) -> Tuple[Value, Value]:
    """``(val // dim, val % dim)`` through a magic pair, as one unmerge step.

    Same emission as a :class:`UnmergeMagicDynamic` step: each of ``mult`` /
    ``shift`` / ``dim`` may be a runtime ``Value`` or a build-time ``int``, and
    a build-time ``dim == 1`` skips the division. ``u24`` computes the
    ``quot * dim`` product with :func:`mul_u24`.
    """

    def as_value(x):
        return x if isinstance(x, Value) else b.const_i32(int(x))

    if isinstance(dim, int) and dim == 1:
        return val, b.const_i32(0)
    quot = do_magic_division_dynamic(b, val, as_value(mult), as_value(shift))
    dim_v = as_value(dim)
    prod = mul_u24(b, quot, dim_v) if u24 else b.mul(quot, dim_v)
    return quot, b.sub(val, prod)


def _magic_triple(params, prefix: str, name: str, dim: Value):
    """One ``(mult, shift, dim)`` entry for :func:`unmerge_magic_dynamic`.

    ``UnmergeMagicDiv`` peels one extent at a time off the flat coord
    (``tmp //= dims[i]``), so every triple divides by a *single* extent --
    ``m -> (n, ho, wo)`` divides by ``Wo`` and then by ``Ho``, never by
    ``Ho*Wo``. The host precomputes the magic pair for that same extent.
    """
    return (
        params[f"p_magic_{prefix}{name}_mult"],
        params[f"p_magic_{prefix}{name}_shift"],
        dim,
    )


def spatial_unmerge_dynamic(
    params, *, upper: str, prefix: str, is_3d: bool, leading: str = "n"
):
    """``m``/``k_wg`` -> ``(n, [do,] ho, wo)`` with runtime magic numbers.

    ``prefix`` selects the magic-pair family: the forward ``m`` decode uses
    ``m_``, the wgrad reduction index ``k_wg`` uses ``k_``. The coord names
    stay the same either way because both index the same output grid.
    """
    into = [leading] + (["do"] if is_3d else []) + ["ho", "wo"]
    triples = []
    if is_3d:
        triples.append(_magic_triple(params, prefix, "Do", params["p_Do"]))
    triples.append(_magic_triple(params, prefix, "Ho", params["p_Ho"]))
    triples.append(_magic_triple(params, prefix, "Wo", params["p_Wo"]))
    return unmerge_magic_dynamic(upper, into=into, magic_triples=triples)


def spatial_unmerge_addr64(
    params, *, upper: str, origin_coords: Sequence[Value], leading: str = "n"
):
    """addr64 counterpart of :func:`spatial_unmerge_dynamic`: ``d`` (the
    per-lane delta from the tile's i64 origin) -> ``(n, ho, wo)`` via
    :class:`rocke.helpers.transforms.UnmergeAddr64`'s carry propagation, no
    magic numbers. 2D only (no ``is_3d`` branch -- Phase 1 slice A's scope).

    ``origin_coords`` is ``[leading, ho0, wo0]`` -- the tile origin decoded
    by :func:`rocke.helpers.tensor_view.tile_origin_decode_i64`, each
    narrowed to i32 by the caller (see that function's docstring for why
    the leading coord may be meaningless when the tensor's leading extent
    itself exceeds i32: harmless here, since the leading coord this
    transform produces is never read downstream -- it is folded into the
    i64 tile origin by the caller instead of being recomputed per lane).
    """
    return unmerge_addr64(
        upper,
        into=[leading, "ho", "wo"],
        origin_coords=origin_coords,
        dims_i32=[params["p_Ho"], params["p_Wo"]],
    )


def dgrad_m_unmerge_addr64(
    params, *, origin_coords: Sequence[Value], dims_i32: Sequence[Value]
):
    """addr64 dgrad counterpart of :func:`spatial_unmerge_addr64`: ``d`` (the
    per-lane delta from the CTA's i64 M-tile origin) -> ``(n, htl, wtl)``, no
    magic numbers. 2D only.

    ``dims_i32`` is the current sub-GEMM tilde record's own
    ``[h_tilde_slice, w_tilde_slice]`` (bounded regardless of ``N`` -- see
    ``DgradConvSpec.addr64``'s docstring), the same divisors the non-addr64
    ``dy_descriptor`` decodes ``m_sub`` against via magic division. At stride
    1 (``DgradConvSpec.folds_sub_gemm_record``) these equal ``Hi``/``Wi``
    exactly, so this reduces to the stride-1 decode; for a general stride the
    caller maps ``(htl, wtl)`` on to the real ``(hi, wi)`` afterward via the
    record's ``d_h_stride``/``d_h_offset``/``d_w_stride``/``d_w_offset``
    (see :func:`make_dgrad_dx_descriptor_addr64`).

    ``origin_coords`` is ``[n0, htl0, wtl0]`` from
    :func:`rocke.helpers.tensor_view.tile_origin_decode_i64`, each narrowed
    to i32 by the caller.
    """
    return unmerge_addr64(
        "m",
        into=["n", "htl", "wtl"],
        origin_coords=origin_coords,
        dims_i32=dims_i32,
    )


def channel_unmerge_dynamic(
    params, *, upper: str, prefix: str, is_3d: bool, cdim: Value, last: str = "c"
):
    """``k``/``n_wg`` -> ``([z,] y, x, c)`` with runtime magic numbers."""
    into = (["z"] if is_3d else []) + ["y", "x", last]
    triples = []
    if is_3d:
        triples.append(_magic_triple(params, prefix, "Y", params["p_Y"]))
    triples.append(_magic_triple(params, prefix, "X", params["p_X"]))
    triples.append(_magic_triple(params, prefix, "cpg", cdim))
    return unmerge_magic_dynamic(upper, into=into, magic_triples=triples)


def filter_pads_dynamic(params, *, is_3d: bool):
    """Bound checks on the filter coords produced by the ``k`` unmerge.

    When the reduction extent is not a multiple of ``tile_k`` the K-loop runs
    past it and the unmerge yields ``y >= Y`` / ``x >= X``. Without these the
    kernel would read valid-looking offsets that cross into adjacent weight
    rows.
    """
    out = []
    if is_3d:
        out.append(pad_dynamic("z", lo=0, hi=params["p_Z"]))
    out.append(pad_dynamic("y", lo=0, hi=params["p_Y"]))
    out.append(pad_dynamic("x", lo=0, hi=params["p_X"]))
    return out


def _a_channel_decode_dynamic(
    b, params, *, is_3d: bool, grouped: bool, upper: str, prefix: str
):
    """Runtime counterpart of :func:`_a_channel_decode`.

    Ungrouped, the contraction index unmerges straight to the absolute NHWC
    channel. Grouped, it only spans ``cpg``, so it unmerges to ``c_in_group``
    and an ``embed`` recovers ``c = group*cpg + c_in_group`` from the caller's
    block-z index.
    """
    if grouped:
        return [
            channel_unmerge_dynamic(
                params,
                upper=upper,
                prefix=prefix,
                is_3d=is_3d,
                cdim=params["p_cpg"],
                last="c_in_group",
            ),
            embed_dynamic(
                upper=["group", "c_in_group"],
                lower="c",
                strides=[params["p_cpg"], 1],
                offset=0,
                lo=0,
                hi=params["p_C"],
            ),
        ]
    return [
        channel_unmerge_dynamic(
            params, upper=upper, prefix=prefix, is_3d=is_3d, cdim=params["p_cpg"]
        )
    ]


def make_a_descriptor_dynamic(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    is_3d: bool = False,
    grouped: bool = False,
    decompose_m: bool = True,
    spatial_upper: str = "m",
    spatial_prefix: str = "m_",
    channel_upper: str = "k",
    channel_prefix: str = "k_",
    stride_prefix: str = "p_A_stride_",
    name: Optional[str] = None,
):
    """AOT counterpart of :func:`make_a_descriptor`: ``(m, k) -> N[D]HWC``.

    Same transform DAG as the compile-time builder, with every extent, stride
    and magic constant taken from the AOT kernarg block instead of being
    folded in as ``const_i32``.

    ``decompose_m=False`` drops the leading ``m`` unmerge so callers that
    already hold ``(n, ho, wo)`` cheaply feed them straight in, exactly as in
    the static version.

    The coord / magic-prefix / stride-prefix overrides exist for wgrad, whose
    X operand has the same DAG under different names (``k_wg`` for the output
    position and ``n_wg`` for the filter-channel index) -- which is why the
    static version there simply reuses ``make_a_descriptor``.
    """
    neg_pH = b.sub(b.const_i32(0), params["p_pH"])
    neg_pW = b.sub(b.const_i32(0), params["p_pW"])

    transforms = []
    if decompose_m:
        transforms.append(
            spatial_unmerge_dynamic(
                params, upper=spatial_upper, prefix=spatial_prefix, is_3d=is_3d
            )
        )
    if is_3d:
        neg_pD = b.sub(b.const_i32(0), params["p_pD"])
        transforms.append(
            embed_dynamic(
                upper=["do", "z"],
                lower="di",
                strides=[params["p_sD"], params["p_dD"]],
                offset=neg_pD,
                lo=0,
                hi=params["p_Di"],
            )
        )
    transforms += [
        embed_dynamic(
            upper=["ho", "y"],
            lower="hi",
            strides=[params["p_sH"], params["p_dH"]],
            offset=neg_pH,
            lo=0,
            hi=params["p_Hi"],
        ),
        embed_dynamic(
            upper=["wo", "x"],
            lower="wi",
            strides=[params["p_sW"], params["p_dW"]],
            offset=neg_pW,
            lo=0,
            hi=params["p_Wi"],
        ),
        *_a_channel_decode_dynamic(
            b,
            params,
            is_3d=is_3d,
            grouped=grouped,
            upper=channel_upper,
            prefix=channel_prefix,
        ),
        *filter_pads_dynamic(params, is_3d=is_3d),
    ]

    if is_3d:
        coord_names = ["n", "di", "hi", "wi", "c"]
        strides = [
            params[f"{stride_prefix}n"],
            params[f"{stride_prefix}di"],
            params[f"{stride_prefix}hi"],
            params[f"{stride_prefix}wi"],
            b.const_i32(1),
        ]
        default_name = "A_ndhwc"
    else:
        coord_names = ["n", "hi", "wi", "c"]
        strides = [
            params[f"{stride_prefix}n"],
            params[f"{stride_prefix}hi"],
            params[f"{stride_prefix}wi"],
            b.const_i32(1),
        ]
        default_name = "A_nhwc"
    return DynamicTensorDescriptor.create(
        name or default_name, coord_names=coord_names, strides=strides
    ).transform(*transforms)


def make_b_descriptor_dynamic(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    is_3d: bool = False,
    channel_upper: str = "k_gemm",
    channel_prefix: str = "k_",
    stride_prefix: str = "p_B_stride_",
    name: Optional[str] = None,
):
    """AOT counterpart of :func:`make_b_descriptor`: ``(k_out, k_gemm) -> K[Z]YXC``.

    The weight slab is per-group (channel extent ``cpg``); the group rides in
    the absolute ``k_out`` row index supplied by the caller.

    The coord / prefix overrides serve wgrad's dW, which is the same layout
    indexed by ``n_wg`` instead of ``k_gemm``.
    """
    transforms = [
        channel_unmerge_dynamic(
            params,
            upper=channel_upper,
            prefix=channel_prefix,
            is_3d=is_3d,
            cdim=params["p_cpg"],
        ),
        *filter_pads_dynamic(params, is_3d=is_3d),
    ]
    if is_3d:
        coord_names = ["k_out", "z", "y", "x", "c"]
        strides = [
            params[f"{stride_prefix}k"],
            params[f"{stride_prefix}z"],
            params[f"{stride_prefix}y"],
            params[f"{stride_prefix}x"],
            b.const_i32(1),
        ]
        default_name = "B_kzyxc"
    else:
        coord_names = ["k_out", "y", "x", "c"]
        strides = [
            params[f"{stride_prefix}k"],
            params[f"{stride_prefix}y"],
            params[f"{stride_prefix}x"],
            b.const_i32(1),
        ]
        default_name = "B_kyxc"
    return DynamicTensorDescriptor.create(
        name or default_name, coord_names=coord_names, strides=strides
    ).transform(*transforms)


def make_d_descriptor_dynamic(
    b: IRBuilder, params: Dict[str, Value], *, is_3d: bool = False
):
    """AOT counterpart of :func:`make_d_descriptor`: ``(m, k_out) -> N[D]HWK``."""
    transforms = [spatial_unmerge_dynamic(params, upper="m", prefix="m_", is_3d=is_3d)]
    if is_3d:
        coord_names = ["n", "do", "ho", "wo", "k_out"]
        strides = [
            params["p_D_stride_n"],
            params["p_D_stride_do"],
            params["p_D_stride_ho"],
            params["p_D_stride_wo"],
            b.const_i32(1),
        ]
        name = "D_ndhwk"
    else:
        coord_names = ["n", "ho", "wo", "k_out"]
        strides = [
            params["p_D_stride_n"],
            params["p_D_stride_ho"],
            params["p_D_stride_wo"],
            b.const_i32(1),
        ]
        name = "D_nhwk"
    return DynamicTensorDescriptor.create(
        name, coord_names=coord_names, strides=strides
    ).transform(*transforms)


def make_a_descriptor_addr64(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    origin_coords: Sequence[Value],
    name: Optional[str] = None,
):
    """addr64 counterpart of :func:`make_a_descriptor_dynamic`: ``(d, k) ->
    N[D]HWC``, 2D / non-grouped only (Phase 1 slice A's scope). ``d`` is the
    per-lane delta from the tile's i64 origin; ``origin_coords`` is that
    origin's ``(n0, ho0, wo0)`` (see :func:`spatial_unmerge_addr64`).

    Excludes ``"n"``/``p_A_stride_n`` from the descriptor entirely: that
    product (an operand large enough to need i64 for a huge ``N``) is
    already folded into the i64 tile origin by
    :func:`rocke.helpers.tensor_view.make_tile_buffer_resource` /
    :func:`addr64_a_origin_bytes`, not recomputed per lane in i32.

    **Precondition the caller must uphold:** every lane's delta ``d`` in
    one call (i.e. the whole tile, ``[0, block_m)``) must decode to the
    *same* ``n`` as ``origin_coords``' ``n0``. ``hi``/``wi`` are computed
    *absolutely* here (safe in i32, since ``Ho``/``Wi`` never depend on
    ``N``) and added to an origin that only contains ``n0``'s contribution
    -- so a tile whose M-range crosses an image boundary would read through
    the wrong image's base for every lane past the crossing. Plan section
    2.2's ``p_image_aligned`` (not implemented in this slice) is precisely
    the host-side guarantee that prevents this; until it lands, a caller
    must only reach this descriptor when it already knows the tile cannot
    cross an image boundary (e.g. ``Ho*Wo`` is a multiple of ``block_m``).
    """
    neg_pH = b.sub(b.const_i32(0), params["p_pH"])
    neg_pW = b.sub(b.const_i32(0), params["p_pW"])
    transforms = [
        spatial_unmerge_addr64(params, upper="m", origin_coords=origin_coords),
        embed_dynamic(
            upper=["ho", "y"],
            lower="hi",
            strides=[params["p_sH"], params["p_dH"]],
            offset=neg_pH,
            lo=0,
            hi=params["p_Hi"],
        ),
        embed_dynamic(
            upper=["wo", "x"],
            lower="wi",
            strides=[params["p_sW"], params["p_dW"]],
            offset=neg_pW,
            lo=0,
            hi=params["p_Wi"],
        ),
        *_a_channel_decode_dynamic(
            b, params, is_3d=False, grouped=False, upper="k", prefix="k_"
        ),
        *filter_pads_dynamic(params, is_3d=False),
    ]
    coord_names = ["hi", "wi", "c"]
    strides = [params["p_A_stride_hi"], params["p_A_stride_wi"], b.const_i32(1)]
    return DynamicTensorDescriptor.create(
        name or "A_nhwc_addr64", coord_names=coord_names, strides=strides
    ).transform(*transforms)


def make_d_descriptor_addr64(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    origin_coords: Sequence[Value],
    name: Optional[str] = None,
):
    """addr64 counterpart of :func:`make_d_descriptor_dynamic`: ``(d, k_out)
    -> N[D]HWK``, 2D only. Excludes ``"n"``/``p_D_stride_n`` for the same
    reason as :func:`make_a_descriptor_addr64` -- same image-boundary
    precondition applies."""
    transforms = [spatial_unmerge_addr64(params, upper="m", origin_coords=origin_coords)]
    coord_names = ["ho", "wo", "k_out"]
    strides = [params["p_D_stride_ho"], params["p_D_stride_wo"], b.const_i32(1)]
    return DynamicTensorDescriptor.create(
        name or "D_nhwk_addr64", coord_names=coord_names, strides=strides
    ).transform(*transforms)


#: Element byte width for addr64's i64 tile-origin byte-offset math, shared
#: by fwd/wgrad/dgrad (previously three independent copies of this literal
#: dict, one per direction -- see :func:`addr64_elem_bytes`).
_ADDR64_ELEM_BYTES = {"fp16": 2, "f16": 2, "bf16": 2, "fp32": 4}


def addr64_elem_bytes(dtype: str) -> int:
    """Element byte width addr64's tile-origin byte-offset math uses for
    ``dtype``.

    Raises rather than silently defaulting to a width for a dtype addr64
    has no entry for (e.g. an int8/fp8 dtype, if ever supported) -- a wrong
    default would mis-size the addr64 tile buffer resource instead of
    failing fast.
    """
    try:
        return _ADDR64_ELEM_BYTES[dtype]
    except KeyError:
        raise ValueError(
            f"addr64 has no known element byte width for dtype {dtype!r} "
            f"(supported: {sorted(_ADDR64_ELEM_BYTES)})"
        ) from None


def addr64_a_origin_bytes(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    n0_i64: Value,
    elem_bytes: int,
) -> Value:
    """The A operand's i64 tile-origin byte offset: ``n0 * stride_n``,
    elements, times ``elem_bytes``.

    Only the ``n`` term: :func:`make_a_descriptor_addr64`'s per-lane
    offset still computes ``hi``/``wi`` *absolutely* (bounded by
    ``Hi``/``Wi``, never by ``N``, so i32 is safe there regardless of
    addr64), so folding ``hi_first * stride_hi`` into the origin *as well*
    would double-count that contribution -- it would be added once here
    and again through the per-lane ``hi * stride_hi``. (Plan section 2.1's
    tighter ``hi_first``-based origin is a footprint-shrinking refinement
    for the host-side admission check in section 6.2, not implemented in
    this slice; it would need the per-lane offset to compute the *delta*
    ``hi - hi_first`` instead of the absolute ``hi``.)

    Feed the result to
    :func:`rocke.helpers.tensor_view.make_tile_buffer_resource`'s
    ``origin_i64``. ``n0_i64`` is only used here, multiplied by the (i64,
    under addr64) ``p_A_stride_n`` -- never decoded into a per-lane
    absolute coordinate, so it is fine even when the true ``N`` exceeds
    i32 (see :func:`spatial_unmerge_addr64`'s docstring).
    """
    origin_elems = b.mul(n0_i64, params["p_A_stride_n"])
    return b.mul(origin_elems, b.const_i64(elem_bytes))


def addr64_d_origin_bytes(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    n0_i64: Value,
    elem_bytes: int,
) -> Value:
    """The D operand's i64 tile-origin byte offset: ``n0 * stride_n``,
    elements, times ``elem_bytes``. Only the ``n`` term, for the same
    reason as :func:`addr64_a_origin_bytes`: :func:`make_d_descriptor_addr64`
    still computes ``ho``/``wo`` *absolutely* (bounded by ``Ho``/``Wo``,
    never by ``N``), so folding them into the origin too would double-count
    that contribution.
    """
    origin_elems = b.mul(n0_i64, params["p_D_stride_n"])
    return b.mul(origin_elems, b.const_i64(elem_bytes))


def make_dy_descriptor_addr64(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    origin_coords: Sequence[Value],
    name: Optional[str] = None,
):
    """addr64 counterpart of :func:`make_dy_descriptor_dynamic` (wgrad's A
    operand): ``(d, k_out) -> N HWK``, 2D only. ``d`` is the per-lane delta
    from the *current K-tile's* i64 origin (``k_wg`` is wgrad's reduction
    axis, decoded once per K-loop iteration, not once per workgroup like
    fwd's ``m``) -- see :func:`spatial_unmerge_addr64`. Structurally
    identical to :func:`make_d_descriptor_addr64`, just named for wgrad's dY
    operand and its ``p_dY_stride_*`` kernargs (dY and fwd's D are the same
    N[D]HWK tensor shape).

    Same image-boundary precondition as :func:`make_a_descriptor_addr64`:
    every lane's delta in one call (the whole K-tile, ``[0, block_k)``) must
    decode to the same ``n`` as ``origin_coords``' ``n0`` -- callers must
    only reach this when ``Ho*Wo`` is a multiple of ``tile_k``.
    """
    transforms = [spatial_unmerge_addr64(params, upper="k_wg", origin_coords=origin_coords)]
    coord_names = ["ho", "wo", "k_out"]
    strides = [params["p_dY_stride_ho"], params["p_dY_stride_wo"], b.const_i32(1)]
    return DynamicTensorDescriptor.create(
        name or "dY_nhwk_addr64", coord_names=coord_names, strides=strides
    ).transform(*transforms)


def make_x_wgrad_descriptor_addr64(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    origin_coords: Sequence[Value],
    grouped: bool = False,
    name: Optional[str] = None,
):
    """addr64 counterpart of :func:`make_x_wgrad_descriptor_dynamic` (wgrad's
    B operand): ``(d, n_wg) -> N HWC``, 2D only. Same structure as
    :func:`make_a_descriptor_addr64`, with wgrad's ``n_`` channel-magic
    family and ``p_X_stride_*`` kernargs, and ``grouped`` threaded through
    (unlike fwd's addr64, which hardcodes ``grouped=False`` since fwd
    rejects grouped+addr64 entirely) -- the group index here only ever folds
    into the channel coord (bounded by ``C``, never by ``K_wg``), so it is
    orthogonal to the i64 spatial decode and safe in i32 regardless of
    addr64.

    Same image-boundary precondition as :func:`make_a_descriptor_addr64`
    (``Ho*Wo`` a multiple of ``tile_k``).
    """
    neg_pH = b.sub(b.const_i32(0), params["p_pH"])
    neg_pW = b.sub(b.const_i32(0), params["p_pW"])
    transforms = [
        spatial_unmerge_addr64(params, upper="k_wg", origin_coords=origin_coords),
        embed_dynamic(
            upper=["ho", "y"],
            lower="hi",
            strides=[params["p_sH"], params["p_dH"]],
            offset=neg_pH,
            lo=0,
            hi=params["p_Hi"],
        ),
        embed_dynamic(
            upper=["wo", "x"],
            lower="wi",
            strides=[params["p_sW"], params["p_dW"]],
            offset=neg_pW,
            lo=0,
            hi=params["p_Wi"],
        ),
        *_a_channel_decode_dynamic(
            b, params, is_3d=False, grouped=grouped, upper="n_wg", prefix="n_"
        ),
        *filter_pads_dynamic(params, is_3d=False),
    ]
    coord_names = ["hi", "wi", "c"]
    strides = [params["p_X_stride_hi"], params["p_X_stride_wi"], b.const_i32(1)]
    return DynamicTensorDescriptor.create(
        name or "X_nhwc_addr64", coord_names=coord_names, strides=strides
    ).transform(*transforms)


def addr64_dy_origin_bytes(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    n0_i64: Value,
    elem_bytes: int,
) -> Value:
    """The dY operand's i64 K-tile-origin byte offset: ``n0 * stride_n``,
    elements, times ``elem_bytes``. Analogue of :func:`addr64_d_origin_bytes`
    for wgrad's dY kernargs; recomputed once per K-loop iteration (not once
    per kernel) since ``n0`` tracks the current K-tile, not a fixed M-tile.
    """
    origin_elems = b.mul(n0_i64, params["p_dY_stride_n"])
    return b.mul(origin_elems, b.const_i64(elem_bytes))


def addr64_x_origin_bytes(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    n0_i64: Value,
    elem_bytes: int,
) -> Value:
    """The X operand's i64 K-tile-origin byte offset: ``n0 * stride_n``,
    elements, times ``elem_bytes``. Analogue of :func:`addr64_a_origin_bytes`
    for wgrad's X kernargs; recomputed once per K-loop iteration.
    """
    origin_elems = b.mul(n0_i64, params["p_X_stride_n"])
    return b.mul(origin_elems, b.const_i64(elem_bytes))


def make_dgrad_dx_descriptor_addr64(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    origin_coords: Sequence[Value],
    dims_i32: Sequence[Value],
    d_h_stride: Value,
    d_h_offset: Value,
    d_w_stride: Value,
    d_w_offset: Value,
    name: Optional[str] = None,
):
    """addr64 counterpart of :func:`make_dgrad_dx_descriptor_dynamic`
    (dgrad's D/store operand): ``(d, c) -> N HWC``, 2D only. ``d`` is the
    per-lane delta from the CTA's i64 M-tile origin (dgrad's overflow axis
    ``M = N*Hi*Wi`` is CTA-level, decoded once per workgroup, like fwd's
    ``m`` -- not per-K-loop-iteration like wgrad's).

    Decodes the delta into the current sub-GEMM record's own tilde-local
    ``(htl, wtl)`` via :func:`dgrad_m_unmerge_addr64` against ``dims_i32``
    (``[h_tilde_slice, w_tilde_slice]``), then maps those onto the real
    ``(hi, wi)`` via the record's own affine map -- ``hi = htl*d_h_stride +
    d_h_offset``, ``wi = wtl*d_w_stride + d_w_offset`` -- exactly mirroring
    the non-addr64 ``_tilde_dx_addr_fn``'s formula. At stride 1
    (``DgradConvSpec.folds_sub_gemm_record``) the record synthesizes
    ``d_h_stride=1, d_h_offset=0`` (and ``dims_i32=[Hi, Wi]``), so the embed
    is the identity and this reduces to the plain stride-1 decode.

    Same image-boundary precondition as :func:`make_a_descriptor_addr64`:
    every lane's delta in one call (the whole M-tile, ``[0, tile_m)``) must
    decode to the same ``n`` as ``origin_coords``' ``n0`` -- callers must only
    reach this when every sub-GEMM record's own ``h_tilde_slice *
    w_tilde_slice`` is a multiple of ``tile_m`` (see
    ``DgradConvSpec.validate()``'s addr64 guard).
    """
    transforms = [
        dgrad_m_unmerge_addr64(params, origin_coords=origin_coords, dims_i32=dims_i32),
        embed_dynamic(
            upper=["htl"],
            lower="hi",
            strides=[d_h_stride],
            offset=d_h_offset,
            lo=0,
            hi=params["p_Hi"],
        ),
        embed_dynamic(
            upper=["wtl"],
            lower="wi",
            strides=[d_w_stride],
            offset=d_w_offset,
            lo=0,
            hi=params["p_Wi"],
        ),
    ]
    coord_names = ["hi", "wi", "c"]
    strides = [params["p_dX_stride_hi"], params["p_dX_stride_wi"], b.const_i32(1)]
    return DynamicTensorDescriptor.create(
        name or "dX_nhwc_addr64", coord_names=coord_names, strides=strides
    ).transform(*transforms)


def addr64_dgrad_dx_origin_bytes(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    n0_i64: Value,
    elem_bytes: int,
) -> Value:
    """The dX operand's i64 M-tile-origin byte offset: ``n0 * stride_n``,
    elements, times ``elem_bytes``. Only the ``n`` term, for the same reason
    as :func:`addr64_d_origin_bytes`: :func:`make_dgrad_dx_descriptor_addr64`
    still computes ``hi``/``wi`` *absolutely* (bounded by ``Hi``/``Wi``, never
    by ``N``), so folding them into the origin too would double-count that
    contribution.
    """
    origin_elems = b.mul(n0_i64, params["p_dX_stride_n"])
    return b.mul(origin_elems, b.const_i64(elem_bytes))


def addr64_dgrad_dy_origin_bytes(
    b: IRBuilder,
    params: Dict[str, Value],
    *,
    n0_i64: Value,
    elem_bytes: int,
) -> Value:
    """The dY operand's i64 M-tile-origin byte offset: ``n0 * stride_n``,
    elements, times ``elem_bytes``. Analogue of
    :func:`addr64_dgrad_dx_origin_bytes` for dgrad's dY kernargs; decoded
    once per workgroup, from the same M-tile origin as the dX store (dgrad's
    overflow axis is CTA-level for both operands, unlike wgrad's K-tile
    origin which differs per operand call). Same ``n0 * p_dY_stride_n``
    formula as :func:`addr64_dy_origin_bytes` (wgrad's dY shares the same
    kernarg name), just called once per workgroup instead of once per
    K-loop iteration.
    """
    return addr64_dy_origin_bytes(b, params, n0_i64=n0_i64, elem_bytes=elem_bytes)


def emit_direct_epilogue_wmma(
    b,
    spec,
    op,
    accs,
    warp_m_idx,
    warp_n_idx,
    lane,
    block_m_off,
    block_n_off,
    d_rsrc,
    c0,
    *,
    addr_fn,
    p_M,
    p_kpg,
):
    """Per-lane WMMA direct epilogue with runtime bounds.

    ``addr_fn(b, m_val, n_val) -> (off_elements, valid)`` — same AddrFn
    contract as DirectEpilogue / CShuffleEpilogue.
    """
    mfmas_m = spec.mfmas_per_warp_m
    mfmas_n = spec.mfmas_per_warp_n
    warp_m_off = b.mul(warp_m_idx, b.const_i32(mfmas_m * spec.warp_tile_m))
    warp_n_off = b.mul(warp_n_idx, b.const_i32(mfmas_n * spec.warp_tile_n))
    c_map = op.dst_layout()
    _fp32_out = spec.data.dtype_d == "fp32"
    _bf16_out = spec.data.dtype_d == "bf16"
    _elem_bytes = 4 if _fp32_out else 2

    flat = 0
    for mi in range(mfmas_m):
        for ni in range(mfmas_n):
            acc = accs[flat]
            flat += 1
            atom_m_off = b.add(
                b.add(block_m_off, warp_m_off),
                b.const_i32(mi * spec.warp_tile_m),
            )
            atom_n_off = b.add(
                b.add(block_n_off, warp_n_off),
                b.const_i32(ni * spec.warp_tile_n),
            )
            for i in range(op.dst.frag_len):
                row_off, col_off = c_map.coord(b, lane, i)
                m_val = b.add(atom_m_off, row_off)
                n_val = b.add(atom_n_off, col_off)
                m_ok = b.cmp_lt(m_val, p_M)
                n_ok = b.cmp_lt(n_val, p_kpg)
                ok = b.land(m_ok, n_ok)

                v_f32 = b.vec_extract(acc, i)
                d_off_elems, _ = addr_fn(b, m_val, n_val)
                d_off_bytes = b.mul(d_off_elems, b.const_i32(_elem_bytes))
                safe_off = b.select(ok, d_off_bytes, b.const_i32((1 << 31) - 1))
                if _fp32_out:
                    b.buffer_store_f32(d_rsrc, safe_off, c0, v_f32)
                elif _bf16_out:
                    b.buffer_store_bf16(
                        d_rsrc, safe_off, c0, b.trunc_f32_to_bf16(v_f32)
                    )
                else:
                    b.buffer_store_f16(d_rsrc, safe_off, c0, b.trunc_f32_to_f16(v_f32))
