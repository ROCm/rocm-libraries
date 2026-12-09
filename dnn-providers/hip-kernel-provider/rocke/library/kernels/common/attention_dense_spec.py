# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Architecture-neutral spec contract for dense attention kernels.

The base type contains only problem fields, geometry, and policies implemented by
both gfx942 and gfx950. Architecture-specific codegen knobs belong on concrete
subclasses in the owning kernel modules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields as _dataclass_fields
from types import MappingProxyType

from rocke.core.ir import BF16, F16
from rocke.helpers.spec import kernel_name_join

from kernels.common._attention_dense_paged import paged_cache_bytes, paged_tile_check
from kernels.common.attention_dense_decode import (
    NONPERSIST_DECODES,
    PERSIST_DECODES,
    NonpersistBtHkvMinor,
    NonpersistHqMinorSwz,
    NonpersistQbMinor,
    PersistBtHkvMinor,
    PersistHkvMajor,
    PersistHqMinorSwz,
    PersistQbMajor,
    balance_causal,
)


_DTYPE_IR = {"bf16": BF16, "fp16": F16}

# Shared query/KV geometry only. LDS layout choices are architecture-specific.
DENSE_TILE_GEOMETRIES = MappingProxyType(
    {
        "default": MappingProxyType({"block_m": 256, "block_n": 64}),
        "bm128": MappingProxyType({"block_m": 128, "block_n": 64}),
    }
)
DEFAULT_DENSE_TILE_GEOMETRY = DENSE_TILE_GEOMETRIES["default"]


# Signed 32-bit ceiling for tensor extents. See ``check_dense_spec_preflight``
# check 4 for why the SIGNED bound binds even though the buffer-resource
# num_records field is unsigned in hardware.
INT32_LIMIT = 2**31

# Softmax scales both dense kernels compute correctly: a chosen margin, not a hardware
# limit. gfx950's reason and known limit are noted in its kernel module, above
# _EMPTY_ROW_MAX_GRID. gfx942 multiplies each fp32 score by scale * log2(e) and masks
# with -1e30, so a larger scale can push a visible score below the mask (the row max
# goes to a masked key) or past FLT_MAX (NaN). The hipDNN packs check the same range
# as 0x1p-64F / 0x1p4F (isSupportedScale, AttentionDenseNative.cpp); change them
# together. test_attention_dense_scale.py pins both bounds.
DENSE_MIN_SCALE = 2.0**-64
DENSE_MAX_SCALE = 2.0**4


def check_dense_scale(scale: float) -> None:
    """Raise unless ``scale`` is in ``[DENSE_MIN_SCALE, DENSE_MAX_SCALE]``.

    NaN and +-inf are invalid input (``ValueError``); a finite scale outside the
    range, zero and negatives included, is a kernel limit (``NotImplementedError``).
    Every dense runner calls this before it builds a kernel."""
    if not math.isfinite(scale):
        raise ValueError(f"scale must be finite, got {scale!r}")
    if not DENSE_MIN_SCALE <= scale <= DENSE_MAX_SCALE:
        raise NotImplementedError(
            "NOT_YET_IMPLEMENTED: the dense attention kernels support a softmax "
            f"scale in [2**-64, 2**4], got {scale!r}"
        )


def partial_tile_reason(spec: "AttentionDenseSpec") -> str:
    """Say which sequence length leaves a partial tile on a ``ragged`` spec.

    The dense base-spec factories set ``ragged`` for an ordinary graph whose
    lengths are not tile multiples (Sq == Skv == 384 at block_m 256, say), so a
    refusal that only says "ragged" reads as a varlen problem. This names the
    length and the tile instead.
    """
    parts = []
    if spec.seqlen_q % spec.block_m:
        parts.append(
            f"seqlen_q {spec.seqlen_q} is not a multiple of block_m {spec.block_m}"
        )
    if spec.seqlen_kv % spec.block_n:
        parts.append(
            f"seqlen_kv {spec.seqlen_kv} is not a multiple of block_n {spec.block_n}"
        )
    return "; ".join(parts) or (
        f"ragged=True at seqlen_q {spec.seqlen_q} and seqlen_kv {spec.seqlen_kv}, "
        f"which are already multiples of block_m {spec.block_m} and block_n "
        f"{spec.block_n}"
    )


@dataclass(frozen=True)
class AttentionDenseSpec:
    """Shared compile-time problem and geometry for dense attention."""

    # Problem shape and semantics.
    batch: int
    seqlen_q: int
    seqlen_kv: int
    num_query_heads: int
    num_kv_heads: int
    head_size: int
    causal: bool = True
    dtype: str = "bf16"
    sliding_window: int = 0
    ragged: bool = False
    varlen: bool = False

    # Geometry and common implementation policy.
    block_m: int = DEFAULT_DENSE_TILE_GEOMETRY["block_m"]
    block_n: int = DEFAULT_DENSE_TILE_GEOMETRY["block_n"]
    waves_per_eu: int = 2
    lds_k_group_pad: int = 8
    persistent: bool = False
    num_persistent: int = 256
    interleave: bool = False
    persist_decode: str = "auto"
    # Historical shared naming/behavior flag. Kept in the base for compatibility;
    # architecture-specific migration can move it independently in a follow-up.
    lazy_rescale: bool = True

    # Problem modes currently implemented only by a subset of architectures.
    # They remain shared semantic fields so supports_* can reject unsupported
    # requests explicitly; unlike codegen knobs, they never silently no-op.
    paged: bool = False
    block_size: int = 0
    num_kv_blocks: int = 0
    use_sinks: bool = False
    # Appended for positional compatibility with existing concrete specs.
    causal_bottom_right: bool = field(default=False, kw_only=True)
    # Block order of the non-persistent grid; ignored on the persistent one.
    nonpersist_decode: str = field(default="auto", kw_only=True)
    # XCDs the hardware round-robins workgroups over. A wrong value keeps results
    # correct and only weakens the L2 locality of the XCD-aware block orders.
    chiplet_num_xcds: int = field(default=8, kw_only=True)

    @classmethod
    def supported_persist_decodes(cls) -> frozenset[str]:
        """``persist_decode`` values the concrete kernel type can emit. The shared
        spec accepts every known decode; each arch's spec lists its own."""
        return frozenset({"auto", *PERSIST_DECODES})

    @classmethod
    def supported_nonpersist_decodes(cls) -> frozenset[str]:
        """``nonpersist_decode`` values the concrete kernel type can emit; every
        arch emits every grid decode."""
        return frozenset({"auto", *NONPERSIST_DECODES})

    def _supports_noncausal_window(self) -> bool:
        """Whether this arch's body implements ``causal=False`` + ``sliding_window``
        (a left-only band). Off here so an arch that has not implemented it rejects
        the combination instead of silently dropping the window."""
        return False

    def _supports_noncausal_cross_length_ragged(self) -> bool:
        """Whether this arch's ragged body handles ``seqlen_q != seqlen_kv`` without
        a causal mask (cross-attention)."""
        return False

    def _band_name_parts(self) -> tuple[str, ...]:
        """Name tokens for band options beyond causal / window (none in the base)."""
        return ()

    def __post_init__(self) -> None:
        if self.dtype not in _DTYPE_IR:
            raise ValueError(
                f"dtype must be one of {sorted(_DTYPE_IR)}, got {self.dtype}"
            )
        if self.block_m <= 0:
            raise ValueError(f"block_m must be positive, got {self.block_m}")
        if self.block_n <= 0 or self.block_n % 32 != 0:
            raise ValueError(
                f"block_n must be a positive multiple of 32, got {self.block_n}"
            )
        if self.head_size not in (64, 128):
            raise ValueError(f"head_size must be 64 or 128, got {self.head_size}")
        if self.lds_k_group_pad < 0 or self.lds_k_group_pad % 8 != 0:
            raise ValueError(
                "lds_k_group_pad must be a non-negative multiple of 8 bf16 "
                "elements (16 bytes) so the K group pitch stays "
                f"ds_read_b128-aligned, got {self.lds_k_group_pad}"
            )
        if self.causal_bottom_right:
            if not self.causal:
                raise ValueError("causal_bottom_right requires causal=True")
            if self.seqlen_q > self.seqlen_kv:
                raise ValueError(
                    "causal_bottom_right requires seqlen_q <= seqlen_kv, got "
                    f"{self.seqlen_q} > {self.seqlen_kv}"
                )

        if self.ragged:
            if self.seqlen_q <= 0 or self.seqlen_kv <= 0:
                raise ValueError("ragged requires positive seqlen_q/seqlen_kv")
            if (
                self.seqlen_q != self.seqlen_kv
                and not self.causal
                and not self._supports_noncausal_cross_length_ragged()
            ):
                raise ValueError(
                    "ragged is self-attention only (seqlen_q == seqlen_kv) unless "
                    "causal (top-left or bottom-right) is set, got "
                    f"{self.seqlen_q} != {self.seqlen_kv}"
                )
            if self.varlen:
                raise ValueError("ragged is not supported with varlen")
            if self.sliding_window > 0:
                raise ValueError(
                    "sliding_window needs whole tiles: "
                    f"{partial_tile_reason(self)} (the partial-tile path has no "
                    "window mask)"
                )
        else:
            if self.seqlen_q % self.block_m != 0:
                raise ValueError(
                    f"seqlen_q must be a multiple of block_m={self.block_m}, "
                    f"got {self.seqlen_q}"
                )
            if self.seqlen_kv % self.block_n != 0:
                raise ValueError(
                    f"seqlen_kv must be a multiple of block_n={self.block_n}, "
                    f"got {self.seqlen_kv}"
                )

        if self.num_kv_heads == 0 or self.num_query_heads % self.num_kv_heads:
            raise ValueError(
                f"num_query_heads ({self.num_query_heads}) must be a positive "
                f"multiple of num_kv_heads ({self.num_kv_heads})"
            )
        # Both decode fields always hold a known value; only the grid in use
        # checks its decode against the shape.
        if self.persist_decode not in self.supported_persist_decodes():
            raise ValueError(
                f"persist_decode must be one of "
                f"{sorted(self.supported_persist_decodes())}, "
                f"got {self.persist_decode!r}"
            )
        if self.nonpersist_decode not in self.supported_nonpersist_decodes():
            raise ValueError(
                f"nonpersist_decode must be one of "
                f"{sorted(self.supported_nonpersist_decodes())}, "
                f"got {self.nonpersist_decode!r}"
            )
        if self.chiplet_num_xcds <= 0:
            raise ValueError(
                f"chiplet_num_xcds must be positive, got {self.chiplet_num_xcds}"
            )
        if self.persistent:
            if self.num_persistent <= 0:
                raise ValueError(
                    f"num_persistent must be positive, got {self.num_persistent}"
                )
            if self.persist_decode != "auto":
                why = PERSIST_DECODES[self.persist_decode].check(self)
                if why:
                    raise ValueError(why)
        elif self.nonpersist_decode != "auto":
            why = NONPERSIST_DECODES[self.nonpersist_decode].check(self)
            if why:
                raise ValueError(why)
        if self.sliding_window < 0:
            raise ValueError(f"sliding_window must be >= 0, got {self.sliding_window}")
        if self.sliding_window > 0:
            if not self.causal and not self._supports_noncausal_window():
                raise ValueError("sliding_window>0 requires causal=True")
            if self.sliding_window % self.block_n:
                raise ValueError(
                    f"sliding_window ({self.sliding_window}) must be a multiple "
                    f"of block_n={self.block_n}"
                )
        if self.varlen:
            if self.persistent:
                raise ValueError("varlen is not supported with persistent=True")
            if not self.causal:
                raise ValueError("varlen requires causal=True")
        if not 1 <= self.waves_per_eu <= 8:
            raise ValueError(f"waves_per_eu must be in [1, 8], got {self.waves_per_eu}")

        if type(self.paged) is not bool:
            raise ValueError(f"paged must be a bool, got {type(self.paged).__name__}")
        if self.paged:
            if self.block_size <= 0:
                raise ValueError("paged=True requires block_size > 0")
            if self.block_size & (self.block_size - 1):
                raise ValueError(
                    f"paged block_size ({self.block_size}) must be a power of two"
                )
            if self.block_size < 16:
                raise ValueError(f"paged block_size ({self.block_size}) must be >= 16")
            ok, why = paged_tile_check(self.block_size, self.block_m, self.block_n)
            if not ok:
                raise ValueError(why)
            if self.num_kv_blocks <= 0:
                raise ValueError("paged=True requires num_kv_blocks > 0")
            cache_bytes = paged_cache_bytes(self)
            if cache_bytes > 2**31 - 1:
                raise ValueError(
                    f"paged cache {cache_bytes} B exceeds i32 addressing (2 GiB)"
                )
            if self.batch != 1:
                raise ValueError("paged multi-sequence (batch>1) not yet implemented")
            if self.varlen:
                raise ValueError("paged varlen not yet implemented (single-seq only)")
            if self.persistent:
                raise ValueError(
                    "paged + persistent not yet implemented "
                    "(persistent builder is contiguous-only)"
                )
            if self.dtype not in ("fp16", "bf16"):
                raise ValueError(f"paged not yet implemented for dtype={self.dtype}")
            if self.seqlen_kv % self.block_n:
                # The padded keys of a partial KV tile would read stale page rows
                # (or block 0) instead of the zeros the contiguous bound gives.
                raise ValueError(
                    f"paged needs whole KV tiles: seqlen_kv ({self.seqlen_kv}) must be "
                    f"a multiple of block_n ({self.block_n})"
                )
            if not self.causal:
                raise ValueError("paged attention is causal-only")
            if self.causal_bottom_right:
                # The shifted diagonal is untested with paged K/V on both arches.
                raise ValueError(
                    "causal_bottom_right is not yet supported with paged KV"
                )
        if self.use_sinks and self.paged:
            raise ValueError("use_sinks is not yet supported with paged KV")
        if self.use_sinks and self.varlen:
            raise ValueError("use_sinks is not yet supported with varlen")

    @property
    def num_waves(self) -> int:
        return self.block_m // 32

    @property
    def dtype_ir(self):
        return _DTYPE_IR[self.dtype]

    @property
    def kv_elem_bytes(self) -> int:
        """Bytes per stored K/V element.

        2 on the shared spec: KV is stored at the compute dtype. A narrower KV
        format is an arch-specific knob, so the arch whose loader implements one
        overrides this (gfx950 fp8).

        This is the one arch override the SHARED checks read, via the KV extent
        in :func:`check_dense_spec_preflight`. The C++ mirror of this spec has
        no narrow-KV field, so it always computes that extent at 2 B, and a
        narrow-KV spec would be sized as its wide twin there. Nothing hands the
        mirror such a spec today: the field lives on the arch subclass, which
        the mirror does not carry, exactly like ``kv_segments``, ``emit_lse``
        and ``wide_lds_dma``. Giving the mirror a narrow KV format means giving
        it the field and the width, not only this property.
        """
        return 2

    @property
    def num_queries_per_kv(self) -> int:
        return self.num_query_heads // self.num_kv_heads

    @property
    def _aligned_causal(self) -> bool:
        """Causal attention on the plain dense or paged layout: where the auto
        block orders were measured."""
        moving_diagonal = self.causal_bottom_right and self.seqlen_q != self.seqlen_kv
        return (
            balance_causal(self)
            and not moving_diagonal
            and not self.ragged
            and not self.varlen
        )

    @property
    def resolved_persist_decode(self) -> str:
        """Resolve the persistent auto policy."""
        if self.persist_decode != "auto":
            return self.persist_decode
        gqa = self.num_queries_per_kv
        nqb = (self.seqlen_q + self.block_m - 1) // self.block_m
        work = nqb * self.num_query_heads * self.batch
        if self._aligned_causal:
            if self.interleave:
                return PersistQbMajor.name  # the only decode interleave applies to
            # Swizzled Head-first measured ahead of every other order on causal
            # MHA with more than about 8 grid-stride rounds of work.
            if (
                gqa == 1
                and PERSIST_DECODES[PersistHqMinorSwz.name].check(self) is None
                and work > 8 * self.num_persistent
            ):
                return PersistHqMinorSwz.name
            # Batch is the fastest digit and xcd = wi % num_xcds, so with fewer
            # batches than XCDs the second digit still picks the XCD:
            # bt_hkv_minor then gives each XCD one kv head. From there on the
            # rule below measured ahead.
            if self.batch < self.chiplet_num_xcds:
                return PersistBtHkvMinor.name
        per_hkv = gqa * nqb * self.batch
        if gqa > 1 and per_hkv >= 2 * self.num_persistent:
            return PersistHkvMajor.name
        return PersistQbMajor.name

    @property
    def resolved_nonpersist_decode(self) -> str:
        """Resolve the non-persistent auto policy. The existing qb_minor grid
        stays the best measured order without causal masking."""
        if self.nonpersist_decode != "auto":
            return self.nonpersist_decode
        if not self._aligned_causal:
            return NonpersistQbMinor.name
        # Swizzled Head-first measured ahead of every other order, persistent
        # or not, on causal MHA with enough query blocks per head and enough
        # work per CU; it loses on GQA and on small problems.
        nqb = (self.seqlen_q + self.block_m - 1) // self.block_m
        hq = self.num_query_heads
        if (
            not self.paged  # not measured with paged K/V
            and hq == self.num_kv_heads
            and hq % self.chiplet_num_xcds == 0
            and nqb >= 16
            and self.batch * hq * nqb >= 8192
        ):
            return NonpersistHqMinorSwz.name
        return NonpersistBtHkvMinor.name

    @property
    def runtime_param_fields(self) -> tuple[str, ...]:
        """Spec fields this kernel reads as runtime kernel params instead of
        baking into the body, so they must NOT split cache identity -- one
        compiled kernel serves every value of them.

        Empty here: the base contract is that the whole problem shape is baked.
        A subclass whose body emits a field as a param declares it by overriding
        this, and ``attention_dense_cache_key`` excludes it. Declaring a field
        that the body still bakes is a cache collision, which is why the
        declaration lives on the spec that owns the body rather than in the
        shared key function.

        NOTE: this does not drive the symbol name -- each spec curates its own
        name parts by hand, and the two must be kept in sync deliberately.

        Getting that wrong is not cosmetic: a field dropped from the key but kept
        in the name gives two specs that share ONE cache slot two DIFFERENT
        symbols, and ``run_attention_dense_torch``'s ``assert art.kernel_name ==
        spec.kernel_name()`` then fires on the second one served from that slot.
        ``Gfx942AttentionDenseSpec`` is the live example: it appends ``_b{batch}``
        (batch sized its buffer-resource extents), so declaring ``batch`` here
        obliged it to drop that token in the same change -- and declaring the
        head counts obliged it to drop ``hq``/``kv`` (via ``_head_name_parts``).

        Deriving the name FROM this tuple would make the two correct by
        construction. It does not today, which is the blocker for AOT packaging
        and per-batch specialization, where the symbol IS the identity.
        """
        return ()

    @property
    def runtime_shape(self) -> bool:
        """Whether the body reads the problem shape only from its kernel params.
        False here, matching the base contract that the whole shape is baked; each
        arch spec that owns a runtime-shape body overrides it."""
        return False

    @property
    def fastdiv_divisors(self) -> tuple[str, ...]:
        """The runtime divisors the persistent work decode divides by on every
        grid-stride iteration, in kernarg order. Empty off the runtime-shape
        persistent grid (the non-persistent grid divides once per CTA).

        Each one gets a host-computed magic multiplier and shift
        (:func:`~kernels.common.attention_dense_decode.fastdiv_kernargs`), so the
        in-loop divide stays a mul-hi, an add and a shift instead of the backend's
        software integer division. Each decode class declares its own
        (``PersistDecode.fastdiv_divisors``); a decode without the kv head as a digit
        lists ``gqa`` for ``hkv = hq / gqa``.

        A function of the resolved decode order only, never of the shape, so it is
        fixed by the cache key: the key carries the resolved order on the persistent
        grid (``attention_dense_cache_key``)."""
        if not (self.persistent and self.runtime_shape):
            return ()
        return PERSIST_DECODES[self.resolved_persist_decode].fastdiv_divisors

    @property
    def runtime_kernarg_fields(self) -> tuple[str, ...]:
        """The full runtime-kernarg ABI after ``scale``: :attr:`runtime_param_fields`,
        then a ``<divisor>_magic`` / ``<divisor>_shift`` i32 pair per
        :attr:`fastdiv_divisors` entry. The body's param declarations, the arch's
        ``attention_dense_signature`` and ``attention_dense_runtime_args`` all read
        this one tuple. The fast-division pairs are derived values, not spec fields,
        so they play no part in the cache key."""
        return self.runtime_param_fields + tuple(
            f"{d}_{part}" for d in self.fastdiv_divisors for part in ("magic", "shift")
        )

    def _layout_name_parts(self) -> tuple[str, ...]:
        return ()

    def _shape_name_parts(self) -> tuple[str, ...]:
        """Name tokens for the baked problem shape. A subclass whose kernel takes
        the shape as runtime params (so one kernel serves every batch/seqlen)
        overrides this to drop sq/sk from the symbol name."""
        return (f"sq{self.seqlen_q}", f"sk{self.seqlen_kv}")

    def _head_name_parts(self) -> tuple[str, ...]:
        """Name tokens for the baked head counts. A subclass whose kernel takes
        the head counts as runtime params overrides this to drop hq/kv."""
        return (f"hq{self.num_query_heads}", f"kv{self.num_kv_heads}")

    def _algorithm_name_parts(self) -> tuple[str, ...]:
        return ("lazyrs",) if self.lazy_rescale else ()

    def _kv_storage_name_parts(self) -> tuple[str, ...]:
        """Name tokens for a narrow KV storage format, empty on the shared spec.

        KV at the compute dtype needs no token. The arch whose loader decodes a
        narrower format overrides this, so the shared spec never reads a field
        it does not declare and its C++ mirror stays in step with it.
        """
        return ()

    def _persist_decode_name_part(self) -> str:
        return PERSIST_DECODES[self.resolved_persist_decode].tag

    def kernel_name(self) -> str:
        parts = [
            "rocke_attention_dense",
            f"d{self.head_size}",
            *self._head_name_parts(),
            f"bn{self.block_n}",
            self.dtype,
        ]
        # Kept in the shared name, at this position, so an fp8 kernel can never
        # share a symbol with its bf16 twin. The arch spec supplies the token.
        parts.extend(self._kv_storage_name_parts())
        if self.block_m != DEFAULT_DENSE_TILE_GEOMETRY["block_m"]:
            parts.append(f"bm{self.block_m}")
        if 128 // self.head_size > 1:
            parts.append(f"kpad{self.lds_k_group_pad}")
        parts.extend(self._layout_name_parts())
        parts.extend(self._shape_name_parts())
        parts.append("causal" if self.causal else "full")
        if self.causal_bottom_right:
            parts.append("br")
        parts.extend(self._band_name_parts())
        if self.ragged:
            parts.append("ragged")
        if self.sliding_window > 0:
            parts.append(f"swa{self.sliding_window}")
        if self.use_sinks:
            parts.append("sinks")
        if self.varlen:
            parts.append("varlen")
        if self.paged:
            parts.extend((f"pgd{self.block_size}", f"nb{self.num_kv_blocks}"))
        parts.extend(self._algorithm_name_parts())
        if self.persistent:
            parts.append(f"persist{self.num_persistent}")
            decode = self._persist_decode_name_part()
            if decode:
                parts.append(decode)
            if self.interleave:
                parts.append("intl")
        else:
            decode = NONPERSIST_DECODES[self.resolved_nonpersist_decode].tag
            if decode:
                parts.append(decode)
        if self.chiplet_num_xcds != 8:
            parts.append(f"xcd{self.chiplet_num_xcds}")
        return kernel_name_join(*parts)


#: KV-cache storage formats a dense spec may declare. ``None`` (the default)
#: keeps KV at the compute dtype. Shared by every arch's dense spec so the two
#: ``__post_init__`` validations cannot admit different sets.
KV_STORAGE_DTYPES = frozenset({"fp8e4m3"})


@dataclass(frozen=True)
class Fp8KvStorageSpecMixin:
    """The fp8 KV-cache storage knob, shared by the arch dense specs.

    ``None`` keeps K/V at the compute dtype. ``"fp8e4m3"`` reads 1-byte fp8 K/V
    and dequantises to the compute dtype in the loader, leaving Q alone. The
    *encoding* of that byte is the target's native e4m3, FNUZ on the
    ``gfx9_mfma`` family and OCP on gfx950, and is checked on the host by
    :func:`require_fp8_kv_dtype`.

    Mixed into each arch spec rather than folded into the shared base, because
    the base is the class the C++ engine mirrors and only an arch's own loader
    decodes fp8. List it BEFORE the base in the bases so these definitions win,
    and call :meth:`validate_kv_storage_dtype` from the arch's ``__post_init__``:
    the mixin deliberately defines no ``__post_init__`` of its own, so it cannot
    silently swallow or reorder an arch's validation.
    """

    kv_storage_dtype: str | None = field(default=None, kw_only=True)

    @property
    def kv_elem_bytes(self) -> int:
        """1 byte per stored K/V element under fp8 KV, else the shared 2."""
        return 1 if self.kv_storage_dtype == "fp8e4m3" else 2

    def validate_kv_storage_dtype(self) -> None:
        """Reject a storage format no loader implements."""
        if (
            self.kv_storage_dtype is not None
            and self.kv_storage_dtype not in KV_STORAGE_DTYPES
        ):
            raise ValueError(
                f"kv_storage_dtype must be None or one of "
                f"{sorted(KV_STORAGE_DTYPES)}, got {self.kv_storage_dtype}"
            )

    def _kv_storage_name_parts(self) -> tuple[str, ...]:
        # fp8 KV changes the emitted loader, so it must split the symbol:
        # without this an fp8 and a bf16 spec at one shape share a kernel name.
        return (f"kv{self.kv_storage_dtype}",) if self.kv_storage_dtype else ()


#: The two e4m3 encodings an fp8 KV loader can be handed. Compared by name so
#: no torch import is needed (torch is optional in this tree), which also makes
#: the two spellings distinguishable without a dtype object.
OCP_FP8_KV_DTYPE = "torch.float8_e4m3fn"
FNUZ_FP8_KV_DTYPE = "torch.float8_e4m3fnuz"


class RuntimeShapeSpecMixin:
    """What a runtime-shape dense body changes in its spec's identity.

    One runtime-shape binary serves every batch, sequence length and head
    count: it reads them as kernel params, so they leave the cache key
    (:attr:`runtime_param_fields`) and the symbol must not claim ``sq``/``sk``
    or ``hq``/``kv``. Mix in ahead of :class:`AttentionDenseSpec`; the per-arch
    dense specs share it.
    """

    runtime_shape: bool

    @property
    def runtime_param_fields(self) -> tuple[str, ...]:
        """The shape fields this body reads *only* from its kernel params, and so
        the fields ``attention_dense_cache_key`` may drop.

        Gated on ``runtime_shape``, not on ``_has_shape_params``: taking a field as
        a kernarg is necessary but not sufficient: a sub-mode that also bakes the
        field elsewhere would be a cache collision if it declared it here.

        The tuple also opens the ABI: the body declares one i32 param per field, in
        this order, after ``scale`` (then the fast-division params of
        :attr:`runtime_kernarg_fields`), and :func:`attention_dense_signature` /
        :func:`attention_dense_runtime_args` read the same tuple -- so the kernel and
        its launchers cannot skew. Kept in sync with ``kernel_name`` by hand, which
        drops ``sq``/``sk`` (via :meth:`_shape_name_parts`), ``hq``/``kv`` (via
        :meth:`_head_name_parts`) and ``b{batch}`` for exactly this tuple.

        The head counts ride along: one binary serves every (num_query_heads,
        num_kv_heads) pair by reading them as kernargs and deriving the token
        strides and GQA ratio at launch. The grid still takes num_query_heads
        host-side, which never bakes into the binary.
        """
        if not self.runtime_shape:
            return ()
        return ("batch", "seqlen_q", "seqlen_kv", "num_query_heads", "num_kv_heads")

    def _shape_name_parts(self) -> tuple[str, ...]:
        return () if self.runtime_shape else super()._shape_name_parts()

    def _head_name_parts(self) -> tuple[str, ...]:
        return () if self.runtime_shape else super()._head_name_parts()


def fp8_kv_dtype_for_arch(arch: str) -> str:
    """The one e4m3 encoding an fp8 KV loader decodes correctly on ``arch``.

    The dequant chain the loaders emit (``cvt_pk_f32_fp8x4``) is *identical IR*
    on every target, but the hardware decodes the byte as its own native fp8
    format: e4m3fnuz (bias 8, no inf, a single NaN at 0x80, no -0) on the
    ``gfx9_mfma`` family, OCP e4m3fn (bias 7, no inf either -- the "fn" is
    finite -- with NaN at 0x7f/0xff) on gfx950 and gfx11. Handing a kernel the
    other encoding is not an error the kernel can detect -- it silently decodes
    to different numbers -- so the dtype is checked on the host instead. The
    max-magnitude byte makes the gap concrete: 0x7f is 240 under FNUZ and NaN
    under OCP.

    ``ArchTarget.target_family`` against ``_FNUZ_FP8_TARGET_FAMILIES`` is the
    SSOT discriminator, the same one ``fmha_fwd_fp8.is_valid_spec``,
    ``attention_unified._reject_fp8_format_arch_mismatch`` and
    ``dispatch.attention.tuning_specs.validate_explicit_fp8_encoding`` use. See
    the G3 note in ``kernels.common.fmha_fwd_fp8`` for the full statement.
    """
    from rocke.core.arch import ArchTarget, base_arch_from_target_id

    from .fmha_fwd_fp8 import _FNUZ_FP8_TARGET_FAMILIES

    if not arch or not arch.strip():
        raise ValueError(
            "fp8 KV dtype check needs an explicit arch; the correct encoding "
            "differs per target (FNUZ on gfx9_mfma, OCP on gfx950) and "
            "guessing it would defeat the check"
        )
    # Accept a decorated target ID ("gfx942:sramecc+") and mixed case: it is
    # what a HIP device query returns, and ArchTarget.from_gfx does not take it.
    #
    # FOLLOW-UP: _FNUZ_FP8_TARGET_FAMILIES is a single source of
    # truth, but this two-line derivation off it is now repeated at five
    # independent sites -- here, dispatch/attention/tuning_specs.py,
    # attention_unified.py, and two benchmarks under benchmarks/. The other four
    # pass `arch` to ArchTarget.from_gfx raw, so each one raises KeyError on the
    # decorated or upper-case string a HIP device query actually returns. They
    # are reached with already-normalised arch names today, which is why this is
    # latent rather than broken. Folding all five into one arch_fp8_is_fnuz(arch)
    # next to _FNUZ_FP8_TARGET_FAMILIES fixes that in one place.
    target = ArchTarget.from_gfx(base_arch_from_target_id(arch.strip().lower()))
    if target.target_family in _FNUZ_FP8_TARGET_FAMILIES:
        return FNUZ_FP8_KV_DTYPE
    return OCP_FP8_KV_DTYPE


def require_fp8_kv_dtype(named_tensors, *, arch: str) -> None:
    """Raise unless every ``(name, tensor)`` carries ``arch``'s native fp8 e4m3.

    The single home of the fp8 K/V dtype rule. It lives beside
    :attr:`AttentionDenseSpec.kv_elem_bytes`, which is what makes the rule
    load-bearing, so the dispatch binding and the runner enforce one wording
    instead of two. ``kernels`` may not import ``dispatch``, so a checker that
    both layers share has to live here.

    Parametrised by ``arch`` rather than pinned to OCP: gfx950 dense wants OCP
    and gfx942 dense wants FNUZ, and a second copy of the rule for the second
    arch is how the two wordings drift. A bf16 tensor, or the *other* e4m3
    spelling, is rejected either way -- both are read as the native encoding
    and silently produce wrong output.
    """
    expected = fp8_kv_dtype_for_arch(arch)
    label = "FNUZ" if expected == FNUZ_FP8_KV_DTYPE else "OCP"
    for name, tensor in named_tensors:
        dtype = getattr(tensor, "dtype", None)
        if str(dtype) != expected:
            raise ValueError(
                f"fp8 dense on {arch} expects {label} fp8 {name} ({expected}), "
                f"got {dtype!r}; {arch} decodes the fp8 byte as {label}, so a "
                "bf16 tensor or the other e4m3 encoding is read as "
                f"{label} and silently produces wrong output"
            )


def require_fp8_kv_scale(name: str, value, label: str) -> float:
    """Return one per-tensor fp8 dequant scale as a float, or raise.

    The companion of :func:`require_fp8_kv_dtype`, and the single home of the
    missing-scale rule. Both the dispatch binding and the runner enforce it, so
    it lives here for the same reason the dtype rule does: ``kernels`` may not
    import ``dispatch``. Defaulting a missing scale to 1.0 would silently
    dequantize at unit scale and produce wrong output, so it is refused.
    """
    if value is None:
        raise ValueError(
            f"{label} requires {name!r} (per-tensor dequant scale); pass "
            f"{name}=1.0 explicitly for unit-scale KV"
        )
    return float(value)


def attention_dense_cache_key(spec: AttentionDenseSpec, *, arch: str) -> tuple:
    """Cache identity: the arch, the concrete spec type, and every spec field
    that affects codegen.

    Fields the spec declares in ``runtime_param_fields`` are excluded -- its
    kernel reads them at runtime, so one compiled binary serves every value and
    they must not split identity. This is what collapses the AOT
    batch x seqlen instance explosion on the arches that opt in. Specs that
    declare nothing (the default) keep every field, so their identity is
    unchanged.

    The shape is the same on both paths, so callers never branch on it. The
    class object rather than its name keeps subclass identity
    (``Gfx942AttentionDenseSpec`` is not ``Gfx950AttentionDenseSpec``) without
    stringly-typing it; if a stable on-disk identity is ever needed, that wants
    ``__qualname__`` or a digest instead.

    The decode the body uses is keyed by its resolved order: ``persist_decode`` on
    the persistent grid, ``nonpersist_decode`` on the default grid. ``"auto"``
    resolves from the shape, and the order picks the work-decode body, so once the
    shape leaves the key the raw ``"auto"`` would let two shapes that resolve
    differently share one slot.
    """
    if not arch:
        raise ValueError("attention dense cache identity requires an explicit arch")
    skip = frozenset(spec.runtime_param_fields)

    def _value(name: str):
        if name == "persist_decode" and spec.persistent:
            return spec.resolved_persist_decode
        if name == "nonpersist_decode" and not spec.persistent:
            return spec.resolved_nonpersist_decode
        return getattr(spec, name)

    rest = tuple(
        (f.name, _value(f.name)) for f in _dataclass_fields(spec) if f.name not in skip
    )
    return (arch, type(spec), rest)


def check_dense_spec_preflight(spec: AttentionDenseSpec) -> tuple[bool, str]:
    """Return ``(ok, reason)`` for the checks every dense body shares.

    Each arch's ``supports_attention_dense`` calls this and then adds its own scope
    (dtype / head-size sets, deferred modes, private knobs, LDS budget, the tile
    divisibility its own DMA imposes). A check belongs HERE only if it reads
    base-spec fields only AND its verdict is the same for every dense body -- which
    is why the LDS budget stays per-arch (it needs the arch capacity and the body's
    tile math) and the mode rejections stay per-arch (gfx942 defers varlen, gfx950
    ships it).

    The four checks, in a load-bearing order:

    1. Re-run the dataclass validators, so a hand-built spec (or one smuggled past
       the frozen ctor) is rejected with a structured reason instead of an exception
       escaping this ``(bool, str)`` API. The CONCRETE type is reconstructed, not
       the base, so an arch's private knob validators run too; ``ZeroDivisionError``
       is caught alongside ``ValueError`` because ``__post_init__`` evaluates
       ``seqlen_kv % block_n`` BEFORE it validates ``block_n > 0``.
    2. Positive extents. Every dataclass validator is a divisibility test and
       Python's ``%`` is sign-following (``-256 % 256 == 0``, ``8 % -1 == 0``), so
       zero and negative shapes pass all of them. ``num_query_heads == 0`` is the
       worst: ``gqa = Hq // Hkv == 0`` emits ``sdiv i32 %hq, 0`` into the kernel.
    3. ``block_n`` divides the query tile. The causal KV clamp uses
       ``n_per = block_m // block_n``, a FLOOR, so an indivisible ``block_n``
       silently drops every key past the last whole sub-tile, and
       ``block_n > block_m`` makes ``n_per`` 0 -> zero-trip loop -> ``l == 0`` ->
       ``rcp(0)`` -> NaN. Neither fails loudly.
    4. 32-bit addressing. Offsets are built from IRBuilder add/mul, which lower to
       ``add nsw`` / ``mul nsw`` i32 -- signed overflow is UB, not a wrap, so LLVM
       may poison the whole address chain rather than merely read the wrong place.
       The buffer-resource ``num_records`` field is unsigned in hardware, but it is
       emitted through ``const_i32`` (no range check) and the voffset feeding it is
       signed i32 arithmetic, so the signed bound is the binding one on both paths.

       The UNIT differs per operand and is not cosmetic. K/V always go through a
       buffer resource, so they are bounded in bytes. Q is bounded in bytes only
       when ``ragged`` (the buffer-resource path, whose voffset is ``addr * 2``)
       and in elements otherwise (``global_load_vN`` takes an element index). O is
       element-addressed in every mode, despite ``_emit_o_store`` naming its
       address argument ``q_row_byte``. Bounding ragged Q in elements lets a spec
       between 2**30 and 2**31 elements through to a byte offset that overflows.

    Order matters between 2 and 4: a negative extent makes the products in 4
    vacuously true, so the sign check has to run first.

    On a kernel that takes the shape as runtime params (see
    ``runtime_param_fields``), check 4 is the ONLY defense. There the extent is a
    device-side ``mul`` of two kernargs rather than a constant folded at emission,
    so there is nothing in the IR to inspect -- and because those fields no longer
    split the launcher-cache key, the check has to run per launch rather than per
    compile. It does: every caller reaches ``supports`` before the cache lookup.
    """
    try:
        type(spec)(**{f.name: getattr(spec, f.name) for f in _dataclass_fields(spec)})
    except (ValueError, ZeroDivisionError) as e:
        return False, f"invalid {type(spec).__name__}: {e}"

    for name in (
        "batch",
        "seqlen_q",
        "seqlen_kv",
        "num_query_heads",
        "num_kv_heads",
        "head_size",
    ):
        value = getattr(spec, name)
        if value <= 0:
            return False, f"{name} must be positive, got {value}"

    if spec.block_m % spec.block_n != 0:
        return False, (
            f"block_n must divide the {spec.block_m}-row query tile (got "
            f"block_n={spec.block_n}; the spec also requires block_n % 32 == 0, so "
            f"use 32, 64, 128 or 256). Load-bearing for causal=True, where "
            f"n_per = {spec.block_m} // block_n floors and drops keys"
        )

    kv_bytes = (
        spec.batch
        * spec.seqlen_kv
        * spec.num_kv_heads
        * spec.head_size
        * spec.kv_elem_bytes
    )
    if kv_bytes >= INT32_LIMIT:
        return False, (
            f"K/V extent is {kv_bytes} B, at or past the 32-bit buffer-resource "
            f"limit ({INT32_LIMIT} B)"
        )
    qo_elems = spec.batch * spec.seqlen_q * spec.num_query_heads * spec.head_size
    if spec.ragged:
        # A ragged Q goes through a buffer resource whose num_records AND voffset
        # are both i32 BYTES, so the ceiling is half the element count the
        # element-offset paths get. O stays element-addressed even here.
        qo_bytes = qo_elems * 2
        if qo_bytes >= INT32_LIMIT:
            return False, (
                f"Q/O extent is {qo_bytes} B, at or past the 32-bit "
                f"buffer-resource limit ({INT32_LIMIT} B)"
            )
    elif qo_elems >= INT32_LIMIT:
        return False, (
            f"Q/O extent is {qo_elems} elements, at or past the 32-bit addressing "
            f"limit ({INT32_LIMIT})"
        )
    return True, ""


__all__ = [
    "AttentionDenseSpec",
    "DEFAULT_DENSE_TILE_GEOMETRY",
    "DENSE_MAX_SCALE",
    "DENSE_MIN_SCALE",
    "DENSE_TILE_GEOMETRIES",
    "INT32_LIMIT",
    "RuntimeShapeSpecMixin",
    "attention_dense_cache_key",
    "check_dense_scale",
    "check_dense_spec_preflight",
    "partial_tile_reason",
]
