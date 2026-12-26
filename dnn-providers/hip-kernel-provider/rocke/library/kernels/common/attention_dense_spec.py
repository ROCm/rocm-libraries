# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Architecture-neutral spec contract for dense attention kernels.

The base type contains only problem fields, geometry, and policies implemented by
both gfx942 and gfx950. Architecture-specific codegen knobs belong on concrete
subclasses in the owning kernel modules.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field, fields as _dataclass_fields
from types import MappingProxyType

from rocke.core.ir import BF16, F16
from rocke.helpers.attention_band import is_sliding_window_below_i32_far
from rocke.helpers.spec import (
    kernel_name_join,
    require_annotated_bool_fields,
    require_bool,
)

from kernels.common._attention_additive_bias import validate_dense_additive_bias
from kernels.common._attention_dense_paged import (
    paged_page_bytes,
    paged_tile_check,
    validate_paged_launch,
)
from kernels.common._attention_dense_varlen import validate_varlen_offsets
from kernels.common._attention_kv_addr_checks import (
    I32_KV_BUFFER_BYTES,
    kv_cache_needs_i64_addr,
)
from kernels.common._launch_aliasing import refuse_output_aliasing
from kernels.common._lse_store import validate_dense_lse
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
    # Paged only: one buffer resource per page with a 64-bit page base instead of
    # one i32-addressed resource over the whole cache. Required past the i32 range
    # (see ``__post_init__``); dispatch sets it from the smallest cache that holds
    # the request and binding raises it, never clears it, if the real cache needs it. A field rather
    # than derived from the cache so a small cache can be forced onto the i64 path.
    use_i64_kv_addr: bool = field(default=False, kw_only=True)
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
        # Every flag, the arch subclass's included, changes the kernel or its
        # ABI: a truthy non-bool such as "false" must be refused, not read as
        # True.
        require_annotated_bool_fields(self)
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
                    "NOT_YET_IMPLEMENTED: sliding_window needs whole tiles: "
                    f"{partial_tile_reason(self)} (the partial-tile path has no "
                    "window mask)"
                )
        elif not (self.paged and self.varlen):
            # Paged varlen handles each sequence's Q and KV tails in the kernel;
            # its seqlen_q / seqlen_kv are only the per-sequence maxima.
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
        # The kernels build q - sliding_window in i32 (the window's first key).
        ok, why = is_sliding_window_below_i32_far(self.sliding_window)
        if not ok:
            raise ValueError(why)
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
            if paged_page_bytes(self) > I32_KV_BUFFER_BYTES:
                # The bodies form a page's byte size (and the i32 path the in-page
                # offsets) in i32, on both address forms.
                raise ValueError(
                    f"paged page {paged_page_bytes(self)} B is past the i32 K/V "
                    f"buffer range ({I32_KV_BUFFER_BYTES:#x} B)"
                )
            if (
                kv_cache_needs_i64_addr(self.num_kv_blocks, paged_page_bytes(self))
                and not self.use_i64_kv_addr
            ):
                cache_bytes = self.num_kv_blocks * paged_page_bytes(self)
                raise ValueError(
                    f"paged cache {cache_bytes} B is past the i32 K/V "
                    f"buffer range ({I32_KV_BUFFER_BYTES:#x} B): set use_i64_kv_addr"
                )
            if not self.varlen and self.batch != 1:
                raise ValueError(
                    "paged multi-sequence (batch>1) needs varlen=True "
                    "(packed Q + cu_seqlens_q)"
                )
            if self.dtype not in ("fp16", "bf16"):
                raise ValueError(f"paged not yet implemented for dtype={self.dtype}")
            if not self.varlen and self.seqlen_kv % self.block_n:
                # The padded keys of a partial KV tile would read stale page rows
                # (or block 0) instead of the zeros the contiguous bound gives.
                # Paged varlen zeroes them in its V loads.
                raise ValueError(
                    f"paged needs whole KV tiles: seqlen_kv ({self.seqlen_kv}) must be "
                    f"a multiple of block_n ({self.block_n})"
                )
            if not self.causal:
                raise ValueError("paged attention is causal-only")
            if self.causal_bottom_right and not self.varlen:
                # The single-sequence paged body has no shifted diagonal; the varlen
                # body shifts it per sequence.
                raise ValueError(
                    "causal_bottom_right is not supported with paged=True unless "
                    "varlen=True"
                )
        elif self.use_i64_kv_addr:
            raise ValueError("use_i64_kv_addr requires paged=True")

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
        format is an arch-specific knob, so each arch whose loader implements
        one overrides this. Both gfx942 and gfx950 dense do, under fp8 KV.

        Both the paged cache bound and the K/V extent in
        :func:`check_dense_spec_preflight` use the concrete spec's width.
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
            and not (self.varlen and not self.paged)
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
    def paged_varlen_kv_clamp(self) -> bool:
        """Top-left causal paged varlen: the body clamps the causal bound to
        ``kv_len - 1`` and keeps the partial last KV tile out of the mask-free
        phases (``paged_kv_tail_tile``); bottom-right shifts the diagonal instead."""
        return (
            self.paged and self.varlen and self.causal and not self.causal_bottom_right
        )

    @property
    def resolved_nonpersist_decode(self) -> str:
        """Resolve the non-persistent auto policy. The existing qb_minor grid
        stays the best measured order without causal masking."""
        if self.nonpersist_decode != "auto":
            return self.nonpersist_decode
        if self.paged and self.varlen and self.batch > 1:
            # Packed sequences of different lengths: an order with the sequence as
            # the fastest digit puts each sequence on one XCD, so a long one runs on
            # a fraction of the GPU. A head band per XCD spreads every sequence.
            # A measured choice: re-measure it when the compiler or bodies change.
            if self.num_query_heads % self.chiplet_num_xcds == 0:
                return NonpersistHqMinorSwz.name
            return NonpersistQbMinor.name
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

    def _runtime_shape_fields(self) -> tuple[str, ...]:
        """:attr:`runtime_param_fields` of an arch's runtime-shape body: the shape,
        and with paged K/V the cache size ``num_kv_blocks``, whose ``nb`` name
        token the shared name drops with the shape tokens."""
        fields = ("batch", "seqlen_q", "seqlen_kv", "num_query_heads", "num_kv_heads")
        return fields + ("num_kv_blocks",) if self.paged else fields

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
            parts.append(f"pgd{self.block_size}")
            # Named exactly when the cache key keeps it. The C port gates the token
            # on its shape-parts flag: every arch body takes num_kv_blocks as a
            # kernarg together with the shape.
            if "num_kv_blocks" not in self.runtime_param_fields:
                parts.append(f"nb{self.num_kv_blocks}")
            if self.use_i64_kv_addr:
                parts.append("i64kv")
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

    Behaviour only: the ``kv_storage_dtype`` FIELD stays declared on each arch
    spec, and this mixin must never declare one. ``attention_dense_cache_key``
    builds an ORDERED tuple over ``dataclasses.fields``, so a field declared
    here would sort ahead of the arch's own fields and move every gfx950
    ``spec_hash`` -- including the non-fp8 ones -- while changing no value.
    ``TestGfx950ScalarKnobGates`` pins those hashes and is what catches it.
    """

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


#: The two e4m3 encodings an fp8 KV loader can be handed, in rocKE's own dtype
#: names (``rocke.runtime.device_array.array_info`` reports these). gfx950
#: decodes the byte as OCP, the gfx9_mfma family as FNUZ.
OCP_FP8_KV_DTYPE = "fp8e4m3"
FNUZ_FP8_KV_DTYPE = "fp8e4m3fnuz"

#: ``str(torch.float8_e4m3fn)``. ``torch_interop._TORCH_ELEMENT_TYPE`` folds this
#: onto :data:`OCP_FP8_KV_DTYPE`, the 8-bit storage name a rocKE device array also
#: carries, so ``array_info`` alone cannot tell a positive OCP claim from encoding
#: agnostic bytes. The raw torch dtype string can.
OCP_FP8_TORCH_DTYPE = "torch.float8_e4m3fn"


def declares_ocp_fp8(array) -> bool:
    """True when ``array`` NAMES the OCP e4m3 encoding, as only a torch tensor can.

    A rocKE ``DeviceArray`` / ``HostArray`` of the same bytes is ``"fp8e4m3"``,
    which says 8-bit e4m3 storage and nothing about the exponent bias, so it is
    not a claim and this returns False for it.
    """
    return str(getattr(array, "dtype", "")) == OCP_FP8_TORCH_DTYPE


def fp8_kv_dtypes_for_arch(arch: str) -> tuple[str, ...]:
    """The e4m3 dtype names an fp8 KV loader accepts on ``arch``.

    The dequant chain the loaders emit (``cvt_pk_f32_fp8x4``) is *identical IR*
    on every target, but the hardware decodes the byte as its own native fp8
    format: e4m3fnuz (bias 8, no inf, a single NaN at 0x80, no -0) on the
    ``gfx9_mfma`` family, OCP e4m3fn (bias 7, no inf either -- the "fn" is
    finite -- with NaN at 0x7f/0xff) on gfx950 and gfx11. Handing a kernel the
    other encoding is not an error the kernel can detect -- it silently decodes
    to different numbers -- so the dtype is checked on the host instead. The
    max-magnitude byte makes the gap concrete: 0x7f is 240 under FNUZ and NaN
    under OCP.

    ``fmha_fwd_fp8.arch_fp8_is_fnuz`` is the derivation off
    ``_FNUZ_FP8_TARGET_FAMILIES`` used here, by
    ``attention_unified._reject_fp8_format_arch_mismatch``, by
    ``dispatch.attention.tuning_specs.validate_explicit_fp8_encoding`` and by
    the fp8 decode benchmarks, so those callers normalise the arch string the
    same way. ``fmha_fwd_fp8.is_valid_spec`` is NOT yet among them: it needs an
    ``ArchTarget`` for its other facts and still reads ``target_family`` off
    that lookup, so a decorated or upper-case arch is refused there rather than
    normalised. Routing it through the helper would change which arch strings
    it accepts, and its C++ twin would have to move in the same change, so it
    is left alone deliberately. See the G3 note in
    ``kernels.common.fmha_fwd_fp8`` for the full statement.

    Why a FNUZ arch takes *two* names and an OCP arch takes one: the encodings
    share a bit layout, and rocKE only names the FNUZ one. ``"fp8e4m3"`` is the
    8-bit e4m3 *storage* type -- what a ``DeviceArray`` carries, and what
    ``torch.float8_e4m3fn`` maps to (``torch_interop._TORCH_ELEMENT_TYPE``) --
    so it makes no claim about which bias the bytes were quantised with. A
    FNUZ target therefore accepts it and decodes it as FNUZ, which is the only
    thing the hardware can do. ``"fp8e4m3fnuz"`` is a *positive* claim of the
    FNUZ encoding that only a torch tensor can make, so an OCP target refuses
    it. The encoding the caller actually intends is gated a layer up, on the
    request, by ``dispatch.attention.tuning_specs.validate_explicit_fp8_encoding``.
    """
    from .fmha_fwd_fp8 import arch_fp8_is_fnuz

    if arch_fp8_is_fnuz(arch):
        return (OCP_FP8_KV_DTYPE, FNUZ_FP8_KV_DTYPE)
    return (OCP_FP8_KV_DTYPE,)


def require_fp8_kv_dtype(named_arrays, *, arch: str) -> None:
    """Raise unless every ``(name, array)`` carries ``arch``'s native fp8 e4m3.

    The single home of the fp8 K/V dtype rule. It lives beside
    :attr:`AttentionDenseSpec.kv_elem_bytes`, which is what makes the rule
    load-bearing, so the dispatch binding and the runner enforce one wording
    instead of two. ``kernels`` may not import ``dispatch``, so a checker that
    both layers share has to live here. Each array is anything
    :func:`rocke.runtime.device_array.array_info` describes.

    Parametrised by ``arch`` rather than pinned to OCP: gfx950 dense decodes
    the byte as OCP and gfx942 dense decodes it as FNUZ, and a second copy of
    the rule for the second arch is how the two wordings drift. What each arch
    accepts, and why the FNUZ list is the longer one, is
    :func:`fp8_kv_dtypes_for_arch`. A non-fp8 array (bf16, fp16) is refused
    either way: its bytes would be read as fp8 codes and silently produce
    wrong output.

    A torch tensor NAMES its encoding even where ``array_info`` folds the OCP
    spelling onto the storage name, so :func:`declares_ocp_fp8` reads it back
    and a FNUZ target refuses it. Accepting it would halve every value, and
    OCP ``-0`` (0x80) is the FNUZ NaN, so one such key poisons every row that
    attends to it.
    """
    from rocke.runtime.device_array import array_info

    accepted = fp8_kv_dtypes_for_arch(arch)
    label = "FNUZ" if FNUZ_FP8_KV_DTYPE in accepted else "OCP"
    for name, array in named_arrays:
        if label == "FNUZ" and declares_ocp_fp8(array):
            raise ValueError(
                f"fp8 dense on {arch} expects FNUZ fp8 {name}, got a torch "
                f"{OCP_FP8_TORCH_DTYPE!r} tensor, which names the OCP "
                f"encoding; {arch} decodes the byte as FNUZ, which halves "
                "every value and reads OCP -0 (0x80) as NaN. Quantise K/V on "
                "the FNUZ grid, or pass the bytes as a rocKE device array, "
                "which names the 8-bit storage and claims no encoding"
            )
        dtype = array_info(array).dtype
        if dtype not in accepted:
            raise ValueError(
                f"fp8 dense on {arch} expects {label} fp8 {name} "
                f"({' or '.join(accepted)}), got {dtype!r}; {arch} decodes the "
                f"fp8 byte as {label}, so a non-fp8 array or the other e4m3 "
                f"encoding is read as {label} and silently produces wrong output"
            )


def refuse_kv_dtype_the_body_cannot_read(named_arrays, spec, *, kv=True) -> None:
    """Raise when an operand's dtype is not the one the body reads.

    The mirror of :func:`require_fp8_kv_dtype`, and the direction nothing else
    caught. A body built for 2-byte operands has the width baked into every
    load and stride it emits, so a narrower or wider array is not read as the
    wrong numbers in the right places -- it walks the wrong part of the buffer.
    fp8 K/V is the case that matters most (each PAIR of bytes becomes one
    element, half the cache is read, nothing is dequantised) and it is named in
    full below, but u8, bf8e5m2 and fp32 all fail the same way. The check is
    on the WIDTH rather than on a list of e4m3 names for that reason: a
    name-based guard lets every other mismatched dtype fall through to the
    shape check, which compares element counts and cannot see a width.

    ``kv=False`` checks Q and O, which have no storage knob at all: the spec's
    dtype is the only width either can be, so the fp8 branch cannot apply and
    the wording drops the KV-specific advice. They went unchecked for the same
    reason K/V did, and a wrongly typed Q reaches the launch and reads the
    wrong half of its own tensor rather than being refused.

    The stray-scale refusal beside this one only fires when the caller also
    passes ``k_scale``/``v_scale``, and a caller who believes the spec is fp8
    passes neither and never finds out.

    Only a DESCRIBABLE dtype is checked. The dense runners accept a raw device
    address where the launch checks allow one, which carries no dtype at all,
    so this never turns an undescribable operand into an error.
    """
    from rocke.runtime.device_array import array_info

    fp8 = (OCP_FP8_KV_DTYPE, FNUZ_FP8_KV_DTYPE)
    for name, array in named_arrays:
        try:
            dtype = array_info(array).dtype
        except Exception:  # noqa: BLE001 - not describable, so not a claim
            continue
        if dtype == spec.dtype:
            continue
        if kv and dtype in fp8:
            raise ValueError(
                f"{name} is {dtype!r} but spec.kv_storage_dtype is None; the "
                "body reads KV at the Q dtype's width, so it would take each "
                "pair of fp8 bytes as one element, walk half the cache at the "
                "wrong stride and dequantise nothing. Build the spec with "
                "kv_storage_dtype='fp8e4m3' (and pass k_scale / v_scale), or "
                "pass K/V in the spec's dtype"
            )
        if kv:
            raise ValueError(
                f"{name} is {dtype!r} but the spec reads KV as {spec.dtype!r} "
                "(spec.kv_storage_dtype is None); the element width is baked "
                "into every KV load and stride the body emits, so the kernel "
                "would walk the wrong part of the cache rather than read the "
                "right elements wrongly. Pass K/V in the spec's dtype"
            )
        raise ValueError(
            f"{name} is {dtype!r} but the spec is built for {spec.dtype!r}; "
            "the element width is baked into every load and store the body "
            "emits, and Q and O have no storage knob to reinterpret them, so "
            f"the kernel would walk the wrong part of {name}. Pass it in the "
            "spec's dtype"
        )


def validate_dense_sinks(spec, q, sinks) -> None:
    """Raise unless ``sinks`` matches ``spec.use_sinks``.

    With sinks on, ``sinks`` is the per-query-head sink logit: a contiguous
    ``[num_query_heads]`` GPU array in q's dtype. Without, it must be ``None``.
    The single home of the rule both dense runners enforce. ``q`` and ``sinks``
    are anything :func:`rocke.runtime.device_array.array_info` describes.
    """
    if not spec.use_sinks:
        if sinks is not None:
            raise ValueError("sinks provided but spec.use_sinks is False")
        return
    if sinks is None:
        raise ValueError("spec.use_sinks=True requires sinks that are not None")
    from rocke.runtime.device_array import array_info

    info = array_info(sinks)
    if info.shape != (spec.num_query_heads,):
        raise ValueError(
            f"sinks must have shape ({spec.num_query_heads},), got {info.shape}"
        )
    q_dtype = array_info(q).dtype
    if info.dtype != q_dtype:
        raise ValueError(f"sinks dtype {info.dtype} must match q dtype {q_dtype}")
    if not info.is_contiguous():
        raise ValueError("sinks must be contiguous")
    if info.device is None:
        raise ValueError("sinks must be a GPU array")


def validate_dense_launch(
    spec: AttentionDenseSpec,
    *,
    q: object,
    k: object,
    v: object,
    out: object,
    lse: object = None,
    cu_seqlens_q: object = None,
    cu_seqlens_kv: object = None,
    block_tables: object = None,
    kv_lens: object = None,
    sinks: object = None,
    additive_bias: object = None,
    validate_paged: bool = True,
    unsafe_skip_varlen_validation: bool = False,
) -> tuple[int, int, int] | None:
    """Every host check of a dense launch's inputs, in the order both dense
    runners need: the paged metadata and caches
    (:func:`kernels.common._attention_dense_paged.validate_paged_launch`), the
    sinks (:func:`validate_dense_sinks`), the additive bias
    (:func:`kernels.common._attention_additive_bias.validate_dense_additive_bias`),
    the LSE buffer (:func:`kernels.common._lse_store.validate_dense_lse`, whose
    presence checks must fail before any input is touched), the q/k/v/out
    shapes (:func:`validate_dense_tensor_shapes`), out held apart from the sinks
    and the bias the kernel reads while it writes out
    (:func:`kernels.common._launch_aliasing.refuse_output_aliasing`; out against
    q, k and v is the stride admission's), and a packed launch's offsets
    against those shapes
    (:func:`kernels.common._attention_dense_varlen.validate_varlen_offsets`).

    ``validate_paged=False`` skips the synchronized checks of the paged contents
    (block table, ``kv_lens`` and, for paged varlen, ``cu_seqlens_q``).
    ``unsafe_skip_varlen_validation=True`` skips the offsets of a contiguous
    varlen launch without LSE or an additive bias (with either they always run);
    the caller then guarantees what the check enforces: the kernel trusts the
    offsets, and lengths that are no tile multiples, past the maxima or out of
    order make it read and write rows outside their sequence, the last one past
    the end of ``out``. A paged varlen launch takes its KV lengths from
    ``kv_lens``, checked by the paged launch check instead. The views' layout is
    not checked here: each runner then admits the q/k/v/out strides
    (:func:`kernels.common._attention_dense_strides.admit_dense_launch_strides`),
    which refuses a layout the body cannot read, with its reason.
    The arrays are anything :func:`rocke.runtime.device_array.array_info`
    describes, or a raw device address where the checks allow one.

    Returns the additive bias's launch strides (batch, head, query row), or
    ``None`` when ``spec.use_additive_bias`` is off.
    """
    from rocke.runtime.device_array import array_info

    validate_paged_launch(
        spec,
        k,
        v,
        block_tables,
        kv_lens,
        validate_paged,
        q=q,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
    )
    validate_dense_sinks(spec, q, sinks)
    # q is read only for a bias launch: plain launches may pass placeholder operands.
    bias_strides = validate_dense_additive_bias(
        spec,
        additive_bias,
        device=array_info(q).device if spec.use_additive_bias else None,
    )
    validate_dense_lse(
        spec,
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        block_tables=block_tables,
        kv_lens=kv_lens,
        sinks=sinks,
        additive_bias=additive_bias,
    )
    validate_dense_tensor_shapes(spec, q=q, k=k, v=v, out=out)
    refuse_output_aliasing(
        "out",
        out,
        {"sinks": sinks, "additive_bias": additive_bias},
    )
    # The additive bias is sized by the spec maxima and loaded unmasked, by
    # in-sequence position, so a bias launch checks its offsets even with
    # unsafe_skip_varlen_validation. Paged varlen takes its KV lengths from kv_lens
    # (validate_paged_launch checks them), and its K is no packed tensor.
    biased = bias_strides is not None
    require_bool(
        "unsafe_skip_varlen_validation",
        unsafe_skip_varlen_validation,
        what="validate_dense_launch",
    )
    if (
        spec.varlen
        and not spec.paged
        and (spec.emit_lse or biased or not unsafe_skip_varlen_validation)
    ):
        validate_varlen_offsets(
            spec,
            cu_seqlens_q,
            cu_seqlens_kv,
            q_tokens=int(q.shape[0]),
            kv_tokens=int(k.shape[0]),
            device=array_info(q).device,
        )
    return bias_strides


def validate_dense_tensor_shapes(
    spec: AttentionDenseSpec,
    *,
    q: object,
    k: object,
    v: object,
    out: object,
) -> None:
    """Hold q/k/v/out to the shapes the spec sizes the kernel for.

    The spec's batch, sequence lengths and head counts reach the kernel as
    strides, the GQA divide and the buffer-resource extents (runtime kernargs on
    the runtime-shape grid, baked constants elsewhere), and nothing on the
    device checks them against the allocation, so a tensor of another shape is
    read out of range with no error. The rule
    both dense runners enforce (through :func:`validate_dense_launch`):

    * dense (also ragged, whose spec carries the true lengths): q/out
      ``[batch, seqlen_q, Hq, D]`` and k/v ``[batch, seqlen_kv, Hkv, D]``;
    * packed varlen: ``[tokens, heads, D]``, q and out with one token count, k
      and v with another (the offsets are checked against those counts);
    * paged: q/out as dense; the K/V caches are
      :func:`kernels.common._attention_dense_paged.validate_paged_launch`'s.

    The views' strides are the runners' stride admission's
    (:func:`kernels.common._attention_dense_strides.admit_dense_launch_strides`).
    A raw device address (an int, as the SDPA replay passes) carries no shape,
    so a dense launch skips it; a packed launch needs every tensor described.
    """
    tensors = {"q": q, "out": out}
    if not spec.paged:
        tensors.update(k=k, v=v)
    token_counts = {}
    for name, tensor in tensors.items():
        shape = _launch_shape(spec, name, tensor)
        if shape is None:
            continue
        expected = _expected_dense_dims(spec, name)
        if len(shape) != len(expected) or any(
            want is not None and got != want for got, (_, want) in zip(shape, expected)
        ):
            layout = ", ".join(
                dim if want is None else f"{dim}={want}" for dim, want in expected
            )
            raise ValueError(
                f"attention_dense launch failed - {name}.shape={shape}, "
                f"expected [{layout}]"
            )
        token_counts[name] = shape[0]
    if spec.varlen:
        # A paged cache holds pages, not tokens: only q and out pair up.
        pairs = (("q", "out"),) if spec.paged else (("q", "out"), ("k", "v"))
        for first, second in pairs:
            if token_counts[second] != token_counts[first]:
                raise ValueError(
                    f"attention_dense launch failed - {second}.shape[0]="
                    f"{token_counts[second]}, expected {first}'s token count "
                    f"{token_counts[first]}"
                )


def _expected_dense_dims(
    spec: AttentionDenseSpec, name: str
) -> tuple[tuple[str, int | None], ...]:
    """``(dim, size)`` of tensor ``name`` for :func:`validate_dense_tensor_shapes`;
    a packed launch's token count is ``None`` (the offsets fix it)."""
    query_side = name in ("q", "out")
    if spec.varlen:
        rows = (("tokens", None),)
    elif query_side:
        rows = (("batch", spec.batch), ("seqlen_q", spec.seqlen_q))
    else:
        rows = (("batch", spec.batch), ("seqlen_kv", spec.seqlen_kv))
    heads = (
        ("num_query_heads", spec.num_query_heads)
        if query_side
        else ("num_kv_heads", spec.num_kv_heads)
    )
    return (*rows, heads, ("head_size", spec.head_size))


def _launch_shape(
    spec: AttentionDenseSpec, name: str, tensor: object
) -> tuple[int, ...] | None:
    """The shape of a launch tensor, or ``None`` for a raw device address on a
    dense launch. A packed launch reads its tensors' token counts, so each of its
    tensors must be described."""
    from rocke.runtime.device_array import array_info

    try:
        info = array_info(tensor)
    except TypeError:
        if spec.varlen:
            raise
        shape = getattr(tensor, "shape", None)
        return None if shape is None else tuple(shape)
    return tuple(info.shape)


def require_fp8_kv_scale(name: str, value, label: str) -> float:
    """Return one per-tensor fp8 dequant scale as a float, or raise.

    The companion of :func:`require_fp8_kv_dtype`, and the single home of the
    missing-scale rule. Both the dispatch binding and the runner enforce it, so
    it lives here for the same reason the dtype rule does: ``kernels`` may not
    import ``dispatch``. Defaulting a missing scale to 1.0 would silently
    dequantize at unit scale and produce wrong output, so it is refused.

    The same reasoning rules out the other values that cannot be a dequant
    scale, which is why ``None`` is not the only refusal. The kernel multiplies
    every decoded K/V element by this, unfused, so 0 zeroes the whole cache,
    a negative flips its sign, and NaN or infinity poisons every row the tile
    touches. None of those raise anywhere downstream: they come back as wrong
    numbers, which is the failure this checker exists to prevent.

    Anything with ``__float__`` is still accepted, since a caller may hold the
    scale in a numpy scalar or a 0-d array. ``bool`` is not: ``True`` would
    quietly mean 1.0. The value is converted ONCE and the result returned, so a
    caller that converts again does not read a mutable source twice.

    The checks run on the f32 the kernel actually receives, not on the float64
    Python hands back. The scale is packed into an f32 kernarg, so a value that
    is finite and positive in double can still reach the loader as 0.0 (any
    magnitude below ~1e-45 flushes to zero) or as infinity (anything above
    ~3.4e38 overflows). Those are the two outcomes this checker exists to
    prevent, so validating the double and packing the float would let both
    through the gate that is supposed to stop them. The f32 value is what is
    returned, so the caller packs the number that was validated.
    """
    if value is None:
        raise ValueError(
            f"{label} requires {name!r} (per-tensor dequant scale); pass "
            f"{name}=1.0 explicitly for unit-scale KV"
        )
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(
            f"{label} {name!r} must be a real number, got {value!r}; a "
            f"{type(value).__name__} is never a dequant scale"
        )
    try:
        scale = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{label} {name!r} must be a real number, got "
            f"{type(value).__name__}: {exc}"
        ) from exc
    if not math.isfinite(scale):
        raise ValueError(
            f"{label} {name!r} must be finite, got {scale}; the loader "
            "multiplies every decoded K/V element by it, so this makes the "
            "whole tile NaN or infinite"
        )
    # Sign first, while the value is still the double the caller passed, so a
    # negative is reported as a negative whatever its magnitude: -1e300 is a
    # sign mistake, and saying "overflows the f32 kernarg" would send the
    # caller after the wrong thing.
    if scale <= 0.0:
        raise ValueError(
            f"{label} {name!r} must be > 0, got {scale}; a dequant scale is a "
            "magnitude, and 0 zeroes the K/V cache while a negative flips its "
            "sign, in both cases silently"
        )
    # Then the f32 kernarg the loader actually multiplies by. Both of these
    # are finite and positive in double and ruinous once packed, which is why
    # checking the double alone let them through. struct RAISES for a
    # magnitude f32 cannot hold rather than returning an infinity, so overflow
    # arrives as OverflowError and is reworded into the same ValueError every
    # other bad scale raises.
    try:
        packed = struct.unpack("<f", struct.pack("<f", scale))[0]
    except OverflowError as exc:
        raise ValueError(
            f"{label} {name!r} is {scale!r}, which overflows the f32 kernarg it "
            "is packed into and would reach the loader as infinity; the loader "
            "multiplies every decoded K/V element by it, so this poisons every "
            f"row the tile touches ({exc})"
        ) from exc
    if packed == 0.0:
        raise ValueError(
            f"{label} {name!r} is {scale!r}, which underflows the f32 kernarg it "
            "is packed into and reaches the loader as 0.0; that zeroes the whole "
            "K/V cache silently, so it is refused even though the value is "
            "positive in double precision"
        )
    return packed


# Default-off dense codegen flags omitted from cache keys and tuning defaults
# fingerprints while False, so existing stored spec hashes and pins stay valid.
# qk_lookahead is a gfx942 spec field; the others are gfx950's.
DEFAULT_OFF_DENSE_OPTIONS = ("scalar_dma_offset", "scalar_mask_key", "qk_lookahead")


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

    # Off, the i64 address flag stays out of the key, so the keys of the specs
    # that predate it (every non-paged one) do not move.
    if not spec.use_i64_kv_addr:
        skip |= {"use_i64_kv_addr"}
    # Fields the spec says to drop while unset. A field added to an arch that
    # did not have it would otherwise append a pair to this ordered tuple and
    # move every existing key on that arch, including the ones that never set
    # it. An arch that already carries the field must NOT list it here, or its
    # keys move instead: see Gfx942AttentionDenseSpec.cache_key_omitted_when_unset.
    omit_unset = frozenset(getattr(spec, "cache_key_omitted_when_unset", ()))

    rest = tuple(
        (f.name, _value(f.name))
        for f in _dataclass_fields(spec)
        if f.name not in skip
        and not (f.name in DEFAULT_OFF_DENSE_OPTIONS and _value(f.name) is False)
        and not (f.name in omit_unset and _value(f.name) is None)
    )
    return (arch, type(spec), rest)


def check_dense_spec_preflight(spec: AttentionDenseSpec) -> tuple[bool, str]:
    """Return ``(ok, reason)`` for the checks every dense body shares.

    Each arch's ``supports_attention_dense`` calls this and then adds its own scope
    (dtype / head-size sets, deferred modes, private knobs, LDS budget, the tile
    divisibility its own DMA imposes). A check belongs HERE only if it reads
    base-spec fields only AND its verdict is the same for every dense body -- which
    is why the LDS budget stays per-arch (it needs the arch capacity and the body's
    tile math) and the mode rejections stay per-arch (gfx942 refuses contiguous
    varlen and ragged, which gfx950 ships).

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
       buffer resource, so they are bounded in bytes; paged K/V by the cache
       bound of the spec instead, since a page id, not the logical row, builds
       its offset. Q is bounded in bytes only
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
    # Paged K/V is addressed per page: the cache bound in the spec covers the
    # i32 path, and use_i64_kv_addr lifts it.
    if not spec.paged and kv_bytes >= INT32_LIMIT:
        return False, (
            f"K/V extent is {kv_bytes} B, at or past the 32-bit buffer-resource "
            f"limit ({INT32_LIMIT} B)"
        )
    qo_elems = spec.batch * spec.seqlen_q * spec.num_query_heads * spec.head_size
    if spec.ragged or (spec.paged and spec.varlen):
        # A ragged or paged varlen Q goes through a buffer resource whose
        # num_records AND voffset are both i32 BYTES, so the ceiling is half the
        # element count the element-offset paths get. O stays element-addressed
        # even here. gfx942 paged varlen clamps its Q rows instead but keeps the
        # limit, so both arches admit the same specs.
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
    "DEFAULT_OFF_DENSE_OPTIONS",
    "DENSE_MAX_SCALE",
    "DENSE_MIN_SCALE",
    "DENSE_TILE_GEOMETRIES",
    "INT32_LIMIT",
    "attention_dense_cache_key",
    "check_dense_scale",
    "check_dense_spec_preflight",
    "partial_tile_reason",
    "validate_dense_launch",
    "validate_dense_sinks",
    "validate_dense_tensor_shapes",
]
