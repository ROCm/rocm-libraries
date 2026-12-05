# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Spec-driven distributed SDMA compute+communication kernel builders.

Follows rocKE's ``Spec -> build_*(spec, *, arch) -> KernelDef / KernelModule``
authoring contract:

  - :class:`DistGemmSpec` + :func:`build_dist_gemm`
  - :class:`OrderedFoldSpec` + :func:`build_ordered_fold`
  - :class:`TransportSpec` + :func:`build_transport`
  - :class:`GemmAllReduceSpec` + :func:`build_gemm_allreduce`

All builders accept ``(spec, *, arch="gfx950")`` and emit verified SSA IR with
no post-lowering LLVM text manipulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from ...core.arch import ArchTarget
from ...core.ir import (
    BF16,
    F16,
    F32,
    F64,
    FP8E4M3,
    I8,
    I32,
    I64,
    IRBuilder,
    KernelDef,
    PtrType,
    Value,
)
from ...core.verify import verify_or_raise
from ...helpers.compile import KernelModule
from ...helpers.fuse import EpilogueOp, FusedEpilogue
from ...helpers.reduction import block_lds_reduce_with_wave_prologue
from ._distributed_sdma_helpers import (
    AllGatherConsumerHook,
    SdmaProducerHook,
    emit_ordered_fold_vec,
    emit_ordered_fold_word,
)
from .block_scale_gemm import BlockScaleGemmSpec, build_block_scale_gemm
from .gemm_universal import (
    DataSpec,
    TileSpec,
    TraitSpec,
    UniversalGemmSpec,
    build_universal_gemm,
)

SUPPORTED_DISTRIBUTED_DTYPES = ("bf16", "fp16", "fp32", "fp64", "fp8", "int8")
TRANSPORT_MODES = ("scatter", "drain", "gather", "rs_barrier")
SUPPORTED_SDMA_ARCHES = ("gfx942", "gfx950")
COLLECTIVE_MODES = ("all_reduce", "reduce_scatter")
FOLD_EPILOGUES = ("none", "pointwise", "residual_rmsnorm", "rmsnorm", "layernorm")
SUPPORTED_TRANSPORTS = ("sdma",)
# Planned transport backends for future multi-node / alternative intra-node lowering:
#   - "lsa":    intra-node direct load/store access (xGMI peer memory)
#   - "rdma":   inter-node RDMA / IBGDA NIC transport across nodes > 1
#   - "hybrid": hierarchical intra-node (sdma/lsa) + inter-node (rdma)
PLANNED_TRANSPORTS = ("lsa", "rdma", "hybrid")

_DTYPE_ELEM_BYTES = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
    "fp64": 8,
    "fp8": 4,
    "int8": 4,
}
_DTYPE_IR_TYPE = {
    "bf16": BF16,
    "fp16": F16,
    "fp32": F32,
    "fp64": F64,
    "fp8": F32,
    "int8": I32,
}

# Candidate BF16/FP16 tile shapes ordered from highest arithmetic intensity to finest granularity,
# parameterized by (tile_m, tile_n, k_steps, warp_m, warp_n, warp_k) where tile_k = k_steps * native_wtk
# (e.g. native_wtk=16 on gfx942 -> 128x128x64..16x16x16; native_wtk=32 on gfx950 -> 128x128x128..16x16x32).
# Each candidate is filtered by ArchTarget.fits_lds().
_TILE_CANDIDATES_KSTEPS = (
    (128, 128, 4, 2, 2, 1),
    (128, 128, 2, 2, 2, 1),
    (64, 64, 1, 2, 2, 1),
    (64, 64, 2, 2, 2, 1),
    (32, 32, 1, 1, 1, 1),
    (16, 16, 1, 1, 1, 1),
)


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _align4k(x: int) -> int:
    return (x + 4095) & ~4095


def _check_sdma_arch(arch: str) -> str:
    base = arch.split(":", 1)[0].split("-", 1)[0]
    if base not in SUPPORTED_SDMA_ARCHES:
        raise ValueError(
            f"unsupported target arch {arch!r} for SDMA distributed kernels; "
            f"supported CDNA targets: {SUPPORTED_SDMA_ARCHES}"
        )
    return base


@dataclass(frozen=True)
class WindowLayout:
    """4 KiB-aligned symmetric window layout for intra-node SDMA collectives."""

    ranks: int
    total_bytes: int
    slice_bytes: int
    bar_scatter_off: int = 0
    bar_gather_off: int = 256
    gen_scatter_off: int = 512
    gen_gather_off: int = 768
    input_off: int = 4096
    recv_off: int = 0
    output_off: int = 0
    window_bytes: int = 0
    fp8_gather_off: int = 0
    fp8_slot_bytes: int = 0
    fp8_scale_rel_off: int = 0

    def __post_init__(self) -> None:
        if self.ranks < 2 or not _is_pow2(self.ranks):
            raise ValueError(f"ranks must be a power of two >= 2, got {self.ranks}")
        if self.total_bytes <= 0 or self.total_bytes % self.ranks != 0:
            raise ValueError(
                f"total_bytes={self.total_bytes} must be positive and divisible by ranks={self.ranks}"
            )
        if self.slice_bytes != self.total_bytes // self.ranks:
            raise ValueError(
                f"slice_bytes={self.slice_bytes} must equal total_bytes // ranks ({self.total_bytes // self.ranks})"
            )
        if self.input_off < 4096:
            raise ValueError(
                f"input_off={self.input_off} must be >= 4096 (reserved for barrier flags)"
            )
        if self.recv_off < self.input_off + self.total_bytes:
            raise ValueError(
                f"recv_off={self.recv_off} overlaps input region [{self.input_off}, {self.input_off + self.total_bytes})"
            )
        if self.output_off < self.recv_off + self.total_bytes:
            raise ValueError(
                f"output_off={self.output_off} overlaps recv region [{self.recv_off}, {self.recv_off + self.total_bytes})"
            )
        if self.window_bytes < self.output_off + self.total_bytes:
            raise ValueError(
                f"window_bytes={self.window_bytes} too small for output end {self.output_off + self.total_bytes}"
            )


def make_window_layout(
    total_bytes: int,
    *,
    ranks: int = 8,
    fp8_gather_elems: int = 0,
) -> WindowLayout:
    """Construct a standard 4 KiB-aligned symmetric window layout."""
    if ranks < 2 or not _is_pow2(ranks):
        raise ValueError(f"ranks must be a power of two >= 2, got {ranks}")
    if total_bytes <= 0 or total_bytes % ranks != 0:
        raise ValueError(
            f"total_bytes={total_bytes} must be positive and divisible by ranks={ranks}"
        )
    slice_bytes = total_bytes // ranks
    input_off = 4096
    recv_off = _align4k(input_off + total_bytes)
    output_off = _align4k(recv_off + total_bytes)
    window_bytes = _align4k(output_off + total_bytes)
    fp8_gather_off = 0
    fp8_slot_bytes = 0
    fp8_scale_rel_off = 0
    if fp8_gather_elems > 0:
        fp8_scale_rel_off = _align4k(fp8_gather_elems)
        fp8_slot_bytes = _align4k(fp8_scale_rel_off + (fp8_gather_elems // 1024) * 4)
        fp8_gather_off = window_bytes
        window_bytes = _align4k(fp8_gather_off + ranks * fp8_slot_bytes)
    return WindowLayout(
        ranks=ranks,
        total_bytes=total_bytes,
        slice_bytes=slice_bytes,
        bar_scatter_off=0,
        bar_gather_off=256,
        gen_scatter_off=512,
        gen_gather_off=768,
        input_off=input_off,
        recv_off=recv_off,
        output_off=output_off,
        window_bytes=window_bytes,
        fp8_gather_off=fp8_gather_off,
        fp8_slot_bytes=fp8_slot_bytes,
        fp8_scale_rel_off=fp8_scale_rel_off,
    )


@dataclass(frozen=True)
class CommSpec:
    """Communication schedule, transport mechanism, and window parameters.

    ``transport`` selects the underlying communication backend (currently
    ``"sdma"``; planned extensions: ``"lsa"``, ``"rdma"``, ``"hybrid"``).
    ``nodes`` declares the node count (currently ``1`` for intra-node;
    ``nodes > 1`` reserved for inter-node RDMA / hierarchical scale-out).
    """

    ranks: int = 8
    transport: str = "sdma"
    nodes: int = 1
    chunks_per_owner: int = 1
    input_off: int = 4096
    recv_off: int = 0
    slice_bytes: int = 0
    counter_stride: int = 32
    write_through: bool = True
    enable_put: bool = True
    remote_signal: bool = False

    def __post_init__(self) -> None:
        if self.ranks < 2 or not _is_pow2(self.ranks):
            raise ValueError(f"ranks must be a power of two >= 2, got {self.ranks}")
        if self.transport not in SUPPORTED_TRANSPORTS:
            hint = (
                f" (planned for future support: {PLANNED_TRANSPORTS})"
                if self.transport in PLANNED_TRANSPORTS
                else ""
            )
            raise ValueError(
                f"unsupported transport {self.transport!r}; supported: {SUPPORTED_TRANSPORTS}{hint}"
            )
        if self.nodes < 1:
            raise ValueError(f"nodes must be >= 1, got {self.nodes}")
        if self.nodes > 1:
            raise ValueError(
                f"multi-node (nodes={self.nodes}) requires inter-node transport "
                f"('rdma'/'hybrid'), not yet implemented for {self.transport!r}"
            )
        if self.chunks_per_owner < 1 or not _is_pow2(self.chunks_per_owner):
            raise ValueError(
                f"chunks_per_owner must be a power of two >= 1, got {self.chunks_per_owner}"
            )
        if self.counter_stride <= 0:
            raise ValueError(
                f"counter_stride must be positive, got {self.counter_stride}"
            )
        if self.slice_bytes < 0 or self.input_off < 0 or self.recv_off < 0:
            raise ValueError("window offsets and slice_bytes must be non-negative")


@dataclass(frozen=True)
class DistGemmSpec:
    """Spec for a GEMM producer with optional fused in-GEMM SDMA posting.

    Wraps a standard :class:`UniversalGemmSpec` (used for ``bf16``, ``fp16``,
    ``fp64``; ``fp8`` uses :class:`BlockScaleGemmSpec` and ``fp32``/``int8``
    use a portable tiled IR GEMM) together with problem shape ``(m, n, k)`` and
    :class:`CommSpec`.
    """

    m: int
    n: int
    k: int
    name: str = "rocke_dist_gemm_sdma"
    gemm: UniversalGemmSpec = field(
        default_factory=lambda: UniversalGemmSpec(
            name="rocke_dist_gemm_sdma",
            tile=TileSpec(
                tile_m=64,
                tile_n=64,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_k=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
            ),
            trait=TraitSpec(
                pipeline="compv4",
                scheduler="intrawave",
                epilogue="direct",
                pad_m=False,
                pad_n=False,
                pad_k=False,
            ),
            data=DataSpec(
                dtype_a="bf16",
                dtype_b="bf16",
                dtype_c="bf16",
                dtype_acc="fp32",
            ),
        )
    )
    comm: CommSpec = field(default_factory=CommSpec)
    dtype: str = "bf16"
    fused: bool = True

    def __post_init__(self) -> None:
        if self.m <= 0 or self.n <= 0 or self.k <= 0:
            raise ValueError(
                f"problem shape must be positive, got ({self.m}, {self.n}, {self.k})"
            )
        if self.dtype not in SUPPORTED_DISTRIBUTED_DTYPES:
            raise ValueError(
                f"unsupported dtype {self.dtype!r}; expected one of {SUPPORTED_DISTRIBUTED_DTYPES}"
            )
        tm = self.gemm.tile.tile_m
        tn = self.gemm.tile.tile_n
        tk = self.gemm.tile.tile_k
        if self.m % tm != 0 or self.n % tn != 0:
            raise ValueError(
                f"shape ({self.m}, {self.n}) must be divisible by tile ({tm}, {tn})"
            )
        if self.dtype in ("bf16", "fp16", "fp64"):
            if not self.gemm.trait.pad_k and self.k % tk != 0:
                raise ValueError(
                    f"k={self.k} must be divisible by tile_k={tk} when pad_k=False"
                )
            d = self.gemm.data
            if (d.dtype_a, d.dtype_b, d.dtype_c) != (
                self.dtype,
                self.dtype,
                self.dtype,
            ):
                raise ValueError(
                    f"DistGemmSpec dtype={self.dtype!r} disagrees with gemm.data "
                    f"({d.dtype_a!r}, {d.dtype_b!r}, {d.dtype_c!r})"
                )
        if self.fused:
            ranks = self.comm.ranks
            if self.m % (ranks * tm) != 0:
                raise ValueError(
                    f"fused mode requires M={self.m} divisible by ranks*tile_m={ranks * tm}"
                )
            rows_per_owner = self.m // (ranks * tm)
            cols = self.n // tn
            tiles_per_owner = rows_per_owner * cols
            if not (_is_pow2(tiles_per_owner) and _is_pow2(self.m // tm)):
                raise ValueError(
                    f"fused mode requires power-of-two tiles_per_owner ({tiles_per_owner}) "
                    f"and M/tile_m ({self.m // tm})"
                )
            chunks = self.comm.chunks_per_owner
            if rows_per_owner % chunks != 0 or not _is_pow2(tiles_per_owner // chunks):
                raise ValueError(
                    f"rows_per_owner={rows_per_owner} not divisible by chunks_per_owner={chunks}"
                )
            expected_slice = _DTYPE_ELEM_BYTES[self.dtype] * (self.m * self.n // ranks)
            if self.comm.slice_bytes not in (0, expected_slice):
                raise ValueError(
                    f"comm.slice_bytes={self.comm.slice_bytes} disagrees with expected {expected_slice}"
                )
            if self.comm.recv_off > 0 and self.comm.input_off == self.comm.recv_off:
                raise ValueError(
                    "comm.input_off and comm.recv_off must not alias in fused mode"
                )
            if self.dtype in ("bf16", "fp16", "fp64"):
                tr = self.gemm.trait
                if tr.epilogue != "direct":
                    raise ValueError(
                        f"fused DistGemmSpec requires epilogue='direct' for write-through stores, got {tr.epilogue!r}"
                    )
                if tr.pad_m or tr.pad_n or tr.pad_k:
                    raise ValueError(
                        "fused DistGemmSpec requires pad_m=pad_n=pad_k=False"
                    )
                if (
                    tr.chiplet_swizzle
                    or tr.persistent
                    or tr.split_k > 1
                    or self.gemm.batched
                ):
                    raise ValueError(
                        "fused DistGemmSpec does not support chiplet_swizzle, persistent, split_k>1, or batched"
                    )

    @property
    def grid(self) -> tuple[int, int, int]:
        return (self.n // self.gemm.tile.tile_n, self.m // self.gemm.tile.tile_m, 1)


@dataclass(frozen=True)
class FoldEpilogueSpec:
    """Composable register-resident post-reduction consumer epilogue for :class:`OrderedFoldSpec`.

    Reuses rocKE's :class:`rocke.helpers.fuse.EpilogueOp` algebra (``BiasAdd``,
    ``ResidualAdd``, ``ResidualMul``, ``ReLU``, ``GELU``, ``SiLU``, ``Scale``,
    ``Clamp``, ``Cast``) so arbitrary post-collective pointwise and row-norm
    chains super-fuse into the reduction kernel without an intermediate HBM write:

    - ``kind="none"``: plain ordered fold.
    - ``kind="pointwise"``: applies ``ops`` to every reduced element in registers.
    - ``kind="rmsnorm"`` / ``"layernorm"``: applies optional leading ``ops`` in
      registers followed by FP32 row-wise RMSNorm or LayerNorm (1 WG per row of
      width ``row_width``).
    - ``kind="residual_rmsnorm"``: shorthand preset for ``ResidualAdd + RMSNorm``.
    """

    kind: str = "none"
    row_width: int = 0
    eps: float = 1e-6
    ops: tuple[EpilogueOp, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in FOLD_EPILOGUES:
            raise ValueError(
                f"unsupported fold epilogue {self.kind!r}; expected one of {FOLD_EPILOGUES}"
            )
        if not isinstance(self.ops, tuple) or not all(
            isinstance(op, EpilogueOp) for op in self.ops
        ):
            raise TypeError(
                "FoldEpilogueSpec.ops must be a tuple of rocke.helpers.fuse.EpilogueOp"
            )
        if self.kind == "none" and self.ops:
            raise ValueError("FoldEpilogueSpec(kind='none') cannot carry epilogue ops")
        if self.kind == "pointwise":
            if not self.ops:
                raise ValueError(
                    "FoldEpilogueSpec(kind='pointwise') requires at least one EpilogueOp"
                )
            if self.row_width < 0:
                raise ValueError(
                    f"row_width must be non-negative, got {self.row_width}"
                )
        elif self.kind in ("residual_rmsnorm", "rmsnorm", "layernorm"):
            if self.row_width <= 0:
                raise ValueError(
                    f"fold epilogue {self.kind!r} requires row_width > 0, got {self.row_width}"
                )
            if self.eps <= 0.0:
                raise ValueError(f"eps must be positive, got {self.eps}")


@dataclass(frozen=True)
class OrderedFoldSpec:
    """Spec for an L2-inv-free ordered multi-rank reduction kernel.

    ``vec`` selects the vector width per thread (``1`` scalar, or ``2``/``4``/``8``
    for coalesced ``global_load_vN``/``global_store_vN`` — e.g. ``vec=8`` emits
    128-bit ``dwordx4`` loads/stores for ``bf16``/``fp16``).
    ``epilogue`` optionally fuses a row-wise consumer (such as ``residual_rmsnorm``)
    directly in registers after the multi-rank reduction.
    """

    shard_elems: int
    name: str = "rocke_ordered_fold"
    ranks: int = 8
    dtype: str = "bf16"
    input_off: int = 4096
    recv_off: int = 0
    block_size: int = 256
    unroll: int = 1
    vec: int = 1
    wait_chunks: int = 0
    gen_off: int = 768
    epilogue: FoldEpilogueSpec = field(default_factory=FoldEpilogueSpec)
    signal_stride: int = 0

    def __post_init__(self) -> None:
        if self.shard_elems <= 0:
            raise ValueError(f"shard_elems must be positive, got {self.shard_elems}")
        if self.ranks < 2 or self.ranks > 8 or not _is_pow2(self.ranks):
            raise ValueError(
                f"OrderedFoldSpec 3-bit order encoding requires power-of-two ranks in [2, 8], got {self.ranks}"
            )
        if self.dtype not in SUPPORTED_DISTRIBUTED_DTYPES:
            raise ValueError(
                f"unsupported dtype {self.dtype!r}; expected one of {SUPPORTED_DISTRIBUTED_DTYPES}"
            )
        if self.vec not in (1, 2, 4, 8):
            raise ValueError(
                f"OrderedFoldSpec vec must be in (1, 2, 4, 8), got {self.vec}"
            )
        if self.vec > 1 and self.dtype not in ("bf16", "fp16"):
            raise ValueError(
                f"vectorized OrderedFoldSpec (vec={self.vec}) currently supports bf16/fp16, got {self.dtype!r}"
            )
        if self.block_size <= 0 or self.block_size > 1024 or self.unroll <= 0:
            raise ValueError(
                f"block_size must be in [1, 1024] and unroll > 0, got ({self.block_size}, {self.unroll})"
            )
        if self.input_off < 0 or self.recv_off < 0:
            raise ValueError(
                f"OrderedFoldSpec offsets must be non-negative, got ({self.input_off}, {self.recv_off})"
            )
        if self.signal_stride < 0:
            raise ValueError(f"signal_stride must be >= 0, got {self.signal_stride}")
        if self.epilogue.kind in ("residual_rmsnorm", "rmsnorm", "layernorm"):
            if self.dtype != "bf16":
                raise ValueError(
                    f"OrderedFoldSpec epilogue={self.epilogue.kind!r} currently supports bf16, got {self.dtype!r}"
                )
            if self.block_size != 256:
                raise ValueError(
                    f"OrderedFoldSpec epilogue={self.epilogue.kind!r} requires block_size=256, got {self.block_size}"
                )
            if self.vec not in (4, 8):
                raise ValueError(
                    f"OrderedFoldSpec epilogue={self.epilogue.kind!r} requires vec in (4, 8), got {self.vec}"
                )
            if self.unroll != 1:
                raise ValueError(
                    f"OrderedFoldSpec epilogue={self.epilogue.kind!r} requires unroll=1, got {self.unroll}"
                )
            n = self.epilogue.row_width
            if self.shard_elems % n != 0:
                raise ValueError(
                    f"shard_elems={self.shard_elems} must be divisible by epilogue.row_width={n}"
                )
            if n % (self.block_size * self.vec) != 0:
                raise ValueError(
                    f"epilogue.row_width={n} must be divisible by block_size*vec={self.block_size * self.vec}"
                )
            m_shard = self.shard_elems // n
            if (
                self.wait_chunks < 1
                or not _is_pow2(self.wait_chunks)
                or m_shard % self.wait_chunks != 0
            ):
                raise ValueError(
                    f"wait_chunks={self.wait_chunks} must be a power of two dividing m_shard={m_shard}"
                )
            if self.recv_off == 0:
                default_recv = make_window_layout(
                    2 * self.ranks * self.shard_elems, ranks=self.ranks
                ).recv_off
                object.__setattr__(self, "recv_off", default_recv)
            if (
                self.input_off < 4096
                or self.recv_off < 4096
                or self.input_off == self.recv_off
            ):
                raise ValueError(
                    "input_off and recv_off must be >= 4096 and non-aliasing"
                )
            if self.gen_off < 0 or self.gen_off % 4 != 0:
                raise ValueError(
                    f"gen_off={self.gen_off} must be non-negative and 4-byte aligned"
                )
            return
        if self.epilogue.kind == "pointwise":
            if self.dtype not in ("bf16", "fp16", "fp32"):
                raise ValueError(
                    f"OrderedFoldSpec epilogue='pointwise' supports bf16/fp16/fp32, got {self.dtype!r}"
                )
            if self.epilogue.row_width > 0:
                if self.shard_elems % self.epilogue.row_width != 0:
                    raise ValueError(
                        f"shard_elems={self.shard_elems} must be divisible by row_width={self.epilogue.row_width}"
                    )
                if self.epilogue.row_width % self.vec != 0:
                    raise ValueError(
                        f"row_width={self.epilogue.row_width} must be divisible by vec={self.vec}"
                    )
        if self.recv_off > 0 and self.input_off == self.recv_off:
            raise ValueError("OrderedFoldSpec input_off and recv_off must not alias")
        if self.shard_elems % (self.block_size * self.unroll * self.vec) != 0:
            raise ValueError(
                f"shard_elems={self.shard_elems} must be divisible by "
                f"block_size*unroll*vec={self.block_size * self.unroll * self.vec}"
            )
        align_bytes = _DTYPE_ELEM_BYTES[self.dtype] * self.vec
        if self.input_off % align_bytes != 0 or self.recv_off % align_bytes != 0:
            raise ValueError(
                f"window offsets ({self.input_off}, {self.recv_off}) must be aligned to {align_bytes} B"
            )
        if self.wait_chunks < 0:
            raise ValueError(f"wait_chunks must be >= 0, got {self.wait_chunks}")
        if self.wait_chunks > 0:
            if not _is_pow2(self.wait_chunks):
                raise ValueError(
                    f"wait_chunks must be a power of two, got {self.wait_chunks}"
                )
            total_wgs = self.shard_elems // (self.block_size * self.unroll * self.vec)
            if total_wgs < self.wait_chunks or total_wgs % self.wait_chunks != 0:
                raise ValueError(
                    f"wait_chunks={self.wait_chunks} must divide fold grid total_wgs={total_wgs}"
                )
            if self.gen_off < 0 or self.gen_off % 4 != 0:
                raise ValueError(
                    f"gen_off={self.gen_off} must be non-negative and 4-byte aligned"
                )

    @property
    def grid(self) -> tuple[int, int, int]:
        if self.epilogue.kind in ("residual_rmsnorm", "rmsnorm", "layernorm"):
            return (self.shard_elems // self.epilogue.row_width, 1, 1)
        return (self.shard_elems // (self.block_size * self.unroll * self.vec), 1, 1)


@dataclass(frozen=True)
class TransportSpec:
    """Spec for a 1-wave pure-rocKE collective transport phase kernel.

    ``transport`` selects the underlying mechanism (currently ``"sdma"``;
    planned: ``"lsa"``, ``"rdma"``, ``"hybrid"``).
    """

    mode: str
    layout: WindowLayout
    name: str = ""
    transport: str = "sdma"
    queue: int = 0
    remote_signal: bool = False
    signal_stride: int = 1

    def __post_init__(self) -> None:
        if self.mode not in TRANSPORT_MODES:
            raise ValueError(
                f"unsupported transport mode {self.mode!r}; expected one of {TRANSPORT_MODES}"
            )
        if self.transport not in SUPPORTED_TRANSPORTS:
            hint = (
                f" (planned for future support: {PLANNED_TRANSPORTS})"
                if self.transport in PLANNED_TRANSPORTS
                else ""
            )
            raise ValueError(
                f"unsupported transport {self.transport!r}; supported: {SUPPORTED_TRANSPORTS}{hint}"
            )
        if self.queue < 0:
            raise ValueError(f"queue must be non-negative, got {self.queue}")
        if self.signal_stride <= 0:
            raise ValueError(
                f"signal_stride must be positive, got {self.signal_stride}"
            )
        if self.remote_signal and self.mode != "gather":
            raise ValueError(
                f"TransportSpec remote_signal=True is only supported for mode='gather', got {self.mode!r}"
            )

    @property
    def kernel_name(self) -> str:
        return self.name or f"rocke_sdma_{self.mode}"


@dataclass(frozen=True)
class GemmAllReduceSpec:
    """Bundle spec for a distributed GEMM + AllReduce or ReduceScatter module.

    ``collective="all_reduce"`` emits the full AllReduce module (producer,
    ordered fold, and transport phases). ``collective="reduce_scatter"`` omits
    the AllGather phase and supports fused post-fold epilogues via
    ``fold.epilogue`` (e.g. Sequence-Parallel ``residual_rmsnorm``).
    """

    gemm_plain: DistGemmSpec
    gemm_fused: DistGemmSpec | None
    fold: OrderedFoldSpec
    layout: WindowLayout
    gather_wire_dtype: str = "native"
    collective: str = "all_reduce"

    def __post_init__(self) -> None:
        if self.collective not in COLLECTIVE_MODES:
            raise ValueError(
                f"collective must be one of {COLLECTIVE_MODES}, got {self.collective!r}"
            )
        if self.gather_wire_dtype not in ("native", "fp8"):
            raise ValueError(
                f"gather_wire_dtype must be 'native' or 'fp8', got {self.gather_wire_dtype!r}"
            )
        if self.collective == "reduce_scatter" and self.gather_wire_dtype != "native":
            raise ValueError(
                "gather_wire_dtype only applies to collective='all_reduce'"
            )
        if (
            self.fold.epilogue.kind in ("residual_rmsnorm", "rmsnorm", "layernorm")
            and self.collective != "reduce_scatter"
        ):
            raise ValueError(
                f"row-norm fold epilogue {self.fold.epilogue.kind!r} requires "
                f"collective='reduce_scatter', got {self.collective!r}"
            )
        if self.gather_wire_dtype == "fp8" and self.layout.fp8_slot_bytes <= 0:
            raise ValueError(
                "gather_wire_dtype='fp8' requires WindowLayout with fp8_slot_bytes > 0"
            )


def _build_ir_gemm_f32_or_i8(
    name: str,
    dtype: str,
    tile_m: int = 32,
    tile_n: int = 32,
    *,
    comm_hook: SdmaProducerHook | None = None,
) -> KernelDef:
    """Build a portable rocKE-IR GEMM kernel for fp32 or int8 with 1 block_id_y."""
    is_i8 = dtype == "int8"
    in_ty = I8 if is_i8 else F32
    out_ty = I32 if is_i8 else F32
    b = IRBuilder(name, capture_loc=False)
    A = b.param("A", PtrType(in_ty, "global"), readonly=True)
    B = b.param("B", PtrType(in_ty, "global"), readonly=True)
    C = b.param("C", PtrType(out_ty, "global"))
    _M = b.param("M", I32)
    N = b.param("N", I32)
    K = b.param("K", I32)
    comm_params = comm_hook.declare_params(b) if comm_hook is not None else None
    c = b.const_i32
    by = b.block_id_y()
    if comm_hook is not None:
        by = comm_hook.emit_m_tile(b, by, comm_params)
    bx = b.block_id_x()
    tid = b.thread_id_x()
    ty = b.div(tid, c(16))
    tx = b.land(tid, c(15))
    row0 = b.add(b.mul(by, c(tile_m)), b.mul(ty, c(2)))
    col0 = b.add(b.mul(bx, c(tile_n)), b.mul(tx, c(2)))
    zero = c(0) if is_i8 else b.const_f32(0.0)
    with b.scf_for_iter(
        c(0),
        K,
        c(1),
        [("c00", zero), ("c01", zero), ("c10", zero), ("c11", zero)],
        iv_name="k",
    ) as (k, accs):
        a0_idx = b.add(b.mul(row0, K), k)
        a1_idx = b.add(b.mul(b.add(row0, c(1)), K), k)
        b0_idx = b.add(b.mul(col0, K), k)
        b1_idx = b.add(b.mul(b.add(col0, c(1)), K), k)
        if is_i8:
            a0 = b.sext(b.global_load_i8(A, a0_idx), I32)
            a1 = b.sext(b.global_load_i8(A, a1_idx), I32)
            b0 = b.sext(b.global_load_i8(B, b0_idx), I32)
            b1 = b.sext(b.global_load_i8(B, b1_idx), I32)
            n00 = b.add(accs[0], b.mul(a0, b0))
            n01 = b.add(accs[1], b.mul(a0, b1))
            n10 = b.add(accs[2], b.mul(a1, b0))
            n11 = b.add(accs[3], b.mul(a1, b1))
        else:
            a0 = b.global_load_f32(A, a0_idx)
            a1 = b.global_load_f32(A, a1_idx)
            b0 = b.global_load_f32(B, b0_idx)
            b1 = b.global_load_f32(B, b1_idx)
            n00 = b.fadd(accs[0], b.fmul(a0, b0))
            n01 = b.fadd(accs[1], b.fmul(a0, b1))
            n10 = b.fadd(accs[2], b.fmul(a1, b0))
            n11 = b.fadd(accs[3], b.fmul(a1, b1))
        b.scf_yield(n00, n01, n10, n11)
    c00, c01, c10, c11 = b.kernel.body.ops[-1].results
    ord_ = comm_hook.store_ordering if comm_hook is not None else None
    b.global_store(C, b.add(b.mul(row0, N), col0), c00, align=4, ordering=ord_)
    b.global_store(
        C, b.add(b.mul(row0, N), b.add(col0, c(1))), c01, align=4, ordering=ord_
    )
    b.global_store(
        C, b.add(b.mul(b.add(row0, c(1)), N), col0), c10, align=4, ordering=ord_
    )
    b.global_store(
        C,
        b.add(b.mul(b.add(row0, c(1)), N), b.add(col0, c(1))),
        c11,
        align=4,
        ordering=ord_,
    )
    if comm_hook is not None:
        comm_hook.emit_completion(b, comm_params)
    b.ret()
    return b.kernel


def build_dist_gemm(spec: DistGemmSpec, *, arch: str = "gfx950") -> KernelDef:
    """Build a distributed GEMM producer kernel from :class:`DistGemmSpec`."""
    arch = arch.split(":", 1)[0].split("-", 1)[0]
    comm_hook: SdmaProducerHook | None = None
    if spec.fused:
        _check_sdma_arch(arch)
        tm = spec.gemm.tile.tile_m
        tn = spec.gemm.tile.tile_n
        ranks = spec.comm.ranks
        rows_per_owner = spec.m // (ranks * tm)
        cols = spec.n // tn
        chunks = spec.comm.chunks_per_owner
        tiles_per_chunk = (rows_per_owner * cols) // chunks
        slice_bytes = spec.comm.slice_bytes or (
            _DTYPE_ELEM_BYTES[spec.dtype] * (spec.m * spec.n // ranks)
        )
        comm_hook = SdmaProducerHook(
            ranks=ranks,
            rows_per_owner=rows_per_owner,
            chunks_per_owner=chunks,
            tiles_per_chunk=tiles_per_chunk,
            m_tiles=spec.m // tm,
            input_off=spec.comm.input_off,
            recv_off=spec.comm.recv_off,
            slice_bytes=slice_bytes,
            counter_stride=spec.comm.counter_stride,
            write_through=spec.comm.write_through,
            enable_put=spec.comm.enable_put,
            remote_signal=spec.comm.remote_signal,
        )

    if spec.dtype == "fp8":
        bs_spec = BlockScaleGemmSpec(
            spec.m, spec.n, spec.k, quant_mode="abquant", name=spec.name
        )
        if comm_hook is not None:
            object.__setattr__(bs_spec, "_comm_hook", comm_hook)
        kernel = build_block_scale_gemm(bs_spec, arch=arch)
    elif spec.dtype in ("fp32", "int8"):
        kernel = _build_ir_gemm_f32_or_i8(
            spec.name,
            spec.dtype,
            spec.gemm.tile.tile_m,
            spec.gemm.tile.tile_n,
            comm_hook=comm_hook,
        )
    else:
        gemm_spec = replace(spec.gemm, name=spec.name)
        if comm_hook is not None:
            object.__setattr__(gemm_spec, "_comm_hook", comm_hook)
        kernel = build_universal_gemm(gemm_spec, arch=arch)

    verify_or_raise(kernel)
    return kernel


def build_ordered_fold(spec: OrderedFoldSpec, *, arch: str = "gfx950") -> KernelDef:
    """Build an L2-inv-free ordered reduction kernel from :class:`OrderedFoldSpec`."""
    if spec.epilogue.kind == "residual_rmsnorm" and not spec.epilogue.ops:
        return _build_ordered_fold_residual_rmsnorm(spec, arch=arch)
    if spec.epilogue.kind in ("rmsnorm", "layernorm", "residual_rmsnorm"):
        return _build_ordered_fold_row_norm(spec, arch=arch)
    if spec.wait_chunks > 0:
        _check_sdma_arch(arch)
    elem_bytes = _DTYPE_ELEM_BYTES[spec.dtype]
    ir_ty = _DTYPE_IR_TYPE[spec.dtype]

    fb = IRBuilder(spec.name, capture_loc=False)
    fb.kernel.attrs["workgroup_size"] = spec.block_size
    base_ptr = fb.param("window", PtrType(ir_ty, "global"))
    orders_ptr = fb.param("orders", PtrType(I64, "global"))
    out_ptr = fb.param("out", PtrType(ir_ty, "global"))
    f_owner = fb.param("owner", I32)
    f_shift = fb.param("group_shift", I32)
    fc = fb.const_i32
    f_dc = fb.param("dev_comm", I64) if spec.wait_chunks > 0 else None
    f_win = fb.param("win_handle", I64) if spec.wait_chunks > 0 else None

    fused_ep: FusedEpilogue | None = None
    row_width = spec.epilogue.row_width
    if spec.epilogue.kind == "pointwise":
        fused_ep = FusedEpilogue(ops=spec.epilogue.ops, dtype=ir_ty).with_dtype(ir_ty)
        fused_ep.declare_params(fb)
        fused_ep.record_runtime(
            fb, N=fc(row_width if row_width > 0 else spec.shard_elems)
        )

    if spec.wait_chunks > 0:
        assert f_dc is not None and f_win is not None
        fc64 = fb.const_i64
        wgs_per_chunk = spec.grid[0] // spec.wait_chunks
        tid = fb.thread_id_x()
        chunk_id = (
            fb.div(fb.block_id_x(), fc(wgs_per_chunk))
            if spec.wait_chunks > 1
            else fc(0)
        )
        stride = (
            spec.signal_stride if spec.signal_stride > 0 else (spec.wait_chunks + 1)
        )
        gen_ptr = fb.comm_local_ptr(f_win, fc64(spec.gen_off), I32)
        gen = fb.zext(fb.global_load_i32(gen_ptr, fc(0), align=4), I64)
        expected = fb.add(
            fb.mul(gen, fc64(stride)),
            fb.add(fb.zext(chunk_id, I64), fc64(1)),
        )
        with fb.scf_if(
            fb.land(fb.cmp_ult(tid, fc(spec.ranks)), fb.cmp_ne(tid, f_owner))
        ):
            fb.comm_wait_signal(f_dc, tid, fc(0), expected)
        fb.sync(fence="none")

    def _row_col(elem_idx: Value) -> tuple[Value, Value]:
        if row_width > 0:
            return fb.div(elem_idx, fc(row_width)), fb.mod(elem_idx, fc(row_width))
        return fc(0), elem_idx

    base_idx = fb.add(
        fb.mul(fb.block_id_x(), fc(spec.block_size * spec.unroll)), fb.thread_id_x()
    )
    for u in range(spec.unroll):
        v_idx = base_idx if u == 0 else fb.add(base_idx, fc(u * spec.block_size))
        if spec.vec > 1:
            elem_base = fb.mul(v_idx, fc(spec.vec))
            rule = fb.global_load_i64(orders_ptr, fb.lshr(elem_base, f_shift))
            order = fb.trunc(rule, I32)
            vecs = []
            for position in range(spec.ranks):
                sender = fb.land(fb.lshr(order, fc(3 * position)), fc(spec.ranks - 1))
                offset = fb.select(
                    fb.cmp_eq(sender, f_owner),
                    fc(spec.input_off // elem_bytes),
                    fc(spec.recv_off // elem_bytes),
                )
                elem_idx = fb.add(
                    fb.add(offset, fb.mul(sender, fc(spec.shard_elems))), elem_base
                )
                vecs.append(
                    fb.global_load_vN(
                        base_ptr, elem_idx, ir_ty, spec.vec, align=elem_bytes * spec.vec
                    )
                )
            vec_post = None
            if fused_ep is not None:
                ep_row, ep_col = _row_col(elem_base)

                def _vec_post(
                    w: Value, lane: int, _ep=fused_ep, _r=ep_row, _c=ep_col
                ) -> Value:
                    for ep_op in _ep.ops:
                        w = ep_op.apply_element(
                            fb, w, m=_r, n=_c, elem_idx=lane, params=_ep._live_params
                        )
                    return w

                vec_post = _vec_post
            if spec.dtype == "bf16":
                emit_ordered_fold_vec(
                    fb,
                    vecs,
                    out_ptr,
                    elem_base,
                    vec=spec.vec,
                    ranks=spec.ranks,
                    packed=rule,
                    post_op=vec_post,
                )
            else:
                lane_accs = []
                for lane in range(spec.vec):
                    acc = fb.vec_extract(vecs[0], lane)
                    for pos in range(1, spec.ranks):
                        acc = fb.fadd(acc, fb.vec_extract(vecs[pos], lane))
                    if vec_post is not None:
                        acc = vec_post(acc, lane)
                    lane_accs.append(acc)
                fb.global_store_vN(
                    out_ptr,
                    elem_base,
                    fb.vec_pack(lane_accs, ir_ty),
                    spec.vec,
                    align=elem_bytes * spec.vec,
                )
            continue

        f_idx = v_idx
        rule = fb.global_load_i64(orders_ptr, fb.lshr(f_idx, f_shift))
        order = fb.trunc(rule, I32)

        def load(position: int, _order=order, _idx=f_idx):
            sender = fb.land(fb.lshr(_order, fc(3 * position)), fc(spec.ranks - 1))
            offset = fb.select(
                fb.cmp_eq(sender, f_owner),
                fc(spec.input_off // elem_bytes),
                fc(spec.recv_off // elem_bytes),
            )
            elem_idx = fb.add(
                fb.add(offset, fb.mul(sender, fc(spec.shard_elems))), _idx
            )
            if spec.dtype == "bf16":
                return fb.global_load_bf16(base_ptr, elem_idx)
            if spec.dtype == "fp16":
                return fb.global_load_f16(base_ptr, elem_idx)
            if spec.dtype in ("fp32", "fp8"):
                return fb.global_load_f32(base_ptr, elem_idx)
            if spec.dtype == "int8":
                return fb.global_load_i32(base_ptr, elem_idx)
            return fb.global_load_f64(base_ptr, elem_idx)

        scalar_post = None
        if fused_ep is not None:
            ep_row, ep_col = _row_col(f_idx)
            scalar_post = (
                lambda w, _ep=fused_ep, _r=ep_row, _c=ep_col: _ep.apply_scalar(
                    fb, w, _r, _c
                )
            )

        if spec.dtype == "bf16":
            emit_ordered_fold_word(
                fb,
                load,
                out_ptr,
                f_idx,
                ranks=spec.ranks,
                packed=rule,
                post_op=scalar_post,
            )
        else:
            acc = load(0)
            for pos in range(1, spec.ranks):
                acc = (
                    fb.add(acc, load(pos))
                    if spec.dtype == "int8"
                    else fb.fadd(acc, load(pos))
                )
            if scalar_post is not None:
                acc = scalar_post(acc)
            fb.global_store(out_ptr, f_idx, acc, align=elem_bytes)

    fb.ret()
    verify_or_raise(fb.kernel)
    return fb.kernel


def build_transport(spec: TransportSpec, *, arch: str = "gfx950") -> KernelDef:
    """Build a 1-wave pure-rocKE SDMA transport phase kernel."""
    _check_sdma_arch(arch)
    layout = spec.layout
    is_scatter_leg = spec.mode in ("scatter", "drain")
    bar_off = layout.bar_scatter_off if is_scatter_leg else layout.bar_gather_off
    gen_off = layout.gen_scatter_off if is_scatter_leg else layout.gen_gather_off
    do_quiet = spec.mode in ("scatter", "drain", "gather")

    b = IRBuilder(spec.kernel_name, capture_loc=False)
    b.kernel.attrs["workgroup_size"] = 64
    dc = b.param("dev_comm", I64)
    win = b.param("window", I64)
    rank = b.param("rank", I32)
    c32 = b.const_i32
    c64 = b.const_i64

    tid = b.thread_id_x()
    active = b.land(b.cmp_ult(tid, c32(layout.ranks)), b.cmp_ne(tid, rank))
    rank64 = b.zext(rank, I64)
    tid64 = b.zext(tid, I64)

    gen_ptr = b.comm_local_ptr(win, c64(gen_off), I32)
    old_gen = b.global_load_i32(gen_ptr, c32(0), align=4)
    next_gen = b.add(old_gen, c32(1))

    with b.scf_if(active):
        if spec.mode == "scatter":
            src_off = b.add(
                c64(layout.input_off), b.mul(tid64, c64(layout.slice_bytes))
            )
            dst_off = b.add(
                c64(layout.recv_off), b.mul(rank64, c64(layout.slice_bytes))
            )
            b.comm_put(
                dc,
                tid,
                win,
                dst_off,
                win,
                src_off,
                c64(layout.slice_bytes),
                c32(spec.queue),
            )
        elif spec.mode == "gather":
            my_off = b.add(
                c64(layout.output_off), b.mul(rank64, c64(layout.slice_bytes))
            )
            b.comm_put(
                dc,
                tid,
                win,
                my_off,
                win,
                my_off,
                c64(layout.slice_bytes),
                c32(spec.queue),
                remote_signal=spec.remote_signal,
            )

        if spec.remote_signal:
            expected = b.mul(b.zext(next_gen, I64), c64(spec.signal_stride))
            b.comm_wait_signal(dc, tid, c32(spec.queue), expected)
            b.comm_quiet(dc, tid, c32(spec.queue))
        else:
            if do_quiet:
                b.comm_quiet(dc, tid, c32(spec.queue))

            peer_flag_ptr = b.comm_peer_ptr(win, tid, c64(bar_off), I32)
            b.global_flag_store(
                peer_flag_ptr, rank, next_gen, scope="system", ordering="release"
            )
            my_flag_ptr = b.comm_local_ptr(win, c64(bar_off), I32)
            b.global_flag_wait_ge(my_flag_ptr, tid, next_gen, scope="system")

    b.sync(fence="none")
    with b.scf_if(b.cmp_eq(tid, c32(0))):
        b.global_store(gen_ptr, c32(0), next_gen, align=4)
    b.ret()
    verify_or_raise(b.kernel)
    return b.kernel


def _build_fold_quant_fp8(
    spec: GemmAllReduceSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """Build exact BF16 ordered fold + in-register wave-scaled 128-bit FP8 quantize."""
    fold_spec = spec.fold
    layout = spec.layout
    ranks = fold_spec.ranks
    wait_chunks = fold_spec.wait_chunks
    block_size = 256
    shard_elems = fold_spec.shard_elems
    if shard_elems <= 0 or shard_elems % (block_size * 16) != 0:
        raise ValueError(
            f"fp8 fold requires positive shard_elems divisible by "
            f"{block_size * 16}, got {shard_elems}"
        )
    grid_x = shard_elems // (block_size * 16)
    if wait_chunks > 0 and (grid_x < wait_chunks or grid_x % wait_chunks != 0):
        raise ValueError(
            f"fp8 fold grid_x={grid_x} must be >= and divisible by "
            f"wait_chunks={wait_chunks}"
        )
    base_arch = arch.split(":", 1)[0].split("-", 1)[0]
    fp8_max = 448.0 if base_arch == "gfx950" else 240.0

    fb = IRBuilder(fold_spec.name, capture_loc=False)
    fb.kernel.attrs["workgroup_size"] = block_size
    base_ptr = fb.param("window", PtrType(BF16, "global"))
    orders_ptr = fb.param("orders", PtrType(I64, "global"))
    out_ptr = fb.param("out", PtrType(BF16, "global"))
    f_owner = fb.param("owner", I32)
    f_shift = fb.param("group_shift", I32)
    f_dc = fb.param("dev_comm", I64)
    f_win = fb.param("win_handle", I64)
    fc, fc64, cf = fb.const_i32, fb.const_i64, fb.const_f32

    tid = fb.thread_id_x()
    bid = fb.block_id_x()
    if wait_chunks > 0:
        wgs_per_chunk = grid_x // wait_chunks
        chunk_id = fb.div(bid, fc(wgs_per_chunk)) if wait_chunks > 1 else fc(0)
        gen_ptr = fb.comm_local_ptr(f_win, fc64(layout.gen_gather_off), I32)
        gen = fb.zext(fb.global_load_i32(gen_ptr, fc(0), align=4), I64)
        expected = fb.add(
            fb.mul(gen, fc64(wait_chunks + 1)), fb.add(fb.zext(chunk_id, I64), fc64(1))
        )
        with fb.scf_if(fb.land(fb.cmp_ult(tid, fc(ranks)), fb.cmp_ne(tid, f_owner))):
            fb.comm_wait_signal(f_dc, tid, fc(0), expected)
        fb.sync(fence="none")

    my_slot_off = fb.add(
        fc64(layout.fp8_gather_off),
        fb.mul(fb.zext(f_owner, I64), fc64(layout.fp8_slot_bytes)),
    )
    fp8_ptr = fb.comm_local_ptr(f_win, my_slot_off, FP8E4M3)
    scale_ptr = fb.comm_local_ptr(
        f_win, fb.add(my_slot_off, fc64(layout.fp8_scale_rel_off)), F32
    )

    v_idx = fb.add(fb.mul(bid, fc(block_size)), tid)
    elem_base = fb.mul(v_idx, fc(16))
    rule = fb.global_load_i64(orders_ptr, fb.lshr(elem_base, f_shift))
    order = fb.trunc(rule, I32)

    f32_all = []
    amax = cf(0.0)
    for half in range(2):
        eb = elem_base if half == 0 else fb.add(elem_base, fc(8))
        vecs = []
        for position in range(ranks):
            sender = fb.land(fb.lshr(order, fc(3 * position)), fc(ranks - 1))
            offset = fb.select(
                fb.cmp_eq(sender, f_owner),
                fc(layout.input_off // 2),
                fc(layout.recv_off // 2),
            )
            elem_idx = fb.add(fb.add(offset, fb.mul(sender, fc(shard_elems))), eb)
            vecs.append(fb.global_load_vN(base_ptr, elem_idx, BF16, 8, align=16))

        bf_lanes = []
        for lane in range(8):
            acc = fb.vec_extract(vecs[0], lane)
            for pos in range(1, ranks):
                nxt = fb.vec_extract(vecs[pos], lane)
                acc = fb.trunc_f32_to_bf16(
                    fb.fadd(fb.cast_to_f32(nxt), fb.cast_to_f32(acc))
                )
            bf_lanes.append(acc)
            af = fb.cast_to_f32(acc)
            f32_all.append(af)
            amax = fb.fmax(amax, fb.fabs(af))
        fb.global_store_vN(out_ptr, eb, fb.vec_pack(bf_lanes, BF16), 8, align=16)

    wave_amax = fb.wave_reduce(amax, "fmax")
    scale = fb.fmax(fb.fmul(wave_amax, cf(1.0 / fp8_max)), cf(1e-12))
    inv_scale = fb.fdiv(cf(1.0), scale)

    s_all = [fb.fmul(v, inv_scale) for v in f32_all]
    q_lanes = []
    for g in range(4):
        qg = fb.cvt_pk_fp8_f32x4(fb.vec_pack(s_all[4 * g : 4 * g + 4], F32))
        for j in range(4):
            q_lanes.append(fb.vec_extract(qg, j))
    fb.global_store_vN(fp8_ptr, elem_base, fb.vec_pack(q_lanes, FP8E4M3), 16, align=16)

    wave_id = fb.add(fb.mul(bid, fc(block_size // 64)), fb.lshr(tid, fc(6)))
    with fb.scf_if(fb.cmp_eq(fb.land(tid, fc(63)), fc(0))):
        fb.global_store(scale_ptr, wave_id, scale, align=4)

    fb.ret()
    verify_or_raise(fb.kernel)
    return fb.kernel


def _build_sdma_fp8_gather(
    spec: GemmAllReduceSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """Build a 1-wave hardware-RSIG SDMA gather for half-size (FP8 + scales) slots."""
    _check_sdma_arch(arch)
    layout = spec.layout
    wait_chunks = spec.fold.wait_chunks
    b = IRBuilder("rocke_sdma_gather", capture_loc=False)
    b.kernel.attrs["workgroup_size"] = 64
    dc = b.param("dev_comm", I64)
    win = b.param("window", I64)
    rank = b.param("rank", I32)
    c32, c64 = b.const_i32, b.const_i64
    tid = b.thread_id_x()
    active = b.land(b.cmp_ult(tid, c32(layout.ranks)), b.cmp_ne(tid, rank))
    gen_ptr = b.comm_local_ptr(win, c64(layout.gen_gather_off), I32)
    next_gen = b.add(b.global_load_i32(gen_ptr, c32(0), align=4), c32(1))
    with b.scf_if(active):
        my_off = b.add(
            c64(layout.fp8_gather_off),
            b.mul(b.zext(rank, I64), c64(layout.fp8_slot_bytes)),
        )
        b.comm_put(
            dc,
            tid,
            win,
            my_off,
            win,
            my_off,
            c64(layout.fp8_slot_bytes),
            c32(0),
            remote_signal=wait_chunks > 0,
        )
        if wait_chunks > 0:
            expected = b.mul(b.zext(next_gen, I64), c64(wait_chunks + 1))
            b.comm_wait_signal(dc, tid, c32(0), expected)
            b.comm_quiet(dc, tid, c32(0))
        else:
            b.comm_quiet(dc, tid, c32(0))
            b.global_flag_store(
                b.comm_peer_ptr(win, tid, c64(layout.bar_gather_off), I32),
                rank,
                next_gen,
                scope="system",
                ordering="release",
            )
            b.global_flag_wait_ge(
                b.comm_local_ptr(win, c64(layout.bar_gather_off), I32),
                tid,
                next_gen,
                scope="system",
            )
    b.sync(fence="none")
    with b.scf_if(b.cmp_eq(tid, c32(0))):
        b.global_store(gen_ptr, c32(0), next_gen, align=4)
    b.ret()
    verify_or_raise(b.kernel)
    return b.kernel


def _build_local_dequant_fp8(
    spec: GemmAllReduceSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """Build a local-HBM 128-bit FP8 -> BF16 dequantize kernel for gathered peer slots."""
    layout = spec.layout
    ranks = spec.fold.ranks
    block_size = 256
    shard_elems = spec.fold.shard_elems
    b = IRBuilder("rocke_sdma_dequant_fp8", capture_loc=False)
    b.kernel.attrs["workgroup_size"] = block_size
    out_full = b.param("out_full", PtrType(BF16, "global"))
    rank = b.param("rank", I32)
    win = b.param("win_handle", I64)
    c, c64 = b.const_i32, b.const_i64
    tid = b.thread_id_x()
    bid = b.block_id_x()
    v_idx = b.add(b.mul(bid, c(block_size)), tid)
    elem_base = b.mul(v_idx, c(16))
    wave_id = b.add(b.mul(bid, c(block_size // 64)), b.lshr(tid, c(6)))

    for step in range(1, ranks):
        peer = b.land(b.add(rank, c(step)), c(ranks - 1))
        peer_off = b.add(
            c64(layout.fp8_gather_off),
            b.mul(b.zext(peer, I64), c64(layout.fp8_slot_bytes)),
        )
        peer_fp8 = b.comm_local_ptr(win, peer_off, FP8E4M3)
        peer_scale = b.comm_local_ptr(
            win, b.add(peer_off, c64(layout.fp8_scale_rel_off)), F32
        )
        sc = b.global_load_f32(peer_scale, wave_id, align=4)
        q16 = b.global_load_vN(peer_fp8, elem_base, FP8E4M3, 16, align=16)
        dst_base = b.add(b.mul(peer, c(shard_elems)), elem_base)
        for half in range(2):
            bf_lanes = []
            for g in range(2):
                off = 8 * half + 4 * g
                q4 = b.vec_pack(
                    [b.vec_extract(q16, off + j) for j in range(4)], FP8E4M3
                )
                f4 = b.cvt_pk_f32_fp8x4(q4)
                for j in range(4):
                    bf_lanes.append(
                        b.trunc_f32_to_bf16(b.fmul(b.vec_extract(f4, j), sc))
                    )
            b.global_store_vN(
                out_full,
                b.add(dst_base, c(8 * half)),
                b.vec_pack(bf_lanes, BF16),
                8,
                align=16,
            )

    b.ret()
    verify_or_raise(b.kernel)
    return b.kernel


def build_gemm_allreduce(
    spec: GemmAllReduceSpec, *, arch: str = "gfx950"
) -> KernelModule:
    """Build all kernels for a distributed GEMM + AllReduce/ReduceScatter ``KernelModule``."""
    arch = _check_sdma_arch(arch)
    if spec.collective == "reduce_scatter":
        _check_sdma_arch(arch)
        plain_k = build_dist_gemm(spec.gemm_plain, arch=arch)
        companions: dict[str, KernelDef] = {}
        if spec.gemm_fused is not None:
            primary_k = build_dist_gemm(spec.gemm_fused, arch=arch)
            companions["plain_gemm"] = plain_k
        else:
            primary_k = plain_k
        companions["fold"] = build_ordered_fold(spec.fold, arch=arch)
        if spec.fold.epilogue.kind != "none":
            companions["rs_barrier"] = _build_sp_rs_barrier(spec.layout)
        else:
            companions["rs_barrier"] = build_transport(
                TransportSpec(mode="rs_barrier", layout=spec.layout), arch=arch
            )
        return KernelModule(primary=primary_k, companions=companions)

    plain_k = build_dist_gemm(spec.gemm_plain, arch=arch)
    companions = {}
    if spec.gemm_fused is not None:
        primary_k = build_dist_gemm(spec.gemm_fused, arch=arch)
        companions["plain_gemm"] = plain_k
    else:
        primary_k = plain_k
    if spec.gather_wire_dtype == "fp8":
        companions["fold"] = _build_fold_quant_fp8(spec, arch=arch)
        companions["dequant"] = _build_local_dequant_fp8(spec, arch=arch)
    else:
        companions["fold"] = build_ordered_fold(spec.fold, arch=arch)
    use_rsig_gather = (
        spec.gemm_fused is not None
        and spec.gemm_fused.comm.remote_signal
        and spec.fold.wait_chunks > 0
    )
    for mode in TRANSPORT_MODES:
        if mode == "gather" and spec.gather_wire_dtype == "fp8":
            companions[mode] = _build_sdma_fp8_gather(spec, arch=arch)
            continue
        if mode == "gather" and use_rsig_gather:
            tr_spec = TransportSpec(
                mode=mode,
                layout=spec.layout,
                remote_signal=True,
                signal_stride=spec.fold.wait_chunks + 1,
            )
        else:
            tr_spec = TransportSpec(mode=mode, layout=spec.layout)
        companions[mode] = build_transport(tr_spec, arch=arch)
    return KernelModule(primary=primary_k, companions=companions)


def select_gemm_allreduce_spec(
    m: int,
    n: int,
    k: int,
    *,
    ranks: int = 8,
    cus: int = 304,
    dtype: str = "bf16",
    layout: WindowLayout | None = None,
    plain_name: str = "rocke_gen_gemm_plain",
    fused_name: str = "rocke_gen_gemm_fused_put",
    fold_name: str = "rocke_gen_fold",
    pipelined: bool = False,
    arch: str = "gfx950",
    gather_wire_dtype: str = "native",
    collective: str = "all_reduce",
    fold_epilogue: str | FoldEpilogueSpec | FusedEpilogue = "none",
    eps: float = 1e-6,
) -> GemmAllReduceSpec:
    """Select an auto-tiled :class:`GemmAllReduceSpec` for ``(m, n, k)``."""
    _check_sdma_arch(arch)
    if dtype not in SUPPORTED_DISTRIBUTED_DTYPES:
        raise ValueError(f"unsupported dtype {dtype!r}")
    if gather_wire_dtype not in ("native", "fp8"):
        raise ValueError(f"unsupported gather_wire_dtype {gather_wire_dtype!r}")
    if collective not in COLLECTIVE_MODES:
        raise ValueError(
            f"unsupported collective {collective!r}; expected one of {COLLECTIVE_MODES}"
        )
    if isinstance(fold_epilogue, FoldEpilogueSpec):
        ep_spec = fold_epilogue
    elif isinstance(fold_epilogue, FusedEpilogue):
        ep_spec = (
            FoldEpilogueSpec(
                kind="pointwise",
                row_width=n,
                ops=tuple(fold_epilogue.ops),
            )
            if fold_epilogue.ops
            else FoldEpilogueSpec()
        )
    else:
        if fold_epilogue not in FOLD_EPILOGUES:
            raise ValueError(
                f"unsupported fold_epilogue {fold_epilogue!r}; expected one of {FOLD_EPILOGUES}"
            )
        ep_spec = (
            FoldEpilogueSpec(kind=fold_epilogue, row_width=n, eps=eps)
            if fold_epilogue != "none"
            else FoldEpilogueSpec()
        )
    if (
        ep_spec.kind in ("residual_rmsnorm", "rmsnorm", "layernorm")
        and collective != "reduce_scatter"
    ):
        raise ValueError(
            f"row-norm fold_epilogue={ep_spec.kind!r} requires "
            f"collective='reduce_scatter', got {collective!r}"
        )
    if ep_spec.kind != "none":
        pipelined = True
    elem_bytes = _DTYPE_ELEM_BYTES[dtype]
    total_bytes = elem_bytes * m * n
    shard = m * n // ranks
    if gather_wire_dtype == "fp8":
        if dtype != "bf16":
            raise ValueError(
                f"gather_wire_dtype='fp8' requires dtype='bf16', got {dtype!r}"
            )
        if shard % (256 * 16) != 0:
            raise ValueError(
                f"gather_wire_dtype='fp8' requires shard={shard} divisible by 4096"
            )
    win_layout = layout or make_window_layout(
        total_bytes,
        ranks=ranks,
        fp8_gather_elems=shard if gather_wire_dtype == "fp8" else 0,
    )
    slice_bytes = win_layout.slice_bytes

    target = ArchTarget.from_gfx(arch.split(":", 1)[0])
    acc_ty = "fp64" if dtype == "fp64" else "fp32"
    data_dtype = dtype if dtype in ("bf16", "fp16", "fp64") else "bf16"
    native_mma = target.mma.select_largest_k(
        a_dtype=data_dtype,
        b_dtype=data_dtype,
        c_dtype=acc_ty,
        m=16,
        n=16,
    )
    native_wtk = (
        native_mma.k if native_mma is not None else (4 if dtype == "fp64" else 16)
    )

    def _tile_candidates() -> tuple[tuple[int, int, int, int, int, int], ...]:
        if dtype == "fp64":
            return ((64, 64, 16, 2, 2, 1),)
        if dtype == "fp8":
            return ((16, 16, 128, 1, 1, 1),)
        if dtype in ("fp32", "int8"):
            return ((32, 32, 16, 2, 2, 1),)
        out: list[tuple[int, int, int, int, int, int]] = []
        seen: set[tuple[int, int, int, int, int, int]] = set()
        # High arithmetic intensity (compute-heavy K): prefer 128x256 macro-tile
        # (higher FLOP/byte reuse) when it fits target LDS and saturates CUs.
        if k >= 4096 and native_wtk >= 32:
            wide = (128, 256, 2 * native_wtk, 2, 4, 1)
            seen.add(wide)
            out.append(wide)
        for unit_k in (native_wtk, 16) if native_wtk > 16 else (16,):
            for tm, tn, ks, wm, wn, wk in _TILE_CANDIDATES_KSTEPS:
                cand = (tm, tn, ks * unit_k, wm, wn, wk)
                if cand not in seen:
                    seen.add(cand)
                    out.append(cand)
        return tuple(out)

    cands = _tile_candidates()

    def _tile_fits_lds(tm: int, tn: int, tk: int) -> bool:
        bufs = (
            2
            if (tm >= 128 and tk >= 32 and dtype not in ("fp64", "fp8", "fp32", "int8"))
            else 1
        )
        return target.fits_lds(bufs * (tm + tn) * tk * elem_bytes)

    feasible = []
    for tm, tn, tk, wm, wn, wk in cands:
        if not _tile_fits_lds(tm, tn, tk):
            continue
        if m % (ranks * tm) != 0 or n % tn != 0 or k % tk != 0:
            continue
        rows_per_owner = m // (ranks * tm)
        cols = n // tn
        tiles_per_owner = rows_per_owner * cols
        if not (_is_pow2(tiles_per_owner) and _is_pow2(m // tm)):
            continue
        chunks = 1
        if slice_bytes >= (4 << 20):
            chunk_cands = (8, 4, 2) if slice_bytes >= (16 << 20) else (4, 2)
            for cand_c in chunk_cands:
                if (
                    rows_per_owner >= cand_c
                    and rows_per_owner % cand_c == 0
                    and _is_pow2(tiles_per_owner // cand_c)
                ):
                    chunks = cand_c
                    break
        feasible.append((tm, tn, tk, wm, wn, wk, chunks, cols * (m // tm)))

    fused_eligible = bool(feasible)
    if feasible:
        saturated = [x for x in feasible if x[7] >= int(cus * 0.8)]
        chosen = (
            saturated[0] if saturated else max(feasible, key=lambda x: (x[7], x[2]))
        )
        tm, tn, tk, wm, wn, wk, chunks, _ = chosen
    else:
        chosen = None
        for tm, tn, tk, wm, wn, wk in reversed(cands):
            if (
                _tile_fits_lds(tm, tn, tk)
                and m % tm == 0
                and n % tn == 0
                and k % tk == 0
            ):
                chosen = (tm, tn, tk, wm, wn, wk)
                break
        if chosen is None:
            raise ValueError(
                f"no valid TileSpec for M={m}, N={n}, K={k}, ranks={ranks}"
            )
        tm, tn, tk, wm, wn, wk = chosen
        chunks = 1

    swiz = tm >= 128 and tk >= 32 and dtype not in ("fp64", "fp8", "fp32", "int8")
    mma_op = target.mma.select_largest_k(
        a_dtype=data_dtype,
        b_dtype=data_dtype,
        c_dtype=acc_ty,
        m=16,
        n=16,
        k_max=tk,
    )
    wtk = mma_op.k if mma_op is not None else (4 if dtype == "fp64" else 16)
    gemm_base = UniversalGemmSpec(
        name=plain_name,
        tile=TileSpec(
            tile_m=tm,
            tile_n=tn,
            tile_k=tk,
            warp_m=wm,
            warp_n=wn,
            warp_k=wk,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=wtk,
        ),
        trait=TraitSpec(
            pipeline="comp_v3" if swiz else "compv4",
            scheduler="intrawave",
            epilogue="direct",
            pad_m=False,
            pad_n=False,
            pad_k=False,
            lds_swizzle=swiz,
        ),
        data=DataSpec(
            dtype_a=data_dtype,
            dtype_b=data_dtype,
            dtype_c=data_dtype,
            dtype_acc=acc_ty,
        ),
        block_size=wm * wn * wk * 64,
    )
    can_pipeline = pipelined and fused_eligible
    comm = CommSpec(
        ranks=ranks,
        chunks_per_owner=chunks,
        input_off=win_layout.input_off,
        recv_off=win_layout.recv_off,
        slice_bytes=slice_bytes,
        remote_signal=can_pipeline,
    )
    gemm_plain = DistGemmSpec(
        m=m,
        n=n,
        k=k,
        name=plain_name,
        gemm=gemm_base,
        comm=comm,
        dtype=dtype,
        fused=False,
    )
    gemm_fused = (
        DistGemmSpec(
            m=m,
            n=n,
            k=k,
            name=fused_name,
            gemm=replace(gemm_base, name=fused_name),
            comm=comm,
            dtype=dtype,
            fused=True,
        )
        if fused_eligible
        else None
    )
    fold_block = min(256, shard)
    if gather_wire_dtype == "fp8":
        fold_vec, unroll = 8, 2
    elif (
        dtype in ("bf16", "fp16")
        and shard >= fold_block * 8
        and shard % (fold_block * 8) == 0
        and win_layout.input_off % (elem_bytes * 8) == 0
        and win_layout.recv_off % (elem_bytes * 8) == 0
    ):
        fold_vec, unroll = 8, 1
    else:
        fold_vec = 1
        unroll = 4 if shard >= 4096 and shard % (fold_block * 4) == 0 else 1
    rs_stride = chunks if (collective == "reduce_scatter" and can_pipeline) else 0
    if ep_spec.kind in ("residual_rmsnorm", "rmsnorm", "layernorm"):
        if gemm_fused is None:
            raise ValueError(
                f"shape ({m}, {n}, {k}) is not eligible for fused SDMA scatter"
            )
        ep_vec = 8 if n % (256 * 8) == 0 else 4
        if fold_name == "rocke_gen_fold":
            ep_fold_name = (
                "rocke_sp_fold_res_rmsnorm"
                if ep_spec.kind == "residual_rmsnorm" and not ep_spec.ops
                else f"rocke_sp_fold_{ep_spec.kind}"
            )
        else:
            ep_fold_name = fold_name
        ep_resolved = (
            ep_spec
            if ep_spec.row_width > 0
            else FoldEpilogueSpec(
                kind=ep_spec.kind, row_width=n, eps=ep_spec.eps, ops=ep_spec.ops
            )
        )
        fold = OrderedFoldSpec(
            shard_elems=shard,
            name=ep_fold_name,
            ranks=ranks,
            dtype=dtype,
            input_off=win_layout.input_off,
            recv_off=win_layout.recv_off,
            block_size=256,
            unroll=1,
            vec=ep_vec,
            wait_chunks=gemm_fused.comm.chunks_per_owner,
            gen_off=win_layout.gen_gather_off,
            epilogue=ep_resolved,
            signal_stride=rs_stride,
        )
    elif ep_spec.kind == "pointwise":
        ep_resolved = (
            ep_spec
            if ep_spec.row_width > 0
            else FoldEpilogueSpec(
                kind="pointwise", row_width=n, eps=ep_spec.eps, ops=ep_spec.ops
            )
        )
        ep_fold_name = (
            "rocke_sp_fold_pointwise" if fold_name == "rocke_gen_fold" else fold_name
        )
        fold = OrderedFoldSpec(
            shard_elems=shard,
            name=ep_fold_name,
            ranks=ranks,
            dtype=dtype,
            input_off=win_layout.input_off,
            recv_off=win_layout.recv_off,
            block_size=fold_block,
            unroll=unroll,
            vec=fold_vec,
            wait_chunks=(chunks if can_pipeline else 0),
            gen_off=win_layout.gen_gather_off,
            epilogue=ep_resolved,
            signal_stride=rs_stride,
        )
    else:
        fold = OrderedFoldSpec(
            shard_elems=shard,
            name=fold_name,
            ranks=ranks,
            dtype=dtype,
            input_off=win_layout.input_off,
            recv_off=win_layout.recv_off,
            block_size=fold_block,
            unroll=unroll,
            vec=fold_vec,
            wait_chunks=(chunks if can_pipeline else 0),
            gen_off=win_layout.gen_gather_off,
            signal_stride=rs_stride,
        )
    return GemmAllReduceSpec(
        gemm_plain=gemm_plain,
        gemm_fused=gemm_fused,
        fold=fold,
        layout=win_layout,
        gather_wire_dtype=gather_wire_dtype,
        collective=collective,
    )


# ---------------------------------------------------------------------------
# Track 1: Super-Fused Sequence-Parallel GEMM -> ReduceScatter -> Fold+Res+RMSNorm
# ---------------------------------------------------------------------------


def _build_ordered_fold_residual_rmsnorm(
    spec: OrderedFoldSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """Build hardware-signaled vec-wide OrderedFold + ResidualAdd + FP32 RMSNorm."""
    _check_sdma_arch(arch)
    n = spec.epilogue.row_width
    m_shard = spec.shard_elems // n
    shard_elems = spec.shard_elems
    rows_per_chunk = m_shard // spec.wait_chunks
    steps = n // (spec.block_size * spec.vec)

    b = IRBuilder(spec.name, capture_loc=False)
    b.kernel.attrs["workgroup_size"] = spec.block_size
    win_ptr = b.param("window", PtrType(BF16, "global"))
    res_ptr = b.param("residual", PtrType(BF16, "global"), readonly=True)
    gam_ptr = b.param("gamma", PtrType(BF16, "global"), readonly=True)
    out_ptr = b.param("out", PtrType(BF16, "global"))
    owner = b.param("owner", I32)
    dc = b.param("dev_comm", I64)
    win_h = b.param("win_handle", I64)
    c, c64 = b.const_i32, b.const_i64

    row = b.block_id_x()
    tid = b.thread_id_x()
    chunk_id = b.div(row, c(rows_per_chunk)) if spec.wait_chunks > 1 else c(0)

    gen_ptr = b.comm_local_ptr(win_h, c64(spec.gen_off), I32)
    gen = b.zext(b.global_load_i32(gen_ptr, c(0), align=4), I64)
    stride = spec.signal_stride if spec.signal_stride > 0 else spec.wait_chunks
    expected = b.add(b.mul(gen, c64(stride)), b.add(b.zext(chunk_id, I64), c64(1)))
    with b.scf_if(b.land(b.cmp_ult(tid, c(spec.ranks)), b.cmp_ne(tid, owner))):
        b.comm_wait_signal(dc, tid, c(0), expected)
    b.sync(fence="none")

    in_elems = spec.input_off // 2
    recv_elems = spec.recv_off // 2
    row_base = b.mul(row, c(n))

    h_vecs = []
    s_sq = b.const_f32(0.0)
    for st_i in range(steps):
        col = b.mul(b.add(b.mul(c(st_i), c(spec.block_size)), tid), c(spec.vec))
        elem_off = b.add(row_base, col)
        vecs = []
        for snd in range(spec.ranks):
            off = b.select(b.cmp_eq(c(snd), owner), c(in_elems), c(recv_elems))
            idx = b.add(b.add(off, c(snd * shard_elems)), elem_off)
            vecs.append(
                b.global_load_vN(win_ptr, idx, BF16, spec.vec, align=2 * spec.vec)
            )
        res_v = b.global_load_vN(res_ptr, elem_off, BF16, spec.vec, align=2 * spec.vec)

        h_lanes = []
        for lane in range(spec.vec):
            acc = b.vec_extract(vecs[0], lane)
            for snd in range(1, spec.ranks):
                nxt = b.vec_extract(vecs[snd], lane)
                acc = b.trunc_f32_to_bf16(
                    b.fadd(b.cast_to_f32(nxt), b.cast_to_f32(acc))
                )
            r_el = b.vec_extract(res_v, lane)
            h_bf = b.trunc_f32_to_bf16(b.fadd(b.cast_to_f32(acc), b.cast_to_f32(r_el)))
            h_f32 = b.cast_to_f32(h_bf)
            s_sq = b.fma(h_f32, h_f32, s_sq)
            h_lanes.append(h_f32)
        h_vecs.append((col, elem_off, h_lanes))

    lds = b.smem_alloc_f32([spec.block_size], name_hint="sp_rmsnorm_lds")
    total_sq = block_lds_reduce_with_wave_prologue(
        b, s_sq, lds, tid, block_size=spec.block_size, combine="sum", wave_size=64
    )
    inv_rms = b.rsqrt(
        b.fadd(
            b.fmul(total_sq, b.const_f32(1.0 / float(n))),
            b.const_f32(spec.epilogue.eps),
        )
    )

    for col, elem_off, h_lanes in h_vecs:
        gam_v = b.global_load_vN(gam_ptr, col, BF16, spec.vec, align=2 * spec.vec)
        out_lanes = []
        for lane in range(spec.vec):
            norm_bf = b.trunc_f32_to_bf16(b.fmul(h_lanes[lane], inv_rms))
            g_el = b.vec_extract(gam_v, lane)
            y_bf = b.trunc_f32_to_bf16(
                b.fmul(b.cast_to_f32(norm_bf), b.cast_to_f32(g_el))
            )
            out_lanes.append(y_bf)
        b.global_store_vN(
            out_ptr, elem_off, b.vec_pack(out_lanes, BF16), spec.vec, align=2 * spec.vec
        )

    b.ret()
    verify_or_raise(b.kernel)
    return b.kernel


def _build_ordered_fold_row_norm(
    spec: OrderedFoldSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """Build hardware-signaled OrderedFold + arbitrary FusedEpilogue + RMSNorm/LayerNorm."""
    _check_sdma_arch(arch)
    n = spec.epilogue.row_width
    m_shard = spec.shard_elems // n
    shard_elems = spec.shard_elems
    rows_per_chunk = m_shard // spec.wait_chunks
    steps = n // (spec.block_size * spec.vec)
    is_layernorm = spec.epilogue.kind == "layernorm"

    b = IRBuilder(spec.name, capture_loc=False)
    b.kernel.attrs["workgroup_size"] = spec.block_size
    win_ptr = b.param("window", PtrType(BF16, "global"))
    gam_ptr = b.param("gamma", PtrType(BF16, "global"), readonly=True)
    beta_ptr = (
        b.param("beta", PtrType(BF16, "global"), readonly=True)
        if is_layernorm
        else None
    )
    out_ptr = b.param("out", PtrType(BF16, "global"))
    owner = b.param("owner", I32)
    dc = b.param("dev_comm", I64)
    win_h = b.param("win_handle", I64)
    c, c64 = b.const_i32, b.const_i64

    fused_ep: FusedEpilogue | None = None
    if spec.epilogue.ops:
        fused_ep = FusedEpilogue(ops=spec.epilogue.ops, dtype=BF16).with_dtype(BF16)
        fused_ep.declare_params(b)
        fused_ep.record_runtime(b, N=c(n))

    row = b.block_id_x()
    tid = b.thread_id_x()
    chunk_id = b.div(row, c(rows_per_chunk)) if spec.wait_chunks > 1 else c(0)
    stride = spec.signal_stride if spec.signal_stride > 0 else spec.wait_chunks

    gen_ptr = b.comm_local_ptr(win_h, c64(spec.gen_off), I32)
    gen = b.zext(b.global_load_i32(gen_ptr, c(0), align=4), I64)
    expected = b.add(b.mul(gen, c64(stride)), b.add(b.zext(chunk_id, I64), c64(1)))
    with b.scf_if(b.land(b.cmp_ult(tid, c(spec.ranks)), b.cmp_ne(tid, owner))):
        b.comm_wait_signal(dc, tid, c(0), expected)
    b.sync(fence="none")

    in_elems = spec.input_off // 2
    recv_elems = spec.recv_off // 2
    row_base = b.mul(row, c(n))

    h_vecs = []
    s_sum = b.const_f32(0.0)
    s_sq = b.const_f32(0.0)
    for st_i in range(steps):
        col = b.mul(b.add(b.mul(c(st_i), c(spec.block_size)), tid), c(spec.vec))
        elem_off = b.add(row_base, col)
        vecs = []
        for snd in range(spec.ranks):
            off = b.select(b.cmp_eq(c(snd), owner), c(in_elems), c(recv_elems))
            idx = b.add(b.add(off, c(snd * shard_elems)), elem_off)
            vecs.append(
                b.global_load_vN(win_ptr, idx, BF16, spec.vec, align=2 * spec.vec)
            )

        h_lanes = []
        for lane in range(spec.vec):
            acc = b.vec_extract(vecs[0], lane)
            for snd in range(1, spec.ranks):
                nxt = b.vec_extract(vecs[snd], lane)
                acc = b.trunc_f32_to_bf16(
                    b.fadd(b.cast_to_f32(nxt), b.cast_to_f32(acc))
                )
            if fused_ep is not None:
                for ep_op in fused_ep.ops:
                    acc = ep_op.apply_element(
                        b,
                        acc,
                        m=row,
                        n=col,
                        elem_idx=lane,
                        params=fused_ep._live_params,
                    )
            h_f32 = b.cast_to_f32(acc)
            if is_layernorm:
                s_sum = b.fadd(s_sum, h_f32)
            s_sq = b.fma(h_f32, h_f32, s_sq)
            h_lanes.append(h_f32)
        h_vecs.append((col, elem_off, h_lanes))

    inv_n = b.const_f32(1.0 / float(n))
    lds = b.smem_alloc_f32([spec.block_size], name_hint="sp_norm_lds")
    total_sq = block_lds_reduce_with_wave_prologue(
        b, s_sq, lds, tid, block_size=spec.block_size, combine="sum", wave_size=64
    )
    if is_layernorm:
        # Synchronize before reusing the shared LDS scratch buffer for the second reduction.
        b.sync()
        total_sum = block_lds_reduce_with_wave_prologue(
            b, s_sum, lds, tid, block_size=spec.block_size, combine="sum", wave_size=64
        )
        mean = b.fmul(total_sum, inv_n)
        var = b.fmax(
            b.fsub(b.fmul(total_sq, inv_n), b.fmul(mean, mean)), b.const_f32(0.0)
        )
        inv_std = b.rsqrt(b.fadd(var, b.const_f32(spec.epilogue.eps)))
    else:
        mean = None
        inv_std = b.rsqrt(
            b.fadd(b.fmul(total_sq, inv_n), b.const_f32(spec.epilogue.eps))
        )

    for col, elem_off, h_lanes in h_vecs:
        gam_v = b.global_load_vN(gam_ptr, col, BF16, spec.vec, align=2 * spec.vec)
        beta_v = (
            b.global_load_vN(beta_ptr, col, BF16, spec.vec, align=2 * spec.vec)
            if beta_ptr is not None
            else None
        )
        out_lanes = []
        for lane in range(spec.vec):
            centered = (
                b.fsub(h_lanes[lane], mean) if mean is not None else h_lanes[lane]
            )
            norm_bf = b.trunc_f32_to_bf16(b.fmul(centered, inv_std))
            g_el = b.vec_extract(gam_v, lane)
            scaled = b.fmul(b.cast_to_f32(norm_bf), b.cast_to_f32(g_el))
            if beta_v is not None:
                scaled = b.fadd(scaled, b.cast_to_f32(b.vec_extract(beta_v, lane)))
            out_lanes.append(b.trunc_f32_to_bf16(scaled))
        b.global_store_vN(
            out_ptr, elem_off, b.vec_pack(out_lanes, BF16), spec.vec, align=2 * spec.vec
        )

    b.ret()
    verify_or_raise(b.kernel)
    return b.kernel


def _build_sp_rs_barrier(
    layout: WindowLayout, *, name: str = "rocke_sp_rs_barrier"
) -> KernelDef:
    """1-wave hardware-signaled barrier + gen_gather increment for ReduceScatter loops."""
    b = IRBuilder(name, capture_loc=False)
    b.kernel.attrs["workgroup_size"] = 64
    dc = b.param("dev_comm", I64)
    win = b.param("window", I64)
    rank = b.param("rank", I32)
    c, c64 = b.const_i32, b.const_i64
    tid = b.thread_id_x()

    gp = b.comm_local_ptr(win, c64(layout.gen_gather_off), I32)
    gen = b.add(b.global_load_i32(gp, c(0), align=4), c(1))
    with b.scf_if(b.land(b.cmp_ult(tid, c(layout.ranks)), b.cmp_ne(tid, rank))):
        b.comm_quiet(dc, tid, c(0))
        b.global_flag_store(
            b.comm_peer_ptr(win, tid, c64(layout.bar_gather_off), I32),
            rank,
            gen,
            scope="system",
            ordering="release",
        )
        b.global_flag_wait_ge(
            b.comm_local_ptr(win, c64(layout.bar_gather_off), I32),
            tid,
            gen,
            scope="system",
        )
    b.sync(fence="none")
    with b.scf_if(b.cmp_eq(tid, c(0))):
        b.global_store(gp, c(0), gen, align=4)
    b.ret()
    verify_or_raise(b.kernel)
    return b.kernel


# ---------------------------------------------------------------------------
# Track 2: Single-Stream Hardware-Pipelined AllGather -> GEMM (2 kernels)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AllGatherGemmSpec:
    """Spec for 2-kernel single-stream hardware-pipelined ``AllGather -> GEMM``."""

    m: int
    n: int
    k: int
    gemm: UniversalGemmSpec = field(
        default_factory=lambda: UniversalGemmSpec(
            name="rocke_ag_pipelined_gemm",
            tile=TileSpec(
                tile_m=128,
                tile_n=128,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_k=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
            ),
            trait=TraitSpec(
                pipeline="comp_v3",
                scheduler="intrawave",
                epilogue="direct",
                pad_m=False,
                pad_n=False,
                pad_k=False,
                lds_swizzle=True,
            ),
            data=DataSpec(
                dtype_a="bf16",
                dtype_b="bf16",
                dtype_c="bf16",
                dtype_acc="fp32",
            ),
            block_size=256,
        )
    )
    layout: WindowLayout | None = None
    ranks: int = 8
    chunks_per_owner: int = 4
    transport: str = "sdma"
    nodes: int = 1
    name: str = "rocke_ag_pipelined_gemm"

    def __post_init__(self) -> None:
        if self.m <= 0 or self.n <= 0 or self.k <= 0:
            raise ValueError(
                f"shape must be positive, got ({self.m}, {self.n}, {self.k})"
            )
        if self.ranks < 2 or not _is_pow2(self.ranks):
            raise ValueError(f"ranks must be a power of two >= 2, got {self.ranks}")
        if self.layout is None:
            object.__setattr__(
                self,
                "layout",
                make_window_layout(2 * self.m * self.k, ranks=self.ranks),
            )
        if self.transport not in SUPPORTED_TRANSPORTS:
            hint = (
                f" (planned for future support: {PLANNED_TRANSPORTS})"
                if self.transport in PLANNED_TRANSPORTS
                else ""
            )
            raise ValueError(
                f"unsupported transport {self.transport!r}; supported: {SUPPORTED_TRANSPORTS}{hint}"
            )
        if self.nodes != 1:
            raise ValueError(
                f"multi-node (nodes={self.nodes}) requires inter-node transport, not yet implemented"
            )
        if self.chunks_per_owner < 1 or not _is_pow2(self.chunks_per_owner):
            raise ValueError(
                f"chunks_per_owner must be a power of two >= 1, got {self.chunks_per_owner}"
            )
        tm, tn, tk = self.gemm.tile.tile_m, self.gemm.tile.tile_n, self.gemm.tile.tile_k
        if self.m % (self.ranks * tm) != 0 or self.n % tn != 0 or self.k % tk != 0:
            raise ValueError(
                f"shape ({self.m}, {self.n}, {self.k}) incompatible with tile ({tm}, {tn}, {tk}) and ranks={self.ranks}"
            )
        rows_per_owner = self.m // (self.ranks * tm)
        if rows_per_owner % self.chunks_per_owner != 0:
            raise ValueError(
                f"rows_per_owner={rows_per_owner} must be divisible by chunks_per_owner={self.chunks_per_owner}"
            )
        expected_a_bytes = 2 * self.m * self.k
        if self.layout.total_bytes != expected_a_bytes:
            raise ValueError(
                f"layout.total_bytes={self.layout.total_bytes} disagrees with A bytes {expected_a_bytes}"
            )

    @property
    def grid(self) -> tuple[int, int, int]:
        return (self.n // self.gemm.tile.tile_n, self.m // self.gemm.tile.tile_m, 1)


def _build_ag_push_rsig(
    layout: WindowLayout, *, chunks: int, name: str = "rocke_ag_push_rsig"
) -> KernelDef:
    chunk_bytes = layout.slice_bytes // chunks
    b = IRBuilder(name, capture_loc=False)
    b.kernel.attrs["workgroup_size"] = 64
    dc = b.param("dev_comm", I64)
    win = b.param("window", I64)
    r = b.param("rank", I32)
    c, c64 = b.const_i32, b.const_i64
    tid = b.thread_id_x()
    active = b.land(b.cmp_ult(tid, c(layout.ranks)), b.cmp_ne(tid, r))
    gp = b.comm_local_ptr(win, c64(layout.gen_gather_off), I32)
    ng = b.add(b.global_load_i32(gp, c(0), align=4), c(1))
    with b.scf_if(active):
        b.comm_quiet(dc, tid, c(0))
        base_off = b.add(
            c64(layout.output_off), b.mul(b.zext(r, I64), c64(layout.slice_bytes))
        )
        for ch in range(chunks):
            off = b.add(base_off, c64(ch * chunk_bytes))
            b.comm_put(
                dc, tid, win, off, win, off, c64(chunk_bytes), c(0), remote_signal=True
            )
    b.sync(fence="none")
    with b.scf_if(b.cmp_eq(tid, c(0))):
        b.global_store(gp, c(0), ng, align=4)
    b.ret()
    verify_or_raise(b.kernel)
    return b.kernel


def build_allgather_gemm(
    spec: AllGatherGemmSpec, *, arch: str = "gfx950"
) -> KernelModule:
    """Build the 2-kernel single-stream hardware-pipelined ``AllGather -> GEMM`` module."""
    arch = _check_sdma_arch(arch)
    plain_k = build_universal_gemm(spec.gemm, arch=arch)
    rows_per_owner = spec.m // (spec.ranks * spec.gemm.tile.tile_m)
    pipe_spec = replace(spec.gemm, name=spec.name)
    object.__setattr__(
        pipe_spec,
        "_comm_hook",
        AllGatherConsumerHook(
            ranks=spec.ranks,
            rows_per_owner=rows_per_owner,
            chunks_per_owner=spec.chunks_per_owner,
            gen_off=spec.layout.gen_gather_off,
        ),
    )
    pipe_k = build_universal_gemm(pipe_spec, arch=arch)
    verify_or_raise(pipe_k)
    push_k = _build_ag_push_rsig(spec.layout, chunks=spec.chunks_per_owner)
    seq_gather_k = build_transport(
        TransportSpec(mode="gather", layout=spec.layout), arch=arch
    )
    return KernelModule(
        primary=pipe_k,
        companions={
            "plain_gemm": plain_k,
            "ag_push": push_k,
            "seq_gather": seq_gather_k,
        },
    )


def select_allgather_gemm_spec(
    m: int,
    n: int,
    k: int,
    *,
    ranks: int = 8,
    chunks_per_owner: int | None = None,
    arch: str = "gfx950",
) -> AllGatherGemmSpec:
    """Auto-select a 2-kernel single-stream hardware-pipelined ``AllGather -> GEMM`` spec."""
    _check_sdma_arch(arch)
    target = ArchTarget.from_gfx(arch.split(":", 1)[0])
    native_mma = target.mma.select_largest_k(
        a_dtype="bf16", b_dtype="bf16", c_dtype="fp32", m=16, n=16
    )
    native_wtk = native_mma.k if native_mma is not None else 16

    if m >= ranks * 128 and n >= 128 and k >= 64 and (m // 128) * (n // 128) >= 256:
        tm, tn, swiz, pipe = 128, 128, True, "comp_v3"
        cand_tk = 4 * native_wtk
        if k % cand_tk == 0 and target.fits_lds(2 * (tm + tn) * cand_tk * 2):
            tk = cand_tk
        else:
            tk = 64
    else:
        tm, tn, swiz, pipe = 64, 64, False, "compv4"
        tk = max(32, native_wtk) if k % max(32, native_wtk) == 0 else 32
    mma_op = target.mma.select_largest_k(
        a_dtype="bf16", b_dtype="bf16", c_dtype="fp32", m=16, n=16, k_max=tk
    )
    wtk = mma_op.k if mma_op is not None else 16

    rows_per_owner = m // (ranks * tm)
    if chunks_per_owner is None:
        chunks = (
            4
            if rows_per_owner >= 4 and rows_per_owner % 4 == 0
            else (2 if rows_per_owner >= 2 and rows_per_owner % 2 == 0 else 1)
        )
    else:
        chunks = chunks_per_owner
    layout = make_window_layout(2 * m * k, ranks=ranks)
    gemm_spec = UniversalGemmSpec(
        name="rocke_ag_plain_gemm",
        tile=TileSpec(tm, tn, tk, 2, 2, 1, 16, 16, wtk),
        trait=TraitSpec(
            pipeline=pipe,
            scheduler="intrawave",
            epilogue="direct",
            pad_m=False,
            pad_n=False,
            pad_k=False,
            lds_swizzle=swiz,
        ),
        data=DataSpec("bf16", "bf16", "bf16", "fp32"),
        block_size=256,
    )
    return AllGatherGemmSpec(
        m=m,
        n=n,
        k=k,
        gemm=gemm_spec,
        layout=layout,
        ranks=ranks,
        chunks_per_owner=chunks,
    )
