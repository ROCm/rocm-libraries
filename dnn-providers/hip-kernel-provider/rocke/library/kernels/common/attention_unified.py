# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Native CK DSL entry points for AITER unified attention.

This module intentionally separates *feature selection* from *kernel emission*.
The selector mirrors AITER's Triton wrapper exactly; kernel emission is gated
until every required primitive and correctness/perf path is present.
"""

from __future__ import annotations

import sys
from collections import OrderedDict
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from threading import Lock, RLock
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

# numpy is imported only by the launch functions that need it, together with the
# numpy-backed array runtime (rocke.numeric.storage, rocke.runtime.device_array):
# dispatch and the provider build's table generators import this module with a
# Python that has no numpy.
from rocke.core.arch import validate_arch
from rocke.core.ir import (
    BF16,
    F16,
    F32,
    FP8E4M3,
    I32,
    IRBuilder,
    KernelDef,
    PtrType,
    Type,
    Value,
)
from rocke.helpers.attention import (
    BINARY_SEARCH_FALLBACK_ITERS,
    Attention2DConfig,
    Attention3DConfig,
    PagedKvDescriptor,
    apply_softcap_log2,
    binary_search_seq_idx_iters,
    select_2d_config,
    select_3d_config,
    use_2d_kernel,
)
from rocke.helpers.attention_arch_caps import attn_arch_caps
from rocke.helpers.compile import compile_kernel
from rocke.helpers.magic_division import calculate_magic_numbers, do_magic_division
from rocke.helpers.spec import require_annotated_bool_fields
from rocke.helpers.transforms import (
    TensorDescriptor,
)
from rocke.runtime.launcher import (
    KernelLauncher,
    LaunchConfig,
    LaunchSummary,
    PipelineLauncher,
    WorkspacePool,
    WorkspaceSpec,
    _resolved_fence,
    no_fence,
    release_retained_for_stream,
    retain_for_stream,
    wait_stream_and_release,
)
from rocke.runtime.torch_interop import is_torch_tensor

from kernels.common.attention_dense_kv_split import max_segments_for_extent

from ._attention_additive_bias import (
    ADDITIVE_BIAS_INDEX_LIMIT,
    append_additive_bias_signature,
    check_additive_bias_reach,
    check_additive_bias_tensor,
)
from ._launch_aliasing import refuse_output_aliasing
from ._lse_store import validate_unified_lse
from .attention_mask_type import is_unified_band_below_i32_far

__all__ = [
    "UNIFIED_BLOCK_SIZES",
    "UNIFIED_DTYPES",
    "UNIFIED_HEAD_SIZES",
    "Attention3DExecution",
    "UnifiedAttention2DSpec",
    "UnifiedAttention3DSpec",
    "UnifiedAttentionProblem",
    "UnifiedAttentionReduceSpec",
    "attention_3d_workspace_nbytes",
    "build_unified_attention_2d",
    "build_unified_attention_3d",
    "build_unified_attention_reduce",
    "builder_supports_i64_kv_addr",
    "clear_attention_3d_graph_cache",
    "gfx942_3d_kv_needs_i64_addr",
    "gfx942_4warp_launch_grid",
    "gfx942_gqa_fold_eligible",
    "kv_addr_width_for_builder",
    "kv_cache_needs_i64_addr",
    "prepare_unified_attention_torch",
    "run_unified_attention_torch",
    "runtime_kernarg_values",
    "select_auto_path",
    "supports_native_unified_attention",
    "supports_native_unified_attention_3d_tiled",
    "supports_native_unified_attention_tiled",
    "tiled_2d_signature",
    "tiled_3d_signatures",
]

# Alias the promoted log2-domain softcap helper under the local name used by
# the scalar reference kernels (matches the gfx950 tiled modules' convention).
_apply_softcap = apply_softcap_log2

# NOTE: this dispatcher lives in ``instances/common/`` (arch-neutral) but the
# optimized tiled kernels it dispatches to are arch-specific. To keep
# ``common/`` from importing an arch package at module top -- so that
# ``import rocke.instances`` does not pull in the gfx950 (MFMA) implementation
# regardless of the running device, and so the future gfx1151 (WMMA) tiled impl
# can be added the same way -- the gfx950 tiled specs/builders/gates are
# imported *lazily* inside the dispatch functions that actually use them
# (``supports_native_unified_attention_tiled``,
# ``supports_native_unified_attention_3d_tiled``, ``_tiled_spec_from_problem``,
# ``_tiled_3d_spec_from_problem``, ``_get_2d_launcher``, ``_get_3d_pipeline``).
# Return-type annotations that name the tiled spec classes are strings at
# runtime (``from __future__ import annotations`` above), so they need no
# import. The arch is resolved via ``_resolve_attention_arch`` at dispatch
# time, which is the natural seam for routing to a gfx1151 WMMA tiled impl once
# the unify phase lands it.


@dataclass(frozen=True)
class UnifiedAttentionProblem:
    total_q: int
    num_seqs: int
    num_query_heads: int
    num_kv_heads: int
    head_size: int
    block_size: int
    max_seqlen_q: int
    max_seqlen_k: int
    dtype: str
    q_dtype: Optional[str] = None
    sliding_window: int = 0
    softcap: float = 0.0
    use_sinks: bool = False
    use_alibi: bool = False
    use_qq_bias: bool = False
    use_additive_bias: bool = False  # gfx950 only; RDNA uses the WMMA kernels' bias
    use_fp8: bool = False
    fp8_fnuz: bool = False
    num_cus: int = 120
    # Direct device-subscription target override (concurrent workgroups / CTAs).
    # 0 => auto: derive as ``num_cus * 4``. When > 0, this takes precedence over
    # ``num_cus`` for 2D<->3D routing (``select_path``) and 3D segmentation
    # (``select_3d``), so tuners/benchmarks can pin the target without knowing
    # the device CU count. Honoured on the Python dispatch path; like ``num_cus``,
    # the C++ C-ABI engine (attention_unified_entry.cpp) does not yet read it, so
    # a companion change is needed for it to take effect in production.
    target_ctas: int = 0
    # AMDGPU occupancy hint ("amdgpu-waves-per-eu"). The 2D-tiled and
    # 3D-tiled specs both honour this knob; the scalar paths ignore it
    # because they already fit at 1 wave per workgroup. ``None`` keeps
    # the LLVM backend's heuristic choice.
    waves_per_eu: Optional[int] = None
    # Compile backend for the tiled 2D path:
    #   - ``None`` (default): auto-pick. Uses the LLVM-direct
    #     pipeline (``compile_kernel``) except for large prefill
    #     (``max_seqlen_q > 512 or num_seqs * max_seqlen_q > 1024``),
    #     where ``hipcc --genco`` is measurably faster (on
    #     ``b4_q1000_kv1000``) thanks to clang's heavier scheduling.
    #   - ``"llvm"``: always use the LLVM-direct path (the faster compile).
    #   - ``"hipcc"``: always lower to HIP C++ and compile via hipcc
    #     (a noticeably longer compile, but faster on long-running kernels).
    # See ``probe_hip_lowering.py`` for the per-shape comparison.
    compile_backend: Optional[str] = None
    # Number of physical blocks in the paged KV cache (``k.shape[0]``). Used
    # only to decide whether the i32 buffer voffset can address the whole
    # cache; 0 means "unknown" (assume small / fast i32 path). The
    # dispatcher fills this from the K tensor when available.
    num_kv_blocks: int = 0
    # Attention band, in the cuDNN / hipDNN vocabulary. A key ``k`` is visible to
    # query ``p`` of a sequence iff ``k < kv_len`` and, with ``d = p + context_len``
    # (the diagonal position):
    #   * ``d - k < sliding_window``  (left bound; 0 = unbounded), and
    #   * ``k <= d + right_bound``    (right bound; 0 = causal, -1 = unbounded).
    # ``causal_top_left`` picks the diagonal alignment: False = bottom-right
    # (``context_len = kv_len - q_len``, the paged diagonal the kernels have always
    # implemented, hence the default), True = top-left (``context_len = 0``); at
    # ``q_len == kv_len`` they coincide. The defaults are the existing causal body.
    # Anything else (top-left, a right bound other than 0) is implemented on gfx950
    # (tiled 2D/3D) and in the scalar kernels; other arches reject it.
    causal_top_left: bool = False
    right_bound: int = 0
    # Optional FP32 natural-log softmax normalizer, [total_q, num_query_heads, 1].
    # Implemented by the gfx942/gfx950 split-KV (3D) reduce and tiled 2D
    # kernels (not the gfx942 4-warp GQA builder); every other path declines it
    # (see _reject_lse).
    emit_lse: bool = False

    def __post_init__(self):
        # Every flag changes the kernel or its ABI (``use_additive_bias`` appends
        # four params), so a truthy non-bool such as "false" must not silently
        # select a different valid kernel.
        require_annotated_bool_fields(self)
        if self.right_bound < -1:
            raise ValueError(
                f"right_bound must be >= -1 (-1 = unbounded), got {self.right_bound}"
            )
        # Both band bounds stay below I32_FAR so every i32 band term fits: the
        # right side's d + right_bound (_scalar_band_ok, and the tiled builders'
        # causal_lim + RIGHT and const_i32(bm1_div_nqk + 1 + RIGHT)) and the left
        # side's window literal and d - sliding_window. Relies on per-sequence KV
        # lengths < I32_FAR, which nothing checks at runtime.
        ok, why = is_unified_band_below_i32_far(
            sliding_window=self.sliding_window, right_bound=self.right_bound
        )
        if not ok:
            raise ValueError(why)

    @property
    def causal(self) -> bool:
        return self.right_bound == 0

    @property
    def default_mask(self) -> bool:
        """The bottom-right causal body every kernel family implements."""
        return not self.causal_top_left and self.right_bound == 0

    @property
    def num_queries_per_kv(self) -> int:
        if self.num_query_heads % self.num_kv_heads:
            raise ValueError("num_query_heads must be divisible by num_kv_heads")
        return self.num_query_heads // self.num_kv_heads

    @property
    def all_decode(self) -> bool:
        return self.max_seqlen_q == 1

    @property
    def total_num_q_blocks_upper_bound(self) -> int:
        block_m = (
            16
            if self.num_queries_per_kv <= 16
            else _next_power_of_2(self.num_queries_per_kv)
        )
        block_q = block_m // self.num_queries_per_kv
        return self.total_q // block_q + self.num_seqs

    @property
    def _effective_target_ctas(self) -> int:
        """Device-subscription target: the number of concurrent workgroups that
        "fills" the device. Single source of truth for 2D<->3D routing
        (``select_path``) and the 3D segment count (``select_3d``). Uses the
        explicit ``target_ctas`` override when set (> 0); otherwise derives it
        as ``num_cus * 4`` (4 CTAs/CU)."""
        return self.target_ctas if self.target_ctas > 0 else self.num_cus * 4

    def select_path(self, arch: str | None = None) -> str:
        """2D or 3D route. ``arch`` adds per-arch decode routing on top of the
        shared selector (``_decode_prefers_3d``); None keeps the shared
        selector alone."""
        if arch is not None and _decode_prefers_3d(self, arch):
            return "3d"
        target = self._effective_target_ctas
        num_2d = self.total_num_q_blocks_upper_bound * self.num_kv_heads
        return (
            "2d"
            if use_2d_kernel(
                head_size=self.head_size,
                sliding_window=self.sliding_window,
                all_decode=self.all_decode,
                max_seqlen_q=self.max_seqlen_q,
                max_seqlen_k=self.max_seqlen_k,
                target_num_prgms=target,
                num_2d_prgms=num_2d,
            )
            else "3d"
        )

    def select_2d(self) -> Attention2DConfig:
        num_2d = self.total_num_q_blocks_upper_bound * self.num_kv_heads
        return select_2d_config(
            block_size=self.block_size,
            head_size=self.head_size,
            sliding_window=self.sliding_window,
            all_decode=self.all_decode,
            max_seqlen_q=self.max_seqlen_q,
            max_seqlen_k=self.max_seqlen_k,
            num_queries_per_kv=self.num_queries_per_kv,
            num_2d_prgms=num_2d,
        )

    def select_3d(self) -> Tuple[Attention3DConfig, Attention3DConfig]:
        target = self._effective_target_ctas
        num_2d = self.total_num_q_blocks_upper_bound * self.num_kv_heads
        return select_3d_config(
            head_size=self.head_size,
            block_size=self.block_size,
            element_size=2 if self.dtype in ("fp16", "bf16") else 1,
            max_seqlen_k=self.max_seqlen_k,
            target_num_prgms=target,
            num_2d_prgms=num_2d,
        )


def _next_power_of_2(x: int) -> int:
    return 1 if x <= 1 else 1 << (int(x) - 1).bit_length()


def _magic_div(b: IRBuilder, dividend: Value, divisor: int) -> Value:
    """``dividend // divisor`` via CK Tile's magic mul-hi division.

    ``divisor`` is a loop-invariant compile-time constant so
    ``(multiplier, shift)`` fold to immediates and the runtime cost is one
    ``v_mul_hi_u32`` + add + shift instead of the AMDGPU integer divider's
    ~20-cycle Newton-Raphson sequence. ``dividend`` is a non-negative i32
    (a grid axis or a KV position), well inside the documented 31-bit
    unsigned range of the magic sequence -- so the unsigned magic quotient
    equals the signed ``b.div`` it replaces. This is the device lowering of
    ``merge_v2_magic_division`` (``magic_division.do_magic_division``).
    """
    mult, shift = calculate_magic_numbers(divisor)
    return do_magic_division(b, dividend, mult, shift)


def _magic_div_mod(b: IRBuilder, dividend: Value, divisor: int) -> Tuple[Value, Value]:
    """Split ``dividend`` into ``(dividend // divisor, dividend % divisor)``.

    The quotient is the magic-division mul-hi sequence (:func:`_magic_div`);
    the remainder is reconstructed as ``dividend - quotient * divisor`` --
    exactly how CK Tile's ``merge_v2_magic_division`` recovers the low
    coordinate, dropping the hardware ``mod`` (a second integer divide).
    """
    quotient = _magic_div(b, dividend, divisor)
    remainder = b.sub(dividend, b.mul(quotient, b.const_i32(divisor)))
    return quotient, remainder


_RESOLVED_ATTENTION_ARCH: Optional[str] = None


def _resolve_attention_arch() -> str:
    """Pick the LAUNCH target for the tiled attention kernels.

    Launch only. Every *selection* decision in this module now takes ``arch``
    as an argument, so a selector that calls this is reading the wrong arch by
    construction -- the whole point is that a choice made for one arch must be
    reproducible off-box. The remaining callers all compile-then-run on the
    local device, where the target genuinely must match the running GPU.

    Query the runtime; fall back to gfx950 when the device arch is unavailable
    (CPU-only static tests, cross-compile harnesses). The fallback is a
    default, not a capability statement: ``_tiled_2d_impl`` routes gfx942 and
    gfx1250 as well.

    **Memoized process-wide.** The device arch never changes within a process,
    yet the launch hot path resolves it ~20x per call (every selector that
    feeds ``_tiled_cache_key`` consults it). Re-importing + re-calling
    ``get_device_arch`` that many times is pure host overhead that dominates
    tiny-shape latency, so the result is cached after the first resolution.
    Tests that monkeypatch this function replace it wholesale, so the cache
    does not interfere with them.
    """
    global _RESOLVED_ATTENTION_ARCH
    if _RESOLVED_ATTENTION_ARCH is not None:
        return _RESOLVED_ATTENTION_ARCH
    try:
        from rocke.runtime.hip_module import get_device_arch

        arch = get_device_arch()
    except Exception:
        arch = None
    _RESOLVED_ATTENTION_ARCH = arch or "gfx950"
    return _RESOLVED_ATTENTION_ARCH


def _canonical_arch_for_selection(arch: Optional[str]) -> str:
    """Return a canonical arch for selection-path comparisons.

    Strips feature suffixes (``"gfx942:sramecc+"``) and normalizes case
    (``"GFX950"``), mirroring :func:`~dispatch.attention.common.canonical_arch`
    at the ``AttentionRequest`` boundary but without a ``dispatch`` import (which
    would invert the ``kernels → dispatch`` dependency direction).

    When ``arch`` is ``None`` or empty the running device is queried via
    :func:`_resolve_attention_arch` — correct on the **launch path** where the
    compiled kernel must match the local device. Callers on the **selection path**
    must always supply an explicit arch.
    """
    if not arch:
        return _resolve_attention_arch()
    from rocke.core.arch import base_arch_from_target_id

    return base_arch_from_target_id(arch.strip().lower())


def _tiled_2d_impl(arch: str):
    """Lazily import the arch-specific tiled-2D spec / builder / gate.

    Returns ``(UnifiedAttention2DTiledSpec, build_unified_attention_2d_tiled,
    supports_tiled_2d)``. The import is performed here, inside the dispatch
    seam, so the arch-neutral ``instances/common`` package never imports an
    arch implementation at module top. This is the single place that routes the
    tiled-2D backend on ``arch``:

    * ``gfx1250`` (gfx1250) -> the wave32 WMMA ``16x16x32`` variant
      (``instances/gfx1250``).
    * ``gfx942`` (CDNA3) -> the narrow ``16x16x16`` strided-V variant
      (``instances/gfx942``).
    * everything else (default ``gfx950`` / CDNA4) -> the wide-K transpose-read
      variant (``instances/gfx950``).

    Routing gfx942 to its own variant is what keeps a gfx942 request off the
    gfx950 builder after ``attention_arch.validate_tiled_attention_arch`` was
    relaxed to admit gfx942 -- otherwise the gfx950 builder would emit
    gfx950-only ISA on gfx942 and crash comgr.

    ``arch`` must be a canonical base name (no ``:`` features, lowercase). A
    decorated ID (``"gfx942:sramecc+"``) will miss every branch and silently fall
    through to gfx950. Call ``_canonical_arch_for_selection`` first.
    """
    assert ":" not in arch, (
        f"_tiled_2d_impl received a decorated target ID {arch!r}; "
        "canonicalize via _canonical_arch_for_selection first"
    )
    if arch == "gfx1250":
        from ..gfx1250.attention_tiled_2d import (
            UnifiedAttention2DTiledSpec,
            build_unified_attention_2d_tiled,
            supports_tiled_2d,
        )

        return (
            UnifiedAttention2DTiledSpec,
            build_unified_attention_2d_tiled,
            supports_tiled_2d,
        )

    if arch == "gfx942":
        from ..gfx942.attention_tiled_2d import (
            UnifiedAttention2DTiledSpec,
            build_unified_attention_2d_tiled,
            supports_tiled_2d,
        )

        return (
            UnifiedAttention2DTiledSpec,
            build_unified_attention_2d_tiled,
            supports_tiled_2d,
        )

    from ..gfx950.attention_tiled_2d import (
        UnifiedAttention2DTiledSpec,
        build_unified_attention_2d_tiled,
        supports_tiled_2d,
    )

    return (
        UnifiedAttention2DTiledSpec,
        build_unified_attention_2d_tiled,
        supports_tiled_2d,
    )


def _tiled_3d_impl(arch: str):
    """Lazily import the arch-specific tiled-3D split-KV spec / builders / gate.

    Returns ``(UnifiedAttention3DTiledSpec, UnifiedAttentionReduceTiledSpec,
    build_unified_attention_3d_tiled, build_unified_attention_reduce_tiled,
    supports_tiled_3d)``. See :func:`_tiled_2d_impl` for why this import is
    lazy and arch-keyed, and for the canonicality requirement on ``arch``.
    """
    assert ":" not in arch, (
        f"_tiled_3d_impl received a decorated target ID {arch!r}; "
        "canonicalize via _canonical_arch_for_selection first"
    )
    if arch == "gfx1250":
        from ..gfx1250.attention_tiled_3d import (
            UnifiedAttention3DTiledSpec,
            UnifiedAttentionReduceTiledSpec,
            build_unified_attention_3d_tiled,
            build_unified_attention_reduce_tiled,
            supports_tiled_3d,
        )

        return (
            UnifiedAttention3DTiledSpec,
            UnifiedAttentionReduceTiledSpec,
            build_unified_attention_3d_tiled,
            build_unified_attention_reduce_tiled,
            supports_tiled_3d,
        )

    if arch == "gfx942":
        from ..gfx942.attention_tiled_3d import (
            UnifiedAttention3DTiledSpec,
            UnifiedAttentionReduceTiledSpec,
            build_unified_attention_3d_tiled,
            build_unified_attention_reduce_tiled,
            supports_tiled_3d,
        )

        return (
            UnifiedAttention3DTiledSpec,
            UnifiedAttentionReduceTiledSpec,
            build_unified_attention_3d_tiled,
            build_unified_attention_reduce_tiled,
            supports_tiled_3d,
        )

    from ..gfx950.attention_tiled_3d import (
        UnifiedAttention3DTiledSpec,
        UnifiedAttentionReduceTiledSpec,
        build_unified_attention_3d_tiled,
        build_unified_attention_reduce_tiled,
        supports_tiled_3d,
    )

    return (
        UnifiedAttention3DTiledSpec,
        UnifiedAttentionReduceTiledSpec,
        build_unified_attention_3d_tiled,
        build_unified_attention_reduce_tiled,
        supports_tiled_3d,
    )


# --- Declared coverage of the unified backend -------------------------------
#
# The shape and dtype coverage below is DATA rather than literals inside the
# predicate, because the dispatcher has to state the same coverage as a
# ``Capability`` and must not restate it from memory. A capability that
# disagrees with this predicate fails in one direction silently: the prefilter
# rejects a problem the kernel would in fact have run, so new coverage added
# here would simply never become reachable. Exporting the sets makes that
# impossible by construction.
UNIFIED_HEAD_SIZES: Tuple[int, ...] = (64, 128, 192, 256)
"""Head sizes the scalar 2D backend covers.

The kernel loops over head_size with ``b.unroll(p.head_size)``, so any head
size that divides cleanly through the online-softmax accumulator works; this
tuple is the set that has actually been exercised.
"""

UNIFIED_BLOCK_SIZES: Tuple[int, ...] = (16, 32, 64)
"""Paged-KV block sizes, used only as the modulus in PagedKvDescriptor."""

UNIFIED_DTYPES: Tuple[str, ...] = ("fp16", "bf16")


def _reject_fp8_format_arch_mismatch(
    problem: UnifiedAttentionProblem, arch: str
) -> Optional[Tuple[bool, str]]:
    if not problem.use_fp8:
        return None
    from .fmha_fwd_fp8 import _FNUZ_FP8_TARGET_FAMILIES, arch_fp8_target_family

    # ValueError as well as KeyError: arch_fp8_target_family raises it for a
    # blank arch, and this is a (bool, str) API, so an escaping exception would
    # be a contract break rather than a refusal.
    try:
        target_family = arch_fp8_target_family(arch)
    except (KeyError, ValueError) as e:
        return False, str(e)
    arch_is_fnuz = target_family in _FNUZ_FP8_TARGET_FAMILIES
    if problem.fp8_fnuz != arch_is_fnuz:
        native = "e4m3fnuz/e5m2fnuz" if arch_is_fnuz else "OCP e4m3fn/e5m2"
        declared = "fnuz" if problem.fp8_fnuz else "OCP"
        # The (target_family=...) fragment is load-bearing: the C++ twin at
        # platform/cpp/instances/common/attention_unified_gates.cpp formats it,
        # and test_attention_routing_cpp_parity compares the reasons exactly.
        return False, (
            f"fp8 K/V on {arch} (target_family={target_family!r}) "
            f"decodes as {native}, but the problem declares {declared}-quantised "
            f"K/V (fp8_fnuz={problem.fp8_fnuz}); the mismatch would silently "
            f"mis-decode K/V. Quantise K/V to the arch-native format and set "
            f"fp8_fnuz to match, or run on an arch whose native fp8 format "
            f"matches the data."
        )
    return None


def _mask_label(problem: UnifiedAttentionProblem) -> str:
    align = "top-left" if problem.causal_top_left else "bottom-right"
    right = {-1: "unbounded", 0: "causal"}.get(
        problem.right_bound, f"right_bound={problem.right_bound}"
    )
    return f"{align}/{right}"


def _reject_mask_semantics(
    problem: UnifiedAttentionProblem,
) -> Optional[Tuple[bool, str]]:
    """Mask combinations no unified kernel defines, on any arch.

    The ALiBi / QQ-bias offsets are defined on the causal diagonal (``key - context_len``
    with the future masked); with a right bound other than 0 there is no standard
    meaning for them, so reject instead of guessing.
    """
    if problem.right_bound != 0 and (problem.use_alibi or problem.use_qq_bias):
        return False, "ALiBi / QQ-bias are only defined for causal masks"
    return None


def _reject_mask_on_arch(
    problem: UnifiedAttentionProblem, arch: str
) -> Optional[Tuple[bool, str]]:
    """Only gfx950's tiled kernels implement non-default masks (see the fields)."""
    if not problem.default_mask and arch != "gfx950":
        return False, (
            f"{arch} tiled attention does not implement {_mask_label(problem)} masks"
        )
    return None


_LSE_ARCHES = ("gfx942", "gfx950")
_LSE_PATHS = {"3d": "split-KV", "tiled 2D": "tiled 2D"}


def _reject_lse(
    problem: UnifiedAttentionProblem, arch: str, path: str
) -> Optional[Tuple[bool, str]]:
    """The LSE output exists in the gfx942/gfx950 split-KV reduce and tiled 2D
    kernels only.

    ``path`` is ``"3d"`` (split-KV) or ``"tiled 2D"``; any other label names a
    path that writes no LSE and is refused."""
    if not problem.emit_lse:
        return None
    label = _LSE_PATHS.get(path)
    if label is None:
        return False, f"LSE output is not implemented on the {path} attention path"
    if arch not in _LSE_ARCHES:
        return False, f"LSE output is not implemented on {arch} {label} attention"
    if problem.use_sinks:
        return False, (
            "LSE output with attention sinks is not implemented on unified "
            "attention (keyless rows would drop the sink)"
        )
    return None


_GFX942_4WARP_LSE_REFUSAL = (
    "LSE output is not implemented on the gfx942 4-warp GQA builder (finite "
    "-1e30 max sentinel, no l == 0 guard, fixed 17-argument ABI)"
)


def _scalar_additive_bias_refusal(kind: str) -> str:
    """Why the scalar ``kind`` ("2D" or "3D") kernel refuses an additive-bias
    problem: it has no bias score site, so it would drop the bias silently."""
    return f"scalar {kind} kernel: additive bias runs on the gfx950 tiled kernels only"


def supports_native_unified_attention(
    problem: UnifiedAttentionProblem,
    arch: str,
) -> Tuple[bool, str]:
    """Return whether CK DSL can run this problem without fallback today.

    ``arch`` may be a decorated target ID — canonicalized internally.

    This is deliberately strict. It prevents a partially implemented backend
    from being selected in `auto` mode and gives test code a single place to
    check coverage.

    Scalar 2D backend coverage (this returns True for these):
    - head_size in {64, 128, 256} (the scalar kernel loops over head_size with
      ``b.unroll(p.head_size)``, so any HD that divides cleanly through the
      online-softmax accumulator works)
    - block_size in {16, 32, 64} (used only as the modulus in PagedKvDescriptor
      address arithmetic)
    - dtype in {fp16, bf16}
    - has_sinks: yes
    - sliding_window: yes
    - softcap: yes
    """
    arch = _canonical_arch_for_selection(arch)
    # The scalar kernel writes no LSE; refusing here keeps the auto tail from
    # ever launching it for an LSE request.
    rejected = _reject_lse(problem, arch, "scalar 2D")
    if rejected is not None:
        return rejected
    if problem.head_size not in UNIFIED_HEAD_SIZES:
        return False, f"unsupported head_size {problem.head_size}"
    if problem.block_size not in UNIFIED_BLOCK_SIZES:
        return False, f"unsupported block_size {problem.block_size}"
    if problem.dtype not in UNIFIED_DTYPES:
        return False, f"unsupported dtype {problem.dtype}"
    if problem.use_fp8:
        rejected = _reject_fp8_format_arch_mismatch(problem, arch)
        if rejected is not None:
            return rejected
        if problem.q_dtype is not None and problem.q_dtype not in ("fp16", "bf16"):
            return False, f"scalar 2D kernel: unsupported q_dtype {problem.q_dtype!r}"
    elif problem.q_dtype is not None:
        return False, "scalar 2D q_dtype override requires use_fp8=True"
    if problem.use_alibi:
        return False, "ALiBi slopes are not enabled in CK DSL attention yet"
    if problem.use_qq_bias:
        return False, "QQ bias is not enabled in CK DSL attention yet"
    if problem.use_additive_bias:
        return False, _scalar_additive_bias_refusal("2D")
    rejected = _reject_mask_semantics(problem)
    if rejected is not None:
        return rejected
    return True, "supported by scalar CK DSL 2D attention backend"


def supports_native_unified_attention_tiled(
    problem: UnifiedAttentionProblem,
    arch: str,
) -> Tuple[bool, str]:
    """Return whether the optimized tiled MFMA path can run this problem.

    ``arch`` may be a decorated target ID (``"gfx942:sramecc+"``) — it is
    canonicalized internally before routing.
    """
    arch = _canonical_arch_for_selection(arch)
    rejected = (
        _reject_lse(problem, arch, "tiled 2D")
        or _reject_mask_semantics(problem)
        or _reject_mask_on_arch(problem, arch)
    )
    if rejected is not None:
        return rejected
    rejected = _reject_fp8_format_arch_mismatch(problem, arch)
    if rejected is not None:
        return rejected
    if arch == "gfx1250" and problem.softcap > 0:
        return False, "gfx1250 tiled 2D does not support softcap yet"
    if problem.use_additive_bias and arch != "gfx950":
        return False, "additive bias is only implemented on gfx950"
    _, _, supports_tiled_2d = _tiled_2d_impl(arch)
    gfx942_bf16_wide = _enable_gfx942_bf16_flash(problem, arch)
    if gfx942_bf16_wide:
        # bf16 wide-K (32x32x8) transposed flash path mirrors the build spec
        # in _tiled_spec_from_problem (T=64, mw=32, transposed-x8 bf16; D64 nw=4
        # double-K, D128 nw=2 single-K).
        nw, single_k = _gfx942_bf16_wide_geometry(problem, arch)
        use_cfvst = _gfx942_bf16_wide_use_cfvst(problem)
        return supports_tiled_2d(
            head_size=problem.head_size,
            block_size=problem.block_size,
            dtype=problem.dtype,
            num_queries_per_kv=problem.num_queries_per_kv,
            use_alibi=problem.use_alibi,
            use_qq_bias=problem.use_qq_bias,
            use_fp8=problem.use_fp8,
            q_dtype=problem.q_dtype,
            num_warps=nw,
            block_m_per_warp=32,
            kv_storage_dtype=_kv_storage_dtype(problem),
            tile_size=_gfx942_bf16_wide_tile_size(problem, arch),
            arch=arch,
            use_mfma_32x32x8=True,
            use_transposed_qk_32x32=True,
            use_k_single_buffer=single_k,
            use_conflict_free_v_store=use_cfvst,
            # This branch reaches gfx942's gate too, so it needs the same ring
            # parameters as the general path below, or the estimate here sizes a
            # different kernel than _tiled_spec_from_problem builds. Reachable
            # by definition: _enable_gfx942_bf16_flash implies gfx942.
            ring_depth=_select_gfx942_flash_ring_depth(problem, arch),
            k_slice_hd=_select_gfx942_flash_k_slice_hd(problem),
        )
    gfx942_flash = _enable_gfx942_fp16_flash(problem, arch)
    num_warps = (
        _select_gfx942_flash_num_warps(problem, arch)
        if gfx942_flash
        else _select_2d_num_warps(problem, arch)
    )
    return supports_tiled_2d(
        head_size=problem.head_size,
        block_size=problem.block_size,
        dtype=problem.dtype,
        num_queries_per_kv=problem.num_queries_per_kv,
        use_alibi=problem.use_alibi,
        use_qq_bias=problem.use_qq_bias,
        use_fp8=problem.use_fp8,
        q_dtype=problem.q_dtype,
        num_warps=num_warps,
        block_m_per_warp=_select_2d_block_m_per_warp(problem, arch),
        kv_storage_dtype=_kv_storage_dtype(problem),
        tile_size=_select_2d_tile_size(problem, arch),
        arch=arch,
        use_mfma_32x32x8=gfx942_flash,
        use_transposed_qk_32x32=gfx942_flash,
        use_k_single_buffer=gfx942_flash and _gfx942_flash_use_single_buffer(problem),
        use_conflict_free_v_store=gfx942_flash and _gfx942_flash_use_cfvst(problem),
        use_k_sliced_ring=_enable_gfx942_flash_k_sliced_ring(problem, arch),
        use_d256_fast=_gfx942_4warp_fast(problem, arch),
        # The LDS-budget gate sizes the ring's K staging from these, so they have
        # to be the same values _tiled_spec_from_problem will put on the spec or
        # the admission check measures a kernel we never build.
        #
        # Passed only for gfx942: they are sliced-K ring parameters with no meaning
        # on the other arch gates, whose supports_tiled_2d does not declare them.
        # Gating the call site keeps four other arches free of accept-and-ignore
        # parameters, and avoids the failure mode where this shared caller passes a
        # kwarg that only one arch accepts -- the failure mode #10126 fixed for
        # use_d256_fast. Omitting them leaves the gate on its defaults, which
        # over-count and therefore only ever over-reject -- never admit an
        # unbuildable combo.
        **(
            {
                "ring_depth": _select_gfx942_flash_ring_depth(problem, arch),
                "k_slice_hd": _select_gfx942_flash_k_slice_hd(problem),
            }
            if arch == "gfx942"
            else {}
        ),
    )


def supports_native_unified_attention_3d_tiled(
    problem: UnifiedAttentionProblem,
    arch: str,
) -> Tuple[bool, str]:
    """Return whether the optimized tiled MFMA 3D split-KV path can run this.

    ``arch`` may be a decorated target ID — canonicalized internally.
    """
    arch = _canonical_arch_for_selection(arch)
    rejected = (
        _reject_lse(problem, arch, "3d")
        or _reject_mask_semantics(problem)
        or _reject_mask_on_arch(problem, arch)
    )
    if rejected is not None:
        return rejected
    rejected = _reject_fp8_format_arch_mismatch(problem, arch)
    if rejected is not None:
        return rejected
    if problem.use_additive_bias and arch != "gfx950":
        return False, "additive bias is only implemented on gfx950"
    # Rejected here rather than by the spec, so auto dispatch falls back to 2D.
    if arch == "gfx942" and _enable_i64_kv_addr_3d(problem, arch):
        return False, (
            "gfx942 tiled 3D does not support i64 KV addressing "
            "(paged KV cache past what its K/V loader reads) yet"
        )
    *_, supports_tiled_3d = _tiled_3d_impl(arch)
    return supports_tiled_3d(
        head_size=problem.head_size,
        block_size=problem.block_size,
        dtype=problem.dtype,
        num_queries_per_kv=problem.num_queries_per_kv,
        use_alibi=problem.use_alibi,
        use_qq_bias=problem.use_qq_bias,
        use_fp8=problem.use_fp8,
        q_dtype=problem.q_dtype,
        kv_storage_dtype=_kv_storage_dtype(problem),
        arch=arch,
    )


_ATTN_CACHE: Dict[Tuple, bytes] = {}
_ATTN_TILED_CACHE: Dict[Tuple, bytes] = {}
_ATTN_3D_TILED_CACHE: Dict[Tuple, Tuple[bytes, str, bytes, str]] = {}


def _mask_key(problem: UnifiedAttentionProblem) -> Tuple:
    """Cache-key suffix; empty for the default bottom-right mask so every
    pre-existing key is unchanged."""
    key: Tuple = ()
    if problem.causal_top_left:
        key += ("top-left",)
    if problem.right_bound != 0:
        key += ("right_bound", problem.right_bound)
    return key


def _cache_key(problem: UnifiedAttentionProblem, arch: str) -> Tuple:
    """Scalar-fallback launcher-cache key.

    ``arch`` sits at index 1 like every other key family in this module, so
    ``_assert_cache_key_arch`` can check key-vs-compile agreement uniformly and
    two arches can never alias to one cached kernel.

    Like the tiled keys, it holds only fields the scalar 2D build reads. The
    dynamic shape (``total_q``, ``num_seqs``, ``max_seqlen_q``, ``max_seqlen_k``)
    reaches the kernel as kernargs or the launch grid, never as IR, so one binary
    serves every batch. ``test_attention_scalar_cache_key.py`` enforces this.
    """
    return (
        "scalar",
        arch,
        problem.num_query_heads,
        problem.num_kv_heads,
        problem.head_size,
        problem.block_size,
        problem.dtype,
        problem.q_dtype,
        problem.sliding_window,
        bool(problem.use_sinks),
        bool(problem.softcap > 0),
        bool(problem.use_fp8),
    ) + _mask_key(problem)


def _enable_d128_small_tile(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """d128 occupancy lever: select T = block_size (small tile) + nw=2 for
    the single-batch d128 combo so the kernel drops from 1 -> 2 WG/CU.

    Diagnosis (gfx950, llvm22+comgr7.2, measured same-session; re-verified
    on the merged tree): the d128 combo at num_warps=2 is purely LDS-bound --
    K_lds[2,T,HD] + V_lds[1,T,HD] = 48 KB at T=2*block_size -> only 1 workgroup
    fits the 64 KB/CU budget; the register file already admits 2 waves/SIMD
    (V+A=229 <= 256). Halving the tile to T=block_size makes LDS=24 KB and
    VGPR=173 -> 2 WG/CU (measured via llvm-readelf on the produced HSACO:
    OFF VGPR=229/256, LDS=48 KB -> 1 WG/CU; ON VGPR=173, AGPR=0, LDS=24 KB
    -> 2 WG/CU, for S=1024/2048/4096 alike). Same-session vs torch SDPA FLASH
    (apples-to-apples, OFF vs ON on this exact tree): ON is faster than OFF at
    S1024, S2048 and S4096 for bf16 and fp16 alike; it moves from behind flash
    to ahead of it at S2048 and stays slightly behind it at S4096.
    Correctness rel ~4.4e-3 bf16 / ~5.5e-4 fp16 (IDENTICAL to baseline at
    every S).

    **RECONCILIATION + DEFAULT-ON.** The small-tile win REQUIRES nw=2 for
    ALL seqlens (the prior nw=4-at-S>=2048 rule + T=32 is occupancy-WORSE: 56 KB
    LDS -> back to 1 WG/CU), so when this gate fires the num_warps selector
    forces nw=2. Verified C-twin selector output == Python for the whole cohort
    and that NO non-cohort shape changes (3826 trace records across the three
    canonical aiter_ua* sets: 0 selector changes). It is therefore enabled by
    DEFAULT for the gfx950 single-batch d128 no-FP8 combo. This is a production
    ROUTING change (the dispatched d128 prefill kernel changes: T 64->32,
    nw S>=2048 4->2); per-spec golden EMIT is unchanged (T=block_size is an
    existing tile_size value, byte-identical to the old code path).

    ESCAPE HATCH: ``HIPDNN_GFX950_D128_SMALL_TILE=0`` (or off/no/false) force-
    DISABLES the lever, restoring the prior routing (T=64, nw=2/4). Any other
    value (or unset) -> default-ON for the cohort.
    """
    # Shape checks first: the cache key asks on every launch, and most problems
    # fail them before the env knob or the cohort walk would matter.
    if problem.head_size != 128 or problem.use_fp8:
        return False
    env = (
        __import__("os")
        .environ.get("HIPDNN_GFX950_D128_SMALL_TILE", "")
        .strip()
        .lower()
    )
    if env in ("0", "false", "no", "off"):
        return False
    return _enable_single_batch_combo(problem, arch)


def _enable_k_single_buffer(
    problem: UnifiedAttentionProblem,
    arch: str,
    *,
    num_warps: int | None = None,
    block_m_per_warp: int | None = None,
    tile_size: int | None = None,
) -> bool:
    """d128 long-context lever: K single-buffer at T=64 (== 2*block_size).

    For the same single-batch d128 cohort that ``_enable_d128_small_tile`` gates,
    keep the LARGER T=64 tile (better long-context per-iter amortisation) but
    halve K_lds via K single-buffer so LDS stays at 32 KB -> 2 WG/CU. The
    next-K prefetch is re-issued after the PV-wait barrier (no WAR race). This
    moves ahead of flash at the S4096 holdout (bf16 and fp16) and beats
    the small-tile T=32 pick at every measured shape (gfx950, same-session
    vs torch SDPA FLASH, GPU-idle; see the long-context analysis). Occupancy proof
    (llvm-readelf):
    T=64 + K-single -> VGPR=215 AGPR=0 LDS=32 KB -> 2 WG/CU.

    Scoped to the EXACT V-single-buffer combo path the gfx950 emitter wires K
    single-buffer on (no ring, no grouped_kv2, no FP8, V single-buffer). The
    cohort already satisfies these; the spec __post_init__ re-validates loudly.

    GEOMETRY GUARD: K-single aliases Q into the lone K slot, so the spec
    validator requires ``block_m <= tile_size``. Derive that from the geometry
    selectors rather than proxying it as ``block_size >= 32`` -- that proxy
    assumed num_warps=2 (block_m=64) and went stale when
    ``_enable_softmax_mfma_interleave`` widened this same cohort to num_warps=4
    (block_m=128 > T=64 at block_size=32 -> uncaught ValueError at launch;
    block_size=64 survived only by coincidence, T=2*64=128==block_m).
    """
    if not _enable_d128_small_tile(problem, arch):
        return False
    # block_m <= tile_size, asked of the selectors that actually set the geometry
    # (no recursion: none of these consult _enable_k_single_buffer). The cache key
    # passes the values it already resolved instead of walking them again.
    if num_warps is None:
        num_warps = _select_2d_num_warps(problem, arch)
    if block_m_per_warp is None:
        block_m_per_warp = _select_2d_block_m_per_warp(problem, arch)
    if tile_size is None:
        tile_size = _select_2d_tile_size(problem, arch)
    return num_warps * block_m_per_warp <= tile_size


def _has_score_bias(problem: "UnifiedAttentionProblem") -> bool:
    """Any additive score term: ALiBi, QQ bias or the additive bias.

    Fast paths that skip per-score bias handling must exclude all of them, so
    they test this one predicate rather than listing the terms.
    """
    return problem.use_alibi or problem.use_qq_bias or problem.use_additive_bias


def _d256_gfx950_cohort(problem: "UnifiedAttentionProblem") -> bool:
    """Arch-agnostic cohort for the gfx950 bf16 D256 prefill fast path.

    The arch gate is applied by callers (``_d256_gfx950_fast`` uses the resolved
    device arch; the ``dispatch.attention`` candidate uses the request arch), so
    this stays CPU-pure and is the single source of truth for the cohort shape.
    """
    return (
        problem.head_size == 256
        and problem.dtype == "bf16"
        and not problem.use_fp8
        and problem.sliding_window == 0
        and problem.softcap == 0
        and not problem.use_sinks
        and not _has_score_bias(problem)
        and problem.max_seqlen_q > 1
    )


def _d256_gfx950_fast(problem: "UnifiedAttentionProblem", arch: str) -> bool:
    """Route the D256 gfx950 bf16 prefill cohort to the 32x32
    transposed fast path + FA3-style softmax<->MFMA interleave.

    Gates the three launch-critical geometry selectors (num_warps / tile_size /
    block_m_per_warp) so the builder spec, ``_tiled_cache_key`` and
    ``_get_2d_launch_meta`` all agree; the remaining codegen flags (32x32 MFMA,
    transposed stack, register_pv off, K single-buffer, interleave mode2/g4) are
    applied by the spec override in ``_tiled_spec_from_problem``. Narrow +
    arch/feature-guarded: every other shape is byte-identical.

    Perf (gfx950, direct-launch sweep, fp32-ref max_abs=1.5625e-02): +interleave
    mode2 g4 is faster than the 32x32 base at Sq4096 and Sq8192.
    """
    return arch == "gfx950" and _d256_gfx950_cohort(problem)


def _d256_gfx950_spec_overrides() -> dict:
    """Single source of truth for the D256 gfx950 bf16 prefill knob constellation.

    The 32x32 transposed + FA3-style softmax<->MFMA-interleave (mode2/g4) +
    slab-padded K_lds codegen pins. Consumed by BOTH the builder override in
    ``builders.common.attention_spec_builder._tiled_spec_from_problem`` (the
    production path) and the ``dispatch.attention`` gfx950 D256 candidate, so the
    dispatched spec and the built kernel cannot drift.
    """
    return dict(
        use_mfma_32x32=True,
        use_transposed_qk_32x32=True,
        use_q_direct_reg=True,
        use_transposed_half_local_pv=True,
        use_transposed_scalar_state=True,
        use_transposed_mask_once=True,
        use_transposed_mask_limit=True,
        use_mask_phase_split=True,
        use_register_pv=False,
        use_k_single_buffer=True,
        use_v_double_buffer=False,
        use_early_v_schedule=False,
        use_sched_barrier=False,
        use_softmax_mfma_interleave=True,
        softmax_interleave_mode=2,
        softmax_interleave_groups=4,
        use_fast_paged_kv_desc=False,
        use_mfma32_skip_legacy_qreg=False,
        # Slab-granularity K_lds pad (16 halves): breaks the row-aliased bank
        # conflict on the QK K read for a clear Sq8192 latency win.
        use_kq_lds_pad=True,
        kq_lds_pad_halves=16,
        # Longest-first causal query blocks: the long-block tail dominated.
        use_qblock_reverse=True,
    )


def _enable_softmax_mfma_interleave(
    problem: UnifiedAttentionProblem, arch: str
) -> bool:
    """gfx950 single-batch d128 prefill: interleave the softmax VALU into the
    MFMA window via ``iglp_opt(1)`` and widen to num_warps=4.

    The shipped selector routes this cohort to num_warps=2 with no MFMA/softmax
    interleave, which leaves the Matrix cores starved: rocprofv3 on D128 S8192
    (Llama-3.1-405B, bf16) shows low MFMA-busy and low occupancy at 2 waves. The
    ``use_softmax_mfma_interleave`` lever (``iglp_opt(1)`` at the loop top, which
    lets the backend spread the causal-mask + softmax VALU across the MFMA gap)
    combined with num_warps=4 raises both MFMA-busy and occupancy.

    Measured (gfx950, comgr llvm22, same-session vs the shipped auto path;
    ``sweep_shapes_gfx950.py`` across the gap-doc cohort, correctness max_abs=0.0
    vs the shipped kernel on every shape):
      * D128 S512 to S8192: several times faster than the shipped auto path at
        every length, the gain growing with the sequence length.
      * Holds across Llama-3-8B/70B, Llama-3.1-405B, Qwen2.5-7B, Qwen3-235B,
        GPT-3-13B (MHA); bf16 and fp16 alike (no dtype cliff).

    Occupancy (probe_occupancy / llvm-readelf on the produced HSACO): the widened
    nw=4 + interleave kernel is 250 VGPR / 0 AGPR / 0 spill / 64 KB LDS -> 8
    waves/CU, strictly BETTER than the shipped nw=2 kernel (296 VGPR / 40 AGPR,
    4 waves/CU) -- so this does not trip the ``_enable_d128_small_tile`` nw=2
    occupancy reconciliation (that concern was T=32 on llvm20; here T stays 128).

    Scoped to the exact single-batch d128 combo cohort. The remaining gap to
    FlyDSL is structural (an 8-wave/32x32 dual-wave rewrite) and is
    tracked separately; this is the hint-only ceiling and ships standalone.

    **Why this cohort only (measured, not assumed).** The interleave lever pays
    off wherever the loop is schedule-bound with a softmax-VALU/MFMA-idle window
    to fill -- i.e. a 32x32-transposed (combo) geometry at nw>=2. The full
    eligible space was swept (gfx950); adding ONLY the hint to each cohort's
    SHIPPED spec:

        cohort (shipped geometry)        the hint alone, S1024 to S4096
        d128 single-batch combo, nw4      faster  <- the gated win
        d64  single-batch combo, nw4      slower (regresses)
        d128 multi-seq combo, nw2         about the same (neutral)
        d256 single-seq plain, nw1        about the same (see note)
        d128 sliding-window plain, nw2    much slower (see note)

    The hint is inert on d128 multi-seq (already nw2-combo, no idle window to
    exploit at that occupancy) and regresses d64 and d128-sliding-window on
    their shipped geometry. It matches the runbook (arch/gfx950.md): iglp_opt
    is neutral-to-negative without a real MFMA-idle window.

    **d256 and d128-sliding-window ALSO benefit from this lever -- covered
    elsewhere, not dropped.** On their SHIPPED plain geometry the hint alone is
    inert/negative, but with the combo+nw geometry those cohorts want, the lever
    helps there too and is being enabled by the cohort-owning PRs: d256 gfx950
    via PR #9233 (AICK-1495, 32x32 combo + interleave mode2/g4, faster than
    AOTriton at its measured shapes), sliding-window d128 via AICK-1492
    (wide-atom windowed path, in progress). This gate stays scoped to the
    single-batch d128 combo so it does not collide with those; the lever's
    d256/SWA coverage lives with the kernel geometry work that unlocks it.

    ESCAPE HATCH: ``HIPDNN_GFX950_D128_SOFTMAX_INTERLEAVE=0`` (or off/no/false)
    force-DISABLES the lever, restoring the prior nw=2 / no-interleave routing.
    """
    # Shape checks first, as in _enable_d128_small_tile. d192 takes the d128
    # interleave + nw=4 geometry.
    if problem.head_size not in (128, 192) or problem.use_fp8:
        return False
    env = (
        __import__("os")
        .environ.get("HIPDNN_GFX950_D128_SOFTMAX_INTERLEAVE", "")
        .strip()
        .lower()
    )
    if env in ("0", "false", "no", "off"):
        return False
    return _enable_single_batch_combo(problem, arch)


@dataclass(frozen=True)
class _TiledRoute:
    """Single source of truth for one route-cohort's tiled-2D decisions.

    Returned by ``_gfx942_4warp_route`` for in-cohort problems (else ``None``).
    Separates the cache-key DISCRIMINATOR knobs (``disc`` -- deliberately NOT the
    real geometry, same knob-dict shape as ``_d256_gfx950_spec_overrides``) from
    the REAL launch geometry (``block_m`` / ``block_dim``) so the two can never
    silently disagree across the selector sites. General shape: any route-cohort
    is one instance (see the routing-registry follow-up ticket).
    """

    cohort: str  # e.g. "gfx942_d256_causal" | "gfx942_d128_swa"
    builder: Callable  # e.g. build_gfx942_4warp_gqa
    disc: Dict[
        str, int
    ]  # cache-key discriminator knobs (num_warps/tile_size/block_m_per_warp)
    block_m: int  # REAL launch BLOCK_M (grid derivation stays in _get_2d_launch_meta)
    block_dim: Tuple[int, int, int]  # REAL launch block dims


def _gfx942_4warp_eligible(problem: "UnifiedAttentionProblem", arch: str) -> bool:
    """Shared eligibility gate for the gfx942 4-warp GQA cohorts -- the
    clauses common to ``_d256_gfx942_fast`` and ``_d128_gfx942_swa_fast``.
    Extracting them here dedupes the two AND-walls; each cohort predicate adds
    only its distinctive clauses (head_size / dtype / sliding_window /
    block_size)."""
    return (
        arch == "gfx942"
        and not problem.use_fp8
        and problem.softcap == 0
        and not problem.use_sinks
        and not _has_score_bias(problem)
        and problem.max_seqlen_q > 1
        # The natural-QK builder uses i32 paged element addressing (like the
        # shipped default builder). Exclude caches > 2 GiB, which need the i64
        # path -- they fall back to the correct default builder.
        and not _enable_i64_kv_addr(problem)
        # The 4-warp GQA bodies write no LSE (finite -1e30 max sentinel, no
        # l == 0 guard, fixed 17-argument ABI): an LSE request takes the
        # default gfx942 builder, which does.
        and not problem.emit_lse
    )


def _d256_gfx942_fast(problem: "UnifiedAttentionProblem", arch: str) -> bool:
    """Route the D256 gfx942 bf16 prefill cohort to the natural-QK
    (``S = Q @ K^T``) paged fast path (``build_gfx942_4warp_gqa``).

    gfx942 has no fast D256 route on the default builder: the wide-flash gate
    (``_enable_gfx942_bf16_flash``) excludes head_size==256 and the narrow
    16x16x16 fallback overflows the 64 KB LDS at a competitive tile. This gate
    picks a distinct, LDS-light 32x32x8 natural-QK builder instead. The spec +
    ``_tiled_cache_key`` carry num_warps=1 / tile_size=32 / block_m_per_warp=32
    purely as the cohort *discriminator* (a distinct HSACO cache slot; every
    other shape stays byte-identical) -- the builder itself is the 4-wave64 /
    BLOCK_M=128 ``build_gfx942_4warp_gqa`` (selected in ``_get_2d_launcher``),
    which ``_get_2d_launch_meta`` deliberately launches with block=(256,1,1) /
    BLOCK_M=128, NOT the spec's 1-warp/32 geometry. Narrow + arch/feature-
    guarded: every other shape is byte-identical.

    Perf (gfx942, same run as AITER ``unified_attention``, D256 bf16 causal
    prefill GQA 16/2 bs=16): on par with it at Sq4096 and faster at Sq8192, at
    those measured configurations on gfx942 parts of two CU counts; the output
    matches the fp32 reference and AITER within bf16 tolerance.

    D192 bf16 causal prefill rides the same lean body: the 2-wave wide-flash
    kernel it otherwise takes needs 48 KB LDS and over 256 registers per lane,
    so one 2-wave CTA fits per CU and half the SIMDs idle. The lean body fits
    D192 in 24 KB LDS and under 256 VGPRs with four waves per CTA.
    """
    return (
        _gfx942_4warp_eligible(problem, arch)
        and problem.head_size in (192, 256)
        and problem.dtype == "bf16"
        and problem.sliding_window == 0
        # tile_size==32 requires block_size in {16, 32} (tile % block == 0).
        # gfx942 D256 is pinned to {16, 32}; block_size=64 is too large for the
        # tiled kernel here and cleanly falls back to the default builder.
        and problem.block_size in (16, 32)
    )


def _d128_gfx942_swa_fast(problem: "UnifiedAttentionProblem", arch: str) -> bool:
    """Route the D128 gfx942 **sliding-window** prefill cohort to the 4-warp
    natural-QK (``S = Q @ K^T``) paged kernel (``build_gfx942_4warp_gqa``), ported
    from the D256 fast path.

    Scope: **D128, sliding-window (``sliding_window > 0``), bf16 + fp16.** The
    4-warp kernel applies the windowed mask + windowed KV-skip in-kernel.

    Perf (4-warp vs the non-ring wide flash it replaces; both routes, same
    inputs/node/HIP-event timer; gfx942, GQA 32/8, window 4096; every
    cohort bit-identical vs an fp32 windowed reference): faster at every
    ``block_size``, most at 16, less at 32 (more for fp16 than for bf16) and
    least at 64 (64-key tiles drop the double-buffer pipeline). The bs16 uplift
    rises with Sq (2048 -> 8192, then saturates), is flat across batch
    (num_seqs 1/2/4 at long Sq), and holds for any KV >= window (windowed
    KV-skip caps per-query work). *Which* ``block_size`` production serves is
    unconfirmed (needs confirmation from hipDNN); routing is net-positive at
    every bs
    (bs64 previously fell to the scalar kernel). D128 *causal* stays on
    develop's flash/ring path (not yet compared).
    Same discriminator + launch contract as ``_d256_gfx942_fast``; D128's
    ``V_lds`` is 16 KB (half of D256).
    """
    return (
        _gfx942_4warp_eligible(problem, arch)
        and problem.head_size == 128
        and problem.dtype in ("bf16", "fp16")
        and problem.sliding_window > 0
        and problem.block_size in (16, 32, 64)
    )


def _gfx942_4warp_route(
    problem: "UnifiedAttentionProblem",
    arch: str,
) -> Optional[_TiledRoute]:
    """Resolve a gfx942 4-warp GQA cohort to its single-source-of-truth route
    (builder + cache-key discriminator knobs + real launch geometry), or ``None``
    for out-of-cohort problems. The tiled-2D selector sites read the returned
    descriptor instead of each re-deriving the constants, so spec-builder /
    launch-meta / cache-key can never silently disagree. D256 causal and D128
    sliding-window ride the same builder + geometry; they differ only in the
    cohort predicate. Priority order matches the selectors' historic ``if``-order
    (D256 before D128; the two are mutually exclusive on head_size).
    """
    if _d256_gfx942_fast(problem, arch):
        cohort = "gfx942_d256_causal"
    elif _d128_gfx942_swa_fast(problem, arch):
        cohort = "gfx942_d128_swa"
    else:
        return None
    # Lazy import: kernels.gfx942 imports from this module (avoid a cycle).
    from ..gfx942.attention_tiled_2d import build_gfx942_4warp_gqa

    return _TiledRoute(
        cohort=cohort,
        builder=build_gfx942_4warp_gqa,
        # Cache-key discriminator ONLY (a distinct HSACO slot); the real launch
        # geometry is block_m / block_dim below, NOT this 1-warp/T geometry.
        disc={
            "num_warps": 1,
            "tile_size": max(32, problem.block_size),
            "block_m_per_warp": 32,
        },
        block_m=128,
        block_dim=(256, 1, 1),
    )


def _gfx942_4warp_fast(problem: "UnifiedAttentionProblem", arch: str) -> bool:
    """Any cohort routed to ``build_gfx942_4warp_gqa`` (D256 causal or D128
    sliding-window). Boolean API kept for the cache-key flag list and the two
    spec-builder exclusions."""
    return _gfx942_4warp_route(problem, arch) is not None


def _select_2d_tile_size(problem: UnifiedAttentionProblem, arch: str) -> int:
    """Choose ``tile_size`` (T) for the tiled 2D kernel.

    ``T`` is the number of KV tokens consumed per outer-loop iter (per
    kernel iteration). Larger ``T`` amortises the outer-loop overhead
    (block-table lookup, async-DMA issue, softmax/PV scheduling) but
    only pays off if there is enough KV per CTA to keep the multi-block
    descriptor's wave-uniform path filled.

    **Universal ``T = 2 * BS``** post the Q-in-registers + single-buffer-V
    refactor: the LDS savings (8 KiB Q + 8 KiB V) make the multi-block
    path fit comfortably for every workload class on gfx950. For decode,
    the higher per-iter amortization beats the smaller-tile choice
    (measured by an out-of-tree ``probe_prefill_sweep.py`` on decode_b1).

    The kernel's own gate (``supports_tiled_2d``) re-validates the
    choice against the per-wave-tokens / LDS-budget constraints.

    **FP8 sliding-window long-prefill exception** (round-2 cluster-B
    sweep, ``prod_nw_sweep.log``): when the
    sliding window prunes the kv-loop to a handful of iters per CTA,
    bigger T over-allocates LDS without amortising any per-iter cost.
    For ``use_fp8 + sliding_window > 0 + max_seqlen_q > 256``, drop to
    ``T = block_size`` (single block per iter, 32 tokens) — measured
    faster on every FP8 SW long-prefill shape.
    """
    if _d256_gfx950_fast(problem, arch):
        return 64
    route = _gfx942_4warp_route(problem, arch)
    if route is not None:
        # BLOCK_N discriminator: 32 for bs16/32, 64 for bs64 (T % bs == 0).
        return route.disc["tile_size"]
    if arch == "gfx1250":
        # gfx1250 v1 consumes exactly one 32-token paged-KV block per WMMA
        # iteration; wider T needs separate multi-block block-table handling.
        return problem.block_size
    # Sliding-window long-prefill FP8 exception. The latest broad sweep
    # confirmed this should stay FP8-only: for bf16 SW long-prefill the
    # correctness-clean winner was T=64, not T=32
    # (``trace_bench/sweep_attention2d_configs.json``:
    # bf16_sw_n16_q1000_k1050 best T=64/mw16/hipcc; T=32 variants were no
    # faster and often incorrect under hipcc).
    if problem.use_fp8 and problem.sliding_window > 0 and problem.max_seqlen_q > 256:
        return problem.block_size
    # gfx942 full-causal sink prefill: T=2*block_size (paired with mw16, LDS still
    # fits) feeds the KV loop better than the narrow single-block oracle.
    if _enable_gfx942_sink_prefill_tuned(problem, arch):
        return 2 * problem.block_size
    # gfx942 D64. The flash/L4 regime (use_mfma_32x32x8 + sliced-K ring) requires
    # T in {64,128} and a multiple of 32, so force T=64 there (mirrors the D128
    # flash rule below); otherwise paged block_size in {16,32} would yield T=16/32
    # and the spec validator would reject the build (reachable via the public
    # backend="auto" dispatcher for a head_size=64 fp16 long-prefill problem with
    # a 16/32-token paged KV cache). The narrow path keeps the single-KV-block
    # oracle (the generic ``2*block_size`` over-allocates LDS on gfx942 with mw=32).
    if arch == "gfx942" and problem.head_size == 64:
        if _enable_gfx942_fp16_flash(problem, arch):
            return 64
        return problem.block_size
    # gfx942 D128 (ALL dtypes): T=64. fp16 flash/L4 wants it for the overlapped
    # sliced-K ring -- an exhaustive ~1200-kernel sweep (exhaustive_sweep.py)
    # showed T=64+ring+mask-limit is faster than the T=128 ring and beats
    # Torch at S2048 and S4096. And bf16 / fp16-with-extras
    # D128 *require* T=64: the generic default (T=2*BS=128) makes the
    # double-buffered K alone 64 KB, overflowing the LDS budget so the tiled-2D
    # gate rejects it and the dispatcher drops to the (far slower) scalar
    # kernel. T=64 fits the narrow 16x16x16 path (nw<=2 after the LDS step-down).
    if arch == "gfx942" and problem.head_size == 128:
        return 64
    # bf16 transposed-combo sliding-window. Paired with the combo's
    # ``num_warps=2`` (BLOCK_M=64) prelude-light geometry, the smaller
    # ``T = block_size`` tile prunes the window finer (less compute on
    # partially-masked tiles) and dramatically cuts the per-CTA prelude:
    # measured SW moves from well behind Triton-2d to about level with it
    # (bit-exact). This
    # supersedes the older T=64 SW choice, which assumed num_warps=4 / no
    # combo and a much heavier prelude.
    if _enable_combo_2d(problem, arch) and problem.sliding_window > 0:
        return problem.block_size
    # fp16 & bf16 D128 single-batch sliding-window: force T=64. The generic
    # 2*block_size tile would give T=32 at block_size=16, whose 256 outer
    # iterations at S=8192 under-amortise the per-iter cost. T=64 halves the
    # iteration count; faster on gfx950 for both dtypes, within tolerance of
    # the narrow path's output on each (fp16 max_abs 1.95e-3, bf16 max_abs
    # 1.5625e-02 -- larger due to bf16's lower precision, not a routing bug).
    if (
        _enable_single_batch_combo(problem, arch)
        and problem.sliding_window > 0
        and problem.head_size == 128
    ):
        return 64
    # Single-batch (num_seqs == 1) d128/d64 prefill full-combo cohort.
    # Autotuner-proven KV tile per shape (gfx950, no-SW):
    #   * d128 -> T = 2 * block_size (32). The d128 winners all kept the
    #     default 2x tile; wider tiles over-allocated LDS without amortising.
    #   * d64  -> T = 128 (8 * block_size). Paired with num_warps=4 the wider
    #     tile feeds the d64 KV loop and was the winner for both MHA and
    #     GQA-8 d64 S2048 (faster than the shipped config).
    if _enable_single_batch_combo(problem, arch):
        if problem.head_size == 64:
            # fast_paged_kv_desc (needs T=64) is a clear win for the bf16
            # h64kv8 no-SW family -> beats the T=128 early-V path (measured on
            # gfx950). Force T=64 there so the combo's fast_paged enablement is
            # valid; other d64 single-batch shapes keep the wider T=128 tile.
            if (
                problem.dtype == "bf16"
                and problem.num_query_heads == 64
                and problem.num_kv_heads == 8
                and problem.sliding_window == 0
            ):
                return 64
            return 128
        # d128 occupancy lever (supersedes the small-tile pick for the
        # LONG-context holdout): at num_warps=2 the d128 combo is LDS-bound
        # (K_lds[2,T,HD]+V_lds[1,T,HD] = 48 KB at T=2*BS=64 -> 1 WG/CU). The
        # small-tile lever halved the TILE (T=block_size=32) to drop LDS
        # 48->24 KB -> 2 WG/CU, but at T=32 the long-context S4096 path runs
        # 128 outer iters whose per-iter overhead under-amortises -> still
        # behind flash. The K-single-buffer lever instead
        # keeps the LARGER T=64 tile (64 iters at S4096) and halves K_lds via
        # ``use_k_single_buffer`` (K_lds[1,T,HD]=16 KB + V_lds[1,T,HD]=16 KB =
        # 32 KB -> 2 WG/CU, VGPR=215 AGPR=0). This moves ahead of flash at
        # S4096 (bf16 and fp16) AND beats the T=32 pick at every shape (S1024,
        # S2048; same correctness rel).
        # The single K slot re-issues the next-K prefetch AFTER the PV-wait
        # barrier (all QK reads drained) so it cannot WAR-race -- avoiding the
        # documented gfx942 naive-single-buffer hazard. Default-OFF behind the
        # same env opt-in (golden/production routing unchanged) until landed.
        # FP8 K/V d128 and d192: T=64. The FP8 sync-dequant loader and the
        # wider d192 rows both amortise the per-iteration cost better over a
        # 64-token tile than over 2*block_size (measured on gfx950).
        if problem.use_fp8 or problem.head_size == 192:
            return 64
        if _enable_d128_small_tile(problem, arch):
            return 2 * problem.block_size
        return 2 * problem.block_size
    # Qwen3-30B-A3B prefill specialization (bf16, hd64, BS=16, num_seqs=1,
    # num_queries_per_kv=8). At BS=16 the default ``T=2*BS=32`` gives the
    # async DMA loader only 32*64 = 2048 bytes per iter, which under-feeds
    # the long-prefill kv loop. Measured on gfx950 with the bench at
    # ``/tmp/bench_prefill_sweep2.py``:
    #   - q=128:   T=64 best
    #   - q=256:   T=64 best
    #   - q=512:   T=128 best
    #   - q>=1024: T=64 with mfma_32x32+half_local_pv best (the
    #     ``_select_2d_block_m_per_warp`` gate picks mw=32 for this case)
    if (
        problem.head_size == 64
        and problem.block_size == 16
        and problem.num_seqs <= 1
        and not problem.use_fp8
        and problem.dtype == "bf16"
        and problem.num_queries_per_kv >= 4
    ):
        if problem.max_seqlen_q >= 512 and problem.max_seqlen_q <= 768:
            return 128
        if problem.max_seqlen_q > 64:
            return 64
    # T = 4 * block_size = 128 was tested on bf16 long-prefill (the
    # ``n=402 q=1000 k=1050`` regression bucket) and got much WORSE, not
    # better. The reason is the async DMA loader uses
    # ``kv_calls_per_tile = (T * HD) // KV_HALVES_PER_CALL`` issuing
    # one ``raw.ptr.buffer.load.lds`` per call. Doubling T doubles the
    # call count which saturates the VMEM issue queue (16→32 calls per
    # tile per warp). The pipeline back-pressure cost outweighs the
    # halved iter count. T=2*bs remains the sweet spot for non-SW.
    return 2 * problem.block_size


def _select_2d_num_warps(problem: UnifiedAttentionProblem, arch: str) -> int:
    """Choose ``num_warps`` for the tiled 2D kernel.

    The kernel supports ``num_warps in {1, 2, 4, 8}`` (each warp owns 16
    rows of ``BLOCK_M``; no cross-warp reduction). The kernel also has a
    hard ceiling ``T * HD >= num_warps * 64 * 8`` — at ``THREADS *
    halves_per_call`` per call we need that many halves available in the
    per-tile KV slab, otherwise the async DMA underfills.

    Tuning thresholds (calibrated against the trace shapes documented in
    an out-of-tree ``trace_bench_report.md`` on gfx950; the
    ``warps``-sweep harness is an out-of-tree ``probe_prefill_sweep.py``
    and the prefill-time harness is an out-of-tree
    ``probe_prefill_time.py``):

    **Post Q-in-registers + single-buffer-V refactor** (measured with
    ``probe_prefill_sweep.py`` on gfx950):

      ``q <= 64``    (decode + tiny prefill) -> 1   (small grid; tiny
                                                     per-CTA work)
      ``q <= 128``                           -> 2
      ``q in (128, 256]``                    -> 4   (medium prefill;
                                                     BLOCK_M=64 wins
                                                     against q=256's
                                                     CTA count)
      ``q > 256``                            -> 2   (NW=2 dominates large
                                                     prefill after the
                                                     LDS savings — was
                                                     NW=4 in the pre-
                                                     refactor heuristic)

    The result is further clamped against:

      - the architectural ceiling above (``T * HD >= num_warps * 512``);
      - the per-wave-tokens constraint (``WAVE*8/HD <= BS``);
      - an LDS-budget check (``<= 96 KiB`` so we keep >= 1 CTA/CU on
        gfx950 comfortably).
    """
    if _d256_gfx950_fast(problem, arch):
        return 2
    route = _gfx942_4warp_route(problem, arch)
    if route is not None:
        # Cache-key discriminator only; the real launch (block=(256,1,1) /
        # BLOCK_M=128) is set in _get_2d_launch_meta.
        return route.disc["num_warps"]
    if arch == "gfx1250":
        # A gfx1250 workgroup is one wave32 in the v1 WMMA tiled path.
        return 1
    # The validated combo family (d64/b32/GQA-8 bf16, with sinks).
    #   * full attention: num_warps=4 (BLOCK_M=128) amortises the per-CTA
    #     prelude over the many KV tiles a long no-SW context produces.
    #   * sliding window: num_warps=2 (BLOCK_M=64). The window prunes the
    #     KV loop to a handful of tiles, so the shape is prelude-bound;
    #     halving BLOCK_M halves the per-CTA Q-load prelude and doubles the
    #     CTA count for better latency hiding. Paired with T=block_size
    #     (see _select_2d_tile_size) this takes SW from well behind Triton-2d
    #     to about level with it (bit-exact).
    # Small/medium gfx942 prefill light narrow path: nw=1 for MHA, nw=2 for GQA
    # (loser_sweep.py graph-timed winners). Must precede the D64/L4 rules below,
    # which target the heavy flash/ring geometry.
    if _enable_gfx942_small_q_narrow(problem, arch):
        return 1 if problem.num_queries_per_kv == 1 else 2
    # gfx942 D128 fp16 flash/L4 (shipped): the flash kernel runs at
    # ``_select_gfx942_flash_num_warps`` (wide, default 4 -> BLOCK_M = 4 * 32),
    # not the legacy num_warps=1 geometry. Every production flash site reads the
    # flash selector directly, so this branch is not on the live grid path
    # today; defer to that selector so a future caller can't read a count that
    # disagrees with the built kernel (num_warps is not part of the JitCache
    # key, so a drift would silently launch the wrong CTA count, not rebuild).
    if _enable_gfx942_l4(problem, arch):
        return _select_gfx942_flash_num_warps(problem, arch)
    # gfx942 full-causal sink prefill: nw2 (with mw16/T32/register_pv) beats the
    # nw4 D64 oracle.
    if _enable_gfx942_sink_prefill_tuned(problem, arch):
        return 2
    # gfx942 D64 oracle.
    #   * prefill: num_warps=4 (BLOCK_M=128) + mw=32, four waves fit the gfx942
    #     64 KB LDS budget and match the direct gfx942 harness.
    #   * decode (max_seqlen_q == 1, bf16): num_warps=1. Decode is memory-bound;
    #     nw=1 (BLOCK_M=32, T=2*block_size) measured markedly faster than nw=4
    #     on gpt-oss sink decode. fp8 decode is excluded (dequant-bound, wants
    #     more warps to spread the fp8->bf16 dequant).
    if arch == "gfx942" and problem.head_size == 64:
        if problem.all_decode and not problem.use_fp8:
            return 1
        return 4
    if _enable_combo_2d(problem, arch):
        # bf16 sliding-window is prelude-bound -> nw2 (lighter prelude). But
        # fp8 SW is dequant-bound, not prelude-bound, so it wants nw4 to
        # spread the fp8->bf16 dequant across more warps (nw2 concentrates
        # it and regresses). No-SW (compute-bound) is nw4 for both.
        target = 2 if (problem.sliding_window > 0 and not problem.use_fp8) else 4
        HD = problem.head_size
        BS = problem.block_size
        T = _select_2d_tile_size(problem, arch)
        while target > 1:
            if (T * HD) < 64 * target * 8:
                target //= 2
                continue
            if (64 * 8) // HD > BS:
                target //= 2
                continue
            break
        return max(1, target)
    if _enable_single_batch_combo(problem, arch):
        # Single-batch (num_seqs == 1) d128/d64 prefill full-combo cohort
        # (re-tuned by the joint num_warps x schedule sweep). Per shape
        # (gfx950, no-SW), same-session vs flash:
        #   * d128 (BLOCK_M = 32 * nw): S<=1024 -> nw=2 (nw=1 is occupancy-
        #     starved on the tiny single-seq grid; nw=2 with V-double-buffer
        #     OFF is ahead of flash where nw=1 is behind it). S>=2048 -> nw=4
        #     (more resident waves hide the long-KV-loop latency; nw=4 wpe=2 is
        #     faster than nw=2 and narrows the gap to flash at S=4096).
        #   * d64: nw=4 paired with T=128 (the wider tile + 4 warps was the
        #     winner for both MHA and GQA-8 d64 S2048).
        #
        # RECONCILIATION: the d128 SMALL-TILE occupancy win (T=block_size
        # -> 2 WG/CU) REQUIRES num_warps=2 for ALL seqlens. The prior nw=4-at-
        # S>=2048 choice combined with T=block_size is occupancy-WORSE
        # (nw=4 + T=32 -> 56 KB LDS -> back to 1 WG/CU); the measured 2-WG/CU
        # crossing (ahead of flash at S=2048 and S=4096) only holds at
        # nw=2 + T=32
        # (V+A=173, LDS=24 KB). So when the small-tile cohort is active, force
        # nw=2 here, overriding the S>=2048 -> nw=4 rule. When the small-tile
        # gate is OFF this branch is byte-for-byte the prior behavior.
        if problem.head_size == 64:
            target = 4
        elif _enable_softmax_mfma_interleave(problem, arch):
            # d128 softmax-MFMA-interleave cohort: widen to nw=4. The interleaved
            # kernel is occupancy-BETTER than the shipped nw=2 (250 vs 296 VGPR,
            # 8 vs 4 waves/CU -- see _enable_softmax_mfma_interleave), so the
            # small-tile nw=2 reconciliation below does not apply. Overrides the
            # _enable_d128_small_tile -> nw=2 rule for this cohort only.
            target = 4
        elif _enable_d128_small_tile(problem, arch):
            target = 2
        elif problem.max_seqlen_q <= 1024:
            target = 2
        else:
            target = 4
        HD = problem.head_size
        BS = problem.block_size
        T = _select_2d_tile_size(problem, arch)
        while target > 1:
            if (T * HD) < 64 * target * 8:
                target //= 2
                continue
            if (64 * 8) // HD > BS:
                target //= 2
                continue
            break
        return max(1, target)
    # Qwen3-30B-A3B prefill specialization (bf16, hd64, BS=16, num_seqs=1,
    # num_queries_per_kv>=4). The default heuristic was tuned for HD=128 /
    # multi-batch prefill; for this hd64 single-seq path the per-CTA cost
    # is much higher than necessary because (a) q<=128 had NW=2 which
    # over-allocated LDS/VGPR for a tiny grid, and (b) q>256 num_seqs<=1
    # kept NW=2 which left perf on the table on long single-seq prefill.
    # Measured (``/tmp/bench_prefill_sweep2.py``, gfx950 bf16 hd64):
    #   q=128:   NW=1 best  (faster than the default)
    #   q=256:   NW=2 best  (faster than the default)
    #   q>=512:  NW=2 (mw=16) or NW=4 (mw=32) best
    if (
        problem.head_size == 64
        and problem.block_size == 16
        and problem.num_seqs <= 1
        and not problem.use_fp8
        and problem.dtype == "bf16"
        and problem.num_queries_per_kv >= 4
    ):
        if problem.max_seqlen_q <= 128:
            target = 1
        elif problem.max_seqlen_q <= 768:
            target = 2
        else:
            # Long single-seq prefill: NW=4 wins paired with mw=32+mfma_32x32
            target = 4
    elif problem.max_seqlen_q <= 64:
        target = 1
    elif problem.max_seqlen_q <= 128:
        target = 2
    elif problem.max_seqlen_q <= 256:
        target = 4
    elif problem.num_seqs <= 1:
        # Long prefill with num_seqs <= 1: the production-shape sweep
        # (an out-of-tree ``prefill_n_sweep.log``) shows
        # nw=2 beats nw=4 slightly at n=1 (fewer CTAs hurt under-saturated
        # GPU at single-seq). The crossover happens at n=2 where nw=4
        # takes over (faster than nw=2 from n=2 up to bench-cap n=16).
        # Single-seq prefill is the only production regime where nw=2 wins.
        target = 2
    elif (
        problem.num_queries_per_kv == 1
        and problem.head_size == 64
        and not _enable_combo_2d(problem, arch)
    ):
        # MHA (num_queries_per_kv == 1) d64 prefill is a DIFFERENT family
        # than the GQA-8 cluster-A sweep that set the generic nw=4 rule
        # below (that sweep is BLOCK_Q=8 => 8 q-rows per kv, a GQA shape).
        # The perf_attn2d_sweep (B2 H8 d64 fp16, gfx950) measured the plain
        # ``fallback`` geometry at both num_warps and nw=2 (BLOCK_M=32) wins
        # at the short and long ends, nw=4 (BLOCK_M=64) only in the middle:
        #   s512 : nw2 faster  (more CTAs fill the small grid)
        #   s1024: nw4 faster  (mid grid already saturates; BLOCK_M=64 halves
        #          dispatch overhead)
        #   s2048: nw2 clearly faster  (the long KV loop wants the doubled CTA
        #          count for latency hiding)
        # Encode that U-shape: nw=2 at the short (<=512) and long (>=1536)
        # ends, nw=4 in the middle. Verified via direct-launch (no harness
        # overhead) on gfx950.
        target = (
            2 if (problem.max_seqlen_q <= 512 or problem.max_seqlen_q >= 1536) else 4
        )
    else:
        # Long prefill (q > 256) with num_seqs >= 2: nw=4 wins.
        # Round-1 cluster-A sweep
        # (an out-of-tree ``cluster_a_sweep.md``)
        # showed ``nw=4 mw=16 T=2*BS`` beats ``nw=2`` on 14 of 17 long-prefill
        # bf16 targets (no regressions). Resource analysis
        # (``resources.json``): nw=4 keeps WGs/CU at 4 (vs default 5), VGPR
        # at 121-126 (no spills), LDS at 36 KB (fits 4 WG/CU comfortably);
        # BLOCK_M=64 (BLOCK_Q=8) cuts the q-block CTA count in half vs
        # BLOCK_M=32 (BLOCK_Q=4), reducing per-CTA dispatch overhead.
        target = 4

    HD = problem.head_size
    BS = problem.block_size
    T = _select_2d_tile_size(problem, arch)
    WORK_BYTES = 2
    # Step down until all constraints are satisfied.
    while target > 1:
        THREADS = 64 * target
        BLOCK_M = 16 * target
        # Architectural ceiling: T * HD halves must satisfy at least one
        # async-DMA call's worth of lane-contiguous payload.
        if (T * HD) < THREADS * 8:
            target //= 2
            continue
        # Per-wave tokens must fit within one block (wave-uniform
        # block_table lookup constraint, enforced by supports_tiled_2d).
        per_wave_tokens = (64 * 8) // HD
        if per_wave_tokens > BS:
            target //= 2
            continue
        lds_bytes = (
            BLOCK_M * HD * WORK_BYTES
            + 2 * T * HD * WORK_BYTES
            + 2 * T * HD * WORK_BYTES
            + BLOCK_M * T * WORK_BYTES
            + BLOCK_M * HD * 4
        )
        if lds_bytes <= 96 * 1024:
            break
        target //= 2
    return max(1, target)


def _kv_storage_dtype(problem: UnifiedAttentionProblem) -> Optional[str]:
    """Return ``"fp8e4m3"`` for the FP8 K/V cache path, else ``None``.

    The upstream API uses ``use_fp8=True`` to flip into the FP8 K/V cache
    code path (with bf16/fp16 query, bf16/fp16 output, per-tensor
    ``k_scale``/``v_scale``). The kernel takes ``kv_storage_dtype`` so the
    same plumbing can later add bf8e5m2 or other low-precision K/V.
    """
    return "fp8e4m3" if problem.use_fp8 else None


def _binary_search_iters(problem: UnifiedAttentionProblem, *, floor: int = 1) -> int:
    """Trip count of the seq_idx binary search the tiled kernels bake into IR.

    Every tiled spec class that bakes the search derives ``binary_search_iters``
    from ``spec.num_seqs`` through the same ``binary_search_seq_idx_iters``
    (gfx1250 3D with a floor of 32). It is the only way ``num_seqs`` reaches
    emitted IR, so the tiled cache keys carry this bucket instead of the raw batch
    count. A body that searches at runtime (``_searches_at_runtime``) bakes neither.
    """
    return binary_search_seq_idx_iters(problem.num_seqs, floor=floor)


def _assert_cache_key_arch(cache_key: Tuple, arch: str, who: str) -> None:
    """Assert ``cache_key`` was built for ``arch``.

    Every launcher-cache key this module uses carries its arch at index 1:
    ``("tiled", arch, ...)``, ``("tiled3d", arch, ...)``, ``("scalar", arch,
    ...)``, and the dispatcher's ``("explicit", spec.arch, ...)``
    (:meth:`dispatch.attention.common.AttentionTuningSpec.cache_key`).

    Compile/grid helpers take ``arch`` explicitly instead of re-resolving the
    device, so that a key built for one arch can never be served a kernel
    compiled for another -- the failure arai713 and AnaghaRaoAMD both flagged.
    This checks the two agree. It is a cheap equality on a cache-miss path, and
    a mismatch is a programming error in this module, not a user input error.
    """
    key_arch = cache_key[1] if len(cache_key) > 1 else None
    if key_arch != arch:
        raise AssertionError(
            f"{who}: cache key was built for arch {key_arch!r} but the caller "
            f"passed {arch!r}. The key and the compiled kernel must come from "
            f"one arch authority; pass the same arch used to build the key."
        )


def _tiled_cache_key(problem: UnifiedAttentionProblem, arch: str) -> Tuple:
    """Compute the tiled-2D cache key WITHOUT building the spec dataclass.

    On the hot path (every launch) we just need a hashable tuple to
    look up the cached launcher. Building a full ``UnifiedAttention2DTiledSpec``
    dataclass (17 fields, frozen=True validation) adds a host cost per launch
    that is material next to a short decode kernel. The spec is only built
    on cache miss (first launch per shape) inside ``_get_2d_launcher``.

    Note: this MUST match the spec-derived key. The key carries static problem
    fields plus the RESOLVED output of every selector the builder consults, and
    no raw dynamic shape field (``num_seqs``, ``total_q``, ``max_seqlen_q``,
    ``max_seqlen_k``). A raw field compiles one binary per value; a selector
    missing from the key lets two shapes that build different kernels share
    one cache slot. ``num_seqs`` reaches IR only through
    ``_binary_search_iters``, and not at all in a body that searches at runtime
    (``_searches_at_runtime``). Launch values that scale with the shape (the
    grid) are keyed separately through ``_shape_key``. When adding a
    selector to ``_tiled_spec_from_problem``, add its resolved output here;
    ``test_attention_tiled_cache_key.py`` sweeps the selector thresholds and
    fails wherever key equality and built-spec equality disagree.
    """
    # Resolved once and reused by the predicates below that would otherwise walk
    # the same selectors again. Those predicates size against the generic 2D
    # warp count, so they only take it when that is the count keyed here.
    fp16_flash = _enable_gfx942_fp16_flash(problem, arch)
    num_warps_2d = None if fp16_flash else _select_2d_num_warps(problem, arch)
    tile_size = _select_2d_tile_size(problem, arch)
    block_m_per_warp = _select_2d_block_m_per_warp(problem, arch)
    # gfx950 schedule tail of `_spec_gfx950_generic`. Both flags are false
    # outside the single-batch cohort (num_seqs == 1), so skip them there. Keyed
    # as None when both are off, because the cohort itself does not change the
    # kernel and a runtime batch search must not split ns=1 from ns>1 on it.
    single_batch_sched = None
    single_batch_combo = _enable_single_batch_combo(problem, arch)
    # The interleave flag implies the single-batch combo, so it is False outside it.
    interleave = False
    if single_batch_combo:
        interleave = _enable_softmax_mfma_interleave(problem, arch)
        flags = (
            interleave,
            _enable_k_single_buffer(
                problem,
                arch,
                num_warps=num_warps_2d,
                block_m_per_warp=block_m_per_warp,
                tile_size=tile_size,
            ),
        )
        single_batch_sched = flags if any(flags) else None
    # Selector outputs the key carries and `_enable_2d_exp2_fast` reads too: one
    # resolution each on the per-launch path.
    d256_fast = _d256_gfx950_fast(problem, arch)
    combo_2d = _enable_combo_2d(problem, arch)
    register_pv = _enable_register_pv(problem, arch)
    i64_kv_addr = _enable_i64_kv_addr(problem)
    key = (
        "tiled",
        arch,
        None if _searches_at_runtime(arch, "2d") else _binary_search_iters(problem),
        _heads_key(problem, arch, "2d"),
        problem.head_size,
        problem.block_size,
        problem.dtype,
        _window_key(problem, arch, "2d"),
        bool(problem.use_sinks),
        bool(problem.softcap > 0),
        bool(problem.use_alibi),
        bool(problem.use_qq_bias),
        bool(problem.use_additive_bias),
        (_select_gfx942_flash_num_warps(problem, arch) if fp16_flash else num_warps_2d),
        _kv_storage_dtype(problem),
        tile_size,
        _select_2d_waves_per_eu(problem, arch),
        block_m_per_warp,
        # Layer-2 override marker: flips the key exactly when the D256 gfx950
        # codegen override applies in `_tiled_spec_from_problem`, so the key stays
        # faithful to the built kernel (key === built kernel) without duplicating
        # the override's flags here. The override is a hand-pinned exception that
        # deliberately lives ABOVE the autotuner-regenerable `_enable_*` helpers
        # below; keying on the predicate (not the flags) keeps that layering.
        d256_fast,
        # Selects the distinct natural-QK 4-warp GQA builder (build_gfx942_4warp_gqa)
        # in `_get_2d_launcher`; keyed so its HSACO never shares a cache slot with
        # the default gfx942 builder for the same geometry.
        _gfx942_4warp_fast(problem, arch),
        _enable_mfma_32x32(problem, arch),
        _enable_transposed_qk_32x32(problem, arch),
        _enable_transposed_half_local_pv(problem, arch),
        # Transposed-softmax VALU sub-flags + V-prefetch schedule. These
        # vary with max_seqlen_q within the single-batch cohort independently of
        # num_warps/wpe/tile, so they MUST be in the key to avoid a launcher
        # collision between two seqlens that share the same geometry but differ
        # on the V schedule (e.g. S=1500 vs S=2048).
        _enable_transposed_subflags(problem, arch),
        _enable_v_double_buffer(problem, arch),
        _enable_early_v_schedule(problem, arch),
        # The builder derives the scalar-state / mask / skip-qreg / fast-paged-KV
        # spec fields from the combo predicate, which reads max_seqlen_q.
        combo_2d,
        # Bakes the 64/8 head geometry, which the heads entry above does not
        # carry when the counts are kernargs.
        _enable_fast_paged_kv_desc(problem, arch),
        # sched_barrier is implied by _enable_v_double_buffer, which is already
        # in the key above.
        single_batch_sched,
        # Reads max_seqlen_q and max_seqlen_k (the 16 * T threshold). The
        # gfx1250 builder never sets this field, so keying it there would only
        # split identical kernels.
        (
            _enable_fp8_mfma_qk(
                problem, arch, tile_size=tile_size, num_warps=num_warps_2d
            )
            if arch != "gfx1250"
            else None
        ),
        register_pv,
        # The spec's exponential lowering for P and alpha: a different kernel at
        # the same geometry, so a different cache slot.
        _enable_2d_exp2_fast(
            problem,
            arch,
            tile_size=tile_size,
            interleave=interleave,
            single_batch_combo=single_batch_combo,
            combo_2d=combo_2d,
            register_pv=register_pv,
            d256_fast=d256_fast,
            i64_kv_addr=i64_kv_addr,
        ),
        # The spec's interior-tile mask branch: likewise a different kernel.
        _enable_2d_boundary_tile_mask(problem, arch),
        i64_kv_addr,
        _select_2d_compile_backend(problem, arch),
        _enable_gfx942_fp16_flash(problem, arch),
        _enable_gfx942_bf16_flash(problem, arch),
        # What HIPDNN_GFX942_FLASH_WIDE resolves to. fp16 flash takes its warp
        # count (keyed above) and cfvst / K buffering from it; bf16 flash takes
        # only its warp count, and only on the sliced-K ring.
        (
            _gfx942_flash_use_cfvst(problem)
            if fp16_flash
            else (
                _gfx942_flash_wide_setting()
                if _enable_gfx942_bf16_flash(problem, arch)
                and _enable_gfx942_flash_k_sliced_ring(problem, arch)
                else None
            )
        ),
        (
            _gfx942_flash_kv_cache_policy(problem)
            if (
                _enable_gfx942_fp16_flash(problem, arch)
                or _enable_gfx942_bf16_flash(problem, arch)
            )
            else None
        ),
        _enable_gfx942_flash_q_direct(problem, arch),
        _enable_gfx942_flash_mask_limit(problem, arch),
        _enable_gfx942_flash_k_sliced_ring(problem, arch),
        # Ring pipeline depth (fp16 D128 uses depth-2, everything else depth-3):
        # depth-2 and depth-3 are distinct schedules (different slot map / LDS
        # footprint), so the key must distinguish them or two shapes that share the
        # geometry but differ on depth would collide on the same cached launcher.
        # Only meaningful when the ring is active.
        (
            _select_gfx942_flash_ring_depth(problem, arch)
            if _enable_gfx942_flash_k_sliced_ring(problem, arch)
            else None
        ),
        # K slice width, for the same reason as the depth above: it changes
        # k_groups, the K_lds extents and the barrier count, so two widths are
        # different kernels and must not share a cached launcher. Also keeps the
        # HIPDNN_GFX942_K_SLICE_HD override from being masked by a launcher cached
        # under a previous width in the same process.
        (
            _select_gfx942_flash_k_slice_hd(problem)
            if _enable_gfx942_flash_k_sliced_ring(problem, arch)
            else None
        ),
        _enable_gfx942_flash_k_sliced_ldsseq(problem, arch),
        # bf16-wide non-ring geometry knobs: cfvst (HIPDNN_GFX942_BF16_CFVST) and
        # small-tile double-K (HIPDNN_GFX942_D128_SMALLTILE_DK) affect num_warps,
        # use_k_single_buffer, and tile_size in _tiled_spec_from_problem. When the
        # ring is active these are overridden by the ring path and don't need
        # separate key entries (ring geometry is already captured above).
        (
            (
                _gfx942_bf16_wide_geometry(problem, arch),
                _gfx942_bf16_wide_tile_size(problem, arch),
                _gfx942_bf16_wide_use_cfvst(problem),
            )
            if _enable_gfx942_bf16_flash(problem, arch)
            and not _enable_gfx942_flash_k_sliced_ring(problem, arch)
            else None
        ),
    ) + _mask_key(problem)
    if problem.emit_lse:
        # Suffix only when on, so every LSE-off key is unchanged (same as the
        # 3D key). The 4-warp exclusion is already keyed by _gfx942_4warp_fast.
        key = key + ("lse",)
    return key


def _select_2d_waves_per_eu(
    problem: UnifiedAttentionProblem, arch: str
) -> Optional[int]:
    """Choose ``waves_per_eu`` for the tiled 2D kernel.

    Triton's ``select_2d_config`` uses ``waves_per_eu=2`` for every config
    (verified against the aiter Triton reference
    ``aiter/ops/triton/attention/unified_attention.py``).
    We match that: it gives the LLVM backend more VGPR headroom per wave
    (less risk of spill to scratch / LDS) while still meeting the
    occupancy targets (the double-buffered K/V kernel runs at 2-3 WGs/CU
    on gfx950 depending on shape; pushing for wpe=3 was a marginal
    gain on isolated workloads but no consistent gain over the full
    workload spectrum once we A/B'd it against Triton's choice).

    If the problem itself pinned ``waves_per_eu`` (via the public
    ``UnifiedAttentionProblem.waves_per_eu`` field), respect that.
    """
    if arch == "gfx1250":
        return problem.waves_per_eu
    if problem.waves_per_eu is not None:
        return problem.waves_per_eu
    # Single-batch (num_seqs == 1) d128/d64 prefill full-combo cohort
    # (re-tuned by the joint num_warps x schedule sweep): wpe=2 across all
    # seqlens. The prior wpe=3-at-S>=4096 rule REGRESSED the single-batch
    # cohort (d128 S4096: nw=4 wpe=2 = 0.881 vs nw=4 wpe=3 = 0.856). Checked
    # before the combo wpe=4 rule because the single-batch geometry is
    # smaller-grid and prefers fewer waves. (The small-tile lever uses nw=2 + T=32
    # which is 2 WG/CU at wpe=2; wpe=2 is correct for that cohort too.)
    if _enable_single_batch_combo(problem, arch):
        return 2
    # Combo (incl. fp8 combo) wants wpe=4 -- handled below; check it before
    # the generic fp8 wpe=3 rule so fp8 combo prefill gets wpe=4, not 3.
    if _enable_combo_2d(problem, arch):
        return 4
    # FP8 long-prefill specialisation. The sync FP8 dequant path runs
    # extra VALU per iter (cvt_pk_f32_fp8 + scale + cvt_to_bf16 per K/V
    # tile element) which makes the inner loop more VALU-bound than the
    # bf16 path. ``waves_per_eu=3`` reduces the VGPR-per-wave budget so
    # the compiler can schedule more concurrent waves on the same SIMD
    # to hide the extra VALU. Sweep on ``n=16 q=1024 k=4096 fp8 no-sw``
    # (the dominant trace bucket): wpe=3 is clearly faster than wpe=2.
    # For SHORT prefill /
    # decode the VALU pressure is already low so wpe=2 stays better.
    if problem.use_fp8 and problem.max_seqlen_q > 256 and problem.num_seqs >= 2:
        return 3
    # gfx950 full-causal sink prefill: wpe=3 is consistently faster at
    # Sq>=1024 than the shipped wpe=2 (same nw4/mw16/T64 geometry). This cohort
    # was not isolable in the general wpe sweeps above (sinks were unbuildable
    # until recently); the win is sink-specific and reproduced across runs.
    if _enable_gfx950_sink_prefill_wpe3(problem, arch):
        return 3
    # (The transposed-32x32 combo is handled at the top of this function:
    # wpe=4 reaches 4 WG/CU on both the nw4/T64 and nw2/T32 geometries and
    # is a consistent win over wpe=2/3 on the d64 prefill-2D cohort.)
    return 2


def _fp8_qk_loader_fits(
    problem: UnifiedAttentionProblem,
    arch: str,
    *,
    tile_size: int | None = None,
    num_warps: int | None = None,
) -> bool:
    """True iff the async-fp8 K loader can tile the per-iter K bytes.

    The loader exists only in the gfx950 tiled-2D kernel, so the per-lane
    payloads are gfx950's LDS-DMA widths from the attention capability table
    (dwords {1, 3, 4} = {4, 12, 16} bytes; there is no 2-dword form). We need
    one of those per-call payloads to evenly tile ``T*HD`` bytes given
    ``num_warps * 64`` lanes per CTA. ``tile_size`` / ``num_warps`` take the
    already-resolved selector outputs when the caller has them.
    """
    if tile_size is None:
        tile_size = _select_2d_tile_size(problem, arch)
    if num_warps is None:
        num_warps = _select_2d_num_warps(problem, arch)
    tile_bytes = tile_size * problem.head_size
    threads = num_warps * 64
    for dwords in sorted(attn_arch_caps("gfx950").lds_dma_dwords, reverse=True):
        payload = threads * dwords * 4
        if tile_bytes >= payload and tile_bytes % payload == 0:
            return True
    return False


def _enable_fp8_mfma_qk(
    problem: UnifiedAttentionProblem,
    arch: str,
    *,
    tile_size: int | None = None,
    num_warps: int | None = None,
) -> bool:
    """Heuristic: enable the ULP-correct fp8-K-LDS path when it helps.

    The path is bit-identical to the sync-dequant default. The win
    pattern from the production trace:
      - decode / short prefill: wins (loader LDS writes are the
        bottleneck; we save them by storing K as fp8 in LDS).
      - long prefill (many KV iters * many MFMAs), no-SW *and* SW: loses
        (per-MFMA in-register dequant accumulates faster than the
        loader LDS writes we replaced). Measured on an fp8 SW prefill
        cohort (q~8000, k~10000, SW=128): fp8qk=True is slower than
        sync-dequant -- so prefill stays on the sync path.
    Gate on (sliding-window OR ``max_seqlen_k <= 16 * T``) AND a small
    ``max_seqlen_q`` (decode / short prefill), plus the loader fitness
    check.
    """
    if not problem.use_fp8:
        return False
    # The 32x32 combo reads K from LDS at the working dtype (bf16/fp16), so it
    # MUST use the sync-dequant loader (working-dtype K_lds), not this in-LDS-fp8
    # path. Never combine them.
    if _enable_combo_2d(problem, arch):
        return False
    # Large prefill (long per-CTA KV loop) prefers the sync-dequant path
    # regardless of sliding window; the K-in-LDS loader only wins when the
    # KV loop is short (decode / short prefill). Checked before the loader fit
    # because the cache key evaluates this on every fp8 launch.
    if problem.max_seqlen_q > 256:
        return False
    if tile_size is None:
        tile_size = _select_2d_tile_size(problem, arch)
    if not _fp8_qk_loader_fits(problem, arch, tile_size=tile_size, num_warps=num_warps):
        return False
    return problem.sliding_window > 0 or problem.max_seqlen_k <= 16 * tile_size


def _enable_single_batch_combo(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Single-batch (num_seqs == 1) d128/d64 prefill -> full 32x32 combo.

    The combinatorial autotuner proved
    that for SINGLE-BATCH (num_seqs == 1) long prefill the production
    selector was routing d128 and d64 to the legacy 16x16x32 path, which is
    much SLOWER than the full 32x32 transposed "combo" and the combo is
    correctness-equal (winner ``max_abs`` == flash's on every shape; bf16 +
    fp16; S in {1024,2048,4096}).

    The old ``_enable_transposed_qk_32x32`` / ``_select_2d_block_m_per_warp``
    gates only picked mw=32 for ``num_seqs >= 2`` (the docstrings justified
    that with a measurement of the PLAIN transposed path as
    slower at num_seqs == 1). That measurement was of the bare transposed
    path -- the FULL combo (scalar-state + mask-once + mask-limit +
    skip-legacy-qreg + half-local-PV, plus a V prefetch schedule) was never
    built for num_seqs == 1, and it is much FASTER, not slower. So the
    num_seqs >= 2 restriction was stale for the full combo.

    Cohort (matches the autotuner's proven-winner shapes):
      * gfx950 only (the wide-K 32x32 MFMA + transpose reads are gfx950-only;
        gfx942 / RDNA stay on their narrow / flash paths).
      * num_seqs == 1 (single-batch). Multi-batch keeps its existing combo /
        transposed routing.
      * dtype in {bf16, fp16} (the transposed softmax keeps m/l/acc in f32;
        fp16 winners were as accurate as flash).
      * FP8 K/V is admitted without sliding window or sinks: the sync-dequant
        loader stages K/V in LDS at the working dtype, which is what the combo
        reads. The schedule levers the FP8 loader does not wire (K single-buffer,
        early-V, V double-buffer, Q direct-reg) stay off for it.
      * no softcap.
      * ALiBi / QQ bias ARE admitted: the transposed softmax body applies
        them per-score, so biased single-batch prefill takes the combo path
        instead of the fallback.
      * sliding window and sinks: D64 and D128, both dtypes, every block size.
        The narrow 16x16 path they otherwise take is far slower there. The
        no-SW VALU sub-flags auto-disable via _enable_transposed_subflags, and
        sinks take the scalar-state layout (the only one that seeds the sink
        on the right rows).
      * head_size in {64, 128}.
      * max_seqlen_q > 256 (long prefill; decode-class shapes route to the 3D
        split-KV path via ``select_path``, and the autotuner's win starts at
        S=1024 -- short prefill stays on the legacy path where it is a tie).
    """
    if arch != "gfx950":
        return False
    if problem.num_seqs != 1:
        return False
    if problem.dtype not in ("bf16", "fp16"):
        return False
    if problem.softcap > 0:
        return False
    # FP8 K/V rides the combo through the sync-dequant loader (K/V land in LDS
    # at the working dtype), with no sliding window and no sinks.
    if problem.use_fp8 and (problem.sliding_window > 0 or problem.use_sinks):
        return False
    # Sliding window and sinks ride the combo at D64 and D128, both dtypes and
    # every block size: the narrow 16x16 path they otherwise take is far slower
    # there. The no-SW VALU sub-flags auto-disable for SW via
    # _enable_transposed_subflags, and sinks take the scalar-state layout.
    windowed_or_sinks = problem.sliding_window > 0 or problem.use_sinks
    if windowed_or_sinks and problem.head_size not in (64, 128):
        return False
    if problem.head_size not in (64, 128, 192):
        return False
    if problem.max_seqlen_q <= 256:
        return False
    return True


def _enable_v_double_buffer(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Enable the V[i+1] double-buffer prefetch on the single-batch combo.

    SHORT single-batch combo prefill (max_seqlen_q <= 1024) on **d64** stacks
    ``use_v_double_buffer`` on top of the combo: the extra in-flight V prefetch
    hides the V async DMA latency the short KV loop cannot otherwise amortise.
    Bit-identical to the no-flag path (a pure schedule rewrite); the spec
    validator allows it on the bf16/fp16 no-FP8 combo.

    **d128: V double-buffer is a NET DRAG and is OFF.** The joint num_warps x
    schedule sweep found that on d128 removing the prefetch moves it from
    behind flash to ahead of it even at nw=1, and the actual win path is nw=2
    with NO V prefetch, further ahead of flash (the earlier small "win"
    measured the prefetch against an already
    occupancy-starved nw=1 baseline). Turning vdbuf off for d128 also
    auto-disables the lever-3 ``use_sched_barrier`` (it gates on this
    predicate), which was only patching the symptom of the unwanted prefetch.
    (The small-tile lever keeps d128 vdbuf OFF too: its 2-WG/CU LDS budget = K_lds[2]
    24 KB + V_lds[1] 8 KB; a V[i+1] prefetch would re-inflate LDS and drop back
    to 1 WG/CU.)

    LONG prefill (>=2048) gets NO V double-buffer regardless of head_size: the
    extra prefetch REGRESSES long prefill (the long KV loop already hides V
    latency). d64 long uses ``use_early_v_schedule`` instead (mutually
    exclusive).
    """
    if not _enable_single_batch_combo(problem, arch):
        return False
    # The FP8 sync-dequant loader has no in-flight V DMA to prefetch.
    if problem.use_fp8:
        return False
    if _enable_early_v_schedule(problem, arch):
        return False
    # d128: vdbuf is a net drag (see docstring) -- OFF; the nw=2 / no-prefetch
    # path is the winner. This also auto-disables sched_barrier. d192 follows
    # d128.
    if problem.head_size != 64:
        return False
    return problem.max_seqlen_q <= 1024


def _enable_sched_barrier(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Enable the lever-3 sched_barrier fence (CK-Tile-derived).

    A ``__builtin_amdgcn_sched_barrier`` is placed between the QK MFMA cluster
    and the post-QK async prefetch issue so the LLVM post-RA scheduler keeps the
    QK MFMAs packed instead of interleaving the next-tile ``buffer_load_lds``
    into the MFMA window. Bit-identical numerics (pure scheduler hint).

    Same-session A/B on gfx950 (LLVM backend):
      * SINGLE-BATCH d128 S<=1024 (num_warps==1 + V-double-buffer): markedly
        faster on bf16 AND fp16, closing most of the gap to flash. The lone
        resident wave cannot hide the prefetch-in-MFMA-window cost, so packing
        the MFMAs is the dominant lever. ON.
      * num_warps>=2 d128 (S>=2048): REGRESSES slightly (more ILP, the fence
        over-constrains the scheduler) -> OFF.

    Scoped to exactly the V-double-buffer cohort (single-batch combo,
    max_seqlen_q <= 1024) where num_warps==1: ``_enable_v_double_buffer`` already
    pins that cohort, so reuse it. Restricted to d128 (the measured win); d64
    short single-batch combo uses num_warps==4 (BLOCK_M=128, ample ILP), where
    the fence is the over-constrained num_warps>=2 regime, so leave it OFF.
    """
    # Head size first: it is a field read, the V-schedule walk is not.
    if problem.head_size != 128:
        return False
    return _enable_v_double_buffer(problem, arch)


def _enable_early_v_schedule(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Enable the early-V issue schedule on the single-batch combo.

    LONG d64 single-batch combo prefill (head_size == 64, max_seqlen_q >= 2048)
    issues the V load earlier in the iteration so the long KV loop overlaps the
    V DMA with the QK MFMA + softmax window. Bit-identical to the no-flag path.

    Scoped to d64-LONG by same-session ablation (gfx950 LLVM):
      * d64 GQA-8 S2048: T128 + early-V is the best (ahead of T128 and T64
        without it) -> ON for d64 long.
      * d128 S2048/S4096: early-V REGRESSES (e.g. fp16 S2048, clearly slower
        than without it) -> OFF; d128 long gets no V schedule flag.
    """
    if not _enable_single_batch_combo(problem, arch):
        return False
    # The FP8 sync-dequant loader has no async V issue to move earlier.
    if problem.use_fp8:
        return False
    return problem.head_size == 64 and problem.max_seqlen_q >= 2048


def _enable_mfma_32x32(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Enable the in-kernel 32x32x16 migration on shapes where it wins.

    The transposed 32x32 path (``use_mfma_32x32=True`` +
    ``use_transposed_qk_32x32=True``) has been parity-validated against the
    default 16x16x32 path across 17 representative shapes (bf16 long /
    short prefill, multi-batch, sliding-window, GQA, hd64/128/256,
    decode). Measured against default (gfx950, bf16):

      * multi-batch prefill (num_seqs >= 2, max_seqlen_q >= 256): faster on
        hd64 and hd128
      * single-batch long prefill (num_seqs == 1): slower
      * decode / very short prefill: about the same

    The win pattern is driven by the softmax: the transposed layout
    reduces K-reduce work from 5 stages of intra-32-lane butterfly to a
    single cross-half xor, and amortises that win across the multi-CTA
    parallelism that multi-batch shapes provide. Single-batch prefill
    has fewer CTAs to absorb the (still-present) PV scalar-V-load and
    PT cross-half xor overhead.

    The non-transposed 32x32 path is currently slower than default on
    every shape we tested (its PV uses P_lds with the standard
    ds_read_tr16 V reader but pays the higher register pressure), so we
    only enable mfma_32x32 in conjunction with the transposed flag.
    """
    return _enable_transposed_qk_32x32(problem, arch)


def _enable_transposed_qk_32x32(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Heuristic for the transposed-K layout.

    The transposed path requires ``block_m_per_warp == 32`` (the M32N32K16
    MFMA shape) so the conditions here MUST be a strict subset of the
    ``_select_2d_block_m_per_warp`` conditions that pick ``mw=32``. The
    multi-batch branch requires ``max_seqlen_q > 256 AND num_seqs >= 2 AND
    not (sw > 0 AND not use_fp8)``; the single-batch combo branch
    (``_enable_single_batch_combo``) requires ``num_seqs == 1 AND
    max_seqlen_q > 256`` for d64/d128 no-SW no-FP8. Adding extra gates
    beyond those silently breaks the post-init validation in the spec
    dataclass.

    **Single-batch (num_seqs == 1) update:** the combinatorial
    autotuner proved the FULL combo is much FASTER than the legacy
    16x16x32 path for single-batch d128/d64 long prefill (and
    correctness-equal). The old gate refused num_seqs == 1 based on a
    measurement of the bare transposed path (slower); that was stale for
    the full combo, so ``_enable_single_batch_combo`` now short-circuits to
    True here for that cohort.

    Beyond the mw=32 prereq we gate on:

      * dtype in {bf16, fp16} (the transposed softmax/PV path is dtype-
        generic -- it casts the f32 softmax probabilities to the working
        dtype at the MFMA boundary and keeps m/l/acc in f32, so fp16 gets
        the same fp32-accumulated online softmax bf16 does; the legacy
        16x16 path it replaces lost accuracy on long-KV d128 fp16). The
        fp8 K/V cache path still uses the default kernel.
      * no FP8 K/V (transposed path doesn't dequant K/V from fp8 yet)
      * head_size in {64, 128} (hd=256 not benchmarked yet)
      * no softcap / sinks (not wired into transposed softmax yet)
      * ALiBi / QQ bias ARE admitted: ``_enable_combo_2d`` and
        ``_enable_single_batch_combo`` short-circuit to True for biased
        problems, routing them onto the transposed path (whose softmax body
        applies bias per-score). Only softcap/sinks stay excluded below.

    The validated ``_enable_combo_2d`` family is a superset that DOES wire
    sinks (and sliding window) through the transposed softmax, so it
    short-circuits to True here.

    The transposed/wide-K stack (``use_mfma_32x32`` + the gfx950 transpose
    reads) is gfx950-only: the gfx942 spec validator rejects ``use_mfma_32x32``
    and its dependents outright (on gfx942 this heuristic firing always built
    an invalid spec). Gate the whole thing to gfx950 so gfx942 (and any other
    arch) stays on its narrow 16x16x16 / flash path.
    """
    if arch != "gfx950":
        return False
    if _enable_combo_2d(problem, arch):
        return True
    # Single-batch d128/d64 prefill full-combo cohort. This is the
    # routing fix: num_seqs == 1 now gets the 32x32 transposed combo.
    if _enable_single_batch_combo(problem, arch):
        return True
    if problem.dtype not in ("bf16", "fp16"):
        return False
    if problem.use_fp8:
        return False
    # Only softcap/sinks gated here — alibi/qq_bias are handled by the
    # transposed softmax body, so do NOT add them to this check.
    if problem.softcap > 0 or problem.use_sinks:
        return False
    if problem.head_size not in (64, 128):
        return False
    # Must match _select_2d_block_m_per_warp's mw=32 conditions exactly.
    multi_batch = problem.max_seqlen_q > 256 and problem.num_seqs >= 2
    single_seq_hd64 = (
        problem.head_size == 64
        and problem.block_size == 16
        and problem.num_seqs <= 1
        and problem.num_queries_per_kv >= 4
        and problem.max_seqlen_q > 768
    )
    if not (multi_batch or single_seq_hd64):
        return False
    if problem.sliding_window > 0 and not problem.use_fp8:
        return False
    return True


def _enable_gfx942_small_q_narrow(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Small/medium gfx942 prefill -> light narrow geometry, not the heavy ring.

    A graph-timed exhaustive sweep (loser_sweep.py) showed that for short
    contexts (``max_seqlen_q <= 768``) a LIGHT narrow-atom geometry --
    16x16x16, ``num_warps`` 1 (MHA) / 2 (GQA), ``block_m_per_warp=16``, T=64 --
    beats both the sliced-K ring AND Torch on every D64/D128 fp16+bf16 shape
    (e.g. D64 S64, D128 GQA S512). The ring's prelude (256 threads,
    3-slot K staging, Q-direct, mask-limit, mw=32) is pure overhead when the KV
    loop is only 1-2 tiles; it only amortises for long context, where it stays
    the default. Decode (q==1) routes to the 3D path, so it is excluded here.
    """
    return (
        arch == "gfx942"
        and problem.dtype in ("fp16", "bf16")
        and not problem.use_fp8
        and problem.head_size in (64, 128)
        and 1 < problem.max_seqlen_q <= 768
        and problem.sliding_window == 0
        and not problem.use_sinks
        and problem.softcap == 0
        and not _has_score_bias(problem)
    )


def _enable_gfx942_sink_prefill_tuned(
    problem: UnifiedAttentionProblem, arch: str
) -> bool:
    """gfx942 full-causal bf16 attention-sink prefill -> nw2/mw16/T32 + register_pv.

    GPU-verified faster than the shipped nw4/mw32 config, bit-exact
    (max_abs=0), holding under batch. Full-causal only: register_pv is full-mask
    (v1 rejects sliding_window), and SWA gains are a wash at long context. Decode
    (q==1) routes to the 3D path, so it is excluded here.
    """
    return (
        arch == "gfx942"
        and problem.dtype == "bf16"
        and not problem.use_fp8
        and problem.head_size == 64
        and problem.block_size == 16
        and problem.num_seqs <= 1
        and problem.max_seqlen_q > 1
        and problem.use_sinks
        and problem.sliding_window == 0
        and problem.softcap == 0
        and not _has_score_bias(problem)
    )


def _enable_gfx950_sink_prefill_wpe3(
    problem: UnifiedAttentionProblem, arch: str
) -> bool:
    """gfx950 full-causal bf16/fp16 attention-sink prefill -> waves_per_eu=3.

    Same-run A/B on gfx950 vs the shipped nw4/mw16/T64 config (waves_per_eu is
    the only difference): faster at S1024, S2048 and S4096, more so at longer
    sequences, reproduced across two runs. waves_per_eu is a pure AMDGPU occupancy hint (kernel
    attribute only, no compute change), so output is bit-identical. Full-causal
    only: SWA showed inconsistent run-to-run results at long context. Decode
    (q==1) routes to the 3D path, so it is excluded here.
    """
    return (
        arch == "gfx950"
        and problem.dtype in ("bf16", "fp16")
        and not problem.use_fp8
        and problem.head_size == 64
        and problem.block_size == 16
        and problem.num_seqs <= 1
        and problem.max_seqlen_q > 1
        and problem.use_sinks
        and problem.sliding_window == 0
        and problem.softcap == 0
        and not _has_score_bias(problem)
    )


def _enable_gfx942_fp16_flash(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Gate the gfx942 fp16 transposed-x8 attention family.

    The baseline L4 geometry is transposed-x8 + K single-buffer (WG=64). The
    production provider defaults D128 to wide4 (WG=256). D64 uses the same
    gfx942-legal 32x32x8 atom plus cfvst stack; measured on gfx942 it is
    clearly faster at S2048 D64 with identical correctness.
    """
    return (
        arch == "gfx942"
        and problem.head_size in (64, 128)
        and problem.dtype == "fp16"
        and not problem.use_fp8
        # D128 sliding-window prefill rides the non-ring wide flash
        # path (fp32 online softmax). SW mask + windowed KV-skip already live in
        # the emitter; the sliced-K ring is forced off for D128 SW (see
        # _enable_gfx942_flash_k_sliced_ring), so no ring/SW composition.
        and (problem.sliding_window == 0 or problem.head_size == 128)
        and not problem.use_sinks
        and problem.softcap == 0
        and not _has_score_bias(problem)
        # For GQA (num_queries_per_kv > 1) the light narrow path wins at short
        # context because the ring overhead is not amortised over a 1-2-tile KV
        # loop. For MHA (num_queries_per_kv == 1) the narrow path is pathologically
        # slow at S512 (3.5 TF); the dense pipe cures it (57-63 TF) so skip the
        # narrow carve-out and let the flash path handle MHA at all seqlens.
        and not (
            _enable_gfx942_small_q_narrow(problem, arch)
            and problem.num_queries_per_kv > 1
        )
    )


def _enable_gfx942_bf16_flash(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Gate the gfx942 **bf16** wide-K (32x32x8) transposed flash path.

    The wide bf16 MFMA atom that is actually legal on CDNA3/gfx942 is the K=8
    ``mfma_f32_32x32x8_bf16`` (the ``.1k`` intrinsic ->
    ``v_mfma_f32_32x32x8_bf16``; selectable on ROCm 7.2 gfx942). The K=16
    ``mfma_f32_32x32x16_bf16`` advertised by the catalog is in fact CDNA4/gfx950-
    only -- the gfx942 backend ``Cannot select`` it -- so bf16 wide flash uses the
    SAME 32x32x8 path the fp16 flash family uses, just with the bf16 atom.

    The transposed 32x32 orientation feeds QK from strided LDS + a register P^T
    operand and PV from ordinary strided LDS reads, so it needs NONE of the
    gfx950-only transpose reads. Routing bf16 prefill onto this wide atom replaces
    the narrow 16x16x16 path (half-rate compute, ~63 KB LDS => 1 WG/CU) with a
    wide path (the transposed PV consumes P from registers, dropping the P_lds
    round-trip), addressing both throughput and occupancy.

    DEFAULT-ON for eligible shapes: small_q_narrow shapes (q<=768) are sent
    to the narrow light path because the bf16 D128 ring is not yet validated
    in the kernel generator (D128 ring produces wrong results; D64 ring is
    correct but insufficient to amortise the ring overhead at short context).
    The fp16 flash path (``use_mfma_32x32x8``) is unaffected and takes
    precedence for fp16.
    """
    return (
        arch == "gfx942"
        and problem.head_size in (64, 128, 192)
        and problem.dtype == "bf16"
        and not problem.use_fp8
        # D128 sliding-window prefill rides the non-ring wide flash
        # path (fp32 online softmax); SW mask + KV-skip already in the emitter.
        and (problem.sliding_window == 0 or problem.head_size == 128)
        and not problem.use_sinks
        and problem.softcap == 0
        and not _has_score_bias(problem)
        # Prefill only (the wide 32x32 atom processes a 32-row M tile; decode
        # q=1 has no rows to fill and routes to the 3D split-KV / narrow path).
        and problem.max_seqlen_q > 1
        # Unlike fp16 (which has a working ring for MHA short-context), bf16
        # D128 ring is not yet validated. Send all small_q_narrow shapes —
        # both GQA and MHA — to the narrow light path until D128 bf16 ring
        # is fixed in the kernel generator.
        and not _enable_gfx942_small_q_narrow(problem, arch)
    )


def _gfx942_bf16_wide_use_cfvst(problem: UnifiedAttentionProblem) -> bool:
    """Enable the conflict-free V store (cfvst) on the gfx942 bf16 wide path.

    The fp16 transposed-x8 flash family feeds the PV B-operand (V^T) through a
    conflict-free LDS layout: V is stored TRANSPOSED ``[HD, T+pad]`` via an
    in-register 2x2 ``perm_b32`` transpose + one contiguous ``ds_write``, then
    read with a wide bank-spread ``ds_read_b64`` (vs the naive 4x strided
    ``ds_read_u16`` that collapses 32 lanes onto one bank set). This is
    byte-size driven, not fp16-specific (bf16 is also 2 bytes, the perm_b32
    transpose works on raw i32 words, and the K=8 32x32x8 atom is gfx942-legal
    for bf16), so it ports unchanged to bf16.

    Measured (gfx942, graph, same-session steady state, median of several
    runs): cfvst is a small consistent win on D64 at S1024, S2048 and S4096.
    On D128 cfvst-only cannot fit the nw=4/BLOCK_M=128 geometry within the
    64 KB LDS cap (it needs the sliced-K ring to fit, and the ring's per-slice
    sync overhead is NOT amortised by the bf16 K=8 atom on this path -- it
    regressed every config that compiled), so D128 stays on the naive-V wide
    geometry. So cfvst is enabled for D64 prefill only.

    OPT-IN: only fires under HIPDNN_GFX942_BF16_WIDE (the caller already gated
    that). HIPDNN_GFX942_BF16_CFVST=0 forces the legacy naive-V feed for A/B.
    """
    env = __import__("os").environ.get("HIPDNN_GFX942_BF16_CFVST", "").strip().lower()
    if env in ("0", "off", "disable", "disabled", "no", "false"):
        return False
    # D64 prefill only (the measured win); D128 nw=4 cfvst overflows LDS and the
    # ring that would make it fit regresses. q==1 routes to the 3D/narrow path.
    return problem.head_size == 64 and problem.max_seqlen_q > 1


def _gfx942_bf16_wide_geometry(
    problem: UnifiedAttentionProblem, arch: str
) -> Tuple[int, bool]:
    """(num_warps, use_k_single_buffer) for the gfx942 bf16 wide-K path.

    D64: nw=4 (BLOCK_M=128). With cfvst (the default; see
    _gfx942_bf16_wide_use_cfvst) the conflict-free transposed V_lds replaces the
    naive strided-V feed; K stays double-buffered (single_buffer=False).
    D128: nw=2 (BLOCK_M=64 == T=64) + K single-buffer; the nw=4 double-buffered
    form is 80 KB (> 64 KB cap), so D128 trades the second K buffer + half the
    BLOCK_M to land at 48 KB. K single-buffer requires BLOCK_M <= tile_size.
    cfvst is not enabled on D128 (it needs nw=4, which only fits with the
    sliced-K ring, and the ring regressed -- see _gfx942_bf16_wide_use_cfvst).
    """
    # D192 takes the D128 geometry: its nw=4 double-buffered form exceeds the
    # 64 KB LDS cap as well.
    if problem.head_size in (128, 192):
        # gfx942 bf16 D128 small-tile double-K (synthesized from the gfx942
        # prefill campaign; ex-T2). At T=32 (BLOCK_M = nw*32 = 64) the K_lds
        # DOUBLE buffer is 2*32*128*2 = 16 KB + V 8 KB = 24 KB -> still 2 WG/CU,
        # so restore the K double-buffer (single_k=False) instead of the T=64
        # K-single-buffer. Same-session MEASURED on gfx942: xflash is markedly
        # faster than the shipped T=64 single-K baseline (and closer to torch
        # FLASH) on bf16 D128 S1024/S2048/S4096, occupancy unchanged at
        # 2 WG/CU (the win is K-double-buffer prefetch overlap, not occupancy --
        # matches the CK Tile ground truth that D128 is already 2 WG/CU and the
        # gap is inner-loop scheduling). Default-ON for the bf16 D128 prefill
        # cohort with a paged cache block_size==32; env escape
        # HIPDNN_GFX942_D128_SMALLTILE_DK=0 reverts to the shipped config. T=32
        # is an EXISTING tile_size value so the per-spec emit is byte-identical
        # (C-twin parity GREEN); only the selector routing changes.
        if _enable_gfx942_d128_smalltile_doublek(problem, arch):
            return 2, False
        # K-single requires block_m <= tile_size (Q aliases the lone K slot).
        # Derive block_m from the nw this branch returns so a later nw bump can't
        # silently stale the guard (the exact hazard this fix addresses); mw=32 is
        # the 32x32x8 transposed MFMA's fixed M-per-warp, pinned at the
        # supports_tiled_2d / _tiled_spec_from_problem call sites.
        nw = 2
        block_m = nw * 32
        return nw, block_m <= _gfx942_bf16_wide_tile_size(problem, arch)
    return 4, False


def _gfx942_bf16_wide_tile_size(problem: UnifiedAttentionProblem, arch: str) -> int:
    """tile_size (T) for the gfx942 bf16 wide-K path. Default T=64; the D128
    small-tile double-K lever halves D128 to T=block_size(==32) to restore the
    K double-buffer prefetch at the same 2 WG/CU. T=32 is an EXISTING tile_size
    value -> per-spec EMIT byte-identical; this is a pure ROUTING change."""
    if _enable_gfx942_d128_smalltile_doublek(problem, arch):
        return problem.block_size
    return 64


def _enable_gfx942_d128_smalltile_doublek(
    problem: UnifiedAttentionProblem,
    arch: str,
) -> bool:
    """gfx942 bf16 D128 small-tile (T=32) double-K geometry.

    DEFAULT-ON for the gfx942 bf16 D128 prefill cohort with a paged cache
    block_size==32 (T=32 must be a multiple of block_size). Env escape
    HIPDNN_GFX942_D128_SMALLTILE_DK in {0,off,...} disables and reverts to the
    shipped T=64 K-single-buffer config (byte-identical OFF path). T=32 is an
    EXISTING tile_size value so the per-spec emit is byte-identical; only the
    selector routing changes. Restricted to the bf16 wide path (D128); fp16
    keeps its sliced-K ring (small-tile regressed fp16 prefill)."""
    env = (
        __import__("os")
        .environ.get("HIPDNN_GFX942_D128_SMALLTILE_DK", "")
        .strip()
        .lower()
    )
    if env in ("0", "off", "disable", "disabled", "no", "false"):
        return False
    if arch != "gfx942":
        return False
    if problem.head_size != 128:
        return False
    if problem.block_size != 32:
        return False
    return _enable_gfx942_bf16_flash(problem, arch)


def _enable_gfx942_d128_fp16_flash(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """D128 subset used by the legacy L4 geometry helpers."""
    return _enable_gfx942_fp16_flash(problem, arch) and problem.head_size == 128


def _gfx942_flash_wide_setting() -> int:
    env = __import__("os").environ.get("HIPDNN_GFX942_FLASH_WIDE", "").strip().lower()
    if env in ("0", "off", "disable", "disabled", "no", "false"):
        return 0
    if env in ("2", "4"):
        return int(env)
    return 4


def _select_gfx942_flash_num_warps(problem: UnifiedAttentionProblem, arch: str) -> int:
    """Single source of truth for the gfx942 flash num_warps, for BOTH dtypes.

    Mirrors attention_spec_builder._tiled_spec_from_problem so the launch-meta
    grid/block matches the geometry the launcher actually builds:
      * ring active (fp16, or bf16 D64/D128 prefill): the wide sliced-K ring
        geometry -> _gfx942_flash_wide_setting() (nw=4 by default; 2 via
        HIPDNN_GFX942_FLASH_WIDE). A 0/disabled setting turns the ring off and
        selects the L4 (WG=64) fallback, i.e. num_warps=1 for fp16.
      * bf16 without the ring: the legacy bf16-wide geometry (nw=2, or the
        smalltile double-K nw).
    D64 and D128 prefill share the wide (num_warps=4) sliced-K ring path (the ring
    superseded the prior D64 nw2/single-buffer config: faster, beats Torch
    at S2048). See _enable_gfx942_flash_k_sliced_ring.
    """
    # D128 sliding-window prefill runs non-ring; at nw=4 the wide
    # non-ring D128 tile overflows the 64 KB LDS cap (nw=4 only fits with the
    # sliced-K ring). Use nw=2 (the bf16 non-ring geometry) for both dtypes.
    if problem.head_size == 128 and problem.sliding_window > 0:
        return 2
    if _enable_gfx942_bf16_flash(
        problem, arch
    ) and not _enable_gfx942_flash_k_sliced_ring(problem, arch):
        nw, _ = _gfx942_bf16_wide_geometry(problem, arch)
        return nw
    wide = _gfx942_flash_wide_setting()
    return wide if wide in (2, 4) else 1


def _gfx942_flash_use_cfvst(problem: UnifiedAttentionProblem) -> bool:
    # cfvst (conflict-free V store) is required by the ring and used by both
    # D64 and D128 prefill under the wide ring geometry.
    # cfvst requires the nw=4 wide geometry, which D128 SW cannot use
    # (see _select_gfx942_flash_num_warps). Disable cfvst for D128 SW.
    if problem.head_size == 128 and problem.sliding_window > 0:
        return False
    return _gfx942_flash_wide_setting() in (2, 4)


def _gfx942_flash_use_single_buffer(problem: UnifiedAttentionProblem) -> bool:
    # Ring (D64/D128 prefill) stages K in a 3-slot ring, not single/double buffer.
    return not _gfx942_flash_use_cfvst(problem)


def _gfx942_flash_kv_cache_policy(problem: UnifiedAttentionProblem) -> str:
    return "all"


def _enable_gfx942_flash_q_direct(problem: UnifiedAttentionProblem, arch: str) -> bool:
    return (
        _enable_gfx942_fp16_flash(problem, arch)
        or _enable_gfx942_bf16_flash(problem, arch)
    ) and problem.head_size == 64


def _enable_gfx942_flash_mask_limit(
    problem: UnifiedAttentionProblem, arch: str
) -> bool:
    if not (
        _enable_gfx942_fp16_flash(problem, arch)
        or _enable_gfx942_bf16_flash(problem, arch)
    ):
        return False
    # D128 SW: the R4_s1mask transposed VALU stack (scalar_state / invariant_hoist
    # / mask_once / mask_limit) collapses or elides the per-element causal compare,
    # which is invalid once a sliding window must be applied. Disable it for SW so
    # the emitter's per-element window mask (dist < sliding_window) runs.
    if problem.sliding_window > 0:
        return False
    # D192 keeps the plain wide flash body: the transposed softmax VALU stack is
    # validated at D64/D128 only.
    if problem.head_size == 192:
        return False
    env = __import__("os").environ.get("HIPDNN_GFX942_FLASH_MLIM", "").strip().lower()
    if env in ("0", "off", "disable", "disabled", "no", "false"):
        return False
    if env in ("1", "on", "enable", "enabled", "yes", "true", "all"):
        return True
    if env in ("d64", "64"):
        return problem.head_size == 64
    if env in ("d128", "128"):
        return problem.head_size == 128
    # Default ON for both D64 and D128. D128 mask-limit regressed on the older
    # T=128 / non-ring hot loop, but the exhaustive sweep (exhaustive_sweep.py)
    # shows it is a small positive on the now-default T=64 sliced-K ring path and
    # is part of the validated best D128 config (T=64+ring+mask-limit), which
    # beats Torch at S2048/S4096. D64 remains a measured win.
    return True


def _enable_gfx942_flash_k_sliced_ring(
    problem: UnifiedAttentionProblem, arch: str
) -> bool:
    # The sliced-K ring stages K in k_slice_hd-wide slices, so
    # k_groups = HD/k_slice_hd and the width is routed per head size (see
    # _select_gfx942_flash_k_slice_hd). D64 is correctness-verified: measured
    # T=64+ring+cfvst+mask-limit (nw4) is faster than the prior D64 best
    # (beats Torch at S2048, ~parity elsewhere). That measurement was taken at the
    # 32-wide slice (k_groups=2); D64 now routes to 16 (k_groups=4), which was
    # re-verified bitwise-identical on device.
    #
    # D128 (k_groups=4) ring history: the default depth-3 kg%3 slot map reuses
    # slot 0 for slice 3, and the reusing DMA was unfenced -> numerically wrong at
    # magnitude (max_abs ~0.5-1.3, both dtypes; study s34). Two independent things
    # fix it: the drain-on-reuse fence (now unconditional in the ring schedule) and
    # the depth-2 ring (ring_depth=2, k%2 -> no slot reuse in the k_groups=4 live
    # set). Routing (see _tiled_spec_from_problem):
    #   * bf16 D128 -> NON-ring. At the production block_size=64 the correct rings
    #     (fenced depth-3 or depth-2) are all slower than the non-ring T=64 flash
    #     path, so bf16 keeps non-ring. (The faster T=32 ring needs block_size=32,
    #     which production never sends for D128 -- latent, not shipped.)
    #   * fp16 D128 -> depth-2 ring (ring_depth=2): correct at magnitude and the
    #     measured best fp16 D128 prefill path (from behind AOTriton flash to
    #     about level with it, by shape).
    if arch == "gfx942" and problem.head_size == 128:
        # D128 sliding-window prefill now routes to the 4-warp kernel
        # (build_gfx942_4warp_gqa via _d128_gfx942_swa_fast / _get_2d_launcher),
        # which owns its builder -- no sliced-K ring. (The non-ring wide flash from
        # the prior PR stays the fallback for SW edge cases the 4-warp excludes.)
        if problem.sliding_window > 0:
            return False
        # bf16 D128 stays off the ring (non-ring T=64 is its bs=64 optimum).
        if _enable_gfx942_bf16_flash(problem, arch):
            return False
        # fp16 D128 takes the (correct) depth-2 ring; fall through to the env/
        # prefill gate below. _select_gfx942_flash_ring_depth pins depth=2.
    if not (
        (
            _enable_gfx942_fp16_flash(problem, arch)
            or _enable_gfx942_bf16_flash(problem, arch)
        )
        and problem.head_size in (64, 128)
    ):
        return False
    # The ring needs the wide cfvst geometry; HIPDNN_GFX942_FLASH_WIDE=0 selects
    # the non-ring L4 fallback, so the ring is off even when forced on.
    if _gfx942_flash_wide_setting() == 0:
        return False
    env = (
        __import__("os").environ.get("HIPDNN_GFX942_K_SLICED_RING", "").strip().lower()
    )
    if env in ("0", "off", "disable", "disabled", "no", "false"):
        return False
    if env in ("1", "on", "enable", "enabled", "yes", "true"):
        return True
    # Default ON for prefill. Decode-ish fp16 normally routes to the 3D split-KV
    # path; keep the rare 2D-decode case on the legacy geometry until validated.
    return problem.max_seqlen_q > 1


def _select_gfx942_flash_ring_depth(problem: UnifiedAttentionProblem, arch: str) -> int:
    """Ring pipeline depth for the gfx942 sliced-K ring.

    D128 fp16 uses depth-2 (k%2 slot map -> no reuse in the k_groups=4 live set;
    lower LDS/occupancy pressure -- the measured best fp16 D128 prefill path).
    Everything else (D64, both dtypes) keeps the depth-3 ring. Only meaningful
    when the ring is active."""
    if (
        arch == "gfx942"
        and problem.head_size == 128
        and _enable_gfx942_fp16_flash(problem, arch)
    ):
        return 2
    return 3


# Widths the ring schedule can legally take: they must divide both head size in
# use (64 and 128) and the 8-element QK k-step. 8 is the floor -- below it
# ``k_steps_per_group`` floors to zero and a slice emits no MFMA.
_GFX942_K_SLICE_HD_CHOICES = (8, 16, 32, 64)


def _select_gfx942_flash_k_slice_hd(problem: UnifiedAttentionProblem) -> int:
    """K slice width (head-dim elements) for the gfx942 sliced-K ring.

    The width sets ``k_groups = head_size // width`` and the K_lds row stride,
    which is what the QK read's LDS bank spread follows -- see the ``k_slice_hd``
    spec field. It is a genuine tuning axis: narrowing cuts the bank-conflict
    degree but doubles the per-tile barrier and partial-wait count, so the best
    width is a knee rather than the smallest legal value.

    D64 takes 16 (k_groups=4) and D128 keeps the shipped 32 (k_groups=4). The two
    head sizes land on opposite sides of the trade because the barrier count the
    narrower width buys follows k_groups, not the width: at D64 width 16 reaches
    the same k_groups D128 already runs at, so it halves the conflict degree at a
    group count the schedule is known to carry, while the same step at D128 would
    double it again. Slot reuse and the drain-on-reuse fence are width-independent
    by *derivation* (see the ``k_slice_hd`` field docstring) but not by
    *reachability*, and that distinction is the one schedule change this routing
    makes: at width 32 D64 has ``k_groups=2 < ring_depth=3``, so the slot map never
    wraps and the fence is never emitted at all, while at width 16 ``k_groups=4``,
    slice 3 reuses slot 0 and it fires. ``test_attn_k_slice_hd.py`` pins that.

    ``HIPDNN_GFX942_K_SLICE_HD`` overrides the width for measurement. Only
    meaningful when the ring is active."""
    env = __import__("os").environ.get("HIPDNN_GFX942_K_SLICE_HD", "").strip()
    # isdecimal rather than isdigit: isdigit accepts characters such as
    # superscripts that int() then rejects, turning a typo into a ValueError on
    # the dispatch path.
    if env.isdecimal() and int(env) in _GFX942_K_SLICE_HD_CHOICES:
        width = int(env)
        # Mirror the validator's shape rules, or the env var can turn a supported
        # problem into a hard failure: the feasibility gate answers "supported"
        # before the spec is built, so a rule enforced only in ``__post_init__``
        # surfaces as a late ValueError on the dispatch path rather than as a
        # clean decline back to the default width. The width must divide the head
        # size, and must leave at least two slices. The remaining rule -- a
        # multiple of the QK k-step -- holds for every member of
        # ``_GFX942_K_SLICE_HD_CHOICES``, so it cannot fail here.
        if problem.head_size % width == 0 and problem.head_size // width >= 2:
            return width
    if problem.head_size == 64:
        return 16
    return 32


def _enable_gfx942_flash_k_sliced_ldsseq(
    problem: UnifiedAttentionProblem, arch: str
) -> bool:
    if not _enable_gfx942_flash_k_sliced_ring(problem, arch):
        return False
    # LdsSeq is a depth-3 slot layout (its maps reference slot 2); it is undefined
    # for the depth-2 ring (fp16 D128). Don't enable it there even if the env asks.
    if _select_gfx942_flash_ring_depth(problem, arch) != 3:
        return False
    env = __import__("os").environ.get("HIPDNN_GFX942_K_LDSSEQ", "").strip().lower()
    return env in ("1", "on", "enable", "enabled", "yes", "true", "ck")


def _enable_gfx942_l4(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Compatibility alias: true for the gfx942 D128 fp16 flash/L4 family."""
    return _enable_gfx942_d128_fp16_flash(problem, arch)


def _enable_transposed_half_local_pv(
    problem: UnifiedAttentionProblem, arch: str
) -> bool:
    """Enable the half-local PV optimization for the transposed 32x32 path.

    When the transposed 32x32 kernel is selected, ``use_transposed_half_local_pv``
    rewrites the PV phase so each 32-lane half consumes only P rows it owns,
    avoiding the cross-half ``lane^32`` P fetches. Measured on Qwen3-30B-A3B
    prefill (bf16 hd64, num_seqs=1, q=2048): a clear win on top of plain
    mfma_32x32.

    This is bit-identical to the without-flag path; it is a pure VALU schedule
    rewrite. The existing prod heuristic never enabled it because the original
    transposed-32x32 calibration was done before this opt landed. Enable it
    whenever the transposed-32x32 path itself fires.
    """
    return _enable_transposed_qk_32x32(problem, arch)


def _enable_register_pv(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Enable register-resident P for the existing 16x16x32 2D path.

    P73: enable for ``dtype == "bf16"`` when the gate conditions hold
    (no sinks, no sliding window, no softcap, no alibi, no qq_bias,
    no kv_storage_dtype). The lane-XOR + bit-transpose register
    permutation in ``attention_tiled_2d.py:1020-1078`` is now stable
    enough to flip on for bf16; the f16 path stays disabled until the
    same parity sweep validates it. Other configurations stay on the
    P_LDS publish path.
    """
    if problem.dtype != "bf16":
        return False
    if problem.use_sinks and not _enable_gfx942_sink_prefill_tuned(problem, arch):
        return False
    if problem.sliding_window > 0:
        return False
    if _kv_storage_dtype(problem) is not None:
        return False
    # register-pv v1 does not implement softcap, ALiBi, or QQ-bias paths;
    # the spec __post_init__ enforces this.
    if problem.softcap > 0 or _has_score_bias(problem):
        return False
    # use_register_pv requires the 16x16x32 MFMA path; it conflicts with
    # use_mfma_32x32. When the 32x32 path is selected we leave it disabled
    # (the 32x32 path has its own in-register P pipeline).
    if _enable_mfma_32x32(problem, arch):
        return False
    return True


def _enable_2d_boundary_tile_mask(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Tiled 2D: whether the spec for ``problem`` takes ``use_boundary_tile_mask``.

    The knob tests each KV tile once and masks only the boundary tiles of a
    causal or windowed prefill. It is on only for the kernel bodies an A/B on
    silicon puts ahead as a whole cohort. Only gfx942 has such a body
    (``_enable_gfx942_2d_boundary_tile_mask``); every gfx950 problem resolves off.
    """
    if arch == "gfx942":
        return _enable_gfx942_2d_boundary_tile_mask(problem)
    return False


def _exp2_fast_excluded(
    problem: UnifiedAttentionProblem, i64_kv_addr: Optional[bool] = None
) -> bool:
    """A feature no ``exp2_fast`` cohort of any arch was measured with: softcap,
    ALiBi, QQ bias or additive bias (``_has_score_bias``), FP8 K/V storage, an LSE
    output, a non-default mask and 64-bit KV addressing. ``i64_kv_addr`` is the
    caller's resolution of ``_enable_i64_kv_addr`` when it has one."""
    if i64_kv_addr is None:
        i64_kv_addr = _enable_i64_kv_addr(problem)
    return bool(
        problem.softcap > 0
        or _has_score_bias(problem)
        or problem.use_fp8
        or problem.emit_lse
        or not problem.default_mask
        or i64_kv_addr
    )


def _enable_2d_exp2_fast(
    problem: UnifiedAttentionProblem,
    arch: str,
    *,
    tile_size: Optional[int] = None,
    interleave: Optional[bool] = None,
    single_batch_combo: Optional[bool] = None,
    combo_2d: Optional[bool] = None,
    register_pv: Optional[bool] = None,
    d256_fast: Optional[bool] = None,
    i64_kv_addr: Optional[bool] = None,
) -> bool:
    """Tiled 2D: take P and alpha through the single-instruction ``exp2_fast``.

    gfx942 decides through ``_enable_gfx942_2d_exp2_fast`` (below), which takes no
    resolved selectors. The rest of this docstring describes the gfx950 rule.

    The guarded ``exp2`` only matters for arguments below -126 (results that
    would be f32 denormals); the knob flushes them to zero. That cannot move the
    running sum ``l`` (at least 1 once a key is seen) or an fp16 output (``|V|``
    is at most 65504, so a dropped term ``p * V`` is below 2^-110). For bf16 V
    it drops, per output element, terms below ``2^-126 * |V|``: ``O`` moves by at
    most ``(keys seen) * 2^-126 * max|V|``, which is below 2^-42 for ``|V|`` up
    to 2^64 and 2^20 keys, far past any activation. Precondition of the bf16
    bodies: ``|V| <= 2^64``. It is not a property of every bf16 input: past it
    the knob drops terms with ``p < 2^-126`` that the guarded form keeps, and at
    ``|V|`` near 2^127 with a key more than 126 log2 units below the row max that
    is an O(1) term (the knob gives 0 where the guarded form gives about 1; the
    large-V numeric test pins both on silicon). A caller whose bf16 V can exceed
    the bound keeps the guarded form through an explicit tuning spec, which is
    knob-off unless its knob axis sets the flag. Dense already runs this way. The
    knob is on only for the kernel bodies an A/B on gfx950 silicon (paired and
    interleaved, a numeric gate in every arm) put ahead as a whole cohort. A body
    is a resolved spec family, never a sequence length, so each case below names
    the resolved body it is. 64-bit KV addressing is off everywhere (no measured
    body used it), and a case that names a group size is measured at that group
    only:

      * head size 128, the single-sequence softmax-MFMA interleave body, no
        sinks, at block size 16 or 64, any group size (measured at group sizes
        1, 4, 5, 7, 8 and 16 and ahead at every one, so the group size does not
        define the body):
          - without a window: bf16 at either block size, fp16 at block size 64;
          - with a sliding window: bf16, block size 16, group size 4;
      * head size 64, bf16, group size 8:
          - the no-window, no-sinks transposed combo at tile 64 or 128 (block
            size 32, single and multi-sequence, both compile backends);
          - the single-sequence sink combo at block size 16: tile 64 without a
            window, tile 128 with one;
      * register-resident P, bf16, one-token queries: head size 64 at block 16 /
        tile 32 / group 8, head size 128 at block 64 / tile 128 / group 4, head
        size 256 at block 64 / tile 128 / group 8.

    Off for everything else. Measured and rejected: head size 128 multi-sequence
    prefill (winners and losers share one kernel, so no spec predicate separates
    them) and head size 256 prefill (the knob-on output was not bitwise equal to
    knob-off on ordinary inputs). Not measured, so off: every other body at head
    sizes 64 / 128 / 256 (other block sizes, tiles or group sizes, the 16x16
    P-through-LDS bodies, multi-sequence sink bodies, register-P prefill), fp16
    at block size 16 or with a window, non-default masks, 64-bit KV addressing,
    and any spec with softcap, ALiBi, QQ bias, additive bias, FP8 K/V storage or
    an LSE output.
    """
    if arch == "gfx942":
        return _enable_gfx942_2d_exp2_fast(problem)
    if arch != "gfx950":
        return False
    # The keyword arguments are selector outputs a caller already resolved (the
    # per-launch cache key does); each is computed here only when it is not given.
    if _exp2_fast_excluded(problem, i64_kv_addr):
        return False
    bf16 = problem.dtype == "bf16"
    head_size = problem.head_size
    group = problem.num_queries_per_kv
    windowed = problem.sliding_window != 0
    if head_size == 128 and problem.block_size in (16, 64) and not problem.use_sinks:
        if interleave is None:
            interleave = _enable_softmax_mfma_interleave(problem, arch)
        if interleave:
            if windowed:
                return bf16 and problem.block_size == 16 and group == 4
            return bf16 or problem.block_size == 64
    if not bf16:
        return False
    if tile_size is None:
        tile_size = _select_2d_tile_size(problem, arch)
    if head_size == 64 and group == 8:
        if problem.use_sinks:
            if single_batch_combo is None:
                single_batch_combo = _enable_single_batch_combo(problem, arch)
            if (
                problem.block_size == 16
                and tile_size == (128 if windowed else 64)
                and problem.num_seqs == 1
                and single_batch_combo
            ):
                return True
        elif tile_size in (64, 128) and not windowed:
            if combo_2d is None:
                combo_2d = _enable_combo_2d(problem, arch)
            if combo_2d:
                return True
    register_p_decode = _REGISTER_P_DECODE_BODY.get(head_size)
    if (
        register_p_decode is None
        or problem.max_seqlen_q != 1
        or (problem.block_size, tile_size, group) != register_p_decode
    ):
        return False
    if d256_fast is None:
        d256_fast = _d256_gfx950_fast(problem, arch)
    if d256_fast:
        return False
    if register_pv is None:
        register_pv = _enable_register_pv(problem, arch)
    return register_pv


# (block size, tile size, group size) of the register-P decode bodies
# ``_enable_2d_exp2_fast`` covers, by head size.
_REGISTER_P_DECODE_BODY = {64: (16, 32, 8), 128: (64, 128, 4), 256: (64, 128, 8)}


def _gfx942_2d_body(problem: UnifiedAttentionProblem, arch: str) -> tuple:
    """The gfx942 tiled 2D body the main builder resolves, as a hashable key.

    ``(dtype, head_size, block_size, num_warps, tile_size, block_m_per_warp,
    register_pv, sinks, windowed, flash)``. Every field is the output of the
    selector the spec builder reads for the same spec field (see
    ``_spec_gfx942_bf16_flash``, ``_spec_gfx942_fp16_flash`` and
    ``_base_2d_generic_fields``), never a raw problem shape. ``flash`` is empty
    for the narrow bodies and otherwise names how the wide transposed body stages
    K: ``ring``, ``cfvst`` (conflict-free V store, no ring) or ``k1buf`` (K single
    buffer), with ``plain`` when none of those applies. ``_gfx942_2d_spec_body``
    builds the same key from a built spec.

    Waves per EU and the compile backend are not part of the key:
    ``_enable_gfx942_2d_exp2_fast`` checks them against what every measured body ran
    with. The debug environment overrides ``HIPDNN_GFX942_K_SLICE_HD``,
    ``HIPDNN_GFX942_K_LDSSEQ`` and ``HIPDNN_GFX942_FLASH_MLIM`` change the kernel but
    not the key, so with one set the knob keeps the table's decision for a variant it
    was not measured at (a speed question only). ``HIPDNN_GFX942_FLASH_WIDE`` does
    move the key: it sets the number of waves (``num_warps``) of the ring body.
    """
    windowed = problem.sliding_window > 0
    if _enable_gfx942_bf16_flash(problem, arch):
        if _enable_gfx942_flash_k_sliced_ring(problem, arch):
            num_warps, tile, flash = _gfx942_flash_wide_setting(), 64, "ring"
        else:
            num_warps, single_k = _gfx942_bf16_wide_geometry(problem, arch)
            tile = _gfx942_bf16_wide_tile_size(problem, arch)
            if _gfx942_bf16_wide_use_cfvst(problem):
                flash = "cfvst"
            else:
                flash = "k1buf" if single_k else "plain"
        return (
            problem.dtype,
            problem.head_size,
            problem.block_size,
            num_warps,
            tile,
            32,
            False,
            bool(problem.use_sinks),
            windowed,
            flash,
        )
    if _enable_gfx942_fp16_flash(problem, arch):
        if _enable_gfx942_flash_k_sliced_ring(problem, arch):
            flash = "ring"
        elif _gfx942_flash_use_cfvst(problem):
            flash = "cfvst"
        else:
            flash = "k1buf" if _gfx942_flash_use_single_buffer(problem) else "plain"
        return (
            problem.dtype,
            problem.head_size,
            problem.block_size,
            _select_gfx942_flash_num_warps(problem, arch),
            _select_2d_tile_size(problem, arch),
            _select_2d_block_m_per_warp(problem, arch),
            False,
            bool(problem.use_sinks),
            windowed,
            flash,
        )
    return (
        problem.dtype,
        problem.head_size,
        problem.block_size,
        _select_2d_num_warps(problem, arch),
        _select_2d_tile_size(problem, arch),
        _select_2d_block_m_per_warp(problem, arch),
        _enable_register_pv(problem, arch),
        bool(problem.use_sinks),
        windowed,
        "",
    )


def _gfx942_2d_spec_body(spec) -> tuple:
    """The ``_gfx942_2d_body`` key of a built gfx942 tiled 2D spec, read from its fields.

    The sweep script and the selection tests use it to check that the selectors the
    predicate reads agree with what the spec builders built.
    """
    flash = ""
    if spec.use_mfma_32x32x8 and spec.use_transposed_qk_32x32:
        if spec.use_k_sliced_ring:
            flash = "ring"
        elif spec.use_conflict_free_v_store:
            flash = "cfvst"
        else:
            flash = "k1buf" if spec.use_k_single_buffer else "plain"
    return (
        spec.dtype,
        spec.head_size,
        spec.block_size,
        spec.num_warps,
        spec.tile_size_eff,
        spec.block_m_per_warp,
        spec.use_register_pv,
        spec.use_sinks,
        spec.sliding_window > 0,
        flash,
    )


# Waves per EU every measured body ran at (``_select_2d_waves_per_eu``). A caller
# that pins another value gets a kernel nobody measured, so the knob stays off.
_GFX942_2D_EXP2_FAST_WAVES_PER_EU = 2

# The gfx942 tiled 2D bodies whose ``use_exp2_fast`` default is on, mapped to the
# group sizes (query heads per KV head) they are on at; ``None`` is every group
# size. A body is keyed as ``_gfx942_2d_body`` resolves it. Each entry is a body an
# on-silicon A/B on gfx942 put ahead as a whole cohort at the block size named
# here, with no shape behind; ``benchmarks/gfx942/attention/prefill/exp2_fast_2d_ab.py
# analyze`` prints the entries from the sweep. Bodies that were measured and did not
# qualify, and bodies that were not measured, are absent and stay on the guarded
# exponential.
_GFX942_2D_EXP2_FAST_BODIES = {
    # bf16, head size 128: narrow register-P bodies.
    ("bf16", 128, 16, 2, 64, 16, True, False, False, ""): None,
    ("bf16", 128, 64, 2, 64, 16, True, False, False, ""): None,
    # bf16, head size 128: narrow with sinks, wide transposed with K single buffer.
    ("bf16", 128, 64, 2, 64, 16, False, True, False, ""): (4, 8),
    ("bf16", 128, 16, 2, 64, 32, False, False, False, "k1buf"): (1, 4),
    # bf16, head size 64.
    ("bf16", 64, 64, 1, 64, 32, True, False, False, ""): (8,),
    ("bf16", 64, 16, 2, 16, 16, True, False, False, ""): (8,),
    ("bf16", 64, 32, 2, 32, 16, True, False, False, ""): (8,),
    ("bf16", 64, 16, 2, 32, 16, True, True, False, ""): (8,),
    ("bf16", 64, 16, 4, 16, 32, False, True, False, ""): (8,),
    ("bf16", 64, 16, 4, 16, 32, False, True, True, ""): (8,),
    ("bf16", 64, 16, 4, 16, 32, False, False, True, ""): (4,),
    ("bf16", 64, 16, 4, 64, 32, False, False, False, "ring"): (8,),
    ("bf16", 64, 32, 4, 64, 32, False, False, False, "ring"): (8,),
    # fp16, head size 128.
    ("fp16", 128, 16, 2, 64, 16, False, False, False, ""): (4,),
    ("fp16", 128, 64, 2, 64, 16, False, False, False, ""): None,
    ("fp16", 128, 64, 2, 64, 16, False, True, False, ""): (4, 8),
    ("fp16", 128, 64, 4, 64, 32, False, False, False, "cfvst"): (4,),
    ("fp16", 128, 16, 4, 64, 32, False, False, False, "ring"): (1, 4),
    ("fp16", 128, 64, 4, 64, 32, False, False, False, "ring"): None,
    # fp16, head size 256 and 64.
    ("fp16", 256, 16, 1, 32, 16, False, False, False, ""): (8,),
    ("fp16", 64, 16, 2, 16, 16, False, False, False, ""): (8,),
    ("fp16", 64, 32, 2, 32, 16, False, False, False, ""): (8,),
    ("fp16", 64, 16, 4, 16, 32, False, True, False, ""): (8,),
    ("fp16", 64, 16, 4, 16, 32, False, False, True, ""): (4,),
    ("fp16", 64, 64, 4, 64, 32, False, False, False, "cfvst"): (8,),
    ("fp16", 64, 16, 4, 64, 32, False, False, False, "ring"): (8,),
    ("fp16", 64, 32, 4, 64, 32, False, False, False, "ring"): (8,),
}


def _enable_gfx942_2d_exp2_fast(problem: UnifiedAttentionProblem) -> bool:
    """gfx942 tiled 2D main builder: ``use_exp2_fast`` for the measured bodies.

    On only for a body in ``_GFX942_2D_EXP2_FAST_BODIES`` (at a group size the
    body was measured at, or any group size where the table says so). A body is a
    resolved spec family: the selectors the spec builders read decide it, never a
    sequence length or batch size. Off for 64-bit KV addressing, FP8 K/V storage,
    non-default masks, an LSE output and any spec with softcap, ALiBi, QQ bias or
    additive bias (none of those was measured), for a waves-per-EU pin other than
    the measured value, for an explicit ``hipcc`` backend (every measured shape ran
    the LLVM backend), and for every cohort the 4-wave GQA builder takes: that
    builder shares the main spec's kernel name and emits ``exp2_fast`` on its own,
    so a knob-on spec there would rename a kernel that does not change (the builder
    refuses such a spec in both engines).

    The bf16 rows (13 of the 27) carry the same precondition as the gfx950 bodies
    (see ``_enable_2d_exp2_fast``): bf16 ``|V| <= 2^64``, past which the knob drops
    terms ``p * V`` with ``p < 2^-126``, an O(1) term at ``|V|`` near 2^127 (the knob
    gives 0 where the guarded form gives about 1). The selector does not guard it (a
    guard would drop most measured bodies); a caller whose V can exceed the bound
    launches an explicit tuning spec, which keeps the guarded form. The fp16 rows are
    unaffected.
    """
    arch = "gfx942"
    if (
        _exp2_fast_excluded(problem)
        or _gfx942_4warp_fast(problem, arch)
        or _select_2d_waves_per_eu(problem, arch) != _GFX942_2D_EXP2_FAST_WAVES_PER_EU
        or _select_2d_compile_backend(problem, arch) != "llvm"
    ):
        return False
    groups = _GFX942_2D_EXP2_FAST_BODIES.get(_gfx942_2d_body(problem, arch), ())
    return groups is None or problem.num_queries_per_kv in groups


# The gfx942 tiled 2D bodies whose ``use_boundary_tile_mask`` default is on, mapped to
# the group sizes (query heads per KV head) they are on at. A body is keyed as
# ``_gfx942_2d_body`` resolves it. Each is a body an on-silicon A/B on gfx942 (paired
# and interleaved cycles, a numeric gate in every arm, the kernel's own PMC counters
# checked first) put ahead as a whole cohort, at the block sizes and group sizes
# named here. Bodies that were measured and did not qualify, and bodies that were
# not measured, are absent and keep the always-masked softmax:
#   * the wide transposed K-ring body without a window: bf16 and fp16 at head size
#     64 (block sizes 16 and 32, group size 8), fp16 at head size 128 (block size 16,
#     group sizes 1 and 4), each with its single-sequence and ragged-batch causal
#     prefill;
#   * the head size 256 fp16 sliding-window 16x16 body (block size 16, group size 1),
#     at the window widths named below.
_GFX942_2D_BOUNDARY_TILE_MASK_BODIES = {
    ("bf16", 64, 16, 4, 64, 32, False, False, False, "ring"): (8,),
    ("bf16", 64, 32, 4, 64, 32, False, False, False, "ring"): (8,),
    ("fp16", 64, 16, 4, 64, 32, False, False, False, "ring"): (8,),
    ("fp16", 64, 32, 4, 64, 32, False, False, False, "ring"): (8,),
    ("fp16", 128, 16, 4, 64, 32, False, False, False, "ring"): (1, 4),
    ("fp16", 256, 16, 1, 32, 16, False, False, True, ""): (1,),
}

# The K-ring bodies above were measured with ``use_exp2_fast`` on in both arms, and the
# knob reuses ``_GFX942_2D_EXP2_FAST_WAVES_PER_EU`` as its waves-per-EU pin: a change to
# either exp2_fast default moves this knob onto kernels nobody measured (a test holds
# every knob-on K-ring spec to ``use_exp2_fast``).

# Sliding-window widths the windowed body of ``_GFX942_2D_BOUNDARY_TILE_MASK_BODIES``
# was measured at: a narrow window (at most 256 keys) and a wide one (at least 512).
# A width in between was not measured, so it keeps the always-masked softmax.
_GFX942_2D_BOUNDARY_TILE_MASK_NARROW_WINDOW_MAX = 256
_GFX942_2D_BOUNDARY_TILE_MASK_WIDE_WINDOW_MIN = 512


def _enable_gfx942_2d_boundary_tile_mask(problem: UnifiedAttentionProblem) -> bool:
    """gfx942 tiled 2D main builder: ``use_boundary_tile_mask`` for the measured bodies.

    On only for a body in ``_GFX942_2D_BOUNDARY_TILE_MASK_BODIES`` at a group size it
    was measured at, and for a windowed body only at a measured window width. A body
    is a resolved spec family: the selectors the spec builders read decide it, never
    a sequence length or batch size. Off for 64-bit KV addressing, FP8 K/V storage,
    non-default masks, an LSE output and any spec with softcap, ALiBi, QQ bias or
    additive bias (none of those was measured), for a waves-per-EU pin other than the
    measured value, for an explicit ``hipcc`` backend (every measured shape ran the
    LLVM backend), for every cohort the 4-wave GQA builder takes (those builders
    keep their own mask structure and refuse the knob), and for a pure-decode batch
    (``max_seqlen_q == 1``): the A/B measured prefill shapes only, and a decode
    problem resolves the same bodies with one valid row per q-block, so the saved
    mask work against the per-tile branch was not measured there. The unmeasured
    features are the ones ``_exp2_fast_excluded`` lists; every measured body ran
    with ``use_exp2_fast`` on.
    """
    arch = "gfx942"
    if (
        _exp2_fast_excluded(problem)
        or problem.all_decode
        or _gfx942_4warp_fast(problem, arch)
        or _select_2d_waves_per_eu(problem, arch) != _GFX942_2D_EXP2_FAST_WAVES_PER_EU
        or _select_2d_compile_backend(problem, arch) != "llvm"
    ):
        return False
    window = problem.sliding_window
    if (
        _GFX942_2D_BOUNDARY_TILE_MASK_NARROW_WINDOW_MAX
        < window
        < _GFX942_2D_BOUNDARY_TILE_MASK_WIDE_WINDOW_MIN
    ):
        return False
    groups = _GFX942_2D_BOUNDARY_TILE_MASK_BODIES.get(
        _gfx942_2d_body(problem, arch), ()
    )
    return problem.num_queries_per_kv in groups


def _enable_combo_2d(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """The full transposed-32x32 "combo" stack for the validated 2D family.

    This wires the kernel config that the parity + trace benchmarks proved
    fastest-and-correct for the AITER prefill-2D trace family (d64 / b32 /
    GQA-8) into production: bf16 for the whole cohort, and fp16 only for sink
    prefill (the fp16 win was measured on sinks). The combo stacks, on top of
    ``use_mfma_32x32`` + ``use_transposed_qk_32x32``:

      * ``use_transposed_scalar_state``  (one m/l per lane + broadcast alpha)
      * ``use_transposed_mask_once``     (mask invariants once / KV iter; no-SW)
      * ``use_transposed_half_local_pv`` (avoid cross-half lane^32 P fetches)
      * ``use_mfma32_skip_legacy_qreg``  (drop the dead 16x16 Q gather)
      * ``use_transposed_mask_limit``    (single min() softmax mask; no-SW)
      * ``use_fast_paged_kv_desc``       (fast multi-block KV descriptor)

    Crucially this stack supports attention **sinks** in the transposed
    softmax path (the kernel folds the sink as the per-lane running-max
    init), which the older ``_enable_transposed_qk_32x32`` gate refused.

    Gating mirrors the validated cohort. ``max_seqlen_q > 256`` keeps it on
    chunked-prefill / long-prefill (decode-class shapes prefer the 3D path
    via ``select_path``). The half-local-PV transpose regresses on the
    very-high-num-seq sliding-window tail (per-CTA work shrinks below the
    transpose's fixed overhead), so we hand those back to the plain path.

    gfx950-only: the combo stack is built on the gfx950 wide-K 32x32 MFMA +
    transpose reads, which the gfx942 spec validator rejects. Gate to gfx950
    so gfx942 (and any other arch) never builds the combo spec.
    """

    if arch != "gfx950":
        return False
    # fp16 combo is sink-prefill only (the fp16 widening was measured on sinks);
    # non-sink fp16 stays on its existing path. bf16 admits the whole cohort.
    # Mirror this in the C++ twin.
    if problem.dtype == "fp16":
        if not problem.use_sinks:
            return False
    elif problem.dtype != "bf16":
        return False
    # FP8 KV is supported via the *sync-dequant* loader, which writes the working
    # dtype (bf16/fp16) into K_lds/V_lds (k_scale folded in) -- exactly what the
    # 32x32 combo reads. ``_enable_fp8_mfma_qk`` is forced off for the combo so the
    # in-LDS-fp8 mode (incompatible with the working-dtype 32x32 reads) never fires.
    # This takes the fp8 prefill cohort from far behind Triton-2d to close to
    # it.
    if problem.head_size != 64 or problem.block_size != 32:
        return False
    if problem.num_queries_per_kv != 8:
        return False
    if problem.max_seqlen_q <= 256:
        return False
    # (Historically the half-local-PV transpose regressed on the very-high
    # num-seqs sliding-window tail, so it was handed back to the plain path
    # at num_seqs >= 450. With waves_per_eu=3 unlocking the 4th WG/CU the
    # combo now wins across the whole SW range -- measured clearly faster than
    # the plain fallback at num_seqs=464 -- so the cutoff is removed.)
    return True


def _enable_transposed_subflags(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Whether to stack the no-SW transposed-softmax VALU sub-flags.

    The sub-flags (``use_transposed_scalar_state`` + ``use_transposed_mask_once``
    + ``use_transposed_mask_limit`` + ``use_mfma32_skip_legacy_qreg``) are the
    correctness-equal, bit-identical VALU rewrites that turn the bare
    transposed-32x32 path into the FULL combo. They require the transposed
    path AND no sliding window (spec ``__post_init__`` enforces both).

    Historically these only fired for the narrow ``_enable_combo_2d`` family
    (bf16 / block_size==32 / GQA-8). The combinatorial autotuner showed
    the SAME stack is the proven winner for:
      * single-batch (num_seqs == 1) d128/d64 prefill (``_enable_single_batch_combo``);
      * the multi-batch (num_seqs >= 2) transposed d128/d64 prefill path -- the
        prod selector enabled mw=32 + transposed + half-local-PV there but
        LEFT the sub-flags on the table (the autotuner's multi-batch miss);
        they are correctness-equal and strictly faster.

    So enable them whenever the transposed-32x32 path is on and there is no
    sliding window (the SW combo keeps its own nw2/T32 mask handling).
    """
    if problem.sliding_window > 0:
        return False
    # use_transposed_mask_limit (and the other VALU sub-flags) do not support
    # softcap, ALiBi, QQ bias, or additive bias; the spec __post_init__ enforces this.
    if problem.softcap > 0 or _has_score_bias(problem):
        return False
    return _enable_transposed_qk_32x32(problem, arch)


def _enable_fast_paged_kv_desc(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """The fast multi-block paged-KV descriptor of the no-window bf16 2D combo.

    Its loader bakes the h64kv8 bf16 T=64 geometry (the spec validator pins it),
    so it is on only for exactly that head pair. The head counts are kernargs
    and the cache key carries only their ratio, so the key carries this flag
    too: a 32/4 problem at the same ratio must not reuse a 64/8 fast binary.
    """
    return (
        _enable_combo_2d(problem, arch)
        and problem.sliding_window == 0
        and problem.dtype == "bf16"
        and not problem.use_fp8
        and problem.num_query_heads == 64
        and problem.num_kv_heads == 8
        and _select_2d_tile_size(problem, arch) == 64
    )


# Largest paged KV cache, in bytes, that i32 addressing reads correctly on the
# tiled builders. They bound K/V buffer loads at num_records=0x7FFF0000, so a
# load at or past that offset returns zero.
_I32_KV_BUFFER_BYTES = 0x7FFF_0000
# Kernels that index K/V with an i32 element offset instead (scalar 2D, gfx942
# 4-warp GQA, gfx1250 tiled 2D) have no i64 path and wrap past 2^31 elements.
_I32_KV_ELEMENTS = 0x8000_0000


def kv_cache_needs_i64_addr(num_kv_blocks: int, block_bytes: int) -> bool:
    """True when ``num_kv_blocks`` blocks of ``block_bytes`` each need i64 addressing.

    The single threshold for the spec builders, the dispatcher's tuning specs
    and the launch guard, so they cannot disagree. ``num_kv_blocks <= 0`` means
    the cache size is unknown, so assume small.
    """
    return num_kv_blocks > 0 and num_kv_blocks * block_bytes > _I32_KV_BUFFER_BYTES


# Tuning builder kinds with no i64 KV path: K/V are i32 element offsets, so the
# kernel reads correctly up to 2^31 elements and refuses use_i64_kv_addr.
_I32_ELEMENT_KV_BUILDERS = frozenset({"gfx942_4warp_gqa"})


def builder_supports_i64_kv_addr(builder_kind: str) -> bool:
    """False for a tuning builder kind whose kernel has no i64 KV path."""
    return builder_kind not in _I32_ELEMENT_KV_BUILDERS


def kv_addr_width_for_builder(
    builder_kind: str, num_kv_blocks: int, block_bytes: int, elem_bytes: int
) -> bool:
    """``use_i64_kv_addr`` for a ``builder_kind`` kernel on this paged cache.

    The single rule for every dispatch entry point that builds a tuning spec. A
    builder with no i64 path stays i32 up to 2^31 elements and raises past that,
    instead of compiling a kernel that reads wrong data.
    """
    if builder_supports_i64_kv_addr(builder_kind):
        return kv_cache_needs_i64_addr(num_kv_blocks, block_bytes)
    if num_kv_blocks * block_bytes > _I32_KV_ELEMENTS * elem_bytes:
        raise NotImplementedError(
            f"{builder_kind} kernel has no i64 KV path: {num_kv_blocks} blocks of "
            f"{block_bytes} bytes is past the 2^31 elements its i32 offsets index"
        )
    return False


def gfx942_3d_kv_needs_i64_addr(
    num_kv_blocks: int,
    block_bytes: int,
    *,
    kv_fp8: bool,
    use_wide_kv_load: bool,
    tile_size: int,
    head_size: int,
) -> bool:
    """``use_i64_kv_addr`` for the gfx942 tiled 3D kernel on this paged cache.

    The kernel has no i64 path, so its spec refuses the flag: True means the
    cache is past what the selected K/V loader reads. The single rule for the
    spec builder, the cache key and the dispatcher's tuning specs.
    """
    from ..gfx942.attention_tiled_3d import i32_kv_cache_bytes

    limit = i32_kv_cache_bytes(
        kv_fp8=kv_fp8,
        use_wide_kv_load=use_wide_kv_load,
        tile_size=tile_size,
        head_size=head_size,
    )
    return num_kv_blocks > 0 and num_kv_blocks * block_bytes > limit


def _enable_i64_kv_addr_3d(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """3D ``use_i64_kv_addr``: ``_enable_i64_kv_addr``, except on gfx942, whose
    limit depends on the K/V loader (``gfx942_3d_kv_needs_i64_addr``)."""
    # Below the buffer range every loader is i32, so skip the selector walk.
    if arch != "gfx942" or not _enable_i64_kv_addr(problem):
        return _enable_i64_kv_addr(problem)
    return gfx942_3d_kv_needs_i64_addr(
        problem.num_kv_blocks,
        _kv_block_bytes(problem),
        kv_fp8=_kv_storage_dtype(problem) is not None,
        use_wide_kv_load=_enable_gfx942_3d_wide_kv_load(problem, arch),
        tile_size=_gfx942_3d_tile_size_override(problem, arch) or problem.block_size,
        head_size=problem.head_size,
    )


def _kv_block_bytes(problem: UnifiedAttentionProblem) -> int:
    """Byte size of one paged K (or V) block for ``problem``."""
    elem_bytes = 1 if problem.use_fp8 else 2
    return problem.block_size * problem.num_kv_heads * problem.head_size * elem_bytes


def _enable_i64_kv_addr(problem: UnifiedAttentionProblem) -> bool:
    """Enable 64-bit paged-KV addressing when the cache may exceed ~2 GiB.

    The default load path puts the full byte offset (incl.
    ``physical_block * block_stride``) in a 32-bit buffer voffset, bounded at
    ``_I32_KV_BUFFER_BYTES``; past that, loads silently return zeros. When the
    cache is that large we fold the per-block offset into a 64-bit buffer
    base (a wave-uniform ``make_buffer_rsrc`` per block; the gfx942 tiled 2D
    K/V copies build one per page of a tile, not one per copy). Below the cap
    we keep the i32 path. ``num_kv_blocks == 0`` means the cache size is
    unknown (caller did not supply it) -> assume small / i32 path.
    """
    return kv_cache_needs_i64_addr(problem.num_kv_blocks, _kv_block_bytes(problem))


_KV_LIMIT_NO_I64_PATH = "no_i64_path"
_KV_LIMIT_I32_BUFFER = "i32_buffer"


@dataclass(frozen=True)
class _KvAddrLimit:
    """Largest paged K cache, in bytes, a compiled kernel reads, and what bounds it."""

    nbytes: int
    # _KV_LIMIT_NO_I64_PATH, _KV_LIMIT_I32_BUFFER, or the _I32_ONLY_KV_LOADERS
    # flag that caps an i64 spec. Picks the fix the launch guard suggests.
    cause: str


def _kv_addr_limit(
    problem: UnifiedAttentionProblem, use_i64_kv_addr: bool | None
) -> _KvAddrLimit | None:
    """The cache limit implied by the K/V address width alone.

    ``use_i64_kv_addr`` is the compiled kernel's flag. ``None`` means the
    kernel has no i64 path (scalar 2D, gfx942 4-warp GQA, gfx1250 tiled 2D)
    and indexes K/V with an i32 element offset. Returns ``None`` (no limit)
    for i64 addressing. This does not see the i32-only loaders an i64 tiled
    spec can still select, so bound a tiled launch with ``_spec_kv_addr_limit``.
    """
    if use_i64_kv_addr is None:
        return _KvAddrLimit(
            _I32_KV_ELEMENTS * (1 if problem.use_fp8 else 2), _KV_LIMIT_NO_I64_PATH
        )
    if use_i64_kv_addr:
        return None
    return _KvAddrLimit(_I32_KV_BUFFER_BYTES, _KV_LIMIT_I32_BUFFER)


# Tiled spec flags that select a K/V loader with no i64 branch, mapped to the
# cache it still reads correctly under use_i64_kv_addr. Such a loader forms an
# i32 byte offset from the cache base. A flat global load indexes with it, so it
# is correct below 2^31 bytes and wraps past that; a buffer load from the whole
# cache rsrc returns zeros from 0x7FFF0000. Conservative: the builder can
# decline a flagged loader for a given geometry, and the flag still caps the
# cache.
_I32_KV_FLAT_BYTES = 0x8000_0000
_I32_ONLY_KV_LOADERS = {
    "use_conflict_free_v": _I32_KV_FLAT_BYTES,  # gfx942 _issue_v_transposed
    "use_v_hbm_direct": _I32_KV_FLAT_BYTES,  # gfx942 _v_hbm_elem
    # _issue_v_fp8_mfma_async is a buffer load, _issue_v_fp8_mfma_stripe a flat
    # one (gfx942 and gfx950); the tighter limit covers both.
    "use_fp8_mfma_pv": _I32_KV_BUFFER_BYTES,
}


def _spec_kv_addr_limit(
    problem: UnifiedAttentionProblem, spec, *, builder_kind: str = "tiled"
) -> _KvAddrLimit | None:
    """Largest paged K cache, in bytes, that the kernel built from ``spec`` reads.

    Reads the compiled spec rather than the problem, so a builder branch that
    leaves ``use_i64_kv_addr`` unset fails safe. A spec class without the field
    (gfx1250 tiled 2D) or a ``builder_kind`` with no i64 path (gfx942 4-warp
    GQA) gets the element-count limit.
    """
    if not builder_supports_i64_kv_addr(builder_kind) or not hasattr(
        spec, "use_i64_kv_addr"
    ):
        return _kv_addr_limit(problem, None)
    if not spec.use_i64_kv_addr:
        return _kv_addr_limit(problem, False)
    limits = [
        _KvAddrLimit(nbytes, flag)
        for flag, nbytes in _I32_ONLY_KV_LOADERS.items()
        if getattr(spec, flag, False)
    ]
    return min(limits, key=lambda limit: limit.nbytes, default=None)


def _3d_spec_kv_addr_limit(
    problem: UnifiedAttentionProblem, spec, arch: str
) -> _KvAddrLimit | None:
    """Largest paged K cache, in bytes, the 3D segment kernel built from ``spec``
    reads. gfx942 has no i64 path, so its K/V loader sets the limit."""
    if arch == "gfx942":
        from ..gfx942.attention_tiled_3d import i32_kv_cache_bytes

        return _KvAddrLimit(
            i32_kv_cache_bytes(
                kv_fp8=spec.kv_storage_dtype is not None,
                use_wide_kv_load=spec.use_wide_kv_load,
                tile_size=spec.tile_size,
                head_size=spec.head_size,
            ),
            _KV_LIMIT_NO_I64_PATH,
        )
    return _spec_kv_addr_limit(problem, spec)


def _kv_addr_fix(
    problem: UnifiedAttentionProblem, num_kv_blocks: int, kv_addr_limit: _KvAddrLimit
) -> str:
    """What a caller can do about a cache past ``kv_addr_limit``."""
    if kv_addr_limit.cause == _KV_LIMIT_NO_I64_PATH:
        return (
            "This kernel has no i64 KV path (the scalar, gfx942 4-warp GQA, "
            "gfx942 tiled 3D and gfx1250 kernels), so fixing num_kv_blocks "
            "will not help. Use a smaller cache."
        )
    if kv_addr_limit.cause != _KV_LIMIT_I32_BUFFER:
        return (
            f"The {kv_addr_limit.cause} K/V loader has no i64 path yet, so the "
            "kernel cannot address this cache whatever num_kv_blocks says. Use a "
            f"smaller cache, or for a hand-built spec set {kv_addr_limit.cause}"
            "=False."
        )
    if problem.num_kv_blocks < num_kv_blocks:
        return (
            f"problem.num_kv_blocks={problem.num_kv_blocks} is below the cache's "
            "block count. Build the problem with num_kv_blocks=k.shape[0] and the "
            "spec from that problem (run_unified_attention_torch fills it when "
            "the caller leaves it at 0)."
        )
    return (
        "problem.num_kv_blocks already covers the cache, so the kernel itself "
        "is i32. Rebuild a hand-built spec with use_i64_kv_addr=True."
    )


def _check_kv_addr_width(
    problem: UnifiedAttentionProblem, k, kv_addr_limit: _KvAddrLimit | None
) -> None:
    """Reject a launch whose K cache is larger than the kernel can address.

    ``_enable_i64_kv_addr`` only sees ``problem.num_kv_blocks``. A caller that
    builds the problem without it (0 means unknown, so assume small) or with a
    stale count gets the i32 path, and past the i32 limit the loads read zeros
    or wrong data, or fault. Some kernels have no i64 path at all, and some
    i64 specs still select an i32-only loader. ``k`` is the real cache, so check
    it at launch against ``kv_addr_limit`` (see ``_spec_kv_addr_limit``).
    Overcounting only costs the i64 path on a small cache, which is still
    correct, so it is allowed.
    """
    if kv_addr_limit is None or not hasattr(k, "shape") or len(k.shape) < 1:
        return
    num_kv_blocks = int(k.shape[0])
    cache_bytes = num_kv_blocks * _kv_block_bytes(problem)
    if cache_bytes <= kv_addr_limit.nbytes:
        return
    raise ValueError(
        f"paged KV cache of {num_kv_blocks} blocks ({cache_bytes} bytes) exceeds "
        f"the {kv_addr_limit.nbytes} bytes this kernel's i32 KV addressing reads "
        "correctly; past that, loads return zeros or wrong data. "
        + _kv_addr_fix(problem, num_kv_blocks, kv_addr_limit)
    )


# --- LDS-budget resolver ----------------------------------------------------
# The 2D-tiled register-PV path stages the K/V tiles plus a small epilogue Acc_lds
# buffer in LDS (Q, P^T and the running O accumulator are register-resident, so
# Acc_lds is the only auxiliary term). At head_dim=256 the default double-buffered
# K tile makes that footprint 204800 B, over gfx950's 163840 B cap, so the kernel
# fails to compile ("local memory (204800) exceeds limit (163840)"). Whether a
# geometry fits is deterministic (closed-form footprint vs the arch cap), so
# rather than hard-fail we deterministically shrink the geometry until it fits,
# using only reductions empirically confirmed to compile: (1) single-buffer K,
# (2) T=64. The resolver is a strict NO-OP whenever the footprint already fits or
# the path is not register-PV, so every currently-compiling config is byte-identical.
# Compute-dtype (bf16/fp16) width in bytes. The fp8 lever changes only the K/V
# *cache* storage width, never the output accumulator, so the epilogue Acc_lds
# staging buffer is always 16-bit.
_ACC_LDS_ELEM_BYTES = 2


def _kv_lds_elem_bytes(spec) -> int:
    # Byte width of one K/V element as stored in LDS: 1 for the fp8 cache, else 2 (bf16/fp16).
    if getattr(spec, "kv_storage_dtype", None) in (
        "fp8e4m3",
        "bf8e5m2",
        "fp8",
        "bf8",
        "e4m3",
        "e5m2",
    ):
        return 1
    return 2  # bf16 / fp16 K/V in LDS


def _out_stripe_cols(head_size: int) -> int:
    # Epilogue Acc_lds column count: the narrow 32-col stripe for d<=64, else HD.
    return 32 if head_size <= 64 else head_size


def _tiled_2d_lds_bytes(
    *,
    tile_size: int,
    head_size: int,
    block_m: int,
    kv_elem_bytes: int,
    k_slots: int,
    v_slots: int = 1,
    include_q_lds: bool = False,
    include_p_lds: bool = False,
    v_pad: int = 0,
) -> int:
    """Static LDS footprint (bytes) of a tiled-2D attention geometry -- the single
    source of truth for the per-buffer tile arithmetic shared by the gfx942
    admission gate (conservative: ``Q_lds``/``P_lds`` staged) and the gfx950
    register-PV budget resolver (exact: Q/P^T register-resident). Callers pick
    which buffers are LDS-resident; the tile math (K/V slots, the ``block_m<=2T``
    Q alias, the ``OUT_STRIPE`` rule, the 16-bit Acc staging width) lives here so
    the models cannot silently drift."""
    k_bytes = k_slots * tile_size * head_size * kv_elem_bytes
    v_bytes = v_slots * (tile_size + v_pad) * head_size * kv_elem_bytes
    p_bytes = block_m * (tile_size + 8) * kv_elem_bytes if include_p_lds else 0
    # Q aliases the K slab when it fits under the double-buffer window.
    q_bytes = (
        block_m * head_size * kv_elem_bytes
        if include_q_lds and block_m > 2 * tile_size
        else 0
    )
    acc_bytes = block_m * _out_stripe_cols(head_size) * _ACC_LDS_ELEM_BYTES
    return k_bytes + v_bytes + p_bytes + q_bytes + acc_bytes


def _acc_lds_bytes(spec) -> int:
    """Epilogue Acc_lds staging buffer -- ``smem_alloc([BLOCK_M, OUT_STRIPE_COLS])``
    of the compute dtype (see ``gfx950/attention_tiled_2d.py`` ~L1473/1248). In the
    register-PV path this is the *only* LDS beyond the K/V tiles (Q, P^T and the
    running softmax stats are register-resident), so it is the full auxiliary term.
    Scales with ``num_warps``, ``block_m_per_warp`` and ``head_size``."""
    block_m = spec.num_warps * spec.block_m_per_warp
    return block_m * _out_stripe_cols(spec.head_size) * _ACC_LDS_ELEM_BYTES


def _lds_bytes_regpv(spec) -> int:
    """Exact LDS footprint of the register-PV 2D path: the K/V tiles plus the
    epilogue Acc_lds (Q/P^T/O register-resident). Verified against comgr for the
    D256 T=128 K-double geometry: ``(2+1)*128*256*2 (K/V) + 16*256*2 (Acc) =
    196608 + 8192 = 204800``."""
    return _tiled_2d_lds_bytes(
        tile_size=spec.tile_size,
        head_size=spec.head_size,
        block_m=spec.num_warps * spec.block_m_per_warp,
        kv_elem_bytes=_kv_lds_elem_bytes(spec),
        # getattr: the gfx942 spec class declares fewer schedule fields than gfx950,
        # so default the absent ones (K double-buffered, V single-buffered).
        k_slots=1 if getattr(spec, "use_k_single_buffer", False) else 2,
        v_slots=2 if getattr(spec, "use_v_double_buffer", False) else 1,
        include_q_lds=False,  # register-PV keeps Q in registers
        include_p_lds=False,  # register-PV keeps P^T in registers
    )


def _lds_capacity_bytes(arch: str) -> int:
    # Lazy import: keep ``common/`` arch-neutral (see module top).
    from rocke.core.arch.target import ArchTarget

    return ArchTarget.from_gfx(arch).lds_capacity_bytes


def _ldsfix_single_k(spec):
    """Candidate: drop K's second (prefetch) buffer. Returns ``(spec, None)`` on
    success, or ``(None, reason)`` when the lever cannot apply -- the reason is
    surfaced in the resolver's diagnostic rather than silently swallowed."""
    if spec.use_k_single_buffer:
        return None, "K already single-buffered"
    # K-single needs Q to fit the lone K slot: block_m <= tile_size.
    if spec.num_warps * spec.block_m_per_warp > spec.tile_size:
        return None, "block_m > tile_size (Q would not fit the lone K slot)"
    try:
        return replace(spec, use_k_single_buffer=True), None
    except ValueError as e:  # __post_init__ rejected the new combo
        return None, f"rejected by spec validation: {e}"


def _ldsfix_tile64(spec):
    """Candidate: shrink the KV tile to T=64. Returns ``(spec, None)`` or
    ``(None, reason)`` (see :func:`_ldsfix_single_k`)."""
    if spec.tile_size <= 64:
        return None, "tile_size already <= 64"
    try:
        return replace(spec, tile_size=64), None
    except ValueError as e:  # __post_init__ rejected the new combo
        return None, f"rejected by spec validation: {e}"


def _resolve_lds_budget(spec, arch: str):
    """Deterministically shrink an over-budget register-PV 2D spec until it fits
    the arch LDS cap, using only compile-validated reductions. Returns the same
    spec unchanged when it already fits or the path is not register-PV (so all
    currently-compiling configs stay byte-identical)."""
    # Arch-agnostic: the resolver keys off the register-PV path (whose footprint
    # model it owns) and the target arch's LDS cap read *dynamically* from the
    # arch-target API -- no hard-coded arch name or capacity. It engages for any
    # register-PV 2D spec over that arch's cap. Validated on gfx950 (CDNA4); a
    # strict no-op on other arches because their over-budget 2D specs are already
    # filtered upstream by the (more conservative, Q/P-staged) ``supports_tiled_2d``
    # gate, so any spec that reaches the resolver there already fits -> every
    # currently-compiling config stays byte-identical.
    if not getattr(spec, "use_register_pv", False):
        return spec
    try:
        cap = _lds_capacity_bytes(arch)
    except Exception:
        return spec  # arch has no declared LDS cap -> nothing to resolve against
    if _lds_bytes_regpv(spec) <= cap:
        return spec

    tried = []  # per-lever diagnostics, surfaced if nothing fits

    def _consider(label, cand, why):
        if cand is None:
            tried.append(f"{label} n/a ({why})")
            return None
        used = _lds_bytes_regpv(cand)
        if used <= cap:
            return cand
        tried.append(f"{label} still {used} B > {cap} B")
        return None

    # Cheapest-first ladder: single-buffer K, then T=64, then both.
    single_k, why = _ldsfix_single_k(spec)
    hit = _consider("single-K", single_k, why)
    if hit is not None:
        return hit
    t64, why = _ldsfix_tile64(spec)
    hit = _consider("T=64", t64, why)
    if hit is not None:
        return hit
    if single_k is not None:
        both, why = _ldsfix_tile64(single_k)
        hit = _consider("single-K+T=64", both, why)
        if hit is not None:
            return hit

    raise RuntimeError(
        f"LDS budget: 2D register-PV D{spec.head_size} block_size={spec.block_size} "
        f"T={spec.tile_size} needs {_lds_bytes_regpv(spec)} B > cap {cap} B on "
        f"{arch}; no validated reduction fits "
        f"[{'; '.join(tried)}]."
    )


def _tiled_spec_from_problem(
    problem: UnifiedAttentionProblem,
    arch: str,
    *,
    overrides=None,
):
    from builders.common.attention_spec_builder import (
        _tiled_spec_from_problem as _impl,
    )

    _spec = _impl(problem, arch)
    if overrides is not None:
        _spec = replace(_spec, **overrides)
    if problem.emit_lse:
        # Output contract, not a tuning choice; LSE-off specs stay as before.
        _spec = replace(_spec, emit_lse=True)
    return _resolve_lds_budget(_spec, arch)


def _select_2d_block_m_per_warp(problem: UnifiedAttentionProblem, arch: str) -> int:
    """Choose ``block_m_per_warp`` for the tiled 2D kernel.

    ``block_m_per_warp=32`` stacks two MFMA-M=16 atoms per warp so each
    warp processes 32 query rows instead of 16. This doubles per-CTA
    work and halves the CTA count.

    Empirical sweep on the bench-harness slowest shapes:

      - **fp8 long-prefill**, ``n=16 q=1024 k=4096 no-sw``: ``mw=32 T=64``
        beats ``mw=16 T=64``. The sync FP8
        dequant cost per CTA stays roughly constant when M doubles
        because the dequant cost is per-K-byte not per-M-row, so
        halving the CTA count cleanly halves the total dequant cost.
        Production sweep on n=4: wins.

      - **bf16 long-prefill no-sw**, ``n=16 q=1000 k=1050``: ``mw=32 T=64``
        beats ``mw=16 T=64``. The per-CTA
        prelude amortisation (binary search for seq_idx, Q gather,
        Acc zero, sinks load) cleanly halves with the CTA count, and
        the per-iter MFMA + LDS-staging overhead doubles but stays
        below the per-CTA prelude savings.

      - **bf16 long-prefill SW**, ``n=16 q=1000 k=1050 sw=128``:
        the broad sweep revised the earlier local result: correctness-
        clean best is ``mw=16 T=64 hipcc``. ``mw=32`` and
        T=32 do not beat it consistently, and several hipcc T=32
        combinations are numerically wrong. Keep bf16 SW on mw=16.

    Cost: VGPR pressure rises (each warp tracks 32 rows × QK_N_TILES +
    32 rows × PV_N_TILES of f32 accumulators), pushing occupancy from
    4 → 2 CTAs/CU. For long-prefill the per-CTA throughput gain wins
    the trade. For SHORT prefill / decode shapes the per-CTA prelude
    is already negligible (short kv-loop hides it inside the very few
    iters), and the 4→2 CTAs/CU occupancy loss costs more than the
    per-CTA throughput gain — so keep mw=16 there.

    Gate: ``max_seqlen_q > 256 and num_seqs >= 2``. Below this, mw=16
    is consistently within noise of mw=32 in the per-shape sweep.
    """
    if _d256_gfx950_fast(problem, arch):
        return 32
    route = _gfx942_4warp_route(problem, arch)
    if route is not None:
        # Cache-key discriminator only; the 4-warp kernel uses BLOCK_M=128
        # (set in _get_2d_launch_meta).
        return route.disc["block_m_per_warp"]
    if arch == "gfx1250":
        return 16
    # mw=32 (BLOCK_M = 32 * num_warps) only pays off when a path actually
    # exploits the doubled M rows:
    #   * the transposed-32x32 / combo path (32x32 MFMA atoms), or
    #   * the fp8 path (amortises the per-K-byte dequant over 2x the rows).
    # Picking mw=32 with plain 16x16 atoms (no transpose, no fp8) was a
    # latent trap: it doubled BLOCK_M without the atom benefit and ran
    # slower than mw=16 on the sinks trace family. ``select_path``
    # has already routed decode-class shapes to 3D before we get here.
    # gfx942 (CDNA3) head_size=64: the oracle is always mw=32 with a
    # 1x tile (tile_size == block_size) on the plain 16x16 atom path. gfx942 is
    # LDS-bound at one CTA/CU on the 64 KB part, so the mw=32 + 2x-tile combo is
    # rejected while the 1x-tile mw=32 combo fits, and is faster than mw=16.
    # Arch-gated so the gfx950 selection below is byte-identical (gfx950 never
    # enters this branch). The C++ SdpaCandidateSelector is the shipping +
    # measured path on gfx942; this mirrors it for DSL-side consistency.
    # Small/medium gfx942 prefill light narrow path uses one M=16 atom/warp
    # (BLOCK_M=16*nw); mw=32 is pure overhead for the 1-2-tile KV loop. Precedes
    # the D64/L4 mw=32 rules.
    if _enable_gfx942_small_q_narrow(problem, arch) and not _enable_gfx942_fp16_flash(
        problem, arch
    ):
        return 16
    if _enable_gfx942_sink_prefill_tuned(problem, arch):
        return 16
    if arch == "gfx942" and problem.head_size == 64:
        return 32
    # gfx942 D128 fp16 L4 (shipped): one M=32 atom per warp (BLOCK_M=32).
    if _enable_gfx942_l4(problem, arch):
        return 32
    if _enable_transposed_qk_32x32(problem, arch):  # includes _enable_combo_2d
        return 32
    if problem.use_fp8 and problem.max_seqlen_q > 256 and problem.num_seqs >= 2:
        return 32
    # Qwen3-30B-A3B prefill specialization (bf16, hd64, BS=16, num_seqs=1,
    # num_queries_per_kv>=4). Long single-seq prefill is the dominant
    # bucket for chunked-prefill production traces with one decode-class
    # request at a time. Measured: mw=32 with NW=4 + transposed-32x32 +
    # half_local_pv clearly beats the default mw=16 at q in {1024, 2048}.
    # Below q=1024 the per-CTA
    # prelude is small enough that mw=16 wins.
    if (
        problem.head_size == 64
        and problem.block_size == 16
        and problem.num_seqs <= 1
        and not problem.use_fp8
        and problem.dtype == "bf16"
        and problem.num_queries_per_kv >= 4
        and problem.max_seqlen_q > 768
        and problem.sliding_window == 0
        and problem.softcap == 0
        and not problem.use_sinks
        and not _has_score_bias(problem)
    ):
        return 32
    return 16


# Reference CU count for the split-KV segment clamp below. This is NOT the device
# count (routing resolves that live); it is the tuned pre-bump
# baseline -- the segment count the formula produced at the historical num_cus=120
# -- used only as the safe ceiling so raising num_cus cannot over-split 3D shapes.
_PRE_BUMP_CUS = 120


def _pre_bump_segments(
    problem: UnifiedAttentionProblem, *, decode_grid: bool = False
) -> int:
    """Segment count the split-KV formula produced at the historical
    ``num_cus=120`` (target 480) for this shape -- the arch-independent safe
    ceiling every arch's clamp bounds to, so raising ``num_cus`` can never
    over-split an already-3D shape. One source of truth (gfx942 / gfx950, and
    gfx1250 when it lands) rather than pasted per arch. ``decode_grid`` counts
    one q-block per sequence (the all-decode launch grid) instead of the
    prefill upper bound, which doubles the count at one query row per q-block.
    """
    num_2d = (
        _num_q_blocks(problem, 1, decode_grid=True)
        if decode_grid
        else problem.total_num_q_blocks_upper_bound
    ) * problem.num_kv_heads
    min_seg = 16 if problem.block_size <= 16 else 8
    return max(
        min(_next_power_of_2((_PRE_BUMP_CUS * 4 + num_2d - 1) // num_2d), 128),
        min_seg,
    )


def _num_segments(problem: UnifiedAttentionProblem, arch: str) -> int:
    """Segments for ``problem``: the AITER-mirrored count, capped to what the
    kernels can address.

    The count below is a performance choice made without reference to the
    segment workspace it implies, and the workspace grows with it, so on a long
    prefill the preferred count can put ``segm_output``'s last index past i32
    (gfx942 ``backend="auto"`` LSE at 65536 tokens x 32 heads x D256 prefers 8,
    whose index is twice the limit). Nobody picked that count, so refusing the
    launch would refuse a shape that runs perfectly well at 4: cap instead, and
    leave the refusal to ``_check_3d_workspace_addr_width`` for a count the
    caller pinned through a tuning spec.

    Shares the dense bodies' search (``max_segments_for_extent``). The two
    workspaces have the same layout, but the extent each route allows differs
    for now: this one takes the measured fault boundary, the dense route stays
    one element stricter until its own kernel pair is measured there.

    A count that already fits is returned untouched, including a non-power-of-two
    one. Only when the preferred count overruns does the shared rule pick the
    largest power of two below it, so the cap never lowers a working choice.
    """
    want = _num_segments_unbounded(problem, arch)
    if _3d_workspace_max_index(problem, want) < _WORKSPACE_I32_INDEX_LIMIT:
        return want
    return max_segments_for_extent(
        problem.total_q,
        problem.num_query_heads,
        problem.head_size,
        max_segments=want,
        max_extent=_WORKSPACE_I32_INDEX_LIMIT,
    )


def _num_segments_unbounded(problem: UnifiedAttentionProblem, arch: str) -> int:
    """Mirror AITER ``select_3d_config`` num_segments derivation exactly."""
    attn_cfg, _ = problem.select_3d()
    segments = attn_cfg.NUM_SEGMENTS_PER_SEQ
    # Routing uses the device CU count (num_cus*4) so under-filled grids flip
    # 2D->3D; but the split-KV segment count must stay bounded, else the reduce
    # round-trip over-splits 3D shapes. The PRE-BUMP baseline (segments the same
    # formula produced at the reference num_cus=120 -> target=480) is the
    # universally-safe ceiling: clamping to it can never do worse than shipped.

    if arch == "gfx942" and problem.sliding_window == 0:
        # Decode split rule (``_gfx942_3d_decode_ctas_per_segment``): about 4
        # CTAs per CU (6 at head size 64), the target of the formula above
        # without its decode distortions, as on gfx950. The measured counts
        # below stay for everything else.
        ctas = _gfx942_3d_decode_ctas_per_segment(problem, arch=arch)
        if ctas is not None:
            per_cu = 6 if problem.head_size == 64 else 4
            cap = 64 if problem.max_seqlen_k < 8192 else 128
            return max(2, min(per_cu * problem.num_cus // ctas, cap))
        if (
            problem.all_decode
            and problem.head_size == 256
            and problem.block_size == 16
            and int(problem.target_ctas) <= 0
            and _kv_storage_dtype(problem) is None
        ):
            # Head-size-256 decode: about 2 CTAs per CU (its LDS footprint
            # halves the resident CTAs of the smaller heads), and at least two
            # pages per segment.
            ctas = problem.num_seqs * problem.num_kv_heads
            return max(
                2,
                min(2 * problem.num_cus // ctas, 128, problem.max_seqlen_k // 32),
            )
        pre_bump = _pre_bump_segments(problem, decode_grid=problem.all_decode)
        if problem.max_seqlen_q == 1:
            # DECODE: boundaries measured on gfx942 (Level 1, fp32-gated).
            if problem.max_seqlen_k <= 2048:
                if problem.head_size == 64:
                    return min(segments, 32)
                if problem.head_size == 128:
                    return min(segments, 16)
                # D256: sweep shows seg128 wins/ties at every kv_len -- no cap.
                if problem.head_size != 256:
                    return min(segments, 64)
            elif problem.head_size == 128 and problem.max_seqlen_k < 32768:
                # D128 moderate kv: 128-way over-splits (much slower); clamp to
                # the per-shape pre-bump split (num_2d=8 -> 64, num_2d=16 -> 32).
                # Covers all kv<32768 (incl. non-power-of-2 runtime lengths); only
                # kv>=32768 is left uncapped, where 128-way is measured to win.
                return min(segments, pre_bump)
            # D128 kv>=32768, D64 (any kv), D256: uncapped -- finer split measured
            # to win (405b kv32768, decode D64).
        else:
            # q>1 PREFILL / SPEC-DECODE / MTP: the same bump inflates segments here
            # (spec-decode q=2-8, small batch route 3D with num_2d small). This path
            # is unmeasured -> clamp to the pre-bump baseline so the routing bump can
            # never over-split prefill (identical to the shipped num_cus=120 split).
            return min(segments, pre_bump)
    if (
        arch == "gfx950"
        and problem.sliding_window == 0
        and int(problem.target_ctas) <= 0
    ):
        # CONSERVATIVE gfx950 clamp: bound EVERY already-3D shape to the pre-bump
        # (num_cus=120 -> target 480) baseline split, capturing the 2D->3D reroute
        # win with zero over-split regression.
        #
        # For DEFAULT callers -- num_cus resolved from the device -- this is
        # exactly the shipped split, byte-identical. A caller that ALREADY passed
        # an explicit num_cus > 120 is the one exception: that path was previously
        # unclamped and is now capped, so it gets a coarser split than before.
        #
        # ESCAPE HATCH: an explicit ``target_ctas > 0`` skips this clamp entirely
        # (the guard above), restoring the pre-clamp split. It has to be the guard
        # and not a bigger target: ``target_ctas`` raises the RAW split through
        # ``_effective_target_ctas``, but ``_pre_bump_segments`` is derived from the
        # fixed ``_PRE_BUMP_CUS`` and ignores it, so ``min(segments, pre_bump)``
        # would cap any target straight back to the 120-baseline ceiling. That is
        # also why the knob's contract ("replaces num_cus*4 for routing AND
        # segmentation") only holds here if the clamp steps aside.
        #
        # Measured carve-out, gated by its own gfx950 measurement -- never
        # assumed from gfx942, whose CU count, LDS, and reduce cost all differ:
        # decode (``_gfx950_3d_decode_ctas_per_segment``) gets about 4 CTAs per
        # CU, the target the formula above aims at, without its decode
        # distortions (q-blocks counted as for prefill, powers of 2, at least
        # 16 segments). When 64 segments still leave fewer than 2 CTAs per CU,
        # the kernel runs 64-token tiles (``_gfx950_3d_tile_size_override``)
        # with 64 segments, 128 from 64K KV tokens when under 1 CTA per CU, and
        # at most one tile per segment.
        # Every other shape is clamped.
        ctas = _gfx950_3d_decode_ctas_per_segment(problem, arch=arch)
        if ctas is not None:
            cus, kv = problem.num_cus, problem.max_seqlen_k
            if ctas * 32 <= cus:
                segments = 128 if kv >= 65536 and ctas * 64 <= cus else 64
                return max(1, min(segments, kv // 64))
            return max(2, min(4 * cus // ctas, 64 if kv < 8192 else 128))
        pre_bump = _pre_bump_segments(problem)
        if (
            problem.all_decode
            and problem.head_size == 256
            and problem.block_size == 16
            and _kv_storage_dtype(problem) is None
        ):
            # Few-CTA head-size-256 decode (outside the split rule above): keep
            # at least two pages per segment; one-page segments leave the
            # segment kernel latency-bound and double the reduce input.
            return max(1, min(segments, pre_bump, problem.max_seqlen_k // 32))
        return min(segments, pre_bump)
    return segments


def _gfx942_3d_tile_size_override(
    problem: UnifiedAttentionProblem, arch: str
) -> Optional[int]:
    if not (arch == "gfx942" and problem.head_size >= 128 and problem.block_size >= 32):
        return None
    return problem.block_size // 2


def _select_3d_waves_per_eu(
    problem: UnifiedAttentionProblem, arch: str
) -> Optional[int]:
    if problem.waves_per_eu is not None:
        return problem.waves_per_eu
    if arch == "gfx1250":
        return 2
    return None


def _enable_gfx942_3d_wide_kv_load(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Wide 128-bit direct global->register->LDS KV feed for the 3D decode
    segment kernel (instead of the gfx942 1-DWORD async DMA). fp16/bf16, head
    size up to 128; ``HIPDNN_GFX942_3D_WKV=0`` turns it off.
    """
    if arch != "gfx942":
        return False
    if _kv_storage_dtype(problem) is not None:  # fp8 path already loads wide
        return False
    env = __import__("os").environ.get("HIPDNN_GFX942_3D_WKV", "").strip().lower()
    if env in ("0", "off", "disable", "disabled", "no", "false"):
        return False
    # The wide feed loads each 16-byte chunk into registers and stores it to LDS
    # right away, so its copies overlap only if the compiler schedules the loads
    # ahead of the stores. LLVM 22 does; at head size 256 (more chunks, high
    # register pressure) LLVM 23 serializes them (each load waits before its
    # store), which makes the kernel several times slower. The async DMA does
    # not depend on that schedule.
    if problem.head_size > 128:
        return False
    # Default on up to head size 128: bit-identical to the async DMA and faster
    # there.
    return True


def _use_decode_grid(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """All-decode launch grid: one CTA per sequence along the q-block axis.

    Derived from the problem, not tuned: legal exactly when every sequence has
    at most one query token (``all_decode``). The q-block axis is then
    ``num_seqs`` instead of the prefill upper bound (:func:`_num_q_blocks`),
    which removes the empty early-exit CTAs and the per-CTA binary search over
    ``query_start_len``; at BLOCK_Q == 1 the upper bound also left every useful
    CTA on an even index and so on half of the XCDs. Implemented by the
    gfx942/gfx950 3D segment kernels (``use_decode_grid``).
    """
    return problem.all_decode and arch in ("gfx942", "gfx950")


# Last-level (Infinity Cache) capacity of gfx942/gfx950 parts, in bytes.
_DECODE_KV_LLC_BYTES = 256 << 20


def _kv_cache_policy_3d(problem: UnifiedAttentionProblem, arch: str) -> str:
    """Cache policy of the gfx942/gfx950 3D segment kernels' K/V copies.

    "stream" (NT) when every sequence decodes and the K/V the call reads is
    larger than the last-level cache: each K/V byte is read once per call, so
    keeping it cached only evicts other data. A decode whose K/V fits keeps
    "all", so the next call over the same cache (the next decode step of a
    model whose K/V fits) can hit in the last-level cache. Otherwise "all".
    fp8 K/V loads synchronously and keeps "all".
    """
    if (
        arch in ("gfx942", "gfx950")
        and problem.all_decode
        and _kv_storage_dtype(problem) is None
    ):
        kv_bytes = (
            2
            * problem.num_seqs
            * problem.max_seqlen_k
            * problem.num_kv_heads
            * problem.head_size
            * (1 if problem.use_fp8 else 2)
        )
        if kv_bytes > _DECODE_KV_LLC_BYTES:
            return "stream"
    return "all"


def _gfx950_3d_decode_ctas_per_segment(
    problem: UnifiedAttentionProblem, arch: str
) -> int | None:
    """CTAs per split-KV segment (``num_seqs * num_kv_heads``) of a gfx950 3D
    decode problem in the measured scope of the decode split rule
    (``_num_segments``, ``_gfx950_3d_tile_size_override``), else None.

    Scope as measured: all-decode, fp16/bf16 K/V (paged with 16-token pages, or
    strided), head_size 128 or 256, no sliding window and no explicit
    ``target_ctas``. Head size 256 only with enough CTAs for page-sized tiles:
    its few-CTA splits measured faster under one compiler and slower under
    another.
    """
    ctas = problem.num_seqs * problem.num_kv_heads
    if (
        arch == "gfx950"
        and problem.all_decode
        and (
            problem.head_size == 128
            or (problem.head_size == 256 and ctas * 32 > problem.num_cus)
        )
        and problem.block_size == 16
        and problem.sliding_window == 0
        and int(problem.target_ctas) <= 0
        and _kv_storage_dtype(problem) is None
    ):
        return ctas
    return None


def _gfx942_3d_decode_ctas_per_segment(
    problem: UnifiedAttentionProblem, arch: str
) -> int | None:
    """CTAs per split-KV segment (``num_seqs * num_kv_heads``) of a gfx942 3D
    decode problem in the measured scope of the decode split rule
    (``_num_segments``), else None.

    Scope as measured: all-decode, fp16/bf16 K/V (paged with 16-token pages, or
    strided), head_size 64 or 128, no sliding window and no explicit
    ``target_ctas``; at least ``num_cus / 16`` CTAs per segment or fewer than
    8K KV tokens. Few CTAs at long KV keep the previous counts, which measured
    as good there.
    """
    ctas = problem.num_seqs * problem.num_kv_heads
    if (
        arch == "gfx942"
        and problem.all_decode
        and problem.head_size in (64, 128)
        and problem.block_size == 16
        and problem.sliding_window == 0
        and int(problem.target_ctas) <= 0
        and _kv_storage_dtype(problem) is None
        and (ctas * 16 >= problem.num_cus or problem.max_seqlen_k < 8192)
    ):
        return ctas
    return None


# Head sizes per arch for which decode routes to the 3D segment kernel past the
# shared selector (``_decode_prefers_3d``).
_DECODE_3D_HEAD_SIZES = {"gfx942": (64, 128, 256), "gfx950": (128, 256)}


def _decode_prefers_3d(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Decode routes to the split-KV 3D kernel even where the shared selector
    picks 2D (2D grid past the subscription target, or KV <= 512 tokens).

    The tiled 2D decode bodies run one single-wave workgroup per q-block: a
    large-batch grid is bound by the workgroups per CU its LDS footprint allows
    (one on gfx942), and a small-batch short-KV grid of a few workgroups walks
    its tiles serially. The 3D segment kernel splits KV across several waves per
    CU in both cases. Scope: gfx942/gfx950 decode split rule cohorts (fp16/bf16,
    the head sizes in ``_DECODE_3D_HEAD_SIZES``, 16-token pages, no sliding
    window, no explicit target_ctas) and, on gfx942, a cache the 3D kernel's K/V
    loader can address (it has no i64 path).
    """
    arch = _canonical_arch_for_selection(arch)
    if not (
        problem.all_decode
        and problem.head_size in _DECODE_3D_HEAD_SIZES.get(arch, ())
        and problem.block_size == 16
        and problem.sliding_window == 0
        and int(problem.target_ctas) <= 0
        and not problem.use_fp8
        and _kv_storage_dtype(problem) is None
    ):
        return False
    if arch == "gfx942":
        if problem.num_kv_blocks <= 0:
            problem = replace(
                problem,
                num_kv_blocks=problem.num_seqs
                * -(-problem.max_seqlen_k // problem.block_size),
            )
        if _enable_i64_kv_addr_3d(problem, arch):
            return False
    return supports_native_unified_attention_3d_tiled(problem, arch)[0]


def _gfx950_3d_tile_size_override(
    problem: UnifiedAttentionProblem, arch: str
) -> int | None:
    """gfx950 3D KV tile, in tokens; None keeps one page per tile.

    Decode with too few CTAs to fill the device even at 64 segments (at most
    ``num_cus / 32`` per segment) is latency-bound per CTA: 64-token tiles
    (with the swizzled K/V LDS) shorten each CTA's KV loop. Measured scope:
    ``_gfx950_3d_decode_ctas_per_segment``.
    """
    ctas = _gfx950_3d_decode_ctas_per_segment(problem, arch=arch)
    if ctas is not None and ctas * 32 <= problem.num_cus:
        return 64
    return None


def _wave_page_id_load_3d(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """3D ``use_wave_page_id_load``. gfx950: on for decode in the measured
    scope of the split rule (``_gfx950_3d_decode_ctas_per_segment``), whose
    segment counts assume it. gfx942: on with the K/V LDS swizzle
    (``_kv_lds_swizzle_3d``), with which it was measured, for page-sized tiles."""
    if arch == "gfx950":
        return _gfx950_3d_decode_ctas_per_segment(problem, arch=arch) is not None
    if arch == "gfx942":
        return (
            _kv_lds_swizzle_3d(problem, arch=arch)
            and _gfx942_3d_tile_size_override(problem, arch=arch) is None
        )
    return False


def _kv_lds_swizzle_3d(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """3D ``use_kv_lds_swizzle``. gfx950: on with multi-page KV tiles
    (``_gfx950_3d_tile_size_override``); with page-sized tiles it measured
    neutral. gfx942, all-decode: head size 64/128 on the wide K/V loader
    (``_enable_gfx942_3d_wide_kv_load``); head size 256 (async copies) with
    page-sized fp16/bf16 tiles, where it pays only together with the page ids
    (``_wave_page_id_load_3d``): alone it is slower under some compilers."""
    if arch == "gfx950":
        return _gfx950_3d_tile_size_override(problem, arch=arch) is not None
    if arch == "gfx942":
        if not problem.all_decode:
            return False
        if problem.head_size in (64, 128):
            return _enable_gfx942_3d_wide_kv_load(problem, arch)
        return (
            problem.head_size == 256
            and _kv_storage_dtype(problem) is None
            and _gfx942_3d_tile_size_override(problem, arch=arch) is None
        )
    return False


def _num_q_blocks(
    problem: UnifiedAttentionProblem, block_q: int, *, decode_grid: bool = False
) -> int:
    """Length of the q-block launch axis: ``num_seqs`` on the all-decode grid
    (:func:`_use_decode_grid`), else the prefill upper bound
    ``total_q // block_q + num_seqs`` (each sequence may start mid-block)."""
    if decode_grid:
        if not problem.all_decode:
            raise ValueError(
                "the decode grid requires an all-decode problem "
                f"(max_seqlen_q == 1, got {problem.max_seqlen_q})"
            )
        return int(problem.num_seqs)
    return problem.total_q // block_q + problem.num_seqs


def _d256_decode_cohort(problem: UnifiedAttentionProblem) -> bool:
    """Predicate: true when this problem belongs to the D256 bf16 decode cohort.

    Intended for bf16, head_size=256, decode-only (all_decode=True) shapes; the
    architecture gate (gfx942/gfx950) is enforced by the dispatcher/caller.
    Excludes sliding window, softcap, sinks, ALiBi, and QQ-bias.
    """
    return (
        problem.head_size == 256
        and problem.dtype == "bf16"
        and problem.all_decode
        and not problem.use_fp8
        and problem.sliding_window == 0
        and problem.softcap == 0.0
        and not problem.use_sinks
        and not _has_score_bias(problem)
    )


def _env_enabled_true(var: str) -> bool:
    env = __import__("os").environ.get(var, "").strip().lower()
    return env in ("1", "on", "enable", "enabled", "yes", "true")


def _env_disabled(var: str) -> bool:
    env = __import__("os").environ.get(var, "").strip().lower()
    return env in ("0", "off", "disable", "disabled", "no", "false")


def _gfx1250_3d_num_waves() -> int:
    """gfx1250 3D decode cooperative multi-wave32 CTA width override
    (``HIPDNN_GFX1250_3D_WAVES`` in {1,2,4,8}).

    Returns ``-1`` (the default when unset / invalid) to mean *auto* — the
    tuning policy (:func:`_resolve_gfx1250_tiled3d`) picks the wave count from
    the problem shape. An explicit value in {1,2,4,8} pins it (overrides auto)."""
    env = __import__("os").environ.get("HIPDNN_GFX1250_3D_WAVES", "").strip()
    if env == "":
        return -1
    try:
        w = int(env)
    except ValueError:
        return -1
    return w if w in (1, 2, 4, 8) else -1


# ---------------------------------------------------------------------------
# gfx1250 3D decode tuning policy
# ---------------------------------------------------------------------------
# Single source of truth for *which config* the gfx1250 split-KV decode kernel
# runs for a given problem. Both the spec builder (kernel emission) and the
# cache key flow from one ``_resolve_gfx1250_tiled3d(problem)`` call, so the
# built kernel and its cache identity can never drift. This is the production
# routing path (not examples): the runtime calls it to auto-select per live
# shape. Empirical "best config per shape" knowledge from the examples sweeps is
# *distilled here* as policy, rather than living as logic in the harnesses.
# Hardened selection (occupancy gating, lever pairing) lands in this one place.


@dataclass(frozen=True)
class _ResolvedTiled3D:
    """Resolved gfx1250 3D decode knobs for one problem (see policy note above)."""

    num_segments: int
    num_waves: int
    waves_per_eu: Optional[int]
    kv_storage_dtype: Optional[str]
    tile_size_override: Optional[int]
    use_invariant_hoist: bool
    use_wide_kv_load: bool
    use_register_p: bool
    use_wide_lds_reads: bool
    use_dtla_prefetch: bool
    use_ds_tr_reads: bool
    use_fused_reduce: bool
    use_dpp_softmax: bool


def _resolve_gfx1250_tiled3d(
    problem: UnifiedAttentionProblem, arch: str
) -> _ResolvedTiled3D:
    """Resolve the gfx1250 3D decode config for ``problem`` (the tuning policy).

    Env knobs (``HIPDNN_GFX1250_3D_*``) override the policy for A/B work; with no
    env set this returns the production defaults. Behaviour-preserving extract of
    the former inline ``_tiled_3d_spec_from_problem`` gfx1250 branch.
    """
    dtla = _env_enabled_true("HIPDNN_GFX1250_3D_DTLA")
    dstr = _env_enabled_true("HIPDNN_GFX1250_3D_DSTR")
    wkv = _env_enabled_true("HIPDNN_GFX1250_3D_WKV")
    regp = _env_enabled_true("HIPDNN_GFX1250_3D_REGP")

    num_waves = _gfx1250_3d_num_waves()
    if num_waves == -1:  # auto: policy picks the wave count from the shape
        num_waves = 1
    # lever 1, default-on (transposed V + wide ds_load); auto-off when an incompatible
    # lever (multi-wave / double-buffer / register-P) is on.
    use_wide_lds_reads = (
        num_waves == 1
        and not wkv
        and not regp
        and not dtla
        and not dstr
        and not _env_disabled("HIPDNN_GFX1250_3D_WLDS")
    )
    return _ResolvedTiled3D(
        num_segments=_num_segments(problem, arch),
        num_waves=num_waves,
        waves_per_eu=_select_3d_waves_per_eu(problem, arch),
        kv_storage_dtype=_kv_storage_dtype(problem),
        tile_size_override=_gfx942_3d_tile_size_override(
            problem, arch
        ),  # None on gfx1250
        use_invariant_hoist=_env_enabled_true("HIPDNN_GFX1250_3D_HOIST"),
        use_wide_kv_load=wkv,
        use_register_p=regp,
        use_wide_lds_reads=use_wide_lds_reads,
        use_dtla_prefetch=dtla,
        use_ds_tr_reads=dstr,
        use_fused_reduce=_env_enabled_true("HIPDNN_GFX1250_3D_FRED"),
        # DPP row_xmask softmax reduction (VALU, not LDS port); default on,
        # disable via HIPDNN_GFX1250_3D_DPP=0.
        use_dpp_softmax=not _env_disabled("HIPDNN_GFX1250_3D_DPP"),
    )


def _tiled_3d_spec_from_problem(
    problem: UnifiedAttentionProblem,
    arch: str,
):
    from builders.common.attention_spec_builder import (
        _tiled_3d_spec_from_problem as _impl,
    )

    return _impl(problem, arch)


def _tiled_3d_segment_lds_bytes(spec) -> int:
    """Q[M,D], K[2,T,D] and V[T,D] in the gfx942/gfx950 3D schedule (P stays in
    registers).

    These tiles overlap in lifetime. Supported tile dimensions need no
    inter-allocation padding; the lowering aligns the final pool to 16 bytes.
    Use the LDS allocation type, not the global KV storage encoding.
    """
    from rocke.core.dtypes import dtype_info

    bits = dtype_info(spec.dtype_ir.name).encoded_bits
    if bits % 8:
        raise ValueError("tiled 3D LDS requires byte-addressable scalar elements")
    m, d, t = spec.block_m, spec.head_size, spec.tile_size
    size = (m * d + 3 * t * d) * (bits // 8)
    return (size + 15) & ~15


def _tiled_3d_reduce_lds_bytes(spec) -> int:
    """The reducer stores one F32 softmax factor per segment in LDS."""
    from .attention_split_kv_reduce import split_kv_reduce_lds_bytes

    return split_kv_reduce_lds_bytes(spec.num_segments)


def _strided_3d_lds_reason(segment, reduce, *, arch: str) -> Optional[str]:
    """Why the segment/reducer pair overflows ``arch`` LDS, or None if it fits."""
    from rocke.core.arch import ArchTarget

    target = ArchTarget.from_gfx(arch)
    for kind, used in (
        ("segment", _tiled_3d_segment_lds_bytes(segment)),
        ("reducer", _tiled_3d_reduce_lds_bytes(reduce)),
    ):
        if not target.fits_lds(used):
            return (
                f"strided 3D {kind} requires {used} B LDS, exceeding "
                f"{arch} capacity {target.lds_capacity_bytes} B "
                f"(head_size={segment.head_size}, tile_size={segment.tile_size})"
            )
    return None


def _validate_strided_3d_lds(segment, reduce, *, arch: str) -> None:
    reason = _strided_3d_lds_reason(segment, reduce, arch=arch)
    if reason is not None:
        raise ValueError(reason)


def _strided_3d_specs_from_problem(problem: UnifiedAttentionProblem, *, arch: str):
    """One spec policy for direct and dispatched non-paged decode."""
    if arch not in ("gfx942", "gfx950"):
        raise ValueError("strided KV decode targets gfx942/gfx950")
    segment_type, reduce_type, *_ = _tiled_3d_impl(arch)
    waves = _select_3d_waves_per_eu(problem, arch=arch)
    segment = segment_type(
        head_size=problem.head_size,
        block_size=problem.block_size,
        num_query_heads=problem.num_query_heads,
        num_kv_heads=problem.num_kv_heads,
        dtype=problem.dtype,
        use_sinks=problem.use_sinks,
        sliding_window=problem.sliding_window,
        has_softcap=problem.softcap > 0,
        use_alibi=problem.use_alibi,
        use_qq_bias=problem.use_qq_bias,
        num_segments=_num_segments(problem, arch),
        num_seqs=problem.num_seqs,
        waves_per_eu=waves,
        tile_size_override=(
            _gfx950_3d_tile_size_override(problem, arch=arch)
            if arch == "gfx950"
            else _gfx942_3d_tile_size_override(problem, arch=arch)
        ),
        kv_layout="strided",
        use_decode_grid=_use_decode_grid(problem, arch=arch),
        **(
            {"kv_cache_policy": _kv_cache_policy_3d(problem, arch=arch)}
            if arch in ("gfx942", "gfx950")
            else {}
        ),
    )
    reduce = reduce_type(
        head_size=problem.head_size,
        num_query_heads=problem.num_query_heads,
        num_kv_heads=problem.num_kv_heads,
        dtype=problem.dtype,
        num_segments=segment.num_segments,
        waves_per_eu=waves,
    )
    _validate_strided_3d_lds(segment, reduce, arch=arch)
    return segment, reduce


def _validate_strided_3d_spec(problem: UnifiedAttentionProblem, tuning_spec) -> None:
    """Reject explicit specs whose baked semantics disagree with the launch."""
    segment = tuning_spec.kernel_spec
    reduce = getattr(tuning_spec, "reduce_spec", None)
    if tuning_spec.path != "3d" or reduce is None:
        raise ValueError("strided decode requires segment and reduce specs")
    for name, expected in (
        ("kv_layout", "strided"),
        ("head_size", problem.head_size),
        ("block_size", problem.block_size),
        ("num_query_heads", problem.num_query_heads),
        ("num_kv_heads", problem.num_kv_heads),
        ("num_seqs", problem.num_seqs),
        ("dtype", problem.dtype),
        ("sliding_window", problem.sliding_window),
        ("has_softcap", problem.softcap > 0),
        ("use_sinks", False),
        ("use_alibi", False),
        ("use_qq_bias", False),
        ("kv_storage_dtype", None),
    ):
        if not hasattr(segment, name):
            raise ValueError(f"strided kernel_spec is missing {name}")
        if getattr(segment, name) != expected:
            raise ValueError(f"strided kernel_spec.{name} disagrees with problem")
    for name in (
        "head_size",
        "num_query_heads",
        "num_kv_heads",
        "dtype",
        "num_segments",
    ):
        if getattr(reduce, name) != getattr(segment, name):
            raise ValueError(f"strided reduce_spec.{name} disagrees with segment")
    # Strided decode writes no LSE (the runner refuses problem.emit_lse first),
    # and this branch returns before the paged LSE agreement check: a reduce
    # built with lse_ptr would not match the LSE-off launch signature.
    if getattr(reduce, "emit_lse", False):
        raise ValueError("strided reduce_spec cannot emit LSE")
    _validate_strided_3d_lds(segment, reduce, arch=tuning_spec.arch)


def _tiled_3d_cache_key(problem: UnifiedAttentionProblem, arch: str) -> Tuple:
    """HSACO cache key for the 3D split-KV segment + reduce pair.

    Same contract as ``_tiled_cache_key``: static fields plus resolved selector
    outputs, no raw dynamic shape field. Grid and workspace values that scale
    with the shape are keyed separately through ``_shape_key``.
    """
    decode_grid = _use_decode_grid(problem, arch)
    if decode_grid or _searches_at_runtime(arch, "3d"):
        # The decode grid indexes sequences directly and emits no search; a
        # runtime search reads the batch from num_seqs. Either way batch sizes
        # in different buckets share the kernel.
        search_iters = None
    elif arch == "gfx1250":
        search_iters = _binary_search_iters(problem, floor=BINARY_SEARCH_FALLBACK_ITERS)
    else:
        search_iters = _binary_search_iters(problem)
    base = (
        "tiled3d",
        # Index 1 is the arch, matching every other key family here (see
        # _assert_cache_key_arch). Previously absent: two arches built in one
        # process aliased to a single cached pipeline, and _get_3d_pipeline had
        # no way to check the key against the arch it compiles for.
        arch,
        search_iters,
        _heads_key(problem, arch, "3d"),
        problem.head_size,
        problem.block_size,
        problem.dtype,
        _window_key(problem, arch, "3d"),
        bool(problem.use_sinks),
        bool(problem.softcap > 0),
        bool(problem.use_alibi),
        bool(problem.use_qq_bias),
        bool(problem.use_additive_bias),
        _num_segments(problem, arch),
        _gfx942_3d_tile_size_override(problem, arch),
        _select_3d_waves_per_eu(problem, arch),
        _enable_gfx942_3d_wide_kv_load(problem, arch),
        _kv_storage_dtype(problem),
        _enable_i64_kv_addr_3d(problem, arch),
        decode_grid,
        _kv_cache_policy_3d(problem, arch),
        _gfx950_3d_tile_size_override(problem, arch),
        _kv_lds_swizzle_3d(problem, arch),
        _wave_page_id_load_3d(problem, arch),
    ) + _mask_key(problem)
    if problem.emit_lse:
        # Suffix only when on, so every LSE-off key is unchanged.
        base = base + ("lse",)
    if arch == "gfx1250":
        sp = _tiled_3d_spec_from_problem(problem, arch)
        return base + (
            sp.use_invariant_hoist,
            sp.use_wide_kv_load,
            sp.use_register_p,
            getattr(sp, "wmma_spacing", 0),
            getattr(sp, "num_waves", 1),
            getattr(sp, "use_wide_lds_reads", False),
            getattr(sp, "use_dtla_prefetch", False),
            getattr(sp, "use_ds_tr_reads", False),
            getattr(sp, "use_fused_reduce", False),
            getattr(sp, "use_dpp_softmax", False),
        )
    return base


def _runtime_kernarg_fields(spec_cls) -> Tuple[str, ...]:
    """The problem fields a tiled spec class reads as i32 kernargs, in ABI order.

    The spec class declares them (``RUNTIME_KERNARG_FIELDS``) so its body's
    params, the launch signature and the cache key read one tuple. A class
    declaring none bakes those fields into its IR.
    """
    return tuple(getattr(spec_cls, "RUNTIME_KERNARG_FIELDS", ()))


_TILED_SPEC_CLS: Dict[Tuple[str, str], type] = {}


def _tiled_spec_cls(arch: str, path: str) -> type:
    """The tiled ``path`` ("2d" or "3d" segment) spec class for ``arch``. Memoized:
    the cache keys read its class attributes on every launch."""
    key = (arch, path)
    if key not in _TILED_SPEC_CLS:
        impl = _tiled_2d_impl(arch) if path == "2d" else _tiled_3d_impl(arch)
        _TILED_SPEC_CLS[key] = impl[0]
    return _TILED_SPEC_CLS[key]


def _searches_at_runtime(arch: str, path: str) -> bool:
    """True when the tiled ``path`` body for ``arch`` derives its cu_q search trip
    count from the num_seqs kernarg (``RUNTIME_SEARCH_ITERS``), so num_seqs never
    reaches its IR."""
    return bool(getattr(_tiled_spec_cls(arch, path), "RUNTIME_SEARCH_ITERS", False))


def _heads_key(problem: UnifiedAttentionProblem, arch: str, path: str) -> Tuple:
    """The head counts as the tiled ``path`` body for ``arch`` bakes them: both
    counts, or only the GQA ratio when the counts are kernargs."""
    fields = _runtime_kernarg_fields(_tiled_spec_cls(arch, path))
    if "num_query_heads" in fields and "num_kv_heads" in fields:
        return ("gqa", problem.num_queries_per_kv)
    return (problem.num_query_heads, problem.num_kv_heads)


def _window_key(problem: UnifiedAttentionProblem, arch: str, path: str):
    """The sliding window as the tiled ``path`` body for ``arch`` bakes it: the size
    itself, or only whether there is one when the size is a kernarg."""
    if "sliding_window" in _runtime_kernarg_fields(_tiled_spec_cls(arch, path)):
        return problem.sliding_window > 0
    return problem.sliding_window


def runtime_kernarg_values(problem: UnifiedAttentionProblem) -> dict[str, int]:
    """Every runtime shape kernarg a tiled body can declare. The launcher packs
    only the ones its signature names."""
    return {
        "num_query_heads": int(problem.num_query_heads),
        "num_kv_heads": int(problem.num_kv_heads),
        "sliding_window": int(problem.sliding_window),
    }


def tiled_2d_signature(
    arch: str,
    dtype: str,
    *,
    kv_dtype: str | None = None,
    include_additive_bias: bool = False,
    emit_lse: bool = False,
) -> list[dict]:
    """Launch signature of the tiled 2D kernels built for ``arch``."""
    spec_cls, _, _ = _tiled_2d_impl(arch)
    return _attn_signature(
        dtype,
        include_bt_stride=True,
        include_qq_bias_stride=True,
        include_additive_bias=include_additive_bias,
        kv_dtype=kv_dtype,
        runtime_fields=_runtime_kernarg_fields(spec_cls),
        emit_lse=emit_lse,
    )


def tiled_3d_signatures(
    arch: str,
    dtype: str,
    *,
    kv_dtype: str | None = None,
    strided_kv: bool = False,
    include_additive_bias: bool = False,
    emit_lse: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Launch signatures of the tiled 3D segment and reduce kernels for ``arch``."""
    segment_cls, reduce_cls, _, _, _ = _tiled_3d_impl(arch)
    segment = _3d_signature(
        dtype,
        kv_dtype=kv_dtype,
        strided_kv=strided_kv,
        include_additive_bias=include_additive_bias,
        runtime_fields=_runtime_kernarg_fields(segment_cls),
    )
    reduce = _reduce_signature(
        dtype, emit_lse=emit_lse, runtime_fields=_runtime_kernarg_fields(reduce_cls)
    )
    return segment, reduce


def _3d_signature(
    dtype: str,
    *,
    kv_dtype: Optional[str] = None,
    strided_kv: bool = False,
    include_additive_bias: bool = False,
    runtime_fields: Sequence[str] = (),
):
    from rocke.helpers.spec import SignatureBuilder

    io_dtype = "f16" if dtype == "fp16" else "bf16"
    kv_io = kv_dtype if kv_dtype else io_dtype
    sb = (
        SignatureBuilder()
        .ptr("segm_output_ptr", "f32")
        .ptr("segm_max_ptr", "f32")
        .ptr("segm_expsum_ptr", "f32")
        .ptr("query_ptr", io_dtype)
        .ptr("key_cache_ptr", kv_io)
        .ptr("value_cache_ptr", kv_io)
        .ptr("sink_ptr", io_dtype)
        .ptr("block_tables_ptr", "i32")
        .ptr("seq_lens_ptr", "i32")
        .ptr("alibi_slopes_ptr", "f32")
        .ptr("qq_bias_ptr", "f32")
        .ptr("query_start_len_ptr", "i32")
        .scalar("scale", "f32")
        .scalar("k_scale", "f32")
        .scalar("v_scale", "f32")
        .scalar("softcap", "f32")
        .scalar("num_seqs", "i32")
        .scalar("block_table_stride", "i32")
        .scalar("qq_bias_stride0", "i32")
    )
    for name in runtime_fields:
        sb.scalar(name, "i32")
    # Conditional params, in the kernel's declaration order (bias, then strided KV).
    if include_additive_bias:
        append_additive_bias_signature(sb)
    if strided_kv:
        for prefix in ("k", "v"):
            sb.scalar(f"{prefix}_stride_batch_bytes", "i64")
            sb.scalar(f"{prefix}_stride_head_bytes", "i64")
            sb.scalar(f"{prefix}_stride_token_bytes", "i32")
            sb.scalar(f"{prefix}_span_bytes", "i32")
    return sb.build()


def _reduce_signature(
    dtype: str, *, emit_lse: bool = False, runtime_fields: Sequence[str] = ()
):
    from rocke.helpers.spec import SignatureBuilder

    io_dtype = "f16" if dtype == "fp16" else "bf16"
    sig = (
        SignatureBuilder()
        .ptr("output_ptr", io_dtype)
        .ptr("segm_output_ptr", "f32")
        .ptr("segm_max_ptr", "f32")
        .ptr("segm_expsum_ptr", "f32")
        .ptr("seq_lens_ptr", "i32")
    )
    for name in runtime_fields:
        sig = sig.scalar(name, "i32")
    if emit_lse:
        sig = sig.ptr("lse_ptr", "f32")
    return sig.build()


def _attn_signature(
    dtype: str,
    *,
    include_bt_stride: bool,
    include_qq_bias_stride: bool = False,
    include_additive_bias: bool = False,
    kv_dtype: Optional[str] = None,
    runtime_fields: Sequence[str] = (),
    emit_lse: bool = False,
):
    from rocke.helpers.spec import SignatureBuilder

    io_dtype = "f16" if dtype == "fp16" else "bf16"
    # K/V cache dtype defaults to the working dtype (bf16/fp16). The FP8
    # K/V path passes ``kv_dtype="fp8e4m3"`` so the signature uses 1-byte
    # pointers for K/V cache instead of 2-byte.
    kv_io = kv_dtype if kv_dtype else io_dtype
    sb = (
        SignatureBuilder()
        .ptr("output_ptr", io_dtype)
        .ptr("query_ptr", io_dtype)
        .ptr("key_cache_ptr", kv_io)
        .ptr("value_cache_ptr", kv_io)
        .ptr("sink_ptr", io_dtype)
        .ptr("block_tables_ptr", "i32")
        .ptr("seq_lens_ptr", "i32")
        .ptr("alibi_slopes_ptr", "f32")
        .ptr("qq_bias_ptr", "f32")
        .ptr("query_start_len_ptr", "i32")
        .scalar("scale", "f32")
        .scalar("k_scale", "f32")
        .scalar("v_scale", "f32")
        .scalar("out_scale", "f32")
        .scalar("softcap", "f32")
        .scalar("num_seqs", "i32")
    )
    if include_bt_stride:
        sb.scalar("block_table_stride", "i32")
    if include_qq_bias_stride:
        sb.scalar("qq_bias_stride0", "i32")
    for name in runtime_fields:
        sb.scalar(name, "i32")
    # Appended last, matching the kernel's conditional param declarations:
    # additive bias, then the LSE output (the tiled 2D builders declare
    # lse_ptr after declare_additive_bias_params).
    if include_additive_bias:
        append_additive_bias_signature(sb)
    if emit_lse:
        sb.ptr("lse_ptr", "f32")
    return sb.build()


def _attn_values(
    *,
    problem: UnifiedAttentionProblem,
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    softmax_scale: float,
    block_table,
    softcap: float,
    sinks,
    bt_stride: int,
    include_bt_stride: bool,
    alibi_slopes=None,
    qq_bias=None,
    qq_bias_stride_0: int = 0,
    include_qq_bias_stride: bool = False,
    additive_bias=None,
    additive_bias_batch_stride: int = 0,
    additive_bias_head_stride: int = 0,
    additive_bias_sq_stride: int = 0,
    include_additive_bias_strides: bool = False,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    out_scale: float = 1.0,
    lse=None,
    kv_addr_limit: _KvAddrLimit | None,
):
    _require_additive_bias(problem, additive_bias)
    # Production 2D and scalar launches and the torch direct-launch harnesses
    # pack kernargs here, so check the real K cache against what the compiled
    # kernel addresses (``kv_addr_limit``, from ``_spec_kv_addr_limit``). The 3D
    # path checks in ``_run_3d_tiled_on_stream``; the gfx1250 tiled_2d_verify
    # harness packs its own and is not covered.
    _check_kv_addr_width(problem, k, kv_addr_limit)
    vals = {
        "output_ptr": out,
        "query_ptr": q,
        "key_cache_ptr": k,
        "value_cache_ptr": v,
        "sink_ptr": sinks,
        "block_tables_ptr": block_table,
        "seq_lens_ptr": seqused_k,
        "alibi_slopes_ptr": alibi_slopes if alibi_slopes is not None else 0,
        "qq_bias_ptr": qq_bias if qq_bias is not None else 0,
        "additive_bias_ptr": additive_bias if additive_bias is not None else 0,
        "query_start_len_ptr": cu_seqlens_q,
        "scale": float(softmax_scale),
        "k_scale": float(k_scale),
        "v_scale": float(v_scale),
        "out_scale": float(out_scale),
        "softcap": float(softcap),
        "num_seqs": int(problem.num_seqs),
        **runtime_kernarg_values(problem),
    }
    if include_bt_stride:
        vals["block_table_stride"] = int(bt_stride)
    if include_qq_bias_stride:
        vals["qq_bias_stride0"] = int(qq_bias_stride_0)
    if include_additive_bias_strides:
        vals["additive_bias_batch_stride"] = int(additive_bias_batch_stride)
        vals["additive_bias_head_stride"] = int(additive_bias_head_stride)
        vals["additive_bias_sq_stride"] = int(additive_bias_sq_stride)
    if problem.emit_lse:
        vals["lse_ptr"] = lse
    return vals


class Attention3DExecution:
    """Own reusable scratch for one fixed 3D geometry and effective stream.

    Create with :func:`prepare_unified_attention_torch` outside a timed loop.
    Sequential launches reuse scratch; separate streams need separate owners.
    ``close`` waits for queued work before releasing bindings and storage.
    External captures always receive private scratch, independent of this owner.
    Caller-owned outer graphs and their bindings have a separate lifetime; do not
    close concurrently with an outer capture, and drain its capture stream.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._identity = None
        self._workspace = None
        self._arguments = None
        self._device = None
        self._stream = None
        self._closed = False
        self._graphs = OrderedDict()

    def launch(self, **overrides: Any) -> LaunchSummary:
        """Launch with prepared bindings, optionally replacing inputs or scalars.

        Geometry, layout, dtype, device and stream must remain fixed. Device
        length contents may change within the problem's validated maximum.
        """
        if self._arguments is None:
            raise RuntimeError("execution has not been prepared or is closed")
        arguments = dict(self._arguments, **overrides)
        arguments["execution"] = self
        return run_unified_attention_torch(**arguments)

    def close(self) -> None:
        """Drain the prepared stream and release this owner's resources.

        Caller-owned outer graphs and their capture streams require caller cleanup.
        Do not close concurrently with an outer capture using these bindings.
        """
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("execution is already submitting work")
        try:
            if self._closed:
                return
            if self._stream is not None:
                with _device_scope(self._device):
                    if _torch_stream_capturing():
                        raise RuntimeError("cannot close execution during capture")
                    wait_stream_and_release(self._stream)
            self._graphs.clear()
            self._workspace = None
            self._arguments = None
            self._closed = True
        finally:
            self._lock.release()

    def __enter__(self) -> Attention3DExecution:  # noqa: PYI034 - Python 3.10
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def prepare_unified_attention_torch(**arguments: Any) -> Attention3DExecution:
    """Validate, compile and warm up a reusable 3D execution outside timing.

    Accepts the same tensor arguments as ``run_unified_attention_torch``.
    Preparation launches once; use ``use_graph=False`` for prepared eager work.
    Call ``close`` at the completion boundary, or use a context manager.
    """
    if "execution" in arguments:
        raise ValueError("preparation creates its own execution owner")
    execution = Attention3DExecution()
    try:
        run_unified_attention_torch(**arguments, execution=execution)
        if execution._identity is None:
            raise ValueError("prepared execution requires a supported 3D path")
        with _device_scope(execution._device):
            wait_stream_and_release(execution._stream)
        execution._arguments = dict(arguments)
        return execution
    except BaseException:
        execution.close()
        raise


def clear_attention_3d_graph_cache() -> None:
    """Drain internal graph streams before releasing their captured resources."""
    with _3D_GRAPH_LOCK:
        if _torch_stream_capturing():
            raise RuntimeError("cannot clear the graph cache during capture")
        for entry in _3D_GRAPHS.values():
            with _device_scope(entry.device):
                wait_stream_and_release(entry.stream)
        _3D_GRAPHS.clear()


@dataclass(frozen=True)
class _Attention3DGraph:
    graph: Any
    refs: tuple[Any, ...]
    device: Any
    stream: int


def _run_3d_tiled(*, q, stream: int = 0, execution=None, **kwargs):
    """Keep allocation and complete pair submission on the owner's stream.

    For torch tensors that is a torch stream on Q's device (``stream=0`` picks
    torch's current one), so torch's allocator sees the scratch's stream. Other
    arrays launch on the HIP stream ``stream`` as given."""
    if is_torch_tensor(q):
        stream = _torch_owner_stream(q, stream, prepared=execution is not None)
    else:
        stream = int(stream)
    if execution is not None and not execution._lock.acquire(blocking=False):
        # Reject reentrant/concurrent submission instead of interleaving pairs.
        raise RuntimeError("execution is already submitting work")
    try:
        if execution is not None and execution._closed:
            raise RuntimeError("execution is closed")
        with _stream_scope(q, stream):
            return _run_3d_tiled_on_stream(
                q=q, stream=stream, execution=execution, **kwargs
            )
    finally:
        if execution is not None:
            execution._lock.release()


def _torch_owner_stream(q, stream: int, *, prepared: bool) -> int:
    """The torch stream a launch on torch tensors uses."""
    import torch
    from rocke.runtime.torch_interop import resolve_stream

    # An outer capture owns its active stream. The prepared eager stream is
    # retained only as geometry identity; captures never use its workspace.
    if prepared and _torch_stream_capturing():
        return int(torch.cuda.current_stream(q.device).cuda_stream)
    return resolve_stream(stream, device=q.device)


def _stream_scope(q, stream: int):
    """Make ``stream`` on Q's device torch's current stream for torch tensors, so
    workspaces torch allocates are ordered on it; nothing for other arrays."""
    if not is_torch_tensor(q):
        return nullcontext()
    import torch

    scope = ExitStack()
    scope.enter_context(torch.cuda.device(q.device))
    scope.enter_context(
        torch.cuda.stream(torch.cuda.ExternalStream(stream, device=q.device))
    )
    return scope


def _device_scope(device):
    """Torch's device context for a torch device; nothing for a HIP ordinal (the
    device of a non-torch array)."""
    if not is_torch_tensor(device):
        return nullcontext()
    import torch

    return torch.cuda.device(device)


def _run_3d_tiled_on_stream(
    *,
    problem: UnifiedAttentionProblem,
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    softmax_scale: float,
    block_table,
    softcap: float,
    sinks,
    bt_stride: int,
    warmup: int,
    attempts: int,
    alibi_slopes=None,
    qq_bias=None,
    qq_bias_stride_0: int = 0,
    additive_bias=None,
    additive_bias_batch_stride: int = 0,
    additive_bias_head_stride: int = 0,
    additive_bias_sq_stride: int = 0,
    stream: int = 0,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    use_graph: bool = True,
    tuning_spec=None,
    kv_cache_layout=None,
    execution=None,
    capture_refs=None,
    lse=None,
):
    """Launch the tiled 3D segment + reduce kernels.

    Mirrors AITER's 3D path:
      1. Compile (and cache) both kernels for this problem shape.
      2. Allocate the per-segment workspace tensors `segm_output`,
         `segm_max`, `segm_expsum`.
      3. Launch the 3D segment kernel with grid
         `(total_num_q_blocks, num_kv_heads, num_segments)`.
      4. Launch the reduce kernel with grid `(total_q, num_query_heads, 1)`.

    ``tuning_spec`` replaces the heuristic segment/reduce specs with the
    dispatcher's explicit pair.
    """
    _launch_arch = _resolve_attention_arch()
    if tuning_spec is not None:
        num_segments = int(tuning_spec.kernel_spec.num_segments)
        cache_key = tuning_spec.cache_key()
    else:
        num_segments = _num_segments(problem, _launch_arch)
        cache_key = _tiled_3d_cache_key(problem, _launch_arch)
    # Both branches: a pinned count is refused outright, and a capped one is
    # refused only when no split fits, since ``_num_segments`` floors at one
    # segment and a single segment can still overrun on a long enough prefill.
    # Lowering the count is the only lever either branch has, so there is
    # nothing left to try at that point.
    _check_3d_workspace_addr_width(problem, num_segments)
    # The spec saw problem.num_kv_blocks, which a caller can leave stale, so
    # check the real paged cache. gfx1250's 3D spec makes no i64 decision.
    if kv_cache_layout is None and _launch_arch in ("gfx942", "gfx950"):
        if cache_key not in _3D_KV_ADDR_LIMITS:
            segment_spec = (
                tuning_spec.kernel_spec
                if tuning_spec is not None
                else _tiled_3d_spec_from_problem(problem, _launch_arch)
            )
            _3D_KV_ADDR_LIMITS[cache_key] = _3d_spec_kv_addr_limit(
                problem, segment_spec, _launch_arch
            )
        _check_kv_addr_width(problem, k, _3D_KV_ADDR_LIMITS[cache_key])
    if kv_cache_layout is not None:
        cache_key = cache_key + ("strided_kv",)
    capturing = _torch_stream_capturing()
    if execution is not None:
        identity = (
            problem,
            cache_key,
            num_segments,
            q.device,
            execution._stream if capturing else int(stream),
            kv_cache_layout,
            tuple(
                _attention_tensor_layout(t)
                for t in (
                    q,
                    k,
                    v,
                    out,
                    cu_seqlens_q,
                    seqused_k,
                    block_table,
                    sinks,
                    alibi_slopes,
                    qq_bias,
                    additive_bias,
                    lse,
                )
            ),
            int(additive_bias_batch_stride),
            int(additive_bias_head_stride),
            int(additive_bias_sq_stride),
        )
        if execution._identity is None:
            if capturing:
                raise RuntimeError("prepare execution before external capture")
            execution._identity = identity
            execution._device, execution._stream = q.device, int(stream)
        elif execution._identity != identity:
            raise ValueError(
                "execution geometry, layout, device or stream changed; prepare again"
            )
    # Graph replay captures through torch, so it serves torch tensors only.
    if (
        use_graph
        and is_torch_tensor(q)
        and _enable_3d_graph_replay(problem, _launch_arch)
        and not capturing
    ):
        with _3D_GRAPH_LOCK:
            return _run_3d_graph(
                problem=problem,
                q=q,
                k=k,
                v=v,
                out=out,
                cu_seqlens_q=cu_seqlens_q,
                seqused_k=seqused_k,
                softmax_scale=softmax_scale,
                block_table=block_table,
                softcap=softcap,
                sinks=sinks,
                bt_stride=bt_stride,
                warmup=warmup,
                attempts=attempts,
                alibi_slopes=alibi_slopes,
                qq_bias=qq_bias,
                qq_bias_stride_0=qq_bias_stride_0,
                additive_bias=additive_bias,
                additive_bias_batch_stride=additive_bias_batch_stride,
                additive_bias_head_stride=additive_bias_head_stride,
                additive_bias_sq_stride=additive_bias_sq_stride,
                stream=stream,
                k_scale=k_scale,
                v_scale=v_scale,
                tuning_spec=tuning_spec,
                kv_cache_layout=kv_cache_layout,
                execution=execution,
                cache_key=cache_key,
                lse=lse,
            )

    prepared = _get_3d_pipeline(
        problem,
        cache_key,
        num_segments,
        arch=_launch_arch,
        tuning_spec=tuning_spec,
        strided_kv=kv_cache_layout is not None,
    )
    # External and internal captures own separate graph-private allocation.
    # Eager reuse is safe only under the owner's whole-pair submission lock.
    if execution is None or capturing or execution._workspace is None:
        from rocke.numeric.storage import element_type_of
        from rocke.runtime.device_array import device_workspace

        workspace = tuple(
            device_workspace(spec.shape, element_type_of(spec.dtype), like=q)
            for spec in _attention_3d_workspace_specs(problem, num_segments, q.device)
        )
        if execution is not None and not capturing:
            execution._workspace = workspace
    else:
        workspace = execution._workspace
    if capture_refs is not None:
        capture_refs.extend(workspace)
    segm_output, segm_max, segm_expsum = workspace
    if _launch_arch == "gfx1250":
        _fill_workspace(segm_max, -1e30)
        _fill_workspace(segm_expsum, 0.0)
        _fill_workspace(segm_output, 0.0)

    _require_additive_bias(problem, additive_bias)
    seg_vals = {
        "segm_output_ptr": segm_output,
        "segm_max_ptr": segm_max,
        "segm_expsum_ptr": segm_expsum,
        "query_ptr": q,
        "key_cache_ptr": k,
        "value_cache_ptr": v,
        "sink_ptr": sinks,
        "block_tables_ptr": block_table,
        "seq_lens_ptr": seqused_k,
        "alibi_slopes_ptr": alibi_slopes if alibi_slopes is not None else 0,
        "qq_bias_ptr": qq_bias if qq_bias is not None else 0,
        "additive_bias_ptr": additive_bias if additive_bias is not None else 0,
        "query_start_len_ptr": cu_seqlens_q,
        "scale": float(softmax_scale),
        "k_scale": float(k_scale),
        "v_scale": float(v_scale),
        "softcap": float(softcap),
        "num_seqs": int(problem.num_seqs),
        "block_table_stride": int(bt_stride),
        "qq_bias_stride0": int(qq_bias_stride_0),
        "additive_bias_batch_stride": int(additive_bias_batch_stride),
        "additive_bias_head_stride": int(additive_bias_head_stride),
        "additive_bias_sq_stride": int(additive_bias_sq_stride),
        **runtime_kernarg_values(problem),
    }
    if kv_cache_layout is not None:
        seg_vals.update(kv_cache_layout.arguments())
    red_vals = {
        "output_ptr": out,
        "segm_output_ptr": segm_output,
        "segm_max_ptr": segm_max,
        "segm_expsum_ptr": segm_expsum,
        "seq_lens_ptr": seqused_k,
        **runtime_kernarg_values(problem),
    }
    if problem.emit_lse:
        red_vals["lse_ptr"] = lse
    # hipStreamSynchronize is illegal while a stream is capturing, and the
    # default LaunchConfig.fence=True path does exactly that. Frameworks
    # that wrap the whole forward in torch.cuda.graph (vLLM, an outer
    # microbench) skip the internal hipGraph above; this keeps the two
    # eager launches capturable. Compile/load still needs a warmup outside
    # capture; scratch allocation is captured through Torch's allocator.
    return _launch_3d_pipeline(
        prepared, seg_vals, red_vals, stream, capturing=capturing
    )


def _attention_tensor_layout(tensor):
    """Layout identity without reading device contents or retaining storage."""
    if tensor is None:
        return None
    return (
        str(getattr(tensor, "device", None)),
        str(getattr(tensor, "dtype", None)),
        tuple(getattr(tensor, "shape", ())),
        tuple(tensor.stride()) if hasattr(tensor, "stride") else (),
    )


def _run_3d_graph(
    *,
    problem,
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    softmax_scale,
    block_table,
    softcap,
    sinks,
    bt_stride,
    warmup,
    attempts,
    alibi_slopes,
    qq_bias,
    qq_bias_stride_0,
    additive_bias,
    additive_bias_batch_stride,
    additive_bias_head_stride,
    additive_bias_sq_stride,
    stream,
    k_scale,
    v_scale,
    tuning_spec,
    kv_cache_layout,
    execution,
    cache_key,
    lse=None,
):
    """Paired, bounded graph ownership; called under the graph submission lock."""
    graph_key = (
        problem,
        cache_key,
        kv_cache_layout,
        int(problem.total_q),
        int(stream),
        tuple(
            (
                _attention_tensor_layout(t),
                int(t.data_ptr()) if hasattr(t, "data_ptr") else 0,
            )
            for t in (
                q,
                k,
                v,
                out,
                cu_seqlens_q,
                seqused_k,
                block_table,
                sinks,
                alibi_slopes,
                qq_bias,
                additive_bias,
                lse,
            )
        ),
        id(q),
        id(k),
        id(v),
        id(out),
        id(cu_seqlens_q),
        id(seqused_k),
        id(block_table),
        id(sinks) if sinks is not None else 0,
        id(alibi_slopes) if alibi_slopes is not None else 0,
        id(qq_bias) if qq_bias is not None else 0,
        id(additive_bias) if additive_bias is not None else 0,
        id(lse) if lse is not None else 0,
        float(softmax_scale),
        float(k_scale),
        float(v_scale),
        float(softcap),
        int(bt_stride),
        int(qq_bias_stride_0),
        int(additive_bias_batch_stride),
        int(additive_bias_head_stride),
        int(additive_bias_sq_stride),
    )
    graphs = _3D_GRAPHS if execution is None else execution._graphs
    entry = graphs.get(graph_key)
    if entry is None:
        capacity = _3D_GRAPH_CAPACITY if execution is None else 1
        if len(graphs) >= capacity:
            # A cold replacement waits only for the evicted entry's stream.
            # No retired queue can grow behind the bounded resident cache.
            oldest_key = next(iter(graphs))
            oldest = graphs[oldest_key]
            import torch

            with torch.cuda.device(oldest.device):
                wait_stream_and_release(oldest.stream)
            del graphs[oldest_key]
        import torch

        # Build/load launchers and warm up before graph-private allocation.
        _run_3d_tiled_on_stream(
            problem=problem,
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            softmax_scale=softmax_scale,
            block_table=block_table,
            softcap=softcap,
            sinks=sinks,
            bt_stride=bt_stride,
            warmup=warmup,
            attempts=attempts,
            alibi_slopes=alibi_slopes,
            qq_bias=qq_bias,
            qq_bias_stride_0=qq_bias_stride_0,
            additive_bias=additive_bias,
            additive_bias_batch_stride=additive_bias_batch_stride,
            additive_bias_head_stride=additive_bias_head_stride,
            additive_bias_sq_stride=additive_bias_sq_stride,
            stream=stream,
            k_scale=k_scale,
            v_scale=v_scale,
            use_graph=False,
            execution=execution,
            tuning_spec=tuning_spec,
            kv_cache_layout=kv_cache_layout,
            lse=lse,
        )
        wait_stream_and_release(int(stream))
        refs = []
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            capture_stream = int(torch.cuda.current_stream().cuda_stream)
            with no_fence():
                _run_3d_tiled_on_stream(
                    problem=problem,
                    q=q,
                    k=k,
                    v=v,
                    out=out,
                    cu_seqlens_q=cu_seqlens_q,
                    seqused_k=seqused_k,
                    softmax_scale=softmax_scale,
                    block_table=block_table,
                    softcap=softcap,
                    sinks=sinks,
                    bt_stride=bt_stride,
                    warmup=warmup,
                    attempts=attempts,
                    alibi_slopes=alibi_slopes,
                    qq_bias=qq_bias,
                    qq_bias_stride_0=qq_bias_stride_0,
                    additive_bias=additive_bias,
                    additive_bias_batch_stride=additive_bias_batch_stride,
                    additive_bias_head_stride=additive_bias_head_stride,
                    additive_bias_sq_stride=additive_bias_sq_stride,
                    # torch.cuda.graph captures on its own current stream;
                    # launching on the caller's raw stream records no nodes.
                    stream=int(torch.cuda.current_stream().cuda_stream),
                    k_scale=k_scale,
                    v_scale=v_scale,
                    use_graph=False,
                    capture_refs=refs,
                    tuning_spec=tuning_spec,
                    kv_cache_layout=kv_cache_layout,
                    lse=lse,
                )
        # Capture has ended. Drain its raw-launch argument bucket; graph entry
        # refs own scratch and all captured tensors from here through eviction.
        wait_stream_and_release(capture_stream)
        entry = _Attention3DGraph(
            graph,
            tuple(refs)
            + (
                q,
                k,
                v,
                out,
                cu_seqlens_q,
                seqused_k,
                block_table,
                sinks,
                alibi_slopes,
                qq_bias,
                additive_bias,
            )
            # Keep the LSE output alive with the graph only when it is written,
            # so the LSE-off entry keeps exactly its previous reference set.
            + ((lse,) if lse is not None else ()),
            q.device,
            int(stream),
        )
        graphs[graph_key] = entry
    graphs.move_to_end(graph_key)
    # The boundary established the caller's effective Torch stream.
    entry.graph.replay()
    if _resolved_fence(True):
        wait_stream_and_release(int(stream))
    else:
        retain_for_stream(int(stream), entry)
    return LaunchSummary(launches=2)


@dataclass(frozen=True)
class _Attention3DPrepared:
    pipeline: PipelineLauncher
    seg_config: LaunchConfig
    red_config: LaunchConfig


@dataclass(frozen=True)
class _Attention2DLaunchMeta:
    grid: Tuple[int, int, int]
    block: Tuple[int, int, int]
    # What the compiled kernel addresses, from ``_spec_kv_addr_limit``. None skips
    # the launch-time width check, so callers built before the field still work.
    kv_addr_limit: _KvAddrLimit | None = None


# Compiled state is shared; scratch belongs to an execution, invocation or graph.
_3D_PIPELINES: Dict[Tuple, _Attention3DPrepared] = {}
_3D_GRAPH_CAPACITY = 8
_3D_GRAPH_LOCK = RLock()
_3D_GRAPHS: OrderedDict[tuple, _Attention3DGraph] = OrderedDict()
_2D_LAUNCHERS: Dict[Tuple, KernelLauncher] = {}
_2D_LAUNCH_META: Dict[Tuple, _Attention2DLaunchMeta] = {}
# Per-cache-key ``_spec_kv_addr_limit`` of the default-route spec. The spec is a
# function of the cache key, so it is built once per kernel, not per total_q.
_2D_KV_ADDR_LIMITS: dict[tuple, _KvAddrLimit | None] = {}
# The same for the 3D segment kernel, from ``_3d_spec_kv_addr_limit``.
_3D_KV_ADDR_LIMITS: dict[tuple, _KvAddrLimit | None] = {}
_2D_GRAPHS: Dict[Tuple, Any] = {}
_2D_GRAPH_REFS: Dict[Tuple, Tuple[Any, ...]] = {}
_SCALAR_LAUNCHERS: Dict[Tuple, KernelLauncher] = {}


def _launch_3d_pipeline(prepared, seg_vals, red_vals, stream, *, capturing: bool):
    """Launch segment+reduce, without a stream fence while capturing."""
    if capturing:
        with no_fence():
            return prepared.pipeline(
                (seg_vals, red_vals),
                (prepared.seg_config, prepared.red_config),
                stream=int(stream),
            )
    result = prepared.pipeline(
        (seg_vals, red_vals),
        (prepared.seg_config, prepared.red_config),
        stream=int(stream),
    )
    if _resolved_fence(prepared.red_config.fence):
        # The reducer's fence also completes the segment. Release its retained
        # arguments so repeated synchronous calls do not accumulate scratch.
        release_retained_for_stream(int(stream))
    return result


# The dispatcher's ``AttentionTuningSpec`` satisfies this; the runtime only
# compiles ``build()`` under ``cache_key()`` and launches its geometry.
_EXPLICIT_TUNING_ATTRS = (
    "arch",
    "path",
    "kernel_spec",
    "compile_backend",
    "allow_unsupported",
    "cache_key",
    "build",
    "launch_grid",
    "launch_block",
    "with_num_kv_blocks",
)


def _require_explicit_tuning_spec(tuning_spec) -> None:
    """Reject a tuning spec that does not carry the launch contract."""
    missing = [
        name for name in _EXPLICIT_TUNING_ATTRS if not hasattr(tuning_spec, name)
    ]
    if missing:
        raise TypeError(
            "tuning spec is missing "
            + ", ".join(missing)
            + "; required attributes are "
            + ", ".join(_EXPLICIT_TUNING_ATTRS)
        )


def _explicit_path_supported(
    problem: UnifiedAttentionProblem, tuning_spec, kind: str, arch: str
) -> Tuple[bool, str]:
    """Problem-shape support for a path, with or without an explicit spec.

    A tuning spec is a knob combination, not proof the problem is runnable.
    ``AttentionTuningSpec.allow_unsupported`` is the only bypass.
    """
    # LSE eligibility is an output contract, not a coverage gate: the
    # allow_unsupported escape hatch must not skip it (a keyless row would
    # silently drop an attention sink, or an arch without the store would
    # write no LSE at all).
    rejected = _reject_lse(
        problem,
        _canonical_arch_for_selection(arch),
        "3d" if kind == "3d" else "tiled 2D",
    )
    if rejected is not None:
        return rejected
    if tuning_spec is not None and tuning_spec.allow_unsupported:
        return True, f"explicit {kind} tuning spec (unsupported override)"
    if kind == "3d":
        if (
            tuning_spec is not None
            and getattr(tuning_spec.kernel_spec, "use_decode_grid", False)
            and not problem.all_decode
        ):
            return False, "use_decode_grid requires an all-decode problem"
        return supports_native_unified_attention_3d_tiled(problem, arch)
    if kind == "2d":
        return supports_native_unified_attention_tiled(problem, arch)
    raise ValueError(f"unknown attention path kind {kind!r}")


def select_auto_path(problem: UnifiedAttentionProblem, arch: str) -> str:
    """The path ``auto`` tries for ``problem`` on ``arch``: ``select_path(arch)``,
    except an LSE request the tiled 2D gate declines goes to split-KV.

    Only split-KV and tiled 2D write LSE (the scalar fallback writes none), so
    when tiled 2D cannot take a 2D-routed LSE request, split-KV is the one path
    left that can. Example: gfx942 D256 bf16 prefill at block size 32, whose
    LSE-off form runs on the 4-warp builder (no LSE store) and whose default
    tiled spec exceeds the LDS budget. LSE off, this is ``select_path(arch)``.
    """
    path = problem.select_path(arch)
    if (
        path == "2d"
        and problem.emit_lse
        and not _explicit_path_supported(problem, None, "2d", arch)[0]
    ):
        return "3d"
    return path


def _recommend_graph_replay(problem: UnifiedAttentionProblem) -> bool:
    """Graph-vs-ungraph heuristic.

    CUDA-graph capture only removes *per-launch host overhead* (the Python
    dispatch + kernarg pack + ``hipModuleLaunchKernel``), so it pays off exactly
    when that overhead is a large fraction of the kernel time:

      * **decode** (``max_seqlen_q == 1``)  -- the kernel is tiny, overhead
        dominates; tensors are stable across steps so the captured graph
        replays. (The 3D split-KV decode path uses this.)
      * **short prefill** (``max_seqlen_q <= 768``, the light-narrow regime)
        -- 1-2 KV tiles, so overhead is a big fraction; graphing wins several
        times over.

    **Long prefill** (``q > 768``) is kernel-bound: the overhead is noise and
    its tensors usually differ per call, so graphing would only add recapture
    cost. -> ungraph. Feature-flagged shapes (sinks/alibi/qq/softcap/sw/fp8) are
    excluded for now. The dispatcher only engages an internal graph when the
    caller is not already capturing (frameworks that graph the whole forward
    take precedence)."""
    if problem.use_sinks or _has_score_bias(problem):
        return False
    if problem.softcap > 0 or problem.sliding_window > 0 or problem.use_fp8:
        return False
    return problem.max_seqlen_q <= 768


def _graph_env_enabled(var: str) -> bool:
    env = __import__("os").environ.get(var, "").strip().lower()
    return env not in ("0", "off", "disable", "disabled", "no", "false")


def _enable_3d_graph_replay(problem: UnifiedAttentionProblem, arch: str) -> bool:

    if arch == "gfx942":
        if not _recommend_graph_replay(problem):
            return False
        return _graph_env_enabled("HIPDNN_GFX942_3D_GRAPH")
    if arch == "gfx1250":
        # Decode / short-q 3D is launch-overhead bound. CUDA-graph capture is
        # gfx942-validated; keep gfx1250 opt-in until the ROCm graph path is
        # exercised (``HIPDNN_GFX1250_3D_GRAPH=1``).
        if problem.max_seqlen_q > 768:
            return False
        if _has_score_bias(problem) or problem.softcap > 0:
            return False
        if problem.sliding_window > 0:
            return False
        env = (
            __import__("os").environ.get("HIPDNN_GFX1250_3D_GRAPH", "").strip().lower()
        )
        return env in ("1", "on", "enable", "enabled", "yes", "true")
    if arch == "gfx950":
        # Decode / short-q 3D is launch-overhead bound. Keep replay opt-in
        # until it is the production default (``HIPDNN_GFX950_3D_GRAPH=1``).
        # Skipped when the caller is already capturing so an outer
        # torch.cuda.graph wins.
        if not _recommend_graph_replay(problem):
            return False
        env = __import__("os").environ.get("HIPDNN_GFX950_3D_GRAPH", "").strip().lower()
        return env in ("1", "on", "enable", "enabled", "yes", "true")
    return False


def _enable_2d_graph_replay(problem: UnifiedAttentionProblem, arch: str) -> bool:
    """Auto-graph the 2D prefill launch for the short-context regime where the
    light-narrow kernel is host-overhead-bound (see _recommend_graph_replay)."""
    if arch != "gfx942":
        return False
    if problem.max_seqlen_q <= 1 or not _recommend_graph_replay(problem):
        return False
    return _graph_env_enabled("HIPDNN_GFX942_2D_GRAPH")


# Sentinel: 2D graph path could not handle the problem -> caller falls through.
_GRAPH_FALLBACK = object()


def _cheap_2d_sig(problem) -> Tuple:
    """Cheap shape-signature that determines the 2D kernel in a fixed-env
    process (the kernel is a deterministic function of these problem fields).
    Lets the graph fast path skip the supports + cache_key selector work
    on replay. Env/monkeypatch changes (sweeps) invalidate via ``_2D_GRAPHS``
    being cleared, so the signature need not encode the env knobs."""
    return (
        "2dg",
        problem.head_size,
        problem.num_query_heads,
        problem.num_kv_heads,
        problem.block_size,
        problem.dtype,
        problem.max_seqlen_q,
        problem.max_seqlen_k,
        problem.num_seqs,
        problem.sliding_window,
        bool(problem.use_sinks),
        float(problem.softcap),
        bool(problem.use_alibi),
        bool(problem.use_qq_bias),
        bool(problem.use_additive_bias),
        bool(problem.use_fp8),
        int(problem.total_q),
    ) + _mask_key(problem)


def _run_2d_graphed(
    problem,
    *,
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    softmax_scale,
    block_table,
    softcap,
    sinks,
    bt_stride,
    alibi_slopes,
    qq_bias,
    qq_bias_stride_0,
    additive_bias,
    additive_bias_batch_stride,
    additive_bias_head_stride,
    additive_bias_sq_stride,
    k_scale,
    v_scale,
    out_scale,
    stream,
):
    """Look up (or build once) + replay a CUDA graph around the single 2D launch.

    The graph cache is keyed on a cheap shape signature + tensor identities +
    scalar args, looked up BEFORE any selector work -- so a replay (the steady
    state: benchmarks, frameworks that reuse KV/IO buffers) skips supports +
    cache_key + the kernarg pack entirely, leaving only the ~us key build +
    ``graph.replay()``. A new buffer set rebuilds (correctness). Returns
    ``_GRAPH_FALLBACK`` if the shape isn't tiled-supported so the caller can take
    the non-graph path. Tensors + kernarg pack are held alive in
    ``_2D_GRAPH_REFS``."""
    graph_key = _cheap_2d_sig(problem) + (
        int(stream),
        id(q),
        id(k),
        id(v),
        id(out),
        id(cu_seqlens_q),
        id(seqused_k),
        id(block_table),
        id(sinks) if sinks is not None else 0,
        id(alibi_slopes) if alibi_slopes is not None else 0,
        id(qq_bias) if qq_bias is not None else 0,
        id(additive_bias) if additive_bias is not None else 0,
        float(softmax_scale),
        float(k_scale),
        float(v_scale),
        float(softcap),
        int(bt_stride),
        int(qq_bias_stride_0),
        int(additive_bias_batch_stride),
        int(additive_bias_head_stride),
        int(additive_bias_sq_stride),
    )
    graph = _2D_GRAPHS.get(graph_key)
    if graph is not None:
        graph.replay()
        return None
    # Miss: the full build path (selectors + launcher + kernarg pack + capture).
    _launch_arch_2dg = _resolve_attention_arch()
    ok_t, _reason = supports_native_unified_attention_tiled(problem, _launch_arch_2dg)
    if not ok_t:
        return _GRAPH_FALLBACK
    key = _tiled_cache_key(problem, _launch_arch_2dg)
    launcher = _get_2d_launcher(problem, key, arch=_launch_arch_2dg)
    meta = _get_2d_launch_meta(problem, key, arch=_launch_arch_2dg)
    vals = _attn_values(
        problem=problem,
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=seqused_k,
        softmax_scale=softmax_scale,
        block_table=block_table,
        softcap=softcap,
        sinks=sinks,
        bt_stride=bt_stride,
        include_bt_stride=True,
        alibi_slopes=alibi_slopes,
        qq_bias=qq_bias,
        qq_bias_stride_0=qq_bias_stride_0,
        include_qq_bias_stride=True,
        additive_bias=additive_bias,
        additive_bias_batch_stride=additive_bias_batch_stride,
        additive_bias_head_stride=additive_bias_head_stride,
        additive_bias_sq_stride=additive_bias_sq_stride,
        include_additive_bias_strides=True,
        k_scale=k_scale,
        v_scale=v_scale,
        out_scale=out_scale,
        kv_addr_limit=meta.kv_addr_limit,
    )
    cfg = LaunchConfig(grid=meta.grid, block=meta.block, stream=int(stream))

    def _do():
        launcher(vals, config=cfg)

    # Warm OUTSIDE capture (compile already happened in _get_2d_launcher; this
    # primes the module + produces the correct `out`).
    with no_fence():
        _do()
    # Only the graph capture below needs torch; the launch and kernel-argument
    # checks above run without it.
    import torch

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with no_fence():
            _do()
    _2D_GRAPHS[graph_key] = graph
    _2D_GRAPH_REFS[graph_key] = (
        vals,
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        seqused_k,
        block_table,
        sinks,
        alibi_slopes,
        qq_bias,
        additive_bias,
    )
    graph.replay()
    return None


def _torch_stream_capturing() -> bool:
    """Whether torch is capturing a graph on its current stream. Never imports
    torch: a process that has not imported it has no torch capture to be in."""
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _fill_workspace(workspace, value: float) -> None:
    """Set every element of a 3D workspace array (see ``device_workspace``)."""
    if is_torch_tensor(workspace):
        workspace.fill_(value)
    else:
        import numpy as np

        workspace.write(np.full(workspace.shape, value, np.float32))


def _attention_3d_workspace_specs(
    problem: UnifiedAttentionProblem,
    num_segments: int,
    device,
) -> Tuple[WorkspaceSpec, WorkspaceSpec, WorkspaceSpec]:
    """CK Tile-style workspace declaration for the split-KV 3D pipeline.

    This is the Python equivalent of FMHA forward split-KV's
    `lse_acc_ptr` + `o_acc_ptr` sizing in
    `example/ck_tile/01_fmha/fmha_fwd_runner.hpp`: all scratch shapes
    are derived from the problem up front and passed to the segment and reduce
    kernels by pointer. The launcher allocates them per invocation, of the
    caller's array kind (``device_workspace``); captured torch allocations use
    torch's graph-private pool. The dtype is numpy's, so byte accounting needs
    no torch.
    """
    import numpy as np

    f32 = np.dtype(np.float32)

    return (
        WorkspaceSpec(
            "segm_output",
            (problem.total_q, problem.num_query_heads, num_segments, problem.head_size),
            f32,
            device,
        ),
        WorkspaceSpec(
            "segm_max",
            (problem.total_q, problem.num_query_heads, num_segments),
            f32,
            device,
        ),
        WorkspaceSpec(
            "segm_expsum",
            (problem.total_q, problem.num_query_heads, num_segments),
            f32,
            device,
        ),
    )


# One past the largest element offset a signed 32-bit index reaches. The
# additive-bias check carries its own copy of this value: same number, different
# contract (that one bounds a caller's bias layout, this one the workspace the
# launcher allocates), and sharing a name would couple two unrelated limits.
_WORKSPACE_I32_INDEX_LIMIT = 2**31


def _3d_workspace_max_index(problem: UnifiedAttentionProblem, num_segments: int) -> int:
    """Largest element index the 3D pipeline forms into the segment workspace.

    ``segm_output`` is ``[total_q, num_query_heads, num_segments, head_size]``
    and dominates ``segm_{max,expsum}``, which share its three outer axes and
    drop ``head_size``. Both kernels address it with the i32 strides built in
    their ``segm_output`` / ``segm_ml`` descriptors, so the reach of the
    contiguous layout is ``numel - 1``.

    The product is written out rather than read off
    ``_attention_3d_workspace_specs``, which would keep the two in step by
    construction but is much more expensive per call: it builds three
    ``WorkspaceSpec`` objects, and both the split rule and the dispatcher's
    ``validate`` call this on every candidate. ``test_max_index_matches_the_workspace_specs`` pins the two
    forms together instead.
    """
    return (
        problem.total_q * problem.num_query_heads * num_segments * problem.head_size
    ) - 1


def _check_3d_workspace_addr_width(
    problem: UnifiedAttentionProblem, num_segments: int
) -> None:
    """Refuse a split-KV launch whose segment workspace overruns i32 addressing.

    The segment kernel stores ``segm_output`` (and the reduce reads it back)
    through i32 element offsets, so an index at or past ``2**31`` wraps
    negative and the store lands outside the allocation: an illegal access,
    not a wrong number. Measured on gfx942: a workspace of exactly ``2**31``
    elements reaches index ``2**31 - 1`` and runs clean, one query token more
    faults with ``hipErrorIllegalAddress``. The bound is therefore on the
    index, not the element count, and it is the same rule
    ``_validate_additive_bias`` applies to the bias tensor.

    This is the last gate and it runs on both branches of the launch, but it
    should rarely fire on the heuristic one. A count nobody chose is capped
    first: the split rule caps its own result (``_num_segments``) and the
    dispatcher's ``validate`` skips a fixed-segment variant whose workspace
    overruns, so the default route normally runs at a smaller split instead of
    refusing. ``select_auto_path`` sends an LSE request the tiled 2D gate
    declines to split-KV, so ``backend="auto"`` on gfx942 D256 block-size 32
    reaches these sizes: a 65536-token, 32-head prefill prefers 8 segments,
    twice the bound, and now runs at 4.

    Two cases still reach the raise. A count pinned through a tuning spec is
    refused outright, because silently running a different one would make the
    measurement meaningless. And a capped count is refused when even a single
    segment overruns, which a long enough prefill does (32 seqs of 8193 tokens
    at Hq 32, D256 is past the bound at one segment): the cap floors at one, so
    there is no smaller split left to fall back to.
    """
    max_idx = _3d_workspace_max_index(problem, num_segments)
    if max_idx >= _WORKSPACE_I32_INDEX_LIMIT:
        nbytes = (max_idx + 1) * 4
        raise NotImplementedError(
            f"split-KV 3D segment workspace max element index {max_idx} "
            f"exceeds the kernels' i32 addressing (< 2**31): "
            f"total_q={problem.total_q} x num_query_heads="
            f"{problem.num_query_heads} x num_segments={num_segments} x "
            f"head_size={problem.head_size} is {nbytes / 2**30:.2f} GiB of f32. "
            "Lower num_segments or split the launch"
        )


def attention_3d_workspace_nbytes(
    problem: UnifiedAttentionProblem,
    *,
    arch: str,
    device=None,
) -> int:
    """Return required split-KV 3D workspace bytes for `problem`.

    Public helper for tests/bench harnesses that want to report scratch
    usage before dispatch. The `device` value only matters for the
    eventual allocation, not byte accounting.

    ``arch`` is required: segmentation differs per arch, so a workspace sized
    against the live device would be the wrong size for any cross-arch or AOT
    query. Callers that genuinely mean "this box" pass the resolved arch
    explicitly.
    """
    return WorkspacePool.required_nbytes(
        _attention_3d_workspace_specs(problem, _num_segments(problem, arch), device)
    )


def _shape_key(cache_key: tuple, problem: UnifiedAttentionProblem) -> tuple:
    """Extend a binary cache key with the shape values the launch derives from.

    The tiled binaries are shared across batch counts, token counts and, where
    the body reads them as kernargs, head counts, but the grids (``total_q //
    block_q + num_seqs`` by the kv or query heads), the 3D reduce grid and the
    3D workspace are not. Everything cached per launch geometry keys on this.
    """
    return cache_key + (
        "total_q",
        int(problem.total_q),
        "num_seqs",
        int(problem.num_seqs),
        "heads",
        int(problem.num_query_heads),
        int(problem.num_kv_heads),
    )


def _tiled_3d_kernels(
    problem: UnifiedAttentionProblem,
    arch: str,
    num_segments: int,
    *,
    strided_kv: bool = False,
):
    """The tiled 3D segment and reduce ``KernelDef``s the production path builds."""
    (
        _,
        UnifiedAttentionReduceTiledSpec,
        build_unified_attention_3d_tiled,
        build_unified_attention_reduce_tiled,
        _,
    ) = _tiled_3d_impl(arch)
    if strided_kv:
        segment_spec, reduce_spec = _strided_3d_specs_from_problem(problem, arch=arch)
    else:
        segment_spec = _tiled_3d_spec_from_problem(problem, arch)
        reduce_spec = UnifiedAttentionReduceTiledSpec(
            head_size=problem.head_size,
            num_query_heads=problem.num_query_heads,
            num_kv_heads=problem.num_kv_heads,
            dtype=problem.dtype,
            num_segments=num_segments,
            waves_per_eu=_select_3d_waves_per_eu(problem, arch),
            # Only when on: gfx1250's reduce spec has no such field.
            **({"emit_lse": True} if problem.emit_lse else {}),
        )
    return (
        build_unified_attention_3d_tiled(segment_spec, arch=arch),
        build_unified_attention_reduce_tiled(reduce_spec, arch=arch),
    )


def _get_3d_pipeline(
    problem: UnifiedAttentionProblem,
    cache_key: Tuple,
    num_segments: int,
    *,
    arch: str,
    tuning_spec=None,
    strided_kv: bool = False,
) -> _Attention3DPrepared:
    """Compile+cache the (segment, reduce) pair for ``cache_key``.

    ``arch`` is required and must be the arch ``cache_key`` was built with; see
    :func:`_assert_cache_key_arch` for why it is passed rather than re-resolved.
    """
    _assert_cache_key_arch(cache_key, arch, "_get_3d_pipeline")
    # The prepared pipeline owns both launch grids and the workspace, so it is
    # per shape; the HSACO pair under cache_key is shared.
    prepared_key = _shape_key(cache_key, problem)
    if prepared_key in _3D_PIPELINES:
        return _3D_PIPELINES[prepared_key]
    if cache_key not in _ATTN_3D_TILED_CACHE:
        if tuning_spec is not None:
            seg_kernel, red_kernel = tuning_spec.build(arch)
        else:
            seg_kernel, red_kernel = _tiled_3d_kernels(
                problem, arch, num_segments, strided_kv=strided_kv
            )
        seg_art = compile_kernel(seg_kernel, arch=arch, capture_ir_text=False)
        red_art = compile_kernel(red_kernel, arch=arch, capture_ir_text=False)
        _ATTN_3D_TILED_CACHE[cache_key] = (
            seg_art.hsaco,
            seg_art.kernel_name,
            red_art.hsaco,
            red_art.kernel_name,
        )
    seg_hsaco, seg_kname, red_hsaco, red_kname = _ATTN_3D_TILED_CACHE[cache_key]
    # problem.emit_lse matches the built reduce: an explicit tuning spec must
    # agree with it (paged: run_unified_attention_torch; strided:
    # _validate_strided_3d_spec refuses an LSE reduce).
    seg_signature, red_signature = tiled_3d_signatures(
        arch,
        problem.dtype,
        strided_kv=strided_kv,
        kv_dtype=(
            tuning_spec.kernel_spec.kv_storage_dtype
            if tuning_spec is not None
            else _kv_storage_dtype(problem)
        ),
        include_additive_bias=problem.use_additive_bias,
        emit_lse=problem.emit_lse,
    )
    seg_launcher = KernelLauncher(
        hsaco=seg_hsaco,
        kernel_name=seg_kname,
        signature=seg_signature,
        cache_key=("3d_seg",) + cache_key,
    )
    red_launcher = KernelLauncher(
        hsaco=red_hsaco,
        kernel_name=red_kname,
        signature=red_signature,
        cache_key=("3d_red",) + cache_key,
    )
    pipeline = PipelineLauncher([seg_launcher, red_launcher])
    if tuning_spec is not None:
        decode_grid = getattr(tuning_spec.kernel_spec, "use_decode_grid", False)
    elif strided_kv:
        segment_spec, _ = _strided_3d_specs_from_problem(problem, arch=arch)
        decode_grid = segment_spec.use_decode_grid
    else:
        decode_grid = _tiled_3d_spec_from_problem(problem, arch).use_decode_grid
    block_q = (
        16 // problem.num_queries_per_kv if problem.num_queries_per_kv <= 16 else 1
    )
    total_num_q_blocks = _num_q_blocks(problem, block_q, decode_grid=decode_grid)
    # gfx1250 (gfx1250) runs the split-KV segment + reduce as one wave32 CTA; the
    # CDNA wave64 archs (gfx950/gfx942) use a wave64 CTA.
    wave_size = 32 if arch == "gfx1250" else 64
    # Must match the wave count the seg spec was built with -> resolve through the
    # same tuning policy (not the raw env reader, which now returns -1 for auto).
    seg_waves = (
        _resolve_gfx1250_tiled3d(problem, arch).num_waves if arch == "gfx1250" else 1
    )
    prepared = _Attention3DPrepared(
        pipeline=pipeline,
        seg_config=LaunchConfig(
            grid=(
                int(total_num_q_blocks),
                int(problem.num_kv_heads),
                int(num_segments),
            ),
            block=(wave_size * seg_waves, 1, 1),
        ),
        red_config=LaunchConfig(
            grid=(int(problem.total_q), int(problem.num_query_heads), 1),
            block=(wave_size, 1, 1),
        ),
    )
    _3D_PIPELINES[prepared_key] = prepared
    return prepared


def _select_2d_compile_backend(problem: UnifiedAttentionProblem, arch: str) -> str:
    """Pick the compile backend (LLVM-direct vs hipcc) for the 2D tiled kernel.

    The HIP path (``hipcc --genco``) is measurably faster than the
    LLVM-direct path on large-batch bf16/fp16 prefill (on
    ``b4_q1000_kv1000``) because clang's frontend + AMDGPU backend
    pipeline does heavier instruction scheduling for the long
    unrolled loop body. Smaller workloads (decode, small prefill)
    are slower via hipcc, so the auto-selector only switches
    when the workload is large enough to amortize hipcc's noticeably
    longer compile AND benefit from its scheduling.

    The FP8 K/V path uses sync-dequant loaders with intrinsics that
    the HIP debug backend may not fully cover; the auto-selector
    pins FP8 to ``llvm`` until ``hipcc`` is validated for that
    code path.

    See the out-of-tree ``probe_hip_lowering.py`` for the per-shape sweep.
    """
    if arch == "gfx1250":
        return "llvm"
    if problem.compile_backend in ("llvm", "hipcc"):
        return problem.compile_backend
    # Auto: HIP for large-batch bf16/fp16 prefill workloads where
    # hipcc's heavier scheduler measurably wins. FP8 stays on LLVM
    # until the HIP path is exercised on the dequant-loader kernels.
    if problem.use_fp8:
        return "llvm"
    # gfx942 kernels are validated through LLVM-direct. The HIP debug backend has
    # emitted code objects that hipModuleLoadData rejects for both cfvst D128 and
    # narrow D64 gfx942 kernels, so keep gfx942 on the proven direct path unless
    # the caller explicitly overrides ``compile_backend``.
    if arch == "gfx942":
        return "llvm"
    # MHA (num_queries_per_kv == 1) head_size-64 prefill REGRESSES under
    # hipcc: the perf_attn2d sweep (B2 H8 d64 fp16, gfx950) measured the
    # hipcc auto path well behind the LLVM-direct path (the byte-identical
    # fallback geometry) at s1024 and s2048, i.e. hipcc is clearly SLOWER
    # here, not faster as the b4 GQA shape showed.
    # The fast-path 16x16 MHA loop body does not benefit from clang's
    # heavier unrolled-loop scheduler the way the GQA-8 / combo geometry
    # does, so pin this family to LLVM-direct. (The combo / GQA path below
    # keeps its hipcc eligibility.)
    if (
        problem.num_queries_per_kv == 1
        and problem.head_size == 64
        and not _enable_combo_2d(problem, arch)
    ):
        return "llvm"
    # Single-batch (num_seqs == 1) d128/d64 prefill combo cohort: pin to
    # LLVM-direct. The hipcc scheduler's heavier unrolled-loop pass only pays
    # off on the LARGE multi-batch grid; for the single-seq grid it is a big
    # REGRESSION (same-session A/B at d128 S1024 and S2048: hipcc well behind
    # LLVM-direct). The total_work rule below would otherwise pick hipcc for
    # these
    # long single-seq shapes, so gate them to LLVM explicitly.
    if _enable_single_batch_combo(problem, arch):
        return "llvm"
    # P_LDS transposed-read PV path correctness pin. When the 2D
    # kernel lands on the legacy 16x16x32 path with neither the register-P
    # migration (``_enable_register_pv``) nor the 32x32 transposed combo
    # (``_enable_mfma_32x32``), the PV stage publishes the softmax
    # probabilities to LDS as 16-bit and reads them back transposed via
    # ``ds_read_tr16``. The shipped system hipcc (ROCm 7.0 / LLVM 20)
    # MISCOMPILES that transposed-LDS-read sequence: the output is ~0.84
    # max-abs wrong (bad != 0) versus the fp32 reference, while the
    # LLVM-direct (comgr / LLVM 22) build of the *same* IR is correct
    # (rounding tol, bad == 0). The miscompile is path-specific, not
    # dtype-specific -- it reproduces on bf16 too when register-P is forced
    # off -- but the only production config that still routes onto this path
    # is head_size==256 (the 32x32 combo excludes hd256 and register-P is
    # bf16-only), so in practice this pins fp16 d256 long-prefill (which auto
    # would otherwise compile via hipcc). Pin it to the proven LLVM-direct
    # backend until the system hipcc is upgraded / the path is moved onto
    # register-P for hd256. The perf delta is the small hipcc-scheduler edge,
    # which correctness strictly outranks.
    if not _enable_register_pv(problem, arch) and not _enable_mfma_32x32(problem, arch):
        return "llvm"
    total_work = problem.num_seqs * max(problem.max_seqlen_q, 1)
    if problem.max_seqlen_q > 512 and total_work > 1024:
        return "hipcc"
    return "llvm"


def _tiled_2d_kernel(problem: UnifiedAttentionProblem, arch: str):
    """The tiled 2D ``KernelDef`` the production path builds for ``problem``."""
    _, build_unified_attention_2d_tiled, _ = _tiled_2d_impl(arch)
    spec = _tiled_spec_from_problem(problem, arch)
    route = _gfx942_4warp_route(problem, arch)
    if route is not None:
        # Distinct 4-warp GQA paged builder (keyed separately in
        # `_tiled_cache_key`; grid in `_get_2d_launch_meta`). Same paged
        # ABI as the default builder. Parity+ with AITER @Sq4096/8192
        # (the 1-warp std-QK is far behind).
        return route.builder(spec, arch=arch)
    return build_unified_attention_2d_tiled(spec, arch=arch)


def _get_2d_launcher(
    problem: UnifiedAttentionProblem,
    cache_key: Tuple,
    *,
    arch: str,
    tuning_spec=None,
) -> KernelLauncher:
    """Compile+cache the 2D tiled kernel for ``cache_key``.

    ``arch`` is required and must be the arch ``cache_key`` was built with; see
    :func:`_assert_cache_key_arch`. Re-resolving the device here is what let the
    grid (derived from the key's arch in :func:`_get_2d_launch_meta`) disagree
    with the kernel.
    """
    _assert_cache_key_arch(cache_key, arch, "_get_2d_launcher")
    if cache_key in _2D_LAUNCHERS:
        return _2D_LAUNCHERS[cache_key]
    if cache_key not in _ATTN_TILED_CACHE:
        if tuning_spec is not None:
            kernel = tuning_spec.build(arch)
            backend = tuning_spec.compile_backend
        else:
            kernel = _tiled_2d_kernel(problem, arch)
            backend = _select_2d_compile_backend(problem, arch)
        if backend == "hipcc":
            from rocke.helpers.compile import compile_kernel_via_hip

            artifact = compile_kernel_via_hip(kernel)
        else:
            artifact = compile_kernel(kernel, arch=arch, capture_ir_text=False)
        _ATTN_TILED_CACHE[cache_key] = (artifact.hsaco, artifact.kernel_name)
    hsaco, kname = _ATTN_TILED_CACHE[cache_key]
    launcher = KernelLauncher(
        hsaco=hsaco,
        kernel_name=kname,
        signature=tiled_2d_signature(
            arch,
            problem.dtype,
            include_additive_bias=problem.use_additive_bias,
            kv_dtype=(
                tuning_spec.kernel_spec.kv_storage_dtype
                if tuning_spec is not None
                else _kv_storage_dtype(problem)
            ),
            # The runner has already checked that an explicit spec agrees.
            emit_lse=problem.emit_lse,
        ),
        cache_key=("2d",) + cache_key,
    )
    _2D_LAUNCHERS[cache_key] = launcher
    return launcher


def gfx942_4warp_launch_grid(problem) -> Tuple[int, int, int]:
    """Grid the gfx942 4-warp GQA builder actually launches.

    Fold-eligible shapes pack four query heads into one kv-head tile. The
    dispatcher grid and ``_get_2d_launch_meta`` both call this so they cannot
    drift.
    """
    fold = gfx942_gqa_fold_eligible(
        problem.head_size,
        problem.num_queries_per_kv,
        problem.sliding_window,
        problem.dtype,
        problem.block_size,
    )
    if fold:
        qblocks = problem.total_q // 32 + problem.num_seqs
        return (int(problem.num_kv_heads), int(qblocks), 1)
    qblocks = problem.total_q // 128 + problem.num_seqs
    return (int(problem.num_query_heads), int(qblocks), 1)


def gfx942_gqa_fold_eligible(
    head_size, num_queries_per_kv, sliding_window, dtype, block_size
) -> bool:
    """GQA head-fold cohort predicate -- SINGLE source of truth for the builder and
    the launch grid (they MUST agree or the kernel and its grid disagree).

    The fold packs the 4 GQA query heads that share a kv-head into the 128-row M-tile
    (32 tokens x 4 heads) so KV is loaded once per kv-head instead of 4x (the HBM
    traffic cut). Applies to the D128 / 4:1-GQA / sliding-window / bf16 / paged cohort
    with block_size <= 32 (the tiled 4-warp double-buffer path).
    """
    return (
        int(head_size) == 128
        and int(num_queries_per_kv) == 4
        and int(sliding_window or 0) > 0
        # bf16-only is a MEASUREMENT boundary, not a structural one: the fold is a
        # data-movement change (pack 4 heads per M-tile so KV is read once per
        # kv-head) and the fp16 MFMA atom has the same 32x32x8 geometry, so it
        # would very likely fold correctly. It is excluded because only bf16 has an
        # A/B run behind it. Widening to fp16 requires a measured fp16 A/B plus a
        # numeric-oracle case, not just deleting this clause.
        and str(dtype) == "bf16"
        and int(block_size) <= 32
    )


def _get_2d_launch_meta(
    problem: UnifiedAttentionProblem,
    cache_key: Tuple,
    *,
    arch: str,
    tuning_spec=None,
) -> _Attention2DLaunchMeta:
    """Grid/block for the kernel cached under ``cache_key``.

    ``arch`` is required and checked against the key, so the grid derivation and
    :func:`_get_2d_launcher`'s compile read one authority. This used to pull the
    arch out of ``cache_key[1]`` while the launcher re-resolved the device --
    agreement by coincidence, which is the whole failure mode.
    """
    _assert_cache_key_arch(cache_key, arch, "_get_2d_launch_meta")
    meta_key = _shape_key(cache_key, problem)
    if meta_key in _2D_LAUNCH_META:
        return _2D_LAUNCH_META[meta_key]
    if tuning_spec is not None:
        meta = _Attention2DLaunchMeta(
            grid=tuning_spec.launch_grid(problem),
            block=tuning_spec.launch_block(),
            kv_addr_limit=_spec_kv_addr_limit(
                problem,
                tuning_spec.kernel_spec,
                builder_kind=tuning_spec.builder_kind,
            ),
        )
        _2D_LAUNCH_META[meta_key] = meta
        return meta
    route = _gfx942_4warp_route(problem, arch)
    if route is not None:
        _fold = gfx942_gqa_fold_eligible(
            problem.head_size,
            problem.num_queries_per_kv,
            problem.sliding_window,
            problem.dtype,
            problem.block_size,
        )
        if _fold:
            # GQA head-fold cohort: one CTA covers 32 q-tokens x nqpk heads for one
            # kv-head (KV loaded once). grid.x = num_kv_heads, grid.y = 32-token blocks.
            total_num_q_blocks = problem.total_q // 32 + problem.num_seqs
            grid = (int(problem.num_kv_heads), int(total_num_q_blocks), 1)
        else:
            # 4-warp GQA paged kernel: 4 wave64/CTA own BLOCK_M q-tokens for ONE query
            # head. grid = (num_query_heads, q-token-blocks + per-seq padding).
            total_num_q_blocks = problem.total_q // route.block_m + problem.num_seqs
            grid = (int(problem.num_query_heads), int(total_num_q_blocks), 1)
        # The 4-warp builder has no i64 path.
        meta = _Attention2DLaunchMeta(
            grid=grid,
            block=route.block_dim,
            kv_addr_limit=_kv_addr_limit(problem, None),
        )
        _2D_LAUNCH_META[meta_key] = meta
        return meta
    if _enable_gfx942_bf16_flash(problem, arch):
        # _select_gfx942_flash_num_warps mirrors the spec builder for BOTH dtypes:
        # ring-active -> fp16-flash wide geometry; bf16 non-ring -> bf16-wide nw.
        # (Using a mismatched nw here would compute the grid/block for a different
        # geometry than the launcher actually builds.)
        num_warps = _select_gfx942_flash_num_warps(problem, arch)
        block_m_per_warp = 32
    elif _enable_gfx942_fp16_flash(problem, arch):
        num_warps = _select_gfx942_flash_num_warps(problem, arch)
        block_m_per_warp = _select_2d_block_m_per_warp(problem, arch)
    else:
        num_warps = _select_2d_num_warps(problem, arch)
        block_m_per_warp = _select_2d_block_m_per_warp(problem, arch)
    block_m = num_warps * block_m_per_warp
    block_q = (
        block_m // problem.num_queries_per_kv
        if problem.num_queries_per_kv <= block_m
        else 1
    )
    total_num_q_blocks = problem.total_q // block_q + problem.num_seqs
    wave_size = 32 if arch == "gfx1250" else 64
    # The limit comes off the same spec _get_2d_launcher compiles, so a branch
    # of _tiled_spec_from_problem that drops use_i64_kv_addr fails safe.
    if cache_key not in _2D_KV_ADDR_LIMITS:
        _2D_KV_ADDR_LIMITS[cache_key] = _spec_kv_addr_limit(
            problem, _tiled_spec_from_problem(problem, arch)
        )
    meta = _Attention2DLaunchMeta(
        grid=(int(problem.num_kv_heads), int(total_num_q_blocks), 1),
        block=(int(wave_size * num_warps), 1, 1),
        kv_addr_limit=_2D_KV_ADDR_LIMITS[cache_key],
    )
    _2D_LAUNCH_META[meta_key] = meta
    return meta


def _get_scalar_launcher(
    problem: UnifiedAttentionProblem,
    cache_key: Tuple,
    *,
    arch: str,
) -> KernelLauncher:
    """Compile+cache the arch-neutral scalar fallback for ``cache_key``.

    ``arch`` is required for the same reason as the tiled launchers: one
    authority per call chain. The emitted IR happens to be arch-neutral, but the
    compile target is not, and the key is now arch-qualified.
    """
    _assert_cache_key_arch(cache_key, arch, "_get_scalar_launcher")
    if cache_key in _SCALAR_LAUNCHERS:
        return _SCALAR_LAUNCHERS[cache_key]
    if cache_key not in _ATTN_CACHE:
        spec = UnifiedAttention2DSpec(problem=problem)
        artifact = compile_kernel(
            build_unified_attention_2d(spec, arch=arch),
            arch=arch,
            capture_ir_text=False,
        )
        _ATTN_CACHE[cache_key] = (artifact.hsaco, artifact.kernel_name)
    hsaco, kname = _ATTN_CACHE[cache_key]
    launcher = KernelLauncher(
        hsaco=hsaco,
        kernel_name=kname,
        signature=_attn_signature(
            problem.dtype,
            include_bt_stride=True,
            kv_dtype=_kv_storage_dtype(problem),
        ),
        cache_key=("scalar",) + cache_key,
    )
    _SCALAR_LAUNCHERS[cache_key] = launcher
    return launcher


def _require_additive_bias(problem: UnifiedAttentionProblem, additive_bias) -> None:
    """Reject a bias-enabled launch without a tensor (it would pack a null ptr)."""
    if problem.use_additive_bias and additive_bias is None:
        raise ValueError(
            "problem.use_additive_bias=True requires an additive_bias tensor"
        )


def _validate_additive_bias(
    problem: UnifiedAttentionProblem,
    additive_bias,
    batch_stride: int,
    head_stride: int,
    sq_stride: Optional[int],
    q_device,
) -> int:
    """Check the additive-bias launch args against ``problem``.

    Returns the Sq stride to pack (0 when bias is off). ``sq_stride`` has no
    default when bias is on: 0 broadcasts one bias row over every query row,
    so a forgotten stride would silently apply row 0 everywhere. Pass 0
    explicitly to broadcast, else a row pitch ``>= max_seqlen_k``.

    The kernels index the bias in i32, so the largest element index the
    launch can read must stay below 2**31 (8 GiB of f32 bias). Larger
    layouts are rejected rather than wrapping into an out-of-bounds read.
    That index must also fall inside the tensor's storage, which catches
    strides that do not match the tensor passed.

    ``q_device`` is the launch's Q device (an ``ArrayInfo.device``); a mismatch
    would pack a pointer from the wrong device and fault at launch rather than
    at this check. Pass ``None`` to skip the device check (used by host-only
    validation tests that have no Q array). ``additive_bias`` is anything
    :func:`rocke.runtime.device_array.array_info` describes.
    """
    if not problem.use_additive_bias:
        if additive_bias is not None:
            raise ValueError(
                "additive_bias was passed but problem.use_additive_bias is False"
            )
        return 0
    _require_additive_bias(problem, additive_bias)
    from rocke.runtime.device_array import array_info

    check_additive_bias_tensor(additive_bias, q_device)
    bias = array_info(additive_bias)
    if bias.strides[-1] != 1:
        raise ValueError(
            "additive_bias must be contiguous along Sk (stride(-1) == 1), "
            f"got strides {bias.strides}"
        )
    if sq_stride is None:
        raise ValueError(
            "problem.use_additive_bias=True requires additive_bias_sq_stride "
            "(pass 0 to broadcast the bias over Sq)"
        )
    sq_stride = int(sq_stride)
    if sq_stride != 0 and sq_stride < problem.max_seqlen_k:
        raise ValueError(
            f"additive_bias_sq_stride={sq_stride} must be 0 (broadcast over Sq) "
            f"or >= max_seqlen_k={problem.max_seqlen_k}"
        )
    batch_stride, head_stride = int(batch_stride), int(head_stride)
    for name, stride in (
        ("additive_bias_batch_stride", batch_stride),
        ("additive_bias_head_stride", head_stride),
        ("additive_bias_sq_stride", sq_stride),
    ):
        if not 0 <= stride < ADDITIVE_BIAS_INDEX_LIMIT:
            raise ValueError(f"{name}={stride} must be in [0, 2**31)")
    max_idx = (
        (problem.num_seqs - 1) * batch_stride
        + (problem.num_query_heads - 1) * head_stride
        + (problem.max_seqlen_q - 1) * sq_stride
        + (problem.max_seqlen_k - 1)
    )
    # Strides are passed separately from the tensor, so a mismatch would read
    # past its storage; the reach check catches that too.
    check_additive_bias_reach(additive_bias, max_idx)
    return sq_stride


def run_unified_attention_torch(
    *,
    problem: UnifiedAttentionProblem,
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    softmax_scale: float,
    block_table,
    softcap: float,
    sinks=None,
    alibi_slopes=None,
    qq_bias=None,
    qq_bias_stride_0: int = 0,
    additive_bias=None,
    additive_bias_batch_stride: int = 0,
    additive_bias_head_stride: int = 0,
    additive_bias_sq_stride: Optional[int] = None,
    warmup: int = 0,
    attempts: int = 1,
    backend: str = "auto",
    stream: int = 0,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    out_scale: float = 1.0,
    tuning_spec=None,
    kv_layout: str = "paged",
    execution: Attention3DExecution | None = None,
    use_graph: bool = True,
    lse=None,
):
    """Launch a CK DSL attention kernel on caller-owned device arrays.

    Every array argument is anything
    :func:`rocke.runtime.device_array.array_info` describes: a torch tensor or a
    :class:`rocke.runtime.device_array.DeviceArray`. Scratch is allocated of
    the same kind as ``q``. Graph replay (the gfx942 2D and the opt-in 3D
    replay) captures through torch, so it serves torch tensors only; other
    arrays launch eagerly.

    ``kv_layout="strided"`` adapts non-paged K/V tensors with logical shape
    [B,Hkv,capacity,D] to the existing split-KV pipeline on gfx942/gfx950.
    K/V may have independent BSHD/BHSD or padded outer strides; D must be
    contiguous and rows vector-aligned. Pass block_table=None, Q/O [B,Hq,D],
    int32 KV lengths [B] in [0,problem.max_seqlen_k], and offsets [0,1,...,B].
    The adapter neither copies KV nor allocates a page table.

    Backend selection:
      - `"tiled"`: force the optimized MFMA path; raises if unsupported.
      - `"scalar"`: force the slow correctness kernel.
      - `"auto"`: prefer tiled when supported, else scalar.

    ``alibi_slopes`` is an optional `[num_query_heads]` f32 tensor; when
    supplied, the kernel applies the ALiBi linear bias on each row.
    ``qq_bias`` is an optional 2D f32 query-to-query bias; ``qq_bias_stride_0``
    is its first-axis stride (in elements), which the kernels take as their
    ``qq_bias_stride0`` argument (the name packed kernel descriptors record).
    Both follow AITER's Triton semantics exactly and require the corresponding
    ``problem.use_alibi`` / ``problem.use_qq_bias`` flags to be set.

    ``additive_bias`` is an f32 tensor read as
    ``bias[seq*batch_stride + q_head*head_stride + q_row*sq_stride + k]``
    (element strides, Sk contiguous); it is required iff
    ``problem.use_additive_bias``. A stride of 0 broadcasts that dimension.
    ``additive_bias_sq_stride`` must be given explicitly when bias is on.
    The bias is indexed in i32, so the largest index the launch can read must
    be below 2**31 (8 GiB of f32); larger layouts raise ``NotImplementedError``.
    Strided-KV decode (``kv_layout="strided"``) does not support it.

    ``stream`` is the HIP stream handle (an `int`) to launch on. In the 3D
    path with torch tensors, zero selects Torch's current stream on Q's device.
    Scratch allocation, initialization and both launches use that stream. Eager calls own separate
    scratch unless an execution owner is supplied. Captures use graph-private
    scratch; ``use_graph=False`` disables internal 3D replay.
    Warm up compilation before enclosing calls in ``torch.cuda.graph``.

    ``lse`` is the optional caller-owned natural-log softmax normalizer, a
    contiguous FP32 ``[total_q, num_query_heads, 1]`` array, written only when
    ``problem.emit_lse`` is set. The gfx942/gfx950 split-KV (3D) and tiled 2D
    paths write it (an LSE request skips the gfx942 2D graph replay and the
    4-warp GQA builder); the scalar path, sinks and other arches raise
    ``NotImplementedError`` rather than returning without it. Rows with no
    visible key get ``-inf`` (and O = 0).
    """
    from rocke.runtime.device_array import array_info

    if kv_layout == "strided" and problem.emit_lse:
        raise NotImplementedError("LSE output is not implemented for strided-KV decode")
    # Caller-owned LSE output ([total_q, Hq, 1] FP32, ``problem.emit_lse``):
    # validated before any compile so a bad buffer never reaches a launch.
    validate_unified_lse(
        problem,
        lse,
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=seqused_k,
        block_table=block_table,
        sinks=sinks,
        alibi_slopes=alibi_slopes,
        qq_bias=qq_bias,
        additive_bias=additive_bias,
    )
    if execution is not None:
        if not isinstance(execution, Attention3DExecution):
            raise TypeError("execution must be an Attention3DExecution")
        if backend not in ("auto", "3d"):
            raise ValueError("prepared execution requires the 3D backend")
        backend = "3d"
    # The launch arch. This is the one place the *launch* path is allowed to ask the
    # running box: compile-then-run must target the local device, and every gate
    # below is a launch decision, not a selection decision. Bound once, above the
    # tuning-spec check and both the strided and paged branches; the selection-side
    # arch is the explicit ``arch`` parameter threaded through
    # ``supports_native_unified_attention*``.
    _launch_arch = _resolve_attention_arch()
    if tuning_spec is not None:
        _require_explicit_tuning_spec(tuning_spec)
        # The spec's kernel declares the bias params iff its use_additive_bias is
        # set; the launcher packs them iff problem.use_additive_bias is. Kernargs
        # are packed by position, so a mismatch either drops the bias or leaves
        # the kernel reading bias args that were never passed.
        spec_bias = bool(getattr(tuning_spec.kernel_spec, "use_additive_bias", False))
        if spec_bias != problem.use_additive_bias:
            raise ValueError(
                f"tuning spec use_additive_bias={spec_bias} disagrees with "
                f"problem.use_additive_bias={problem.use_additive_bias}"
            )
        if tuning_spec.arch != _launch_arch:
            raise ValueError(
                f"tuning spec targets {tuning_spec.arch}, running on {_launch_arch}"
            )
        implied = "3d" if tuning_spec.path == "3d" else "tiled"
        if backend not in ("auto", implied):
            raise ValueError(
                f"tuning spec path {tuning_spec.path!r} conflicts with "
                f"backend {backend!r}"
            )
        backend = implied
    # After the spec-contract checks, so a spec/problem bias mismatch is reported
    # as such rather than as a bias-argument error. Bias-free paths do not need
    # tensor metadata here; when bias is enabled, keep strict device access so a
    # malformed non-None Q cannot bypass the same-device launch check.
    q_device = (
        array_info(q).device if problem.use_additive_bias and q is not None else None
    )
    additive_bias_sq_stride = _validate_additive_bias(
        problem,
        additive_bias,
        additive_bias_batch_stride,
        additive_bias_head_stride,
        additive_bias_sq_stride,
        q_device,
    )
    # The kernels write O while other workgroups still read these optional
    # inputs (a bias view cut from O's storage, say).
    refuse_output_aliasing(
        "out",
        out,
        {
            "sinks": sinks,
            "alibi_slopes": alibi_slopes,
            "qq_bias": qq_bias,
            "additive_bias": additive_bias,
        },
    )

    if kv_layout not in ("paged", "strided"):
        raise ValueError("kv_layout must be 'paged' or 'strided'")
    if kv_layout == "strided":
        from .attention_kv_cache import StridedKvCacheLayout

        if _launch_arch not in ("gfx942", "gfx950"):
            raise ValueError("strided KV decode targets gfx942/gfx950")
        if backend not in ("auto", "3d"):
            raise ValueError("strided KV decode requires the 3D tiled backend")
        if block_table is not None:
            raise ValueError("strided KV decode does not take a block table")
        if problem.max_seqlen_q != 1 or problem.total_q != problem.num_seqs:
            raise ValueError("strided KV decode requires one query per sequence")
        if (
            problem.use_fp8
            or problem.use_sinks
            or problem.use_alibi
            or problem.use_qq_bias
            or problem.use_additive_bias
            or sinks is not None
            or alibi_slopes is not None
            or qq_bias is not None
            or additive_bias is not None
        ):
            raise ValueError(
                "strided KV decode does not support fp8, sinks, alibi, qq_bias "
                "or additive bias"
            )
        if k_scale != 1.0 or v_scale != 1.0 or out_scale != 1.0:
            raise ValueError("strided decode does not support K/V/output scaling")
        if (softcap > 0) != (problem.softcap > 0):
            raise ValueError("strided softcap enablement disagrees with problem")
        if tuning_spec is not None:
            _validate_strided_3d_spec(problem, tuning_spec)
        else:
            # Validation only: result unused, specs are rebuilt in _run_3d_tiled.
            _strided_3d_specs_from_problem(problem, arch=_launch_arch)
        layout = StridedKvCacheLayout.from_tensors(k, v)
        batch, heads, capacity, dim = layout.key.shape
        if (batch, heads, dim) != (
            problem.num_seqs,
            problem.num_kv_heads,
            problem.head_size,
        ):
            raise ValueError("KV tensor shape does not match the attention problem")
        if problem.max_seqlen_k > capacity:
            raise ValueError("maximum valid KV length exceeds allocation capacity")
        expected_q = (batch, problem.num_query_heads, dim)
        q_info, out_info = array_info(q), array_info(out)
        lengths, offsets = array_info(seqused_k), array_info(cu_seqlens_q)
        if q_info.shape != expected_q or out_info.shape != expected_q:
            raise ValueError("strided decode Q/O must have shape [B,Hq,D]")
        if not q_info.is_contiguous() or not out_info.is_contiguous():
            raise ValueError("strided decode Q/O must be contiguous")
        if q_info.device is None:
            raise ValueError("strided decode requires device arrays")
        if any(info.data_ptr % 16 for info in (q_info, out_info)):
            raise ValueError("strided decode Q/O must be 16-byte aligned")
        if any(
            info.dtype != problem.dtype
            for info in (q_info, array_info(k), array_info(v), out_info)
        ):
            raise ValueError("strided decode Q/K/V/O dtype must match the problem")
        if any(
            info.device != q_info.device
            for info in (array_info(k), array_info(v), out_info, lengths, offsets)
        ):
            raise ValueError("strided decode inputs must be on the same device")
        if (
            lengths.dtype != "i32"
            or lengths.shape != (batch,)
            or not lengths.is_contiguous()
        ):
            raise ValueError("KV lengths must be a contiguous int32 [B] array")
        if (
            offsets.dtype != "i32"
            or offsets.shape != (batch + 1,)
            or not offsets.is_contiguous()
        ):
            raise ValueError("query offsets must be a contiguous int32 [B+1] array")
        # Caller-owned device metadata: lengths are in [0, max_seqlen_k], and
        # query offsets are [0, 1, ..., B]. No host read/synchronization here.
        ok, why = _explicit_path_supported(problem, tuning_spec, "3d", _launch_arch)
        if not ok:
            raise ValueError(why)
        return _run_3d_tiled(
            problem=problem,
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            softmax_scale=softmax_scale,
            block_table=None,
            softcap=softcap,
            sinks=None,
            bt_stride=0,
            warmup=warmup,
            attempts=attempts,
            stream=int(stream),
            tuning_spec=tuning_spec,
            kv_cache_layout=layout,
            execution=execution,
            use_graph=use_graph,
        )
    # Paged-only specs (including 2D and gfx1250 3D) have no kv_layout field.
    # Strided specs must declare it explicitly; validation above enforces that.
    if (
        tuning_spec is not None
        and getattr(tuning_spec.kernel_spec, "kv_layout", "paged") != "paged"
    ):
        raise ValueError("strided tuning spec requires kv_layout='strided'")

    bt_stride = (
        int(block_table.stride(0))
        if hasattr(block_table, "stride")
        else int(block_table.shape[1])
    )

    # Fill the paged-cache block count from the K tensor (k.shape[0]) so the
    # 2D dispatcher can switch to 64-bit KV addressing when the cache exceeds
    # the ~2 GiB i32-voffset cap. ``num_kv_blocks`` has exactly ONE consumer
    # (``_enable_i64_kv_addr``), and only caches >2 GiB need i64 -- so only pay
    # the (costly, fields()-introspecting) ``dataclasses.replace`` when the
    # cache
    # is actually that large. Small caches (the common case + every test shape)
    # keep ``num_kv_blocks=0`` -> the correct fast i32 path -> no per-call
    # replace, which otherwise dominates tiny-shape host latency.
    if problem.num_kv_blocks <= 0 and hasattr(k, "shape") and len(k.shape) >= 1:
        if kv_cache_needs_i64_addr(int(k.shape[0]), _kv_block_bytes(problem)):
            problem = replace(problem, num_kv_blocks=int(k.shape[0]))
    if tuning_spec is not None:
        # Explicit specs are initially selected before framework tensors exist.
        # Refresh address-width state and tuning identity from the real cache.
        tuning_spec = tuning_spec.with_num_kv_blocks(int(k.shape[0]))
        # A path that cannot write LSE (gfx1250, sinks, the gfx942 4-warp GQA
        # builder) is refused as NotImplementedError, the same error as the
        # backend refusals below.
        if problem.emit_lse:
            rejected = _reject_lse(
                problem,
                _launch_arch,
                "3d" if tuning_spec.path == "3d" else "tiled 2D",
            )
            if rejected is not None:
                raise NotImplementedError(rejected[1])
            if getattr(tuning_spec, "builder_kind", None) == "gfx942_4warp_gqa":
                raise NotImplementedError(_GFX942_4WARP_LSE_REFUSAL)
        # Otherwise the explicit spec owns the kernel that writes LSE (the 3D
        # reduce, or the 2D kernel itself), so it must agree with the problem:
        # a mismatch would either drop the output or launch a kernel whose
        # argument list differs from the signature. A spec without the field
        # cannot emit LSE.
        lse_owner = (
            tuning_spec.reduce_spec
            if tuning_spec.path == "3d"
            else tuning_spec.kernel_spec
        )
        if bool(getattr(lse_owner, "emit_lse", False)) != problem.emit_lse:
            raise ValueError("tuning_spec LSE output disagrees with problem.emit_lse")

    # Auto path selection. Historically we *always* preferred 3D when
    # supported because split-KV produces a huge grid that beats Triton
    # by a wide margin on decode-shape workloads (small total Q, few
    # sequences).
    # That assumption breaks badly on production traces:
    #
    #   - chunked-prefill (large total Q across many seqs) -- 2D already
    #     saturates the device, so the extra split-KV segments add launch
    #     overhead with no parallelism gain. Triton picks 2D and we used
    #     to pick 3D, losing by a very wide margin.
    #   - sliding-window with long context -- 2D's per-iter window mask
    #     is much cheaper than 3D's per-segment scan over the full kv.
    #   - short context (k <= 512) -- the split-KV reduce kernel's launch
    #     overhead dominates the few real KV iterations.
    #
    # ``problem.select_path()`` (see UnifiedAttentionProblem.select_path)
    # wraps Triton's ``use_2d_kernel`` selector, which decides exactly
    # the above three cases. Honour it in auto mode unless the user
    # explicitly forces ``backend == "3d"``. This matches Triton's
    # production-tested selector on every shape and recovers the trace
    # buckets (where our old auto picked 3D for chunked prefill at many
    # times the right path's cost) while keeping the decode-shape 3D
    # wins on the parity harness (those shapes still satisfy the "3D
    # is fine" branch of ``use_2d_kernel``). An LSE request the tiled 2D gate
    # declines goes to split-KV, the only other path that writes LSE
    # (``select_auto_path``); an explicit spec keeps ``select_path(arch)``.
    auto_path = (
        problem.select_path(_launch_arch)
        if tuning_spec is not None
        else select_auto_path(problem, _launch_arch)
    )
    prefer_2d = backend == "auto" and auto_path == "2d"
    reason_3d = None  # split-KV verdict, named by the auto LSE refusal below
    # FP8 K/V prefill that no tiled 2D kernel serves (gfx942 has no FP8 2D
    # path) runs on the 3D split-KV kernel, which handles multi-token query
    # blocks, instead of the scalar fallback. use_fp8 is checked first so other
    # launches skip the support walk.
    if (
        prefer_2d
        and problem.use_fp8
        and tuning_spec is None
        and not _explicit_path_supported(problem, None, "2d", _launch_arch)[0]
    ):
        prefer_2d = False
    if backend == "3d" or (backend == "auto" and not prefer_2d):
        ok_3d, reason_3d = _explicit_path_supported(
            problem, tuning_spec, "3d", _launch_arch
        )
        if ok_3d:
            return _run_3d_tiled(
                problem=problem,
                execution=execution,
                use_graph=use_graph,
                q=q,
                k=k,
                v=v,
                out=out,
                cu_seqlens_q=cu_seqlens_q,
                seqused_k=seqused_k,
                softmax_scale=softmax_scale,
                block_table=block_table,
                softcap=softcap,
                sinks=sinks,
                bt_stride=bt_stride,
                warmup=warmup,
                attempts=attempts,
                alibi_slopes=alibi_slopes,
                qq_bias=qq_bias,
                qq_bias_stride_0=qq_bias_stride_0,
                additive_bias=additive_bias,
                additive_bias_batch_stride=additive_bias_batch_stride,
                additive_bias_head_stride=additive_bias_head_stride,
                additive_bias_sq_stride=additive_bias_sq_stride,
                stream=int(stream),
                k_scale=k_scale,
                v_scale=v_scale,
                tuning_spec=tuning_spec,
                lse=lse,
            )
        if backend == "3d":
            raise NotImplementedError(reason_3d)

    if backend in ("tiled", "auto"):
        # Graphed fast path FIRST: for the short-context regime the launch is
        # auto-graphed (heuristic: _recommend_graph_replay). The graph is looked
        # up by a cheap shape signature + tensor ids BEFORE any selector work, so
        # a replay skips supports + cache_key + the kernarg pack -- the host
        # overhead that otherwise dominates tiny-shape latency. Skipped when the
        # caller is already capturing the forward (they take precedence).
        # Never for LSE: _run_2d_graphed replays a cache hit before any gate,
        # and _cheap_2d_sig / the graph key / its refs carry no LSE, so an
        # LSE-off graph on the same buffers would serve the request unwritten.
        if (
            tuning_spec is None
            and not problem.emit_lse
            and is_torch_tensor(q)
            and _enable_2d_graph_replay(problem, _launch_arch)
            and not _torch_stream_capturing()
        ):
            graphed = _run_2d_graphed(
                problem,
                q=q,
                k=k,
                v=v,
                out=out,
                cu_seqlens_q=cu_seqlens_q,
                seqused_k=seqused_k,
                softmax_scale=softmax_scale,
                block_table=block_table,
                softcap=softcap,
                sinks=sinks,
                bt_stride=bt_stride,
                alibi_slopes=alibi_slopes,
                qq_bias=qq_bias,
                qq_bias_stride_0=qq_bias_stride_0,
                additive_bias=additive_bias,
                additive_bias_batch_stride=additive_bias_batch_stride,
                additive_bias_head_stride=additive_bias_head_stride,
                additive_bias_sq_stride=additive_bias_sq_stride,
                k_scale=k_scale,
                v_scale=v_scale,
                out_scale=out_scale,
                stream=stream,
            )
            if graphed is not _GRAPH_FALLBACK:
                return graphed
        ok_t, reason_t = _explicit_path_supported(
            problem, tuning_spec, "2d", _launch_arch
        )
        if ok_t:
            # Hot path: compute the cache key directly from the problem +
            # selectors (skip the 17-field dataclass build). Spec is only
            # built on cache miss inside _get_2d_launcher and for grid
            # math below.
            key = (
                tuning_spec.cache_key()
                if tuning_spec is not None
                else _tiled_cache_key(problem, _launch_arch)
            )
            launcher = _get_2d_launcher(
                problem, key, arch=_launch_arch, tuning_spec=tuning_spec
            )
            # The dispatcher must launch with the same BLOCK_Q/threads the
            # kernel was built for. Cache that fixed metadata per kernel key so
            # repeated same-shape calls avoid selector math on the hot path.
            meta = _get_2d_launch_meta(
                problem, key, arch=_launch_arch, tuning_spec=tuning_spec
            )
            vals = _attn_values(
                problem=problem,
                q=q,
                k=k,
                v=v,
                out=out,
                cu_seqlens_q=cu_seqlens_q,
                seqused_k=seqused_k,
                softmax_scale=softmax_scale,
                block_table=block_table,
                softcap=softcap,
                sinks=sinks,
                bt_stride=bt_stride,
                include_bt_stride=True,
                alibi_slopes=alibi_slopes,
                qq_bias=qq_bias,
                qq_bias_stride_0=qq_bias_stride_0,
                include_qq_bias_stride=True,
                additive_bias=additive_bias,
                additive_bias_batch_stride=additive_bias_batch_stride,
                additive_bias_head_stride=additive_bias_head_stride,
                additive_bias_sq_stride=additive_bias_sq_stride,
                include_additive_bias_strides=True,
                k_scale=k_scale,
                v_scale=v_scale,
                out_scale=out_scale,
                kv_addr_limit=meta.kv_addr_limit,
                lse=lse,
            )
            return launcher(
                vals,
                config=LaunchConfig(
                    grid=meta.grid,
                    block=meta.block,
                    stream=int(stream),
                ),
            )
        if backend == "tiled":
            raise NotImplementedError(reason_t)

    if problem.emit_lse and backend == "auto":
        # Only split-KV and tiled 2D write LSE; the scalar fallback below does
        # not (its gate refuses LSE), so name why each LSE path declined.
        declined = f"tiled 2D: {reason_t}"
        if reason_3d is not None:
            declined = f"split-KV: {reason_3d}; {declined}"
        raise NotImplementedError(
            "LSE output needs the split-KV or tiled 2D attention path, which "
            f"declined this problem ({declined})"
        )

    # Scalar fallback. Uses the same KernelLauncher infrastructure as
    # the tiled paths so module load + arg lifetime + stream resolution
    # are handled by-construction.
    ok, reason = supports_native_unified_attention(problem, _launch_arch)
    if not ok:
        raise NotImplementedError(reason)
    key = _cache_key(problem, _launch_arch)
    launcher = _get_scalar_launcher(problem, key, arch=_launch_arch)
    vals = _attn_values(
        problem=problem,
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=seqused_k,
        softmax_scale=softmax_scale,
        block_table=block_table,
        softcap=softcap,
        sinks=sinks,
        bt_stride=bt_stride,
        include_bt_stride=True,
        k_scale=k_scale,
        v_scale=v_scale,
        out_scale=out_scale,
        # No i64 mode: K/V are i32 element offsets.
        kv_addr_limit=_kv_addr_limit(problem, None),
    )
    return launcher(
        vals,
        config=LaunchConfig(
            grid=(
                int(problem.total_q),
                int(problem.num_query_heads),
                int(problem.head_size),
            ),
            block=(64, 1, 1),
            stream=int(stream),
        ),
    )


@dataclass(frozen=True)
class UnifiedAttention2DSpec:
    problem: UnifiedAttentionProblem
    name: str = "rocke_unified_attention_2d_scalar"

    @property
    def dtype_ir(self) -> Type:
        if self.problem.dtype == "fp16":
            return F16
        if self.problem.dtype == "bf16":
            return BF16
        raise ValueError(
            f"unsupported dtype for scalar 2D kernel: {self.problem.dtype}"
        )

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            f"h{p.num_query_heads}",
            f"kv{p.num_kv_heads}",
            f"d{p.head_size}",
            f"b{p.block_size}",
            p.dtype,
            flags={
                "sink": p.use_sinks,
                "sw": p.sliding_window > 0,
                "softcap": p.softcap > 0,
                "fp8kv": p.use_fp8,
                "tl": p.causal_top_left,
                **_right_bound_flag(p),
            },
        )


def _right_bound_flag(p: UnifiedAttentionProblem) -> dict:
    """Kernel-name token for a non-causal right bound: ``rbu`` (unbounded) or ``rb<R>``."""
    if p.right_bound == 0:
        return {}
    return {("rbu" if p.right_bound < 0 else f"rb{p.right_bound}"): True}


def _scalar_context_len(b: IRBuilder, p: UnifiedAttentionProblem, kv_len, q_len):
    """Diagonal offset: query ``q`` sits at ``context_len + q``.

    bottom-right: ``kv_len - q_len``; top-left: 0.
    """
    if p.causal_top_left:
        return b.const_i32(0)
    return b.sub(kv_len, q_len)


def _scalar_band_ok(
    b: IRBuilder,
    p: UnifiedAttentionProblem,
    context_len,
    query_pos,
    kpos,
) -> Optional[Value]:
    """Visibility of key ``kpos`` for the query: the right bound ``k <= d + right``
    (``d = context_len + query_pos``) AND the left bound ``d - k < sliding_window``.
    ``None`` when neither bounds anything (the loop range already limits to kv_len).
    """
    ok = None
    if p.right_bound >= 0:
        upper = b.add(context_len, query_pos)
        if p.right_bound > 0:
            upper = b.add(upper, b.const_i32(p.right_bound))
        ok = b.cmp_le(kpos, upper)
    if p.sliding_window > 0:
        dist = b.sub(b.add(context_len, query_pos), kpos)
        sw_ok = b.cmp_lt(dist, b.const_i32(p.sliding_window))
        ok = sw_ok if ok is None else b.land(ok, sw_ok)
    return ok


def build_unified_attention_2d(
    spec: UnifiedAttention2DSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """Build a scalar-correct 2D unified-attention kernel.

    One workgroup computes one output element `(query_token, query_head, dim)`.
    This is deliberately a correctness kernel: it implements the full paged
    online-softmax semantics for fp16/bf16 without relying on Triton. The
    optimized MFMA/tiled kernel will replace this body once parity is locked.

    The body is arch-neutral -- one scalar element per workgroup, no MMA atom, no
    LDS, no cross-lane op -- so `arch` selects nothing here; it is validated and
    the emitted `KernelDef` is identical for every target. It is still part of the
    signature because a kernel descriptor has to name a target without calling the
    builder, and that only works if every builder has the same shape.
    """
    validate_arch(arch)
    p = spec.problem
    if p.dtype not in ("fp16", "bf16"):
        raise ValueError("scalar 2D kernel currently supports fp16/bf16")
    if p.use_additive_bias:
        raise ValueError(_scalar_additive_bias_refusal("2D"))
    dtype = spec.dtype_ir
    kv_dtype = FP8E4M3 if p.use_fp8 else dtype
    kv_vec_align = 8 if p.use_fp8 else 16
    kv_scalar_align = 1 if p.use_fp8 else 2
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = 64

    output = b.param(
        "output_ptr", PtrType(dtype, "global"), noalias=True, writeonly=True, align=16
    )
    abi = _declare_scalar_attn_params(b, dtype, kv_dtype=kv_dtype)
    query = abi["query"]
    key = abi["key"]
    value = abi["value"]
    sinks = abi["sink"]
    block_tables = abi["block_tables"]
    seq_lens = abi["seq_lens"]
    cu_q = abi["cu_q"]
    scale = abi["scale"]
    k_scale = abi["k_scale"]
    v_scale = abi["v_scale"]
    _out_scale = b.param("out_scale", F32)
    softcap = b.param("softcap", F32)
    num_seqs = b.param("num_seqs", I32)
    bt_stride = b.param("block_table_stride", I32)

    q_tok = b.block_id_x()
    q_head = b.block_id_y()
    dim = b.block_id_z()
    tid = b.thread_id_x()
    active = b.cmp_eq(tid, b.const_i32(0))

    # Find seq_idx by scanning cu_q: largest i such that cu_q[i] <= q_tok.
    seq_init = b.const_i32(0)
    scan = b.scf_for_iter(
        b.const_i32(0), num_seqs, b.const_i32(1), [("seq_idx", seq_init)], iv_name="si"
    )
    with scan as (si, (seq_idx,)):
        start_i = b.global_load_i32(cu_q, si)
        le = b.cmp_le(start_i, q_tok)
        next_seq = b.select(le, si, seq_idx)
        b.scf_yield(next_seq)
    seq_idx = scan.results[0]

    cu_start = b.global_load_i32(cu_q, seq_idx)
    cu_stop = b.global_load_i32(cu_q, b.add(seq_idx, b.const_i32(1)))
    q_len = b.sub(cu_stop, cu_start)
    query_pos = b.sub(q_tok, cu_start)
    kv_len = b.global_load_i32(seq_lens, seq_idx)
    context_len = _scalar_context_len(b, p, kv_len, q_len)
    kv_head = _magic_div(b, q_head, p.num_queries_per_kv)

    neg_inf = b.const_f32(float("-inf"))
    zero_f = b.const_f32(0.0)
    one_f = b.const_f32(1.0)
    rcp_ln2 = b.const_f32(1.4426950408889634)

    if p.use_sinks:
        sink_h = b.global_load(sinks, q_head, dtype, align=2)
        init_m = b.fmul(b.cast_to_f32(sink_h), rcp_ln2)
        init_l = one_f
    else:
        init_m = neg_inf
        init_l = one_f
    init_acc = zero_f

    # Coordinate transforms over the kernel's tensors. Q/output are a
    # naive ``(query_token, query_head, dim)`` layout; the paged KV
    # cache uses ``PagedKvDescriptor`` (in element units, not bytes).
    # Both share the descriptor builders the 3D/reduce scalar kernels use.
    q_desc = _q_descriptor(p)
    kv_desc_elem = _paged_kv_descriptor(p)

    loop = b.scf_for_iter(
        b.const_i32(0),
        kv_len,
        b.const_i32(1),
        [("m", init_m), ("l", init_l), ("acc", init_acc)],
        iv_name="kpos",
    )
    with loop as (kpos, (m_val, l_val, acc_val)):
        physical, token_in_block = _physical_block_and_token(
            b, p, block_tables, bt_stride, seq_idx, kpos
        )

        # Vectorised QK dot product. Both Q[q_tok, q_head, :] and
        # K[physical, token_in_block, kv_head, :] are stride-1 along the
        # head_size axis, so we read them in ``vec8`` chunks (one
        # ds_read_b128 / buffer_load_b128 each). The inner accumulation
        # order ``score += q[d] * k[d]`` is preserved by walking the
        # vec lanes in order, so the result is bit-identical to the
        # prior per-element unroll. ``head_size`` is restricted to
        # {64, 128, 256} by :func:`supports_native_unified_attention`,
        # so it always divides cleanly by 8.
        score = zero_f
        q_off_base, _ = q_desc.offset(b, token=q_tok, head=q_head, dim=b.const_i32(0))
        k_off_base = kv_desc_elem.offset(
            b,
            physical_block=physical,
            token_in_block=token_in_block,
            kv_head=kv_head,
            dim=b.const_i32(0),
        )
        VEC = 8
        for d8 in b.unroll(p.head_size // VEC):
            d_base = b.const_i32(d8 * VEC)
            qv_vec = b.global_load_vN(
                query, b.add(q_off_base, d_base), dtype, VEC, align=16
            )
            kv_vec = b.global_load_vN(
                key, b.add(k_off_base, d_base), kv_dtype, VEC, align=kv_vec_align
            )
            for i in range(VEC):
                qv = b.cast_to_f32(b.vec_extract(qv_vec, i))
                kv = b.vec_extract(kv_vec, i)
                kv_f = b.cvt_fp8_to_f32(kv) if p.use_fp8 else b.cast_to_f32(kv)
                if p.use_fp8:
                    kv_f = b.fmul(kv_f, k_scale)
                score = b.fadd(
                    score,
                    b.fmul(qv, kv_f),
                )
        # Defensive tail scalar fold for head_size % 8 != 0; in
        # production this loop is empty.
        for d in b.unroll((p.head_size // VEC) * VEC, p.head_size):
            d_v = b.const_i32(d)
            q_off, _ = q_desc.offset(b, token=q_tok, head=q_head, dim=d_v)
            k_off = kv_desc_elem.offset(
                b,
                physical_block=physical,
                token_in_block=token_in_block,
                kv_head=kv_head,
                dim=d_v,
            )
            qv_s = b.cast_to_f32(b.global_load(query, q_off, dtype, align=2))
            kv_raw = b.global_load(key, k_off, kv_dtype, align=kv_scalar_align)
            kv_s = b.cvt_fp8_to_f32(kv_raw) if p.use_fp8 else b.cast_to_f32(kv_raw)
            if p.use_fp8:
                kv_s = b.fmul(kv_s, k_scale)
            score = b.fadd(score, b.fmul(qv_s, kv_s))

        score = b.fmul(b.fmul(score, scale), rcp_ln2)
        if p.softcap > 0:
            score = b.fmul(_apply_softcap(b, score, softcap), rcp_ln2)

        band_ok = _scalar_band_ok(b, p, context_len, query_pos, kpos)
        if band_ok is not None:
            score = b.select(band_ok, score, neg_inf)
        new_m_raw = b.fmax(m_val, score)
        # If both running max and current score are -inf, the row has seen no key
        # yet; use 0 as the exponent reference so alpha/prob are 0 instead of NaN
        # (matches Triton's `m_j = tl.where(m_j > -inf, m_j, 0.0)`). Carry the raw
        # max: carrying the 0 pins m at 0 past masked leading keys (sliding
        # window), and exp2(s - 0) then underflows P for very negative scores.
        is_finite = b.fcmp("ogt", new_m_raw, neg_inf)
        new_m = b.select(is_finite, new_m_raw, zero_f)
        alpha = b.exp2(b.fsub(m_val, new_m))
        prob = b.exp2(b.fsub(score, new_m))
        new_l = b.fadd(b.fmul(l_val, alpha), prob)
        v_off = kv_desc_elem.offset(
            b,
            physical_block=physical,
            token_in_block=token_in_block,
            kv_head=kv_head,
            dim=dim,
        )
        vv_raw = b.global_load(value, v_off, kv_dtype, align=kv_scalar_align)
        vv = b.cvt_fp8_to_f32(vv_raw) if p.use_fp8 else b.cast_to_f32(vv_raw)
        if p.use_fp8:
            vv = b.fmul(vv, v_scale)
        new_acc = b.fadd(b.fmul(acc_val, alpha), b.fmul(prob, vv))
        b.scf_yield(new_m_raw, new_l, new_acc)

    out_val = b.fmul(loop.results[2], b.rcp(loop.results[1]))
    # Rows can see no key at all under any mask (bottom-right causal with Sq > Skv,
    # or a window / right bound): store 0 instead of acc * rcp(0) == NaN. This is
    # the tiled 2D epilogue's rule: only an exact-zero sum counts as keyless, so a
    # NaN ``l`` still reaches O.
    out_val = b.select(b.fcmp("oeq", loop.results[1], zero_f), zero_f, out_val)
    out_cast = b.cast_f32_to(out_val, dtype)
    out_off, _ = q_desc.offset(b, token=q_tok, head=q_head, dim=dim)
    valid = b.land(active, b.cmp_lt(dim, b.const_i32(p.head_size)))
    with b.scf_if(valid):
        b.global_store(output, out_off, out_cast, align=2)
    return b.kernel


@dataclass(frozen=True)
class UnifiedAttention3DSpec(UnifiedAttention2DSpec):
    name: str = "rocke_unified_attention_3d_scalar"
    num_segments: int = 8

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            f"h{p.num_query_heads}",
            f"kv{p.num_kv_heads}",
            f"d{p.head_size}",
            f"b{p.block_size}",
            f"seg{self.num_segments}",
            p.dtype,
            flags={
                "tl": p.causal_top_left,
                **_right_bound_flag(p),
                "sw": p.sliding_window > 0,
            },
        )


def build_unified_attention_3d(
    spec: UnifiedAttention3DSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """Build scalar-correct split-3D segment attention kernel.

    Arch-neutral like the 2D builder: `arch` is validated, not consumed. See
    `build_unified_attention_2d` for why it is in the signature anyway.
    """
    validate_arch(arch)
    p = spec.problem
    if p.use_additive_bias:
        raise ValueError(_scalar_additive_bias_refusal("3D"))
    dtype = spec.dtype_ir
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = 64

    segm_output = b.param(
        "segm_output_ptr",
        PtrType(F32, "global"),
        noalias=True,
        writeonly=True,
        align=16,
    )
    segm_max = b.param(
        "segm_max_ptr", PtrType(F32, "global"), noalias=True, writeonly=True, align=16
    )
    segm_expsum = b.param(
        "segm_expsum_ptr",
        PtrType(F32, "global"),
        noalias=True,
        writeonly=True,
        align=16,
    )
    abi = _declare_scalar_attn_params(b, dtype)
    query = abi["query"]
    key = abi["key"]
    value = abi["value"]
    block_tables = abi["block_tables"]
    seq_lens = abi["seq_lens"]
    cu_q = abi["cu_q"]
    scale = abi["scale"]
    _softcap = b.param("softcap", F32)
    num_seqs = b.param("num_seqs", I32)
    bt_stride = b.param("block_table_stride", I32)

    q_tok = b.block_id_x()
    q_head = b.block_id_y()
    zd = b.block_id_z()
    segm_idx, dim = _magic_div_mod(b, zd, p.head_size)
    tid = b.thread_id_x()
    active = b.cmp_eq(tid, b.const_i32(0))

    seq_idx = _emit_find_seq_idx_scan(b, cu_q, q_tok, num_seqs)
    cu_start = b.global_load_i32(cu_q, seq_idx)
    cu_stop = b.global_load_i32(cu_q, b.add(seq_idx, b.const_i32(1)))
    q_len = b.sub(cu_stop, cu_start)
    query_pos = b.sub(q_tok, cu_start)
    kv_len = b.global_load_i32(seq_lens, seq_idx)
    context_len = _scalar_context_len(b, p, kv_len, q_len)
    kv_head = _magic_div(b, q_head, p.num_queries_per_kv)
    tiles_per_segment = _magic_div(
        b,
        b.add(kv_len, b.const_i32(spec.num_segments * p.block_size - 1)),
        spec.num_segments * p.block_size,
    )
    seg_start = b.mul(segm_idx, b.mul(tiles_per_segment, b.const_i32(p.block_size)))
    seg_stop_i = b.mul(
        b.add(segm_idx, b.const_i32(1)),
        b.mul(tiles_per_segment, b.const_i32(p.block_size)),
    )
    seg_stop_i = b.select(b.cmp_lt(seg_stop_i, kv_len), seg_stop_i, kv_len)

    neg_inf = b.const_f32(float("-inf"))
    zero_f = b.const_f32(0.0)
    rcp_ln2 = b.const_f32(1.4426950408889634)
    init_m = neg_inf
    init_l = zero_f
    init_acc = zero_f

    loop = b.scf_for_iter(
        seg_start,
        seg_stop_i,
        b.const_i32(1),
        [("m", init_m), ("l", init_l), ("acc", init_acc)],
        iv_name="kpos",
    )
    with loop as (kpos, (m_val, l_val, acc_val)):
        score = _emit_qk_score(
            b,
            p,
            dtype,
            query,
            key,
            block_tables,
            bt_stride,
            seq_idx,
            q_tok,
            q_head,
            kv_head,
            kpos,
            scale,
            rcp_ln2,
        )
        # Every mask, the default one included: the right (causal) bound, and
        # the left (sliding-window) bound whenever sliding_window > 0.
        band_ok = _scalar_band_ok(b, p, context_len, query_pos, kpos)
        if band_ok is not None:
            score = b.select(band_ok, score, neg_inf)
        new_m_raw = b.fmax(m_val, score)
        # A segment, or a segment's leading keys, can be fully masked for a row:
        # a default-mask prefill row whose causal limit ends before a trailing
        # segment, top-left decode (only key 0 visible), a window or right bound.
        # Use 0 as the exponent reference there so alpha/prob are 0 rather than
        # exp2(-inf - -inf) = NaN, but carry and store the raw max: it stays -inf
        # until a key is seen, so the reduce ignores an empty segment and a
        # masked prefix cannot pin m at 0.
        new_m = b.select(b.fcmp("ogt", new_m_raw, neg_inf), new_m_raw, zero_f)
        alpha = b.exp2(b.fsub(m_val, new_m))
        prob = b.exp2(b.fsub(score, new_m))
        new_l = b.fadd(b.fmul(l_val, alpha), prob)
        vv = _emit_v_load(
            b, p, dtype, value, block_tables, bt_stride, seq_idx, kv_head, kpos, dim
        )
        new_acc = b.fadd(b.fmul(acc_val, alpha), b.fmul(prob, vv))
        b.scf_yield(new_m_raw, new_l, new_acc)

    ml_desc, out_desc = _segm_descriptors(p, spec.num_segments)
    base, _ = out_desc.offset(b, token=q_tok, head=q_head, seg=segm_idx, dim=dim)
    with b.scf_if(active):
        b.global_store(segm_output, base, loop.results[2], align=4)
        is_dim0 = b.cmp_eq(dim, b.const_i32(0))
        with b.scf_if(is_dim0):
            segm_base, _ = ml_desc.offset(
                b,
                token=q_tok,
                head=q_head,
                seg=segm_idx,
            )
            b.global_store(segm_max, segm_base, loop.results[0], align=4)
            b.global_store(segm_expsum, segm_base, loop.results[1], align=4)
    return b.kernel


@dataclass(frozen=True)
class UnifiedAttentionReduceSpec:
    problem: UnifiedAttentionProblem
    num_segments: int
    name: str = "rocke_unified_attention_reduce_scalar"

    @property
    def dtype_ir(self) -> Type:
        return F16 if self.problem.dtype == "fp16" else BF16

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            f"h{p.num_query_heads}",
            f"d{p.head_size}",
            f"seg{self.num_segments}",
            p.dtype,
        )


def build_unified_attention_reduce(
    spec: UnifiedAttentionReduceSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """Build the scalar cross-segment reduction that finishes a split-3D attention.

    Arch-neutral like the 2D builder: `arch` is validated, not consumed. See
    `build_unified_attention_2d` for why it is in the signature anyway.
    """
    validate_arch(arch)
    p = spec.problem
    dtype = spec.dtype_ir
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = 64
    out = b.param(
        "output_ptr", PtrType(dtype, "global"), noalias=True, writeonly=True, align=16
    )
    segm_output = b.param(
        "segm_output_ptr", PtrType(F32, "global"), readonly=True, align=16
    )
    segm_max = b.param("segm_max_ptr", PtrType(F32, "global"), readonly=True, align=16)
    segm_expsum = b.param(
        "segm_expsum_ptr", PtrType(F32, "global"), readonly=True, align=16
    )
    _seq_lens = b.param("seq_lens_ptr", PtrType(I32, "global"), readonly=True, align=4)
    _cu_q = b.param(
        "query_start_len_ptr", PtrType(I32, "global"), readonly=True, align=4
    )
    q_tok = b.block_id_x()
    q_head = b.block_id_y()
    dim = b.block_id_z()
    tid = b.thread_id_x()
    active = b.cmp_eq(tid, b.const_i32(0))
    neg_inf = b.const_f32(float("-inf"))
    zero = b.const_f32(0.0)
    ml_desc, seg_out_desc = _segm_descriptors(p, spec.num_segments)
    q_desc = _q_descriptor(p)
    max_loop = b.scf_for_iter(
        b.const_i32(0),
        b.const_i32(spec.num_segments),
        b.const_i32(1),
        [("mx", neg_inf)],
        iv_name="seg",
    )
    # A segment that saw no key stores max = -inf with sum = 0: the segment kernel
    # carries the raw max, so the max pass ignores that segment as is, and the
    # combine pass weights it by exp2(-inf - ref) = 0 whenever ref is finite. ref
    # is the overall max, or 0 when every segment is empty (overall = -inf), the
    # same exponent-reference clamp the segment kernel uses: a row with no key at
    # all then has den = 0 and gets O = 0 instead of NaN from exp2(-inf - -inf) or
    # acc * rcp(0). Only an exact zero den counts as empty, so a NaN sum or
    # denominator still yields NaN.
    with max_loop as (seg, (mx,)):
        idx, _ = ml_desc.offset(b, token=q_tok, head=q_head, seg=seg)
        mv = b.global_load_f32(segm_max, idx)
        b.scf_yield(b.fmax(mx, mv))
    overall = max_loop.results[0]
    ref = b.select(b.fcmp("ogt", overall, neg_inf), overall, zero)
    red = b.scf_for_iter(
        b.const_i32(0),
        b.const_i32(spec.num_segments),
        b.const_i32(1),
        [("den", zero), ("acc", zero)],
        iv_name="seg2",
    )
    with red as (seg, (den, acc)):
        idx, _ = ml_desc.offset(b, token=q_tok, head=q_head, seg=seg)
        mv = b.global_load_f32(segm_max, idx)
        lv = b.global_load_f32(segm_expsum, idx)
        factor = b.exp2(b.fsub(mv, ref))
        den2 = b.fadd(den, b.fmul(lv, factor))
        out_idx, _ = seg_out_desc.offset(
            b,
            token=q_tok,
            head=q_head,
            seg=seg,
            dim=dim,
        )
        ov = b.global_load_f32(segm_output, out_idx)
        acc2 = b.fadd(acc, b.fmul(ov, factor))
        b.scf_yield(den2, acc2)
    result = b.fmul(red.results[1], b.rcp(red.results[0]))
    result = b.select(b.fcmp("oeq", red.results[0], zero), zero, result)
    cast = b.cast_f32_to(result, dtype)
    out_idx, _ = q_desc.offset(b, token=q_tok, head=q_head, dim=dim)
    with b.scf_if(active):
        b.global_store(out, out_idx, cast, align=2)
    return b.kernel


def _emit_find_seq_idx_scan(
    b: IRBuilder, cu_q: Value, q_tok: Value, num_seqs: Value
) -> Value:
    """Find ``seq_idx`` for the given Q token via a binary search.

    P74: replaces the historical linear scan (``O(num_seqs)``) with
    the shared ``binary_search_seq_idx`` helper in per-token mode
    (``cu_q[s] <= q_tok < cu_q[s+1]``). Cosmetic on the scalar
    oracle but matches the tiled kernels' shape and saves
    ``O(num_seqs - log2(num_seqs))`` linear-scan iterations on
    high-batch decode workloads.
    """
    from rocke.helpers.attention import binary_search_seq_idx

    return binary_search_seq_idx(
        b,
        cu_q,
        q_tok,
        num_seqs,
        block_q=1,  # unused in per_token mode
        iterations=32,  # bounded scf.for trip count; 32 covers num_seqs <= 2^32
        per_token=True,
    )


def _declare_scalar_attn_params(
    b: IRBuilder, dtype_ir: Type, *, kv_dtype: Optional[Type] = None
) -> dict:
    """Declare the shared scalar-attention ABI prefix (Q/K/V + aux + scales).

    The 2D and 3D scalar reference kernels declare an identical leading run
    of params -- ``query/key/value``, the ``sink/block_tables/seq_lens/alibi/
    qq_bias/cu_q`` aux pointers, then the ``scale/k_scale/v_scale`` f32
    scalars -- in exactly this order. Param declaration order is load-bearing
    (it fixes the kernel arg layout / ABI), so this helper emits the same
    ``b.param`` calls in the same order, returning the SSA values by name. The
    builders append their own kernel-specific tail params (``out_scale``,
    ``softcap``, ``num_seqs``, ...) after calling this, preserving the overall
    ABI byte-for-byte.

    The ``sink`` and ``alibi``/``qq_bias`` pointers are unused by the scalar
    oracle bodies (they only model causal/sliding masking + softcap), but they
    are part of the AITER ABI and must occupy their slots.
    """
    kv_dtype = kv_dtype or dtype_ir
    query = b.param(
        "query_ptr", PtrType(dtype_ir, "global"), noalias=True, readonly=True, align=16
    )
    key = b.param(
        "key_cache_ptr",
        PtrType(kv_dtype, "global"),
        noalias=True,
        readonly=True,
        align=16,
    )
    value = b.param(
        "value_cache_ptr",
        PtrType(kv_dtype, "global"),
        noalias=True,
        readonly=True,
        align=16,
    )
    sink = b.param("sink_ptr", PtrType(dtype_ir, "global"), readonly=True, align=16)
    block_tables = b.param(
        "block_tables_ptr", PtrType(I32, "global"), readonly=True, align=4
    )
    seq_lens = b.param("seq_lens_ptr", PtrType(I32, "global"), readonly=True, align=4)
    alibi = b.param("alibi_slopes_ptr", PtrType(F32, "global"), readonly=True, align=4)
    qq_bias = b.param("qq_bias_ptr", PtrType(F32, "global"), readonly=True, align=4)
    cu_q = b.param(
        "query_start_len_ptr", PtrType(I32, "global"), readonly=True, align=4
    )
    scale = b.param("scale", F32)
    k_scale = b.param("k_scale", F32)
    v_scale = b.param("v_scale", F32)
    return {
        "query": query,
        "key": key,
        "value": value,
        "sink": sink,
        "block_tables": block_tables,
        "seq_lens": seq_lens,
        "alibi": alibi,
        "qq_bias": qq_bias,
        "cu_q": cu_q,
        "scale": scale,
        "k_scale": k_scale,
        "v_scale": v_scale,
    }


def _q_descriptor(p: UnifiedAttentionProblem) -> TensorDescriptor:
    """Element-unit Q/output descriptor: ``(token, head, dim)``."""
    return TensorDescriptor.naive(
        "Q",
        lengths=[p.max_seqlen_q + 1, p.num_query_heads, p.head_size],
        coord_names=("token", "head", "dim"),
    )


def _paged_kv_descriptor(p: UnifiedAttentionProblem) -> PagedKvDescriptor:
    """Element-unit paged-KV descriptor for the scalar kernels."""
    return PagedKvDescriptor(
        block_size=p.block_size,
        stride_0=p.block_size * p.num_kv_heads * p.head_size,
        stride_1=p.num_kv_heads * p.head_size,
        stride_2=p.head_size,
        stride_3=1,
    )


def _segm_descriptors(
    p: UnifiedAttentionProblem,
    num_segments: int,
) -> Tuple[TensorDescriptor, TensorDescriptor]:
    """``(segm_ml, segm_output)`` descriptors used by 3D + reduce kernels.

    Layouts:

      ``segm_ml``      : ``[total_q, num_query_heads, num_segments]``
      ``segm_output``  : ``[total_q, num_query_heads, num_segments, head_size]``

    Both are produced by ``build_unified_attention_3d`` and consumed by
    ``build_unified_attention_reduce``. Encoding them as descriptors
    means every offset becomes ``desc.offset(token=..., head=..., seg=...,
    dim=...)`` instead of the original ``add(mul, mul)`` ladder.
    """
    ml_desc = TensorDescriptor.naive(
        "segm_ml",
        lengths=[p.max_seqlen_q + 1, p.num_query_heads, num_segments],
        coord_names=("token", "head", "seg"),
    )
    out_desc = TensorDescriptor.naive(
        "segm_output",
        lengths=[
            p.max_seqlen_q + 1,
            p.num_query_heads,
            num_segments,
            p.head_size,
        ],
        coord_names=("token", "head", "seg", "dim"),
    )
    return ml_desc, out_desc


def _emit_qk_score(
    b: IRBuilder,
    p: UnifiedAttentionProblem,
    dtype: Type,
    query: Value,
    key: Value,
    block_tables: Value,
    bt_stride: Value,
    seq_idx: Value,
    q_tok: Value,
    q_head: Value,
    kv_head: Value,
    kpos: Value,
    scale: Value,
    rcp_ln2: Value,
) -> Value:
    """Per-(query_token, query_head) QK dot product for the scalar kernels.

    The dot product sums ``head_size`` half-precision element pairs into
    one f32 score. Both Q[q_tok, q_head, :] and
    K[physical_block, token_in_block, kv_head, :] are contiguous along
    the head_size dimension (the innermost stride-1 axis of their
    respective descriptors), so the kernel reads them in
    ``vec8`` chunks via :meth:`IRBuilder.global_load_vN` instead of
    one 16-bit ``b.global_load`` per element. The inner accumulation
    order is preserved (``score += q[d] * k[d]`` for ``d`` increasing
    monotonically), so the result is bit-identical to the prior
    per-element form.

    Head sizes that aren't a multiple of 8 fall back to a tail loop;
    in production the scalar kernels are only built for
    ``head_size in {64, 128, 256}`` (see
    :func:`supports_native_unified_attention`), all multiples of 8.
    """
    score = b.const_f32(0.0)
    physical, token_in_block = _physical_block_and_token(
        b, p, block_tables, bt_stride, seq_idx, kpos
    )
    q_desc = _q_descriptor(p)
    kv_desc = _paged_kv_descriptor(p)
    q_off_base, _ = q_desc.offset(b, token=q_tok, head=q_head, dim=b.const_i32(0))
    k_off_base = kv_desc.offset(
        b,
        physical_block=physical,
        token_in_block=token_in_block,
        kv_head=kv_head,
        dim=b.const_i32(0),
    )
    VEC = 8
    n_vec = p.head_size // VEC
    for d8 in b.unroll(n_vec):
        d_base = b.const_i32(d8 * VEC)
        qv = b.global_load_vN(query, b.add(q_off_base, d_base), dtype, VEC, align=16)
        kv = b.global_load_vN(key, b.add(k_off_base, d_base), dtype, VEC, align=16)
        for i in range(VEC):
            score = b.fadd(
                score,
                b.fmul(
                    b.cast_to_f32(b.vec_extract(qv, i)),
                    b.cast_to_f32(b.vec_extract(kv, i)),
                ),
            )
    # Tail scalar fold for head_size values not a multiple of VEC (defensive;
    # the supported set in supports_native_unified_attention is {64,128,256}
    # — all multiples of 8 — so this loop is empty for any compiled kernel).
    for d in b.unroll(n_vec * VEC, p.head_size):
        d_v = b.const_i32(d)
        q_off, _ = q_desc.offset(b, token=q_tok, head=q_head, dim=d_v)
        k_off = kv_desc.offset(
            b,
            physical_block=physical,
            token_in_block=token_in_block,
            kv_head=kv_head,
            dim=d_v,
        )
        qv_s = b.cast_to_f32(b.global_load(query, q_off, dtype, align=2))
        kv_s = b.cast_to_f32(b.global_load(key, k_off, dtype, align=2))
        score = b.fadd(score, b.fmul(qv_s, kv_s))
    return b.fmul(b.fmul(score, scale), rcp_ln2)


def _emit_v_load(
    b: IRBuilder,
    p: UnifiedAttentionProblem,
    dtype: Type,
    value: Value,
    block_tables: Value,
    bt_stride: Value,
    seq_idx: Value,
    kv_head: Value,
    kpos: Value,
    dim: Value,
) -> Value:
    physical, token_in_block = _physical_block_and_token(
        b, p, block_tables, bt_stride, seq_idx, kpos
    )
    v_off = _paged_kv_descriptor(p).offset(
        b,
        physical_block=physical,
        token_in_block=token_in_block,
        kv_head=kv_head,
        dim=dim,
    )
    return b.cast_to_f32(b.global_load(value, v_off, dtype, align=2))


def _physical_block_and_token(
    b: IRBuilder,
    p: UnifiedAttentionProblem,
    block_tables: Value,
    bt_stride: Value,
    seq_idx: Value,
    kpos: Value,
) -> Tuple[Value, Value]:
    """Look up ``kpos``'s physical KV block in row ``seq_idx`` of the block table.

    ``bt_stride`` is the table's row stride kernarg, not a value derived from
    ``max_seqlen_k``: callers may allocate rows wider than the longest sequence.
    """
    block_idx, token_in_block = _magic_div_mod(b, kpos, p.block_size)
    physical = b.global_load_i32(
        block_tables, b.add(b.mul(seq_idx, bt_stride), block_idx)
    )
    return physical, token_in_block
