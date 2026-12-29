# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Packaging adapter for the gfx950 shape-generic AOT backward-weight convolution.

This is the wgrad sibling of :mod:`builders.common.convolution_backward_data`
(the dgrad AOT adapter), mirrored structurally: one flat descriptor spec
(:class:`Gfx950ConvWgradAotSpec`, every field an ``int`` or ``str``) per rocKE
``KernelIdentity`` of the wgrad AOT catalog, built exactly as the sweep that
produced ``grouped_convolution_instances/gfx950_wgrad.json`` built it.

The contract is 2-D cross-correlation, NHWK dY, KYXC dW, NHWC X, uniform
fp16/bf16 activations, symmetric padding. Eight families are packaged:

* **Implicit GEMM** (``kernel_family`` 0): ``WgradConvSpec``. Fully
  shape-generic -- unlike dgrad's tilde decomposition, a wgrad binary bakes no
  filter, stride, padding or channel count at all, so it carries no sub-GEMM
  record table and runs the problem exactly as the graph states it (no
  ``fold_width``/patch embedding, unlike fwd/dgrad). Its split-K *launch*
  degree is never baked -- the real degree is resolved per request by the
  same cost model :func:`dispatch.grouped_convolution._wgrad_split_k` calls
  (:func:`kernels.common.conv_split_k.resolve_conv_split_k`) -- but the
  catalog's own ``split_k`` field is not a placeholder: ``split_k == 1`` vs
  ``> 1`` is whether the packaged binary was built with an atomic-accumulate
  epilogue at all (``WgradConvSpec``'s ``_needs_atomic``), so a ``split_k ==
  1`` instance is held to degree 1 regardless of what the cost model would
  otherwise pick. A ``two_stage`` instance plans a real two-step launch: Stage
  1 (this instance, built with ``two_stage=True``) f32-atomic-adds its partial
  sums into a scratch workspace instead of 16-bit-atomic-adding into ``dW``;
  Stage 2 (the ``implicit_gemm_wgrad_reduce`` helper,
  :mod:`kernels.common.conv_wgrad_workspace_reduce`) folds the workspace's
  ``ws_replicas`` slabs and casts into ``dW``. The caller must zero the
  workspace before every Stage 1 launch (:attr:`Gfx950ConvWgradPlan.zero_ws`)
  -- Stage 1 accumulates into it.
* **Direct** (``kernel_family`` 1), every one of rocKE's seven wgrad direct
  pipelines (``direct_wgrad``, ``direct_wgrad_tiled``, ``direct_wgrad_dw``,
  ``direct_wgrad_dw_cols``, ``direct_wgrad_dw_mfma``, ``direct_wgrad_gather``,
  ``direct_wgrad_grouped_mfma``). Every one writes an fp32 ``dW``
  (``kernels.common.conv_abi.conv_direct_arg_names``): two
  (``direct_wgrad``, ``direct_wgrad_tiled``) atomic-add into it directly, so
  the caller must zero it first; the other five instead store one partial
  slot per partition into a scratch workspace and need a second kernel,
  ``direct_wgrad_fold``, to sum the partitions into ``dW`` -- which it writes
  whole, so it needs no zeroing. The engine allocates ``dW`` at its native
  16-bit width, so ``direct_wgrad_tiled`` other than its dw16 mode (which
  stores native ``dW`` whole) adds into a zeroed fp32 workspace instead, and
  the ``direct_wgrad_reduce`` helper at one replica casts it into ``dW``. Reuses
  :mod:`kernels.conv.direct_variants`'s ``(variant, problem, knobs)`` table
  rather than re-deriving any of the seven families' shape rules.
* **Helpers** (``kernel_family`` 2): ``direct_wgrad_fold``, packaged so the
  five folded direct pipelines' handler can load it, and
  ``implicit_gemm_wgrad_reduce``, Stage 2 of a two-stage implicit-GEMM
  instance (:mod:`kernels.common.conv_wgrad_workspace_reduce`'s workspace-cast
  kernel, keyed only by dtype and ``ws_replicas`` -- its kernel body reads
  ``wg_M``/``wg_N``/``groups`` as kernargs, so one binary serves every
  problem shape and group count). Neither ever serves a problem on its own.

:func:`gfx950_conv_wgrad_aot_plan` is the launch of one instance on one
problem -- rocKE's own offer (``identity_supports_problem``,
``direct_spec_for_problem``) plus the launch bounds, then its steps and
workspace -- and is what a later native geometry pack ports; the two are
compared by :meth:`Gfx950ConvWgradPlan.digest`.

``instance_id`` is ``KernelIdentity.stable_hash()``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace

from builders.common._conv_aot_common import (
    INT32_MAX as _INT32_MAX,
    fits_i32 as _fits_i32,
    fnv1a64,
    grid_reason as _grid_reason,
    launch_values as _launch_values,
    require_packaged_flavor as _require_flavor,
)
from dispatch.grouped_convolution import (
    DEFAULT_LLVM_FLAVORS_BY_DIRECTION,
    ConvGroupedRequest,
)
from dispatch.grouped_convolution import direct_geometry as _direct_geometry
from kernels.common import conv_direct_grouped as _direct
from kernels.common import conv_implicit_gemm_wgrad as _wgrad
from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from kernels.common.conv_abi import conv_args_signature, conv_direct_args_signature
from kernels.common.conv_args import ConvArgs
from kernels.common.conv_implicit_gemm_wgrad_two_stage import wgrad_workspace_nbytes
from kernels.common.conv_wgrad_abi import wgrad_abi_errors
from kernels.conv.direct_variants import (
    DIRECT_WGRAD_FOLDED as _DIRECT_WGRAD_FOLDED,
    DIRECT_WGRAD_REDUCE,
    DIRECT_WGRAD_TILED,
    direct_wgrad_fold_knobs,
)
from kernels.common.conv_wgrad_workspace_reduce import (
    WgradReduceSpec,
    wgrad_reduce_grid,
    wgrad_reduce_grid_reason,
    wgrad_reduce_signature,
)
from rocke.core.ir import KernelDef

_ARCH = "gfx950"
_WAVE_SIZE = 64
_DTYPES = ("fp16", "bf16")
#: ``KernelIdentity.stable_hash()`` is a SHA-1 hex digest.
_INSTANCE_ID_LENGTH = 40
#: The LLVM flavor the catalog's instances were swept, hashed and measured
#: under (``gfx950_wgrad.json``'s instances all end in it) -- read, not
#: redeclared, from ``dispatch.grouped_convolution``'s own
#: ``DEFAULT_LLVM_FLAVORS_BY_DIRECTION``, the single home of this value
#: (also what the dispatcher's own flavor default reads).
PACKAGED_LLVM_FLAVOR = DEFAULT_LLVM_FLAVORS_BY_DIRECTION[(_ARCH, "wgrad")]

#: ``kernel_family`` values; the metadata field is also an integer engine knob.
KERNEL_FAMILY_IMPLICIT_GEMM = 0
KERNEL_FAMILY_DIRECT = 1
KERNEL_FAMILY_WGRAD_HELPER = 2
_KERNEL_FAMILIES = (
    KERNEL_FAMILY_IMPLICIT_GEMM,
    KERNEL_FAMILY_DIRECT,
    KERNEL_FAMILY_WGRAD_HELPER,
)

#: ``direct_variant`` values. Implicit GEMM carries "none". Unlike dgrad, a
#: wgrad direct identity's ``algorithm`` already *is* its variant name --
#: there is no separate rocKE-internal spelling to translate.
DIRECT_VARIANT_NONE = "none"
DIRECT_VARIANT_WGRAD = "direct_wgrad"
DIRECT_VARIANT_WGRAD_TILED = DIRECT_WGRAD_TILED
DIRECT_VARIANT_WGRAD_DW = "direct_wgrad_dw"
DIRECT_VARIANT_WGRAD_DW_COLS = "direct_wgrad_dw_cols"
DIRECT_VARIANT_WGRAD_DW_MFMA = "direct_wgrad_dw_mfma"
DIRECT_VARIANT_WGRAD_GATHER = "direct_wgrad_gather"
DIRECT_VARIANT_WGRAD_GROUPED_MFMA = "direct_wgrad_grouped_mfma"
HELPER_VARIANT_FOLD = "direct_wgrad_fold"
#: Stage 2 of a two-stage implicit-GEMM instance: folds the workspace's
#: ``ws_replicas`` slabs and casts to ``dW``
#: (:mod:`kernels.common.conv_wgrad_workspace_reduce`). rocKE's own name for
#: this exact helper (``kernels.conv.direct_variants.DIRECT_WGRAD_REDUCE``,
#: ``select_direct_kernel_builder``'s dispatch table already maps it to
#: ``build_conv_wgrad_workspace_reduce``, the same builder this module calls)
#: -- reused rather than invented, so the catalog never carries two names for
#: the one kernel. It has no filter/stride/pad/cpg capability axes at all
#: (``kernels.conv.direct_aot_jobs._WGRAD_REDUCE_CAPS``), so it is packaged
#: and probed outside ``direct_variants``' generic capability-probe path (see
#: :attr:`Gfx950ConvWgradAotSpec.is_reduce_helper`), exactly as rocKE's own
#: ``_helper_identity`` special-cases it rather than deriving it from caps.
HELPER_VARIANT_WGRAD_REDUCE = DIRECT_WGRAD_REDUCE
#: The replica count of the reduce helper a fp32-dW ``direct_wgrad_tiled``
#: instance casts its workspace with: the kernel accumulates into one slab, so
#: the helper is a pure fp32 -> native cast.
TILED_CAST_WS_REPLICAS = 1

#: Direct families rocKE's gfx950 wgrad list registers (its dispatcher serves
#: them: ``dispatch.grouped_convolution``'s ``gfx950_wgrad.json``) that the
#: provider's KDPs hold back: the installed ``sort_kernel_catalog`` ranker has
#: no categorical code for their ``direct_variant``, because its training
#: catalog listed them but no training shape admitted them. One admitted kernel
#: without a code makes the heuristic's feature extraction fail, and the whole
#: ranking of every problem it serves falls back to the native order. The
#: Python and C++ selections therefore differ on purpose for a shape only these
#: serve (pinned by
#: ``test_the_provider_held_families_diverge_from_the_dispatcher_by_design``).
#: Ship one again with a ranker trained on a corpus holding a shape it serves
#: (``make_conv_wgrad_aot_config.uncoded_categoricals`` is the check that
#: fails first) and drop it from here.
PROVIDER_HELD_DIRECT_VARIANTS = frozenset({DIRECT_VARIANT_WGRAD_DW_COLS})
_DIRECT_VARIANTS = (
    DIRECT_VARIANT_WGRAD,
    DIRECT_VARIANT_WGRAD_TILED,
    DIRECT_VARIANT_WGRAD_DW,
    DIRECT_VARIANT_WGRAD_DW_COLS,
    DIRECT_VARIANT_WGRAD_DW_MFMA,
    DIRECT_VARIANT_WGRAD_GATHER,
    DIRECT_VARIANT_WGRAD_GROUPED_MFMA,
)
_HELPER_VARIANTS = (HELPER_VARIANT_FOLD, HELPER_VARIANT_WGRAD_REDUCE)
#: The families that store partial slots and need the fold helper: rocKE's
#: ``kernels.conv.direct_variants.DIRECT_WGRAD_FOLDED``, less the ones this
#: gfx950 adapter does not package (``direct_wgrad_grouped_wmma`` is a WMMA
#: family).
_FOLDED_VARIANTS = tuple(v for v in _DIRECT_WGRAD_FOLDED if v in _DIRECT_VARIANTS)

#: Each wgrad direct-sweep algorithm and the ``(kernel_family, direct_variant)``
#: an instance of it carries. A wgrad identity's ``algorithm`` already spells
#: its ``direct_variant`` (no rocKE-internal rename, unlike dgrad).
AOT_WGRAD_DIRECT_ALGORITHMS = {
    variant: (KERNEL_FAMILY_DIRECT, variant) for variant in _DIRECT_VARIANTS
}
AOT_WGRAD_DIRECT_ALGORITHMS[HELPER_VARIANT_FOLD] = (
    KERNEL_FAMILY_WGRAD_HELPER,
    HELPER_VARIANT_FOLD,
)
AOT_WGRAD_DIRECT_ALGORITHMS[HELPER_VARIANT_WGRAD_REDUCE] = (
    KERNEL_FAMILY_WGRAD_HELPER,
    HELPER_VARIANT_WGRAD_REDUCE,
)

#: The implicit-GEMM fields of a direct or helper instance hold exactly what
#: a direct identity leaves them at (mirrors dgrad's ``_DIRECT_PLACEHOLDERS``).
_DIRECT_PLACEHOLDERS = {
    "tile_m": 0,
    "tile_n": 0,
    "tile_k": 0,
    "warp_m": 0,
    "warp_n": 0,
    "warp_tile_m": 0,
    "warp_tile_n": 0,
    "warp_tile_k": 0,
    "pipeline": "direct",
    "epilogue": "direct",
    "vector_size_a": 0,
    "vector_size_b": 0,
    "vector_size_c": 0,
    "lds_k_outer": 0,
    "group_merge": 1,
    "ws_replicas": 0,
    "prefetch_addr": 0,
    "prefetch_global_regs": 0,
    "async_dma": 0,
    "unroll_k": 0,
    "lds_k_pad": 0,
    "lds_layout": "default",
    # 1 ("no split"), not -1: -1 is the implicit-GEMM "auto, not yet resolved"
    # sentinel (supports_gfx950_conv_wgrad_aot's "-1 (auto), 1, or >1" check);
    # a direct instance has no split-K concept at all, and a descriptor
    # metadata field may never ship an "unset" sentinel for a binary that
    # already decided -- the real identity's own baseline is split_k=1
    # anyway (kernel_label._BASELINE, inherited unchanged by _DIRECT_BASELINE),
    # so this also matches what to_identity() reconstructs.
    "split_k": 1,
    "two_stage": 0,
    "grouped": 0,
}
#: ``two_stage`` value of a two-stage instance whose K-slices write their
#: partials with plain stores, one scratch slab per slice (WgradConvSpec.ws_store);
#: the host launches it at a degree <= ws_replicas and folds that many slabs.
TWO_STAGE_WS_STORE = 2
#: The capability fields every direct and helper instance states. Unlike
#: dgrad, a wgrad implicit-GEMM instance bakes *none* of these (the kernel is
#: fully shape-generic); they are a direct/helper-only concept here.
_DIRECT_CAPABILITY_FIELDS = (
    "filter_h",
    "filter_w",
    "stride_h",
    "stride_w",
    "pad_h",
    "pad_w",
    "dilation_h",
    "dilation_w",
    "cpg",
    "kpg",
)
#: Per direct/helper variant, the knob names its catalog rows use and the
#: instance field each one is carried in -- here the identity. No knob is
#: renamed or spelled as a bool (the wgrad direct sweep's knobs are all
#: plain non-negative integers).
AOT_WGRAD_DIRECT_KNOBS = {
    DIRECT_VARIANT_WGRAD: {
        "ho_per_block": "ho_per_block",
        "mfma_k": "mfma_k",
        "waves_c": "waves_c",
        "waves_k": "waves_k",
        "waves_q": "waves_q",
    },
    DIRECT_VARIANT_WGRAD_TILED: {
        "prefetch": "prefetch",
        "row_unroll": "row_unroll",
        "rows_per_seg": "rows_per_seg",
        "target_blocks": "target_blocks",
        "unfold_n": "unfold_n",
        "wave_c16": "wave_c16",
        "wave_k16": "wave_k16",
        "waves_c": "waves_c",
        "waves_k": "waves_k",
        # v2 (the opt14 catalog's widened tiled sweep): ping-pong double
        # buffering, a tight ping-pong variant, Q-axis grouping, a row-tail
        # cleanup pass, group-packed loads and a single-split mode.
        "pingpong": "pingpong",
        "pp_tight": "pp_tight",
        "q_groups": "q_groups",
        "row_tail": "row_tail",
        "gpack": "gpack",
        "one_split": "one_split",
        "dw16": "dw16",
    },
    DIRECT_VARIANT_WGRAD_DW: {
        "lanes_c": "lanes_c",
        "lanes_w": "lanes_w",
        "prefetch": "prefetch",
        "rows_per_seg": "rows_per_seg",
        "target_blocks": "target_blocks",
        # v2: a per-lane channel split and XCD-pair placement.
        "lane_ch": "lane_ch",
        "xcd_pair": "xcd_pair",
    },
    DIRECT_VARIANT_WGRAD_DW_COLS: {
        "channels": "channels",
        "strip": "strip",
        "target_blocks": "target_blocks",
        "threads": "threads",
    },
    DIRECT_VARIANT_WGRAD_DW_MFMA: {
        "prefetch": "prefetch",
        "q_tiles": "q_tiles",
        "rows_per_chunk": "rows_per_chunk",
        "target_blocks": "target_blocks",
        "unfold_n": "unfold_n",
        # v2: an LDS swizzle and XCD-pair placement.
        "swz": "swz",
        "xcd_pair": "xcd_pair",
    },
    DIRECT_VARIANT_WGRAD_GATHER: {
        "prefetch": "prefetch",
        "rows_per_seg": "rows_per_seg",
        "target_blocks": "target_blocks",
        "wave_k16": "wave_k16",
        "waves_k": "waves_k",
        # v2: the grouped-gather mode (cpg == kpg in {4, 8, 16}; see
        # kernels.common.conv_direct_wgrad_gather.WgradGatherSpec.grouped).
        # Carried in its own field (not the implicit-GEMM "grouped" field
        # above) so the two concepts never collide; the catalog knob key is
        # still "grouped", matching WgradGatherSpec's field name so
        # direct_knobs()'s **knobs passthrough into make_direct_spec just
        # works.
        "grouped": "gather_grouped",
    },
    DIRECT_VARIANT_WGRAD_GROUPED_MFMA: {
        "prefetch": "prefetch",
        "rows_per_chunk": "rows_per_chunk",
        "target_blocks": "target_blocks",
        "wave_q4": "wave_q4",
        "waves_q": "waves_q",
    },
    HELPER_VARIANT_FOLD: {"taps": "taps"},
    # The reduce helper's only knob is its replica count: a binary folds
    # exactly spec.ws_replicas slabs, compiled in. It is carried in its own
    # field (not the implicit-GEMM "ws_replicas" field, which every direct or
    # helper instance must hold at its placeholder 0 -- see
    # _DIRECT_PLACEHOLDERS) so the two never collide; the catalog knob key is
    # "ws_replicas" to match what the instance conceptually is.
    HELPER_VARIANT_WGRAD_REDUCE: {"ws_replicas": "reduce_ws_replicas"},
}
#: Catalog knob *keys* (not instance field names) that ``kernel_label`` spells
#: as a JSON bool rather than an int -- :meth:`Gfx950ConvWgradAotSpec.direct_knobs`
#: must re-spell them the same way, or the reconstructed identity's knobs JSON
#: (and so its ``stable_hash()``) mismatches the catalog's.
_BOOL_DIRECT_KNOBS = {
    "xcd_pair",
    "swz",
    "grouped",
    "pingpong",
    "pp_tight",
    "row_tail",
    "gpack",
    "one_split",
    "dw16",
}
#: Catalog knob keys the direct sweep states only where they leave their
#: default: a key outside this set is one the sweep states on every row of its
#: variant, 0 included, so :meth:`Gfx950ConvWgradAotSpec.direct_knobs`
#: must restate it unconditionally too, or the reconstructed identity's knobs
#: JSON silently drops a key the catalog's label actually carries (observed
#: directly: many ``direct_wgrad_tiled``/``direct_wgrad_dw`` rows state
#: ``row_unroll=0``/``rows_per_seg=0`` explicitly rather than omitting them).
_OPTIONAL_DIRECT_KNOBS = {
    "lane_ch",
    "xcd_pair",
    "swz",
    "grouped",
    "pingpong",
    "pp_tight",
    "q_groups",
    "row_tail",
    "gpack",
    "one_split",
    "dw16",
}
#: Every knob field name across every variant, each defaulting to 0 (no wgrad
#: direct knob is a bool or has a nonzero "unset" meaning, unlike dgrad's
#: ``lds_pad``/``waves_per_eu``). A boolean-valued knob (``xcd_pair``,
#: ``swz``, ``gather_grouped``, ``pingpong``, ``pp_tight``, ``row_tail``,
#: ``gpack``, ``one_split``) is carried as 0/1 like every other field here.
_KNOB_DEFAULTS = {
    name: 0 for mapping in AOT_WGRAD_DIRECT_KNOBS.values() for name in mapping.values()
}
#: Fields appended after the implicit-GEMM ones. An implicit-GEMM instance
#: leaves each at this value; a direct or helper instance leaves the knobs
#: its variant does not use at it.
_FAMILY_DEFAULTS = {
    "kernel_family": KERNEL_FAMILY_IMPLICIT_GEMM,
    "direct_variant": DIRECT_VARIANT_NONE,
    **{name: 0 for name in _DIRECT_CAPABILITY_FIELDS},
    **_KNOB_DEFAULTS,
}


# ---------------------------------------------------------------------------
# The runtime problem
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gfx950ConvWgradProblem:
    """One backward-weight problem as hipkernel:Gfx950ConvWgradAot matches it.

    dY is ``[N, Ho, Wo, K]`` NHWK, X is ``[N, Hi, Wi, C]`` NHWC and dW is
    ``[K, Y, X, C/groups]`` KYXC (``A`` = dY, ``B`` = X, ``D`` = dW).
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
    dtype: str = "fp16"
    layout: str = "NHWC"
    #: ``ConvGroupedRequest.allow_16bit_atomic_split_k`` (the provider's
    #: ``atomic_16bit_split_k=0`` knob pin is False): the default of
    #: ``plan``/``serves``/``runtime_candidates`` when no explicit opt-out is
    #: passed, so a problem built from a request selects what the dispatcher
    #: admits for it.
    allow_16bit_atomic_split_k: bool = True

    @property
    def cpg(self) -> int:
        return self.C // self.groups

    @property
    def kpg(self) -> int:
        return self.K // self.groups

    @property
    def Ho(self) -> int:
        return (self.Hi + 2 * self.pH - self.dH * (self.Y - 1) - 1) // self.sH + 1

    @property
    def Wo(self) -> int:
        return (self.Wi + 2 * self.pW - self.dW * (self.X - 1) - 1) // self.sW + 1

    def to_problem(self) -> ConvProblem:
        """The implicit-GEMM view (``ConvProblem``). Wgrad runs it unfolded --
        no ``fold_width`` patch-embedding trick, unlike fwd/dgrad."""
        return ConvProblem(
            N=self.N,
            Hi=self.Hi,
            Wi=self.Wi,
            C=self.C,
            K=self.K,
            Y=self.Y,
            X=self.X,
            sH=self.sH,
            sW=self.sW,
            pH=self.pH,
            pW=self.pW,
            dH=self.dH,
            dW=self.dW,
            groups=self.groups,
        )

    def to_direct_problem(self) -> _direct.DirectConvProblem:
        """The direct kernels' view: one stride (``sH``); the row padding
        (``pH``) and, where it differs, the column padding (``pW``) --
        ``direct_wgrad_tiled`` is one of rocKE's own ``PER_AXIS_PAD_VARIANTS``
        on this branch, so ``pad_w`` is always passed through rather than
        collapsed to one value (every other variant still refuses a problem
        where it differs from ``PAD``, through
        ``kernels.conv.direct_variants.direct_spec_for_problem``'s own gate)."""
        return _direct.DirectConvProblem(
            N=self.N,
            H=self.Hi,
            W=self.Wi,
            groups=self.groups,
            cpg=self.cpg,
            kpg=self.kpg,
            KH=self.Y,
            KW=self.X,
            PAD=self.pH,
            pad_w=self.pW,
            stride=self.sH,
            dtype=self.dtype,
            dil_h=self.dH,
            dil_w=self.dW,
        )

    def tensor_bytes(self, dw_bytes: int = 2) -> tuple[int, int, int]:
        """``(dY, X, dW)`` sizes in bytes: dY/X are 16-bit elements over the
        whole batch (wgrad's reduction spans ``N``, so there is no per-image
        batch slice to shrink them the way dgrad's dX/dY are); ``dW`` is
        filter-shaped, independent of ``N``, in ``dw_bytes``-byte elements
        (2 for an implicit-GEMM instance's native dtype, 4 for a direct
        instance's fp32 accumulator -- see
        :func:`kernels.common.conv_abi.conv_direct_arg_names`)."""
        return (
            self.N * self.Ho * self.Wo * self.K * 2,
            self.N * self.Hi * self.Wi * self.C * 2,
            self.K * self.Y * self.X * self.cpg * dw_bytes,
        )


def _problem_error(problem: Gfx950ConvWgradProblem) -> str:
    """The graph contract's problem checks; "" when accepted."""
    if type(problem.allow_16bit_atomic_split_k) is not bool:
        return "allow_16bit_atomic_split_k must be a bool"
    if problem.layout != "NHWC":
        return (
            "NOT YET IMPLEMENTED: NCHW staging for wgrad (the packaged wgrad "
            "launch reads dense NHWC storage)"
        )
    if problem.dtype not in _DTYPES:
        return "the packaged wgrad contract supports fp16 or bf16 only"
    # The extents, the i32 descriptor arithmetic and the whole-tensor byte
    # counts: one copy the dispatcher's wgrad gate applies too. wgrad's
    # reduction (GEMM-K) spans the whole batch N, so unlike dgrad there is no
    # batch-slice escape valve: dY and X must each fit the 32-bit kernel ABI
    # as a whole. NOT YET IMPLEMENTED: a batch-split wgrad (per-slice partial
    # dW summed by a reduce) would lift that limit; none is planned here.
    errors = wgrad_abi_errors(
        N=problem.N,
        Hi=problem.Hi,
        Wi=problem.Wi,
        C=problem.C,
        K=problem.K,
        Y=problem.Y,
        X=problem.X,
        sH=problem.sH,
        sW=problem.sW,
        pH=problem.pH,
        pW=problem.pW,
        dH=problem.dH,
        dW=problem.dW,
        groups=problem.groups,
    )
    return errors[0] if errors else ""


# ---------------------------------------------------------------------------
# The instance
# ---------------------------------------------------------------------------


def aot_wgrad_direct_fields_from_knobs(variant: str, knobs: dict) -> dict:
    """The instance fields a direct or helper identity's ``knobs`` set.

    Raises ``ValueError`` for a knob the variant does not take, or a value
    that is neither an int nor a bool. An omitted knob keeps its
    :data:`_KNOB_DEFAULTS` value (0), which for every wgrad direct knob is
    also "not used". ``kernel_label.decode`` spells a flag-shaped knob
    (``pingpong=true``) as a JSON bool, not an int, so a bool is accepted here
    and stored as 0/1 like every other field -- every field on
    :class:`Gfx950ConvWgradAotSpec` is an ``int`` or ``str``, booleans
    included.
    """
    mapping = AOT_WGRAD_DIRECT_KNOBS[variant]
    unknown = sorted(set(knobs) - set(mapping))
    if unknown:
        raise ValueError(
            f"knobs {unknown} are not {variant}'s (it takes {sorted(mapping)})"
        )
    values = {}
    for key, field_name in mapping.items():
        if key not in knobs:
            continue
        value = knobs[key]
        if type(value) is not int and type(value) is not bool:
            raise ValueError(f"knob {key} must be an integer or bool, got {value!r}")
        values[field_name] = int(value)
    return values


def aot_wgrad_direct_instance_fields(identity) -> dict:
    """The direct fields of the instance packaged from a wgrad direct or
    helper identity.

    ``identity`` is read duck-typed (a ``KernelIdentity``, which this layer
    cannot import): its ``algorithm``, compiled filter, stride, padding,
    dilation, channel counts and ``knobs`` JSON. Raises ``ValueError`` for an
    algorithm without a packaged launch or knobs that are not exactly its
    variant's.
    """
    family_variant = AOT_WGRAD_DIRECT_ALGORITHMS.get(identity.algorithm)
    if family_variant is None:
        raise ValueError(
            f"direct algorithm {identity.algorithm!r} has no packaged wgrad launch "
            f"(supported: {sorted(AOT_WGRAD_DIRECT_ALGORITHMS)})"
        )
    family, variant = family_variant
    fields_ = {"kernel_family": family, "direct_variant": variant}
    if family == KERNEL_FAMILY_WGRAD_HELPER:
        # Every helper instance records every capability field as 0
        # (_direct_error's contract) -- the identity's own filter/stride/pad
        # may be nonzero (the fold helper's keeps its real filter; the reduce
        # helper's probe caps bake KH=1/stride=1, kernels.conv.direct_aot_jobs._WGRAD_REDUCE_CAPS),
        # but neither helper's *packaged* instance bakes a capability: the
        # fold's shape rides entirely on its "taps" knob, the reduce's on
        # nothing at all.
        fields_.update({name: 0 for name in _DIRECT_CAPABILITY_FIELDS})
    else:
        fields_.update(
            {name: getattr(identity, name) for name in _DIRECT_CAPABILITY_FIELDS}
        )
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    if variant == HELPER_VARIANT_WGRAD_REDUCE:
        # dtype_d is stated on the identity's knobs (wgrad_reduce_identity)
        # but carries no field of its own here -- it must equal this spec's
        # own dtype (the only dtype_d a wgrad two-stage instance folds into),
        # so it is validated, not stored; direct_knobs() re-states it from
        # spec.dtype on the way back out.
        dtype_d = knobs.pop("dtype_d", "fp32")
        if dtype_d != identity.dtype_a:
            raise ValueError(
                f"{HELPER_VARIANT_WGRAD_REDUCE} knob dtype_d={dtype_d!r} does not "
                f"match the instance's own dtype {identity.dtype_a!r}"
            )
    if variant == HELPER_VARIANT_FOLD:
        # The packaged fold writes dW at its native dtype (direct_knobs()
        # re-states it); an fp32 fold (no ``out``) is the AOT cache's binary,
        # not this engine's, so it is refused rather than renamed.
        out = knobs.pop("out", "fp32")
        if out != identity.dtype_a:
            raise ValueError(
                f"{HELPER_VARIANT_FOLD} knob out={out!r} does not match the "
                f"instance's own dtype {identity.dtype_a!r}"
            )
    fields_.update(aot_wgrad_direct_fields_from_knobs(variant, knobs))
    return fields_


@dataclass(frozen=True)
class Gfx950ConvWgradAotSpec:
    """One shape-generic backward-weight instance.

    Booleans are ints (0/1), so every field is a descriptor ``int`` or
    ``string``. The leading fields are the implicit-GEMM identity's
    (``WgradConvSpec``'s tuning, ``group_merge``, ``ws_replicas``,
    ``split_k``, ``two_stage``). The trailing ones describe a direct or
    helper instance: ``kernel_family``, ``direct_variant``, the compiled
    filter, stride, padding, dilation and channel counts and the variant's
    knobs (:data:`AOT_WGRAD_DIRECT_KNOBS`). A direct or helper instance holds
    the direct identity's placeholders in the implicit-GEMM fields (every one
    of them, since a wgrad implicit-GEMM instance bakes no capability at
    all); an implicit-GEMM instance leaves every trailing field at its KMD
    default.

    ``split_k`` defaults to ``-1`` on the dataclass, but the catalog bakes a
    concrete value (1, or > 1 recorded as 2): never the degree actually
    launched -- :func:`gfx950_conv_wgrad_aot_split_k` re-resolves the launch
    degree from the real problem, exactly as
    ``dispatch.grouped_convolution._wgrad_split_k`` does -- but it *is* read
    for one thing: ``split_k == 1`` means no atomic epilogue was built into
    this binary at all, so the resolved degree is held to 1 regardless of
    what the problem shape would otherwise call for. It otherwise exists so
    the reconstructed identity (:meth:`to_identity`) hashes back to
    ``instance_id``. ``two_stage`` is carried the same way, purely for
    identity reconstruction: a spec with it set plans a real two-step launch
    (:func:`gfx950_conv_wgrad_aot_plan`'s Stage 1 + Stage 2), not a single
    kernel. ``two_stage == 1`` is the atomic Stage 1 (scratch zero-filled,
    ``ws_replicas`` slabs folded); ``two_stage == 2`` is the ws-store Stage 1
    (:attr:`WgradConvSpec.ws_store`): K-slice ``s`` plain-stores into slab
    ``s``, the launch degree is capped at the baked slabs, and the zero fill
    is skipped when the fold reads only written slabs.

    The plan this adapter builds mirrors the C++ engine's for the
    implicit-GEMM, ws-store and plain direct instances. Label-carried plans
    (slab fold, ``cw``, ``nhw_cap``, ``kpad``, ``ndy`` and the other knobs of
    :data:`convolution_wgrad_label.LABEL_CARRIED`, packaged through
    :func:`convolution_wgrad_label.build_gfx950_conv_wgrad_aot_c2b`) are
    C++-only: the Python adapter does not mirror them (the engine's
    ``applyLabel`` plans them).

    A two-stage *implicit-GEMM* instance is the only one; the direct and
    helper families have no two-stage form at all (the catalog never bakes
    one), so ``two_stage`` is always 0 on those. ``reduce_ws_replicas`` is the
    ``implicit_gemm_wgrad_reduce`` helper's only knob (its replica count);
    every other instance leaves it at 0, distinct from the implicit-GEMM
    ``ws_replicas`` field above (which every direct/helper instance must hold
    at its own placeholder 0 -- see :data:`_DIRECT_PLACEHOLDERS`).
    """

    dtype: str
    tile_m: int
    tile_n: int
    tile_k: int
    warp_m: int
    warp_n: int
    warp_tile_m: int
    warp_tile_n: int
    warp_tile_k: int
    wave_size: int
    pipeline: str
    epilogue: str
    vector_size_a: int
    vector_size_b: int
    vector_size_c: int
    lds_k_outer: int
    grouped: int
    instance_id: str
    layout: str = "NHWC"
    async_dma: int = 0
    unroll_k: int = 0
    lds_k_pad: int = 0
    lds_layout: str = "default"
    group_merge: int = 1
    ws_replicas: int = 0
    prefetch_addr: int = 0
    prefetch_global_regs: int = 0
    split_k: int = -1
    two_stage: int = 0
    kernel_family: int = KERNEL_FAMILY_IMPLICIT_GEMM
    direct_variant: str = DIRECT_VARIANT_NONE
    filter_h: int = 0
    filter_w: int = 0
    stride_h: int = 0
    stride_w: int = 0
    pad_h: int = 0
    pad_w: int = 0
    dilation_h: int = 0
    dilation_w: int = 0
    cpg: int = 0
    kpg: int = 0
    # direct_wgrad
    ho_per_block: int = 0
    mfma_k: int = 0
    waves_c: int = 0
    waves_k: int = 0
    waves_q: int = 0
    # direct_wgrad_dw / _dw_mfma / _tiled
    lanes_c: int = 0
    lanes_w: int = 0
    prefetch: int = 0
    rows_per_seg: int = 0
    target_blocks: int = 0
    q_tiles: int = 0
    rows_per_chunk: int = 0
    unfold_n: int = 0
    row_unroll: int = 0
    wave_c16: int = 0
    wave_k16: int = 0
    # direct_wgrad_dw / _dw_mfma: a per-lane channel split, an LDS swizzle and
    # XCD-pair placement.
    lane_ch: int = 0
    swz: int = 0
    xcd_pair: int = 0
    # direct_wgrad_tiled: ping-pong double buffering, a tight ping-pong
    # variant, Q-axis grouping, a row-tail cleanup pass, group-packed loads
    # and a single-split mode.
    pingpong: int = 0
    pp_tight: int = 0
    q_groups: int = 0
    row_tail: int = 0
    gpack: int = 0
    one_split: int = 0
    # direct_wgrad_tiled: whole-store native-dtype dW (DirectWgradTiledSpec.dw16),
    # always paired with one_split -- see is_valid_wgrad_tiled_spec. A dw16=0
    # binary writes a scalar fp32 per element (atomically unless one_split),
    # 4 bytes, while the engine allocates dW at its native 2-byte width. The
    # kernel writes through FLAT global_store / global_atomic_add, which carry
    # no buffer resource and so no NumRecords range clamp (CDNA4 ISA Sec. 10.2:
    # FLAT instructions take no V#; Sec. 10.4: global addressing is a plain
    # 64-bit address; contrast the MUBUF NumRecords range check of
    # Sec. 9.1.5.1, which is what clamps the implicit-GEMM edge tiles), so it is
    # never bound to dW: its plan points it at an fp32 workspace of dW's
    # element count and casts that into dW with the reduce helper
    # (:func:`_casts_fp32_dw`, :func:`_direct_plan`).
    dw16: int = 0
    # direct_wgrad_dw_cols
    channels: int = 0
    strip: int = 0
    threads: int = 0
    # direct_wgrad_grouped_mfma
    wave_q4: int = 0
    # direct_wgrad_gather: the grouped-gather mode
    # (kernels.common.conv_direct_wgrad_gather.WgradGatherSpec.grouped).
    gather_grouped: int = 0
    # direct_wgrad_fold (helper)
    taps: int = 0
    # implicit_gemm_wgrad_reduce (helper): the Stage 2 replica count.
    reduce_ws_replicas: int = 0

    # ---- family ----

    @property
    def is_direct(self) -> bool:
        """A direct conv kernel or a helper (no implicit-GEMM tile)."""
        return self.kernel_family != KERNEL_FAMILY_IMPLICIT_GEMM

    @property
    def is_helper(self) -> bool:
        return self.kernel_family == KERNEL_FAMILY_WGRAD_HELPER

    @property
    def is_reduce_helper(self) -> bool:
        """Stage 2 of a two-stage instance. Not a
        ``kernels.conv.direct_variants`` member -- it has no filter/stride/
        pad/cpg capability axes at all, so :meth:`to_direct_spec` builds it
        directly from :class:`~kernels.common.conv_wgrad_workspace_reduce.WgradReduceSpec`,
        bypassing ``make_direct_spec``/``probe_problem``/``validate_direct_spec``."""
        return self.is_helper and self.direct_variant == HELPER_VARIANT_WGRAD_REDUCE

    @property
    def is_folded(self) -> bool:
        """A direct instance whose pipeline needs the fold helper after it."""
        return self.direct_variant in _FOLDED_VARIANTS

    @property
    def algorithm(self) -> str:
        """The rocKE ``KernelIdentity.algorithm`` this instance was packaged
        from. A wgrad direct/helper identity's algorithm already is its
        ``direct_variant``."""
        if not self.is_direct:
            return "implicit_gemm"
        return self.direct_variant

    def direct_knobs(self) -> dict:
        """The identity's knobs: the inverse of
        :func:`aot_wgrad_direct_fields_from_knobs`.

        A :data:`_BOOL_DIRECT_KNOBS` key is re-spelled as a JSON bool, not the
        plain int every field on this spec stores it as -- ``kernel_label``
        round-trips a flag-shaped knob (``pingpong=true``) through a JSON
        bool, and the knobs JSON is part of the identity
        ``stable_hash()``/``to_identity()`` hashes against, so an int here
        would silently mismatch the instance_id the catalog built.
        """
        if not self.is_direct:
            raise ValueError("an implicit-GEMM instance has no direct knobs")
        knobs = {}
        for key, field_name in AOT_WGRAD_DIRECT_KNOBS[self.direct_variant].items():
            value = getattr(self, field_name)
            optional = key in _OPTIONAL_DIRECT_KNOBS
            if not optional or value:
                knobs[key] = bool(value) if key in _BOOL_DIRECT_KNOBS else value
            # Otherwise (optional and 0/False) the instance did not state it;
            # an optional knob's 0 is "not used", so leaving it out is exact.
        if self.direct_variant == HELPER_VARIANT_WGRAD_REDUCE:
            # Stated on the identity but not a mapped field of its own -- see
            # aot_wgrad_direct_instance_fields's inverse validation.
            knobs["dtype_d"] = self.dtype
        if self.direct_variant == HELPER_VARIANT_FOLD:
            # DwWgradFoldSpec.out: the fold must cast its fp32 partial sums
            # down to dW's real (native) width, never left at the spec's own
            # "fp32" default -- dW is only ever allocated at its native dtype
            # byte count (tensorBytes(dw_bytes=2)), so an fp32 store here
            # overruns neighboring elements.
            knobs["out"] = self.dtype
        return knobs

    def kernel_symbol_prefix(self) -> str:
        if self.is_helper:
            return f"hkp_conv_wgrad_helper_aot_gfx950_{self.instance_id[:24]}"
        if self.is_direct:
            return f"hkp_conv_wgrad_dw_aot_gfx950_{self.instance_id[:24]}"
        return f"hkp_conv_wgrad_aot_gfx950_{self.instance_id[:24]}"

    # ---- the catalog's build ----

    def to_identity(self):
        """The rocKE ``KernelIdentity`` this instance was packaged from.

        Implicit GEMM: every field the packaging does not carry is at its
        KernelIdentity default, which is exactly what
        ``supports_gfx950_conv_wgrad_aot`` enforces, so this reconstructs the
        identity (its ``stable_hash()`` is the ``instance_id``). Direct and
        helper instances: the identity the catalog's instance list spells, up
        to the spelling of the knobs JSON.

        ``llvm_flavor`` is the catalog's, :data:`PACKAGED_LLVM_FLAVOR`.

        An implicit-GEMM spec with a field outside its type or flag domain (a
        string ``two_stage``, a float knob) raises ``ValueError``: its flags are
        coerced with ``bool()`` below, so it would otherwise name an enabled
        flag and a different hash instead of being refused. (A direct or helper
        spec's semantic refusals stay in :func:`supports_gfx950_conv_wgrad_aot`.)
        """
        from kernels.conv.kernel_identity import KernelIdentity

        if not self.is_direct:
            error = _implicit_field_error(self)
            if error:
                raise ValueError(f"unsupported instance: {error}")

        common = {
            "arch": _ARCH,
            "dtype_a": self.dtype,
            "dtype_b": self.dtype,
            "dtype_d": self.dtype,
            "wave_size": self.wave_size,
            "llvm_flavor": PACKAGED_LLVM_FLAVOR,
        }
        if self.is_direct:
            return KernelIdentity(
                direction="direct_wgrad_helper" if self.is_helper else "direct_wgrad",
                algorithm=self.algorithm,
                tile_m=0,
                tile_n=0,
                tile_k=0,
                warp_m=0,
                warp_n=0,
                warp_tile_m=0,
                warp_tile_n=0,
                warp_tile_k=0,
                pipeline="direct",
                epilogue="direct",
                vector_size_a=0,
                vector_size_b=0,
                vector_size_c=0,
                knobs=json.dumps(self.direct_knobs(), sort_keys=True),
                **{name: getattr(self, name) for name in _DIRECT_CAPABILITY_FIELDS},
                **common,
            )
        carried = (
            "tile_m",
            "tile_n",
            "tile_k",
            "warp_m",
            "warp_n",
            "warp_tile_m",
            "warp_tile_n",
            "warp_tile_k",
            "pipeline",
            "epilogue",
            "vector_size_a",
            "vector_size_b",
            "vector_size_c",
            "group_merge",
            "ws_replicas",
            "split_k",
            "lds_k_pad",
            "lds_layout",
        )
        flags = (
            "lds_k_outer",
            "grouped",
            "prefetch_addr",
            "prefetch_global_regs",
            "two_stage",
            "async_dma",
            "unroll_k",
        )
        return KernelIdentity(
            direction="wgrad",
            algorithm="implicit_gemm",
            **{name: getattr(self, name) for name in carried},
            **{name: bool(getattr(self, name)) for name in flags},
            # two_stage == 2: the two-stage binary with per-split plain stores.
            ws_store=self.two_stage == TWO_STAGE_WS_STORE,
            **common,
        )

    def to_instance_spec(
        self, problem: ConvProblem | None = None
    ) -> _wgrad.WgradConvSpec:
        """The rocKE builder spec, built on the real ``problem`` (an
        implicit-GEMM wgrad binary bakes no geometry, so it has no probe of
        its own the way dgrad's tilde/patch kernels do -- it is validated
        against whatever problem it is asked to run)."""
        if self.is_direct:
            raise ValueError("a direct instance has no implicit-GEMM spec")
        if problem is None:
            raise ValueError("an implicit-GEMM wgrad instance needs a real problem")
        error = _implicit_field_error(self)
        if error:
            raise ValueError(f"unsupported instance: {error}")
        return _wgrad.WgradConvSpec(
            problem=problem,
            name=self.kernel_symbol_prefix(),
            data=ConvDataSpec(
                dtype_a=self.dtype, dtype_b=self.dtype, dtype_d=self.dtype
            ),
            tile_m=self.tile_m,
            tile_n=self.tile_n,
            tile_k=self.tile_k,
            warp_m=self.warp_m,
            warp_n=self.warp_n,
            warp_tile_m=self.warp_tile_m,
            warp_tile_n=self.warp_tile_n,
            warp_tile_k=self.warp_tile_k,
            wave_size=self.wave_size,
            pipeline=self.pipeline,
            epilogue=self.epilogue,
            async_dma=bool(self.async_dma),
            unroll_k=bool(self.unroll_k),
            lds_k_pad=self.lds_k_pad or None,
            vector_size_a=self.vector_size_a or None,
            vector_size_b=self.vector_size_b or None,
            vector_size_c=self.vector_size_c or None,
            lds_k_outer=bool(self.lds_k_outer),
            group_merge=self.group_merge,
            prefetch_addr=bool(self.prefetch_addr),
            prefetch_global_regs=bool(self.prefetch_global_regs),
            split_k=self.split_k,
            two_stage=bool(self.two_stage),
            ws_replicas=_wgrad.wgrad_ws_replicas(self.ws_replicas),
            ws_store=self.two_stage == TWO_STAGE_WS_STORE,
            streamk="off",
        )

    def rocke_direct_spec(self, problem: _direct.DirectConvProblem):
        """The rocKE kernel spec of this direct or helper instance on
        ``problem``, as :func:`kernels.conv.direct_variants.make_direct_spec`
        makes it; only the name differs for a non-helper (the fold helper has
        no name field: :func:`build_gfx950_conv_wgrad_aot` renames its
        kernel)."""
        if not self.is_direct:
            raise ValueError("an implicit-GEMM instance has no direct spec")
        from kernels.conv.direct_variants import make_direct_spec

        if self.is_helper:
            return make_direct_spec(self.algorithm, problem, self.direct_knobs())
        spec = make_direct_spec(
            self.algorithm, problem, self.direct_knobs(), wave_size=self.wave_size
        )
        return replace(spec, name=self.kernel_symbol_prefix())

    def probe_problem(self) -> _direct.DirectConvProblem:
        """rocKE's own probe for this direct/helper instance's capability
        axes (``kernels.conv.direct_aot_jobs.probe_problem``), not a mirror of
        it -- the emitted IR depends on the capability axes, so a probe that
        does not match them silently builds a binary the cache then offers
        for shapes it cannot compute."""
        if not self.is_direct:
            raise ValueError("only a direct/helper instance has a capability probe")
        from kernels.conv.direct_aot_jobs import DirectCaps, probe_problem

        caps = DirectCaps(
            KH=self.filter_h,
            PAD=self.pad_h,
            stride=self.stride_h,
            cpg=self.cpg,
            kpg=self.kpg,
            dil_h=self.dilation_h,
            dil_w=self.dilation_w,
            kw=0 if self.filter_w == self.filter_h else self.filter_w,
            pad_w=-1 if self.pad_w == self.pad_h else self.pad_w,
        )
        return probe_problem(
            caps, dtype=self.dtype, variant=self.algorithm, knobs=self.direct_knobs()
        )

    def reduce_spec(self, problem: ConvProblem | None = None) -> WgradReduceSpec:
        """The rocKE ``WgradReduceSpec`` of this ``implicit_gemm_wgrad_reduce``
        instance. ``problem`` only sizes the host-side grid and the kernel
        name -- the kernel body reads ``wg_M``/``wg_N``/``groups`` as
        kernargs, so the compiled binary does not depend on it; a placeholder
        1x1x1x1 problem stands in where no real one is given (building or
        probing the instance outside a real launch)."""
        if not self.is_reduce_helper:
            raise ValueError(
                "only the implicit_gemm_wgrad_reduce helper has a reduce spec"
            )
        if self.reduce_ws_replicas <= 0:
            raise ValueError("the reduce helper's reduce_ws_replicas must be positive")
        return WgradReduceSpec(
            problem=problem or ConvProblem(N=1, Hi=1, Wi=1, C=1, K=1, Y=1, X=1),
            dtype_d=self.dtype,
            ws_replicas=self.reduce_ws_replicas,
        )

    def to_direct_spec(self):
        """The rocKE builder spec for the capability probe problem (the
        reduce helper's own ``WgradReduceSpec``, which has no probe)."""
        if self.is_reduce_helper:
            return self.reduce_spec()
        return self.rocke_direct_spec(self.probe_problem())

    def kernel_name(self) -> str:
        """The launch symbol the packaged kernel carries. Only meaningful for
        a direct/helper instance, or for an implicit-GEMM one given a real
        problem (it bakes no probe of its own)."""
        if self.is_direct:
            return self.to_direct_spec().kernel_name()
        raise ValueError(
            "an implicit-GEMM instance's kernel name depends on the real "
            "problem (to_instance_spec(problem).kernel_name())"
        )


def gfx950_conv_wgrad_aot_fold_fields(spec: Gfx950ConvWgradAotSpec) -> dict:
    """The fold-helper instance the five folded wgrad families pull in, as the
    KMD field values that identify it in the catalog (with the instance's
    dtype): ``taps`` is ``KH*KW`` for the depthwise families, ``KH*KW*cpg``
    for the dense gather and grouped-MFMA ones whose fold is per channel
    (``kernels.conv.direct_variants.direct_wgrad_fold_knobs``)."""
    if not spec.is_folded:
        raise ValueError(f"{spec.direct_variant} does not fold partial slots")
    taps = direct_wgrad_fold_knobs(
        spec.direct_variant, spec.filter_h, spec.filter_w, spec.cpg
    )["taps"]
    return {
        "dtype": spec.dtype,
        "kernel_family": KERNEL_FAMILY_WGRAD_HELPER,
        "direct_variant": HELPER_VARIANT_FOLD,
        "filter_h": 0,
        "filter_w": 0,
        "stride_h": 0,
        "stride_w": 0,
        "pad_h": 0,
        "pad_w": 0,
        "dilation_h": 0,
        "dilation_w": 0,
        "cpg": 0,
        "kpg": 0,
        "taps": taps,
    }


def gfx950_conv_wgrad_aot_reduce_fields(spec: Gfx950ConvWgradAotSpec) -> dict:
    """The ``implicit_gemm_wgrad_reduce`` helper instance a two-stage
    implicit-GEMM instance pulls in, as the KMD field values that identify it
    in the catalog (with the instance's dtype and ``ws_replicas``): the
    helper's compiled binary depends on exactly those two things, nothing
    about the problem shape (:meth:`Gfx950ConvWgradAotSpec.reduce_spec`'s
    docstring), so every two-stage instance of one ``(dtype, ws_replicas)``
    pair shares one reduce-helper instance."""
    if spec.two_stage:
        replicas = _wgrad.wgrad_ws_replicas(spec.ws_replicas)
    elif _casts_fp32_dw(spec):
        replicas = TILED_CAST_WS_REPLICAS
    else:
        raise ValueError(
            "only a two-stage implicit-GEMM instance or an fp32-dW "
            "direct_wgrad_tiled one needs the reduce helper"
        )
    return {
        "dtype": spec.dtype,
        "kernel_family": KERNEL_FAMILY_WGRAD_HELPER,
        "direct_variant": HELPER_VARIANT_WGRAD_REDUCE,
        "filter_h": 0,
        "filter_w": 0,
        "stride_h": 0,
        "stride_w": 0,
        "pad_h": 0,
        "pad_w": 0,
        "dilation_h": 0,
        "dilation_w": 0,
        "cpg": 0,
        "kpg": 0,
        "reduce_ws_replicas": replicas,
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _direct_validate(spec: Gfx950ConvWgradAotSpec, rocke_spec, arch: str):
    """rocKE's validator for ``rocke_spec`` (the fold helper has none)."""
    if spec.is_helper:
        return True, "ok"
    from kernels.conv.direct_variants import validate_direct_spec

    try:
        return validate_direct_spec(spec.algorithm, rocke_spec, arch)
    except (TypeError, ValueError, ZeroDivisionError, KeyError) as exc:
        return False, str(exc)


def _direct_error(spec: Gfx950ConvWgradAotSpec) -> str:
    """The direct and helper instance contract, before rocKE's validators."""
    for name, value in _DIRECT_PLACEHOLDERS.items():
        actual = getattr(spec, name)
        if actual != value or type(actual) is not type(value):
            return f"a direct instance must set {name} to {value!r}, got {actual!r}"
    if type(spec.wave_size) is not int or spec.wave_size != _WAVE_SIZE:
        return f"wave_size must be {_WAVE_SIZE} on {_ARCH}"
    expected = _DIRECT_VARIANTS if not spec.is_helper else _HELPER_VARIANTS
    if spec.direct_variant not in expected:
        return (
            f"direct_variant must be one of {expected} for kernel_family "
            f"{spec.kernel_family}, got {spec.direct_variant!r}"
        )
    if spec.direct_variant == DIRECT_VARIANT_WGRAD:
        # A temporary gap of this engine, not a hardware limit: plain
        # direct_wgrad adds fp32 into dW and has no cast-through-workspace plan
        # (direct_wgrad_tiled's _tiled_cast_plan) yet; the C++ parseAotInstance
        # refuses it too.
        return (
            "NOT YET IMPLEMENTED: plain direct_wgrad has no cast-through-workspace "
            "plan yet (the packaged dW is native 16-bit)"
        )
    if spec.is_helper:
        for name in _DIRECT_CAPABILITY_FIELDS:
            value = getattr(spec, name)
            # type() too: False and 0.0 equal 0 but the pack's intField
            # refuses a non-integer field.
            if type(value) is not int or value != 0:
                return f"a fold-helper instance records {name} as 0"
    else:
        for name in _DIRECT_CAPABILITY_FIELDS:
            value = getattr(spec, name)
            if type(value) is not int or not 0 <= value <= _INT32_MAX:
                return f"{name} must be a nonnegative signed 32-bit integer"
        for name in ("filter_h", "filter_w"):
            if getattr(spec, name) == 0:
                return f"{name} must be positive"
        # direct_wgrad_tiled is rocKE's own PER_AXIS_PAD_VARIANTS member on
        # this branch: its identity may carry a rectangular filter with a
        # matching per-axis padding (f1x3/p0x1, f3x1/p1x0). rocKE rebuilds
        # every other family's identity with one filter/padding for both axes
        # (kernels.conv.direct_aot_jobs.direct_job_for_identity refuses the
        # rest), so a non-square filter there names no buildable kernel.
        per_axis = spec.direct_variant == DIRECT_VARIANT_WGRAD_TILED
        if spec.filter_h != spec.filter_w and not per_axis:
            return (
                "only rocKE's PER_AXIS_PAD_VARIANTS (direct_wgrad_tiled) take a "
                "non-square filter (direct_job_for_identity)"
            )
        # The three refusals below are rocKE's direct wgrad kernels' own
        # compile-time scope (DirectCaps carries one stride, one padding outside
        # PER_AXIS_PAD_VARIANTS, and no dilation), not shortcuts of this
        # adapter.
        if spec.dilation_h != 1 or spec.dilation_w != 1:
            return (
                "the direct wgrad kernels have no dilation "
                "(dilation_h == dilation_w == 1)"
            )
        if spec.stride_h == 0 or spec.stride_w == 0:
            return "stride_h/stride_w must be positive"
        if spec.stride_h != spec.stride_w:
            return "the direct wgrad kernels compile one stride only"
        if spec.pad_h != spec.pad_w and not per_axis:
            return "the direct wgrad kernels compile one padding only"
        if spec.dw16 == 1 and spec.one_split != 1:
            # is_valid_wgrad_tiled_spec's own rule, restated because the native
            # pack parses the fields without rocKE.
            return "direct_wgrad_tiled's dw16 mode stores dW whole: needs one_split"
        # cpg == 0 (and kpg == 0) is rocKE's "runtime channel count" (DirectCaps):
        # direct_wgrad and direct_wgrad_tiled always take both as kernargs;
        # direct_wgrad_gather bakes cpg but takes kpg at runtime; every other
        # family bakes both.
        if spec.direct_variant in (DIRECT_VARIANT_WGRAD, DIRECT_VARIANT_WGRAD_TILED):
            if spec.cpg or spec.kpg:
                return (
                    f"{spec.direct_variant} takes cpg and kpg as kernargs; both "
                    f"must be 0"
                )
        elif spec.direct_variant == DIRECT_VARIANT_WGRAD_GATHER:
            if spec.cpg == 0:
                return "direct_wgrad_gather bakes cpg; it must be positive"
            if spec.kpg:
                return "direct_wgrad_gather takes kpg as a kernarg; it must be 0"
        else:
            if spec.cpg == 0 or spec.kpg == 0:
                return f"{spec.direct_variant} bakes cpg and kpg; both must be positive"
    used = set(AOT_WGRAD_DIRECT_KNOBS[spec.direct_variant].values())
    flags = {
        field
        for key, field in AOT_WGRAD_DIRECT_KNOBS[spec.direct_variant].items()
        if key in _BOOL_DIRECT_KNOBS
    }
    for name, default in _KNOB_DEFAULTS.items():
        value = getattr(spec, name)
        if type(value) is not int:
            return f"{name} must be an integer, got {value!r}"
        if name in flags and value not in (0, 1):
            return f"{name} is a flag; it must be 0 or 1, got {value!r}"
        if name not in used:
            if value != default:
                return (
                    f"the {spec.direct_variant} variant does not use {name}; it must "
                    f"be {default!r}, got {value!r}"
                )
        elif not 0 <= value <= _INT32_MAX:
            return f"{name} must be a nonnegative signed 32-bit integer"
        elif spec.is_helper and value == 0:
            # A helper's knobs (taps, reduce_ws_replicas) size its kernel; the
            # pack refuses 0, and 0 must not fall through to a default.
            return f"a {spec.direct_variant} helper needs {name} > 0"
    return ""


def _implicit_gemm_probe(spec: Gfx950ConvWgradAotSpec) -> ConvProblem:
    """A problem to validate/build an implicit-GEMM wgrad instance against,
    when none of the real ones it will actually run is at hand: rocKE's own
    ``_probe_problem("wgrad", caps)`` (the one every rocKE wgrad build uses)
    with the instance's capability axes, not a mirror of it. The binary bakes
    no geometry of its own to probe, so any valid problem builds the same
    shape-generic IR (kpack's packing step calls the builder with no problem in
    hand at all -- see :func:`build_gfx950_conv_wgrad_aot`) -- except that the
    probe's ``groups`` is NOT free: the builder decides grouped vs ungrouped IR
    from it, and a ``grouped=1`` instance built on an ungrouped probe would
    compile to a binary that reads and writes group 0's slab for every group.
    ``caps["grouped"]`` and ``caps["group_merge"]`` (depthwise-only, dividing
    the probe's groups) carry exactly those axes. The built IR of every
    catalog instance is identical to the one the former local probe gave."""
    from kernels.conv.aot_jobs import _probe_problem

    return _probe_problem(
        "wgrad", {"grouped": bool(spec.grouped), "group_merge": spec.group_merge}
    )


def _instance_id_error(spec: Gfx950ConvWgradAotSpec) -> str:
    """Why ``spec.instance_id`` is not the ``stable_hash()`` of the identity
    its fields describe, or ``""``.

    Implicit-GEMM and direct instances only. rocKE keys a helper by capability
    fields its packaged instance does not record (``_direct_error`` holds them
    at 0): the fold by the filter of the pipeline that launches it, the
    reduce by the probe capabilities ``_WGRAD_REDUCE_CAPS`` bakes, so a
    helper's identity cannot be rebuilt from its fields. The fold's ``out``
    knob, which keys its native-dtype binary apart from the AOT cache's fp32
    one, is checked instead (:func:`aot_wgrad_direct_instance_fields`)."""
    if spec.is_helper:
        return ""
    actual = spec.to_identity().stable_hash()
    if actual != spec.instance_id:
        return (
            f"instance {spec.instance_id} is not the identity its fields "
            f"describe (hash {actual})"
        )
    return ""


def _implicit_field_error(spec: Gfx950ConvWgradAotSpec) -> str | None:
    """The type and domain of an implicit-GEMM instance's integer fields, or None.

    Shared by :func:`supports_gfx950_conv_wgrad_aot` and by the spec's own
    coercion points (:meth:`Gfx950ConvWgradAotSpec.to_identity`,
    :meth:`Gfx950ConvWgradAotSpec.to_instance_spec`): those turn a flag into a
    ``bool`` and pass the rest through, so an out-of-domain value (``'0'`` for
    ``two_stage``) would otherwise become an enabled flag with a different
    identity hash.
    """
    for name in (
        "tile_m",
        "tile_n",
        "tile_k",
        "warp_m",
        "warp_n",
        "warp_tile_m",
        "warp_tile_n",
        "warp_tile_k",
    ):
        value = getattr(spec, name)
        if type(value) is not int or not 0 < value <= _INT32_MAX:
            return f"{name} must be a positive signed 32-bit integer"
    if type(spec.wave_size) is not int or spec.wave_size != _WAVE_SIZE:
        return f"wave_size must be {_WAVE_SIZE} on {_ARCH}"
    for name in (
        "lds_k_outer",
        "grouped",
        "prefetch_addr",
        "prefetch_global_regs",
        "async_dma",
        "unroll_k",
        "two_stage",
    ):
        value = getattr(spec, name)
        # two_stage 2 is the ws-store form (TWO_STAGE_WS_STORE).
        allowed = (0, 1, TWO_STAGE_WS_STORE) if name == "two_stage" else (0, 1)
        if type(value) is not int or value not in allowed:
            return f"{name} must be " + (
                "0, 1 or 2" if name == "two_stage" else "0 or 1"
            )
    # Typed before any comparison: a str raises out of ``<``, and a bool or a
    # float compares as the int the C++ parser (intField) never reads.
    for name in (
        "split_k",
        "group_merge",
        "ws_replicas",
        "lds_k_pad",
        "vector_size_a",
        "vector_size_b",
        "vector_size_c",
    ):
        value = getattr(spec, name)
        if type(value) is not int or not -1 <= value <= _INT32_MAX:
            return f"{name} must be a signed 32-bit integer, got {value!r}"
    if spec.split_k != -1 and spec.split_k < 1:
        return f"split_k must be -1 (auto), 1, or >1 (got {spec.split_k})"
    if spec.group_merge < 1:
        return f"group_merge must be >= 1 (got {spec.group_merge})"
    for name in (
        "ws_replicas",
        "lds_k_pad",
        "vector_size_a",
        "vector_size_b",
        "vector_size_c",
    ):
        if getattr(spec, name) < 0:
            return f"{name} must be nonnegative"
    return None


def supports_gfx950_conv_wgrad_aot(
    spec: Gfx950ConvWgradAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """Whether ``spec`` is a packageable instance; rocKE's validators decide
    last. A two-stage implicit-GEMM instance and the ``implicit_gemm_wgrad_reduce``
    helper (:func:`gfx950_conv_wgrad_aot_reduce_fields`) are both packageable,
    and :func:`gfx950_conv_wgrad_aot_plan` plans the former as a real two-step
    launch using the latter."""
    if arch != _ARCH:
        return False, f"this adapter requires arch={_ARCH}, got {arch!r}"
    if not isinstance(spec, Gfx950ConvWgradAotSpec):
        return False, "expected Gfx950ConvWgradAotSpec"
    if spec.dtype not in _DTYPES:
        return False, "the packaged wgrad contract supports fp16 or bf16 only"
    if spec.layout != "NHWC":
        return False, (
            "NOT YET IMPLEMENTED: NCHW staging for wgrad (the packaged wgrad "
            "launch reads dense NHWC storage)"
        )
    if (
        type(spec.instance_id) is not str
        or len(spec.instance_id) != _INSTANCE_ID_LENGTH
        or any(c not in "0123456789abcdef" for c in spec.instance_id)
    ):
        return False, "instance_id must be a KernelIdentity.stable_hash() (40 hex)"
    if (
        type(spec.kernel_family) is not int
        or spec.kernel_family not in _KERNEL_FAMILIES
    ):
        return False, (
            f"kernel_family must be one of {_KERNEL_FAMILIES} (implicit GEMM, direct, "
            f"wgrad-fold helper), got {spec.kernel_family!r}"
        )
    if spec.is_direct:
        error = _direct_error(spec)
        if error:
            return False, error
        error = _instance_id_error(spec)
        if error:
            return False, error
        try:
            return _direct_validate(spec, spec.to_direct_spec(), arch)
        except (TypeError, ValueError, ZeroDivisionError) as exc:
            return False, str(exc)
    for name, default in _FAMILY_DEFAULTS.items():
        value = getattr(spec, name)
        if value != default or type(value) is not type(default):
            return False, (
                f"an implicit-GEMM instance must leave {name} at {default!r}, "
                f"got {value!r}"
            )
    error = _implicit_field_error(spec)
    if error:
        return False, error
    if spec.async_dma:
        # A gap of this engine, not of the kernel: the C++ plan does not model
        # the asynchronous global -> LDS path (parseAotInstance refuses it),
        # and the shipped catalog has no such instance.
        return False, (
            "NOT YET IMPLEMENTED: async_dma instances are not modelled by the "
            "native wgrad plan"
        )
    if not spec.two_stage and spec.split_k > 1:
        if spec.epilogue != "cshuffle":
            # The packed 16-bit atomic is emitted by the MFMA cshuffle epilogue
            # only (conv_split_k: "the default epilogue emits no packed 16-bit
            # atomic"); the C++ parseAotInstance refuses the same.
            return False, (
                "a single-stage split-K instance needs the cshuffle epilogue "
                f"(got {spec.epilogue!r})"
            )
        if spec.vector_size_c == 0:
            # rocKE re-derives an unstated store width from
            # WgradConvSpec.default_vector_sizes; the C++ implicitAdmits does
            # not port that fallback and refuses every problem for it.
            return False, (
                "NOT YET IMPLEMENTED: a single-stage split-K instance must state "
                "vector_size_c (the native pack has no default store width)"
            )
    if spec.two_stage and spec.split_k == 1:
        return False, "two_stage=1 requires split_k != 1 (-1 auto or > 1)"
    if not spec.two_stage and spec.split_k == -1:
        # The builder bakes the packed-atomic epilogue for an unset split_k, but
        # the resolver has no degree for it (resolve_wgrad_identity_split_k).
        return False, "a single-stage instance needs split_k 1 or > 1, not -1"
    error = _instance_id_error(spec)
    if error:
        return False, error
    # A spec needs *some* concrete problem to validate an implicit-GEMM wgrad
    # instance's own WgradConvSpec.validate()/is_valid_wgrad_spec rules
    # (block size, LDS budget, MFMA atom availability, group_merge's "fits one
    # tile" gate, ...), because the binary bakes no geometry of its own to
    # probe.
    probe = _implicit_gemm_probe(spec)
    try:
        instance = spec.to_instance_spec(probe)
        instance.validate()
        ok, reason = _wgrad.is_valid_wgrad_spec(instance, arch=arch)
        if not ok:
            return False, reason
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        return False, str(exc)
    return True, "ok"


# ---------------------------------------------------------------------------
# The launch plan
# ---------------------------------------------------------------------------

#: The kernel a plan step launches: the instance itself, or a helper.
KERNEL_SELF = "self"
#: The ABI a plan step launches with.
#: ``implicit_wgrad``: the implicit-GEMM wgrad block (``dY, X, dW``, byte
#: sizes, the problem values, ``split_k``).
ABI_IMPLICIT = "implicit_wgrad"
#: ``implicit_wgrad_two_stage``: Stage 1 of a two-stage instance -- the same
#: block as :data:`ABI_IMPLICIT` plus the ``ws_ptr``/``ws_bytes`` workspace
#: pair (``kernels.common.conv_abi.conv_args_signature(..., two_stage=True)``).
#: ``dW`` is still bound positionally (the ABI always declares it) but is not
#: written; Stage 1 f32-atomic-adds into the workspace instead.
ABI_IMPLICIT_TWO_STAGE = "implicit_wgrad_two_stage"
#: ``direct_wgrad``: the direct wgrad block (``dY, X, dW`` -- fp32 ``dW``).
ABI_DIRECT_WGRAD = "direct_wgrad"
#: ``fold``: the fold helper's ``parts, channels`` scalars after ``A, D``.
ABI_FOLD = "fold"
#: ``wgrad_reduce``: Stage 2 of a two-stage instance -- the reduce helper's
#: own 7-argument signature (``ws_ptr, dw_ptr, wg_M, wg_N, ws_bytes, dw_bytes,
#: groups``; ``kernels.common.conv_wgrad_workspace_reduce.wgrad_reduce_signature``),
#: unrelated to :mod:`kernels.common.conv_args`'s A/B/D convention.
ABI_WGRAD_REDUCE = "wgrad_reduce"
#: Buffers a step binds: the three graph tensors, and the two-stage/fold
#: scratch.
BUFFER_DY = "dy"
BUFFER_X = "x"
BUFFER_DW = "dw"
BUFFER_WS = "ws"

#: The integer codes :meth:`Gfx950ConvWgradPlan.serialize` writes.
PLAN_KERNEL_CODES = {
    KERNEL_SELF: 0,
    HELPER_VARIANT_FOLD: 1,
    HELPER_VARIANT_WGRAD_REDUCE: 2,
}
PLAN_ABI_CODES = {
    ABI_IMPLICIT: 0,
    ABI_DIRECT_WGRAD: 1,
    ABI_FOLD: 2,
    ABI_IMPLICIT_TWO_STAGE: 3,
    ABI_WGRAD_REDUCE: 4,
}
PLAN_BUFFER_CODES = {None: -1, BUFFER_DY: 0, BUFFER_X: 1, BUFFER_DW: 2, BUFFER_WS: 3}


@dataclass(frozen=True)
class Gfx950ConvWgradStep:
    """One kernel launch of a plan.

    ``kernel`` is :data:`KERNEL_SELF`, :data:`HELPER_VARIANT_FOLD` or
    :data:`HELPER_VARIANT_WGRAD_REDUCE`; ``buffers`` is ``(A, B, D, ws)``,
    the three ``conv_args`` operands plus the two-stage/fold scratch -- the
    fold's ``B`` is ``None``, the reduce helper's ``B`` and ``ws`` (its own
    4th slot is unused: it binds ``ws`` through the ``A`` position, ``dw``
    through ``D``) are both ``None``, and only :data:`ABI_IMPLICIT_TWO_STAGE`
    sets the 4th slot. ``values`` are the by-value i32 arguments after the
    operands and their byte sizes, in ABI order; for implicit GEMM that is the
    problem values and, when ``split_k != 1``, ``split_k`` itself. The
    workgroup is ``(block, 1, 1)``.
    """

    kernel: str
    abi: str
    grid: tuple[int, int, int]
    block: int
    buffers: tuple[str | None, str | None, str | None, str | None]
    values: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Gfx950ConvWgradPlan:
    """Everything hipkernel:Gfx950ConvWgradAot does to run one instance on one
    problem, in order: zero dW when ``zero_dw`` and/or the workspace when
    ``zero_ws``, then launch ``steps`` in order.

    ``launched`` is the problem the kernels see -- unfolded, the graph's own
    (wgrad's reduction spans the whole batch, so there is no batch-slicing
    view the way dgrad's is). ``workspaces`` are ``(name, offset, bytes)``
    regions of the one workspace (the fold or two-stage scratch, when the
    instance needs one).
    """

    launched: Gfx950ConvWgradProblem
    steps: tuple[Gfx950ConvWgradStep, ...]
    workspaces: tuple[tuple[str, int, int], ...] = ()
    zero_dw: bool = False
    #: A two-stage instance's Stage 1 accumulates into the workspace, so it
    #: must be zeroed before every launch (stale content is added to the
    #: result) -- the caller zeroes the whole ``ws`` region, not ``dW``,
    #: which Stage 2 writes whole.
    zero_ws: bool = False
    #: A ws-store two-stage plan (``two_stage ==`` :data:`TWO_STAGE_WS_STORE`):
    #: the workspace slabs per group its Stage 1 writes whole (``split_k``);
    #: 0 otherwise. A fused NCHW tail folds exactly these. Not serialized
    #: (the C++ ``Plan::wsStoreSlabs``).
    ws_store_slabs: int = 0
    #: The resolved split-K degree (a runtime value, never baked into an
    #: instance's binary identity, so it rides on the plan/step rather than
    #: the spec -- see :func:`gfx950_conv_wgrad_aot_split_k`). 1 everywhere a
    #: launch does not split.
    split_k: int = 1

    @property
    def workspace_bytes(self) -> int:
        return max((offset + size for _, offset, size in self.workspaces), default=0)

    def buffer_bytes(self, name: str, dw_bytes: int = 2) -> int:
        """The byte size of buffer ``name``."""
        tensors = dict(
            zip(
                (BUFFER_DY, BUFFER_X, BUFFER_DW),
                self.launched.tensor_bytes(dw_bytes=dw_bytes),
            )
        )
        if name in tensors:
            return tensors[name]
        for region, _, size in self.workspaces:
            if region == name:
                return size
        raise KeyError(f"the plan has no buffer {name!r}")

    def serialize(self) -> list[int]:
        """The plan as one integer sequence, the native pack's format."""
        out = [
            int(self.zero_dw),
            int(self.zero_ws),
            self.split_k,
            self.workspace_bytes,
            len(self.workspaces),
        ]
        for name, offset, size in self.workspaces:
            out += [PLAN_BUFFER_CODES[name], offset, size]
        out.append(len(self.steps))
        for step in self.steps:
            out += [PLAN_KERNEL_CODES[step.kernel], PLAN_ABI_CODES[step.abi]]
            out += list(step.grid) + [step.block]
            out += [PLAN_BUFFER_CODES[b] for b in step.buffers]
            out.append(len(step.values))
            out += [value for _, value in step.values]
        return out

    def digest(self) -> int:
        """FNV-1a 64 over :meth:`serialize`, each value as 8 little-endian bytes."""
        return fnv1a64(self.serialize())


def gfx950_conv_wgrad_aot_step_signature(abi: str, dtype: str) -> list[dict]:
    """The launch signature of a step of ABI ``abi`` (``kernels.common.conv_abi``)."""
    if abi == ABI_IMPLICIT:
        return conv_args_signature(dtype, direction="wgrad")
    if abi == ABI_DIRECT_WGRAD:
        return conv_direct_args_signature(dtype, direction="wgrad")
    if abi == ABI_FOLD:
        from kernels.common.conv_direct_dw_wgrad import (
            DwWgradFoldSpec,
            dw_wgrad_fold_signature,
        )

        return dw_wgrad_fold_signature(DwWgradFoldSpec(taps=1))
    if abi == ABI_IMPLICIT_TWO_STAGE:
        return conv_args_signature(dtype, direction="wgrad", two_stage=True)
    if abi == ABI_WGRAD_REDUCE:
        return wgrad_reduce_signature(
            WgradReduceSpec(
                problem=ConvProblem(N=1, Hi=1, Wi=1, C=1, K=1, Y=1, X=1), dtype_d=dtype
            )
        )
    raise ValueError(f"unknown step ABI {abi!r}")


def gfx950_conv_wgrad_aot_split_k(
    spec: Gfx950ConvWgradAotSpec, problem: Gfx950ConvWgradProblem
) -> int:
    """The split-K degree an implicit-GEMM wgrad instance runs ``problem`` at.

    Delegates to :func:`kernels.common.conv_split_k.resolve_wgrad_identity_split_k`
    -- the one function every AOT-cache reader resolves a cached wgrad
    instance's launch degree through (``dispatch.grouped_convolution._wgrad_split_k``,
    ``benchmarks.common.benchmark_implicit_gemm_conv._extras_and_grid``, and this
    adapter, whose plan is this engine's golden-vector reference), so the
    packaging adapter, the dispatcher and the shipped C++ engine never
    disagree on the degree a cached instance launches at. ``spec.split_k``
    itself is only a 1-or-2 split-capable flag (see :class:`Gfx950ConvWgradAotSpec`'s
    docstring), never the real degree -- that is resolved here from
    ``problem``'s actual shape through the cost model.
    """
    from kernels.common.conv_split_k import resolve_wgrad_identity_split_k

    return resolve_wgrad_identity_split_k(spec.to_identity(), problem.to_problem())


def _implicit_plan(
    spec: Gfx950ConvWgradAotSpec,
    problem: Gfx950ConvWgradProblem,
    *,
    allow_16bit_atomic_split_k: bool = True,
) -> tuple[Gfx950ConvWgradPlan | None, str]:
    """rocKE's offer for an implicit-GEMM wgrad binary
    (``identity_supports_problem``) plus the launch bounds the 32-bit launch
    needs, mirroring ``dispatch.grouped_convolution._grid``'s wgrad branch. A
    two-stage instance plans a real Stage 1 + Stage 2 launch
    (:func:`_implicit_two_stage_plan`)."""
    from kernels.common.conv_split_k import wgrad_uses_packed_16bit_atomic
    from kernels.conv.kernel_identity import identity_supports_problem

    identity = spec.to_identity()
    if not allow_16bit_atomic_split_k and wgrad_uses_packed_16bit_atomic(identity):
        return None, "16-bit atomic split-K disabled"
    p = problem.to_problem()
    ok, why = identity_supports_problem(identity, p, llvm_flavor=identity.llvm_flavor)
    if not ok:
        return None, why
    threads = spec.warp_m * spec.warp_n * spec.wave_size
    split_k = gfx950_conv_wgrad_aot_split_k(spec, problem)
    args = ConvArgs.from_problem(
        p, direction="wgrad", tile_m=spec.tile_m, tile_n=spec.tile_n, tile_k=spec.tile_k
    )
    # Mirrors dispatch._grid's wgrad branch exactly: gx/gy come from the
    # unmerged problem (ConvArgs.grid()'s own z does not know about
    # group_merge, so z is recomputed here instead).
    gx, gy, _ = args.grid()
    grid = _wgrad.wgrad_launch_grid(gx, gy, problem.groups, spec.group_merge, split_k)
    why = _grid_reason(grid, threads, _INT32_MAX)
    if why:
        return None, f"wgrad tile grid: {why}"
    if spec.two_stage:
        return _implicit_two_stage_plan(spec, problem, p, args, grid, threads, split_k)
    values = _launch_values(args, problem.tensor_bytes(dw_bytes=2), split_k=split_k)
    if not _fits_i32(v for _, v in values):
        return None, "a launch value leaves the signed 32-bit kernel ABI"
    step = Gfx950ConvWgradStep(
        KERNEL_SELF,
        ABI_IMPLICIT,
        grid,
        threads,
        (BUFFER_DY, BUFFER_X, BUFFER_DW, None),
        values,
    )
    return (
        Gfx950ConvWgradPlan(
            launched=problem,
            steps=(step,),
            # A binary built with the atomic epilogue (catalog split_k > 1)
            # accumulates into dW even when the resolver launches it at 1.
            zero_dw=split_k > 1 or spec.split_k > 1,
            split_k=split_k,
        ),
        "ok",
    )


def _two_stage_launch_values(
    conv_args, bytes_: tuple[int, int, int], *, ws_bytes: int, split_k: int
) -> tuple:
    """Like :func:`_launch_values`, but for :data:`ABI_IMPLICIT_TWO_STAGE`:
    ``ws_ptr`` is excluded (it is bound through the step's 4th buffer slot,
    not a plain scalar value) and ``ws_bytes`` is kept."""
    return _launch_values(
        conv_args,
        bytes_,
        omit=("ws_ptr",),
        two_stage=True,
        split_k=split_k,
        ws_ptr=0,
        ws_bytes=ws_bytes,
    )


def _reduce_step(
    spec: Gfx950ConvWgradAotSpec,
    p: ConvProblem,
    ws_replicas: int,
    ws_bytes: int,
    dw_bytes: int,
    stage: str,
) -> tuple[Gfx950ConvWgradStep | None, str]:
    """The ``implicit_gemm_wgrad_reduce`` step folding ``ws_replicas`` fp32
    copies of dW (``groups`` slabs of ``wg_M x wg_N``) into ``dW``: Stage 2 of
    a two-stage instance and the cast of an fp32-dW tiled one alike (the C++
    ``reduceStep``). ``stage`` names it in a refusal."""
    reduce_spec = WgradReduceSpec(
        problem=p, dtype_d=spec.dtype, groups=p.groups, ws_replicas=ws_replicas
    )
    reduce_grid = wgrad_reduce_grid(reduce_spec)
    why = wgrad_reduce_grid_reason(reduce_spec)
    if why:
        return None, f"wgrad reduce grid: {why}"
    values = (
        ("wg_M", reduce_spec.wg_M),
        ("wg_N", reduce_spec.wg_N),
        ("ws_bytes", ws_bytes),
        ("dw_bytes", dw_bytes),
        ("groups", p.groups),
    )
    if not _fits_i32(v for _, v in values):
        return None, f"a {stage} launch value leaves the signed 32-bit kernel ABI"
    step = Gfx950ConvWgradStep(
        HELPER_VARIANT_WGRAD_REDUCE,
        ABI_WGRAD_REDUCE,
        reduce_grid,
        reduce_spec.block_size,
        (BUFFER_WS, None, BUFFER_DW, None),
        values,
    )
    return step, "ok"


def _implicit_two_stage_plan(
    spec: Gfx950ConvWgradAotSpec,
    problem: Gfx950ConvWgradProblem,
    p: ConvProblem,
    args: ConvArgs,
    grid: tuple[int, int, int],
    threads: int,
    split_k: int,
) -> tuple[Gfx950ConvWgradPlan | None, str]:
    """Stage 1 (this instance, atomic-adding f32 partials into a scratch
    workspace) + Stage 2 (``implicit_gemm_wgrad_reduce``, folding the
    workspace's replicas and casting into ``dW``). Mirrors
    :func:`kernels.common.conv_implicit_gemm_wgrad_two_stage.build_implicit_gemm_conv_wgrad_two_stage`'s
    pipeline shape."""
    if split_k <= 1:
        return None, "two-stage wgrad needs split_k > 1 after resolution"
    ws_replicas = _wgrad.wgrad_ws_replicas(spec.ws_replicas)
    ws_store = spec.two_stage == TWO_STAGE_WS_STORE
    if ws_store and split_k > ws_replicas:
        # The resolver clamps a ws-store degree to its slabs
        # (wgrad_ws_store_split_k); two slices on one slab would race.
        return None, "a ws-store launch needs split_k <= ws_replicas"
    ws_bytes = wgrad_workspace_nbytes(p, ws_replicas)
    s1_values = _two_stage_launch_values(
        args, problem.tensor_bytes(dw_bytes=2), ws_bytes=ws_bytes, split_k=split_k
    )
    if not _fits_i32(v for _, v in s1_values):
        return None, "a Stage 1 launch value leaves the signed 32-bit kernel ABI"
    s1_step = Gfx950ConvWgradStep(
        KERNEL_SELF,
        ABI_IMPLICIT_TWO_STAGE,
        grid,
        threads,
        (BUFFER_DY, BUFFER_X, BUFFER_DW, BUFFER_WS),
        s1_values,
    )
    dw_bytes = problem.tensor_bytes(dw_bytes=2)[2]
    s2_step, why = _reduce_step(spec, p, ws_replicas, ws_bytes, dw_bytes, "Stage 2")
    if s2_step is None:
        return None, why
    return (
        Gfx950ConvWgradPlan(
            launched=problem,
            steps=(s1_step, s2_step),
            workspaces=((BUFFER_WS, 0, ws_bytes),),
            zero_dw=False,
            # A ws-store launch at exactly its R slabs writes every slab whole
            # and Stage 2 folds exactly those: no zero fill. Fewer slices
            # leave slabs Stage 2 would read stale (C++ implicitTwoStagePlan).
            zero_ws=not (ws_store and split_k == ws_replicas),
            ws_store_slabs=split_k if ws_store else 0,
            split_k=split_k,
        ),
        "ok",
    )


def _stores_native_dw(spec: Gfx950ConvWgradAotSpec) -> bool:
    """Whether the direct kernel of ``spec`` stores dW itself at its native
    width: direct_wgrad_tiled in its dw16 (whole-store) mode."""
    return spec.direct_variant == DIRECT_VARIANT_WGRAD_TILED and spec.dw16 == 1


def casts_fp32_dw(direct_variant: str, dw16) -> bool:
    """Whether a direct instance of ``direct_variant`` and ``dw16`` knob is a
    direct_wgrad_tiled instance writing fp32 dW (any mode but dw16), which
    its plan points at a zeroed fp32 workspace and casts into dW with the
    reduce helper at :data:`TILED_CAST_WS_REPLICAS`. The one statement of the
    rule: the adapter's plans and the provider's instance enumerator
    (``enumerate_conv_wgrad_aot_instances.py``) both ask it."""
    return direct_variant == DIRECT_VARIANT_WGRAD_TILED and not dw16


def _casts_fp32_dw(spec: Gfx950ConvWgradAotSpec) -> bool:
    """:func:`casts_fp32_dw` of ``spec``."""
    return casts_fp32_dw(spec.direct_variant, spec.dw16)


def _direct_plan(
    spec: Gfx950ConvWgradAotSpec, problem: Gfx950ConvWgradProblem
) -> tuple[Gfx950ConvWgradPlan | None, str]:
    """rocKE's offer for a wgrad direct instance (``identity_supports_problem``,
    then ``direct_spec_for_problem``'s per-shape re-validation), its steps and
    scratch, plus the launch bounds rocKE does not check."""
    from kernels.conv.direct_variants import direct_spec_for_problem
    from kernels.conv.kernel_identity import identity_supports_problem

    if problem.sH != problem.sW:
        return None, "the direct kernels compile one stride only"
    if problem.pH != problem.pW and spec.direct_variant != DIRECT_VARIANT_WGRAD_TILED:
        return None, "the direct kernels compile one padding only"
    direct = problem.to_direct_problem()
    identity = spec.to_identity()
    ok, why = identity_supports_problem(
        identity, direct, llvm_flavor=identity.llvm_flavor
    )
    if not ok:
        return None, why
    knobs = spec.direct_knobs()
    rocke_spec, why = direct_spec_for_problem(
        spec.algorithm, direct, knobs, _ARCH, spec.wave_size
    )
    if rocke_spec is None:
        return None, why
    # Only a dw16 direct_wgrad_tiled kernel writes dW itself among the
    # unfolded direct kernels, whole and at its native 2-byte width. Every
    # other unfolded one writes fp32 (4 bytes) per element through FLAT
    # global stores/atomics, which carry no buffer resource and no range
    # clamp, so it never runs against the native-width dW the engine
    # allocates: direct_wgrad_tiled writes an fp32 workspace instead (cast
    # below), and direct_wgrad is refused (see Gfx950ConvWgradAotSpec.dw16).
    if not spec.is_folded and not _stores_native_dw(spec) and not _casts_fp32_dw(spec):
        # Unreachable for a supported spec (_direct_error refuses plain
        # direct_wgrad, the only such family); kept so no kernel that adds
        # fp32 is ever bound to the native-width dW.
        return None, (
            f"NOT YET IMPLEMENTED: {spec.direct_variant} adds fp32 into dW and "
            "has no cast-through-workspace plan yet"
        )
    tensors = problem.tensor_bytes(dw_bytes=2)
    if max(tensors) > _INT32_MAX:
        return None, "a tensor exceeds the direct kernels' 2^31-byte operand addressing"
    grid, block = _direct_geometry(rocke_spec)
    why = _grid_reason(grid, block[0], _INT32_MAX)
    if why:
        return None, why
    args = ConvArgs.from_problem(direct, direction="wgrad")

    if _casts_fp32_dw(spec):
        return _tiled_cast_plan(spec, problem, grid, block[0], args, tensors)
    if not spec.is_folded:
        step = Gfx950ConvWgradStep(
            KERNEL_SELF,
            ABI_DIRECT_WGRAD,
            grid,
            block[0],
            (BUFFER_DY, BUFFER_X, BUFFER_DW, None),
            _launch_values(args, tensors),
        )
        # dw16 stores dW whole (a plain store, not an atomic add -- see
        # DirectWgradTiledSpec.dw16/one_split), so it needs no pre-zeroing,
        # exactly like the folded families' own fold step below.
        return (
            Gfx950ConvWgradPlan(launched=problem, steps=(step,), zero_dw=False),
            "ok",
        )

    # The five folded families: the compute pass stores one partial slot per
    # partition into the scratch ``ws``; the fold sums them into dW (written
    # whole, no zeroing).
    from kernels.common.conv_direct_dw_wgrad import DW_WGRAD_FOLD_ARGS, DwWgradFoldSpec
    from kernels.conv.direct_variants import direct_wgrad_fold_knobs

    workspace_bytes = rocke_spec.workspace_bytes()
    if workspace_bytes > _INT32_MAX:
        # The C++ directPlan refuses it too: ws_bytes is an i32 kernarg.
        return None, "the fold workspace exceeds the signed 32-bit ws_bytes kernarg"
    conv_step = Gfx950ConvWgradStep(
        KERNEL_SELF,
        ABI_DIRECT_WGRAD,
        grid,
        block[0],
        (BUFFER_DY, BUFFER_X, BUFFER_WS, None),
        _launch_values(args, (tensors[0], tensors[1], workspace_bytes)),
    )
    fold_knobs = direct_wgrad_fold_knobs(
        spec.algorithm, direct.KH, direct.KW, direct.cpg
    )
    taps = fold_knobs["taps"]
    channels = (
        rocke_spec.fold_channels()
        if hasattr(rocke_spec, "fold_channels")
        else direct.groups
    )
    n_partitions = rocke_spec.n_partitions()
    fold_spec = DwWgradFoldSpec(taps=taps, out=spec.dtype)
    fold_grid, fold_block = fold_spec.launch_geometry(channels)
    why = _grid_reason(fold_grid, fold_block[0], _INT32_MAX)
    if why:
        return None, f"fold: {why}"
    fold_step = Gfx950ConvWgradStep(
        HELPER_VARIANT_FOLD,
        ABI_FOLD,
        fold_grid,
        fold_block[0],
        (BUFFER_WS, None, BUFFER_DW, None),
        tuple(zip(DW_WGRAD_FOLD_ARGS, (n_partitions, channels))),
    )
    return (
        Gfx950ConvWgradPlan(
            launched=problem,
            steps=(conv_step, fold_step),
            workspaces=((BUFFER_WS, 0, workspace_bytes),),
            zero_dw=False,
        ),
        "ok",
    )


def _tiled_cast_plan(
    spec: Gfx950ConvWgradAotSpec,
    problem: Gfx950ConvWgradProblem,
    grid: tuple[int, int, int],
    block: int,
    args: ConvArgs,
    tensors: tuple[int, int, int],
) -> tuple[Gfx950ConvWgradPlan | None, str]:
    """An fp32-dW direct_wgrad_tiled instance: the compute pass adds (or, with
    one_split, stores) fp32 into a zeroed workspace of dW's element count, laid
    out as dW (KYXC: ``groups`` slabs of ``wg_M x wg_N``); the reduce helper
    at :data:`TILED_CAST_WS_REPLICAS` casts it into dW, which it writes whole."""
    p = problem.to_problem()
    ws_bytes = wgrad_workspace_nbytes(p, TILED_CAST_WS_REPLICAS)
    if ws_bytes > _INT32_MAX:
        return None, "the fp32 dW workspace exceeds the 2^31-byte operand addressing"
    conv_step = Gfx950ConvWgradStep(
        KERNEL_SELF,
        ABI_DIRECT_WGRAD,
        grid,
        block,
        (BUFFER_DY, BUFFER_X, BUFFER_WS, None),
        _launch_values(args, (tensors[0], tensors[1], ws_bytes)),
    )
    cast_step, why = _reduce_step(
        spec, p, TILED_CAST_WS_REPLICAS, ws_bytes, tensors[2], "cast"
    )
    if cast_step is None:
        return None, why
    return (
        Gfx950ConvWgradPlan(
            launched=problem,
            steps=(conv_step, cast_step),
            workspaces=((BUFFER_WS, 0, ws_bytes),),
            zero_dw=False,
            zero_ws=True,
        ),
        "ok",
    )


def _patch_view(problem: Gfx950ConvWgradProblem) -> Gfx950ConvWgradProblem | None:
    """The patch view of a non-overlapping patch problem (filter == stride, no
    padding, no dilation, ungrouped, Hi == Ho * Y, Wi == Wo * X): the same bytes
    read as a stride-1 problem with one dY row per image -- ``N * Ho`` images of
    ``Y`` rows and ``Wo`` columns, ``X * C`` channels per pixel, a ``Y x 1``
    filter (dW ``[K, Y, X, C]`` is ``[K, Y, 1, X * C]``). Its channel run is
    ``X * C`` wide, so an implicit-GEMM instance whose B vector does not divide
    C (C = 3 patch embeddings) can serve it. ``None`` when it does not apply."""
    p = problem
    if (
        p.groups != 1
        or p.X < 2
        or (p.sH, p.sW) != (p.Y, p.X)
        or (p.pH, p.pW) != (0, 0)
        or (p.dH, p.dW) != (1, 1)
        or p.Hi % p.Y
        or p.Wi % p.X
    ):
        return None
    return replace(
        p, N=p.N * (p.Hi // p.Y), Hi=p.Y, Wi=p.Wi // p.X, C=p.X * p.C, X=1, sH=1, sW=1
    )


def gfx950_conv_wgrad_aot_plan(
    spec: Gfx950ConvWgradAotSpec,
    problem: Gfx950ConvWgradProblem,
    *,
    allow_16bit_atomic_split_k: bool | None = None,
) -> tuple[Gfx950ConvWgradPlan | None, str]:
    """The launch of instance ``spec`` on ``problem``, or ``(None, why)`` when
    the instance does not compute it.

    The served predicate is rocKE's own offer, as its dispatcher and sweeps
    make it: implicit GEMM through ``identity_supports_problem`` on the
    problem (unfolded -- wgrad has no patch/tilde form), the direct pipelines
    through ``identity_supports_problem`` and ``direct_spec_for_problem``. On
    top come the launch bounds of the 32-bit dispatch. A two-stage instance
    plans a real Stage 1 + Stage 2 launch (:func:`_implicit_two_stage_plan`);
    every other instance that ``supports_gfx950_conv_wgrad_aot`` accepts
    either plans here or is refused with a reason naming rocKE's own rule.

    ``allow_16bit_atomic_split_k=False`` refuses the single-stage split-K
    instances (packed 16-bit atomic into dW), as the provider does under its
    ``atomic_16bit_split_k=0`` knob pin; the two-stage ones still split.
    ``None`` (the default) takes the problem's own setting, which
    :func:`gfx950_conv_wgrad_aot_problem_for_request` copies from the request.
    """
    error = _problem_error(problem)
    if error:
        return None, error
    if problem.dtype != spec.dtype:
        return None, f"dtype {problem.dtype} != instance dtype {spec.dtype}"
    # The instance's own contract first (field types and 0/1 flag domains
    # included): a spec the packaging refuses, e.g. two_stage="0", which every
    # truthiness test below would read as two-stage, gets no plan.
    ok, why = supports_gfx950_conv_wgrad_aot(spec)
    if not ok:
        return None, f"unsupported instance: {why}"
    if spec.is_helper:
        return None, "a helper instance is launched only by its pipeline"
    if allow_16bit_atomic_split_k is None:
        allow_16bit_atomic_split_k = problem.allow_16bit_atomic_split_k
    if type(allow_16bit_atomic_split_k) is not bool:
        # As the problem and the request check theirs: a truthy non-bool such
        # as "false" must not re-enable the packed 16-bit atomic.
        raise ValueError(
            "allow_16bit_atomic_split_k must be a bool, got "
            f"{allow_16bit_atomic_split_k!r}"
        )
    try:
        if spec.is_direct:
            return _direct_plan(spec, problem)
        if (
            spec.two_stage == TWO_STAGE_WS_STORE
            and spec.dtype == "bf16"
            and problem.sH == 1
            and problem.sW == 1
        ):
            # The bf16 ws-store twins are the stride-2 dense wgrad cells: on a
            # unit-stride problem they only add candidates the tuner can
            # mis-pick (the C++ instancePlan refuses them the same way).
            return None, "bf16 ws-store instances serve strided problems only"
        plan, why = _implicit_plan(
            spec, problem, allow_16bit_atomic_split_k=allow_16bit_atomic_split_k
        )
        # Two-stage instances only (not the ws-store twins): the single-stage
        # cells sample warm far below their cold time on the view.
        two_stage = spec.two_stage == 1
        view = None if plan is not None or not two_stage else _patch_view(problem)
        if view is not None and not _problem_error(view):
            # An instance the graph's problem refuses runs the patch view (the
            # same bytes); every plan the graph's problem admits stays as it was.
            view_plan, _ = _implicit_plan(
                spec, view, allow_16bit_atomic_split_k=allow_16bit_atomic_split_k
            )
            if view_plan is not None:
                return view_plan, "ok"
        return plan, why
    except ValueError as exc:
        # rocKE's refusal type (the split-K resolver, a spec constructor):
        # anything else is a bug and propagates.
        return None, f"{type(exc).__name__}: {exc}"


def gfx950_conv_wgrad_aot_serves(
    spec: Gfx950ConvWgradAotSpec,
    problem: Gfx950ConvWgradProblem,
    *,
    allow_16bit_atomic_split_k: bool | None = None,
) -> tuple[bool, str]:
    """Whether instance ``spec`` computes ``problem`` (a plan exists); the
    opt-out is :func:`gfx950_conv_wgrad_aot_plan`'s."""
    plan, why = gfx950_conv_wgrad_aot_plan(
        spec, problem, allow_16bit_atomic_split_k=allow_16bit_atomic_split_k
    )
    return plan is not None, why


def gfx950_conv_wgrad_aot_runtime_candidates(
    problem: Gfx950ConvWgradProblem,
    specs: Sequence[Gfx950ConvWgradAotSpec],
    *,
    allow_16bit_atomic_split_k: bool | None = None,
) -> list[Gfx950ConvWgradAotSpec]:
    """The instances of ``specs`` hipkernel:Gfx950ConvWgradAot offers for
    ``problem``: every serving one, in the order of ``specs``; the opt-out is
    :func:`gfx950_conv_wgrad_aot_plan`'s."""
    return [
        spec
        for spec in specs
        if gfx950_conv_wgrad_aot_serves(
            spec, problem, allow_16bit_atomic_split_k=allow_16bit_atomic_split_k
        )[0]
    ]


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def _require_packaged_flavor() -> None:
    """Refuse to package under an LLVM older than the catalog's -- see
    :func:`builders.common._conv_aot_common.require_packaged_flavor`."""
    _require_flavor("hipkernel:Gfx950ConvWgradAot", PACKAGED_LLVM_FLAVOR)


def build_gfx950_conv_wgrad_aot(
    spec: Gfx950ConvWgradAotSpec,
    *,
    arch: str = _ARCH,
) -> KernelDef:
    """The typed ``(spec, *, arch)`` entry point hkp_pack calls for an
    instance.

    No ``problem`` parameter: a UKD/kpack packing call cannot supply one (any
    keyword-only parameter it does not know would be silently frozen at its
    default), and an implicit-GEMM wgrad binary bakes no geometry of its own
    to build against anyway -- :func:`_implicit_gemm_probe` derives a valid
    stand-in problem internally, which builds the identical shape-generic IR
    any other valid problem would.

    Dispatches on the family: implicit GEMM through
    ``build_implicit_gemm_conv_wgrad``, the direct and helper kernels through
    ``kernels.conv.direct_variants.select_direct_kernel_builder`` -- rocKE's
    own dispatch over its algorithms, rather than a per-variant mirror here.
    """
    ok, reason = supports_gfx950_conv_wgrad_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid packaged AOT wgrad instance: {reason}")
    _require_packaged_flavor()
    if spec.is_reduce_helper:
        from kernels.common.conv_wgrad_workspace_reduce import (
            build_conv_wgrad_workspace_reduce,
        )

        kernel = build_conv_wgrad_workspace_reduce(spec.reduce_spec(), arch=arch)
        return replace(kernel, name=spec.kernel_symbol_prefix())
    if spec.is_direct:
        from kernels.conv.direct_variants import select_direct_kernel_builder

        kernel = select_direct_kernel_builder(
            spec.algorithm, spec.to_direct_spec(), arch
        )
        if spec.is_helper:
            kernel = replace(kernel, name=spec.kernel_symbol_prefix())
        return kernel
    if spec.to_identity().stable_hash() != spec.instance_id:
        raise ValueError(
            f"instance {spec.instance_id} is not the identity its fields describe "
            f"(hash {spec.to_identity().stable_hash()}): the catalog and this adapter "
            f"disagree on a field"
        )
    return _wgrad.build_implicit_gemm_conv_wgrad(
        spec.to_instance_spec(_implicit_gemm_probe(spec)), arch=arch
    )


# ---------------------------------------------------------------------------
# Profile hooks
# ---------------------------------------------------------------------------


def gfx950_conv_wgrad_aot_problem_for_request(
    request: ConvGroupedRequest,
) -> Gfx950ConvWgradProblem:
    """The problem hipkernel:Gfx950ConvWgradAot would match for ``request``.

    Instances are chosen per problem by capability, so there is no single spec
    to resolve; this is the graph side of that match (the profile's
    ``dispatch``). Raises ``ValueError`` outside the graph contract.
    """
    if not isinstance(request, ConvGroupedRequest):
        raise TypeError("expected ConvGroupedRequest")
    if request.arch != _ARCH:
        raise ValueError(f"this adapter requires arch={_ARCH}")
    if request.direction != "wgrad":
        raise ValueError("this engine serves backward-weight convolution only")
    if any(
        value is not None
        for value in (
            request.Di,
            request.Z,
            request.stride_d,
            request.pad_d,
            request.dilation_d,
        )
    ):
        raise ValueError("the packaged wgrad contract supports 2D convolution only")
    problem = Gfx950ConvWgradProblem(
        N=request.N,
        Hi=request.Hi,
        Wi=request.Wi,
        C=request.C,
        K=request.K,
        Y=request.Y,
        X=request.X,
        sH=request.stride_h,
        sW=request.stride_w,
        pH=request.pad_h,
        pW=request.pad_w,
        dH=request.dilation_h,
        dW=request.dilation_w,
        groups=request.G,
        dtype=request.dtype.lower(),
        layout=request.layout.upper(),
        allow_16bit_atomic_split_k=request.allow_16bit_atomic_split_k,
    )
    error = _problem_error(problem)
    if error:
        raise ValueError(error)
    return problem


def supports_gfx950_conv_wgrad_aot_problem(
    problem: Gfx950ConvWgradProblem, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """The graph contract of hipkernel:Gfx950ConvWgradAot (the profile's predicate)."""
    if arch != _ARCH:
        return False, f"this adapter requires arch={_ARCH}, got {arch!r}"
    if not isinstance(problem, Gfx950ConvWgradProblem):
        return False, "expected Gfx950ConvWgradProblem"
    error = _problem_error(problem)
    return (False, error) if error else (True, "ok")
