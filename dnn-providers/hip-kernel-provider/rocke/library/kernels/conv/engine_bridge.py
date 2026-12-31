# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Python <-> C++ bridge for the convolution families.

Each conv family is built twice: by its Python builder in ``kernels/`` and by
its C++ mirror in ``library/cpp``, bound into the ``rocke_library_engine``
extension. This module turns a Python spec into the flat dict that extension's
``<family>_lower_llvm`` / ``<family>_serialize_ir`` entry points take, and
drives both engines through :func:`rocke.core.lower_family`: the same
``python`` / ``cpp`` / ``both`` selection and differential diff as the engine's
own families.

The dict keys are the contract with ``library/cpp/bindings/
rocke_library_engine_conv.cpp`` (and ``..._img2col.cpp``); a new spec field is
added on both sides in the same change.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from rocke.core import (
    GemmLowerResult,
    import_engine,
    lower_family,
    lower_kernel_python_ll_ir,
    name_of,
)
from rocke.core.codegen_policy import scheduler_strategy_reason

#: The extension that binds the conv families' C++ mirrors.
ENGINE_MODULE = "rocke_library_engine"


def _reject_unknown_sched(spec: Any, arch: str) -> None:
    """Refuse a ``spec.sched`` outside :class:`SchedulerStrategy` before either
    engine runs, with the ValueError the Python builder raises for it.

    Called by every ``lower_*`` whose spec carries ``sched``, so
    ``backend="cpp"`` fails like ``backend="python"`` instead of surfacing the
    binding's build error. The ``*_spec_to_dict`` helpers stay unvalidated:
    the parity tests pass a bad ``sched`` through them to check the C++
    validator's own refusal."""
    why = scheduler_strategy_reason(spec.sched)
    if why is not None:
        raise ValueError(f"invalid {type(spec).__name__} for {arch}: {why}")


def _conv_problem_to_dict(p: Any) -> Dict[str, Any]:
    """:class:`ConvProblem` -> dict (shared by conv_implicit_gemm / img2col).

    ``ConvProblem`` names the filter-window extent ``Y``/``X``, as the C engine
    does. 3-D fields are passed through when present (default 2-D leaves them
    0)."""
    d = dict(
        N=p.N,
        Hi=p.Hi,
        Wi=p.Wi,
        C=p.C,
        K=p.K,
        Y=p.Y,
        X=p.X,
        sH=p.sH,
        sW=p.sW,
        pH=p.pH,
        pW=p.pW,
        dH=p.dH,
        dW=p.dW,
        # Read directly: a problem without ``groups`` is malformed, not
        # ungrouped (ConvProblem defaults it to 1 and validates it).
        groups=p.groups,
    )
    for f in ("Di", "Z", "sD", "pD", "dD"):
        v = getattr(p, f, None)
        if v is not None:
            d[f] = v
            d["is_3d"] = True
    return d


def _conv_acc_epilogue_to_dict(epi: Any) -> Dict[str, Any]:
    """:class:`ConvAccumulatorEpilogue` -> dict (clamp bounds None when unset).

    The epilogue's ``__post_init__`` has already type-checked every field
    (``relu`` a bool, the rest real numbers), so ``relu`` is passed as is and
    ``float(...)`` only widens a validated int bound to the binding's double.
    """
    return dict(
        bias=float(epi.bias),
        scale=float(epi.scale),
        relu=epi.relu,
        clamp_min=None if epi.clamp_min is None else float(epi.clamp_min),
        clamp_max=None if epi.clamp_max is None else float(epi.clamp_max),
    )


def conv_implicit_gemm_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`ImplicitGemmConvSpec` -> flat dict (problem nested). Optional
    fields (lds_k_pad/waves_per_eu/vector_size_*) are forwarded when set; the
    binding leaves them at the engine default (Python ``None``) otherwise.

    Raises :class:`ValueError` for combinations that cannot be represented in
    the flat dict because one member of the pair is not forwarded:

    * ``lds_swizzle=True`` with an explicit ``lds_layout``: the bridge drops
      ``lds_layout``, so C++ would silently ignore it.  Python already rejects
      this pair via :func:`~kernels.common.conv_implicit_gemm.fwd_lds_swizzle_reason`;
      the bridge re-checks so that callers bypassing Python validation also
      get a clear error.
    """
    if (
        getattr(spec, "lds_swizzle", False)
        and getattr(spec, "lds_layout", None) is not None
    ):
        raise ValueError(
            "lds_swizzle (lxs) cannot be used with an explicit lds_layout: "
            f"the bridge does not forward lds_layout to the C++ engine"
        )
    d = dict(
        problem=_conv_problem_to_dict(spec.problem),
        name=spec.name,
        tile_m=spec.tile_m,
        tile_n=spec.tile_n,
        tile_k=spec.tile_k,
        warp_m=spec.warp_m,
        warp_n=spec.warp_n,
        warp_tile_m=spec.warp_tile_m,
        warp_tile_n=spec.warp_tile_n,
        warp_tile_k=spec.warp_tile_k,
        wave_size=spec.wave_size,
        pipeline=spec.pipeline,
        epilogue=spec.epilogue,
        async_dma=spec.async_dma,
        unroll_k=spec.unroll_k,
        # The register-prefetch K loop; dropped, the engine would build the
        # plain loop under the spec's name.
        prefetch_global_regs=spec.prefetch_global_regs,
        # The width-folded patch GEMM's addressing and its DMA-staged K loop;
        # dropped, the engine would build the generic kernel under their name.
        patch=spec.patch,
        dtl=spec.dtl,
        # The NCHW-output cshuffle store; dropped, the engine would build the
        # NHWC store under the spec's (onchw-tagged) name.
        out_nchw=spec.out_nchw,
        chiplet_swizzle=spec.chiplet_swizzle,
        chiplet_wgm=spec.chiplet_wgm,
        chiplet_num_xcds=spec.chiplet_num_xcds,
        chiplet_chunk_size=spec.chiplet_chunk_size,
        k0_k1_split=spec.k0_k1_split,
        groups=spec.groups,
        # Changes the emitted kernel and its launch grid; dropped, the engine
        # would build an unmerged kernel under a merged spec's name and grid.
        # Read directly: a spec without it is malformed, not unmerged.
        group_merge=spec.group_merge,
        # The split-K forward binary (its own ABI and epilogue) and its cluster
        # form; dropped, the engine would build the plain kernel. Read
        # directly: a spec without them is malformed, not unsplit.
        split_k=spec.split_k,
        split_k_cluster=spec.split_k_cluster,
        # The uniform per-tile reduction decode K loop.
        uniform_k_decode=spec.uniform_k_decode,
        # The register-prefetch K loop mode.
        regt_prefetch=spec.regt_prefetch,
        # The XOR-swizzled unpadded A/B LDS tiles (layout and fragment reads).
        lds_swizzle=spec.lds_swizzle,
        # The group-fast launch raster (the group on blockIdx.y, M tile on z).
        group_fast_raster=spec.group_fast_raster,
        # The wavelet load-wave count changes the launch block and the loaders.
        num_load_waves=spec.num_load_waves,
        # The fused accumulator epilogue changes the emitted epilogue (and
        # split-K admission); dropped, the engine would build the identity.
        acc_epilogue=_conv_acc_epilogue_to_dict(spec.acc_epilogue),
    )
    # The ConvDataSpec: the storage dtypes and the MMA input type (mma_dtype,
    # None unless TF32 compute, which the binding leaves at the engine's None).
    # They live on ``spec.data``, not the spec; dropped, the engine would build
    # its fp16 default under the spec's name. Read directly: every conv spec
    # carries a ConvDataSpec, so a spec without one is malformed, not fp16.
    data = spec.data
    d["dtype_a"] = data.dtype_a
    d["dtype_b"] = data.dtype_b
    d["dtype_d"] = data.dtype_d
    d["dtype_acc"] = data.dtype_acc
    if data.mma_dtype is not None:
        d["mma_dtype"] = data.mma_dtype
    # The vector-size/optional knobs are forwarded only when the spec sets
    # them (not None), so the binding falls back to the engine default
    # otherwise.
    # FIXME: cshuffle_no_alias and lds_layout are not forwarded, so cpp drops
    # them. Pre-existing; forwarding them changes cpp output and needs its own
    # parity test.
    for f in (
        "lds_k_pad",
        "waves_per_eu",
        "vector_size_a",
        "vector_size_b",
        "vector_size_c",
    ):
        v = getattr(spec, f, None)
        if v is not None:
            d[f] = v
    return d


def conv_direct_grouped_spec_to_dict(spec: Any, kind: str) -> Dict[str, Any]:
    """:class:`DirectConv16cSpec` / :class:`DirectConv4cSpec` /
    :class:`DirectConvSpec` -> flat dict. ``kind`` ("16c"|"4c"|"generic")
    selects the binding's spec path. The problem's ``dtype`` is always
    forwarded; every other kernel field the spec has is forwarded when
    present: the 16c ``double_buffer``/``fold_k32``, the 4c dgrad knobs
    (``dgrad_fused_weights``, ``dgrad_weights_lds``, ``stage_rows``,
    ``waves_q``) and the generic kernel's tiling, persistent-grid,
    runtime-channel, weight-path and row-stream fields."""
    p = spec.problem
    d = dict(
        kind=kind,
        problem=dict(
            N=p.N,
            H=p.H,
            W=p.W,
            groups=p.groups,
            cpg=p.cpg,
            kpg=p.kpg,
            KH=p.KH,
            KW=p.KW,
            PAD=p.PAD,
            stride=p.stride,
            dil_h=p.dil_h,
            dil_w=p.dil_w,
            dtype=p.dtype,
        ),
        name=spec.name,
        block_q=spec.block_q,
        block_groups=spec.block_groups,
        wave_size=spec.wave_size,
    )
    for f in (
        "double_buffer",
        "fold_k32",
        "dgrad_fused_weights",
        "dgrad_weights_lds",
        "stage_rows",
        "waves_q",
        # DirectConvSpec (kind "generic").
        "block_h",
        "waves_k",
        "runtime_k_loop",
        "persistent_grid",
        "persistent_rounds",
        "runtime_channels",
        "k_atoms",
        "m_tiles",
        "preload_weights",
        "waves_per_eu",
        "row_guard",
        "prefetch_rows",
        "lds_only_sync",
        "waves_m",
        "xcd_tiles",
        "lds_pad",
        "stage_out",
        "row_exit",
    ):
        v = getattr(spec, f, None)
        if v is not None:
            d[f] = v
    return d


def _fwd_small_problem_dict(p: Any) -> Dict[str, Any]:
    return dict(
        N=p.N,
        H=p.H,
        W=p.W,
        groups=p.groups,
        cpg=p.cpg,
        kpg=p.kpg,
        KH=p.KH,
        KW=p.KW,
        PAD=p.PAD,
        pad_w=p.pad_w,
        stride=p.stride,
        dil_h=p.dil_h,
        dil_w=p.dil_w,
        dtype=p.dtype,
    )


def conv_direct_fwd_smallc_wmma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`FwdSmallcWmmaSpec` -> flat dict (problem nested, dtype included).
    ``sched`` is forwarded as-is; ``None`` means the backend default."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        waves_k=spec.waves_k,
        waves_p=spec.waves_p,
        tiles_k=spec.tiles_k,
        tiles_p=spec.tiles_p,
        out_h=spec.out_h,
        out_w=spec.out_w,
        tiles_per_block=spec.tiles_per_block,
        tdm_store=spec.tdm_store,
        k_fast=spec.k_fast,
        sched=spec.sched,
        wave_size=spec.wave_size,
    )


def conv_direct_fwd_smallk_wmma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`FwdSmallkWmmaSpec` -> flat dict (problem nested, dtype included).
    ``sched`` is forwarded as-is; ``None`` means the backend default."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        waves_c=spec.waves_c,
        waves_p=spec.waves_p,
        tiles_c=spec.tiles_c,
        tiles_p=spec.tiles_p,
        out_h=spec.out_h,
        out_w=spec.out_w,
        ck=spec.ck,
        stages=spec.stages,
        prefetch=spec.prefetch,
        sched=spec.sched,
        wave_size=spec.wave_size,
    )


def conv_direct_fwd_smallc_mfma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`FwdSmallcMfmaSpec` -> flat dict (problem nested, dtype included)."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        waves_k=spec.waves_k,
        waves_p=spec.waves_p,
        tiles_k=spec.tiles_k,
        tiles_p=spec.tiles_p,
        out_h=spec.out_h,
        out_w=spec.out_w,
        tiles_per_block=spec.tiles_per_block,
        prefetch=spec.prefetch,
        wave_size=spec.wave_size,
        patch=spec.patch,
        nt=spec.nt,
        quad=spec.quad,
    )


def conv_direct_fwd_smallk_mfma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`FwdSmallkMfmaSpec` -> flat dict (problem nested, dtype included)."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        waves=spec.waves,
        out_h=spec.out_h,
        out_w=spec.out_w,
        wave_size=spec.wave_size,
    )


def conv_direct_fwd_pp_mfma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`FwdPpMfmaSpec` -> flat dict (problem nested, dtype included)."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        block_k=spec.block_k,
        wave_size=spec.wave_size,
    )


def _xcd_int(xcd: Any) -> int:
    """``xcd`` as the int the C struct holds: bool (True is 1) or int only, so a
    value such as 1.5 is refused instead of truncated into a valid knob."""
    if isinstance(xcd, (bool, int)):
        return int(xcd)
    raise ValueError(f"fwd_flex_mfma xcd must be a bool or an int, got {xcd!r}")


def conv_direct_fwd_flex_mfma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`FwdFlexMfmaSpec` -> flat dict (problem nested, dtype included)."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        bk=spec.bk,
        split_c=spec.split_c,
        xcd=_xcd_int(spec.xcd),
        kmaj=spec.kmaj,
        c_tail=spec.c_tail,
        bx=spec.bx,
        cs=spec.cs,
        wt=spec.wt,
        ds=spec.ds,
        h1=spec.h1,
        zf=spec.zf,
        zl=spec.zl,
        k_tail=spec.k_tail,
        flat=spec.flat,
        xt8=spec.xt8,
        grp=spec.grp,
        sw=spec.sw,
        onchw=spec.onchw,
        rb=spec.rb,
        cold_pf=spec.cold_pf,
        spx=spec.spx,
        hcw=spec.hcw,
        pf=spec.pf,
        name=spec.name,
        wave_size=spec.wave_size,
    )


def conv_direct_fwd_rr_mfma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`FwdRrMfmaSpec` -> flat dict (problem nested, dtype included)."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        wave_size=spec.wave_size,
        kw16=spec.kw16,
        odd_c=spec.odd_c,
        c64=spec.c64,
        unfold=spec.unfold,
        k4w=spec.k4w,
        c_tail=spec.c_tail,
        one_c=spec.one_c,
        grp=spec.grp,
        xcd=spec.xcd,
        chunk=spec.chunk,
        wt8=spec.wt8,
    )


def conv_direct_fwd_rr_wfmt_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`FwdRrWfmtSpec` -> flat dict (problem nested, dtype included)."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        threads=spec.threads,
        kw16=spec.kw16,
        fw=spec.fw,
        nwk=spec.nwk,
        dg=spec.dg,
        t8=spec.t8,
    )


def conv_direct_fwd_tap1d_mfma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`FwdTap1dMfmaSpec` -> flat dict (problem nested, dtype included)."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        bk=spec.bk,
        nwv=spec.nwv,
        seg=spec.seg,
        ck=spec.ck,
        one=spec.one,
        name=spec.name,
        wave_size=spec.wave_size,
    )


def conv_direct_dw_fwd_wmma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`DwFwdWmmaSpec` -> flat dict (problem nested, dtype included)."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        block_waves=spec.block_waves,
        block_h=spec.block_h,
        w_fold=spec.w_fold,
        prefetch_rows=spec.prefetch_rows,
    )


def conv_direct_dw_wgrad_wmma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`DwWgradWmmaSpec` -> flat dict (problem nested, dtype and pad_w
    included)."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        wave_size=spec.wave_size,
        waves=spec.waves,
        tile_q=spec.tile_q,
        rows=spec.rows,
        target_blocks=spec.target_blocks,
        ws_replicas=spec.ws_replicas,
        prefetch=spec.prefetch,
    )


def conv_direct_fwd_gstream_wmma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`FwdGstreamWmmaSpec` -> flat dict (problem nested, dtype included).
    ``sched`` is forwarded as-is; ``None`` means the backend default."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        waves_k=spec.waves_k,
        waves_p=spec.waves_p,
        tiles_k=spec.tiles_k,
        tiles_p=spec.tiles_p,
        tile_w=spec.tile_w,
        walk=spec.walk,
        stages=spec.stages,
        phase_split=spec.phase_split,
        prefetch=spec.prefetch,
        pf_depth=spec.pf_depth,
        sched=spec.sched,
        wave_size=spec.wave_size,
    )


def conv_direct_fwd_tapouter_wmma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`DirectFwdTapOuterSpec` -> flat dict (problem nested, dtype
    included). ``sched`` is forwarded as-is; ``None`` means the backend default."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        waves_k=spec.waves_k,
        waves_p=spec.waves_p,
        tiles_k=spec.tiles_k,
        tiles_p=spec.tiles_p,
        tile_w=spec.tile_w,
        ck=spec.ck,
        stages=spec.stages,
        prefetch=spec.prefetch,
        sched=spec.sched,
        wave_size=spec.wave_size,
        tdm_split=spec.tdm_split,
    )


def conv_dgrad_patch_wmma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`DgradPatchWmmaSpec` -> flat dict (problem nested, dtype included).
    ``sched`` is forwarded as-is; ``None`` means the backend default."""
    p = spec.problem
    return dict(
        problem=dict(
            N=p.N,
            H=p.H,
            W=p.W,
            groups=p.groups,
            cpg=p.cpg,
            kpg=p.kpg,
            KH=p.KH,
            KW=p.KW,
            PAD=p.PAD,
            stride=p.stride,
            dil_h=p.dil_h,
            dil_w=p.dil_w,
            dtype=p.dtype,
        ),
        name=spec.name,
        waves_c=spec.waves_c,
        waves_p=spec.waves_p,
        tiles_c=spec.tiles_c,
        tiles_p=spec.tiles_p,
        tile_w=spec.tile_w,
        r_blk=spec.r_blk,
        ck=spec.ck,
        stages=spec.stages,
        prefetch=spec.prefetch,
        sched=spec.sched,
        wave_size=spec.wave_size,
    )


def conv_dgrad_smallc_mfma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`DgradSmallcMfmaSpec` -> flat dict (problem nested, dtype included)."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        waves=spec.waves,
        out_h=spec.out_h,
        out_w=spec.out_w,
        ck=spec.ck,
        wave_size=spec.wave_size,
        waves_per_eu=spec.waves_per_eu,
    )


def conv_dgrad_smallc_wmma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`DgradSmallcWmmaSpec` -> flat dict (problem nested, dtype included).
    ``sched`` is forwarded as-is; ``None`` means the backend default."""
    p = spec.problem
    return dict(
        problem=dict(
            N=p.N,
            H=p.H,
            W=p.W,
            groups=p.groups,
            cpg=p.cpg,
            kpg=p.kpg,
            KH=p.KH,
            KW=p.KW,
            PAD=p.PAD,
            stride=p.stride,
            dil_h=p.dil_h,
            dil_w=p.dil_w,
            dtype=p.dtype,
        ),
        name=spec.name,
        waves_c=spec.waves_c,
        waves_p=spec.waves_p,
        tiles_c=spec.tiles_c,
        tiles_p=spec.tiles_p,
        out_h=spec.out_h,
        out_w=spec.out_w,
        ck=spec.ck,
        stages=spec.stages,
        prefetch=spec.prefetch,
        sched=spec.sched,
        wave_size=spec.wave_size,
    )


def conv_direct_dgrad_wmma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`DirectDgradWmmaSpec` -> flat dict (problem nested, dtype included).
    ``sched`` is forwarded as-is; ``None`` means the backend default."""
    p = spec.problem
    return dict(
        problem=dict(
            N=p.N,
            H=p.H,
            W=p.W,
            groups=p.groups,
            cpg=p.cpg,
            kpg=p.kpg,
            KH=p.KH,
            KW=p.KW,
            PAD=p.PAD,
            pad_w=p.pad_w,
            stride=p.stride,
            dil_h=p.dil_h,
            dil_w=p.dil_w,
            dtype=p.dtype,
        ),
        name=spec.name,
        waves_c=spec.waves_c,
        waves_p=spec.waves_p,
        tiles_c=spec.tiles_c,
        tiles_p=spec.tiles_p,
        tile_w=spec.tile_w,
        tile_n=spec.tile_n,
        ck=spec.ck,
        stages=spec.stages,
        prefetch=spec.prefetch,
        sched=spec.sched,
        wave_size=spec.wave_size,
        pack_groups=spec.pack_groups,
        split_barrier=spec.split_barrier,
        wave_epilogue=spec.wave_epilogue,
        pingpong=spec.pingpong,
        pp_group=spec.pp_group,
        row_ring=spec.row_ring,
        tap_ring=spec.tap_ring,
    )


def conv_direct_grouped_wgrad_wmma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`GroupedWgradWmmaSpec` -> flat dict (problem nested, dtype and
    ``pad_w`` included: the column padding sets ``Wo``, hence the grid)."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        waves_c=spec.waves_c,
        q_steps=spec.q_steps,
        rows_per_chunk=spec.rows_per_chunk,
        target_blocks=spec.target_blocks,
        stages=spec.stages,
    )


def conv_direct_wgrad_wmma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`DirectWgradWmmaSpec` -> flat dict (problem nested, dtype included)."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        waves_k=spec.waves_k,
        waves_c=spec.waves_c,
        tiles_k=spec.tiles_k,
        tiles_c=spec.tiles_c,
        q_steps=spec.q_steps,
        stages=spec.stages,
        target_blocks=spec.target_blocks,
        prefetch=spec.prefetch,
        pad=spec.pad,
        sched=spec.sched,
        xcd=spec.xcd,
        tdm=spec.tdm,
        rows=spec.rows,
    )


def conv_direct_dgrad_pp_mfma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`DgradPpMfmaSpec` -> flat dict (the transposed forward-pass
    problem nested, dtype included)."""
    return dict(
        problem=_fwd_small_problem_dict(spec.problem),
        name=spec.name,
        block_k=spec.block_k,
        wave_size=spec.wave_size,
    )


def conv_direct_fwd_wmma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`DirectFwdWmmaSpec` -> flat dict (problem nested, dtype included).
    ``sched`` is forwarded as-is; ``None`` means the backend default."""
    p = spec.problem
    return dict(
        problem=dict(
            N=p.N,
            H=p.H,
            W=p.W,
            groups=p.groups,
            cpg=p.cpg,
            kpg=p.kpg,
            KH=p.KH,
            KW=p.KW,
            PAD=p.PAD,
            pad_w=p.pad_w,
            stride=p.stride,
            dil_h=p.dil_h,
            dil_w=p.dil_w,
            dtype=p.dtype,
        ),
        name=spec.name,
        waves_k=spec.waves_k,
        waves_p=spec.waves_p,
        tiles_k=spec.tiles_k,
        tiles_p=spec.tiles_p,
        tile_w=spec.tile_w,
        tile_n=spec.tile_n,
        ck=spec.ck,
        stages=spec.stages,
        prefetch=spec.prefetch,
        sched=spec.sched,
        wave_size=spec.wave_size,
        pack_groups=spec.pack_groups,
        split_barrier=spec.split_barrier,
        wave_epilogue=spec.wave_epilogue,
        phase_split=spec.phase_split,
        row_ring=spec.row_ring,
        tap_ring=spec.tap_ring,
        pingpong=spec.pingpong,
        pp_group=spec.pp_group,
        tap_reuse=spec.tap_reuse,
        tap_shift=spec.tap_shift,
        strided_view=spec.strided_view,
        fold_n=spec.fold_n,
        poly_view=spec.poly_view,
    )


def conv_direct_nongrouped_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`DirectNongroupedConvSpec` -> flat dict (problem nested, dtype included).
    ``iglp`` / ``waves_per_eu`` are forwarded as-is; ``None`` means "knob off".
    ``dtype`` is the problem's own name ("fp16", "bf16", "fp32" or "tf32"): the C
    builder derives the storage type and the MMA atoms from it, as Python does,
    so ``lds_pad`` (in elements) is forwarded as the spec holds it."""
    p = spec.problem
    return dict(
        problem=dict(
            N=p.N,
            H=p.H,
            W=p.W,
            groups=p.groups,
            cpg=p.cpg,
            kpg=p.kpg,
            KH=p.KH,
            KW=p.KW,
            PAD=p.PAD,
            stride=p.stride,
            dil_h=p.dil_h,
            dil_w=p.dil_w,
            dtype=p.dtype,
        ),
        name=spec.name,
        tile_h=spec.tile_h,
        tile_w=spec.tile_w,
        tile_k=spec.tile_k,
        ck=spec.ck,
        waves_m=spec.waves_m,
        waves_n=spec.waves_n,
        atom=spec.atom,
        wave_size=spec.wave_size,
        lds_pad=spec.lds_pad,
        chiplet_swizzle=spec.chiplet_swizzle,
        swizzle_wgm=spec.swizzle_wgm,
        chiplet_chunk=spec.chiplet_chunk,
        num_xcds=spec.num_xcds,
        double_buffer=spec.double_buffer,
        iglp=spec.iglp,
        waves_per_eu=spec.waves_per_eu,
        split_c=spec.split_c,
        grouped=spec.grouped,
        group_merge=spec.group_merge,
    )


def img2col_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`Img2ColSpec` -> flat dict (problem nested)."""
    return dict(
        problem=_conv_problem_to_dict(spec.problem),
        dtype=spec.dtype,
        block_tile_m=spec.block_tile_m,
        block_tile_k=spec.block_tile_k,
        vec_k=spec.vec_k,
        name=spec.name,
    )


def deep_fused_conv_pool_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`DeepFusedConvPoolSpec` -> the factory-argument dict the binding
    feeds to ``rocke_make_deep_fused_conv_pool_spec``. The factory derives the
    same fields both engines do, so the flat conv/pool shape + tiling knobs are
    sufficient."""
    prob = spec.problem
    conv = prob.conv
    return dict(
        n=conv.N,
        h=conv.Hi,
        w=conv.Wi,
        c=conv.C,
        k0=conv.K,
        k1=prob.conv1_k,
        r=conv.Y,
        s=conv.X,
        pool_tile_h=spec.pool_tile_h,
        pool_tile_w=spec.pool_tile_w,
        tile_n=spec.tile_n,
        tile_k=spec.tile_k,
        conv1_tile_k=spec.conv1_tile_k,
        warp_m=spec.warp_m,
        warp_n=spec.warp_n,
        warp_tile_m=spec.warp_tile_m,
        warp_tile_n=spec.warp_tile_n,
        warp_tile_k=spec.warp_tile_k,
        wave_size=spec.wave_size,
        name=spec.name,
        pipeline=spec.pipeline,
        unroll_k=spec.unroll_k,
        async_dma=spec.async_dma,
        cache_input_footprint=spec.cache_input_footprint,
        direct_conv0_from_input_cache=spec.direct_conv0_from_input_cache,
    )


def lower_conv_implicit_gemm(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower an :class:`ImplicitGemmConvSpec`."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_implicit_gemm import build_implicit_gemm_conv

        k = build_implicit_gemm_conv(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    if spec.split_k == -1:
        # Auto split-K is resolved on the Python side for both engines, so the
        # C++ engine (explicit degrees only) builds the same kernel.
        from kernels.common.conv_implicit_gemm import resolve_fwd_split_k_spec

        spec = resolve_fwd_split_k_spec(spec, arch)
    eng = import_engine(ENGINE_MODULE)
    sd = conv_implicit_gemm_spec_to_dict(spec)
    return lower_family(
        family="conv_implicit_gemm",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_implicit_gemm_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_implicit_gemm_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_grouped(
    spec: Any,
    *,
    kind: str = "16c",
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`DirectConv16cSpec` / :class:`DirectConv4cSpec` /
    :class:`DirectConvSpec`. ``kind`` ("16c"|"4c"|"generic") selects the
    kernel variant."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_grouped import (
            build_direct_conv,
            build_direct_conv_16c,
            build_direct_conv_4c,
        )

        build = {
            "4c": build_direct_conv_4c,
            "generic": build_direct_conv,
        }.get(kind, build_direct_conv_16c)
        k = build(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_grouped_spec_to_dict(spec, kind)
    return lower_family(
        family="conv_direct_grouped",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_grouped_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_grouped_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_nongrouped(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`DirectNongroupedConvSpec` (the ``groups == 1`` direct conv)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_nongrouped import build_direct_conv_nongrouped

        k = build_direct_conv_nongrouped(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_nongrouped_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_nongrouped",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_nongrouped_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_nongrouped_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_fwd_smallc_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`FwdSmallcWmmaSpec` (the gfx1250 WMMA small-C forward)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_fwd_small_wmma import build_fwd_smallc_wmma

        k = build_fwd_smallc_wmma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    _reject_unknown_sched(spec, arch)
    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_fwd_smallc_wmma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_fwd_smallc_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_fwd_smallc_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_fwd_smallc_wmma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_fwd_smallk_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`FwdSmallkWmmaSpec` (the gfx1250 WMMA small-K forward)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_fwd_small_wmma import build_fwd_smallk_wmma

        k = build_fwd_smallk_wmma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    _reject_unknown_sched(spec, arch)
    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_fwd_smallk_wmma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_fwd_smallk_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_fwd_smallk_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_fwd_smallk_wmma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_fwd_smallc_mfma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`FwdSmallcMfmaSpec` (the gfx950 MFMA small-C forward)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_fwd_small_mfma import build_fwd_smallc_mfma

        k = build_fwd_smallc_mfma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_fwd_smallc_mfma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_fwd_smallc_mfma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_fwd_smallc_mfma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_fwd_smallc_mfma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_fwd_smallk_mfma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`FwdSmallkMfmaSpec` (the gfx950 MFMA small-K forward)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_fwd_small_mfma import build_fwd_smallk_mfma

        k = build_fwd_smallk_mfma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_fwd_smallk_mfma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_fwd_smallk_mfma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_fwd_smallk_mfma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_fwd_smallk_mfma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_fwd_pp_mfma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`FwdPpMfmaSpec` (the gfx950 LDS-DMA ping-pong MFMA
    direct forward)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_fwd_pp_mfma import build_fwd_pp_mfma

        k = build_fwd_pp_mfma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    # The engine is imported on the C++ path only: backend="python" needs no
    # rocke_library_engine.
    def eng():
        return import_engine(ENGINE_MODULE)

    sd = conv_direct_fwd_pp_mfma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_fwd_pp_mfma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng().conv_direct_fwd_pp_mfma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng().conv_direct_fwd_pp_mfma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_fwd_flex_mfma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`FwdFlexMfmaSpec` (the gfx950 flattened-pixel
    implicit-GEMM MFMA direct forward)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_fwd_flex_mfma import build_fwd_flex_mfma

        k = build_fwd_flex_mfma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    # The engine is imported on the C++ path only: backend="python" needs no
    # rocke_library_engine.
    def eng():
        return import_engine(ENGINE_MODULE)

    sd = conv_direct_fwd_flex_mfma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_fwd_flex_mfma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng().conv_direct_fwd_flex_mfma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng().conv_direct_fwd_flex_mfma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_fwd_rr_mfma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`FwdRrMfmaSpec` (the gfx950 rows-in-registers MFMA direct
    forward)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_fwd_rr_mfma import build_fwd_rr_mfma

        k = build_fwd_rr_mfma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    # The engine is imported on the C++ path only: backend="python" needs no
    # rocke_library_engine.
    def eng():
        return import_engine(ENGINE_MODULE)

    sd = conv_direct_fwd_rr_mfma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_fwd_rr_mfma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng().conv_direct_fwd_rr_mfma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng().conv_direct_fwd_rr_mfma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_fwd_rr_wfmt(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`FwdRrWfmtSpec` (the weight-format helper of the gfx950
    rows-in-registers direct forward)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_fwd_rr_mfma import build_fwd_rr_wfmt

        k = build_fwd_rr_wfmt(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    # The engine is imported on the C++ path only: backend="python" needs no
    # rocke_library_engine.
    def eng():
        return import_engine(ENGINE_MODULE)

    sd = conv_direct_fwd_rr_wfmt_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_fwd_rr_wfmt",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng().conv_direct_fwd_rr_wfmt_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng().conv_direct_fwd_rr_wfmt_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_fwd_tap1d_mfma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`FwdTap1dMfmaSpec` (the gfx950 1-D tap-reuse MFMA
    direct forward)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_fwd_tap1d_mfma import build_fwd_tap1d_mfma

        k = build_fwd_tap1d_mfma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    # The engine is imported on the C++ path only: backend="python" needs no
    # rocke_library_engine.
    def eng():
        return import_engine(ENGINE_MODULE)

    sd = conv_direct_fwd_tap1d_mfma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_fwd_tap1d_mfma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng().conv_direct_fwd_tap1d_mfma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng().conv_direct_fwd_tap1d_mfma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_dw_fwd_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`DwFwdWmmaSpec` (the gfx1250 Toeplitz WMMA depthwise forward)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_dw_fwd_wmma import build_dw_fwd_wmma

        k = build_dw_fwd_wmma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_dw_fwd_wmma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_dw_fwd_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_dw_fwd_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_dw_fwd_wmma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_dw_wgrad_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`DwWgradWmmaSpec` (the gfx1250 Toeplitz WMMA depthwise wgrad)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_dw_wgrad_wmma import build_dw_wgrad_wmma

        k = build_dw_wgrad_wmma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_dw_wgrad_wmma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_dw_wgrad_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_dw_wgrad_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_dw_wgrad_wmma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_fwd_gstream_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`FwdGstreamWmmaSpec` (the gfx1250 small-group forward)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_fwd_gstream_wmma import build_fwd_gstream_wmma

        k = build_fwd_gstream_wmma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    _reject_unknown_sched(spec, arch)
    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_fwd_gstream_wmma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_fwd_gstream_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_fwd_gstream_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_fwd_gstream_wmma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_fwd_tapouter_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`DirectFwdTapOuterSpec` (the gfx1250 tap-outer forward)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_fwd_tapouter_wmma import (
            build_direct_fwd_tapouter_wmma,
        )

        k = build_direct_fwd_tapouter_wmma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    _reject_unknown_sched(spec, arch)
    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_fwd_tapouter_wmma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_fwd_tapouter_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_fwd_tapouter_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_fwd_tapouter_wmma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_dgrad_patch_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`DgradPatchWmmaSpec` (the gfx1250 WMMA patch-embedding dgrad)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_dgrad_patch_wmma import build_dgrad_patch_wmma

        k = build_dgrad_patch_wmma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    _reject_unknown_sched(spec, arch)
    eng = import_engine(ENGINE_MODULE)
    sd = conv_dgrad_patch_wmma_spec_to_dict(spec)
    return lower_family(
        family="conv_dgrad_patch_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_dgrad_patch_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_dgrad_patch_wmma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_dgrad_smallc_mfma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`DgradSmallcMfmaSpec` (the gfx950 MFMA small-C NHWC dgrad)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_dgrad_smallc_mfma import build_dgrad_smallc_mfma

        k = build_dgrad_smallc_mfma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    # The engine is imported on the C++ path only: backend="python" needs no
    # rocke_library_engine.
    def eng():
        return import_engine(ENGINE_MODULE)

    sd = conv_dgrad_smallc_mfma_spec_to_dict(spec)
    return lower_family(
        family="conv_dgrad_smallc_mfma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng().conv_dgrad_smallc_mfma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng().conv_dgrad_smallc_mfma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_dgrad_smallc_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`DgradSmallcWmmaSpec` (the gfx1250 WMMA small-C stem dgrad)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_dgrad_smallc_wmma import build_dgrad_smallc_wmma

        k = build_dgrad_smallc_wmma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    _reject_unknown_sched(spec, arch)
    eng = import_engine(ENGINE_MODULE)
    sd = conv_dgrad_smallc_wmma_spec_to_dict(spec)
    return lower_family(
        family="conv_dgrad_smallc_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_dgrad_smallc_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_dgrad_smallc_wmma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_dgrad_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`DirectDgradWmmaSpec` (the gfx1250 WMMA direct dgrad)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_dgrad_wmma import build_direct_dgrad_wmma

        k = build_direct_dgrad_wmma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    _reject_unknown_sched(spec, arch)
    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_dgrad_wmma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_dgrad_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_dgrad_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_dgrad_wmma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_grouped_wgrad_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`GroupedWgradWmmaSpec` (the gfx1250 WMMA grouped direct
    wgrad into partial slots)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_grouped_wgrad_wmma import (
            build_grouped_wgrad_wmma,
        )

        k = build_grouped_wgrad_wmma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_grouped_wgrad_wmma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_grouped_wgrad_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_grouped_wgrad_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_grouped_wgrad_wmma_serialize_ir(
            sd, arch=arch
        ),
        spec_name=name_of(spec),
    )


def lower_conv_direct_wgrad_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`DirectWgradWmmaSpec` (the gfx1250 dense WMMA direct wgrad)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_wgrad_wmma import build_direct_wgrad_wmma

        k = build_direct_wgrad_wmma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_wgrad_wmma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_wgrad_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_wgrad_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_wgrad_wmma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_dgrad_pp_mfma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`DgradPpMfmaSpec` (the gfx950 LDS-DMA ping-pong MFMA
    direct dgrad)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_dgrad_pp_mfma import build_dgrad_pp_mfma

        k = build_dgrad_pp_mfma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    # The engine is imported on the C++ path only: backend="python" needs no
    # rocke_library_engine.
    def eng():
        return import_engine(ENGINE_MODULE)

    sd = conv_direct_dgrad_pp_mfma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_dgrad_pp_mfma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng().conv_direct_dgrad_pp_mfma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng().conv_direct_dgrad_pp_mfma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_direct_fwd_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`DirectFwdWmmaSpec` (the gfx1250 WMMA direct forward)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_direct_fwd_wmma import build_direct_fwd_wmma

        k = build_direct_fwd_wmma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    _reject_unknown_sched(spec, arch)
    eng = import_engine(ENGINE_MODULE)
    sd = conv_direct_fwd_wmma_spec_to_dict(spec)
    return lower_family(
        family="conv_direct_fwd_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_direct_fwd_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_direct_fwd_wmma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def conv_winograd_fwd_spec_to_dict(spec: Any, stages: Any) -> Dict[str, Any]:
    """:class:`WinogradFwdSpec` + its stage (``"K1"`` / ``"K2a"`` / ``"K2"`` /
    ``"K4"``) or a sequence of stage names (a merged launch) -> flat dict
    (problem nested)."""
    p = spec.problem
    d = dict(
        problem=dict(
            N=p.N,
            Hi=p.Hi,
            Wi=p.Wi,
            C=p.C,
            K=p.K,
            Y=p.Y,
            X=p.X,
            sH=p.sH,
            sW=p.sW,
            pH=p.pH,
            pW=p.pW,
            dH=p.dH,
            dW=p.dW,
            groups=p.groups,
            Di=p.Di,
        ),
        m=spec.m,
        m_w=spec.m_w,
        io_dtype=spec.io_dtype,
        operand_dtype=spec.operand_dtype,
        vec=spec.vec,
        block_size=spec.block_size,
        prescale=spec.prescale,
        tiles_per_thread=spec.tiles_per_thread,
        prescale_mode=spec.prescale_mode,
        input_block_tiles=list(spec.input_block_tiles),
        wg_tile_rows=spec.wg_tile_rows,
        nt_stores=spec.nt_stores,
        lds_lanes=spec.lds_lanes,
        filter_rows=spec.filter_rows,
        filter_vec=spec.filter_vec,
        name=spec.name,
    )
    if isinstance(stages, str):
        d["stage"] = stages
    else:
        d["merged"] = list(stages)
    return d


def lower_conv_winograd_fwd(
    spec: Any,
    stages: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower one Winograd forward transform stage (``stages`` = ``"K1"`` /
    ``"K2a"`` / ``"K2"`` / ``"K4"``) or a merged launch (``stages`` = a
    sequence of stage names) of a :class:`WinogradFwdSpec`."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common import conv_winograd_fwd as wf

        if isinstance(stages, str):
            build = {
                "K1": wf.build_winograd_filter_transform,
                "K2a": wf.build_winograd_prescale,
                "K2": wf.build_winograd_input_transform,
                "K4": wf.build_winograd_output_transform,
            }[stages]
            k = build(spec, arch=arch)
        else:
            k = wf.build_winograd_merged(
                wf.WinogradMergedSpec(spec, tuple(stages)), arch=arch
            )
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    sd = conv_winograd_fwd_spec_to_dict(spec, stages)
    return lower_family(
        family="conv_winograd_fwd",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_winograd_fwd_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_winograd_fwd_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def conv_winograd_gemm_wmma_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`WinogradGemmWmmaSpec` -> flat dict (the Winograd K3 GEMM).
    ``sched`` is forwarded as-is; ``None`` means no scheduler strategy."""
    return dict(
        dtype=spec.dtype,
        name=spec.name,
        waves_m=spec.waves_m,
        waves_n=spec.waves_n,
        frags_m=spec.frags_m,
        frags_n=spec.frags_n,
        tile_k=spec.tile_k,
        stages=spec.stages,
        lds_pad=spec.lds_pad,
        epilogue=spec.epilogue,
        split_k=spec.split_k,
        prefetch=spec.prefetch,
        xcd_remap=spec.xcd_remap,
        num_xcds=spec.num_xcds,
        sched=spec.sched,
        wave_size=spec.wave_size,
        taps=spec.taps,
    )


def lower_conv_winograd_gemm_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`WinogradGemmWmmaSpec` (the gfx1250 Winograd K3 GEMM)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_winograd_gemm_wmma import build_winograd_gemm_wmma

        k = build_winograd_gemm_wmma(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    _reject_unknown_sched(spec, arch)
    eng = import_engine(ENGINE_MODULE)
    sd = conv_winograd_gemm_wmma_spec_to_dict(spec)
    return lower_family(
        family="conv_winograd_gemm_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_winograd_gemm_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_winograd_gemm_wmma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_conv_winograd_gemm_reduce(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`WinogradGemmReduceSpec` (the split-K slab reduce of the
    Winograd K3 GEMM)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_winograd_gemm_wmma import build_winograd_gemm_reduce

        k = build_winograd_gemm_reduce(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    sd = dict(dtype=spec.dtype)
    return lower_family(
        family="conv_winograd_gemm_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_winograd_gemm_reduce_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_winograd_gemm_reduce_serialize_ir(sd, arch=arch),
        spec_name="wino_gemm_reduce",
    )


_WINOGRAD_GEN_STAGES = ("K1", "K2", "K4")


def conv_winograd_gen_spec_to_dict(spec: Any, stage: str) -> Dict[str, Any]:
    """:class:`WinogradGenSpec` + stage (``K1`` / ``K2`` / ``K4``) -> dict
    (problem and axes nested). The C++ engine has the default Toom-Cook
    points only, so an axis with explicit ``pts`` is rejected."""
    if stage not in _WINOGRAD_GEN_STAGES:
        raise ValueError(f"stage must be one of {_WINOGRAD_GEN_STAGES}, got {stage!r}")
    p = spec.problem
    axes = {}
    for key in ("ax_y", "ax_x"):
        a = getattr(spec, key)
        if a.pts is not None:
            raise ValueError(
                "the C++ engine supports the default Winograd points only "
                f"({key} has pts={a.pts!r})"
            )
        axes[key] = dict(m=a.m, r=a.r, seg=a.seg)
    return dict(
        problem=dict(
            N=p.N,
            Hi=p.Hi,
            Wi=p.Wi,
            C=p.C,
            K=p.K,
            Y=p.Y,
            X=p.X,
            sH=p.sH,
            sW=p.sW,
            pH=p.pH,
            pW=p.pW,
            dH=p.dH,
            dW=p.dW,
            groups=p.groups,
            Di=p.Di,
        ),
        **axes,
        io_dtype=spec.io_dtype,
        operand_dtype=spec.operand_dtype,
        vec=spec.vec,
        block_size=spec.block_size,
        nt_stores=spec.nt_stores,
        name=spec.name,
        stage=stage,
    )


def lower_conv_winograd_gen(
    spec: Any,
    stage: str,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower one stage (``K1`` filter, ``K2`` input, ``K4`` output transform)
    of a :class:`WinogradGenSpec` (the generalized Winograd forward)."""
    sd = conv_winograd_gen_spec_to_dict(spec, stage)

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common import conv_winograd_gen as G

        build = {
            "K1": G.build_filter_transform,
            "K2": G.build_input_transform,
            "K4": G.build_output_transform,
        }[stage]
        k = build(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    return lower_family(
        family="conv_winograd_gen",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_winograd_gen_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_winograd_gen_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def conv_winograd_fused_1d_spec_to_dict(spec: Any) -> Dict[str, Any]:
    """:class:`FusedWino1DSpec` -> flat dict (problem and W axis nested).

    The C++ engine carries the default Toom-Cook interpolation points only, so
    an axis with explicit ``pts`` is refused here rather than built with other
    points."""
    p = spec.problem
    ax = spec.ax
    if getattr(ax, "pts", None) is not None:
        raise ValueError(
            "conv_winograd_fused_1d_wmma: the C++ engine supports the default "
            "interpolation points only (ax.pts must be None)"
        )
    return dict(
        problem=dict(
            N=p.N,
            Hi=p.Hi,
            Wi=p.Wi,
            C=p.C,
            K=p.K,
            Y=p.Y,
            X=p.X,
            sH=p.sH,
            sW=p.sW,
            pH=p.pH,
            pW=p.pW,
            dH=p.dH,
            dW=p.dW,
            groups=p.groups,
            Di=p.Di,
        ),
        ax=dict(m=ax.m, r=ax.r, seg=ax.seg, pts=None),
        q=spec.q,
        fk=spec.fk,
        grid_blocks=spec.grid_blocks,
        prefetch=spec.prefetch,
        m_f16=spec.m_f16,
        xf=spec.xf,
        xf_batch=spec.xf_batch,
        merge=spec.merge,
        waves=spec.waves,
        waves_per_eu=spec.waves_per_eu,
        name=spec.name,
    )


def lower_conv_winograd_fused_1d_wmma(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`FusedWino1DSpec` (the gfx1250 fused 1-D Winograd fwd)."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.conv_winograd_fused_1d_wmma import build_fused_wino_1d

        k = build_fused_wino_1d(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    sd = conv_winograd_fused_1d_spec_to_dict(spec)
    return lower_family(
        family="conv_winograd_fused_1d_wmma",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.conv_winograd_fused_1d_wmma_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.conv_winograd_fused_1d_wmma_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_img2col(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower an :class:`Img2ColSpec`."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.img2col import build_img2col

        k = build_img2col(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    sd = img2col_spec_to_dict(spec)
    return lower_family(
        family="img2col",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.img2col_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.img2col_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )


def lower_deep_fused_conv_pool(
    spec: Any,
    *,
    arch: str,
    backend: Optional[str] = None,
    want_ir: bool = False,
) -> GemmLowerResult:
    """Lower a :class:`DeepFusedConvPoolSpec`."""

    def py_fn(wi: bool) -> Tuple[str, str]:
        from kernels.common.deep_fused_conv_pool import (
            build_deep_fused_conv_pool,
        )

        k = build_deep_fused_conv_pool(spec, arch=arch)
        return lower_kernel_python_ll_ir(k, arch, wi)

    eng = import_engine(ENGINE_MODULE)
    sd = deep_fused_conv_pool_spec_to_dict(spec)
    return lower_family(
        family="deep_fused_conv_pool",
        arch=arch,
        backend=backend,
        want_ir=want_ir,
        py_fn=py_fn,
        cpp_ll_fn=lambda: eng.deep_fused_conv_pool_lower_llvm(sd, arch=arch),
        cpp_ir_fn=lambda: eng.deep_fused_conv_pool_serialize_ir(sd, arch=arch),
        spec_name=name_of(spec),
    )
