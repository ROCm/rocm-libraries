# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""NDHWC bf16 3x3x3 implicit-GEMM instances of the gfx942 conv AOT engines.

The emitters are the modules of ``kernels/conv3d_wan``. An instance is its label
(``instance_id``): :data:`LABEL_PREFIX`, the direction, the tile, the wave grid, the
emitter's knobs and the toolchain suffix; :data:`CELLS` holds the spec of each. Every
binary takes the problem's extents at launch. The engines
(``packs/Conv3dWanGeometry.hpp``) parse the same label for the launch plan; the
descriptors are written by
``projects/hipdnn/tools/IngestorGenerator/tools/make_conv3d_wan_kdp.py``.

A two-stage backward-weight instance launches its gradient kernel and then the fold of the
slabs that launch reached; the fold is a kernel per slab count (:data:`FOLD_SLABS`).
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass

from builders.common import convolution_backward_filter as _cbf
from builders.common._conv_aot_common import require_packaged_flavor
from kernels.conv3d_wan import conv_implicit_gemm as _fwd
from kernels.conv3d_wan import conv_implicit_gemm_dgrad as _dgrad
from kernels.conv3d_wan import conv_implicit_gemm_wgrad as _wgrad
from kernels.conv3d_wan.conv_wgrad_workspace_reduce import (
    WgradReduceSpec,
    build_conv_wgrad_workspace_reduce,
)
from rocke.core.ir import KernelDef

_ARCH = "gfx942"
_ENGINES = {
    "fwd": "hipkernel:Gfx942ConvFwdAot",
    "dgrad": "hipkernel:Gfx942ConvDgradAot",
    "wgrad": "hipkernel:Gfx942ConvWgradAot",
}
_WAVE_SIZE = 64
LABEL_PREFIX = "wan3d-"
LABEL_SUFFIX = f"-{_ARCH}-{_cbf.PACKAGED_LLVM_FLAVOR}"
#: The slab counts a two-stage instance packages a fold for.
FOLD_SLABS = (1, 2, 4, 8)

#: The problem each direction's kernels are emitted for; no extent of it is baked.
_PROBLEMS = {
    "fwd": dict(
        N=1,
        Hi=16,
        Wi=16,
        C=128,
        K=128,
        Y=3,
        X=3,
        pH=1,
        pW=1,
        groups=2,
        Di=16,
        Z=3,
        sD=1,
        pD=1,
        dD=1,
    ),
    "dgrad": dict(
        N=1,
        Hi=16,
        Wi=16,
        C=128,
        K=256,
        Y=3,
        X=3,
        pH=1,
        pW=1,
        groups=2,
        Di=16,
        Z=3,
        sD=1,
        pD=1,
        dD=1,
    ),
    "wgrad": dict(
        N=1,
        Hi=16,
        Wi=16,
        C=128,
        K=128,
        Y=3,
        X=3,
        pH=1,
        pW=1,
        groups=2,
        Di=16,
        Z=3,
        sD=1,
        pD=1,
        dD=1,
    ),
}

#: The catalog: the label's body -> the emitter's spec fields.
CELLS = {
    "fwd": {
        "t128x128x64-w2x4-a16x16x16-v8x8x8-mem-cshuffle-grp-xcd8-ukd-rpf1-lxor-tapf-nopad-vmi6-kprd-pp5-ppbd-psf3-fbse-wave64": dict(
            tile_m=128,
            tile_n=128,
            warp_n=4,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            vmem_interleave=6,
            lds_kpack_read=True,
            uk_nopad=True,
            uniform_k_decode=True,
            reg_prefetch=1,
            xcd_remap=8,
            lds_xor=True,
            uk_tap_fast=True,
            rpf_pingpong=5,
            pp_b_double=True,
            pp_split_fetch=3,
            fb_skip_empty=True,
        ),
        "t128x64x64-w4x2-a16x16x16-v8x8x8-mem-cshuffle-grp-xcd8-ukd-rpf1-lxor-tapf-nopad-vmi6-kprd-pp5-ppbd-psf3-fbse-wave64": dict(
            tile_m=128,
            warp_m=4,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            vmem_interleave=6,
            lds_kpack_read=True,
            uk_nopad=True,
            uniform_k_decode=True,
            reg_prefetch=1,
            xcd_remap=8,
            lds_xor=True,
            uk_tap_fast=True,
            rpf_pingpong=5,
            pp_b_double=True,
            pp_split_fetch=3,
            fb_skip_empty=True,
        ),
        "t128x192x64-w2x4-a16x16x16-v8x8x8-mem-cshuffle-grp-xcd8-ukd-rpf1-lxor-tapf-nopad-vmi6-kprd-pp5-ppbd-psf3-fbse-wave64": dict(
            tile_m=128,
            tile_n=192,
            warp_n=4,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            vmem_interleave=6,
            lds_kpack_read=True,
            uk_nopad=True,
            uniform_k_decode=True,
            reg_prefetch=1,
            xcd_remap=8,
            lds_xor=True,
            uk_tap_fast=True,
            rpf_pingpong=5,
            pp_b_double=True,
            pp_split_fetch=3,
            fb_skip_empty=True,
        ),
        "t64x64x64-w2x2-a32x32x8-v8x8x8-compv4-cshuffle-grp-xcd8-ukd-rpf1-lxor-tapf-lah-dfr3-vmi4-kprd-wave64": dict(
            warp_tile_k=8,
            pipeline="compv4",
            epilogue="cshuffle",
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            lds_ahead=True,
            defer_mfma=3,
            vmem_interleave=4,
            lds_kpack_read=True,
            uniform_k_decode=True,
            reg_prefetch=1,
            xcd_remap=8,
            lds_xor=True,
            uk_tap_fast=True,
        ),
        "t256x64x32-w4x1-a16x16x16-v8x8x8-mem-cshuffle-grp-xcd8-ukd-rpf1-lxor-kprd-uxh4-prio2-lxrk-xws-eqx4-mb32-xsm-fxd1-wave64": dict(
            tile_m=256,
            tile_k=32,
            warp_m=4,
            warp_n=1,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            lds_kpack_read=True,
            uk_xhalo=4,
            rpf_setprio=2,
            uniform_k_decode=True,
            reg_prefetch=1,
            xcd_remap=8,
            lds_xor=True,
            lds_xor_rowkey=True,
            xh_wait_smem=True,
            epi_quad_xpose=4,
            m_band=32,
            xh_stride_m=True,
            fxh_dma=1,
        ),
        "t256x128x64-w8x1-a16x16x16-v8x8x8-mem-cshuffle-grp-xcd8-ukd-rpf1-lxor-tapf-nopad-vmi6-kprd-pp5-ppbd-psf3-fbse-wave64": dict(
            tile_m=256,
            tile_n=128,
            warp_m=8,
            warp_n=1,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            vmem_interleave=6,
            lds_kpack_read=True,
            uk_nopad=True,
            uniform_k_decode=True,
            reg_prefetch=1,
            xcd_remap=8,
            lds_xor=True,
            uk_tap_fast=True,
            rpf_pingpong=5,
            pp_b_double=True,
            pp_split_fetch=3,
            fb_skip_empty=True,
        ),
        "t64x64x64-w2x4-a16x16x16-v8x8x8-mem-cshuffle-grp-xcd8-ukd-rpf1-lxor-tapf-nopad-vmi6-kprd-pp5-ppbd-psf3-fbse-wave64": dict(
            warp_n=4,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            vmem_interleave=6,
            lds_kpack_read=True,
            uk_nopad=True,
            uniform_k_decode=True,
            reg_prefetch=1,
            xcd_remap=8,
            lds_xor=True,
            uk_tap_fast=True,
            rpf_pingpong=5,
            pp_b_double=True,
            pp_split_fetch=3,
            fb_skip_empty=True,
        ),
        "t192x64x64-w2x2-a32x32x8-v8x8x1-compv4-default-grp-xcd8-ukd-rpf1-lxor-tapf-lah-dfr3-vmi4-kprd-wave64": dict(
            tile_m=192,
            warp_tile_k=8,
            pipeline="compv4",
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=1,
            lds_ahead=True,
            defer_mfma=3,
            vmem_interleave=4,
            lds_kpack_read=True,
            uniform_k_decode=True,
            reg_prefetch=1,
            xcd_remap=8,
            lds_xor=True,
            uk_tap_fast=True,
        ),
    },
    "dgrad": {
        "t96x192x64-w2x4-a16x16x16-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-xcd8-lxor-tapk-tpf1-bkp4-bpp4-pps5-elb-pbx8-pbo2-msg1024-wave64": dict(
            tile_m=96,
            tile_n=192,
            warp_n=4,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            lds_k_pad=0,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            tap_outer_k=True,
            tapk_prefetch=1,
            b_kpack=4,
            xcd_remap=8,
            epi_lds_barriers=True,
            lds_xor=True,
            tapk_pingpong=4,
            tapk_pp_sched=5,
            pp_boxes=8,
            pp_box_order=2,
        ),
        "t128x192x64-w2x4-a16x16x16-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-xcd8-lxor-tapk-tpf1-bkp4-bpp4-pps5-elb-pbx8-pbo2-msg1024-wave64": dict(
            tile_m=128,
            tile_n=192,
            warp_n=4,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            lds_k_pad=0,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            tap_outer_k=True,
            tapk_prefetch=1,
            b_kpack=4,
            xcd_remap=8,
            epi_lds_barriers=True,
            lds_xor=True,
            tapk_pingpong=4,
            tapk_pp_sched=5,
            pp_boxes=8,
            pp_box_order=2,
        ),
        "t192x128x32-w2x4-a16x16x16-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-xcd8-lxor-tapk-tpf1-bkp4-mch2-bpp4-pps1-ppe2-zt1-pbs2-msg1024-wave64": dict(
            tile_m=192,
            tile_n=128,
            tile_k=32,
            warp_n=4,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            lds_k_pad=0,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            tap_outer_k=True,
            tapk_prefetch=1,
            b_kpack=4,
            xcd_remap=8,
            cshuffle_m_chunks=2,
            lds_xor=True,
            tapk_pingpong=4,
            tapk_pp_sched=1,
            tapk_pp_epi=2,
            tapk_ztrim=1,
            tapk_pp_bslab=2,
        ),
        "t256x64x64-w8x1-a16x16x16-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-xcd8-lxor-tapk-tpf1-bkp4-bpp4-pps2-ppe2-elb-pbx8-pbo2-msg1024-wave64": dict(
            tile_m=256,
            warp_m=8,
            warp_n=1,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            lds_k_pad=0,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            tap_outer_k=True,
            tapk_prefetch=1,
            b_kpack=4,
            xcd_remap=8,
            epi_lds_barriers=True,
            lds_xor=True,
            tapk_pingpong=4,
            tapk_pp_sched=2,
            tapk_pp_epi=2,
            pp_boxes=8,
            pp_box_order=2,
        ),
        "t192x64x64-w4x2-a16x16x16-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-xcd8-lxor-tapk-tpf1-bkp4-bpp4-pps2-ppe2-elb-pbx8-pbo2-msg1024-wave64": dict(
            tile_m=192,
            warp_m=4,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            lds_k_pad=0,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            tap_outer_k=True,
            tapk_prefetch=1,
            b_kpack=4,
            xcd_remap=8,
            epi_lds_barriers=True,
            lds_xor=True,
            tapk_pingpong=4,
            tapk_pp_sched=2,
            tapk_pp_epi=2,
            pp_boxes=8,
            pp_box_order=2,
        ),
        "t256x128x64-w4x2-a16x16x16-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-xcd8-lxor-tapk-tpf1-bkp4-bpp4-pps2-ppe2-elb-pbx8-pbo2-msg1024-wave64": dict(
            tile_m=256,
            tile_n=128,
            warp_m=4,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            lds_k_pad=0,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            tap_outer_k=True,
            tapk_prefetch=1,
            b_kpack=4,
            xcd_remap=8,
            epi_lds_barriers=True,
            lds_xor=True,
            tapk_pingpong=4,
            tapk_pp_sched=2,
            tapk_pp_epi=2,
            pp_boxes=8,
            pp_box_order=2,
        ),
        "t64x64x64-w4x2-a16x16x16-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-xcd8-lxor-tapk-tpf1-bkp4-bpp4-pps2-ppe2-pbs3-elb-pbx77-pbo2-msg1024-wave64": dict(
            tile_m=64,
            warp_m=4,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            lds_k_pad=0,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            tap_outer_k=True,
            tapk_prefetch=1,
            b_kpack=4,
            xcd_remap=8,
            epi_lds_barriers=True,
            lds_xor=True,
            tapk_pingpong=4,
            tapk_pp_sched=2,
            tapk_pp_epi=2,
            tapk_pp_bslab=3,
            pp_boxes=77,
            pp_box_order=2,
        ),
        "t64x32x128-w4x2-a16x16x16-v8x8x4-mem-cshuffle-grp-s1x1-d1x1-xcd8-lxor-tapk-tpf1-bkp4-bpp5-pps2-pbs3-elb-pbx77-pbo2-msg1024-wave64": dict(
            tile_m=64,
            warp_m=4,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            lds_k_pad=0,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=4,
            tap_outer_k=True,
            tapk_prefetch=1,
            b_kpack=4,
            xcd_remap=8,
            epi_lds_barriers=True,
            lds_xor=True,
            tapk_pingpong=5,
            tapk_pp_sched=2,
            tapk_pp_epi=0,
            tapk_pp_bslab=3,
            pp_boxes=77,
            pp_box_order=2,
            tile_n=32,
            tile_k=128,
        ),
    },
    "wgrad": {
        "t64x64x32-w4x2-a16x16x16-v8x8x1-mem-default-grp-kpad4-sk2-2stage-wsr8-pfr1-kp2-xcd8-sepa2-wss1-wpl4-wave64": dict(
            tile_k=32,
            warp_m=4,
            warp_tile_m=16,
            warp_tile_n=16,
            lds_k_pad=4,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=1,
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=8,
            sep_addr=2,
            ws_store=1,
            plain_pp=4,
            split_k=2,
            two_stage=True,
        ),
        "t128x96x32-w2x1-a16x16x16-v8x8x1-mem-default-grp-kpad4-wpe2-sk2-2stage-wsr8-pfr1-kp2-xcd8-xw3-xg4-xpp8-xgn2-xps1-xrot1-xko1-wave64": dict(
            tile_m=128,
            tile_n=96,
            tile_k=32,
            warp_n=1,
            warp_tile_m=16,
            warp_tile_n=16,
            lds_k_pad=4,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=1,
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=8,
            xwin=3,
            xwin_groups=4,
            xwin_gn=2,
            xwin_pp=8,
            xwin_pps=1,
            xwin_rot=1,
            xwin_kord=1,
            waves_per_eu=2,
            split_k=2,
            two_stage=True,
        ),
        "t128x256x32-w2x4-a16x16x16-v8x8x1-mem-default-grp-kpad4-sk2-2stage-wsr8-pfr1-kp2-xcd8-sepa2-wss1-wpl4-wave64": dict(
            tile_m=128,
            tile_n=256,
            tile_k=32,
            warp_n=4,
            warp_tile_m=16,
            warp_tile_n=16,
            lds_k_pad=4,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=1,
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=8,
            sep_addr=2,
            ws_store=1,
            plain_pp=4,
            split_k=2,
            two_stage=True,
        ),
        "t256x192x32-w2x4-a16x16x16-v8x8x1-mem-default-grp-kpad4-sk2-2stage-wsr8-pfr1-kp2-xcd8-sepa2-wss1-wpl4-wave64": dict(
            tile_m=256,
            tile_n=192,
            tile_k=32,
            warp_n=4,
            warp_tile_m=16,
            warp_tile_n=16,
            lds_k_pad=4,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=1,
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=8,
            sep_addr=2,
            ws_store=1,
            plain_pp=4,
            split_k=2,
            two_stage=True,
        ),
        "t64x192x32-w2x2-a16x16x16-v8x8x1-mem-default-grp-kpad4-wpe3-sk2-2stage-wsr2-pfr1-kp2-xcd8-pfs1-xw3-wave64": dict(
            tile_n=192,
            tile_k=32,
            warp_tile_m=16,
            warp_tile_n=16,
            lds_k_pad=4,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=1,
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=8,
            pfr_sched=1,
            xwin=3,
            waves_per_eu=3,
            split_k=2,
            two_stage=True,
            ws_replicas=2,
        ),
        "t128x192x32-w2x2-a16x16x16-v8x8x1-mem-default-grp-kpad4-wpe2-sk2-2stage-wsr1-pfr1-kp2-xcd8-xw3-xg2-xpp8-xgn2-wave64": dict(
            tile_m=128,
            tile_n=192,
            tile_k=32,
            warp_tile_m=16,
            warp_tile_n=16,
            lds_k_pad=4,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=1,
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=8,
            xwin=3,
            xwin_groups=2,
            xwin_gn=2,
            xwin_pp=8,
            waves_per_eu=2,
            split_k=2,
            two_stage=True,
            ws_replicas=1,
        ),
        "t128x96x32-w2x2-a16x16x16-v8x8x1-mem-default-grp-kpad4-wpe3-sk2-2stage-wsr1024-pfr1-kp2-xcd8-pfs1-xw3-wss1-mb1-wave64": dict(
            tile_m=128,
            tile_n=96,
            tile_k=32,
            warp_tile_m=16,
            warp_tile_n=16,
            lds_k_pad=4,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=1,
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=8,
            m_band=1,
            pfr_sched=1,
            xwin=3,
            ws_store=1,
            waves_per_eu=3,
            split_k=2,
            two_stage=True,
            ws_replicas=1024,
        ),
        "t256x256x32-w2x4-a16x16x16-v8x8x1-mem-default-grp-kpad4-sk2-2stage-wsr8-pfr1-kp2-xcd8-sepa2-kpl8-wss1-wpl4-wave64": dict(
            tile_m=256,
            tile_n=256,
            tile_k=32,
            warp_n=4,
            warp_tile_m=16,
            warp_tile_n=16,
            lds_k_pad=4,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=1,
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=8,
            sep_addr=2,
            kp_line=8,
            ws_store=1,
            plain_pp=4,
            split_k=2,
            two_stage=True,
        ),
    },
}

LABELS = {
    direction: tuple(
        f"{LABEL_PREFIX}{direction}-{body}{LABEL_SUFFIX}" for body in cells
    )
    for direction, cells in CELLS.items()
}


@dataclass(frozen=True)
class Gfx942Conv3dWanAotSpec:
    """One instance; ``dtype`` .. ``layout`` restate the label."""

    instance_id: str
    dtype: str = "bf16"
    wave_size: int = _WAVE_SIZE
    layout: str = "NHWC"

    @property
    def direction(self) -> str:
        return self.instance_id[len(LABEL_PREFIX) :].partition("-")[0]

    @property
    def is_two_stage(self) -> bool:
        return "-2stage-" in self.instance_id

    def kernel_spec(self):
        """The emitter's spec on the direction's stand-in problem."""
        direction = self.direction
        if self.instance_id not in LABELS.get(direction, ()):
            raise ValueError(f"not a gfx942 3-D label: {self.instance_id}")
        body = self.instance_id[
            len(LABEL_PREFIX) + len(direction) + 1 : -len(LABEL_SUFFIX)
        ]
        emitter = {"fwd": _fwd, "dgrad": _dgrad, "wgrad": _wgrad}[direction]
        spec_type = {
            "fwd": _fwd.ImplicitGemmConvSpec,
            "dgrad": _dgrad.DgradConvSpec,
            "wgrad": _wgrad.WgradConvSpec,
        }[direction]
        return spec_type(
            problem=emitter.ConvProblem(**_PROBLEMS[direction]),
            data=emitter.ConvDataSpec(self.dtype, self.dtype, self.dtype),
            **CELLS[direction][body],
        )


def supports_gfx942_conv3d_wan_aot(
    spec: Gfx942Conv3dWanAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack predicate of the builders below."""
    if arch != _ARCH:
        return False, f"arch {arch} is not {_ARCH}"
    if not isinstance(spec, Gfx942Conv3dWanAotSpec):
        return False, "expected Gfx942Conv3dWanAotSpec"
    if spec != Gfx942Conv3dWanAotSpec(spec.instance_id):
        return False, "fields differ from the label's"
    try:
        spec.kernel_spec()
    except (TypeError, ValueError) as e:
        return False, str(e)
    return True, "ok"


def supports_gfx942_conv3d_wan_aot_fold(
    spec: Gfx942Conv3dWanAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack predicate of the fold builders."""
    ok, why = supports_gfx942_conv3d_wan_aot(spec, arch=arch)
    if ok and not spec.is_two_stage:
        return False, f"{spec.instance_id} has no fold"
    return ok, why


supports_gfx942_conv3d_wan_aot_fold1 = supports_gfx942_conv3d_wan_aot_fold
supports_gfx942_conv3d_wan_aot_fold2 = supports_gfx942_conv3d_wan_aot_fold
supports_gfx942_conv3d_wan_aot_fold4 = supports_gfx942_conv3d_wan_aot_fold
supports_gfx942_conv3d_wan_aot_fold8 = supports_gfx942_conv3d_wan_aot_fold


def _checked(spec: Gfx942Conv3dWanAotSpec, arch: str) -> str:
    """The digest of a valid instance, for its symbols."""
    ok, why = supports_gfx942_conv3d_wan_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid 3-D instance: {why}")
    require_packaged_flavor(_ENGINES[spec.direction], _cbf.PACKAGED_LLVM_FLAVOR)
    return hashlib.sha1(spec.instance_id.encode(), usedforsecurity=False).hexdigest()[
        :24
    ]


def build_gfx942_conv3d_wan_aot(
    spec: Gfx942Conv3dWanAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The instance's convolution kernel, under a symbol unique per instance."""
    digest = _checked(spec, arch)
    build = {
        "fwd": _fwd.build_implicit_gemm_conv,
        "dgrad": _dgrad.build_implicit_gemm_conv_dgrad,
        "wgrad": _wgrad.build_implicit_gemm_conv_wgrad,
    }[spec.direction]
    return dataclasses.replace(
        build(spec.kernel_spec(), arch=arch),
        name=f"hkp_conv3d_wan_{spec.direction}_{arch}_{digest}",
    )


def _build_fold(spec: Gfx942Conv3dWanAotSpec, slabs: int, arch: str) -> KernelDef:
    digest = _checked(spec, arch)
    ok, why = supports_gfx942_conv3d_wan_aot_fold(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid 3-D fold: {why}")
    fold = WgradReduceSpec(
        problem=_wgrad.ConvProblem(**{**_PROBLEMS["wgrad"], "groups": 1}),
        dtype_d=spec.dtype,
        ws_replicas=slabs,
        vec=4,
        ws_bf16=getattr(spec.kernel_spec(), "ws_store", 0) == 2,
    )
    return dataclasses.replace(
        build_conv_wgrad_workspace_reduce(fold),
        name=f"hkp_conv3d_wan_fold{slabs}_{arch}_{digest}",
    )


def build_gfx942_conv3d_wan_aot_fold1(
    spec: Gfx942Conv3dWanAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The fold of a launch that reached one slab."""
    return _build_fold(spec, 1, arch)


def build_gfx942_conv3d_wan_aot_fold2(
    spec: Gfx942Conv3dWanAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The fold of a launch that reached two slabs."""
    return _build_fold(spec, 2, arch)


def build_gfx942_conv3d_wan_aot_fold4(
    spec: Gfx942Conv3dWanAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The fold of a launch that reached four slabs."""
    return _build_fold(spec, 4, arch)


def build_gfx942_conv3d_wan_aot_fold8(
    spec: Gfx942Conv3dWanAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The fold of a launch that reached eight slabs."""
    return _build_fold(spec, 8, arch)
