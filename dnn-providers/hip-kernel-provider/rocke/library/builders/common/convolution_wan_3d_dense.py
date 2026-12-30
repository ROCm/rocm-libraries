# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""NDHWC bf16 3x3x3 instances of the gfx942 conv AOT engines for many channels.

They add to the catalog of ``convolution_wan_3d.py`` and share its emitters, label scheme
and launch plans (``packs/Conv3dWanGeometry.hpp``). Their K splits fill the device where
the output has too few tiles, and never round a partial sum:

* forward ``sdet3``: every K slice stores its f32 partial tile into a slab, a fold sums them;
* backward data ``pbd1``: the slices of a split tap box store their f32 accumulators into
  slots, a fold adds them in slice order;
* backward weight ``kpr``: tiles that do not divide into whole packed chunks per thread.

Forward and backward-weight instances take any split degree of :data:`FOLD_SLABS` and carry
a fold kernel for each.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass

from builders.common import convolution_backward_filter as _cbf
from builders.common import convolution_wan_3d as _wan
from builders.common._conv_aot_common import require_packaged_flavor
from kernels.conv3d_wan import conv_implicit_gemm as _fwd
from kernels.conv3d_wan import conv_implicit_gemm_dgrad as _dgrad
from kernels.conv3d_wan import conv_implicit_gemm_wgrad as _wgrad
from kernels.conv3d_wan.conv_dgrad_box_det import build_dgrad_box_fold, fold_spec_for
from kernels.conv3d_wan.conv_wgrad_workspace_reduce import (
    WgradReduceSpec,
    build_conv_wgrad_workspace_reduce,
)
from rocke.core.ir import KernelDef

_ARCH = "gfx942"
#: The slab counts a forward or backward-weight two-stage instance packages a fold for.
FOLD_SLABS = (2, 3, 4, 5, 6, 7, 8)

#: The catalog: the label's body -> the emitter's spec fields.
CELLS = {
    "fwd": {
        "t192x96x32-w3x1-a16x16x16-v8x8x8-mem-cshuffle-grp-xcd8-ukd-rpf1-lxor-kprd-uxh8-prio2-lxrk-xws-eqx4-mb32-xsm-fxd12-wave64": dict(
            tile_m=192,
            tile_k=32,
            warp_m=3,
            warp_n=1,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            lds_kpack_read=True,
            uk_xhalo=8,
            rpf_setprio=2,
            uniform_k_decode=True,
            reg_prefetch=1,
            xcd_remap=8,
            lds_xor=True,
            lds_xor_rowkey=True,
            xh_wait_smem=True,
            epi_quad_xpose=4,
            no_agpr=False,
            xh_stride_m=True,
            fxh_dma=12,
            tile_n=96,
            m_band=32,
        ),
        "t256x128x64-w4x2-a16x16x16-v8x8x8-mem-cshuffle-grp-sk2-ukd-rpf1-lxor-tapf-nopad-vmi6-kprd-pp5-ppbd-skx8-psf3-fbse-sdet3": dict(
            tile_m=256,
            tile_n=128,
            warp_n=2,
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
            lds_xor=True,
            uk_tap_fast=True,
            rpf_pingpong=5,
            pp_b_double=True,
            pp_split_fetch=3,
            fb_skip_empty=True,
            warp_m=4,
            split_k=2,
            split_det=3,
            split_xcd_remap=8,
        ),
        "t256x128x64-w4x2-a16x16x16-v8x8x8-mem-cshuffle-grp-xcd8-ukd-rpf1-lxor-tapf-nopad-vmi6-kprd-pp5-ppbd-psf3-fbse-wave64": dict(
            tile_m=256,
            tile_n=128,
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
        "t128x64x32-w4x1-a16x16x16-v8x8x8-mem-cshuffle-grp-xcd8-ukd-rpf1-lxor-kprd-uxh4-prio1-lxrk-xws-eqx4-mb32-xsm-fxd2016-wave64": dict(
            tile_m=128,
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
            rpf_setprio=1,
            uniform_k_decode=True,
            reg_prefetch=1,
            xcd_remap=8,
            lds_xor=True,
            lds_xor_rowkey=True,
            xh_wait_smem=True,
            epi_quad_xpose=4,
            m_band=32,
            xh_stride_m=True,
            fxh_dma=2016,
        ),
        "t128x192x64-w2x4-a16x16x16-v8x8x8-mem-cshuffle-grp-sk2-ukd-rpf1-lxor-tapf-nopad-vmi6-kprd-pp5-ppbd-psf3-fbse-sdet3": dict(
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
            lds_xor=True,
            uk_tap_fast=True,
            rpf_pingpong=5,
            pp_b_double=True,
            pp_split_fetch=3,
            fb_skip_empty=True,
            warp_m=2,
            split_k=2,
            split_det=3,
        ),
        "t128x64x32-w2x2-a16x16x16-v8x8x8-mem-cshuffle-grp-xcd8-ukd-rpf1-lxor-kprd-uxh4-prio1-lxrk-xws-eqx4-mb32-xsm-fxd1-wave64": dict(
            tile_m=128,
            tile_k=32,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            lds_kpack_read=True,
            uk_xhalo=4,
            rpf_setprio=1,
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
        "t256x64x32-w4x1-a16x16x16-v8x8x8-mem-cshuffle-grp-xcd8-ukd-rpf1-lxor-kprd-uxh4-prio1-lxrk-xws-eqx4-mb32-xsm-fxd1-wave64": dict(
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
            rpf_setprio=1,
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
    },
    "dgrad": {
        "t256x96x32-w4x2-a16x16x16-v8x8x8-xcd8-lxor-tapk-tpf1-bkp4-mch2-bpp4-pps5-ppe0-pbs3-elb-pbx8-pbo2-bpd": dict(
            tile_m=256,
            tile_n=96,
            tile_k=32,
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
            cshuffle_m_chunks=2,
            lds_xor=True,
            tapk_pingpong=4,
            tapk_pp_sched=5,
            tapk_pp_bslab=3,
            pp_boxes=8,
            warp_n=2,
            tapk_pp_epi=0,
            pp_box_order=2,
            b_kp_pad=1,
        ),
        "t256x192x32-w4x2-a16x16x16-v8x8x8-xcd8-lxor-tapk-tpf1-bkp4-mch2-bpp4-pps5-ppe0-pbs3-elb-pbx8-pbo2-bpd": dict(
            tile_m=256,
            tile_n=192,
            tile_k=32,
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
            cshuffle_m_chunks=2,
            lds_xor=True,
            tapk_pingpong=4,
            tapk_pp_sched=5,
            tapk_pp_bslab=3,
            pp_boxes=8,
            warp_n=2,
            tapk_pp_epi=0,
            pp_box_order=2,
            b_kp_pad=1,
        ),
        "t192x192x32-w4x2-a16x16x16-v8x8x8-xcd8-lxor-tapk-tpf1-bkp4-mch3-bpp4-pps5-ppe0-pbs3-elb-pbx8-pbo2-bpd": dict(
            tile_m=192,
            tile_n=192,
            tile_k=32,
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
            cshuffle_m_chunks=3,
            lds_xor=True,
            tapk_pingpong=4,
            tapk_pp_sched=5,
            tapk_pp_bslab=3,
            pp_boxes=8,
            warp_n=2,
            tapk_pp_epi=0,
            pp_box_order=2,
            b_kp_pad=1,
        ),
        "t128x128x64-w4x2-a16x16x16-v8x8x8-sk8-xcd8-lxor-tapk-tpf1-bkp4-bpp4-pps2-elb-pbx77-pbc304-pbo1-pbd1-pbw": dict(
            tile_m=128,
            warp_m=4,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            lds_k_pad=0,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            split_k=8,
            tap_outer_k=True,
            tapk_prefetch=1,
            b_kpack=4,
            xcd_remap=8,
            epi_lds_barriers=True,
            lds_xor=True,
            tapk_pingpong=4,
            tapk_pp_sched=2,
            pp_boxes=77,
            pp_box_order=1,
            tile_n=128,
            warp_n=2,
            pp_box_det=1,
            pp_box_ws=1,
            pp_box_cus=304,
        ),
        "t128x192x64-w2x4-a16x16x16-v8x8x8-sk8-xcd8-lxor-tapk-tpf1-bkp4-bpp4-pps2-elb-pbx77-pbc608-pbo1-pbd1-pbw": dict(
            tile_m=128,
            warp_m=2,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            lds_k_pad=0,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            split_k=8,
            tap_outer_k=True,
            tapk_prefetch=1,
            b_kpack=4,
            xcd_remap=8,
            epi_lds_barriers=True,
            lds_xor=True,
            tapk_pingpong=4,
            tapk_pp_sched=2,
            pp_boxes=77,
            pp_box_order=1,
            tile_n=192,
            warp_n=4,
            pp_box_det=1,
            pp_box_ws=1,
            pp_box_cus=608,
        ),
        "t128x128x64-w2x4-a16x16x16-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-xcd8-lxor-tapk-tpf1-bkp4-bpp4-pps2-ppe2-pbs3-elb-pbx77-pbo2-msg1024-wave64": dict(
            tile_m=128,
            tile_n=128,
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
            tapk_pp_sched=2,
            tapk_pp_epi=2,
            tapk_pp_bslab=3,
            pp_boxes=77,
            pp_box_order=2,
        ),
        "t128x64x64-w4x2-a16x16x16-v8x8x8-sk8-xcd8-lxor-tapk-tpf1-bkp4-bpp4-pps2-elb-pbx77-pbc304-pbo1-pbd1-pbw": dict(
            tile_m=128,
            warp_m=4,
            warp_tile_m=16,
            warp_tile_n=16,
            epilogue="cshuffle",
            lds_k_pad=0,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            split_k=8,
            tap_outer_k=True,
            tapk_prefetch=1,
            b_kpack=4,
            xcd_remap=8,
            epi_lds_barriers=True,
            lds_xor=True,
            tapk_pingpong=4,
            tapk_pp_sched=2,
            pp_boxes=77,
            pp_box_order=1,
            tile_n=64,
            warp_n=2,
            pp_box_det=1,
            pp_box_ws=1,
            pp_box_cus=304,
        ),
    },
    "wgrad": {
        "t192x256x32-w2x4-a16x16x16-v8x8x1-mem-default-grp-kpad4-sk2-2stage-wsr16-pfr1-kp2-kpr-xcd8-sepa2-wss1-wpl4": dict(
            tile_m=192,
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
            warp_m=2,
            ws_replicas=16,
            lds_kp_pad=1,
        ),
    },
}

LABELS = {
    direction: tuple(
        f"{_wan.LABEL_PREFIX}{direction}-{body}{_wan.LABEL_SUFFIX}" for body in cells
    )
    for direction, cells in CELLS.items()
}


@dataclass(frozen=True)
class Gfx942Conv3dWanDenseAotSpec:
    """One instance; ``dtype`` .. ``layout`` restate the label."""

    instance_id: str
    dtype: str = "bf16"
    wave_size: int = 64
    layout: str = "NHWC"

    @property
    def direction(self) -> str:
        return self.instance_id[len(_wan.LABEL_PREFIX) :].partition("-")[0]

    @property
    def fold_slabs(self) -> tuple[int, ...]:
        """The slab counts of the instance's folds; (0,) for the backward-data slot fold."""
        if "-pbd1-" in self.instance_id:
            return (0,)
        two_stage = "-2stage-" in self.instance_id or "-sdet3-" in self.instance_id
        return FOLD_SLABS if two_stage else ()

    def kernel_spec(self):
        """The emitter's spec on the direction's stand-in problem."""
        direction = self.direction
        if self.instance_id not in LABELS.get(direction, ()):
            raise ValueError(f"not a gfx942 3-D label: {self.instance_id}")
        prefix = f"{_wan.LABEL_PREFIX}{direction}-"
        body = self.instance_id[len(prefix) : -len(_wan.LABEL_SUFFIX)]
        emitter, spec_type = {
            "fwd": (_fwd, _fwd.ImplicitGemmConvSpec),
            "dgrad": (_dgrad, _dgrad.DgradConvSpec),
            "wgrad": (_wgrad, _wgrad.WgradConvSpec),
        }[direction]
        return spec_type(
            problem=emitter.ConvProblem(**_wan._PROBLEMS[direction]),
            data=emitter.ConvDataSpec(self.dtype, self.dtype, self.dtype),
            **CELLS[direction][body],
        )


def supports_gfx942_conv3d_wan_dense_aot(
    spec: Gfx942Conv3dWanDenseAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack predicate of the builders below."""
    if arch != _ARCH:
        return False, f"arch {arch} is not {_ARCH}"
    if not isinstance(spec, Gfx942Conv3dWanDenseAotSpec):
        return False, "expected Gfx942Conv3dWanDenseAotSpec"
    if spec != Gfx942Conv3dWanDenseAotSpec(spec.instance_id):
        return False, "fields differ from the label's"
    try:
        spec.kernel_spec()
    except (TypeError, ValueError) as e:
        return False, str(e)
    return True, "ok"


def _supports_fold(slabs: int):
    def supports(
        spec: Gfx942Conv3dWanDenseAotSpec, *, arch: str = _ARCH
    ) -> tuple[bool, str]:
        """hkp_pack predicate of the fold builder of the same name."""
        ok, why = supports_gfx942_conv3d_wan_dense_aot(spec, arch=arch)
        if ok and slabs not in spec.fold_slabs:
            return False, f"{spec.instance_id} has no such fold"
        return ok, why

    return supports


supports_gfx942_conv3d_wan_dense_aot_fold = _supports_fold(0)
supports_gfx942_conv3d_wan_dense_aot_fold2 = _supports_fold(2)
supports_gfx942_conv3d_wan_dense_aot_fold3 = _supports_fold(3)
supports_gfx942_conv3d_wan_dense_aot_fold4 = _supports_fold(4)
supports_gfx942_conv3d_wan_dense_aot_fold5 = _supports_fold(5)
supports_gfx942_conv3d_wan_dense_aot_fold6 = _supports_fold(6)
supports_gfx942_conv3d_wan_dense_aot_fold7 = _supports_fold(7)
supports_gfx942_conv3d_wan_dense_aot_fold8 = _supports_fold(8)


def _digest(spec: Gfx942Conv3dWanDenseAotSpec) -> str:
    """The digest of a valid instance, for its symbols."""
    require_packaged_flavor(_wan._ENGINES[spec.direction], _cbf.PACKAGED_LLVM_FLAVOR)
    return hashlib.sha1(spec.instance_id.encode(), usedforsecurity=False).hexdigest()[
        :24
    ]


def build_gfx942_conv3d_wan_dense_aot(
    spec: Gfx942Conv3dWanDenseAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The instance's convolution kernel, under a symbol unique per instance."""
    ok, why = supports_gfx942_conv3d_wan_dense_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid 3-D instance: {why}")
    build = {
        "fwd": _fwd.build_implicit_gemm_conv,
        "dgrad": _dgrad.build_implicit_gemm_conv_dgrad,
        "wgrad": _wgrad.build_implicit_gemm_conv_wgrad,
    }[spec.direction]
    return dataclasses.replace(
        build(spec.kernel_spec(), arch=arch),
        name=f"hkp_conv3d_wan_{spec.direction}_{arch}_{_digest(spec)}",
    )


def _build_fold(spec: Gfx942Conv3dWanDenseAotSpec, slabs: int, arch: str) -> KernelDef:
    ok, why = _supports_fold(slabs)(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid 3-D fold: {why}")
    if slabs == 0:
        kernel = build_dgrad_box_fold(fold_spec_for(spec.kernel_spec()))
        name = "boxfold"
    else:
        # The slabs hold the output matrix, M x K of a forward or K x 27 C of a gradient
        # launch: the fold reads both extents from its kernargs.
        kernel = build_conv_wgrad_workspace_reduce(
            WgradReduceSpec(
                problem=_wgrad.ConvProblem(**{**_wan._PROBLEMS["wgrad"], "groups": 1}),
                dtype_d=spec.dtype,
                ws_replicas=slabs,
                vec=4,
            )
        )
        name = f"fold{slabs}"
    return dataclasses.replace(
        kernel, name=f"hkp_conv3d_wan_{name}_{arch}_{_digest(spec)}"
    )


def build_gfx942_conv3d_wan_dense_aot_fold(
    spec: Gfx942Conv3dWanDenseAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The fold of the backward-data slots."""
    return _build_fold(spec, 0, arch)


def build_gfx942_conv3d_wan_dense_aot_fold2(
    spec: Gfx942Conv3dWanDenseAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The fold of a launch that reached two slabs."""
    return _build_fold(spec, 2, arch)


def build_gfx942_conv3d_wan_dense_aot_fold3(
    spec: Gfx942Conv3dWanDenseAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The fold of a launch that reached three slabs."""
    return _build_fold(spec, 3, arch)


def build_gfx942_conv3d_wan_dense_aot_fold4(
    spec: Gfx942Conv3dWanDenseAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The fold of a launch that reached four slabs."""
    return _build_fold(spec, 4, arch)


def build_gfx942_conv3d_wan_dense_aot_fold5(
    spec: Gfx942Conv3dWanDenseAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The fold of a launch that reached five slabs."""
    return _build_fold(spec, 5, arch)


def build_gfx942_conv3d_wan_dense_aot_fold6(
    spec: Gfx942Conv3dWanDenseAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The fold of a launch that reached six slabs."""
    return _build_fold(spec, 6, arch)


def build_gfx942_conv3d_wan_dense_aot_fold7(
    spec: Gfx942Conv3dWanDenseAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The fold of a launch that reached seven slabs."""
    return _build_fold(spec, 7, arch)


def build_gfx942_conv3d_wan_dense_aot_fold8(
    spec: Gfx942Conv3dWanDenseAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The fold of a launch that reached eight slabs."""
    return _build_fold(spec, 8, arch)
