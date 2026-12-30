# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""3-D (NDHWC) implicit-GEMM forward instances of the gfx950 fwd AOT engine.

One launch per call: rocKE's implicit-GEMM kernel on a 3-D problem with the filter
baked in (``ImplicitGemmConvSpec.fixed_filter``). The reduction runs over every filter
tap and input channel at once, which suits few input channels (3x3x3 taps of 16).

An instance is its label (``instance_id``): :data:`LABEL_PREFIX`, the input channels,
the tile, the wave grid and the toolchain suffix. The engine
(``packs/Conv3dIgGeometry.hpp``) parses the same label for the launch plan.
:data:`LABELS` is the shipped catalog; the descriptors are written by
``projects/hipdnn/tools/IngestorGenerator/tools/make_conv3d_fixed_filter_ig_kdp.py``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from dataclasses import dataclass

from builders.common import convolution_backward_filter as _cbf
from builders.common._conv_aot_common import require_packaged_flavor
from kernels.common.conv_implicit_gemm import (
    ConvDataSpec,
    ConvProblem,
    ImplicitGemmConvSpec,
    build_implicit_gemm_conv,
    is_valid_spec,
)
from rocke.core.ir import KernelDef

_ARCH = "gfx950"
_ENGINE = "hipkernel:Gfx950ConvFwdAot"
_WAVE_SIZE = 64
#: What every label is built for: a bf16 3x3x3 filter, no padding.
FILTER = (3, 3, 3)
LABEL_PREFIX = "fwd3d-implicit_gemm-bf16-3d-f3x3x3-p0x0x0-s1x1x1-d1x1x1-"
LABEL_SUFFIX = f"-a32x32x16-wave{_WAVE_SIZE}-{_ARCH}-{_cbf.PACKAGED_LLVM_FLAVOR}"
_BODY = re.compile(r"c(\d+)k0-t(\d+)x(\d+)x(\d+)-w(\d+)x(\d+)")

#: 16 input channels: 64 or 128 output pixels x 64 output channels per block.
LABELS = tuple(
    LABEL_PREFIX + body + LABEL_SUFFIX
    for body in ("c16k0-t64x64x64-w2x2", "c16k0-t128x64x64-w4x2")
)


@dataclass(frozen=True)
class Gfx950Conv3dIgAotSpec:
    """One 3-D forward instance; ``dtype`` .. ``layout`` restate the label."""

    instance_id: str
    dtype: str = "bf16"
    wave_size: int = _WAVE_SIZE
    layout: str = "NHWC"

    def igemm_spec(self) -> ImplicitGemmConvSpec:
        """The kernel's spec on a stand-in problem (the binary bakes only the filter,
        the input channels and the dtype)."""
        label = self.instance_id
        body = (
            _BODY.fullmatch(label[len(LABEL_PREFIX) : -len(LABEL_SUFFIX)])
            if label.startswith(LABEL_PREFIX) and label.endswith(LABEL_SUFFIX)
            else None
        )
        if body is None:
            raise ValueError(f"not a gfx950 3-D implicit-GEMM label: {label}")
        c, tile_m, tile_n, tile_k, warp_m, warp_n = map(int, body.groups())
        z, y, x = FILTER
        problem = ConvProblem(
            N=1,
            Di=3,
            Hi=42,
            Wi=42,
            C=c,
            K=384,
            Z=z,
            Y=y,
            X=x,
            sD=1,
            pD=0,
            dD=1,
        )
        return ImplicitGemmConvSpec(
            problem=problem,
            name="rocke_implicit_gemm_fwd_3d",
            data=ConvDataSpec(self.dtype, self.dtype, self.dtype),
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            warp_m=warp_m,
            warp_n=warp_n,
            warp_tile_m=32,
            warp_tile_n=32,
            warp_tile_k=16,
            epilogue="cshuffle",
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            cshuffle_no_alias=True,
            prefetch_global_regs=True,
            fixed_filter=True,
        )


def _reason(spec: Gfx950Conv3dIgAotSpec, arch: str) -> str:
    if arch != _ARCH:
        return f"arch {arch} is not {_ARCH}"
    if not isinstance(spec, Gfx950Conv3dIgAotSpec):
        return "expected Gfx950Conv3dIgAotSpec"
    if spec != Gfx950Conv3dIgAotSpec(spec.instance_id):
        return "fields differ from the label's"
    try:
        igemm = spec.igemm_spec()
    except (TypeError, ValueError) as e:
        return str(e)
    if igemm.problem.C % 8:
        return "the input is loaded in runs of 8 channels"
    ok, why = is_valid_spec(igemm, arch)
    return "" if ok else why


def supports_gfx950_conv3d_ig_aot(
    spec: Gfx950Conv3dIgAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack predicate of :func:`build_gfx950_conv3d_ig_aot`."""
    why = _reason(spec, arch)
    return (not why), (why or "ok")


def build_gfx950_conv3d_ig_aot(
    spec: Gfx950Conv3dIgAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The instance's kernel, under a symbol unique per instance."""
    why = _reason(spec, arch)
    if why:
        raise ValueError(f"invalid 3-D implicit-GEMM instance: {why}")
    require_packaged_flavor(_ENGINE, _cbf.PACKAGED_LLVM_FLAVOR)
    kernel = build_implicit_gemm_conv(spec.igemm_spec(), arch=arch)
    digest = hashlib.sha1(spec.instance_id.encode(), usedforsecurity=False).hexdigest()
    return dataclasses.replace(kernel, name=f"hkp_conv3d_ig_fwd_{_ARCH}_{digest[:24]}")
