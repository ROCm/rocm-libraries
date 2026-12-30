# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""3-D (NDHWC) dense forward and backward-data instances of the gfx950 conv AOT engines.

One kernel serves both directions (``kernels/common/conv_direct3d_rr_mfma.py``): a
backward-data problem runs as the forward convolution of dY with padding 2 and the
flipped, channel-swapped filter. An instance is a sequence of launches:

* ``stack`` (``zs`` instances): the depth taps of few input channels as channels;
* ``fmt``: the filter in the kernel's stream order;
* ``conv``: the convolution, or with ``split`` > 1 its fp32 partial sums;
* ``fold`` (``split`` > 1): the sum of the partials.

An instance is its label (``instance_id``): :data:`LABEL_PREFIX`, the direction, the
knobs of ``Rr3dSpec`` and the toolchain suffix. The engines
(``packs/Conv3dDenseGeometry.hpp``) parse the same label for the launch plan.
:data:`LABELS` is the shipped catalog; the descriptors are written by
``projects/hipdnn/tools/IngestorGenerator/tools/make_conv3d_dense_kdp.py``.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass

from builders.common import convolution_backward_filter as _cbf
from builders.common._conv_aot_common import require_packaged_flavor
from kernels.common import conv_direct3d_rr_mfma as _rr
from kernels.common.conv_direct_nongrouped import (
    DirectSplitReduceSpec,
    build_direct_conv_split_reduce,
)
from rocke.core.ir import KernelDef

_ARCH = "gfx950"
_WAVE_SIZE = 64
LABEL_PREFIX = "conv3d-direct3d_rr_mfma-bf16-3d-f3x3x3-p0x0x0-s1x1x1-d1x1x1-g1-"
LABEL_SUFFIX = f"-wave{_WAVE_SIZE}-{_ARCH}-{_cbf.PACKAGED_LLVM_FLAVOR}"
DIRECTIONS = ("fwd", "dgrad")
ENGINES = {
    "fwd": "hipkernel:Gfx950ConvFwdAot",
    "dgrad": "hipkernel:Gfx950ConvDgradAot",
}
#: Stacked channels of a ``zs`` instance: 3 to 5 input channels.
STACK_CHANNELS = 16

_INT_KNOBS = ("kw16", "wp", "split")
_FLAG_KNOBS = ("k4w", "chunk", "c32", "k_small", "k1w", "zs")

_KNOBS = (
    # K a multiple of 128.
    "fwd-kw16=2-wp=10-k4w=true-chunk=true",
    "fwd-kw16=2-wp=10-split=2-k4w=true-chunk=true",
    "fwd-kw16=2-wp=10-split=6-k4w=true-chunk=true",
    "fwd-kw16=2-wp=9-split=3-k4w=true",
    "fwd-kw16=2-wp=10-k4w=true",
    # K a multiple of 64, of 192.
    "fwd-kw16=2-wp=7",
    "fwd-kw16=2-wp=7-split=6",
    "fwd-kw16=3-wp=7-k4w=true",
    # C an odd multiple of 32: K a multiple of 96, or at most 16.
    "fwd-kw16=3-wp=7-c32=true",
    "fwd-kw16=1-wp=7-c32=true-k_small=true",
    "fwd-kw16=1-wp=8-c32=true-k_small=true",
    "dgrad-kw16=3-wp=7-c32=true",
    "dgrad-kw16=3-wp=8-k4w=true",
    "dgrad-kw16=3-wp=6-k4w=true",
    "dgrad-kw16=2-wp=10-k4w=true",
    "dgrad-kw16=2-wp=7",
    "dgrad-kw16=2-wp=7-split=2",
    # Few layer output channels (an RGB head).
    "dgrad-kw16=3-wp=7-zs=true",
    # 16 layer input channels on small maps.
    "dgrad-kw16=1-wp=5-split=3-k_small=true",
    # At most 16 output channels, one wave along K.
    "fwd-kw16=1-wp=4-c32=true-k_small=true-k1w=true",
    # Fewer rows a tile: more tiles for the maps that leave compute units idle.
    "fwd-kw16=2-wp=6-k4w=true",
    "fwd-kw16=2-wp=5",
    "dgrad-kw16=2-wp=6-k4w=true",
    "dgrad-kw16=2-wp=6",
)
LABELS = tuple(LABEL_PREFIX + k + LABEL_SUFFIX for k in _KNOBS)


@dataclass(frozen=True)
class Gfx950Conv3dDenseAotSpec:
    """One 3-D dense instance; ``dtype`` .. ``kernel_family`` restate the label."""

    instance_id: str
    dtype: str = "bf16"
    wave_size: int = _WAVE_SIZE
    layout: str = "NHWC"
    kernel_family: int = _cbf.KERNEL_FAMILY_DIRECT

    def parts(self) -> dict:
        """The label's direction and knobs."""
        label = self.instance_id
        if not (label.startswith(LABEL_PREFIX) and label.endswith(LABEL_SUFFIX)):
            raise ValueError(f"not a gfx950 3-D dense label: {label}")
        body = label[len(LABEL_PREFIX) : -len(LABEL_SUFFIX)]
        direction, *knobs = body.split("-")
        if direction not in DIRECTIONS:
            raise ValueError(f"unknown direction {direction!r} in {label}")
        out = {"direction": direction}
        for part in knobs:
            name, _, value = part.partition("=")
            if name in out or name not in _INT_KNOBS + _FLAG_KNOBS:
                raise ValueError(f"unknown or repeated knob {name!r} in {label}")
            if name in _FLAG_KNOBS and value != "true":
                raise ValueError(f"flag {name!r} is not true in {label}")
            out[name] = True if name in _FLAG_KNOBS else int(value)
        if not {"kw16", "wp"} <= out.keys():
            raise ValueError(f"kw16 or wp missing in {label}")
        return out

    def rr_spec(self) -> _rr.Rr3dSpec:
        """The kernel's spec on a stand-in problem (the binary bakes only the
        padding and whether the depth taps are stacked)."""
        knobs = self.parts()
        dgrad = knobs.pop("direction") == "dgrad"
        stacked = knobs.pop("zs", False)
        shape = _rr.Rr3dSpec(
            _rr.Rr3dProblem(1, 4, 34, 34, 384, 3, kz=1 if stacked else 3), **knobs
        )
        c = STACK_CHANNELS if stacked else 416 if shape.c32 else 384
        problem = _rr.Rr3dProblem(
            N=1,
            Di=4,
            Hi=34,
            Wi=34,
            C=c,
            K=shape.tk if not shape.k_small else 16 if shape.split > 1 else 3,
            pad=2 if dgrad else 0,
            dtype=self.dtype,
            kz=1 if stacked else 3,
        )
        return dataclasses.replace(shape, problem=problem)

    def launches(self) -> tuple:
        """The instance's launch names, in launch order."""
        q = self.parts()
        head = ("stack",) if q.get("zs") else ()
        tail = ("fold",) if q.get("split", 1) > 1 else ()
        return head + ("fmt", "conv") + tail


def _reason(spec: Gfx950Conv3dDenseAotSpec, arch: str, launch: str) -> str:
    if arch != _ARCH:
        return f"arch {arch} is not {_ARCH}"
    if not isinstance(spec, Gfx950Conv3dDenseAotSpec):
        return "expected Gfx950Conv3dDenseAotSpec"
    if spec != Gfx950Conv3dDenseAotSpec(spec.instance_id):
        return "fields differ from the label's"
    try:
        why = _rr.rr3d_reason(spec.rr_spec(), arch)
        launches = spec.launches()
    except (TypeError, ValueError) as e:
        return str(e)
    if why:
        return why
    return "" if launch in launches else f"the instance has no {launch} launch"


def _supports(launch: str):
    def supports(
        spec: Gfx950Conv3dDenseAotSpec, *, arch: str = _ARCH
    ) -> tuple[bool, str]:
        why = _reason(spec, arch, launch)
        return (not why), (why or "ok")

    supports.__doc__ = f"hkp_pack predicate of the ``{launch}`` launch's builder."
    return supports


supports_gfx950_conv3d_dense_aot = _supports("conv")
supports_gfx950_conv3d_dense_aot_fmt = _supports("fmt")
supports_gfx950_conv3d_dense_aot_stack = _supports("stack")
supports_gfx950_conv3d_dense_aot_fold = _supports("fold")


def _checked(
    spec: Gfx950Conv3dDenseAotSpec, arch: str, launch: str
) -> tuple[_rr.Rr3dSpec, bool]:
    """The kernel spec and whether it is a dgrad's; raises on a refused one."""
    why = _reason(spec, arch, launch)
    if why:
        raise ValueError(f"invalid 3-D dense instance: {why}")
    direction = spec.parts()["direction"]
    require_packaged_flavor(ENGINES[direction], _cbf.PACKAGED_LLVM_FLAVOR)
    return spec.rr_spec(), direction == "dgrad"


def _named(kernel: KernelDef, spec: Gfx950Conv3dDenseAotSpec, launch: str) -> KernelDef:
    """``kernel`` under a symbol unique per instance and launch."""
    digest = hashlib.sha1(
        f"{spec.instance_id}|{launch}".encode(), usedforsecurity=False
    ).hexdigest()
    return dataclasses.replace(
        kernel, name=f"hkp_conv3d_dense_{launch}_{_ARCH}_{digest[:24]}"
    )


def build_gfx950_conv3d_dense_aot(
    spec: Gfx950Conv3dDenseAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The instance's convolution kernel."""
    rr, _dgrad = _checked(spec, arch, "conv")
    return _named(_rr.build_rr3d(rr, arch=arch), spec, "conv")


def build_gfx950_conv3d_dense_aot_fmt(
    spec: Gfx950Conv3dDenseAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The instance's weight format."""
    rr, dgrad = _checked(spec, arch, "fmt")
    stacked = rr.problem.kz == 1  # a filter of few workgroups
    fmt = _rr.Rr3dWfmtSpec(
        spec.dtype, rr.kw16, rr.nwk, dgrad, stacked, per=1 if stacked else 4
    )
    return _named(_rr.build_rr3d_wfmt(fmt, arch=arch), spec, "fmt")


def build_gfx950_conv3d_dense_aot_stack(
    spec: Gfx950Conv3dDenseAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The depth-tap stacking of a ``zs`` instance."""
    rr, _dgrad = _checked(spec, arch, "stack")
    stack = _rr.Rr3dZstackSpec(spec.dtype, rr.problem.pad, STACK_CHANNELS)
    return _named(_rr.build_rr3d_zstack(stack, arch=arch), spec, "stack")


def build_gfx950_conv3d_dense_aot_fold(
    spec: Gfx950Conv3dDenseAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The sum of a ``split`` instance's partials."""
    rr, _dgrad = _checked(spec, arch, "fold")
    fold = DirectSplitReduceSpec(dtype=spec.dtype, split_c=rr.split)
    return _named(build_direct_conv_split_reduce(fold, arch), spec, "fold")
