# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""NDHWC bf16 3x3x3 instances of the gfx942 conv AOT engines for three output channels.

The emitter is :mod:`kernels.common.conv3d_few_channels`. An instance is its label
(``instance_id``): :data:`LABEL_PREFIX`, the direction, the emitter's fields and the
toolchain suffix. Every extent of the problem except the channels is a launch argument.
The engines (``packs/Conv3dFewChannelsGeometry.hpp``) parse the same label for the launch
plan; the descriptors are written by
``projects/hipdnn/tools/IngestorGenerator/tools/make_conv3d_few_channels_kdp.py``.

A backward-weight instance has a second launch, the fold of its slabs.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass

from rocke.core.ir import KernelDef

from builders.common import convolution_backward_filter as _cbf
from builders.common._conv_aot_common import require_packaged_flavor
from kernels.common.conv3d_few_channels import (
    FewChannelsSpec,
    build_few_channels,
    build_few_channels_fold,
    is_valid_few_channels_spec,
)

_ARCH = "gfx942"
_ENGINES = {
    "fwd": "hipkernel:Gfx942ConvFwdAot",
    "dgrad": "hipkernel:Gfx942ConvDgradAot",
    "wgrad": "hipkernel:Gfx942ConvWgradAot",
}
_WAVE_SIZE = 64
LABEL_PREFIX = "few3d-"
LABEL_SUFFIX = f"-{_ARCH}-{_cbf.PACKAGED_LLVM_FLAVOR}"

#: The catalog, per direction.
CELLS = {
    "fwd": (FewChannelsSpec("fwd"),),
    "dgrad": (FewChannelsSpec("dgrad"),),
    "wgrad": (FewChannelsSpec("wgrad"),),
}


def label(spec: FewChannelsSpec) -> str:
    return (
        f"{LABEL_PREFIX}{spec.direction}-c{spec.channels}-w{spec.waves}"
        f"-b{spec.blocks_x}-l{spec.lds_dwords}-x{spec.xcds}{LABEL_SUFFIX}"
    )


_SPECS = {label(spec): spec for cells in CELLS.values() for spec in cells}
LABELS = {
    direction: tuple(label(spec) for spec in cells)
    for direction, cells in CELLS.items()
}


@dataclass(frozen=True)
class Gfx942Conv3dFewChannelsAotSpec:
    """One instance; ``dtype`` .. ``layout`` restate the label."""

    instance_id: str
    dtype: str = "bf16"
    wave_size: int = _WAVE_SIZE
    layout: str = "NHWC"

    def kernel_spec(self) -> FewChannelsSpec:
        if self.instance_id not in _SPECS:
            raise ValueError(f"not a gfx942 few-channels label: {self.instance_id}")
        return _SPECS[self.instance_id]


def supports_gfx942_conv3d_few_channels_aot(
    spec: Gfx942Conv3dFewChannelsAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack predicate of the convolution builder."""
    if not isinstance(spec, Gfx942Conv3dFewChannelsAotSpec):
        return False, "expected Gfx942Conv3dFewChannelsAotSpec"
    if spec != Gfx942Conv3dFewChannelsAotSpec(spec.instance_id):
        return False, "fields differ from the label's"
    try:
        return is_valid_few_channels_spec(spec.kernel_spec(), arch)
    except ValueError as e:
        return False, str(e)


def supports_gfx942_conv3d_few_channels_aot_fold(
    spec: Gfx942Conv3dFewChannelsAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack predicate of the fold builder."""
    ok, why = supports_gfx942_conv3d_few_channels_aot(spec, arch=arch)
    if ok and spec.kernel_spec().direction != "wgrad":
        return False, f"{spec.instance_id} has no fold"
    return ok, why


def _named(
    spec: Gfx942Conv3dFewChannelsAotSpec, kernel: KernelDef, kind: str, arch: str
) -> KernelDef:
    """``kernel`` under a symbol unique per instance."""
    direction = spec.kernel_spec().direction
    require_packaged_flavor(_ENGINES[direction], _cbf.PACKAGED_LLVM_FLAVOR)
    digest = hashlib.sha1(spec.instance_id.encode(), usedforsecurity=False)
    return dataclasses.replace(
        kernel,
        name=f"hkp_conv3d_few_{kind}_{arch}_{digest.hexdigest()[:24]}",
    )


def build_gfx942_conv3d_few_channels_aot(
    spec: Gfx942Conv3dFewChannelsAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The instance's convolution kernel."""
    ok, why = supports_gfx942_conv3d_few_channels_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid few-channels instance: {why}")
    cell = spec.kernel_spec()
    return _named(spec, build_few_channels(cell, arch=arch), cell.direction, arch)


def build_gfx942_conv3d_few_channels_aot_fold(
    spec: Gfx942Conv3dFewChannelsAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The fold of a backward-weight instance's slabs."""
    ok, why = supports_gfx942_conv3d_few_channels_aot_fold(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid few-channels fold: {why}")
    fold = build_few_channels_fold(spec.kernel_spec(), arch=arch)
    return _named(spec, fold, "fold", arch)
