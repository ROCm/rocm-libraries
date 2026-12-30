# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Grouped 3x3x3 instances of the gfx950 and gfx942 conv AOT engines that read and write the graph's
own NCDHW tensors: fp16, 4 / 8 / 16 / 32 channels per group, padding 1, stride 1 or 2.

One instance is one :class:`~kernels.common.conv_grouped_ncdhw.GroupedNcdhwSpec` or, for
wgrad, :class:`~kernels.common.conv_grouped_ncdhw_wgrad.GroupedNcdhwWgradSpec`. Its
``instance_id`` holds everything the build and the engine's launch read::

    conv3d_grp-<fwd|dgrad>-fp16-c<cpg>-s<stride>-t<D>x<H>x<W>-w<m>x<n>-np<parts>
    conv3d_grp-wgrad-fp16-c<cpg>-s<stride>-r<runs>x<rows>-p<planes>-w<waves>-sp<splits>

(``sp0``: fp16 dW in place). ``Conv3dGroupedNcdhwGeometry.hpp`` parses the same string.
:data:`INSTANCES` and :data:`INSTANCES_GFX942` are the shipped catalogs; the descriptors are
written by
``projects/hipdnn/tools/IngestorGenerator/tools/make_conv3d_grouped_ncdhw_kdp.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from kernels.common.conv_grouped_ncdhw import (
    GroupedNcdhwSpec,
    build_grouped_ncdhw,
    grouped_ncdhw_reason,
)
from kernels.common.conv_grouped_ncdhw_wgrad import (
    GroupedNcdhwWgradSpec,
    build_grouped_ncdhw_wgrad,
    grouped_ncdhw_wgrad_reason,
)
from rocke.core.ir import KernelDef

_ARCH = "gfx950"
_ARCHS = (_ARCH, "gfx942")
_FORWARD_ID = re.compile(
    r"conv3d_grp-(fwd|dgrad)-(fp16)-c(\d+)-s([12])-t(\d+)x(\d+)x(\d+)-w(\d+)x(\d+)-np(\d+)"
)
_WGRAD_ID = re.compile(
    r"conv3d_grp-(wgrad)-(fp16)-c(\d+)-s([12])-r(\d+)x(\d+)-p(\d+)-w(\d+)-sp(\d+)"
)

INSTANCES = (
    "conv3d_grp-fwd-fp16-c4-s1-t8x7x14-w8x1-np1",
    "conv3d_grp-fwd-fp16-c8-s1-t4x7x14-w4x1-np1",
    "conv3d_grp-fwd-fp16-c8-s2-t8x7x7-w4x1-np1",
    "conv3d_grp-fwd-fp16-c8-s2-t1x7x14-w1x1-np1",
    "conv3d_grp-fwd-fp16-c16-s1-t1x7x7-w1x1-np1",
    "conv3d_grp-fwd-fp16-c16-s2-t1x7x7-w1x1-np1",
    "conv3d_grp-fwd-fp16-c32-s1-t2x4x4-w1x1-np2",
    "conv3d_grp-fwd-fp16-c32-s2-t1x4x4-w1x1-np2",
    "conv3d_grp-dgrad-fp16-c4-s1-t8x7x14-w8x1-np1",
    "conv3d_grp-dgrad-fp16-c8-s1-t4x7x14-w4x1-np1",
    "conv3d_grp-dgrad-fp16-c8-s2-t4x7x14-w4x1-np1",
    "conv3d_grp-dgrad-fp16-c16-s1-t8x4x4-w1x1-np1",
    "conv3d_grp-dgrad-fp16-c16-s2-t2x4x7-w1x1-np1",
    "conv3d_grp-dgrad-fp16-c32-s1-t2x4x4-w1x1-np2",
    "conv3d_grp-dgrad-fp16-c32-s2-t2x4x4-w1x1-np2",
    "conv3d_grp-dgrad-fp16-c32-s2-t1x4x4-w1x1-np2",
    "conv3d_grp-wgrad-fp16-c4-s1-r4x28-p1-w3-sp16",
    "conv3d_grp-wgrad-fp16-c8-s1-r2x14-p1-w5-sp8",
    "conv3d_grp-wgrad-fp16-c8-s2-r2x14-p1-w5-sp8",
    "conv3d_grp-wgrad-fp16-c16-s1-r1x7-p8-w9-sp0",
    "conv3d_grp-wgrad-fp16-c16-s1-r1x7-p1-w3-sp0",
    "conv3d_grp-wgrad-fp16-c16-s2-r1x7-p4-w9-sp0",
    "conv3d_grp-wgrad-fp16-c32-s1-r1x4-p1-w5-sp0",
    "conv3d_grp-wgrad-fp16-c32-s2-r1x4-p4-w9-sp0",
)

#: The catalog of the gfx942 engines.
INSTANCES_GFX942 = (
    "conv3d_grp-fwd-fp16-c4-s1-t8x4x14-w4x1-np1",
    "conv3d_grp-fwd-fp16-c8-s1-t4x7x14-w4x1-np1",
    "conv3d_grp-fwd-fp16-c8-s2-t8x7x7-w4x1-np1",
    "conv3d_grp-fwd-fp16-c8-s2-t1x4x7-w1x1-np1",
    "conv3d_grp-fwd-fp16-c16-s1-t4x4x4-w2x1-np1",
    "conv3d_grp-fwd-fp16-c16-s2-t1x7x7-w2x1-np1",
    "conv3d_grp-fwd-fp16-c32-s1-t2x4x4-w1x1-np2",
    "conv3d_grp-fwd-fp16-c32-s2-t1x4x4-w1x1-np2",
    "conv3d_grp-dgrad-fp16-c4-s1-t8x4x14-w4x1-np1",
    "conv3d_grp-dgrad-fp16-c8-s1-t4x7x14-w4x1-np1",
    "conv3d_grp-dgrad-fp16-c8-s2-t4x7x14-w4x1-np1",
    "conv3d_grp-dgrad-fp16-c16-s1-t8x4x4-w2x1-np1",
    "conv3d_grp-dgrad-fp16-c16-s1-t2x4x4-w1x1-np1",
    "conv3d_grp-dgrad-fp16-c16-s2-t2x4x8-w1x1-np1",
    "conv3d_grp-dgrad-fp16-c32-s1-t2x4x4-w2x1-np2",
    "conv3d_grp-dgrad-fp16-c32-s2-t2x4x4-w1x1-np2",
    "conv3d_grp-wgrad-fp16-c4-s1-r4x28-p1-w3-sp16",
    "conv3d_grp-wgrad-fp16-c8-s1-r2x14-p1-w5-sp8",
    "conv3d_grp-wgrad-fp16-c8-s2-r2x14-p1-w3-sp4",
    "conv3d_grp-wgrad-fp16-c16-s1-r1x7-p4-w9-sp0",
    "conv3d_grp-wgrad-fp16-c16-s1-r1x7-p1-w3-sp0",
    "conv3d_grp-wgrad-fp16-c16-s2-r1x7-p2-w5-sp0",
    "conv3d_grp-wgrad-fp16-c32-s1-r1x4-p1-w5-sp0",
    "conv3d_grp-wgrad-fp16-c32-s2-r1x4-p2-w5-sp0",
)


def direction_of(instance_id: str) -> str:
    return instance_id.split("-")[1]


@dataclass(frozen=True)
class Gfx950Conv3dGroupedNcdhwAotSpec:
    """One instance; ``dtype`` and ``wave_size`` restate what the engine's matcher
    reads and must agree with ``instance_id``."""

    instance_id: str
    dtype: str = "fp16"
    wave_size: int = 64

    def kernel_spec(self) -> "GroupedNcdhwSpec | GroupedNcdhwWgradSpec":
        m = _FORWARD_ID.fullmatch(self.instance_id)
        if m is not None:
            cg, s, d, h, w, wm, wn, parts = map(int, m.groups()[2:])
            return GroupedNcdhwSpec(
                cg, s, m[1] == "dgrad", (d, h, w), (wm, wn), parts, dtype=m[2]
            )
        m = _WGRAD_ID.fullmatch(self.instance_id)
        if m is None:
            raise ValueError(f"not a conv3d_grp instance id: {self.instance_id!r}")
        cg, s, runs, rows, planes, waves, splits = map(int, m.groups()[2:])
        return GroupedNcdhwWgradSpec(
            cg, s, runs, rows, planes, waves, splits > 0, dtype=m[2]
        )

    @property
    def splits(self) -> int:
        """The slabs a wgrad launch wants."""
        m = _WGRAD_ID.fullmatch(self.instance_id)
        return int(m[9]) if m else 0


def supports_gfx950_conv3d_grouped_ncdhw_aot(
    spec: Gfx950Conv3dGroupedNcdhwAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv3d_grouped_ncdhw_aot`."""
    if arch not in _ARCHS:
        return False, f"conv3d_grp instances are not packaged for {arch!r}"
    try:
        kernel = spec.kernel_spec()
    except ValueError as exc:
        return False, str(exc)
    if (kernel.dtype, 64) != (spec.dtype, spec.wave_size):
        return False, "dtype or wave size disagrees with the instance id"
    wgrad = isinstance(kernel, GroupedNcdhwWgradSpec)
    reason = grouped_ncdhw_wgrad_reason if wgrad else grouped_ncdhw_reason
    why = reason(kernel, None, arch)
    return why is None, why or "ok"


def build_gfx950_conv3d_grouped_ncdhw_aot(
    spec: Gfx950Conv3dGroupedNcdhwAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The kernel of one instance."""
    ok, why = supports_gfx950_conv3d_grouped_ncdhw_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid conv3d_grp instance: {why}")
    kernel = spec.kernel_spec()
    if isinstance(kernel, GroupedNcdhwWgradSpec):
        return build_grouped_ncdhw_wgrad(kernel, arch=arch)
    return build_grouped_ncdhw(kernel, arch=arch)
