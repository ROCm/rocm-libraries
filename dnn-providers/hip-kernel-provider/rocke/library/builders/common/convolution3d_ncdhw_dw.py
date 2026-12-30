# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native-NCDHW depthwise 3-D conv instances of the gfx950 and gfx942 conv
AOT engines.

One instance is one :class:`~kernels.common.conv3d_direct_ncdhw_dw.DirectNcdhwDwSpec`
without its problem extents (which the kernel reads as kernargs). Its
``instance_id`` holds everything the build and the engine's launch read::

    conv3d_dw-<dir>-<dtype>-f3x3x3-s1x1x1-p1x1x1-t<D>x<H>x<W>-b<d>x<r>x<v>-pl<P>[-sz][-pf]

``ConvDw3dGeometry.hpp`` parses the same string.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from kernels.common.conv3d_direct_ncdhw_dw import (
    Conv3dDwProblem,
    DirectNcdhwDwSpec,
    build_direct_conv3d_ncdhw_dw,
    is_valid_direct_ncdhw_dw_spec,
)
from rocke.core.ir import KernelDef

_ARCH = "gfx950"
_ARCHS = (_ARCH, "gfx942")
_ID = re.compile(
    r"conv3d_dw-(fwd|dgrad|wgrad)-(fp16|bf16)"
    r"-f(\d+)x(\d+)x(\d+)-s(\d+)x(\d+)x(\d+)-p(\d+)x(\d+)x(\d+)"
    r"-t(\d+)x(\d+)x(\d+)-b(\d+)x(\d+)x(\d+)-pl(\d+)(-sz)?(-pf)?"
)

#: The catalog of the gfx942 engines; the descriptors are written by
#: ``projects/hipdnn/tools/IngestorGenerator/tools/make_conv3d_dw_ncdhw_kdp.py``.
INSTANCES_GFX942 = (
    "conv3d_dw-fwd-fp16-f3x3x3-s1x1x1-p1x1x1-t16x4x32-b1x2x4-pl1",
    "conv3d_dw-fwd-fp16-f3x3x3-s1x1x1-p1x1x1-t16x4x16-b1x1x4-pl1",
    "conv3d_dw-fwd-fp16-f3x3x3-s1x1x1-p1x1x1-t8x4x8-b1x1x4-pl1",
    "conv3d_dw-fwd-fp16-f3x3x3-s1x1x1-p1x1x1-t4x16x16-b1x1x8-pl1",
    "conv3d_dw-fwd-fp16-f3x3x3-s2x2x2-p1x1x1-t16x2x16-b1x1x4-pl1",
    "conv3d_dw-fwd-fp16-f3x3x3-s2x2x2-p1x1x1-t8x4x8-b1x1x4-pl1",
    "conv3d_dw-fwd-fp16-f3x3x3-s2x2x2-p1x1x1-t4x16x16-b1x1x4-pl1",
    "conv3d_dw-fwd-fp16-f3x3x3-s2x2x2-p1x1x1-t4x8x8-b1x1x4-pl1",
    "conv3d_dw-dgrad-fp16-f3x3x3-s1x1x1-p1x1x1-t16x16x16-b2x1x4-pl1",
    "conv3d_dw-dgrad-fp16-f3x3x3-s1x1x1-p1x1x1-t16x4x32-b1x1x8-pl1",
    "conv3d_dw-dgrad-fp16-f3x3x3-s1x1x1-p1x1x1-t8x8x8-b1x1x4-pl1",
    "conv3d_dw-dgrad-fp16-f3x3x3-s1x1x1-p1x1x1-t8x4x16-b1x1x4-pl1",
    "conv3d_dw-dgrad-fp16-f3x3x3-s1x1x1-p1x1x1-t4x2x16-b1x1x4-pl2",
    "conv3d_dw-dgrad-fp16-f3x3x3-s2x2x2-p1x1x1-t8x16x16-b2x2x8-pl4",
    "conv3d_dw-dgrad-fp16-f3x3x3-s2x2x2-p1x1x1-t8x4x32-b2x2x8-pl4",
    "conv3d_dw-dgrad-fp16-f3x3x3-s2x2x2-p1x1x1-t4x16x16-b2x2x8-pl4",
    "conv3d_dw-wgrad-fp16-f3x3x3-s1x1x1-p1x1x1-t16x16x32-b1x2x4-pl1-sz-pf",
    "conv3d_dw-wgrad-fp16-f3x3x3-s1x1x1-p1x1x1-t8x16x16-b2x2x4-pl2-sz",
    "conv3d_dw-wgrad-fp16-f3x3x3-s1x1x1-p1x1x1-t8x8x8-b1x1x4-pl2-sz",
    "conv3d_dw-wgrad-fp16-f3x3x3-s1x1x1-p1x1x1-t2x8x8-b1x1x4-pl2-sz",
    "conv3d_dw-wgrad-fp16-f3x3x3-s2x2x2-p1x1x1-t4x8x8-b1x1x4-pl2-sz",
    "conv3d_dw-wgrad-fp16-f3x3x3-s2x2x2-p1x1x1-t4x4x8-b1x1x4-pl2-sz",
    "conv3d_dw-wgrad-fp16-f3x3x3-s2x2x2-p1x1x1-t2x16x16-b1x1x4-pl2-sz",
    "conv3d_dw-wgrad-fp16-f3x3x3-s2x2x2-p1x1x1-t2x4x16-b1x1x4-pl2-sz",
)


@dataclass(frozen=True)
class Gfx950Conv3dDwAotSpec:
    """One depthwise 3-D instance; ``dtype`` and ``wave_size`` restate what the
    engine's matcher reads and must agree with ``instance_id``."""

    instance_id: str
    dtype: str = "fp16"
    wave_size: int = 64

    def kernel_spec(self) -> DirectNcdhwDwSpec:
        """The kernel spec, on a probe problem no emitted code depends on."""
        m = _ID.fullmatch(self.instance_id)
        if m is None:
            raise ValueError(f"not a conv3d_dw instance id: {self.instance_id!r}")
        direction, dtype = m.group(1), m.group(2)
        v = [int(g) for g in m.groups()[2:18]]
        filt, stride, pad = tuple(v[0:3]), tuple(v[3:6]), tuple(v[6:9])
        extents = [k + 8 * s for k, s in zip(filt, stride)]
        return DirectNcdhwDwSpec(
            problem=Conv3dDwProblem(2, 8, *extents, filt, stride, pad, dtype),
            direction=direction,
            tile_d=v[9],
            tile_h=v[10],
            tile_w=v[11],
            deps=v[12],
            rows=v[13],
            vec=v[14],
            planes=v[15],
            split_z=m.group(19) is not None,
            prefetch=m.group(20) is not None,
            wave_size=self.wave_size,
        )


def conv3d_dw_instance_id(spec: DirectNcdhwDwSpec) -> str:
    """The ``instance_id`` of a kernel spec."""

    def j(v) -> str:
        return "x".join(str(i) for i in v)

    p = spec.problem
    return (
        f"conv3d_dw-{spec.direction}-{p.dtype}-f{j(p.filt)}-s{j(p.stride)}-p{j(p.pad)}"
        f"-t{spec.tile_d}x{spec.tile_h}x{spec.tile_w}"
        f"-b{spec.deps}x{spec.rows}x{spec.vec}-pl{spec.planes}"
        + ("-sz" if spec.split_z else "")
        + ("-pf" if spec.prefetch else "")
    )


def supports_gfx950_conv3d_ncdhw_dw_aot(
    spec: Gfx950Conv3dDwAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv3d_ncdhw_dw_aot`."""
    if arch not in _ARCHS:
        return False, f"conv3d_dw instances are not packaged for {arch!r}"
    try:
        kernel_spec = spec.kernel_spec()
    except ValueError as exc:
        return False, str(exc)
    if kernel_spec.problem.dtype != spec.dtype:
        return False, f"dtype {spec.dtype!r} disagrees with the instance id"
    return is_valid_direct_ncdhw_dw_spec(kernel_spec, arch)


def build_gfx950_conv3d_ncdhw_dw_aot(
    spec: Gfx950Conv3dDwAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The kernel of a depthwise 3-D instance."""
    ok, why = supports_gfx950_conv3d_ncdhw_dw_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid conv3d_dw instance: {why}")
    return build_direct_conv3d_ncdhw_dw(spec.kernel_spec(), arch)
