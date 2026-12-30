# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native-NCDHW implicit-GEMM 1x3x3 instances of the gfx950 and gfx942 conv AOT engines.

One instance is one :class:`~kernels.common.conv_ig2_ncdhw.Ig2NcdhwSpec`: a single
launch on the graph's own tensors. Its ``instance_id`` holds everything the build
and the engine's launch read (``s`` the in-plane stride)::

    conv3d_ig2-<dir>-<dtype>-s<s>-t<rows>x<pixels>x<N>x<channels>-w<m>x<n>-a<atom M>-q<reads>-p<planes>-pg<ahead>

``ConvIg3dSpatialGeometry.hpp`` parses the same string. :data:`INSTANCES` is the
shipped catalog; the descriptors are written by
``projects/hipdnn/tools/IngestorGenerator/tools/make_conv3d_ig_kdp.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from kernels.common.conv_ig2_ncdhw import (
    Ig2NcdhwSpec,
    build_ig2_ncdhw,
    ig2_ncdhw_reason,
)
from rocke.core.ir import KernelDef

_ARCH = "gfx950"
_ARCHS = (_ARCH, "gfx942")
_ID = re.compile(
    r"conv3d_ig2-(fwd|dgrad)-(fp16)-s([12])-t(\d+)x(\d+)x(\d+)x(\d+)"
    r"-w(\d+)x(\d+)-a(16|32)-q(\d+)-p(\d+)-pg(\d+)"
)
_ATOMS = {16: (16, 16, 32), 32: (32, 32, 16)}

INSTANCES = (
    "conv3d_ig2-fwd-fp16-s1-t4x7x16x64-w2x1-a16-q1-p1-pg1",
    "conv3d_ig2-fwd-fp16-s1-t8x28x32x32-w4x1-a16-q4-p1-pg1",
    "conv3d_ig2-fwd-fp16-s1-t8x7x16x64-w2x1-a16-q1-p1-pg1",
    "conv3d_ig2-fwd-fp16-s1-t9x14x32x64-w4x1-a32-q2-p1-pg1",
    "conv3d_ig2-fwd-fp16-s2-t4x7x32x32-w2x1-a16-q2-p1-pg2",
    "conv3d_ig2-fwd-fp16-s2-t7x14x64x32-w1x4-a16-q4-p1-pg1",
    "conv3d_ig2-fwd-fp16-s2-t7x28x128x32-w2x4-a16-q8-p1-pg1",
    "conv3d_ig2-fwd-fp16-s2-t8x7x32x64-w4x1-a16-q2-p1-pg1",
    "conv3d_ig2-dgrad-fp16-s1-t8x7x16x96-w4x1-a16-q1-p1-pg2",
    "conv3d_ig2-dgrad-fp16-s1-t8x28x32x32-w4x1-a16-q4-p1-pg1",
    "conv3d_ig2-dgrad-fp16-s1-t16x7x16x96-w4x1-a16-q1-p2-pg1",
    "conv3d_ig2-dgrad-fp16-s1-t16x7x32x96-w4x1-a16-q1-p2-pg1",
    "conv3d_ig2-dgrad-fp16-s2-t4x7x16x160-w2x1-a16-q1-p1-pg1",
    "conv3d_ig2-dgrad-fp16-s2-t7x28x32x32-w2x2-a16-q4-p1-pg1",
    "conv3d_ig2-dgrad-fp16-s2-t8x7x16x192-w4x1-a16-q1-p1-pg1",
    "conv3d_ig2-dgrad-fp16-s2-t16x7x16x96-w4x1-a16-q1-p2-pg1",
)

#: The gfx942 engines' catalog.
INSTANCES_GFX942 = (
    "conv3d_ig2-fwd-fp16-s1-t8x14x32x64-w4x1-a16-q2-p1-pg1",
    "conv3d_ig2-fwd-fp16-s1-t8x28x64x32-w2x2-a16-q4-p1-pg1",
    "conv3d_ig2-fwd-fp16-s1-t8x7x16x64-w2x1-a16-q1-p1-pg1",
    "conv3d_ig2-fwd-fp16-s1-t8x7x32x64-w4x1-a16-q1-p1-pg1",
    "conv3d_ig2-fwd-fp16-s1-t9x14x64x32-w4x1-a16-q2-p1-pg1",
    "conv3d_ig2-fwd-fp16-s2-t4x14x64x32-w2x2-a16-q4-p1-pg1",
    "conv3d_ig2-fwd-fp16-s2-t4x7x32x32-w2x1-a16-q2-p1-pg1",
    "conv3d_ig2-fwd-fp16-s2-t8x7x64x32-w2x2-a32-q2-p1-pg1",
    "conv3d_ig2-dgrad-fp16-s1-t4x7x16x128-w2x1-a16-q1-p1-pg1",
    "conv3d_ig2-dgrad-fp16-s1-t8x14x16x64-w4x1-a16-q2-p1-pg1",
    "conv3d_ig2-dgrad-fp16-s1-t8x14x32x64-w4x1-a16-q2-p1-pg1",
    "conv3d_ig2-dgrad-fp16-s1-t8x28x64x32-w2x2-a16-q4-p1-pg1",
    "conv3d_ig2-dgrad-fp16-s1-t8x7x16x64-w2x1-a16-q1-p1-pg1",
    "conv3d_ig2-dgrad-fp16-s1-t9x28x32x32-w4x1-a16-q4-p1-pg1",
    "conv3d_ig2-dgrad-fp16-s2-t14x14x16x32-w2x1-a16-q2-p1-pg1",
    "conv3d_ig2-dgrad-fp16-s2-t8x7x16x64-w2x1-a16-q1-p1-pg1",
)


@dataclass(frozen=True)
class Gfx950Conv3dIg2AotSpec:
    """One instance; ``dtype`` and ``wave_size`` restate what the engine's
    matcher reads and must agree with ``instance_id``."""

    instance_id: str
    dtype: str = "fp16"
    wave_size: int = 64

    def kernel_spec(self) -> Ig2NcdhwSpec:
        m = _ID.fullmatch(self.instance_id)
        if m is None:
            raise ValueError(f"not a conv3d_ig2 instance id: {self.instance_id!r}")
        stride, rt, ct, tn, ck, wm, wn, atom, nq, planes, ahead = map(
            int, m.groups()[2:]
        )
        return Ig2NcdhwSpec(
            dgrad=m.group(1) == "dgrad",
            dtype=m.group(2),
            stride=stride,
            rt=rt,
            ct=ct,
            tile_n=tn,
            ck=ck,
            warp_m=wm,
            warp_n=wn,
            atom=_ATOMS[atom],
            nq=nq,
            planes=planes,
            ahead=ahead,
        )


def supports_gfx950_conv3d_ncdhw_ig2_aot(
    spec: Gfx950Conv3dIg2AotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv3d_ncdhw_ig2_aot`."""
    if arch not in _ARCHS:
        return False, f"conv3d_ig2 instances are not packaged for {arch!r}"
    try:
        kernel_spec = spec.kernel_spec()
    except ValueError as exc:
        return False, str(exc)
    if (kernel_spec.dtype, 64) != (spec.dtype, spec.wave_size):
        return False, "dtype or wave size disagrees with the instance id"
    why = ig2_ncdhw_reason(kernel_spec, None, arch)
    return why is None, why or "ok"


def build_gfx950_conv3d_ncdhw_ig2_aot(
    spec: Gfx950Conv3dIg2AotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The kernel of a 1x3x3 instance."""
    ok, why = supports_gfx950_conv3d_ncdhw_ig2_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid conv3d_ig2 instance: {why}")
    return build_ig2_ncdhw(spec.kernel_spec(), arch=arch)
