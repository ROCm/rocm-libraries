# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native-NCDHW implicit-GEMM 3x1x1 and 1x1x1 instances of the gfx950 and gfx942 conv AOT engines.

One instance is one :class:`~kernels.common.conv_ig_ncdhw.IgNcdhwSpec`: a single
launch on the graph's own tensors. Its ``instance_id`` holds everything the build
and the engine's launch read (``z`` the depth taps, ``s`` the in-plane stride)::

    conv3d_ig-<dir>-<dtype>-z3-s1-t<M>x<N>x<K>-w<m>x<n>-a<atom M>-mv<v>-akv<k>-pg<p>

``ConvIg3dGeometry.hpp`` parses the same string. :data:`INSTANCES` is the shipped
catalog; the descriptors are written by
``projects/hipdnn/tools/IngestorGenerator/tools/make_conv3d_ig_kdp.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from kernels.common.conv_ig_ncdhw import IgNcdhwSpec, build_ig_ncdhw, ig_ncdhw_reason
from rocke.core.ir import KernelDef

_ARCH = "gfx950"
_ARCHS = (_ARCH, "gfx942")
_ID = re.compile(
    r"conv3d_ig-(fwd|dgrad)-(fp16)-z([13])-s([12])-t(\d+)x(\d+)x(\d+)"
    r"-w(\d+)x(\d+)-a(16|32)-mv(\d+)-akv(\d+)-pg(\d+)"
)
_ATOMS = {16: (16, 16, 32), 32: (32, 32, 16)}

INSTANCES = (
    # 3x1x1
    "conv3d_ig-fwd-fp16-z3-s1-t32x16x192-w2x1-a16-mv8-akv6-pg2",
    "conv3d_ig-fwd-fp16-z3-s1-t64x32x192-w2x2-a16-mv8-akv6-pg1",
    "conv3d_ig-fwd-fp16-z3-s1-t64x32x192-w2x2-a16-mv8-akv6-pg2",
    "conv3d_ig-fwd-fp16-z3-s1-t64x64x192-w2x2-a16-mv8-akv6-pg1",
    "conv3d_ig-fwd-fp16-z3-s1-t128x64x96-w2x2-a32-mv8-akv6-pg1",
    # 1x1x1 stride 2
    "conv3d_ig-fwd-fp16-z1-s2-t16x32x128-w1x2-a16-mv4-akv4-pg2",
    "conv3d_ig-fwd-fp16-z1-s2-t32x64x128-w2x4-a16-mv4-akv2-pg1",
    "conv3d_ig-fwd-fp16-z1-s2-t64x128x64-w2x2-a32-mv4-akv4-pg1",
    # 3x1x1
    "conv3d_ig-dgrad-fp16-z3-s1-t32x32x384-w2x2-a16-mv8-akv6-pg1",
    "conv3d_ig-dgrad-fp16-z3-s1-t32x64x384-w2x2-a16-mv8-akv6-pg1",
    "conv3d_ig-dgrad-fp16-z3-s1-t64x64x192-w2x2-a16-mv8-akv6-pg1",
    "conv3d_ig-dgrad-fp16-z3-s1-t128x64x96-w2x1-a32-mv8-akv12-pg1",
    "conv3d_ig-dgrad-fp16-z3-s1-t128x128x96-w2x2-a32-mv8-akv6-pg1",
    # 1x1x1 stride 2
    "conv3d_ig-dgrad-fp16-z1-s2-t16x32x256-w1x2-a16-mv4-akv8-pg2",
    "conv3d_ig-dgrad-fp16-z1-s2-t32x64x256-w2x4-a16-mv4-akv4-pg1",
    "conv3d_ig-dgrad-fp16-z1-s2-t64x64x64-w2x4-a16-mv4-akv2-pg1",
)

#: The gfx942 engines' catalog.
INSTANCES_GFX942 = (
    "conv3d_ig-fwd-fp16-z1-s2-t16x64x128-w1x4-a16-mv4-akv2-pg1",
    "conv3d_ig-fwd-fp16-z1-s2-t64x128x64-w2x2-a32-mv4-akv4-pg1",
    "conv3d_ig-fwd-fp16-z3-s1-t128x128x96-w2x2-a32-mv8-akv6-pg1",
    "conv3d_ig-fwd-fp16-z3-s1-t128x64x96-w4x1-a32-mv8-akv6-pg2",
    "conv3d_ig-fwd-fp16-z3-s1-t32x16x192-w2x1-a16-mv8-akv6-pg2",
    "conv3d_ig-fwd-fp16-z3-s1-t32x32x384-w2x2-a16-mv8-akv6-pg1",
    "conv3d_ig-fwd-fp16-z3-s1-t64x32x192-w2x2-a16-mv8-akv6-pg2",
    "conv3d_ig-fwd-fp16-z3-s1-t64x64x192-w2x2-a16-mv8-akv6-pg1",
    "conv3d_ig-dgrad-fp16-z1-s2-t16x32x256-w1x2-a16-mv4-akv8-pg2",
    "conv3d_ig-dgrad-fp16-z1-s2-t32x64x256-w2x2-a16-mv4-akv8-pg1",
    "conv3d_ig-dgrad-fp16-z1-s2-t64x64x64-w2x4-a16-mv4-akv2-pg1",
    "conv3d_ig-dgrad-fp16-z3-s1-t128x128x96-w2x2-a32-mv8-akv6-pg2",
    "conv3d_ig-dgrad-fp16-z3-s1-t32x32x192-w1x2-a16-mv8-akv6-pg2",
    "conv3d_ig-dgrad-fp16-z3-s1-t64x64x192-w2x2-a16-mv8-akv6-pg2",
    "conv3d_ig-dgrad-fp16-z3-s1-t64x64x96-w1x2-a32-mv8-akv6-pg1",
    "conv3d_ig-dgrad-fp16-z3-s1-t64x64x96-w2x1-a32-mv8-akv6-pg2",
)


@dataclass(frozen=True)
class Gfx950Conv3dIgAotSpec:
    """One instance; ``dtype`` and ``wave_size`` restate what the engine's
    matcher reads and must agree with ``instance_id``."""

    instance_id: str
    dtype: str = "fp16"
    wave_size: int = 64

    def kernel_spec(self) -> IgNcdhwSpec:
        m = _ID.fullmatch(self.instance_id)
        if m is None:
            raise ValueError(f"not a conv3d_ig instance id: {self.instance_id!r}")
        kz, stride, tm, tn, tk, wm, wn, atom, mv, akv, ahead = map(int, m.groups()[2:])
        return IgNcdhwSpec(
            dgrad=m.group(1) == "dgrad",
            dtype=m.group(2),
            kz=kz,
            s2=stride == 2,
            tile_m=tm,
            tile_n=tn,
            tile_k=tk,
            warp_m=wm,
            warp_n=wn,
            atom=_ATOMS[atom],
            mv=mv,
            akv=akv,
            ahead=ahead,
        )


def supports_gfx950_conv3d_ncdhw_ig_aot(
    spec: Gfx950Conv3dIgAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv3d_ncdhw_ig_aot`."""
    if arch not in _ARCHS:
        return False, f"conv3d_ig instances are not packaged for {arch!r}"
    try:
        kernel_spec = spec.kernel_spec()
    except ValueError as exc:
        return False, str(exc)
    if (kernel_spec.dtype, 64) != (spec.dtype, spec.wave_size):
        return False, "dtype or wave size disagrees with the instance id"
    why = ig_ncdhw_reason(kernel_spec, None, arch)
    return why is None, why or "ok"


def build_gfx950_conv3d_ncdhw_ig_aot(
    spec: Gfx950Conv3dIgAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The kernel of a 3x1x1 or 1x1x1 instance."""
    ok, why = supports_gfx950_conv3d_ncdhw_ig_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid conv3d_ig instance: {why}")
    return build_ig_ncdhw(spec.kernel_spec(), arch=arch)
