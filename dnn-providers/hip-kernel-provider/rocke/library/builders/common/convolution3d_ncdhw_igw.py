# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native-NCDHW implicit-GEMM backward-weight instances of the gfx950 and gfx942 conv AOT
engines.

One instance is one :class:`~kernels.common.conv_igw_ncdhw.IgwSpec`, launched on the
graph's own tensors. Its ``instance_id`` holds everything the build and the engine's
launch read::

    conv3d_igw-<dtype>-f[3x]<rows>x<cols>-s<row>x<col>-t<C>x<K>-k<rows>x<pixels>
        -w<m>x<n>-a<atom M>-pg<p>-<single|split>[-u<n>b<threads>y<ways>]

``f3x1`` spans the depth planes, every other filter an image; with a leading ``3x`` three
planes of one, and ``C`` counts (channel, plane) pairs. A ``split`` instance is two
launches: ``conv`` writes one partial per piece of the reduction into a workspace, ``fold``
adds them up. The last field is the fold's :class:`~kernels.common.conv_igw_ncdhw.IgwFoldSpec`
where it is not the default: ``ways`` threads share the partials of an element, for a small
filter with many pieces. ``ConvIgw3dGeometry.hpp`` parses the same string. :data:`INSTANCES`
and :data:`INSTANCES_V2` are the shipped gfx950 catalog, :data:`INSTANCES_GFX942` and
:data:`INSTANCES_GFX942_V2` the gfx942 one; the descriptors are written by
``projects/hipdnn/tools/IngestorGenerator/tools/make_conv3d_igw_kdp.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from kernels.common.conv_igw_ncdhw import (
    IgwFoldSpec,
    IgwSpec,
    build_igw_fold,
    build_igw_ncdhw,
    igw_fold_reason,
    igw_reason,
)
from rocke.core.ir import KernelDef

_ARCH = "gfx950"
_ARCHS = (_ARCH, "gfx942")
_ID = re.compile(
    r"conv3d_igw-(fp16)-f(3x)?([1-7])x([1-7])-s([12])x([12])-t(\d+)x(\d+)-k(\d+)x(\d+)"
    r"-w(\d+)x(\d+)-a(16|32)-pg(\d+)-(single|split)(?:-u(\d+)b(\d+)y(\d+))?"
)
_ATOMS = {16: (16, 16, 32), 32: (32, 32, 16)}

INSTANCES = (
    "conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-single",
    "conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-split",
    "conv3d_igw-fp16-f3x1-s2x1-t32x32-k2x64-w2x2-a16-pg1-single",
    "conv3d_igw-fp16-f3x1-s2x1-t32x64-k2x112-w2x2-a16-pg1-split",
    "conv3d_igw-fp16-f3x3-s1x1-t16x64-k8x8-w2x2-a16-pg1-single",
    "conv3d_igw-fp16-f3x3-s2x2-t14x128-k4x16-w2x4-a32-pg1-split",
    "conv3d_igw-fp16-f1x1-s2x2-t64x64-k8x8-w2x2-a16-pg2-single",
    "conv3d_igw-fp16-f1x1-s2x2-t32x128-k16x16-w2x4-a16-pg1-split",
)
# 7x7 stems, and tiles for small filters under many pixels.
INSTANCES_V2 = (
    "conv3d_igw-fp16-f7x7-s2x2-t3x32-k8x8-w2x2-a16-pg2-split-u16b256y4",
    "conv3d_igw-fp16-f3x7x7-s2x2-t9x64-k8x8-w2x2-a16-pg2-split-u16b256y4",
    "conv3d_igw-fp16-f3x3-s2x2-t14x128-k4x32-w8x2-a16-pg1-split-u16b256y4",
    "conv3d_igw-fp16-f1x1-s2x2-t32x96-k8x16-w2x2-a16-pg2-split-u16b256y4",
    "conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-split-u16b256y4",
    "conv3d_igw-fp16-f3x1-s1x1-t32x32-k4x112-w2x2-a16-pg1-single",
)
# The gfx942 engine's: tiles for its 64 KiB of LDS.
INSTANCES_GFX942 = (
    "conv3d_igw-fp16-f3x1-s1x1-t21x32-k4x112-w2x2-a16-pg1-single",
    "conv3d_igw-fp16-f3x1-s1x1-t32x64-k2x64-w2x2-a16-pg1-single",
    "conv3d_igw-fp16-f3x1-s1x1-t32x64-k4x32-w2x2-a16-pg2-split-u8b256y8",
    "conv3d_igw-fp16-f3x1-s1x1-t32x32-k4x64-w2x2-a16-pg1-split-u8b256y8",
    "conv3d_igw-fp16-f3x1-s2x1-t32x64-k2x64-w2x2-a16-pg1-single",
    "conv3d_igw-fp16-f3x1-s2x1-t21x32-k2x112-w2x2-a16-pg2-single",
    "conv3d_igw-fp16-f3x1-s2x1-t16x64-k2x112-w1x4-a16-pg1-split",
    "conv3d_igw-fp16-f3x1-s2x1-t21x128-k1x64-w2x4-a32-pg2-split",
    "conv3d_igw-fp16-f1x1-s2x2-t32x32-k8x8-w1x2-a16-pg2-single",
    "conv3d_igw-fp16-f1x1-s2x2-t64x128-k8x8-w2x2-a32-pg2-single",
    "conv3d_igw-fp16-f1x1-s2x2-t64x64-k8x16-w2x2-a16-pg2-split",
    "conv3d_igw-fp16-f1x1-s2x2-t32x64-k4x32-w1x4-a16-pg2-split-u8b256y8",
    "conv3d_igw-fp16-f3x3-s1x1-t16x64-k8x8-w2x2-a16-pg1-single",
    "conv3d_igw-fp16-f3x3-s1x1-t16x32-k16x16-w2x2-a16-pg1-single",
    "conv3d_igw-fp16-f3x3-s1x1-t16x48-k8x8-w2x1-a16-pg2-split",
    "conv3d_igw-fp16-f3x3-s1x1-t7x64-k4x32-w2x2-a32-pg1-split",
    "conv3d_igw-fp16-f3x3-s2x2-t14x64-k8x8-w2x2-a32-pg2-single",
    "conv3d_igw-fp16-f3x3-s2x2-t7x32-k16x8-w4x1-a16-pg2-single",
    "conv3d_igw-fp16-f3x3-s2x2-t16x64-k8x8-w1x4-a16-pg2-split",
    "conv3d_igw-fp16-f3x3-s2x2-t7x128-k8x8-w2x2-a16-pg2-split",
    "conv3d_igw-fp16-f7x7-s2x2-t3x32-k8x8-w2x2-a16-pg2-split-u8b256y8",
    "conv3d_igw-fp16-f7x7-s2x2-t3x32-k8x16-w2x2-a16-pg2-split-u8b256y8",
)
# The 3x7x7 stem, folded for the many pieces of its small filter.
INSTANCES_GFX942_V2 = (
    "conv3d_igw-fp16-f3x7x7-s2x2-t3x64-k8x8-w2x2-a16-pg2-split-u16b256y4",
)


@dataclass(frozen=True)
class Gfx950Conv3dIgwAotSpec:
    """One instance; ``dtype`` and ``wave_size`` restate what the engine's
    matcher reads and must agree with ``instance_id``."""

    instance_id: str
    dtype: str = "fp16"
    wave_size: int = 64

    def kernel_spec(self) -> IgwSpec:
        m = _ID.fullmatch(self.instance_id)
        if m is None:
            raise ValueError(f"not a conv3d_igw instance id: {self.instance_id!r}")
        tr, tc, sr, sc, nc, tn, rt, ct, wm, wn, atom, ahead = map(int, m.groups()[2:14])
        split = m.group(15) == "split"
        return IgwSpec(
            tr=tr,
            tc=tc,
            sr=sr,
            sc=sc,
            nc=nc,
            tile_n=tn,
            rt=rt,
            ct=ct,
            warp_m=wm,
            warp_n=wn,
            atom=_ATOMS[atom],
            ahead=ahead,
            split=split,
            local=split,
            out=True,
            depth=(tr, tc) == (3, 1),
            dtype=m.group(1),
            tz=3 if m.group(2) else 1,
        )

    def fold_spec(self) -> IgwFoldSpec:
        m = _ID.fullmatch(self.instance_id)
        if m is None:
            raise ValueError(f"not a conv3d_igw instance id: {self.instance_id!r}")
        if m.group(16) is None:
            return IgwFoldSpec(dtype=self.dtype)
        unroll, threads, ways = map(int, m.groups()[15:18])
        return IgwFoldSpec(unroll, threads, self.dtype, ways)


def supports_gfx950_conv3d_ncdhw_igw_aot(
    spec: Gfx950Conv3dIgwAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv3d_ncdhw_igw_aot`."""
    if arch not in _ARCHS:
        return False, f"conv3d_igw instances are not packaged for {arch!r}"
    try:
        kernel_spec = spec.kernel_spec()
    except ValueError as exc:
        return False, str(exc)
    if (kernel_spec.dtype, 64) != (spec.dtype, spec.wave_size):
        return False, "dtype or wave size disagrees with the instance id"
    why = igw_reason(kernel_spec, None, arch)
    if why is None:
        fold = spec.fold_spec()
        if not kernel_spec.split and fold != IgwFoldSpec(dtype=spec.dtype):
            return False, "a single-launch instance has no fold"
        why = igw_fold_reason(fold)
    return why is None, why or "ok"


def build_gfx950_conv3d_ncdhw_igw_aot(
    spec: Gfx950Conv3dIgwAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The convolution launch of an instance."""
    ok, why = supports_gfx950_conv3d_ncdhw_igw_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid conv3d_igw instance: {why}")
    return build_igw_ncdhw(spec.kernel_spec(), arch=arch)


def supports_gfx950_conv3d_ncdhw_igw_aot_fold(
    spec: Gfx950Conv3dIgwAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv3d_ncdhw_igw_aot_fold`."""
    ok, why = supports_gfx950_conv3d_ncdhw_igw_aot(spec, arch=arch)
    if ok and not spec.kernel_spec().split:
        return False, "a single-launch instance has no fold"
    return ok, why


def build_gfx950_conv3d_ncdhw_igw_aot_fold(
    spec: Gfx950Conv3dIgwAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The launch that adds a ``split`` instance's partials up into dW."""
    ok, why = supports_gfx950_conv3d_ncdhw_igw_aot_fold(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid conv3d_igw instance: {why}")
    return build_igw_fold(spec.fold_spec(), arch=arch)
