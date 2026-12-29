# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""3-D grouped (4 / 8 / 16 / 32 channels per group) instances of the gfx950 conv AOT
engines: fp16, a 3x3x3 filter, padding 1, stride 1 or 2 on all three axes.

* forward -- the block-group direct kernels of ``conv_direct_grouped`` on NDHWC
  activations, with the output plane and a band of output rows as grid axes;
* dgrad -- the same kernels on the transposed problem: dY read as if dilated by the
  stride, the filter with its taps reversed and its channels swapped;
* wgrad -- the native NCDHW direct kernel, storing one fp32 slab per split.

An instance is its label (``instance_id``): :data:`LABEL_PREFIX`, the direction, then
``name + number`` parts and :data:`LABEL_SUFFIX`. The engines
(``packs/Conv3dGroupedGeometry.hpp``) parse the same label for the launch plan.
:data:`LABELS` is the shipped catalog; the descriptors are written by
``projects/hipdnn/tools/IngestorGenerator/tools/make_conv3d_grouped_kdp.py``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from dataclasses import dataclass

from builders.common._conv_aot_common import require_packaged_flavor
from dispatch.grouped_convolution import default_llvm_flavor
from kernels.common import conv_direct_grouped as _cdg
from kernels.common import conv_direct_nchw_wgrad as _cnw
from rocke.core.ir import KernelDef

_ARCH = "gfx950"
_WAVE_SIZE = 64
DIRECTIONS = ("fwd", "dgrad", "wgrad")
LABEL_PREFIX = "grouped3d-"
LABEL_FILTER = "-fp16-f3x3x3-p1x1x1-"
LABEL_SUFFIX = f"-wave{_WAVE_SIZE}-{_ARCH}"
#: A label's parts, in order: channels per group, stride, groups and output columns per
#: workgroup, output rows per workgroup (0: every row), wanted splits, threads per workgroup.
PARTS = ("cg", "s", "bg", "bq", "th", "sp", "t")
_LABEL = re.compile(
    re.escape(LABEL_PREFIX)
    + "(fwd|dgrad|wgrad)"
    + re.escape(LABEL_FILTER)
    + "-".join(f"{p}([0-9]+)" for p in PARTS)
    + re.escape(LABEL_SUFFIX)
)


def make_label(direction: str, *parts: int) -> str:
    """The label of ``direction`` with the values of :data:`PARTS`."""
    body = "-".join(f"{n}{v}" for n, v in zip(PARTS, parts))
    return LABEL_PREFIX + direction + LABEL_FILTER + body + LABEL_SUFFIX


#: (direction, cg, s, bg, bq, th, sp, t) of every shipped instance.
_CATALOG = (
    ("fwd", 4, 1, 16, 4, 4, 0, 64),
    ("fwd", 4, 1, 16, 4, 8, 0, 64),
    ("fwd", 8, 1, 8, 16, 4, 0, 512),
    ("fwd", 8, 2, 8, 16, 2, 0, 512),
    ("fwd", 16, 1, 8, 16, 2, 0, 512),
    ("fwd", 16, 2, 8, 16, 2, 0, 512),
    ("fwd", 32, 1, 4, 16, 2, 0, 512),
    ("fwd", 32, 2, 4, 16, 2, 0, 512),
    ("dgrad", 4, 1, 16, 4, 4, 0, 64),
    ("dgrad", 4, 1, 16, 4, 8, 0, 64),
    ("dgrad", 8, 1, 8, 16, 4, 0, 512),
    ("dgrad", 8, 2, 8, 16, 0, 0, 512),
    ("dgrad", 16, 1, 8, 16, 2, 0, 512),
    ("dgrad", 16, 2, 8, 16, 4, 0, 512),
    ("dgrad", 32, 1, 4, 16, 2, 0, 512),
    ("dgrad", 32, 2, 4, 16, 4, 0, 512),
    ("wgrad", 4, 1, 1, 16, 4, 32, 64),
    ("wgrad", 8, 1, 1, 16, 4, 16, 64),
    ("wgrad", 8, 2, 1, 16, 4, 16, 64),
    ("wgrad", 16, 1, 1, 16, 4, 8, 64),
    ("wgrad", 16, 2, 1, 16, 4, 8, 64),
    ("wgrad", 32, 1, 1, 16, 4, 2, 256),
    ("wgrad", 32, 1, 1, 16, 4, 4, 256),
    ("wgrad", 32, 2, 1, 16, 4, 2, 256),
    ("wgrad", 32, 2, 1, 16, 4, 4, 256),
)
LABELS = tuple(make_label(*entry) for entry in _CATALOG)

_FWD_KERNELS = {
    4: (_cdg.DirectConv4cSpec, _cdg.is_valid_spec_4c, _cdg.build_direct_conv_4c),
    8: (_cdg.DirectConv8cSpec, _cdg.is_valid_spec_8c, _cdg.build_direct_conv_8c),
    16: (_cdg.DirectConv16cSpec, _cdg.is_valid_spec_16c, _cdg.build_direct_conv_16c),
    32: (_cdg.DirectConv32cSpec, _cdg.is_valid_spec_32c, _cdg.build_direct_conv_32c),
}


@dataclass(frozen=True)
class Gfx950Conv3dGroupedAotSpec:
    """One 3-D grouped instance; ``dtype`` .. ``kernel_family`` restate the label."""

    instance_id: str
    dtype: str = "fp16"
    wave_size: int = _WAVE_SIZE
    layout: str = "NHWC"
    kernel_family: int = 1

    def parts(self) -> dict:
        """The label's direction and :data:`PARTS`."""
        m = _LABEL.fullmatch(self.instance_id)
        if m is None:
            raise ValueError(f"not a gfx950 3-D grouped label: {self.instance_id}")
        return {
            "direction": m[1],
            **{n: int(v) for n, v in zip(PARTS, m.groups()[1:])},
        }

    def kernel(self):
        """``(spec, validity predicate, builder, threads per workgroup)`` of the kernel,
        on a stand-in problem: the binary bakes only the filter, the channels per group,
        the stride, the padding and the dtype."""
        q = self.parts()
        cg, s = q["cg"], q["s"]
        if cg not in _FWD_KERNELS or s not in (1, 2):
            raise ValueError(f"no 3-D grouped kernel for {self.instance_id}")
        shape = dict(N=2, H=14, W=14, D=8, groups=32, cpg=cg, kpg=cg, dtype=self.dtype)
        if q["direction"] == "wgrad":
            tile, waves = (32, 2) if cg == 32 else (16, 1)
            spec = _cnw.DirectNchwWgradSpec(
                problem=_cdg.DirectConvProblem3d(**shape, stride=s),
                tile_m=tile,
                tile_c=tile,
                waves_m=waves,
                waves_c=waves,
                tile_h=q["th"],
                tile_w=q["bq"],
                w_tail=True,
                c_mask=cg < 16,
                grouped=True,
                two_stage=True,
                epilogue="direct",
            )
            valid, build = (
                _cnw.is_valid_direct_nchw_wgrad_spec,
                _cnw.build_direct_conv_nchw_wgrad,
            )
            return spec, valid, build, spec.threads
        if q["direction"] == "fwd":
            problem = _cdg.DirectConvProblem3d(**shape, stride=s)
        else:
            problem = _cdg.DirectConvProblem3d(
                **shape, up=s, out_dhw=(8 * s, 14 * s, 14 * s)
            )
        cls, valid, build = _FWD_KERNELS[cg]
        knobs = {"narrow_q": True} if cg == 32 else {}
        spec = cls(
            problem=problem,
            block_groups=q["bg"],
            block_q=q["bq"],
            tile_h=q["th"],
            **knobs,
        )
        return spec, valid, build, spec.threads_per_block


def _reason(spec: Gfx950Conv3dGroupedAotSpec, arch: str) -> str:
    if arch != _ARCH:
        return f"arch {arch} is not {_ARCH}"
    if not isinstance(spec, Gfx950Conv3dGroupedAotSpec):
        return "expected Gfx950Conv3dGroupedAotSpec"
    if spec != Gfx950Conv3dGroupedAotSpec(spec.instance_id):
        return "fields differ from the label's"
    try:
        kernel, valid, _build, threads = spec.kernel()
    except (TypeError, ValueError) as e:
        return str(e)
    if threads != spec.parts()["t"]:
        return f"the kernel runs {threads} threads per workgroup, not the label's"
    ok, why = valid(kernel, arch)
    return "" if ok else why


def supports_gfx950_conv3d_grouped_aot(
    spec: Gfx950Conv3dGroupedAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack predicate of :func:`build_gfx950_conv3d_grouped_aot`."""
    why = _reason(spec, arch)
    return (not why), (why or "ok")


def build_gfx950_conv3d_grouped_aot(
    spec: Gfx950Conv3dGroupedAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The instance's kernel, under a symbol unique per instance."""
    why = _reason(spec, arch)
    if why:
        raise ValueError(f"invalid 3-D grouped instance: {why}")
    direction = spec.parts()["direction"]
    require_packaged_flavor(
        f"hipkernel:Gfx950Conv{direction.capitalize()}Aot",
        default_llvm_flavor(_ARCH, direction),
    )
    kernel, _valid, build, _threads = spec.kernel()
    digest = hashlib.sha1(spec.instance_id.encode(), usedforsecurity=False).hexdigest()
    return dataclasses.replace(
        build(kernel, arch=arch),
        name=f"hkp_conv3d_grouped_{direction}_{_ARCH}_{digest[:24]}",
    )
