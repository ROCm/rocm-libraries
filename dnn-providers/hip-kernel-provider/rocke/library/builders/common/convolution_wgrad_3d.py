# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""3-D (NDHWC) dense backward-weight instances of the gfx950 wgrad AOT engine.

A stride-1 3-D weight gradient splits by filter plane: ``dW[:, z]`` is the 2-D
gradient of X plane ``do + z`` against dY plane ``do``, summed over the N * Do
planes. The kernels are rocKE's tiled direct wgrad with that plane as a grid
axis (``DirectWgradTiledSpec.kd``), so every instance is one launch, plus the
slab fold where the splits store fp32 slabs.

An instance is its label (``instance_id``): :data:`LABEL_PREFIX`, the knobs of
``DirectWgradTiledSpec`` as ``name=value`` and the toolchain suffix. The engine
(``packs/Conv3dWgradGeometry.hpp``) parses the same label for the launch plan.
:data:`LABELS` is the shipped catalog; the descriptors are written by
``projects/hipdnn/tools/IngestorGenerator/tools/make_conv3d_wgrad_kdp.py``.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass

from builders.common import convolution_backward_filter as _cbf
from builders.common._conv_aot_common import require_packaged_flavor
from kernels.common import conv_direct_wgrad_tiled as _wt
from kernels.common.conv_direct_grouped import DirectConvProblem
from rocke.core.ir import KernelDef

_ARCH = "gfx950"
_WAVE_SIZE = 64
#: What every label is built for: a bf16 3x3x3 filter, no padding.
FILTER = (3, 3, 3)
LABEL_PREFIX = "wgrad3d-direct_wgrad_tiled-bf16-3d-f3x3x3-p0x0x0-s1x1x1-d1x1x1-c0k0-"
LABEL_SUFFIX = f"-wave{_WAVE_SIZE}-{_ARCH}-{_cbf.PACKAGED_LLVM_FLAVOR}"
#: Slices of the two packaged slab folds: few slabs, many slabs.
FOLD_SLICES = (2, 8)

_KNOBS = (
    # Large images: four strip segments at a time, few K x C tiles per block.
    "cw=true-pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=27-seg_tail=true-slab=true-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=1-waves_k=2",
    "cw=true-pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=24-seg_tail=true-slab=true-target_blocks=256-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    # Longest reductions: the accumulators are flushed into the slab in turn.
    "pingpong=true-pp_sched=true-prefetch=2-q_groups=2-row_tail=true-row_unroll=6-rows_per_seg=0-sf_rot=1-slab=true-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=2",
    # Small images: one launch that stores the bf16 dW.
    "dw16=true-one_split=true-prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "dw16=true-one_split=true-prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    # Few input channels.
    "prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=1024-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    # Few output channels (an RGB head).
    "kpad=true-kpk=true-prefetch=2-q_groups=2-row_unroll=0-rows_per_seg=24-slab=true-target_blocks=1024-unfold_n=1-wave_c16=2-wave_k16=1-waves_c=1-waves_k=1",
    # 16 input channels: the smallest channel tile, so a block walks few rows. One launch
    # whose four wave groups share the segments, or as many slabs as there are segments.
    "dw16=true-one_split=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=12-seg_tail=true-target_blocks=256-unfold_n=1-wave_c16=1-wave_k16=1-waves_c=1-waves_k=1",
    "dw16=true-one_split=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=1-waves_k=1",
    "prefetch=2-row_unroll=0-rows_per_seg=21-seg_tail=true-slab=true-target_blocks=1024-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=1-waves_k=1",
)
#: Slab instances whose short row segments and split counts fill every round of the grid
#: (packed apart, ``_3d_fold_even``).
_EVEN_KNOBS = (
    # 96 output channels: a 96 x 32 channel tile. Then its form for long reductions, which
    # flushes the accumulators into the slab in turn.
    "pingpong=true-pp_sched=true-prefetch=2-q_groups=2-row_unroll=0-rows_per_seg=30-seg_tail=true-slab=true-target_blocks=252-unfold_n=1-wave_c16=1-wave_k16=3-waves_c=2-waves_k=2",
    "pingpong=true-pp_sched=true-prefetch=2-q_groups=2-row_unroll=6-rows_per_seg=66-seg_tail=true-sf_rot=1-slab=true-target_blocks=252-unfold_n=1-wave_c16=1-wave_k16=3-waves_c=2-waves_k=2",
    # 192 and more channels, large images.
    "cw=true-pingpong=true-pp_sched=true-prefetch=2-q_groups=2-row_unroll=6-rows_per_seg=18-seg_tail=true-slab=true-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=2",
    "pingpong=true-pp_sched=true-prefetch=2-q_groups=2-row_unroll=6-rows_per_seg=54-seg_tail=true-slab=true-target_blocks=216-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=2",
    # The same, small images.
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=18-seg_tail=true-slab=true-target_blocks=216-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=36-seg_tail=true-slab=true-target_blocks=216-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
)
LABELS = tuple(LABEL_PREFIX + k + LABEL_SUFFIX for k in _KNOBS + _EVEN_KNOBS)
#: The labels of the ``_3d_fold_even`` descriptor file.
EVEN_LABELS = LABELS[len(_KNOBS) :]


@dataclass(frozen=True)
class Gfx950Conv3dWgradAotSpec:
    """One 3-D wgrad instance; ``dtype`` .. ``kernel_family`` restate the label."""

    instance_id: str
    dtype: str = "bf16"
    wave_size: int = _WAVE_SIZE
    layout: str = "NHWC"
    kernel_family: int = _cbf.KERNEL_FAMILY_DIRECT

    def knobs(self) -> dict:
        """The label's ``DirectWgradTiledSpec`` knobs."""
        label = self.instance_id
        if not (label.startswith(LABEL_PREFIX) and label.endswith(LABEL_SUFFIX)):
            raise ValueError(f"not a gfx950 3-D wgrad label: {label}")
        body = label[len(LABEL_PREFIX) : -len(LABEL_SUFFIX)]
        fields = {f.name for f in dataclasses.fields(_wt.DirectWgradTiledSpec)}
        out = {}
        for part in body.split("-"):
            name, _, value = part.partition("=")
            if name not in fields - {"problem", "name", "kd"} or name in out:
                raise ValueError(f"unknown or repeated knob {name!r} in {label}")
            out[name] = True if value == "true" else int(value)
        return out

    def tiled_spec(self) -> _wt.DirectWgradTiledSpec:
        """The kernel's spec on a stand-in problem (the binary bakes only the
        filter, the padding and the dtype)."""
        knobs = self.knobs()
        k = 3 if knobs.get("kpk") else 192
        problem = DirectConvProblem(
            N=4,
            H=162,
            W=162,
            groups=1,
            cpg=192,
            kpg=k,
            KH=FILTER[1],
            KW=FILTER[2],
            PAD=0,
            dtype=self.dtype,
        )
        return _wt.DirectWgradTiledSpec(
            problem=problem, name="rocke_direct_wgrad_tiled_3d", kd=FILTER[0], **knobs
        )

    @property
    def is_slab(self) -> bool:
        return bool(self.knobs().get("slab"))


def _reason(spec: Gfx950Conv3dWgradAotSpec, arch: str) -> str:
    if arch != _ARCH:
        return f"arch {arch} is not {_ARCH}"
    if not isinstance(spec, Gfx950Conv3dWgradAotSpec):
        return "expected Gfx950Conv3dWgradAotSpec"
    want = Gfx950Conv3dWgradAotSpec(spec.instance_id)
    if spec != want:
        return "fields differ from the label's"
    try:
        tiled = spec.tiled_spec()
    except (TypeError, ValueError) as e:
        return str(e)
    if not (tiled.slab or tiled.dw16):
        return "an instance stores dW whole (dw16) or fp32 slabs (slab)"
    ok, why = _wt.is_valid_wgrad_tiled_spec(tiled, arch)
    return "" if ok else why


def supports_gfx950_conv3d_wgrad_aot(
    spec: Gfx950Conv3dWgradAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack predicate of :func:`build_gfx950_conv3d_wgrad_aot`."""
    why = _reason(spec, arch)
    return (not why), (why or "ok")


def supports_gfx950_conv3d_wgrad_aot_fold(
    spec: Gfx950Conv3dWgradAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack predicate of the slab folds: a ``slab`` instance."""
    why = _reason(spec, arch) or ("" if spec.is_slab else "not a slab instance")
    return (not why), (why or "ok")


#: The slab folds launch under any slab instance: one predicate, two names.
supports_gfx950_conv3d_wgrad_aot_fold2 = supports_gfx950_conv3d_wgrad_aot_fold
supports_gfx950_conv3d_wgrad_aot_fold8 = supports_gfx950_conv3d_wgrad_aot_fold


def _named(kernel: KernelDef, spec: Gfx950Conv3dWgradAotSpec, launch: str) -> KernelDef:
    """``kernel`` under a symbol unique per instance and launch."""
    digest = hashlib.sha1(
        f"{spec.instance_id}|{launch}".encode(), usedforsecurity=False
    ).hexdigest()
    return dataclasses.replace(
        kernel, name=f"hkp_conv3d_wgrad_{launch}_{_ARCH}_{digest[:24]}"
    )


def build_gfx950_conv3d_wgrad_aot(
    spec: Gfx950Conv3dWgradAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The instance's gradient kernel."""
    why = _reason(spec, arch)
    if why:
        raise ValueError(f"invalid 3-D wgrad instance: {why}")
    require_packaged_flavor("hipkernel:Gfx950ConvWgradAot", _cbf.PACKAGED_LLVM_FLAVOR)
    return _named(_wt.build_direct_wgrad_tiled(spec.tiled_spec(), arch), spec, "conv")


def _build_fold(spec: Gfx950Conv3dWgradAotSpec, arch: str, slices: int) -> KernelDef:
    ok, why = supports_gfx950_conv3d_wgrad_aot_fold(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid 3-D wgrad fold: {why}")
    require_packaged_flavor("hipkernel:Gfx950ConvWgradAot", _cbf.PACKAGED_LLVM_FLAVOR)
    fold = _wt.WgradSlabFoldSpec(out=spec.dtype, slices=slices)
    return _named(_wt.build_wgrad_slab_fold(fold, arch), spec, f"fold{slices}")


def build_gfx950_conv3d_wgrad_aot_fold2(
    spec: Gfx950Conv3dWgradAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The slab fold for at most two slabs."""
    return _build_fold(spec, arch, 2)


def build_gfx950_conv3d_wgrad_aot_fold8(
    spec: Gfx950Conv3dWgradAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The slab fold for more than two slabs."""
    return _build_fold(spec, arch, 8)
