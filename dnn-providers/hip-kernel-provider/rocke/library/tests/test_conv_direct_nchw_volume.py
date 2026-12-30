# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``volume`` of the native-NCHW forward and stride-2 dgrad kernels: the images are
the planes of NCDHW volumes, read and written in place, with the plane count in the
``p_groups`` kernarg.

One ``c_mask`` / ``w_tail`` binary then serves every channel count and width, also
with ``split_c``, whose fp32 slabs are volumes too. Host checks run everywhere; the
GPU checks compare against the float64 references of
:mod:`tests._direct_nchw_numeric` and skip without a gfx950 device.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from rocke.numeric import storage
from rocke.runtime.device_array import DeviceArray
from rocke.runtime.hip_module import get_device_arch

from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    dgrad_4c_transposed_problem,
)
from kernels.common.conv_direct_nchw_dgrad import (
    DirectNchwDgradSpec,
    build_direct_conv_nchw_dgrad,
    is_valid_direct_nchw_dgrad_spec,
)
from kernels.common.conv_direct_nchw_fwd import (
    DirectNchwFwdSpec,
    build_direct_conv_nchw_fwd,
    is_valid_direct_nchw_fwd_spec,
)

from ._direct_conv_numeric import launch_direct_kernel
from ._direct_nchw_numeric import (
    nchw_dgrad_reference,
    nchw_fwd_reference,
    peak_error,
    poisoned,
    stored_uniform,
)

GPU_ARCH = get_device_arch(0)
_TILES = dict(atom="16x16x32", tile_i=8, tile_j=16, lds_pad=8, stage_group=4)


def _problem(images, c, k, h, w, stride=1):
    """``images`` = volumes x planes 2-D images of a 3x3 convolution."""
    return DirectConvProblem(
        N=images,
        H=h,
        W=w,
        groups=1,
        cpg=c,
        kpg=k,
        KH=3,
        KW=3,
        PAD=1,
        stride=stride,
        dtype="fp16",
    )


def _fwd(p, **kw):
    knobs = dict(_TILES, tile_k=32, ck=32, waves_m=2, waves_n=2, w_kcyx=True)
    return DirectNchwFwdSpec(problem=p, volume=True, w_tail=True, **{**knobs, **kw})


def _dgrad(p, **kw):
    """The dgrad of forward problem ``p``: through the forward kernel at stride 1."""
    if p.stride == 1:
        return _fwd(dgrad_4c_transposed_problem(p), w_flip=True, c_mask=True, **kw)
    knobs = dict(_TILES, tile_c=32, ck=32, waves_m=1, waves_n=4, w_kcyx=True)
    return DirectNchwDgradSpec(
        problem=p, volume=True, w_tail=True, c_mask=True, **{**knobs, **kw}
    )


def _checks(spec):
    """``(validator, builder)`` of the kernel family of ``spec``."""
    if isinstance(spec, DirectNchwDgradSpec):
        return is_valid_direct_nchw_dgrad_spec, build_direct_conv_nchw_dgrad
    return is_valid_direct_nchw_fwd_spec, build_direct_conv_nchw_fwd


def _reason(spec):
    ok, why = _checks(spec)[0](spec, "gfx950")
    return None if ok else why


def test_one_binary_serves_every_width_and_channel_count():
    wide = _problem(4, 256, 256, 14, 16)
    odd = _problem(4, 512, 921, 14, 13)
    for stride in (1, 2):
        names = {
            _dgrad(replace(p, stride=stride), split_c=4).kernel_name()
            for p in (wide, odd)
        }
        assert len(names) == 1 and "vol" in names.pop()
        assert _reason(_dgrad(replace(odd, stride=stride), split_c=4)) is None
        assert _reason(_dgrad(replace(wide, stride=stride))) is None


def test_volume_is_off_by_default():
    p = _problem(4, 64, 64, 14, 16)
    spec = replace(_fwd(p), volume=False, w_tail=False)
    assert "vol" not in spec.kernel_name()
    assert DirectNchwFwdSpec(problem=p).volume is False
    assert DirectNchwDgradSpec(problem=p).volume is False


def test_refusals():
    p = _problem(4, 64, 64, 14, 16)
    assert "volume" in _reason(_fwd(replace(p, groups=2), grouped=True))
    # The stride-2 dgrad splits its reduction over volumes only.
    s2 = replace(p, stride=2)
    assert "volume" in _reason(
        replace(_dgrad(s2, split_c=2), volume=False, c_mask=False, w_tail=False)
    )


# forward (F) or dgrad (B), volumes, planes, C, K, H, W, stride, knobs
_GPU_CASES = {
    "fwd": ("F", 2, 3, 64, 96, 14, 14, 1, {}),
    "fwd_one_plane": ("F", 2, 1, 64, 96, 14, 16, 1, {}),
    "fwd_split_c": ("F", 1, 3, 256, 64, 7, 7, 1, dict(split_c=4)),
    "fwd_stride2": ("F", 2, 4, 64, 64, 28, 28, 2, {}),
    "dgrad": ("B", 2, 3, 64, 45, 14, 14, 1, {}),
    "dgrad_split_c_odd_k": ("B", 2, 2, 64, 233, 7, 7, 1, dict(split_c=4)),
    "dgrad_stride2": ("B", 2, 3, 64, 45, 14, 14, 2, {}),
    "dgrad_stride2_split_c_odd_k": ("B", 2, 4, 64, 233, 14, 14, 2, dict(split_c=4)),
}


@pytest.mark.gpu
@pytest.mark.skipif(GPU_ARCH != "gfx950", reason=f"needs gfx950 (got {GPU_ARCH!r})")
@pytest.mark.parametrize("case", _GPU_CASES)
def test_against_the_reference(case):
    from rocke import compile_kernel

    direction, n, planes, c, k, h, w, stride, knobs = _GPU_CASES[case]
    p = _problem(n * planes, c, k, h, w, stride)
    spec = (_fwd if direction == "F" else _dgrad)(p, **knobs)
    assert _reason(spec) is None
    rng = np.random.default_rng(0)
    shapes = (p.N, c, h, w), (p.N, k, p.Ho, p.Wo)
    in_shape, out_shape = shapes if direction == "F" else shapes[::-1]
    images = stored_uniform(rng, in_shape, "fp16")
    weights = stored_uniform(rng, (k, c, 3, 3), "fp16")
    reference = nchw_fwd_reference if direction == "F" else nchw_dgrad_reference
    ref = reference(p, storage.decode(images, "fp16"), storage.decode(weights, "fp16"))

    def volumes(a):
        """N*D x C x H x W images as N x C x D x H x W volumes."""
        return np.ascontiguousarray(
            a.reshape(n, planes, *a.shape[1:]).transpose(0, 2, 1, 3, 4)
        )

    ref = volumes(ref)
    split = spec.split_c
    out = (
        DeviceArray(np.full((split, *ref.shape), np.nan, np.float32), "fp32")
        if split > 1
        else DeviceArray(poisoned(ref.shape, "fp16"), "fp16")
    )
    launch_direct_kernel(
        compile_kernel(_checks(spec)[1](spec, "gfx950"), arch="gfx950"),
        spec.problem,
        (DeviceArray(volumes(images), "fp16"), DeviceArray(weights, "fp16"), out),
        grid=spec.grid(),
        block=(spec.threads_per_block, 1, 1),
        dtype="fp16",
        planes=planes,
    )
    host = out.read()
    if split > 1:
        host = host.astype(np.float64).sum(axis=0)
        assert np.isfinite(host).all()
        assert np.abs(host - ref).max() / max(np.abs(ref).max(), 1.0) < 5e-3
    else:
        assert peak_error(host, ref, "fp16") < 5e-3
