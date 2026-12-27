# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The additive-bias conversion kernel (``kernels.common._attention_bias_convert``).

Host checks run anywhere. Both engines must lower the kernel to the same LLVM IR
(skipped without the shared C++ engine). The device cases convert fp16, bf16 and
fp32 biases with broadcast and padded axes into the dense fp32 workspace and
compare it exactly with the host conversion of the same stored values; the kernel
is arch-generic, so they run on any listed GPU.
"""

from __future__ import annotations

import numpy as np
import pytest
from rocke.numeric.storage import decode, encode
from rocke.tests.engines import native_engine_or_skip
from rocke.tests.gpu import current_device_arch_in
from rocke.tests.host_arrays import HostArray

from kernels.common._attention_bias_convert import (
    BiasConvertSpec,
    build_bias_convert,
    convert_bias_to_f32,
)

_DTYPES = ("fp16", "bf16", "fp32")
_ARCHES = ("gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1101", "gfx1151", "gfx1201")


@pytest.mark.parametrize("dtype", _DTYPES)
def test_both_engines_lower_the_kernel_alike(dtype):
    engine = native_engine_or_skip()
    from rocke.core.ir_golden import GOLDEN_FLAVORS
    from rocke.core.ir_serialize import serialize
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    kernel = build_bias_convert(BiasConvertSpec(dtype), "gfx942")
    serialized = serialize(kernel)
    for flavor in GOLDEN_FLAVORS:
        python = lower_kernel_to_llvm(kernel, arch="gfx942", llvm_flavor=flavor)
        cpp = engine.lower_serialized_ir(serialized, arch="gfx942", flavor=flavor)
        assert cpp == python, f"{dtype}/{flavor}"


def test_refuses_a_source_type_it_has_no_load_for():
    with pytest.raises(ValueError, match=r"dtype='i32', expected one of"):
        BiasConvertSpec("i32")


def test_refuses_an_arch_it_does_not_know():
    with pytest.raises(ValueError, match=r"arch='gfx000', expected one of"):
        build_bias_convert(BiasConvertSpec(), "gfx000")


@pytest.mark.parametrize(
    "src, dst, error, match",
    [
        (
            HostArray((1, 1, 4, 8), "bf16"),
            HostArray((1, 1, 4, 8), "bf16"),
            ValueError,
            "expected a dense fp32",
        ),
        (
            HostArray((1, 2, 4, 8), "bf16"),
            HostArray((1, 1, 4, 8), "fp32"),
            ValueError,
            "expected each extent 1 or that of dst",
        ),
        (
            HostArray((1, 1, 4, 8), "bf16", device=1),
            HostArray((1, 1, 4, 8), "fp32"),
            ValueError,
            "expected one device",
        ),
    ],
    ids=["dst-not-fp32", "src-extent", "device"],
)
def test_host_checks(src, dst, error, match):
    with pytest.raises(error, match=match):
        convert_bias_to_f32(src, dst)


def test_refuses_a_source_reach_past_i32():
    src = HostArray((1, 1, 2, 4), "bf16", strides=(0, 0, 2**31, 1))
    with pytest.raises(NotImplementedError, match="below 2"):
        convert_bias_to_f32(src, HostArray((1, 1, 2, 4), "fp32"))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "source_shape, pad",
    [((2, 4, 33, 70), 0), ((2, 1, 33, 70), 6), ((1, 4, 1, 1), 0), ((2, 4, 33, 1), 3)],
    ids=["full", "head-broadcast-padded", "row-broadcast", "key-broadcast-padded"],
)
def test_converts_on_the_device(dtype, source_shape, pad):
    current_device_arch_in(_ARCHES, "the bias conversion kernel")
    from rocke.runtime.device_array import DeviceArray, host_values

    full = (2, 4, 33, 70)
    values = np.random.default_rng(7).standard_normal(source_shape, np.float32)
    stored = encode(values, dtype)
    # A row pitch ``pad`` elements past the key extent, as a padded caller's has.
    padded = np.zeros((*source_shape[:3], source_shape[3] + pad), stored.dtype)
    padded[..., : source_shape[3]] = stored
    src = DeviceArray(padded, dtype=dtype, shape=source_shape)
    dst = DeviceArray(np.full(full, np.nan, np.float32))
    convert_bias_to_f32(src, dst)
    expected = np.broadcast_to(decode(stored, dtype), full)
    np.testing.assert_array_equal(host_values(dst), expected)
