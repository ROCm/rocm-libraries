# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`TensorDesc.reinterpret`: the same bytes as another element type (the f8 "f16 view")."""

from __future__ import annotations

import pytest

from rocke.core.ir import F16, F32, FP8E4M3
from rocke.tiling import make_tensor_desc


def test_f8_viewed_as_f16_halves_the_last_length_and_the_row_stride():
    f8 = make_tensor_desc((64, 256), (1024, 1), FP8E4M3)

    view = f8.reinterpret(F16)

    assert (view.lengths, view.strides, view.dtype) == ((64, 128), (512, 1), F16)


def test_f16_viewed_as_f8_doubles_them():
    f16 = make_tensor_desc((64, 128), (512, 1), F16)

    view = f16.reinterpret(FP8E4M3)

    assert (view.lengths, view.strides) == ((64, 256), (1024, 1))


def test_the_view_covers_the_same_number_of_bytes():
    f8 = make_tensor_desc((8, 3, 64), (192, 64, 1), FP8E4M3)

    view = f8.reinterpret(F32)

    assert view.element_span * 4 == f8.element_span
    assert view.strides == (48, 16, 1)


def test_a_round_trip_returns_the_original():
    f8 = make_tensor_desc((16, 512), (640, 1), FP8E4M3)

    assert f8.reinterpret(F16).reinterpret(FP8E4M3) == f8


def test_the_same_dtype_is_the_identity():
    desc = make_tensor_desc((16, 32), (32, 1), F16)

    assert desc.reinterpret(F16) == desc


def test_an_odd_length_does_not_divide_into_f16_pairs():
    with pytest.raises(ValueError, match="length of the last axis 255 does not divide"):
        make_tensor_desc((64, 255), (256, 1), FP8E4M3).reinterpret(F16)


def test_an_odd_row_stride_is_refused():
    with pytest.raises(ValueError, match="stride of axis 0 257 does not divide"):
        make_tensor_desc((64, 256), (257, 1), FP8E4M3).reinterpret(F16)


def test_a_last_axis_that_is_not_contiguous_is_refused():
    with pytest.raises(ValueError, match="contiguous last axis"):
        make_tensor_desc((64, 256), (1, 64), FP8E4M3).reinterpret(F16)


def test_the_view_extents_are_the_ones_the_f8_kernel_computes_by_hand():
    """`tiling_gemm_general_f8` addresses A and B through raw buffers and computes the view extents
    itself: `kv = K_LEN // 2` and `tkv = tile_k // 2`, in f16 elements. `reinterpret` gives the same
    numbers, so a descriptor can replace that arithmetic."""
    K, tile_k, lda = 4096, 128, 4096

    view = make_tensor_desc((128, K), (lda, 1), FP8E4M3).reinterpret(F16)
    tile = make_tensor_desc((256, tile_k), (tile_k, 1), FP8E4M3).reinterpret(F16)

    assert view.lengths[-1] == K // 2
    assert view.strides[0] == lda // 2
    assert tile.lengths[-1] == tile_k // 2
