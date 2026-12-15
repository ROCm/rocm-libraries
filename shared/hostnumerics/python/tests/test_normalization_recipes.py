# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import numpy as np

import hostnumerics as hn

CONVERSION = hn.ScalarConversionOptions(
    hn.IntegerRounding.TowardZero, hn.IntegerOverflow.Identity
)


def softmax(x, axis):
    weights = hn.exp(x - hn.max(x, axis, keepdims=True))
    return weights / hn.sum(weights, axis, keepdims=True)


def layer_norm(x, axis, epsilon):
    # Widen before computing the mean, not just when squaring deviations.
    x = x.to(hn.ScalarType.Float64, CONVERSION)
    mu = hn.mean(x, axis)
    d = x - mu.expand_dims(axis)
    inv_std = 1 / hn.sqrt(hn.mean(d * d, axis) + epsilon)
    return d * inv_std.expand_dims(axis), mu, inv_std


class NormalizationRecipes(unittest.TestCase):
    def test_softmax_shifts_by_signed_maximum(self):
        x = hn.Tensor.from_values(
            hn.ScalarType.Float64, [3, 2], [0, 1, 1000, 1001, -1001, -1000], CONVERSION
        )
        p = 1 / (1 + np.e)
        np.testing.assert_allclose(
            hn.decode_to_numpy(softmax(x, 1)), [[p, 1 - p]] * 3, rtol=1e-14
        )

    def test_softmax_preserves_small_terms(self):
        # Adding exp(-17) directly to 1 in FP32 loses each small probability.
        a = np.full((2, 4096), -17, np.float32)
        a[0, 0] = a[1, -1] = 0
        result = softmax(hn.copy_from_numpy(a, layout="compact"), 1)
        weights = np.exp(a.astype(np.float64))
        np.testing.assert_allclose(
            hn.decode_to_numpy(result),
            weights / weights.sum(axis=1, keepdims=True),
            rtol=2e-7,
        )

    def test_nonfinite_softmax(self):
        a = np.array([[-np.inf, 0], [np.inf, 0], [-np.inf, -np.inf], [0, np.nan]])
        y = hn.decode_to_numpy(softmax(hn.copy_from_numpy(a, layout="compact"), 1))
        np.testing.assert_array_equal(y[0], [0, 1])
        self.assertTrue(np.isnan(y[1:]).all())

    def test_normalize_fp32_without_rounding_the_mean_or_squaring_in_fp32(self):
        for row, eps in (
            ([10000001, 10000000], 1e-5),
            ([1e20, -1e20], 0),
            ([1e-30, -1e-30], 0),
        ):
            a = np.array([row, row[::-1]], np.float32)
            x = hn.copy_from_numpy(a, layout="compact")
            y, mu, inv_std = layer_norm(x, 1, eps)
            wide = a.astype(np.float64)
            scale = 1 / np.sqrt(wide.var(axis=1) + eps)
            np.testing.assert_array_equal(hn.decode_to_numpy(mu), wide.mean(axis=1))
            np.testing.assert_allclose(hn.decode_to_numpy(inv_std), scale, rtol=2e-15)
            np.testing.assert_allclose(
                hn.decode_to_numpy(y),
                (wide - wide.mean(axis=1)[:, None]) * scale[:, None],
                rtol=2e-15,
            )

    def test_strided_input_and_affine_vector_on_middle_axis(self):
        a = np.array(
            [[[1, -2], [3.25, 4], [-1.5, 0.5]], [[5, 2], [7, -3], [8.5, 1]]],
            np.float16,
        )[:, ::-1, :]
        x = hn.copy_from_numpy(a, layout="preserve")
        w = a.astype(np.float64)
        for axis in range(3):
            p = softmax(x.to(hn.ScalarType.Float32, CONVERSION), axis)
            e = np.exp(w - w.max(axis=axis, keepdims=True))
            np.testing.assert_allclose(
                hn.decode_to_numpy(p),
                e / e.sum(axis=axis, keepdims=True),
                rtol=1e-6,
                atol=1e-7,
            )
        scale = np.array([1, 0.5, -2], np.float16)[::-1]
        bias = np.array([0.25, -0.5, 1], np.float32)
        gamma = hn.copy_from_numpy(scale, layout="preserve").to(
            hn.ScalarType.Float64, CONVERSION
        )
        beta = hn.copy_from_numpy_converted(
            bias, hn.ScalarType.BFloat16, CONVERSION
        ).to(hn.ScalarType.Float64, CONVERSION)
        y, mu, inv_std = layer_norm(x, 1, 1e-5)
        result = y * gamma[:, None] + beta[:, None]
        ref = (w - w.mean(axis=1, keepdims=True)) / np.sqrt(
            w.var(axis=1, keepdims=True) + 1e-5
        )
        np.testing.assert_allclose(
            hn.decode_to_numpy(result), ref * scale[:, None] + bias[:, None], atol=1e-14
        )
        self.assertEqual(mu.shape, [2, 2])
        self.assertEqual(inv_std.shape, [2, 2])
        self.assertEqual(result.strides, [6, 2, 1])

    def test_rank_zero_statistics_and_constant_input(self):
        x = hn.Tensor.from_values(
            hn.ScalarType.Float32, [3], [1e20, 1, -1e20], CONVERSION
        )
        _, mu, _ = layer_norm(x, 0, 0)
        self.assertEqual(mu.item(), 1 / 3)
        y, _, _ = layer_norm(x - x, 0, 0)
        self.assertTrue(np.isnan(hn.decode_to_numpy(y)).all())
