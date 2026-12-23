# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import numpy as np

import hostnumerics as hn

CONVERSION = hn.ScalarConversionOptions(
    hn.IntegerRounding.TowardZero, hn.IntegerOverflow.Identity
)


class AxisReductionTests(unittest.TestCase):
    def test_signed_maximum(self):
        # Tutorial: keep the reduced axis so the maximum broadcasts back over each row.
        x = hn.Tensor.from_values(
            hn.ScalarType.Float64, [2, 2], [-4, -1, -2, -3], CONVERSION
        )
        peaks = hn.max(x, axis=1, keepdims=True)
        np.testing.assert_array_equal(hn.decode_to_numpy(peaks), [[-1], [-2]])
        np.testing.assert_array_equal(hn.decode_to_numpy(hn.mean(x, 0)), [-3, -2])

        # Equal maxima retain the first sign in logical order.
        zeros = np.array([[0.0, -0.0], [-0.0, 0.0]], dtype=np.float32)[:, ::-1]
        x = hn.copy_from_numpy(zeros, layout="preserve")
        signs = np.signbit(hn.decode_to_numpy(hn.max(x, 1)))
        np.testing.assert_array_equal(signs, [True, False])

    def test_reversed_axes_and_broadcast(self):
        for dtype in (np.float32, np.float64):
            a = np.arange(24, dtype=dtype).reshape(2, 3, 4)[:, ::-1, ::-1]
            x = hn.copy_from_numpy(a, layout="preserve")
            for fn, oracle in ((hn.mean, np.mean), (hn.sum, np.sum), (hn.max, np.max)):
                for axis in range(-3, 3):
                    for keep in (True, False):
                        y = fn(x, axis, keepdims=keep)
                        self.assertEqual(y.type, x.type)
                        np.testing.assert_array_equal(
                            hn.decode_to_numpy(y), oracle(a, axis, keepdims=keep)
                        )
            repeated = x[:, :1, :].broadcast_to([2, 3, 4])
            np.testing.assert_array_equal(
                hn.decode_to_numpy(hn.sum(repeated, 1)), 3 * a[:, 0, :]
            )

    def test_float32_accumulates_in_double(self):
        # Added to 1 in Float32, each 2**-24 would round away. In double they
        # survive, and 1 + 2**-23 is a Float32 value.
        x = hn.copy_from_numpy(
            np.array([1, 2**-24, 2**-24], np.float32), layout="compact"
        )
        self.assertEqual(hn.sum(x, 0).item(), 1 + 2**-23)
        # A sum beyond the type's range becomes infinity.
        for dtype in (np.float32, np.float64):
            high = np.finfo(dtype).max
            y = hn.copy_from_numpy(np.array([high, high], dtype), layout="compact")
            self.assertEqual(hn.sum(y, 0).item(), np.inf)

    def test_float32_mean_divides_by_exact_count(self):
        # 2**24 + 1 rounds to 2**24 as a Float32, which would make this mean
        # overflow. A broadcast view avoids allocating the slice.
        high = float(np.finfo(np.float32).max)
        x = hn.Tensor.from_values(hn.ScalarType.Float32, [1], [high], CONVERSION)
        self.assertEqual(hn.mean(x.broadcast_to([2**24 + 1]), 0).item(), high)

    def test_nonfinite_slices(self):
        x = hn.copy_from_numpy(
            np.array([[np.inf, 2], [np.inf, -np.inf], [np.nan, 2], [-np.inf, -np.inf]]),
            layout="compact",
        )
        for fn in (hn.mean, hn.sum):
            np.testing.assert_array_equal(
                hn.decode_to_numpy(fn(x, 1)), [np.inf, np.nan, np.nan, -np.inf]
            )
        np.testing.assert_array_equal(
            hn.decode_to_numpy(hn.max(x, 1)), [np.inf, np.inf, np.nan, -np.inf]
        )

    def test_invalid_input(self):
        x = hn.Tensor(hn.ScalarType.Float64, hn.Shape([0, 3]))
        for fn in (hn.mean, hn.sum, hn.max):
            for axis in (-3, 2):
                with self.assertRaisesRegex(RuntimeError, "outside the input rank"):
                    fn(x, axis)
            with self.assertRaisesRegex(RuntimeError, "require Float32 or Float64"):
                fn(hn.Tensor(hn.ScalarType.Int32, hn.Shape([2])), 0)
