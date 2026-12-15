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

    def test_reversed_axes_and_broadcast(self):
        a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)[:, ::-1, ::-1]
        x = hn.copy_from_numpy(a, layout="preserve")
        for fn, oracle in ((hn.mean, np.mean), (hn.sum, np.sum), (hn.max, np.max)):
            for axis in range(3):
                for keep in (True, False):
                    y = fn(x, axis, keepdims=keep)
                    np.testing.assert_array_equal(
                        hn.decode_to_numpy(y), oracle(a, axis, keepdims=keep)
                    )
        repeated = x[:, :1, :].broadcast_to([2, 3, 4])
        np.testing.assert_array_equal(
            hn.decode_to_numpy(hn.sum(repeated, 1)), 3 * a[:, 0, :]
        )

    def test_cancellation_and_finite_means(self):
        for dtype in (np.float32, np.float64):
            high = np.finfo(dtype).max
            tiny = np.finfo(dtype).smallest_subnormal
            # The last case overflows before it cancels. Its mean, 0.6 * tiny,
            # rounds to tiny.
            for values, total, mean in (
                ([1e20, 1, -1e20], 1, dtype(1 / 3)),
                ([2.0**120, 2.0**60, 1, -(2.0**60), -(2.0**120)], 1, dtype(0.2)),
                ([high, high, -high, -high, 3 * tiny], 3 * tiny, tiny),
            ):
                with self.subTest(dtype=dtype, values=values):
                    x = hn.copy_from_numpy(np.array(values, dtype), layout="compact")
                    self.assertEqual(hn.sum(x, 0).item(), total)
                    self.assertEqual(hn.mean(x, 0).item(), mean)
            for n in (2, 3):
                y = hn.copy_from_numpy(np.full(n, high, dtype), layout="compact")
                self.assertEqual(hn.sum(y, 0).item(), np.inf)
            # Dividing the rounded Float64 sum of five copies would lose one unit in
            # the last place, for the largest value and for the largest below 2.
            for value in (high, np.nextafter(dtype(2), dtype(0))):
                for n in (2, 3, 5):
                    with self.subTest(dtype=dtype, value=value, n=n):
                        y = hn.copy_from_numpy(
                            np.full(n, value, dtype), layout="compact"
                        )
                        self.assertEqual(hn.mean(y, 0).item(), value)
            z = hn.copy_from_numpy(
                np.array([[high, high, -high], [high, high, -np.inf]], dtype),
                layout="compact",
            )
            np.testing.assert_array_equal(
                hn.decode_to_numpy(hn.sum(z, 1)), [high, -np.inf]
            )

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
            with self.assertRaisesRegex(RuntimeError, "exceeds input rank"):
                fn(x, 2)
            with self.assertRaisesRegex(RuntimeError, "require Float32 or Float64"):
                fn(hn.Tensor(hn.ScalarType.Int32, hn.Shape([2])), 0)
