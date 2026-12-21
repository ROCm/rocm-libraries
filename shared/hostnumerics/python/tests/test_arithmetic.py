# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import numpy as np

import hostnumerics as hn

CONVERSION = hn.ScalarConversionOptions(
    hn.IntegerRounding.TowardZero, hn.IntegerOverflow.Identity
)


class ArithmeticTests(unittest.TestCase):
    def test_broadcast_row_and_column(self):
        # Tutorial: a [2, 1] column and a [3] row produce a [2, 3] matrix.
        column = hn.Tensor.from_values(
            hn.ScalarType.Float32, [2, 1], [2, 8], CONVERSION
        )
        row = hn.Tensor.from_values(hn.ScalarType.Float32, [3], [1, 2, 4], CONVERSION)
        result = (column + 2 * row) / row
        np.testing.assert_array_equal(
            hn.decode_to_numpy(result), [[4, 3, 2.5], [10, 6, 4]]
        )
        np.testing.assert_array_equal(hn.decode_to_numpy(column), [[2], [8]])

    def test_strided_and_scalar_operands(self):
        for dtype in (np.float16, np.float32, np.float64):
            a = np.array([[1, 4, 9], [16, 25, 36]], dtype)[:, ::-1]
            x = hn.copy_from_numpy(a, layout="preserve")
            for y, expected in (
                (2 / hn.sqrt(x), 2 / np.sqrt(a)),
                (hn.exp(-x / 4), np.exp(-a / 4)),
                (hn.divide(5 - x, 2), (5 - a) / 2),
            ):
                with self.subTest(dtype=dtype, expected=expected):
                    self.assertEqual(y.type, x.type)
                    self.assertEqual(y.strides, [3, 1])
                    np.testing.assert_allclose(
                        hn.decode_to_numpy(y), expected, rtol=2 * np.finfo(dtype).eps
                    )

    def test_domains_and_shapes(self):
        x = hn.copy_from_numpy(np.array([0.0, -1.0], np.float64), layout="compact")
        np.testing.assert_array_equal(hn.decode_to_numpy(1 / x), [np.inf, -1])
        np.testing.assert_array_equal(hn.decode_to_numpy(hn.sqrt(x)), [0, np.nan])
        i = hn.copy_from_numpy(np.array([1, 2], np.int32), layout="compact")
        for op in (
            lambda: x + i,
            lambda: i / 2,
            lambda: hn.sqrt(i),
            lambda: hn.exp(i),
            lambda: x * hn.Tensor(hn.ScalarType.Float64, hn.Shape([3])),
        ):
            with self.assertRaises(RuntimeError):
                op()

    def test_negation_preserves_independent_complex_components(self):
        # Multiplying by complex(-1, 0) would also multiply infinity by zero.
        for dtype in (np.complex64, np.complex128):
            a = np.array([complex(np.inf, 2), complex(3, -np.inf), 0j], dtype)
            x = hn.copy_from_numpy(a, layout="compact")
            actual = hn.decode_to_numpy(-x)
            np.testing.assert_array_equal(actual, -a)
            np.testing.assert_array_equal(np.signbit(actual.real), np.signbit(-a.real))
            np.testing.assert_array_equal(np.signbit(actual.imag), np.signbit(-a.imag))

    def test_complex_and_int32(self):
        a = np.array([1 + 2j, -2j], np.complex64)
        x = hn.copy_from_numpy(a, layout="compact")
        np.testing.assert_array_equal(hn.decode_to_numpy((x + 1j) * x), (a + 1j) * a)
        b = np.array([2**31 - 1, -(2**31)], np.int32)
        y = hn.copy_from_numpy(b, layout="compact")
        np.testing.assert_array_equal(hn.decode_to_numpy(-y), -b)
        np.testing.assert_array_equal(hn.decode_to_numpy(2 * y - 1), 2 * b - 1)

    def test_numpy_scalars_preserve_values_in_both_operand_orders(self):
        for value, scalar, expected in (
            (np.complex64(1 + 2j), np.complex64(3 + 4j), 4 + 6j),
            (np.int32(0), np.int64(2**53 + 1), 1),
            (np.int32(0), np.uint64(2**64 - 1), -1),
            (np.float32(1), np.float32(0.5), 1.5),
        ):
            with self.subTest(scalar=scalar):
                x = hn.copy_from_numpy(np.asarray(value), layout="compact")
                self.assertEqual((x + scalar).item(), expected)
                self.assertEqual((scalar + x).item(), expected)
                self.assertEqual(hn.add(x, scalar).item(), expected)

    def test_numbers_round_once_to_the_tensor_type(self):
        # 1 + 2^-11 + 2^-30 is just above the FP16 tie 1 + 2^-11. Rounding it to FP32 first
        # would drop 2^-30 and leave a tie, which rounds down to 1.
        above_tie = 1 + 2**-11 + 2**-30
        self.assertEqual(float(np.float16(above_tie)), 1 + 2**-10)
        # The same holds for BF16 at 1 + 2^-8 and its neighbor 1 + 2^-7.
        for scalar_type, value, expected in (
            (hn.ScalarType.Float16, above_tie, 1 + 2**-10),
            (hn.ScalarType.BFloat16, 1 + 2**-8 + 2**-30, 1 + 2**-7),
            (
                hn.ScalarType.ComplexFloat16,
                complex(above_tie, -above_tie),
                complex(1 + 2**-10, -1 - 2**-10),
            ),
        ):
            with self.subTest(scalar_type=scalar_type):
                zero = hn.Tensor.from_values(scalar_type, [], [0], CONVERSION)
                self.assertEqual((zero + value).item(), expected)
                self.assertEqual((value + zero).item(), expected)

    def test_numpy_arrays_and_non_numeric_scalars_are_rejected(self):
        x = hn.Tensor.from_values(hn.ScalarType.Int32, [], [1], CONVERSION)
        for scalar in (np.array(2), np.datetime64(0, "ns")):
            with self.subTest(scalar=scalar):
                with self.assertRaises(TypeError):
                    _ = x + scalar
                with self.assertRaises(TypeError):
                    _ = scalar + x
