# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import numpy as np

import hostnumerics as hv

FP32 = hv.ScalarType.Float32
FP64 = hv.ScalarType.Float64
EXACT = hv.ScalarConversionOptions(
    hv.IntegerRounding.TowardZero, hv.IntegerOverflow.Identity
)


class SoftmaxTests(unittest.TestCase):
    def test_softmax_along_each_axis(self):
        # Tutorial. Subtracting the larger value avoids exp(1000) overflow.
        # The second row is a constant shift of the first, with the same probabilities.
        x = hv.Tensor.from_values(FP64, [2, 2], [0, 1, 1000, 1001], EXACT)
        result = hv.reference_softmax(x, FP64, FP64, axis=1)
        p = 1 / (1 + np.e)
        np.testing.assert_allclose(
            hv.decode_to_numpy(result), [[p, 1 - p], [p, 1 - p]], rtol=1e-14
        )
        hv.reference_softmax_into(x, x, axis=0, accumulator_type=FP64)
        np.testing.assert_array_equal(hv.decode_to_numpy(x), [[0, 0], [1, 1]])

    def test_small_probabilities_contribute_to_the_denominator(self):
        # exp(-17) alone rounds away when added to 1 in FP32.
        values = np.full((2, 4096), -17, np.float32)
        values[0, 0] = values[1, -1] = 0
        x = hv.copy_from_numpy(values, layout="compact")
        result = hv.reference_softmax(x, FP32, FP32, axis=1)
        exp = np.exp(values.astype(np.float64))
        np.testing.assert_allclose(
            hv.decode_to_numpy(result), exp / exp.sum(axis=1, keepdims=True), rtol=2e-7
        )

    def test_nonfinite_softmax_slices(self):
        values = np.array(
            [[-np.inf, 0], [np.inf, 0], [-np.inf, -np.inf], [0, np.nan]], np.float32
        )
        x = hv.copy_from_numpy(values, layout="compact")
        result = hv.decode_to_numpy(hv.reference_softmax(x, FP32, FP32, axis=1))
        np.testing.assert_array_equal(result[0], [0, 1])
        self.assertTrue(np.isnan(result[1:]).all())

    def test_strided_softmax_matches_numpy(self):
        source = np.array(
            [[[1, -2], [3.25, 4], [-1.5, 0.5]], [[100, 2], [99, -3], [98, 1]]],
            np.float16,
        )[:, ::-1, :]
        x = hv.copy_from_numpy(source, layout="preserve")
        values = source.astype(np.float64)
        for axis in range(values.ndim):
            with self.subTest(axis=axis):
                result = hv.reference_softmax(x, FP32, FP32, axis=axis)
                self.assertEqual(result.strides, [6, 2, 1])
                self.assertEqual(result.offset, 0)
                exp = np.exp(values - values.max(axis=axis, keepdims=True))
                np.testing.assert_allclose(
                    hv.decode_to_numpy(result),
                    exp / exp.sum(axis=axis, keepdims=True),
                    rtol=1e-6,
                    atol=1e-7,
                )

    def test_complex_input_requires_zero_imaginary_part(self):
        for dtype in (np.complex64, np.complex128):
            with self.subTest(dtype=dtype):
                real = hv.copy_from_numpy(np.array([2, 2], dtype), layout="compact")
                result = hv.reference_softmax(real, FP32, FP32, axis=0)
                np.testing.assert_array_equal(hv.decode_to_numpy(result), [0.5, 0.5])
                # Check the imaginary part before narrowing to the FP32 accumulator.
                imag = 1e-100j if dtype == np.complex128 else 1j
                z = hv.copy_from_numpy(np.array([2, 2 + imag], dtype), layout="compact")
                with self.assertRaisesRegex(RuntimeError, "imaginary"):
                    hv.reference_softmax(z, FP32, FP32, axis=0)

    def test_invalid_axis_or_accumulator(self):
        x = hv.Tensor(FP32, hv.Shape([0, 3]))
        self.assertEqual(hv.reference_softmax(x, FP32, FP32, axis=1).shape, [0, 3])
        for axis, acc in ((0, FP32), (2, FP32), (1, hv.ScalarType.Int32)):
            with self.subTest(axis=axis, acc=acc), self.assertRaises(RuntimeError):
                hv.reference_softmax(x, FP32, acc, axis=axis)


class LayerNormTests(unittest.TestCase):
    def test_normalize_a_vector_and_return_scalar_statistics(self):
        # Tutorial. Mean 3 and population variance 3 give 1/sqrt(3 + 1) = 0.5.
        x = hv.Tensor.from_values(FP64, [4], [2, 2, 2, 6], EXACT)
        result = hv.reference_layer_norm(x, FP64, FP64, FP64, axis=0, epsilon=1)
        self.assertEqual(result.mean.shape, [])
        self.assertEqual(result.inverse_variance.shape, [])
        self.assertEqual(hv.decode_to_numpy(result.mean), 3)
        self.assertEqual(hv.decode_to_numpy(result.inverse_variance), 0.5)
        np.testing.assert_array_equal(
            hv.decode_to_numpy(result.output), [-0.5, -0.5, -0.5, 1.5]
        )

    def test_normalize_adjacent_values_with_a_large_offset(self):
        # The exact mean falls halfway between two representable FP32 values.
        values = np.array([[10000001, 10000000], [10000000, 10000001]], np.float32)
        x = hv.copy_from_numpy(values, layout="compact")
        result = hv.reference_layer_norm(x, FP32, FP32, FP32, axis=1, epsilon=1e-5)
        wide = values.astype(np.float64)
        mean = wide.mean(axis=1)
        inverse = 1 / np.sqrt(wide.var(axis=1) + 1e-5)
        np.testing.assert_array_equal(
            hv.decode_to_numpy(result.mean), mean.astype(np.float32)
        )
        np.testing.assert_allclose(
            hv.decode_to_numpy(result.inverse_variance), inverse, rtol=2e-7
        )
        np.testing.assert_allclose(
            hv.decode_to_numpy(result.output),
            (wide - mean[:, None]) * inverse[:, None],
            rtol=2e-7,
        )

    def test_layer_norm_when_squaring_would_overflow_or_underflow(self):
        values = np.array([[1e20, -1e20], [1e-30, -1e-30]], np.float32)
        x = hv.copy_from_numpy(values, layout="compact")
        result = hv.reference_layer_norm(x, FP32, FP32, FP32, axis=1, epsilon=0)
        np.testing.assert_allclose(
            hv.decode_to_numpy(result.inverse_variance), 1 / values[:, 0], rtol=2e-7
        )
        np.testing.assert_allclose(
            hv.decode_to_numpy(result.output), [[1, -1], [1, -1]]
        )

    def test_mean_retains_small_terms_when_large_terms_cancel(self):
        x = hv.Tensor.from_values(FP32, [3], [1e20, 1, -1e20], EXACT)
        result = hv.reference_layer_norm(x, FP32, FP32, FP32, axis=0, epsilon=0)
        np.testing.assert_allclose(hv.decode_to_numpy(result.mean), 1 / 3)

    def test_normalize_strided_slices_with_optional_affine_inputs(self):
        source = np.array(
            [[[1, -2], [3.25, 4], [-1.5, 0.5]], [[5, 2], [7, -3], [8.5, 1]]],
            np.float16,
        )[:, ::-1, :]
        x = hv.copy_from_numpy(source, layout="preserve")
        scale = np.array([1, 0.5, -2], np.float16)[::-1]
        bias = np.array([0.25, -0.5, 1], np.float32)
        gamma = hv.copy_from_numpy(scale, layout="preserve")
        beta = hv.copy_from_numpy_converted(bias, hv.ScalarType.BFloat16, EXACT)
        values = source.astype(np.float64)
        mean = values.mean(axis=1)
        inverse = 1 / np.sqrt(values.var(axis=1) + 1e-5)
        for g, b in ((None, None), (gamma, None), (None, beta), (gamma, beta)):
            with self.subTest(gamma=g is not None, beta=b is not None):
                result = hv.reference_layer_norm(
                    x, FP32, FP32, FP32, axis=1, epsilon=1e-5, gamma=g, beta=b
                )
                expected = (values - mean[:, None, :]) * inverse[:, None, :]
                if g is not None:
                    expected *= scale[:, None]
                if b is not None:
                    expected += bias[:, None]
                for tensor, reference in (
                    (result.output, expected),
                    (result.mean, mean),
                    (result.inverse_variance, inverse),
                ):
                    self.assertEqual(tensor.offset, 0)
                    self.assertEqual(
                        tensor.strides, [6, 2, 1] if reference.ndim == 3 else [2, 1]
                    )
                    np.testing.assert_allclose(
                        hv.decode_to_numpy(tensor), reference, rtol=1e-6, atol=1e-6
                    )

    def test_complex_values_in_input_or_affine_vectors(self):
        x = hv.Tensor.from_values(FP32, [2], [1, 2], EXACT)
        z = hv.copy_from_numpy(np.array([1, 1j], np.complex128), layout="compact")
        for field in ("input", "gamma", "beta"):
            args = {"input": x, field: z}
            with self.subTest(field=field), self.assertRaisesRegex(
                RuntimeError, "imaginary"
            ):
                hv.reference_layer_norm(
                    **args,
                    output_type=FP32,
                    statistics_type=FP32,
                    accumulator_type=FP32,
                    axis=0,
                    epsilon=1e-5,
                )

    def test_constant_slice_with_zero_epsilon(self):
        x = hv.Tensor.from_values(FP32, [2], [3, 3], EXACT)
        result = hv.reference_layer_norm(x, FP32, FP32, FP32, axis=0, epsilon=0)
        self.assertTrue(np.isnan(hv.decode_to_numpy(result.output)).all())
        with self.assertRaisesRegex(RuntimeError, "NaN"):
            hv.reference_layer_norm(
                x, hv.ScalarType.Int8, FP32, FP32, axis=0, epsilon=0
            )

    def test_invalid_options(self):
        x = hv.Tensor(FP32, hv.Shape([2, 3]))
        for invalid in (
            {"epsilon": -1},
            {"epsilon": np.inf},
            {"epsilon": np.nan},
            {"axis": 2},
            {"gamma": hv.Tensor(FP32, hv.Shape([2]))},
            {"beta": x},
            {"accumulator_type": hv.ScalarType.Float16},
        ):
            options = dict(axis=1, epsilon=1e-5, accumulator_type=FP32)
            options.update(invalid)
            with self.subTest(invalid=invalid), self.assertRaises(RuntimeError):
                hv.reference_layer_norm(x, FP32, FP32, **options)
