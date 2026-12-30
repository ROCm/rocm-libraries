# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from _hostnumerics_test_support import *  # noqa: F403


class GemmFloatingTests(unittest.TestCase):  # noqa: F405
    def test_matmul_matches_numpy_and_supports_empty_reduction(self):
        a_values = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        b_values = np.asarray([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]], dtype=np.float32)
        a = hv.copy_from_numpy(a_values, layout="compact")
        b = hv.copy_from_numpy(b_values, layout="compact")

        np.testing.assert_array_equal(
            hv.decode_to_numpy(
                hv.matmul(
                    a,
                    b,
                    output_type=hv.ScalarType.Float32,
                    accumulator_type=hv.ScalarType.Float32,
                    compute_type_a=None,
                    compute_type_b=None,
                    math_mode=hv.MathMode.Default,
                    accumulation_rounding=hv.AccumulationRounding.TypeDefault,
                    conjugate_a=False,
                    conjugate_b=False,
                    output_layout=None,
                    backend=hv.GemmBackend.Automatic,
                ),
            ),
            a_values @ b_values,
        )

        output = hv.copy_from_numpy(
            np.full((2, 2), -99.0, dtype=np.float32), layout="compact"
        )
        self.assertIsNone(
            hv.matmul_into(
                a,
                b,
                output,
                accumulator_type=hv.ScalarType.Float32,
                compute_type_a=None,
                compute_type_b=None,
                math_mode=hv.MathMode.Default,
                accumulation_rounding=hv.AccumulationRounding.TypeDefault,
                conjugate_a=False,
                conjugate_b=False,
                indices=hv.IndexRange.all(2 * 2),
                index_order=hv.Permutation.identity(2),
                backend=hv.GemmBackend.Automatic,
            )
        )
        np.testing.assert_array_equal(hv.decode_to_numpy(output), a_values @ b_values)

        empty_a = hv.copy_from_numpy(
            np.empty((2, 0), dtype=np.float32), layout="compact"
        )
        empty_b = hv.copy_from_numpy(
            np.empty((0, 3), dtype=np.float32), layout="compact"
        )
        empty_product = hv.matmul(
            empty_a,
            empty_b,
            output_type=hv.ScalarType.Float32,
            accumulator_type=hv.ScalarType.Float32,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
            backend=hv.GemmBackend.Automatic,
        )
        self.assertEqual(empty_product.shape, [2, 3])
        np.testing.assert_array_equal(
            hv.decode_to_numpy(empty_product), np.zeros((2, 3), dtype=np.float32)
        )

    def test_float32_gemm_matches_numpy(self):
        a = np.arange(15, dtype=np.float32).reshape(3, 5) - 4
        b = np.arange(20, dtype=np.float32).reshape(5, 4) - 7
        c = np.arange(12, dtype=np.float32).reshape(3, 4)
        observed = reference_gemm(
            hv.copy_from_numpy(a, layout="compact"),
            hv.copy_from_numpy(b, layout="compact"),
            hv.copy_from_numpy(c, layout="compact"),
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            alpha=2.0,
            beta=-1.0,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            indices=hv.IndexRange.all(c.size),
            index_order=hv.Permutation.identity(2),
            backend=hv.GemmBackend.Automatic,
            output_conversion=hv.OutputConversion.Default,
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
        )
        expected = 2.0 * (a @ b) - c
        np.testing.assert_array_equal(hv.decode_to_numpy(observed), expected)
        blocked = reference_gemm(
            hv.copy_from_numpy(a, layout="compact"),
            hv.copy_from_numpy(b, layout="compact"),
            hv.copy_from_numpy(c, layout="compact"),
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            alpha=2.0,
            beta=-1.0,
            backend=hv.GemmBackend.Blocked,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            indices=hv.IndexRange.all(c.size),
            index_order=hv.Permutation.identity(2),
            output_conversion=hv.OutputConversion.Default,
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
        )
        np.testing.assert_array_equal(hv.decode_to_numpy(blocked), expected)

    def test_zero_gemm_scalars_suppress_non_finite_operands(self):
        finite_c = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        finite_a = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        finite_b = np.asarray([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
        alpha_zero = reference_gemm(
            hv.copy_from_numpy(
                np.full((2, 2), np.nan, dtype=np.float32), layout="compact"
            ),
            hv.copy_from_numpy(
                np.full((2, 2), np.inf, dtype=np.float32), layout="compact"
            ),
            hv.copy_from_numpy(finite_c, layout="compact"),
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            alpha=0.0,
            beta=2.0,
            backend=hv.GemmBackend.Blocked,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            indices=hv.IndexRange.all(finite_c.size),
            index_order=hv.Permutation.identity(2),
            output_conversion=hv.OutputConversion.Default,
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
        )
        np.testing.assert_array_equal(hv.decode_to_numpy(alpha_zero), 2.0 * finite_c)

        beta_zero = reference_gemm(
            hv.copy_from_numpy(finite_a, layout="compact"),
            hv.copy_from_numpy(finite_b, layout="compact"),
            hv.copy_from_numpy(
                np.full((2, 2), np.inf, dtype=np.float32), layout="compact"
            ),
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            alpha=1.0,
            beta=0.0,
            backend=hv.GemmBackend.Blocked,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            indices=hv.IndexRange.all(4),
            index_order=hv.Permutation.identity(2),
            output_conversion=hv.OutputConversion.Default,
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(beta_zero), finite_a @ finite_b
        )

    def test_gemm_finalization_matches_numpy(self):
        a = np.asarray([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)
        b = np.asarray([[5.0, 6.0], [-7.0, 8.0]], dtype=np.float32)
        c = np.asarray([[2.0, -3.0], [4.0, 5.0]], dtype=np.float32)
        alpha = np.float32(0.75)
        beta = np.float32(-0.5)
        scale_c = np.float32(2.0)
        output_scale = np.float32(1.25)

        accumulation = matmul_float32(a, b)
        combined = np.float32(
            np.float32(alpha * accumulation) + np.float32(beta * scale_c * c)
        )
        expected = np.float32(np.maximum(combined, np.float32(0.0)) * output_scale)

        product = hv.matmul(
            hv.copy_from_numpy(a, layout="compact"),
            hv.copy_from_numpy(b, layout="compact"),
            hv.ScalarType.Float32,
            accumulator_type=hv.ScalarType.Float32,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
            backend=hv.GemmBackend.Automatic,
        )
        combined_tensor = hv.add(
            hv.multiply(product, float(alpha), output_type=None, compute_type=None),
            hv.multiply(
                hv.copy_from_numpy(c, layout="compact"),
                float(beta * scale_c),
                output_type=None,
                compute_type=None,
            ),
            output_type=None,
            compute_type=None,
        )
        observed = hv.reference_epilogue(
            combined_tensor,
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            activation=hv.Activation.Relu,
            output_scale=float(output_scale),
            activation_application=hv.ActivationApplication.Forward,
            auxiliary_scale=complex(1.0, 0.0),
            activation_parameter0=0.0,
            activation_parameter1=0.0,
            output_conversion=hv.OutputConversion.Default,
            include_raw_output=False,
            include_amax=False,
            indices=hv.IndexRange.all(c.size),
            index_order=hv.Permutation.identity(2),
        ).output
        np.testing.assert_array_equal(hv.decode_to_numpy(observed), expected)

    def test_float64_gemm_matches_numpy(self):
        a = np.asarray([[0.25, -1.5], [2.0, 3.25]], dtype=np.float64)
        b = np.asarray([[4.0, 0.5], [-2.0, 1.25]], dtype=np.float64)
        c = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        observed = reference_gemm(
            hv.copy_from_numpy(a, layout="compact"),
            hv.copy_from_numpy(b, layout="compact"),
            hv.copy_from_numpy(c, layout="compact"),
            hv.ScalarType.Float64,
            hv.ScalarType.Float64,
            alpha=1.25,
            beta=0.5,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            indices=hv.IndexRange.all(c.size),
            index_order=hv.Permutation.identity(2),
            backend=hv.GemmBackend.Automatic,
            output_conversion=hv.OutputConversion.Default,
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
        )
        expected = 1.25 * (a @ b) + 0.5 * c
        np.testing.assert_allclose(
            hv.decode_to_numpy(observed), expected, rtol=1e-15, atol=0.0
        )

    def test_complex_gemm_matches_numpy(self):
        a = np.asarray(
            [[1.0 + 2.0j, 3.0 - 1.0j], [-2.0 + 0.5j, 4.0 + 3.0j]],
            dtype=np.complex64,
        )
        b = np.asarray([[2.0 - 1.0j], [0.5 + 3.0j]], dtype=np.complex64)
        c = np.asarray([[1.0j], [2.0 - 1.0j]], dtype=np.complex64)
        alpha = 0.5 + 0.25j
        beta = -1.0 + 0.5j
        observed = reference_gemm(
            hv.copy_from_numpy(a, layout="compact"),
            hv.copy_from_numpy(b, layout="compact"),
            hv.copy_from_numpy(c, layout="compact"),
            hv.ScalarType.ComplexFloat32,
            hv.ScalarType.ComplexFloat32,
            alpha=alpha,
            beta=beta,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            indices=hv.IndexRange.all(c.size),
            index_order=hv.Permutation.identity(2),
            backend=hv.GemmBackend.Automatic,
            output_conversion=hv.OutputConversion.Default,
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
        )
        expected = alpha * (a @ b) + beta * c
        np.testing.assert_allclose(
            hv.decode_to_numpy(observed), expected, rtol=1e-6, atol=1e-6
        )
