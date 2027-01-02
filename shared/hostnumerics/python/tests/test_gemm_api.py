# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from _hostnumerics_test_support import *  # noqa: F403


class GemmApiTests(unittest.TestCase):  # noqa: F405
    def test_public_api_uses_matmul_instead_of_fused_gemm(self):
        self.assertFalse(hasattr(hv, "reference_gemm"))
        self.assertFalse(hasattr(hv, "reference_gemm_into"))
        self.assertFalse(hasattr(native, "_GemmOptions"))
        self.assertFalse(hasattr(native, "_reference_gemm"))
        self.assertFalse(hasattr(native, "_reference_gemm_into"))

    def test_matmul_requires_numerical_and_execution_policy(self):
        operand = hv.copy_from_numpy(
            np.ones((2, 2), dtype=np.float64), layout="compact"
        )
        with self.assertRaises(TypeError):
            hv.matmul(operand, operand)
        with self.assertRaises(TypeError):
            hv.matmul(operand, operand, hv.ScalarType.Float64, hv.ScalarType.Float64)
        with self.assertRaises(TypeError):
            native._MatmulOptions()

    def test_dense_and_empty_selections_are_distinct(self):
        operand = hv.copy_from_numpy(np.ones((2, 2)), layout="compact")
        output = hv.copy_from_numpy(np.full((2, 2), -99.0), layout="compact")

        def run(**selection):
            hv.matmul_into(
                operand,
                operand,
                output,
                hv.ScalarType.Float64,
                backend=hv.GemmBackend.Blocked,
                **selection,
            )

        order = hv.Permutation.identity(2)
        with self.assertRaisesRegex(TypeError, "supplied together"):
            run(indices={0})
        with self.assertRaisesRegex(TypeError, "supplied together"):
            run(index_order=order)
        run(indices=set(), index_order=order)
        self.assertEqual(output.values, [-99] * 4)
        run()
        self.assertEqual(output.values, [2] * 4)

    def test_sampled_matmul_consumes_indices_once_before_writing(self):
        operand = hv.copy_from_numpy(np.ones((2, 2)), layout="compact")
        output = hv.copy_from_numpy(np.full((2, 2), -99.0), layout="compact")

        def run(indices):
            hv.matmul_into(
                operand,
                operand,
                output,
                hv.ScalarType.Float64,
                backend=hv.GemmBackend.Blocked,
                indices=indices,
                index_order=hv.Permutation.identity(2),
            )

        run(iter([0, 2]))
        self.assertEqual(output.values, [2, -99, 2, -99])
        with self.assertRaisesRegex(TypeError, "nonnegative integers"):
            run(iter([1, -1, 3]))
        self.assertEqual(output.values, [2, -99, 2, -99])

    def test_nonfinite_integer_inputs_and_results(self):
        real = hv.ScalarType.Float32
        integer = hv.ScalarType.Int32
        one = hv.Tensor.from_values(real, [1, 1], [1], CAST)
        for value in (np.nan, np.inf, -np.inf):
            operand = hv.Tensor.from_values(real, [1, 1], [value], CAST)
            # Integer accumulation converts on input. Floating accumulation
            # defers the conversion until the result is stored.
            for accumulator in (integer, real):
                with self.subTest(value=value, accumulator=accumulator):
                    with self.assertRaisesRegex(RuntimeError, "NaN|infinity"):
                        hv.matmul(
                            operand,
                            one,
                            integer,
                            accumulator,
                            backend=hv.GemmBackend.Blocked,
                        )

    def test_int32_accumulation_checks_the_rounded_operand(self):
        integer = hv.ScalarType.Int32
        one = hv.Tensor.from_values(integer, [1, 1], [1], CAST)

        def product(value):
            return hv.matmul(
                hv.Tensor.from_values(integer, [1, 1], [value], CAST),
                one,
                integer,
                integer,
                compute_type_a=hv.ScalarType.Float16,
                backend=hv.GemmBackend.Blocked,
            )

        self.assertEqual(product(65505).values, [65504])
        with self.assertRaisesRegex(RuntimeError, "infinity"):
            product(65520)

    def test_complex_scale_requires_complex_compute_type(self):
        real = hv.ScalarType.Float64
        cplx = hv.ScalarType.ComplexFloat64
        operand = hv.Tensor.from_values(real, [1, 1], [2.0], CAST)
        scale = hv.Tensor.from_values(cplx, [1], [3 + 4j], CAST)
        for side in ("a", "b"):
            with self.subTest(side=side):
                output = hv.Tensor.from_values(cplx, [1, 1], [-99j], CAST)

                def run(compute):
                    hv.matmul_into(
                        operand,
                        operand,
                        output,
                        cplx,
                        backend=hv.GemmBackend.Blocked,
                        **{
                            f"compute_type_{side}": compute,
                            f"pre_quantization_scales_{side}": [scale],
                        },
                    )

                with self.assertRaisesRegex(RuntimeError, "complex"):
                    run(real)
                self.assertEqual(output.values, [-99j])
                run(cplx)
                self.assertEqual(output.values, [12 + 16j])

    def test_real_scaling_stays_real_in_a_complex_product(self):
        real = hv.ScalarType.Float64
        cplx = hv.ScalarType.ComplexFloat64
        a = hv.Tensor.from_values(real, [1, 1], [float("inf")], CAST)
        b = hv.Tensor.from_values(cplx, [1, 1], [1 + 1j], CAST)
        scale = hv.Tensor.from_values(real, [], [2.0], CAST)

        result = hv.matmul(
            a,
            b,
            cplx,
            cplx,
            backend=hv.GemmBackend.Blocked,
            compute_type_a=real,
            pre_quantization_scales_a=[scale],
        )
        self.assertEqual(result.values, [complex(float("inf"), float("inf"))])

    def test_gemm_accepts_owned_inputs_and_scaling_tensors(self):
        a_values = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        b_values = np.asarray([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
        c_values = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        pre_scale_a = np.asarray([2.0, 3.0], dtype=np.float32)
        pre_scale_b = np.asarray([0.5, 2.0], dtype=np.float32)
        scale_alpha = np.asarray([1.0, 2.0], dtype=np.float32)
        scale_a = np.asarray([2.0, 3.0], dtype=np.float32)
        scale_b = np.asarray([4.0, 5.0], dtype=np.float32)
        bias = np.asarray([1.0, -2.0], dtype=np.float32)

        scaled_a = np.float32(a_values * pre_scale_a[:, None])
        scaled_b = np.float32(b_values * pre_scale_b[None, :])
        accumulation = matmul_float32(scaled_a, scaled_b)
        effective_alpha = np.float32(
            np.float32(
                np.float32(np.float32(0.5) * scale_a[:, None]) * scale_b[None, :]
            )
            * scale_alpha[:, None]
        )
        combined = np.float32(
            np.float32(effective_alpha * accumulation)
            + np.float32(np.float32(-1.0) * c_values)
        )
        expected = np.float32(np.float32(combined + bias[:, None]) * np.float32(0.25))

        result = reference_gemm(
            hv.copy_from_numpy(a_values, layout="compact"),
            hv.copy_from_numpy(b_values, layout="compact"),
            hv.copy_from_numpy(c_values, layout="compact"),
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            alpha=0.5,
            beta=-1.0,
            pre_quantization_scales_a=[
                hv.copy_from_numpy(pre_scale_a[:, None], layout="compact")
            ],
            pre_quantization_scales_b=[
                hv.copy_from_numpy(pre_scale_b, layout="compact")
            ],
            scale_alpha=hv.copy_from_numpy(scale_alpha[:, None], layout="compact"),
            scale_a=hv.copy_from_numpy(scale_a[:, None], layout="compact"),
            scale_b=hv.copy_from_numpy(scale_b, layout="compact"),
            bias=hv.copy_from_numpy(bias[:, None], layout="compact"),
            output_scale=0.25,
            backend=hv.GemmBackend.Blocked,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            indices=hv.IndexRange.all(c_values.size),
            index_order=hv.Permutation.identity(2),
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
        )
        np.testing.assert_array_equal(hv.decode_to_numpy(result), expected)

    def test_gemm_api_requires_explicit_c(self):
        self.assertFalse(hasattr(hv, "GemmOptions"))
        self.assertFalse(hasattr(hv, "GemmEpilogue"))
        self.assertFalse(hasattr(hv.GemmBackend, "Pointwise"))
        self.assertFalse(hasattr(hv.GemmBackend, "Blas"))
        self.assertFalse(hasattr(hv.GemmBackend, "Mixed"))

        a_values = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        b_values = np.asarray([[5.0], [6.0]], dtype=np.float32)
        operand_a = hv.copy_from_numpy(a_values, layout="compact")
        operand_b = hv.copy_from_numpy(b_values, layout="compact")
        np.testing.assert_array_equal(
            hv.decode_to_numpy(
                reference_gemm(
                    operand_a,
                    operand_b,
                    hv.Tensor(hv.ScalarType.Float32, hv.Shape([2, 1])),
                    hv.ScalarType.Float32,
                    hv.ScalarType.Float32,
                    alpha=1.0,
                    beta=0.0,
                    compute_type_a=None,
                    compute_type_b=None,
                    math_mode=hv.MathMode.Default,
                    indices=hv.IndexRange.all(2),
                    index_order=hv.Permutation.identity(2),
                    backend=hv.GemmBackend.Automatic,
                    accumulation_rounding=hv.AccumulationRounding.TypeDefault,
                    conjugate_a=False,
                    conjugate_b=False,
                    output_layout=None,
                ),
            ),
            a_values @ b_values,
        )

        with self.assertRaises(TypeError):
            reference_gemm(
                operand_a,
                operand_b,
                alpha=1.0,
                beta=0.0,
                compute_type_a=None,
                compute_type_b=None,
                math_mode=hv.MathMode.Default,
                indices=hv.IndexRange.all(operand_a.shape[-2] * operand_b.shape[-1]),
                index_order=hv.Permutation.identity(2),
                backend=hv.GemmBackend.Automatic,
                accumulation_rounding=hv.AccumulationRounding.TypeDefault,
                conjugate_a=False,
                conjugate_b=False,
                output_layout=None,
            )

    def test_gemm_coefficients_accept_native_and_rank_zero_values(self):
        a = hv.copy_from_numpy(np.asarray([[2.0]], dtype=np.float32), layout="compact")
        b = hv.copy_from_numpy(np.asarray([[3.0]], dtype=np.float32), layout="compact")
        c = hv.copy_from_numpy(np.asarray([[5.0]], dtype=np.float32), layout="compact")
        alpha = hv.copy_from_numpy(np.asarray(4.0, dtype=np.float32), layout="compact")

        result = reference_gemm(
            a,
            b,
            c,
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            alpha=alpha,
            beta=2.0,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            indices=hv.IndexRange.all(1),
            index_order=hv.Permutation.identity(2),
            backend=hv.GemmBackend.Automatic,
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(result), np.asarray([[34.0]], dtype=np.float32)
        )

        with self.assertRaisesRegex(RuntimeError, "rank-zero"):
            reference_gemm(
                a,
                b,
                c,
                hv.ScalarType.Float32,
                hv.ScalarType.Float32,
                alpha=a,
                beta=0.0,
                compute_type_a=None,
                compute_type_b=None,
                math_mode=hv.MathMode.Default,
                indices=hv.IndexRange.all(1),
                index_order=hv.Permutation.identity(2),
                backend=hv.GemmBackend.Automatic,
                accumulation_rounding=hv.AccumulationRounding.TypeDefault,
                conjugate_a=False,
                conjugate_b=False,
                output_layout=None,
            )

    def test_gemm_options_apply_operand_quantization_and_block_scales(self):
        operand_a = hv.copy_from_numpy(
            np.full((1, 8), 1.5, dtype=np.float32), layout="compact"
        )
        operand_b = hv.copy_from_numpy(
            np.full((8, 1), 2.0, dtype=np.float32), layout="compact"
        )
        result = reference_gemm(
            operand_a,
            operand_b,
            hv.Tensor(hv.ScalarType.Float32, hv.Shape([1, 1])),
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            compute_type_a=hv.ScalarType.Float16,
            compute_type_b=hv.ScalarType.BFloat16,
            pre_quantization_scales_a=[
                hv.copy_from_numpy(
                    np.asarray([2.0], dtype=np.float32), layout="compact"
                )
            ],
            pre_quantization_scales_b=[
                hv.copy_from_numpy(
                    np.asarray([0.5], dtype=np.float32), layout="compact"
                )
            ],
            block_scale_a=hv.MatmulBlockScale(
                hv.copy_from_numpy(
                    np.asarray([[2.0, 4.0]], dtype=np.float32), layout="compact"
                ),
                4,
            ),
            block_scale_b=hv.MatmulBlockScale(
                hv.copy_from_numpy(
                    np.asarray([[3.0, 5.0]], dtype=np.float32), layout="compact"
                ),
                4,
            ),
            alpha=1.0,
            beta=0.0,
            math_mode=hv.MathMode.Default,
            indices=hv.IndexRange.all(1),
            index_order=hv.Permutation.identity(2),
            backend=hv.GemmBackend.Automatic,
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(result), np.asarray([[312.0]], dtype=np.float32)
        )

    def test_gemm_options_conjugate_operands(self):
        a_values = np.asarray(
            [[1.0 + 2.0j, 3.0 - 4.0j], [-2.0 + 0.5j, 1.5 + 3.0j]],
            dtype=np.complex64,
        )
        b_values = np.asarray([[2.0 - 1.0j], [0.5 + 2.0j]], dtype=np.complex64)
        operand_a = hv.copy_from_numpy(a_values, layout="compact")
        operand_b = hv.copy_from_numpy(b_values, layout="compact")
        result = reference_gemm(
            operand_a,
            operand_b,
            hv.Tensor(hv.ScalarType.ComplexFloat32, hv.Shape([2, 1])),
            hv.ScalarType.ComplexFloat32,
            hv.ScalarType.ComplexFloat32,
            conjugate_a=True,
            alpha=1.0,
            beta=0.0,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            indices=hv.IndexRange.all(2),
            index_order=hv.Permutation.identity(2),
            backend=hv.GemmBackend.Automatic,
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_b=False,
            output_layout=None,
        )
        np.testing.assert_allclose(
            hv.decode_to_numpy(result),
            np.conjugate(a_values) @ b_values,
            rtol=1e-6,
            atol=1e-6,
        )

    def test_gemm_into_writes_affine_output_for_blocked_execution(self):
        a_values = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        b_values = np.asarray([[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]], dtype=np.float32)
        output_layout = hv.Layout(hv.Shape([2, 3]), [9, 2], 1)
        operand_a = hv.copy_from_numpy(a_values, layout="compact")
        operand_b = hv.copy_from_numpy(b_values, layout="compact")
        c = hv.Tensor(hv.ScalarType.Float32, hv.Shape([2, 3]))
        result = hv.Tensor(hv.ScalarType.Float32, output_layout)
        reference_gemm_into(
            operand_a,
            operand_b,
            c,
            result,
            accumulator_type=hv.ScalarType.Float32,
            backend=hv.GemmBackend.Blocked,
            alpha=1.0,
            beta=0.0,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            indices=hv.IndexRange.all(2 * 3),
            index_order=hv.Permutation.identity(2),
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
        )
        expected = a_values @ b_values
        np.testing.assert_array_equal(hv.decode_to_numpy(result), expected)
        self.assertEqual(result.strides, [9, 2])
        self.assertEqual(result.offset, 1)

        automatic = hv.Tensor(hv.ScalarType.Float32, output_layout)
        reference_gemm_into(
            operand_a,
            operand_b,
            c,
            automatic,
            accumulator_type=hv.ScalarType.Float32,
            backend=hv.GemmBackend.Automatic,
            alpha=1.0,
            beta=0.0,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            indices=hv.IndexRange.all(expected.size),
            index_order=hv.Permutation.identity(2),
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
        )
        np.testing.assert_array_equal(hv.decode_to_numpy(automatic), expected)

        storage = np.frombuffer(result.storage, dtype=np.float32)
        expected_storage = np.zeros(15, dtype=np.float32)
        expected_storage[[1, 3, 5, 10, 12, 14]] = expected.reshape(-1)
        np.testing.assert_array_equal(storage, expected_storage)

    def test_selected_output_gemm(self):
        a = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        b = np.asarray([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
        c = np.zeros((2, 2), dtype=np.float32)
        observed = reference_gemm(
            hv.copy_from_numpy(a, layout="compact"),
            hv.copy_from_numpy(b, layout="compact"),
            hv.copy_from_numpy(c, layout="compact"),
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            indices=set([0, 3]),
            index_order=hv.Permutation.identity(2),
            alpha=1.0,
            beta=0.0,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            backend=hv.GemmBackend.Automatic,
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(observed),
            np.asarray([[19.0, 0.0], [0.0, 50.0]], dtype=np.float32),
        )
        blocked = reference_gemm(
            hv.copy_from_numpy(a, layout="compact"),
            hv.copy_from_numpy(b, layout="compact"),
            hv.copy_from_numpy(c, layout="compact"),
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            indices=set([0, 3]),
            index_order=hv.Permutation.identity(2),
            backend=hv.GemmBackend.Blocked,
            alpha=1.0,
            beta=0.0,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hv.MathMode.Default,
            accumulation_rounding=hv.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(blocked),
            np.asarray([[19.0, 0.0], [0.0, 50.0]], dtype=np.float32),
        )
        self.assertEqual(
            hv.prime_index_range(logical_elements=10, requested_elements=3).indices(),
            [0, 3, 6, 9],
        )
