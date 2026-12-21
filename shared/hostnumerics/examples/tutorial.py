# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Executable walkthrough of the public Python API.

The numbered tests are intentionally small and ordered like a tutorial. CTest
runs this file so the examples stay synchronized with the extension module.
"""

import unittest

import numpy as np

import hostnumerics as hn


def real_recipe_last_dimension_fastest(component, seed):
    return hn.GenerationRecipe.real_only(
        component, seed, index_order=hn.LastDimensionFastest()
    )


class HostNumericsTutorial(unittest.TestCase):
    def test_01_create_and_convert_tensors(self):
        values = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        tensor = hn.copy_from_numpy(values, layout="compact")
        self.assertEqual(tensor.type, hn.ScalarType.Float32)
        self.assertEqual(tensor.shape, [2, 2])
        np.testing.assert_array_equal(hn.decode_to_numpy(tensor), values)

        # Converting to another ScalarType takes explicit conversion choices. Integer
        # destinations truncate and wrap, as a C++ cast does; the defaulted floating
        # choices round FP4 to nearest even.
        conversion = hn.ScalarConversionOptions(
            hn.IntegerRounding.TowardZero, hn.IntegerOverflow.ModuloWrap
        )
        fp4 = hn.copy_from_numpy_converted(
            np.asarray([0.0, 0.5, 1.0, 6.0], dtype=np.float32),
            hn.ScalarType.Float4E2M1,
            conversion,
        )
        self.assertEqual(len(fp4.storage), 2)
        np.testing.assert_array_equal(
            hn.decode_to_numpy(fp4),
            np.asarray([0.0, 0.5, 1.0, 6.0], dtype=np.float32),
        )

    def test_02_generate_reproducible_tensors(self):
        real = real_recipe_last_dimension_fastest(
            hn.GenerationRecipe.uniform_real(
                hn.UniformRealGenerationParameters(lower=-1.0, upper=1.0)
            ),
            seed=17,
        )
        first = hn.generate_tensor(hn.ScalarType.Float32, [8], real)
        replay = hn.generate_tensor(hn.ScalarType.Float32, [8], real)
        self.assertEqual(first.storage, replay.storage)

        integers = hn.generate_tensor(
            hn.ScalarType.Int32,
            [8],
            real_recipe_last_dimension_fastest(
                hn.GenerationRecipe.uniform_integer(
                    hn.UniformIntegerGenerationParameters(lower=1, upper=4)
                ),
                seed=27,
            ),
        )
        self.assertTrue(np.any(hn.decode_to_numpy(integers) != 0))

        complex_values = hn.generate_tensor(
            hn.ScalarType.ComplexFloat32,
            [8],
            hn.GenerationRecipe.cartesian(
                hn.GenerationRecipe.uniform_integer(
                    hn.UniformIntegerGenerationParameters(lower=1, upper=4)
                ),
                hn.GenerationRecipe.uniform_integer(
                    hn.UniformIntegerGenerationParameters(lower=-4, upper=-1)
                ),
                seed=37,
                index_order=hn.Permutation([0]),
            ),
        )
        self.assertTrue(np.all(hn.decode_to_numpy(complex_values).imag != 0))

    def test_03_compose_broadcast_tensor_operations(self):
        column = hn.copy_from_numpy(
            np.asarray([[1.0], [2.0]], dtype=np.float32), layout="compact"
        )
        row = hn.copy_from_numpy(
            np.asarray([[10.0, 20.0, 30.0]], dtype=np.float32), layout="compact"
        )
        result = 2.0 * column + row
        np.testing.assert_array_equal(
            hn.decode_to_numpy(result),
            np.asarray([[12.0, 22.0, 32.0], [14.0, 24.0, 34.0]], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            hn.decode_to_numpy(hn.relu(hn.clip(result, -20.0, 20.0))),
            np.asarray([[12.0, 20.0, 20.0], [14.0, 20.0, 20.0]], dtype=np.float32),
        )

    def test_04_multiply_matrices(self):
        a_values = np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        b_values = np.asarray([[7, 8], [9, 10], [11, 12]], dtype=np.float32)
        product = hn.matmul(
            hn.copy_from_numpy(a_values, layout="compact"),
            hn.copy_from_numpy(b_values, layout="compact"),
            output_type=hn.ScalarType.Float32,
            accumulator_type=hn.ScalarType.Float32,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hn.MathMode.Default,
            accumulation_rounding=hn.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
            backend=hn.GemmBackend.Automatic,
        )
        np.testing.assert_array_equal(hn.decode_to_numpy(product), a_values @ b_values)

        integer_product = hn.matmul(
            hn.copy_from_numpy(np.asarray([[2, 3]], dtype=np.int8), layout="compact"),
            hn.copy_from_numpy(np.asarray([[4], [5]], dtype=np.int8), layout="compact"),
            output_type=hn.ScalarType.Int32,
            accumulator_type=hn.ScalarType.Int32,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hn.MathMode.Default,
            accumulation_rounding=hn.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
            backend=hn.GemmBackend.Automatic,
        )
        np.testing.assert_array_equal(
            hn.decode_to_numpy(integer_product), np.asarray([[23]], dtype=np.int32)
        )

        complex_a = np.asarray([[1 + 1j, 2 - 1j]], dtype=np.complex64)
        complex_b = np.asarray([[3 + 0j], [1 + 2j]], dtype=np.complex64)
        complex_product = hn.matmul(
            hn.copy_from_numpy(complex_a, layout="compact"),
            hn.copy_from_numpy(complex_b, layout="compact"),
            output_type=hn.ScalarType.ComplexFloat32,
            accumulator_type=hn.ScalarType.ComplexFloat32,
            conjugate_a=True,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hn.MathMode.Default,
            accumulation_rounding=hn.AccumulationRounding.TypeDefault,
            conjugate_b=False,
            output_layout=None,
            backend=hn.GemmBackend.Automatic,
        )
        np.testing.assert_array_equal(
            hn.decode_to_numpy(complex_product),
            np.conjugate(complex_a) @ complex_b,
        )

        empty_product = hn.matmul(
            hn.copy_from_numpy(np.empty((2, 0), dtype=np.float32), layout="compact"),
            hn.copy_from_numpy(np.empty((0, 3), dtype=np.float32), layout="compact"),
            output_type=hn.ScalarType.Float32,
            accumulator_type=hn.ScalarType.Float32,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hn.MathMode.Default,
            accumulation_rounding=hn.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
            backend=hn.GemmBackend.Automatic,
        )
        np.testing.assert_array_equal(
            hn.decode_to_numpy(empty_product), np.zeros((2, 3), dtype=np.float32)
        )

    def test_05_generate_mxfp4_data_and_scales(self):
        recipe = real_recipe_last_dimension_fastest(
            hn.GenerationRecipe.uniform_real(
                hn.UniformRealGenerationParameters(lower=-1.0, upper=1.0)
            ),
            seed=47,
        )
        data = hn.MxDataGeneration.preserve_range(
            recipe, hn.MxRepresentedValueRange(lower=-1.0, upper=1.0)
        )
        options = hn.MxGenerationOptions(
            data_type=hn.ScalarType.Float4E2M1,
            scale_type=hn.ScalarType.E8M0,
            leading_dimension=32,
            block_axis=0,
            block_size=32,
            scale=hn.MxScaleGenerationMode.Derived,
        )
        mx = hn.generate_mx([32, 2], data, options)

        self.assertEqual(mx.data.type, hn.ScalarType.Float4E2M1)
        self.assertEqual(mx.scales.shape, [2, 1])
        self.assertEqual(mx.dequantize().shape, mx.data.shape)

    def test_06_use_reductions_normalization_and_sparsity(self):
        values = hn.copy_from_numpy(
            np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), layout="compact"
        )
        sums = hn.sum(values, axis=1)
        np.testing.assert_array_equal(hn.decode_to_numpy(sums), np.asarray([3.0, 7.0]))

        weights = hn.exp(values - hn.max(values, axis=1, keepdims=True))
        probabilities = weights / hn.sum(weights, axis=1, keepdims=True)
        np.testing.assert_allclose(
            np.sum(hn.decode_to_numpy(probabilities), axis=1),
            np.ones(2),
            rtol=1e-6,
        )

        conversion = hn.ScalarConversionOptions(
            hn.IntegerRounding.TowardZero, hn.IntegerOverflow.Identity
        )
        x = values.to(hn.ScalarType.Float64, conversion)
        d = x - hn.mean(x, axis=1, keepdims=True)
        normalized = d / hn.sqrt(hn.mean(d * d, axis=1, keepdims=True) + 1e-5)
        np.testing.assert_allclose(
            hn.decode_to_numpy(normalized), [[-1, 1], [-1, 1]], atol=2e-5
        )

        pattern = hn.StructuredSparsityPattern(
            axis=1,
            group_size=4,
            retained_elements=2,
            selection=hn.FixedStructuredSparsitySelection([0, 2]),
            index_order=hn.Permutation([0, 1]),
        )
        sparse = hn.apply_structured_sparsity(
            hn.copy_from_numpy(
                np.asarray([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32), layout="compact"
            ),
            pattern,
            emit_two_of_four_metadata=True,
        )
        self.assertEqual(hn.decode_to_numpy(sparse.pruned)[0, 1], 0.0)
        self.assertIsNotNone(sparse.retained_indices)
        self.assertIsNotNone(sparse.two_of_four_metadata)

    def test_07_inspect_a_comparison_failure(self):
        expected = hn.copy_from_numpy(
            np.asarray([1.0, 2.0, 3.0], dtype=np.float32), layout="compact"
        )
        observed = hn.copy_from_numpy(
            np.asarray([1.0, 9.0, 3.0], dtype=np.float32), layout="compact"
        )
        report = hn.compare(observed, expected, options=hn.ComparisonOptions())
        self.assertFalse(report.passed)
        self.assertEqual(report.mismatches, 1)
        self.assertTrue(
            str(report).startswith(
                "comparison failed: 1 of 3 compared elements mismatched"
            )
        )
        self.assertIn("index 1 [1]", str(report))

    def test_08_check_a_complex_fp16_product(self):
        # ComplexFloat16 stores an FP16 real code, then an FP16 imaginary code. Each component
        # converts as FP16 does: 1 + 2^-11 is halfway between 1 and the next FP16 value and
        # rounds to the even neighbor, 1.
        conversion = hn.ScalarConversionOptions(
            hn.IntegerRounding.TowardZero, hn.IntegerOverflow.ModuloWrap
        )
        a = hn.Tensor.from_values(
            hn.ScalarType.ComplexFloat16, [1, 2], [1 + 2**-11 + 1j, 2 - 1j], conversion
        )
        self.assertEqual(a.values, [1 + 1j, 2 - 1j])
        self.assertEqual(
            np.frombuffer(a.storage, dtype=np.uint16).tolist(),
            [0x3C00, 0x3C00, 0x4000, 0xBC00],
        )

        # A GPU complex FP16 GEMM accumulates in complex FP32, so the reference does too and
        # rounds each component of D once. Here D = (1 + i)(2048 + i) + (2 - i)(1)
        # = 2049 + 2048i. FP16 values between 2048 and 4096 are even integers, and the tie
        # 2049 rounds to 2048.
        b = hn.Tensor.from_values(
            hn.ScalarType.ComplexFloat16, [2, 1], [2048 + 1j, 1 + 0j], conversion
        )
        d = hn.matmul(
            a,
            b,
            output_type=hn.ScalarType.ComplexFloat16,
            accumulator_type=hn.ScalarType.ComplexFloat32,
            compute_type_a=None,
            compute_type_b=None,
            math_mode=hn.MathMode.Default,
            accumulation_rounding=hn.AccumulationRounding.TypeDefault,
            conjugate_a=False,
            conjugate_b=False,
            output_layout=None,
            backend=hn.GemmBackend.Automatic,
        )
        self.assertEqual(d.values, [2048 + 2048j])

        # A device result one FP16 step away in the imaginary part is one unit in the last
        # place of that component.
        device = hn.Tensor.from_values(
            hn.ScalarType.ComplexFloat16, [1, 1], [2048 + 2050j], conversion
        )
        options = hn.ComparisonOptions()
        options.ulp_type = hn.ScalarType.ComplexFloat16
        options.compute_ulp = True
        options.maximum_ulp_tolerance = 1.0
        report = hn.compare(device, d, options)
        self.assertEqual(report.maximum_ulp, 1.0)
        self.assertTrue(report.ulp_passed)


if __name__ == "__main__":
    unittest.main()
