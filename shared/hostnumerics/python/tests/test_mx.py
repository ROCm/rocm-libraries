# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from _hostnumerics_test_support import *  # noqa: F403


class MxTests(unittest.TestCase):  # noqa: F405
    def test_decodes_unsigned_codes_with_a_shared_zero_point(self):
        # Tutorial. Three codes at block size two require two scales.
        exact = hv.ScalarConversionOptions(
            hv.IntegerRounding.TowardZero, hv.IntegerOverflow.Identity
        )
        data = hv.Tensor.from_values(hv.ScalarType.UInt4, [1, 3], [0, 7, 15], exact)
        scales = hv.Tensor.from_values(hv.ScalarType.Float32, [1, 2], [2, 0.5], exact)
        zero = hv.Tensor.from_values(hv.ScalarType.UInt4, [], [8], exact)
        result = hv.dequantize_blocks(
            data,
            scales,
            block_axis=1,
            block_size=2,
            output_type=hv.ScalarType.Float16,
            zero_points=zero,
        )
        # Codes 0 and 7 form the first block and use scale 2. Code 15 forms the
        # partial second block and uses scale 0.5. Each code subtracts zero point 8:
        # (0 - 8) * 2 = -16, (7 - 8) * 2 = -2 and (15 - 8) * 0.5 = 3.5.
        np.testing.assert_array_equal(hv.decode_to_numpy(result), [[-16, -2, 3.5]])

    def test_absent_leading_dimension_means_contiguous_columns(self):
        options = hv.MxGenerationOptions(
            data_type=hv.ScalarType.Float4E2M1,
            scale_type=hv.ScalarType.E8M0,
            leading_dimension=None,
            block_axis=0,
            block_size=4,
            scale=hv.MxScaleGenerationMode.Derived,
        )
        data_generation = hv.MxDataGeneration.quantize(
            real_generation_recipe_last_dimension_fastest(
                hv.GenerationRecipe.uniform_real(
                    hv.UniformRealGenerationParameters(-1, 1)
                ),
                seed=0,
            )
        )
        self.assertEqual(
            hv.generate_mx((5, 3), data_generation, options).data.strides, [1, 5]
        )
        options.leading_dimension = 0
        with self.assertRaises(RuntimeError):
            hv.generate_mx((5, 3), data_generation, options)

    def test_mx_generation_matches_decoded_numpy_values(self):
        for dimensions, block_axis in (((64, 3), 0), ((3, 64), 1)):
            with self.subTest(dimensions=dimensions, block_axis=block_axis):
                data_generation = hv.MxDataGeneration.preserve_range(
                    real_generation_recipe_last_dimension_fastest(
                        hv.GenerationRecipe.uniform_real(
                            hv.UniformRealGenerationParameters(-1, 1)
                        ),
                        seed=0,
                    ),
                    hv.MxRepresentedValueRange(-1, 1),
                )
                options = hv.MxGenerationOptions(
                    data_type=hv.ScalarType.Float4E2M1,
                    scale_type=hv.ScalarType.E8M0,
                    leading_dimension=dimensions[0],
                    block_axis=block_axis,
                    block_size=32,
                    scale=hv.MxScaleGenerationMode.Derived,
                )

                first = hv.generate_mx(dimensions, data_generation, options)
                second = hv.generate_mx(dimensions, data_generation, options)
                self.assertEqual(first.data.storage, second.data.storage)
                self.assertEqual(first.scales.storage, second.scales.storage)

                data = hv.decode_to_numpy(first.data)
                scales = hv.decode_to_numpy(first.scales)
                reference = hv.decode_to_numpy(first.dequantize())
                expected = np.empty(dimensions, dtype=np.float32)
                for row in range(dimensions[0]):
                    for column in range(dimensions[1]):
                        scale_index = (
                            (column, row // options.block_size)
                            if block_axis == 0
                            else (column // options.block_size, row)
                        )
                        expected[row, column] = data[row, column] * scales[scale_index]
                np.testing.assert_array_equal(reference, expected)

    def test_bounded_mx_generation_matches_independent_python_oracle(self):
        for dimensions, leading_dimension, block_axis, minimum, maximum in (
            ((9, 5), 12, 0, -1.0, 1.0),
            ((5, 9), 8, 1, -1.0, 1.0),
            ((9, 5), 12, 0, 0.0, 0.9),
        ):
            with self.subTest(
                dimensions=dimensions,
                block_axis=block_axis,
                minimum=minimum,
                maximum=maximum,
            ):
                seed = 12345
                data_generation = hv.MxDataGeneration.preserve_range(
                    real_generation_recipe(
                        hv.GenerationRecipe.uniform_real(
                            hv.UniformRealGenerationParameters(minimum, maximum)
                        ),
                        seed=seed,
                        index_order=hv.Permutation([1, 0]),
                    ),
                    hv.MxRepresentedValueRange(minimum, maximum),
                )
                options = hv.MxGenerationOptions(
                    data_type=hv.ScalarType.Float4E2M1,
                    scale_type=hv.ScalarType.E8M0,
                    leading_dimension=leading_dimension,
                    block_axis=block_axis,
                    block_size=4,
                    scale=hv.MxScaleGenerationMode.Derived,
                )

                observed = hv.generate_mx(dimensions, data_generation, options)
                expected_data, expected_scales, expected_reference = (
                    bounded_mx_fp4_oracle(
                        dimensions,
                        leading_dimension,
                        block_axis,
                        options.block_size,
                        seed,
                        minimum,
                        maximum,
                    )
                )
                self.assertEqual(observed.data.storage, expected_data)
                self.assertEqual(observed.scales.storage, expected_scales)
                decoded = hv.decode_to_numpy(observed.dequantize())
                np.testing.assert_array_equal(decoded, expected_reference)
                self.assertTrue(np.all((decoded >= minimum) & (decoded <= maximum)))

    def test_mx_scale_policy_is_independent_of_data_generation(self):
        data_generation = hv.MxDataGeneration.preserve_range(
            real_generation_recipe_last_dimension_fastest(
                hv.GenerationRecipe.uniform_real(
                    hv.UniformRealGenerationParameters(-1.0, 1.0)
                ),
                seed=0,
            ),
            hv.MxRepresentedValueRange(-1.0, 1.0),
        )
        options = hv.MxGenerationOptions(
            data_type=hv.ScalarType.Float4E2M1,
            scale_type=hv.ScalarType.E8M0,
            leading_dimension=None,
            block_axis=0,
            block_size=4,
            scale=hv.MxScaleGenerationMode.One,
        )

        observed = hv.generate_mx([8, 8], data_generation, options)
        np.testing.assert_array_equal(
            hv.decode_to_numpy(observed.scales),
            np.ones(observed.scales.shape, dtype=np.float32),
        )
