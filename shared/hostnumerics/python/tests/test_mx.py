# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from _hostnumerics_test_support import *  # noqa: F403


class MxTests(unittest.TestCase):  # noqa: F405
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
            hv.GenerationRecipe.real_only(
                hv.GenerationRecipe.uniform_real(
                    hv.UniformRealGenerationParameters(-1, 1)
                ),
                seed=0,
            )
        )
        self.assertEqual(
            hv.generate_mx(
                (5, 3), data_generation, hv.Permutation.identity(2), options
            ).data.strides,
            [1, 5],
        )
        options.leading_dimension = 0
        with self.assertRaises(RuntimeError):
            hv.generate_mx((5, 3), data_generation, hv.Permutation.identity(2), options)

    def test_mx_generation_matches_decoded_numpy_values(self):
        for dimensions, block_axis in (((64, 3), 0), ((3, 64), 1)):
            with self.subTest(dimensions=dimensions, block_axis=block_axis):
                data_generation = hv.MxDataGeneration.preserve_range(
                    hv.GenerationRecipe.real_only(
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

                first = hv.generate_mx(
                    dimensions, data_generation, hv.Permutation.identity(2), options
                )
                second = hv.generate_mx(
                    dimensions, data_generation, hv.Permutation.identity(2), options
                )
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
                    hv.GenerationRecipe.real_only(
                        hv.GenerationRecipe.uniform_real(
                            hv.UniformRealGenerationParameters(minimum, maximum)
                        ),
                        seed=seed,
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

                observed = hv.generate_mx(
                    dimensions, data_generation, hv.Permutation([1, 0]), options
                )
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
            hv.GenerationRecipe.real_only(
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

        observed = hv.generate_mx(
            [8, 8], data_generation, hv.Permutation.identity(2), options
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(observed.scales),
            np.ones(observed.scales.shape, dtype=np.float32),
        )
