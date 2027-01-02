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
        recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.uniform_real(-1, 1),
            seed=0,
        )
        self.assertEqual(
            hv.generate_mx(
                (5, 3), recipe, hv.Permutation.identity(2), options
            ).data.strides,
            [1, 5],
        )
        options.leading_dimension = 0
        with self.assertRaises(RuntimeError):
            hv.generate_mx((5, 3), recipe, hv.Permutation.identity(2), options)

    def test_mx_generation_matches_decoded_numpy_values(self):
        for dimensions, block_axis in (((64, 3), 0), ((3, 64), 1)):
            with self.subTest(dimensions=dimensions, block_axis=block_axis):
                recipe = hv.GenerationRecipe.real_only(
                    hv.GenerationRecipe.uniform_real(-1, 1),
                    seed=0,
                )
                options = hv.MxGenerationOptions(
                    data_type=hv.ScalarType.Float4E2M1,
                    scale_type=hv.ScalarType.E8M0,
                    leading_dimension=dimensions[0],
                    block_axis=block_axis,
                    block_size=32,
                    represented_value_range=hv.MxRepresentedValueRange(-1, 1),
                    scale=hv.MxScaleGenerationMode.Derived,
                )

                first = hv.generate_mx(
                    dimensions, recipe, hv.Permutation.identity(2), options
                )
                second = hv.generate_mx(
                    dimensions, recipe, hv.Permutation.identity(2), options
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
                recipe = hv.GenerationRecipe.real_only(
                    hv.GenerationRecipe.uniform_real(minimum, maximum),
                    seed=seed,
                )
                options = hv.MxGenerationOptions(
                    data_type=hv.ScalarType.Float4E2M1,
                    scale_type=hv.ScalarType.E8M0,
                    leading_dimension=leading_dimension,
                    block_axis=block_axis,
                    block_size=4,
                    represented_value_range=hv.MxRepresentedValueRange(
                        minimum, maximum
                    ),
                    scale=hv.MxScaleGenerationMode.Derived,
                )

                observed = hv.generate_mx(
                    dimensions, recipe, hv.Permutation([1, 0]), options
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

    def test_supplied_scales_broadcast_and_round_before_quantization(self):
        generation = hv.GenerationRecipe.real_only(hv.GenerationRecipe.constant(4), 0)
        order = hv.Permutation([1, 0])
        # Each partial final block gets its own scale. The reversed input
        # rounds to [1, 2, 4] in E8M0, so the stored values are [4, 2, 1].
        inputs = np.array([3.25, 1.625, 1.375], dtype=np.float32)[::-1]
        for axis, shape in ((0, [5, 2]), (1, [2, 5])):
            supplied = inputs if axis == 0 else inputs[:, None]
            options = hv.MxGenerationOptions(
                hv.ScalarType.Float4E2M1,
                hv.ScalarType.E8M0,
                shape[0] + 1,
                axis,
                2,
                hv.copy_from_numpy(supplied, layout="preserve"),
            )
            result = hv.generate_mx(shape, generation, order, options)
            scales = np.array([[1, 2, 4], [1, 2, 4]])
            data = np.array([[4, 4, 2, 2, 1], [4, 4, 2, 2, 1]])
            np.testing.assert_array_equal(
                hv.decode_to_numpy(result.scales), scales if axis == 0 else scales.T
            )
            np.testing.assert_array_equal(
                hv.decode_to_numpy(result.data), data.T if axis == 0 else data
            )
            np.testing.assert_array_equal(
                hv.decode_to_numpy(result.dequantize()), np.full(shape, 4)
            )

            options.scale = hv.Tensor(hv.ScalarType.Float32, hv.Shape([4]))
            with self.assertRaises(RuntimeError):
                hv.generate_mx(shape, generation, order, options)

    def test_encoded_scales_copy_only_the_logical_codes(self):
        recipe = hv.GenerationRecipe.real_only(hv.GenerationRecipe.raw_constant(2), 0)
        codes = bytes(range(256))
        order = hv.Permutation.identity(2)
        for kind in (
            hv.ScalarType.E8M0,
            hv.ScalarType.E8M0Zero,
            hv.ScalarType.E4M3,
            hv.ScalarType.E5M3,
        ):
            with self.subTest(kind=kind):
                layout = hv.Layout(hv.Shape([8, 32]), [32, 1], 0)
                supplied = hv.Tensor.from_storage(kind, layout, codes + b"padding")
                options = hv.MxGenerationOptions(
                    hv.ScalarType.Float4E2M1, kind, None, 0, 1, supplied
                )
                result = hv.generate_mx([32, 8], recipe, order, options)
                hv.generate_tensor(supplied, recipe, order)
                self.assertEqual(result.scales.storage, codes)

    def test_raw_codes_require_an_independent_scale(self):
        recipe = hv.GenerationRecipe.real_only(hv.GenerationRecipe.raw_constant(2), 0)
        options = hv.MxGenerationOptions(
            hv.ScalarType.Float4E2M1,
            hv.ScalarType.E8M0,
            None,
            0,
            2,
            hv.MxScaleGenerationMode.Derived,
        )
        order = hv.Permutation.identity(2)
        with self.assertRaisesRegex(RuntimeError, "derive"):
            hv.generate_mx([3, 2], recipe, order, options)
        options.scale = np.float32(2)
        result = hv.generate_mx([3, 2], recipe, order, options)
        self.assertEqual(result.data.storage, bytes([0x22] * 3))
        self.assertEqual(result.scales.storage, bytes([128] * 4))
        options.represented_value_range = hv.MxRepresentedValueRange(0, 1)
        with self.assertRaisesRegex(RuntimeError, "raw"):
            hv.generate_mx([3, 2], recipe, order, options)

    def test_mx_scale_policy_is_independent_of_data_generation(self):
        recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.uniform_real(-1.0, 1.0),
            seed=0,
        )
        options = hv.MxGenerationOptions(
            data_type=hv.ScalarType.Float4E2M1,
            scale_type=hv.ScalarType.E8M0,
            leading_dimension=None,
            block_axis=0,
            block_size=4,
            represented_value_range=hv.MxRepresentedValueRange(-1.0, 1.0),
            scale=1.0,
        )

        observed = hv.generate_mx([8, 8], recipe, hv.Permutation.identity(2), options)
        np.testing.assert_array_equal(
            hv.decode_to_numpy(observed.scales),
            np.ones(observed.scales.shape, dtype=np.float32),
        )
