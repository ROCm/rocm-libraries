# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT


from _hostnumerics_test_support import *  # noqa: F403


class GenerationTests(unittest.TestCase):  # noqa: F405
    def test_indexed_generation_matches_numpy(self):
        serial = hv.generate_tensor(
            hv.ScalarType.Float32,
            [2, 3],
            hv.GenerationRecipe.real_only(hv.GenerationRecipe.serial_index(), seed=0),
            hv.Permutation.identity(2),
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(serial),
            np.arange(6, dtype=np.float32).reshape((2, 3), order="C"),
        )

        complex_recipe = hv.GenerationRecipe.cartesian(
            hv.GenerationRecipe.serial_index().sin(),
            hv.GenerationRecipe.serial_index().cos(),
            seed=0,
        )
        complex_values = hv.generate_tensor(
            hv.ScalarType.ComplexFloat32,
            [2, 3],
            complex_recipe,
            hv.Permutation.identity(2),
        )
        indices = np.arange(6, dtype=np.float32).reshape((2, 3), order="C")
        np.testing.assert_allclose(
            hv.decode_to_numpy(complex_values),
            np.sin(indices) + 1j * np.cos(indices),
            rtol=1e-6,
            atol=1e-6,
        )

        identity = hv.generate_tensor(
            hv.ScalarType.Float32,
            [3, 4],
            hv.GenerationRecipe.real_only(
                hv.GenerationRecipe.constant(1).on_diagonal(0, 1), seed=0
            ),
            hv.Permutation.identity(2),
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(identity), np.eye(3, 4, dtype=np.float32)
        )

        seed = 19
        random_component = hv.GenerationRecipe.uniform_integer(lower=-3, upper=3)
        random_recipe = hv.GenerationRecipe.cartesian(
            random_component,
            random_component,
            seed,
        )
        random_values = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.ComplexFloat32,
                [4, 4],
                random_recipe,
                hv.Permutation.identity(2),
            ),
        )
        random_repeat = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.ComplexFloat32,
                [4, 4],
                random_recipe,
                hv.Permutation.identity(2),
            ),
        )
        expected_real = np.asarray(
            [
                -3 + counter_random(seed, GENERATION_REAL_RANDOM_DOMAIN, index) % 7
                for index in range(16)
            ],
            dtype=np.float32,
        ).reshape((4, 4), order="C")
        expected_imaginary = np.asarray(
            [
                -3 + counter_random(seed, GENERATION_IMAGINARY_RANDOM_DOMAIN, index) % 7
                for index in range(16)
            ],
            dtype=np.float32,
        ).reshape((4, 4), order="C")
        np.testing.assert_array_equal(random_values, random_repeat)
        np.testing.assert_array_equal(random_values.real, expected_real)
        np.testing.assert_array_equal(random_values.imag, expected_imaginary)
        self.assertFalse(np.array_equal(expected_real, expected_imaginary))
        self.assertTrue(np.all((-3 <= expected_real) & (expected_real <= 3)))

        candidates = np.asarray([-6.0, -1.5, 0.0, 4.0], dtype=np.float32)
        seed = 37
        candidate_recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.choice(candidates.tolist()),
            seed=seed,
        )
        selected = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.Float32,
                [2, 4],
                candidate_recipe,
                hv.Permutation.identity(2),
            ),
        )
        expected = np.asarray(
            [
                candidates[
                    counter_random(seed, GENERATION_REAL_RANDOM_DOMAIN, index) % 4
                ]
                for index in range(8)
            ],
            dtype=np.float32,
        ).reshape((2, 4), order="C")
        np.testing.assert_array_equal(selected, expected)
        with self.assertRaises(RuntimeError):
            hv.GenerationRecipe.choice([])

        point = hv.Tensor(hv.ScalarType.Float32, hv.Shape([2, 3, 2]))
        first_point_recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.constant(9.0),
            seed=0,
        )
        hv.generate_at(point, 3, first_point_recipe, hv.Permutation.identity(3))
        expected_point = np.zeros((2, 3, 2), dtype=np.float32)
        expected_point[0, 1, 1] = 9.0
        np.testing.assert_array_equal(hv.decode_to_numpy(point), expected_point)

        second_point_recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.constant(7.0),
            seed=0,
        )
        hv.generate_at(point, 3, second_point_recipe, hv.Permutation([2, 1, 0]))
        expected_point[1, 1, 0] = 7.0
        np.testing.assert_array_equal(hv.decode_to_numpy(point), expected_point)
        with self.assertRaises(RuntimeError):
            hv.generate_at(
                point, point.size, second_point_recipe, hv.Permutation([2, 1, 0])
            )

        affine_component = hv.GenerationRecipe.affine_index_remainder(
            dimension_coefficients=[1, -1, 2],
            offset=-2,
            positive_divisor=5,
        ).affine(scale=1.0, offset=1.0)
        affine = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.Float32,
                [2, 3, 2],
                hv.GenerationRecipe.real_only(affine_component, seed=0),
                hv.Permutation.identity(3),
            ),
        )
        expected_affine = np.empty((2, 3, 2), dtype=np.float32)
        for index in np.ndindex(expected_affine.shape):
            numerator = -2 + index[0] - index[1] + 2 * index[2]
            expected_affine[index] = cxx_remainder(numerator, 5) + 1
        np.testing.assert_array_equal(affine, expected_affine)

    def test_composed_transforms_follow_call_order_and_tensor_axes(self):
        shape = [2, 3, 4]
        order = hv.Permutation([1, 2, 0])
        i = np.arange(24).reshape(3, 4, 2).transpose(2, 0, 1)
        row, _, column = np.indices(shape)
        source = hv.GenerationRecipe.serial_index().sin().abs()
        masked = source.on_diagonal(0, 2)
        for component, expected in (
            (source, np.abs(np.sin(i))),
            (masked.cos(), np.cos(np.where(row == column, np.abs(np.sin(i)), 0))),
            (
                source.cos().on_diagonal(0, 2),
                np.where(row == column, np.cos(np.abs(np.sin(i))), 0),
            ),
            (
                source.affine(offset=-2).abs().affine(scale=3),
                3 * np.abs(np.abs(np.sin(i)) - 2),
            ),
        ):
            recipe = hv.GenerationRecipe.real_only(component, 0)
            tensor = hv.generate_tensor(hv.ScalarType.Float64, shape, recipe, order)
            np.testing.assert_allclose(
                np.reshape(tensor.values, shape), expected, rtol=2e-15, atol=2e-15
            )
            points = hv.Tensor(tensor.type, hv.Shape(shape))
            for index in range(tensor.size):
                hv.generate_at(points, index, recipe, order)
            self.assertEqual(points.storage, tensor.storage)

        invalid = hv.GenerationRecipe.real_only(source.on_diagonal(0, 3), 0)
        with self.assertRaises(RuntimeError):
            hv.generate_tensor(hv.ScalarType.Float64, shape, invalid, order)

    def test_integer_literals_retain_low_bits_until_conversion(self):
        order = hv.Permutation.identity(2)
        seed = 37
        for kind, value in (
            (hv.ScalarType.Int64, -(2**53 + 1)),
            (hv.ScalarType.UInt64, 2**64 - 1),
            (hv.ScalarType.Int64, np.int64(-(2**63) + 1)),
            (hv.ScalarType.UInt64, np.uint64(2**63 + 1)),
        ):
            literal = hv.GenerationRecipe.constant(value)
            filled = hv.generate_tensor(
                kind, [2, 2], hv.GenerationRecipe.real_only(literal, seed), order
            )
            self.assertEqual(filled.values, [int(value)] * 4)
            recipe = hv.GenerationRecipe.real_only(literal.on_diagonal(0, 1), seed)
            tensor = hv.generate_tensor(kind, [2, 2], recipe, order)
            self.assertEqual(tensor.values, [int(value), 0, 0, int(value)])

        values = [np.uint64(2**64 - 1), 2**53 + 1, -3, np.float32(2.5)]
        recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.choice(values), seed
        ).with_index_offset(11)
        expected = [
            int(values[counter_random(seed, 0, i + 11) % len(values)]) % 2**64
            for i in range(24)
        ]
        for layout in (
            hv.Layout(hv.Shape([3, 8]), [8, 1], 0),
            hv.Layout(hv.Shape([3, 8]), [-1, 5], 2),
        ):
            result = hv.generate_tensor(hv.ScalarType.UInt64, layout, recipe, order)
            self.assertEqual(result.values, expected)
            points = hv.Tensor(result.type, layout)
            for index in range(result.size):
                hv.generate_at(points, index, recipe, order, CAST)
            self.assertEqual(points.storage, result.storage)

        for out_of_range in (-(2**63) - 1, 2**64):
            with self.assertRaises(OverflowError):
                hv.GenerationRecipe.constant(out_of_range)
            with self.assertRaises(OverflowError):
                hv.GenerationRecipe.choice([0, out_of_range])

    def test_type_derived_generation(self):
        maximum_recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.type_maximum(), seed=0
        )
        maximum_cases = (
            (hv.ScalarType.Float16, np.finfo(np.float16).max),
            (
                hv.ScalarType.BFloat16,
                np.asarray([0x7F7F0000], dtype=np.uint32).view(np.float32)[0],
            ),
            (hv.ScalarType.Float4E2M1, 6.0),
            (hv.ScalarType.Float6E2M3, 7.5),
            (hv.ScalarType.Float6E3M2, 28.0),
            (hv.ScalarType.Float8E4M3, 448.0),
            (hv.ScalarType.UInt4, 15),
            (hv.ScalarType.Int8, 127),
            (hv.ScalarType.Int32, np.iinfo(np.int32).max),
        )
        for scalar_type, expected in maximum_cases:
            with self.subTest(scalar_type=scalar_type):
                observed = hv.decode_to_numpy(
                    hv.generate_tensor(
                        scalar_type, [3], maximum_recipe, hv.Permutation.identity(1)
                    ),
                    np.float64 if scalar_type == hv.ScalarType.Float64 else np.float32,
                )
                np.testing.assert_array_equal(
                    observed, np.full(3, expected, dtype=observed.dtype)
                )

        for kind, dtype in (
            (hv.ScalarType.UInt64, np.uint64),
            (hv.ScalarType.Int64, np.int64),
        ):
            for source, expected in (
                (hv.GenerationRecipe.type_maximum(), np.iinfo(dtype).max),
                (hv.GenerationRecipe.type_lowest(), np.iinfo(dtype).min),
            ):
                result = hv.generate_tensor(
                    kind,
                    [],
                    hv.GenerationRecipe.real_only(source, 0),
                    hv.Permutation.identity(0),
                )
                self.assertEqual(result.item(), expected)

        fp4_denormal = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.Float4E2M1,
                [2],
                hv.GenerationRecipe.real_only(
                    hv.GenerationRecipe.type_denormal_minimum(), seed=0
                ),
                hv.Permutation.identity(1),
            ),
        )
        np.testing.assert_array_equal(
            fp4_denormal, np.asarray([0.5, 0.5], dtype=np.float32)
        )

        nan_values = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.Float8E4M3Fnuz,
                [2],
                hv.GenerationRecipe.real_only(hv.GenerationRecipe.type_nan(), seed=0),
                hv.Permutation.identity(1),
            ),
        )
        self.assertTrue(np.isnan(nan_values).all())

        infinity = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.Float8E5M2,
                [2],
                hv.GenerationRecipe.real_only(
                    hv.GenerationRecipe.type_infinity(), seed=0
                ),
                hv.Permutation.identity(1),
            ),
        )
        self.assertTrue(np.isposinf(infinity).all())

        type_range_recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.uniform_type_range(), seed=23
        )
        low_precision = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.Float4E2M1,
                [64],
                type_range_recipe,
                hv.Permutation.identity(1),
            ),
        )
        self.assertTrue(np.all((-6.0 <= low_precision) & (low_precision <= 6.0)))
        float64_range = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.Float64,
                [64],
                type_range_recipe,
                hv.Permutation.identity(1),
            ),
        )
        self.assertTrue(np.isfinite(float64_range).all())
        self.assertTrue(
            np.all(
                (-np.finfo(np.float64).max <= float64_range)
                & (float64_range <= np.finfo(np.float64).max)
            )
        )

        absolute_integer_recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.uniform_integer(lower=-3, upper=3).abs(),
            seed=23,
        )
        unsigned_scale_values = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.E5M3,
                [64],
                absolute_integer_recipe,
                hv.Permutation.identity(1),
            ),
        )
        self.assertTrue(
            np.all((0 <= unsigned_scale_values) & (unsigned_scale_values <= 3))
        )

        encoded_exponent_recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.random_encoded_exponent(
                lower_unbiased_exponent=-3,
                upper_unbiased_exponent=-1,
                source_type=hv.ScalarType.Float32,
            ),
            seed=29,
        )
        narrow = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.Float32,
                [64],
                encoded_exponent_recipe,
                hv.Permutation.identity(1),
            ),
        )
        narrow_repeat = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.Float32,
                [64],
                encoded_exponent_recipe,
                hv.Permutation.identity(1),
            ),
        )
        np.testing.assert_array_equal(narrow, narrow_repeat)
        exponent_bits = (narrow.view(np.uint32) >> 23) & np.uint32(0xFF)
        self.assertTrue(
            set(int(value) for value in exponent_bits).issubset({124, 125, 126})
        )

        raw_serial = hv.generate_tensor(
            hv.ScalarType.Float16,
            [2, 3],
            hv.GenerationRecipe.real_only(
                hv.GenerationRecipe.raw_serial_dimension(dimension=1),
                seed=0,
            ),
            hv.Permutation.identity(2),
        )
        np.testing.assert_array_equal(
            np.frombuffer(raw_serial.storage, dtype=np.uint16).reshape(2, 3),
            np.asarray([[0, 1, 2], [0, 1, 2]], dtype=np.uint16),
        )

        raw_zero = hv.generate_tensor(
            hv.ScalarType.E8M0,
            [4],
            hv.GenerationRecipe.real_only(
                hv.GenerationRecipe.raw_constant(bits=0),
                seed=0,
            ),
            hv.Permutation.identity(1),
        )
        np.testing.assert_array_equal(
            np.frombuffer(raw_zero.storage, dtype=np.uint8),
            np.zeros(4, dtype=np.uint8),
        )

        raw_fp4 = hv.generate_tensor(
            hv.ScalarType.Float4E2M1,
            [65],
            hv.GenerationRecipe.real_only(
                hv.GenerationRecipe.uniform_raw_integer(lower=0, upper=14),
                seed=31,
            ),
            hv.Permutation.identity(1),
        )
        fp4_nibbles = np.frombuffer(raw_fp4.storage, dtype=np.uint8)
        fp4_nibbles = np.concatenate(
            (fp4_nibbles & np.uint8(0xF), fp4_nibbles >> np.uint8(4))
        )[:65]
        self.assertTrue(np.all(fp4_nibbles <= 14))

        raw_bits_recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.random_raw_bits(), seed=41
        )
        raw_bits = hv.generate_tensor(
            hv.ScalarType.UInt32, [32], raw_bits_recipe, hv.Permutation.identity(1)
        )
        raw_bits_repeat = hv.generate_tensor(
            hv.ScalarType.UInt32, [32], raw_bits_recipe, hv.Permutation.identity(1)
        )
        self.assertEqual(raw_bits.storage, raw_bits_repeat.storage)
        self.assertNotEqual(raw_bits.storage, bytes(len(raw_bits.storage)))

    def test_generation_recipe_modifiers(self):
        scaled_component = hv.GenerationRecipe.uniform_integer(
            lower=1, upper=10
        ).affine(scale=0.1, offset=2.0)
        scaled = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.Float32,
                [64],
                hv.GenerationRecipe.real_only(scaled_component, seed=37),
                hv.Permutation.identity(1),
            ),
        )
        scaled_tenths = np.rint((scaled - 2.0) * 10).astype(np.int32)
        self.assertTrue(np.all((1 <= scaled_tenths) & (scaled_tenths <= 10)))
        np.testing.assert_allclose(
            scaled, 2.0 + scaled_tenths.astype(np.float32) / 10.0
        )

        positive_component = hv.GenerationRecipe.uniform_real(
            lower=-0.5, upper=0.5
        ).abs()
        positive = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.Float32,
                [64],
                hv.GenerationRecipe.real_only(positive_component, seed=37),
                hv.Permutation.identity(1),
            ),
        )
        self.assertTrue(np.all((0 <= positive) & (positive <= 0.5)))

        constant_component = hv.GenerationRecipe.constant(2.0)
        alternating_component = constant_component.with_alternating_sign(
            dimensions=[0, 1],
            negative_when_odd=False,
        )
        alternating = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.Float32,
                [2, 3, 2],
                hv.GenerationRecipe.real_only(alternating_component, seed=0),
                hv.Permutation.identity(3),
            ),
        )
        expected_matrix = np.asarray([[-2, 2, -2], [2, -2, 2]], dtype=np.float32)
        np.testing.assert_array_equal(alternating[:, :, 0], expected_matrix)
        np.testing.assert_array_equal(alternating[:, :, 1], expected_matrix)

        opposite_component = constant_component.with_alternating_sign(
            dimensions=[0, 1],
            negative_when_odd=True,
        )
        opposite = hv.decode_to_numpy(
            hv.generate_tensor(
                hv.ScalarType.Float32,
                [2, 3],
                hv.GenerationRecipe.real_only(opposite_component, seed=0),
                hv.Permutation.identity(2),
            ),
        )
        np.testing.assert_array_equal(opposite, -expected_matrix)


class PermutationGenerationTests(unittest.TestCase):
    def test_overlapping_writes_keep_the_recipe_sample_indices(self):
        layout = hv.Layout(hv.Shape([2, 3, 1]), [1, 1, 0], 0)
        recipe = hv.GenerationRecipe.real_only(hv.GenerationRecipe.serial_index(), 0)
        # Samples are row + 2 * column. The second row writes the two
        # overlapping positions last, even though samples change rows first.
        for kind in (hv.ScalarType.Float32, hv.ScalarType.UInt4):
            tensor = hv.generate_tensor(kind, layout, recipe, hv.Permutation([2, 1, 0]))
            np.testing.assert_array_equal(
                hv.decode_to_numpy(tensor)[:, :, 0], [[0, 1, 3], [1, 3, 5]]
            )

    def test_permutations_are_independent_of_layout(self):
        import itertools

        dimensions = (2, 3, 4)
        for order in itertools.permutations(range(3)):
            axes = hv.Permutation(order)
            for scalar_type in (hv.ScalarType.Float32, hv.ScalarType.Float6E2M3):
                layout = hv.Layout(hv.Shape(dimensions), [-20, 5, 1], 20)
                component = hv.GenerationRecipe.serial_index()
                recipe = hv.GenerationRecipe.real_only(component, seed=0)
                whole = hv.generate_tensor(scalar_type, layout, recipe, axes)
                pointwise = hv.Tensor(scalar_type, layout)
                for linear in range(24):
                    hv.generate_at(pointwise, linear, recipe, axes)
                self.assertEqual(whole.storage, pointwise.storage)
                if scalar_type == hv.ScalarType.Float32:
                    expected = np.arange(24, dtype=np.float32).reshape(
                        tuple(dimensions[i] for i in order)
                    )
                    expected = expected.transpose(
                        tuple(order.index(i) for i in range(3))
                    )
                    np.testing.assert_array_equal(hv.decode_to_numpy(whole), expected)

    def test_arbitrary_selection_and_invalid_order(self):
        dimensions = (2, 3, 4)
        shape = hv.Shape(dimensions)
        order = hv.Permutation([1, 0, 2])
        expected = hv.copy_from_numpy(
            np.zeros(dimensions, dtype=np.float32), layout="compact"
        )
        observed_values = np.zeros(dimensions, dtype=np.float32)
        point = shape.coordinates(13, order)
        observed_values[tuple(point)] = 9
        observed = hv.copy_from_numpy(observed_values, layout="compact")
        options = hv.ComparisonOptions()
        report = hv.compare(observed, expected, options, {13}, order)
        self.assertFalse(report.passed)
        self.assertEqual(report.reported_mismatches[0].coordinates, point)
        for invalid in ([0, 1], [0, 0, 2], [0, 1, 3]):
            with self.assertRaises(RuntimeError):
                recipe = hv.GenerationRecipe.real_only(
                    hv.GenerationRecipe.serial_index(),
                    seed=0,
                )
                hv.generate_tensor(
                    hv.ScalarType.Float32, dimensions, recipe, hv.Permutation(invalid)
                )
            with self.assertRaises(RuntimeError):
                hv.compare(
                    observed,
                    expected,
                    options,
                    hv.IndexRange.all(shape.element_count),
                    hv.Permutation(invalid),
                )

    def test_contiguous_axis_order_conversion_and_selections(self):
        dimensions = (2, 3, 4)
        order = hv.Permutation([1, 0, 2])
        layout = hv.Layout(hv.Shape(dimensions), [4, 8, 1], 0)
        recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.serial_index(),
            seed=0,
        )
        source = hv.generate_tensor(hv.ScalarType.Float32, layout, recipe, order)
        expected = np.arange(24, dtype=np.float32).reshape(3, 2, 4).transpose(1, 0, 2)
        np.testing.assert_array_equal(hv.decode_to_numpy(source), expected)
        converted = source.to(hv.ScalarType.Float64, CAST)
        np.testing.assert_array_equal(hv.decode_to_numpy(converted), expected)
        for selection in (
            hv.IndexRange.all(24),
            hv.IndexRange(2, 24, 3),
            {1, 13, 23},
        ):
            options = hv.ComparisonOptions()
            report = hv.compare(source, converted, options, selection, order)
            self.assertTrue(report.passed)
            expected_count = (
                selection.count()
                if isinstance(selection, hv.IndexRange)
                else len(selection)
            )
            self.assertEqual(report.compared, expected_count)

    def test_invalid_order_is_rejected_for_empty_or_identical_comparisons(self):
        for dimensions in ((2, 3, 4), (2, 0, 4), ()):
            tensor = hv.Tensor(hv.ScalarType.Float32, hv.Shape(dimensions))
            options = hv.ComparisonOptions()
            for factory in (
                lambda: hv.IndexRange.all(hv.Shape(dimensions).element_count),
                lambda: set(),
            ):
                with self.assertRaises(RuntimeError):
                    hv.compare(
                        tensor, tensor, options, factory(), hv.Permutation([0, 0, 2])
                    )

    def test_prepared_type_generation_matches_checked_pointwise(self):
        dimensions = (2, 3)
        layout = hv.Layout(hv.Shape(dimensions), [-7, 2], 7)
        components = (
            hv.GenerationRecipe.type_maximum(),
            hv.GenerationRecipe.uniform_type_range(),
            hv.GenerationRecipe.random_encoded_exponent(
                lower_unbiased_exponent=-3,
                upper_unbiased_exponent=1,
                source_type=None,
            ),
        )
        for component in components:
            recipe = hv.GenerationRecipe.real_only(
                component.on_diagonal(0, 1),
                seed=0,
            )
            whole = hv.generate_tensor(
                hv.ScalarType.Float32, layout, recipe, hv.Permutation([1, 0])
            )
            pointwise = hv.Tensor(hv.ScalarType.Float32, layout)
            for index in range(6):
                hv.generate_at(pointwise, index, recipe, hv.Permutation([1, 0]))
            self.assertEqual(whole.storage, pointwise.storage)
        recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.uniform_finite_encoded_value(),
            seed=0,
        )
        order = hv.Permutation.identity(len(dimensions))
        whole = hv.generate_tensor(hv.ScalarType.Float6E2M3, layout, recipe, order)
        pointwise = hv.Tensor(hv.ScalarType.Float6E2M3, layout)
        for index in range(6):
            hv.generate_at(pointwise, index, recipe, order)
        self.assertEqual(whole.storage, pointwise.storage)
