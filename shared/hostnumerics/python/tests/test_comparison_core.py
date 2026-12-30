# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT


from _hostnumerics_test_support import *  # noqa: F403


class ComparisonCoreTests(unittest.TestCase):  # noqa: F405
    def test_compare_consumes_selected_indices_once(self):
        observed = hv.copy_from_numpy(np.zeros(4), layout="compact")
        expected = hv.copy_from_numpy(np.ones(4), layout="compact")
        options = hv.ComparisonOptions()
        order = hv.Permutation([0])
        indices = iter(np.array([0, 2]))
        with self.assertRaisesRegex(TypeError, "supplied together"):
            hv.compare(observed, expected, options, indices)
        report = hv.compare(observed, expected, options, indices, order)
        self.assertEqual((report.compared, report.mismatches), (2, 2))
        self.assertFalse(report.passed)
        with self.assertRaisesRegex(TypeError, "nonnegative integers"):
            hv.compare(observed, expected, options, iter([0, -1, 2]), order)

    def test_strided_selection_crosses_reversed_padded_rows(self):
        storage = np.arange(42, dtype=np.float32)
        values = storage.reshape(3, 14)[:, 12::-2]
        observed = hv.Tensor.from_storage(
            hv.ScalarType.Float32,
            hv.Layout(hv.Shape(values.shape), [14, -2], 12),
            storage,
        )
        reference = values.copy()
        reference.flat[[1, 7, 8, 10, 19]] += 1
        expected = hv.copy_from_numpy(reference, layout="compact")
        selected = hv.IndexRange(1, values.size, 3)
        order = hv.Permutation.identity(2)
        options = hv.ComparisonOptions()
        for detailed in (False, True):
            options.compute_elementwise_statistics = detailed
            options.compute_frobenius = detailed
            options.max_reported_mismatches = 4 if detailed else 0
            report = hv.compare(observed, expected, options, selected, order)
            self.assertEqual(report.compared, 7)
            self.assertEqual(report.mismatches, 4)

        self.assertEqual(report.frobenius_difference, 2)
        self.assertEqual([m.index for m in report.reported_mismatches], [1, 7, 10, 19])
        for mismatch in report.reported_mismatches:
            row, col = divmod(mismatch.index, 7)
            self.assertEqual(mismatch.coordinates, [row, col])
            self.assertEqual(mismatch.observed_offset, 14 * row + 12 - 2 * col)
            self.assertEqual(mismatch.expected_offset, mismatch.index)

    def test_comparison_of_gapped_numpy_tensor(self):
        storage = np.asarray(
            [
                1.0,
                np.inf,
                2.0,
                np.inf,
                3.0,
                4.0,
                np.inf,
                5.0,
                np.inf,
                6.0,
            ],
            dtype=np.float32,
        )
        values = storage.reshape(2, 5)[:, ::2]
        view = hv.Tensor.from_storage(
            hv.ScalarType.Float32, hv.Layout(hv.Shape(values.shape), [5, 2], 0), storage
        )
        expected = hv.copy_from_numpy(
            np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
            layout="compact",
        )

        self.assertTrue(
            hv.compare(view, expected, options=hv.ComparisonOptions()).passed
        )

        tolerance = hv.find_allclose_tolerance(
            view,
            expected,
            [0.0],
            [0.0],
            options=hv.allclose_comparison_options(1e-8, 1e-5, False),
        )
        self.assertIsNotNone(tolerance)
        self.assertEqual(tolerance.absolute, 0.0)
        self.assertTrue(
            hv.check_unused_tensor_storage(
                view,
                allocated_elements=storage.size,
                region=hv.SentinelRegion.Inside,
                max_reported_mismatches=10,
            ).passed
        )

    def test_comparison_of_reversed_numpy_tensor(self):
        values = np.arange(24, dtype=np.float32).reshape(4, 6)[::-1, ::-2]
        view = hv.copy_from_numpy(values, layout="preserve")

        self.assertTrue(
            hv.compare(
                view,
                hv.copy_from_numpy(values, layout="compact"),
                options=hv.ComparisonOptions(),
            ).passed
        )

    def test_tutorial_check_the_written_guard_bytes(self):
        """Detect an overwritten E4M3 NaN guard in the gap between two tensor elements."""
        region = hv.SentinelRegion.Inside
        raw = bytes.fromhex("7f ff 7f")
        layout = hv.Layout(hv.Shape([2]), [2], 0)
        tensor = hv.Tensor.from_storage(hv.ScalarType.Float8E4M3, layout, raw)
        self.assertTrue(hv.check_unused_tensor_storage(tensor, 3, region, 1).passed)
        guard = bytes.fromhex("7f")
        holes = hv.check_unused_tensor_storage(
            tensor, 3, region, 1, expected_encoding=guard
        )
        self.assertEqual((holes.checked, holes.mismatches), (1, 1))
        self.assertEqual(holes.reported_mismatches[0].index, 1)
        dense = hv.Tensor.from_storage(
            hv.ScalarType.Float8E4M3, hv.Layout(hv.Shape([3]), [1], 0), raw
        )
        report = hv.check_unwritten_sentinel(dense, region, 1, expected_encoding=guard)
        self.assertEqual(report.mismatches, sum(b != guard[0] for b in raw))
        with self.assertRaises(RuntimeError):
            hv.check_unwritten_sentinel(dense, region, 1, expected_encoding=b"")

    def test_generation_and_comparison(self):
        seed = 17
        recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.uniform_integer(lower=-3, upper=3),
            seed=seed,
        )
        first = hv.generate_tensor(
            hv.ScalarType.Float32, [2, 3], recipe, hv.Permutation.identity(2)
        )
        second = hv.generate_tensor(
            hv.ScalarType.Float32, [2, 3], recipe, hv.Permutation.identity(2)
        )
        self.assertTrue(
            hv.compare(first, second, options=hv.ComparisonOptions()).passed
        )
        expected = np.asarray(
            [
                -3 + counter_random(seed, GENERATION_REAL_RANDOM_DOMAIN, index) % 7
                for index in range(6)
            ],
            dtype=np.float32,
        ).reshape((2, 3), order="C")
        np.testing.assert_array_equal(
            hv.decode_to_numpy(first),
            expected,
        )

        changed_values = hv.decode_to_numpy(second).copy()
        changed_values[1, 2] += 1
        changed = hv.copy_from_numpy(changed_values, layout="compact")
        options = hv.ComparisonOptions()
        options.max_reported_mismatches = 2
        result = hv.compare(changed, first, options)
        self.assertFalse(result.passed)
        self.assertEqual(result.mismatches, 1)
        self.assertEqual(result.reported_mismatches[0].index, 5)
        diagnostic = str(result)
        self.assertTrue(
            diagnostic.startswith(
                "comparison failed: 1 of 6 compared elements mismatched"
            )
        )
        self.assertIn("index 5 [1, 2]", diagnostic)
        self.assertIn("absolute difference", diagnostic)

    def test_comparison_program_matches_numpy(self):
        expected_values = np.asarray(
            [[3.0 + 4.0j, 1.0 - 2.0j], [0.0 + 0.0j, -2.0 + 1.0j]],
            dtype=np.complex128,
        )
        observed_values = expected_values.copy()
        observed_values[0, 1] += 0.25 - 0.5j
        observed_values[1, 0] += 1.0

        expected = hv.copy_from_numpy(expected_values, layout="compact")
        observed = hv.copy_from_numpy(observed_values, layout="compact")
        options = hv.ComparisonOptions()
        options.absolute_tolerance = 0.1
        options.relative_frobenius_tolerance = 1.0
        report = hv.compare(observed, expected, options)

        difference = observed_values - expected_values
        self.assertEqual(report.compared, expected_values.size)
        self.assertEqual(report.mismatches, 2)
        self.assertAlmostEqual(
            report.frobenius_difference,
            float(np.linalg.norm(difference)),
        )
        self.assertAlmostEqual(
            report.frobenius_expected,
            float(np.linalg.norm(expected_values)),
        )
        self.assertAlmostEqual(
            report.relative_frobenius_error,
            float(np.linalg.norm(difference) / np.linalg.norm(expected_values)),
        )
        self.assertAlmostEqual(
            report.relative_maximum_error,
            float(np.max(np.abs(difference)) / np.max(np.abs(expected_values))),
        )
        self.assertEqual(
            report.reported_mismatches[0].coordinates,
            [0, 1],
        )

        selected = hv.ComparisonOptions()
        selected_report = hv.compare(
            observed,
            expected,
            selected,
            hv.IndexRange(0, expected_values.size, 2),
            hv.Permutation([1, 0]),
        )
        expected_flat_fortran = expected_values.reshape(-1, order="F")
        observed_flat_fortran = observed_values.reshape(-1, order="F")
        selected_indices = np.arange(0, expected_values.size, 2)
        selected_mismatches = np.count_nonzero(
            observed_flat_fortran[selected_indices]
            != expected_flat_fortran[selected_indices]
        )
        self.assertEqual(selected_report.compared, len(selected_indices))
        self.assertEqual(selected_report.mismatches, int(selected_mismatches))

    def test_comparison_nonfinite_ulp_and_sentinel(self):
        expected_values = np.asarray([np.inf, np.nan, 1.0], dtype=np.float64)
        observed_values = expected_values.copy()
        options = hv.ComparisonOptions()
        options.equal_nans = True
        report = hv.compare(
            hv.copy_from_numpy(observed_values, layout="compact"),
            hv.copy_from_numpy(expected_values, layout="compact"),
            options,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.matched_infinities, 1)
        self.assertEqual(report.matched_nans, 1)

        one_ulp = np.nextafter(np.float64(1.0), np.float64(2.0))
        ulp_options = hv.ComparisonOptions()
        ulp_options.compute_ulp = True
        ulp_options.ulp_type = hv.ScalarType.Float64
        ulp_options.maximum_ulp_tolerance = 1.0
        ulp_report = hv.compare(
            hv.copy_from_numpy(np.asarray([one_ulp]), layout="compact"),
            hv.copy_from_numpy(np.asarray([1.0], dtype=np.float64), layout="compact"),
            ulp_options,
        )
        self.assertEqual(ulp_report.maximum_ulp, 1.0)
        self.assertTrue(ulp_report.ulp_passed)
        self.assertEqual(
            hv.encoded_ulp_distance(
                0.0,
                float(np.nextafter(np.float32(0.0), np.float32(1.0))),
                hv.ScalarType.Float32,
            ),
            1.0,
        )
        self.assertEqual(
            hv.encoded_ulp_distance(1.0, 2.0, hv.ScalarType.E5M3),
            8.0,
        )

        candidates = [1e-6, 1e-5, 1e-4, 1e-3]
        tolerance = hv.find_allclose_tolerance(
            hv.copy_from_numpy(
                np.asarray([1.00009], dtype=np.float64), layout="compact"
            ),
            hv.copy_from_numpy(np.asarray([1.0], dtype=np.float64), layout="compact"),
            candidates,
            [0.0],
            options=hv.allclose_comparison_options(1e-8, 1e-5, False),
        )
        self.assertIsNotNone(tolerance)
        self.assertEqual(tolerance.absolute, 1e-4)

        sentinel_values = np.full(5, np.inf, dtype=np.float32)
        sentinel = hv.Tensor.from_storage(
            hv.ScalarType.Float32,
            hv.Layout(hv.Shape([2, 2]), [1, 3], 0),
            sentinel_values.tobytes(),
        )
        self.assertTrue(
            hv.check_unused_tensor_storage(
                sentinel,
                allocated_elements=5,
                region=hv.SentinelRegion.Inside,
                max_reported_mismatches=10,
            ).passed
        )
        sentinel_values[2] = 0.0
        sentinel = hv.Tensor.from_storage(
            hv.ScalarType.Float32,
            hv.Layout(hv.Shape([2, 2]), [1, 3], 0),
            sentinel_values.tobytes(),
        )
        sentinel_report = hv.check_unused_tensor_storage(
            sentinel,
            allocated_elements=5,
            region=hv.SentinelRegion.Inside,
            max_reported_mismatches=10,
        )
        self.assertFalse(sentinel_report.passed)
        self.assertEqual(sentinel_report.reported_mismatches[0].index, 2)
