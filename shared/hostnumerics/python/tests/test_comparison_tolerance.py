# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from fractions import Fraction

from _hostnumerics_test_support import *  # noqa: F403


class ComparisonToleranceTests(unittest.TestCase):  # noqa: F405
    def test_zero_tolerance_compares_stored_values_before_float32_rounding(self):
        # The inputs differ in storage but round to the same float32.
        delta = 2**-30
        for value, mode in (
            (1.0, hv.ComplexComparisonMode.Componentwise),
            (1.0j, hv.ComplexComparisonMode.Componentwise),
            (1.0j, hv.ComplexComparisonMode.Magnitude),
        ):
            observed = hv.copy_from_numpy(
                np.array([value * (1 + delta)]), layout="compact"
            )
            expected = hv.copy_from_numpy(np.array([value]), layout="compact")
            options = hv.ComparisonOptions()
            options.arithmetic_precision = hv.ComparisonArithmeticPrecision.Float32
            options.complex_comparison_mode = mode
            for equal_nans in (False, True):
                options.equal_nans = equal_nans
                for statistics, limit in ((False, 0), (False, 1), (True, 1)):
                    with self.subTest(
                        value=value,
                        mode=mode,
                        equal_nans=equal_nans,
                        statistics=statistics,
                        limit=limit,
                    ):
                        options.compute_elementwise_statistics = statistics
                        options.compute_frobenius = False
                        options.max_reported_mismatches = limit
                        report = hv.compare(observed, expected, options)
                        self.assertFalse(report.passed)
                        self.assertEqual(report.mismatches, 1)
                        self.assertEqual(len(report.reported_mismatches), limit)
                        if limit:
                            self.assertEqual(
                                report.reported_mismatches[0].absolute_difference, delta
                            )
                        tolerance = hv.find_allclose_tolerance(
                            observed, expected, [0.0, delta], [0.0], options
                        )
                        self.assertEqual(tolerance.absolute, delta)

    def test_one_tolerance_must_cover_both_batches(self):
        observed = hv.copy_from_numpy(np.array([0.0, 1000.0]), layout="compact")
        expected = hv.copy_from_numpy(np.array([0.0005, 1005.0]), layout="compact")
        tolerance = hv.find_allclose_tolerance(
            observed, expected, [0.0, 0.001], [1e-6, 0.01], hv.ComparisonOptions()
        )
        self.assertEqual((tolerance.absolute, tolerance.relative), (0.001, 0.01))
        options = hv.allclose_comparison_options(
            tolerance.absolute, tolerance.relative, False
        )
        for batch in range(2):
            report = hv.compare(
                observed, expected, options, {batch}, hv.Permutation([0])
            )
            self.assertTrue(report.passed)
            self.assertEqual(report.compared, 1)

    def test_tolerance_search_keeps_independent_norm_and_ulp_limits(self):
        observed = hv.Tensor.from_values(hv.ScalarType.Float64, [1], [1.5], CAST)
        expected = hv.Tensor.from_values(hv.ScalarType.Float64, [1], [1.0], CAST)
        options = hv.ComparisonOptions()
        options.compute_ulp = True
        options.ulp_type = hv.ScalarType.Float64
        # Both limits are inclusive. The values are 2^51 binary64 steps apart.
        for norm, ulps, passes in (
            (0.5, 2**51, True),
            (0.25, 2**51, False),
            (0.5, 1, False),
        ):
            options.relative_frobenius_tolerance = norm
            options.maximum_ulp_tolerance = ulps
            result = hv.find_allclose_tolerance(
                observed, expected, [0.5], [0.0], options
            )
            self.assertEqual(result is not None, passes)

    def test_allclose_requires_explicit_tolerances_and_nan_policy(self):
        with self.assertRaises(TypeError):
            hv.allclose_comparison_options()
        with self.assertRaises(TypeError):
            hv.allclose_comparison_options(1e-8, 1e-5)

    def test_float32_difference_uses_comparison_precision(self):
        cases = [(1.0, -(2**-25), 1.0), (1.0, -(2**-25), 1.0 + 2**-25)]
        maximum = float(np.finfo(np.float32).max)
        cases.append((maximum, -maximum, 2.0 * maximum))
        for observed, expected, tolerance in cases:
            difference = abs(observed - expected)
            for detailed in (False, True):
                with self.subTest(values=(observed, expected), detailed=detailed):
                    options = hv.allclose_comparison_options(tolerance, 0.0, False)
                    options.compute_elementwise_statistics = detailed
                    options.compute_frobenius = detailed
                    options.max_reported_mismatches = 0
                    report = hv.compare(
                        hv.copy_from_numpy(
                            np.asarray([observed], dtype=np.float32), layout="compact"
                        ),
                        hv.copy_from_numpy(
                            np.asarray([expected], dtype=np.float32), layout="compact"
                        ),
                        options,
                    )
                    self.assertEqual(report.passed, difference <= tolerance)
                    self.assertEqual(report.mismatches, int(difference > tolerance))
                    if detailed:
                        self.assertEqual(report.max_absolute_difference, difference)

    def test_symmetric_unit_tolerance_matches_strict_scalar_oracle(self):
        cases = [
            (1.3125, 1.0, 0.1),
            (1.0, 1.3125, 0.1),
            (0.71875, 1.0, 0.1),
            (0.0, 1.0, 0.5),
            (1.0, 1.0002, 0.0002),
            (1.0, 1.001, 0.0002),
        ]
        for dtype, precision in (
            (np.float32, hv.ComparisonArithmeticPrecision.Float32),
            (np.float64, hv.ComparisonArithmeticPrecision.Float64),
        ):
            for observed, expected, tolerance in cases:
                a, b, tol = dtype(observed), dtype(expected), dtype(tolerance)
                with np.errstate(over="ignore", invalid="ignore"):
                    difference = dtype(abs(dtype(a - b)))
                    scale = dtype(dtype(abs(a) + abs(b)) + dtype(1))
                    legacy = bool(a == b or difference < dtype(tol * scale))
                for detailed in (False, True):
                    with self.subTest(dtype=dtype, values=(a, b), detailed=detailed):
                        options = hv.ComparisonOptions()
                        options.relative_tolerance = tolerance
                        options.elementwise_tolerance_model = (
                            hv.ElementwiseToleranceModel.SymmetricUnitScaled
                        )
                        options.arithmetic_precision = precision
                        options.strict_elementwise_tolerance = True
                        options.compute_elementwise_statistics = detailed
                        options.compute_frobenius = detailed
                        options.max_reported_mismatches = 0
                        report = hv.compare(
                            hv.copy_from_numpy(
                                np.asarray([a], dtype=dtype), layout="compact"
                            ),
                            hv.copy_from_numpy(
                                np.asarray([b], dtype=dtype), layout="compact"
                            ),
                            options,
                        )
                        self.assertEqual(report.passed, legacy)

        complex_observed = hv.copy_from_numpy(
            np.asarray([0.09 + 0.09j], dtype=np.complex64), layout="compact"
        )
        complex_expected = hv.copy_from_numpy(
            np.asarray([0.0 + 0.0j], dtype=np.complex64), layout="compact"
        )
        options = hv.ComparisonOptions()
        options.relative_tolerance = 0.1
        options.elementwise_tolerance_model = (
            hv.ElementwiseToleranceModel.SymmetricUnitScaled
        )
        options.arithmetic_precision = hv.ComparisonArithmeticPrecision.Float32
        options.strict_elementwise_tolerance = True
        self.assertTrue(hv.compare(complex_observed, complex_expected, options).passed)
        options.complex_comparison_mode = hv.ComplexComparisonMode.Magnitude
        self.assertFalse(hv.compare(complex_observed, complex_expected, options).passed)

    def test_norm_only_excludes_matching_nonfinite_pairs(self):
        options = hv.ComparisonOptions()
        options.all_close = False
        options.compute_elementwise_statistics = False
        options.equal_nans = True
        expected = hv.copy_from_numpy(
            np.array([3.0, np.inf, np.nan, 4.0]), layout="compact"
        )
        observed = hv.copy_from_numpy(
            np.array([0.0, np.inf, np.nan, 4.0]), layout="compact"
        )

        report = hv.compare(observed, expected, options)
        self.assertEqual(report.compared, 4)
        self.assertEqual(report.frobenius_expected, 5.0)
        self.assertEqual(report.frobenius_observed, 4.0)
        self.assertEqual(report.frobenius_difference, 3.0)
        self.assertEqual(report.relative_frobenius_error, 3.0 / 5.0)

        options.equal_nans = False
        report = hv.compare(observed, expected, options)
        self.assertEqual(report.frobenius_difference, np.inf)
        self.assertEqual(report.max_absolute_difference, np.inf)
        options.non_finite_values_invalidate_relative_norms = True
        report = hv.compare(observed, expected, options)
        self.assertTrue(np.isnan(report.relative_frobenius_error))

    def test_relative_norms_at_the_ends_of_the_float64_range(self):
        # Exact squared magnitudes give the relative norms even where an absolute norm
        # overflows or rounds to a subnormal.
        largest = float(np.finfo(np.float64).max)
        tiny = math.ulp(0.0)
        cases = [
            ([tiny, 1.0, largest, -largest], [2 * tiny, 0.0, -largest, largest]),
            ([largest, largest / 2, tiny], [-largest, largest, 0.0]),
            ([complex(largest, largest), 0j], [complex(-largest, largest / 2), 1j]),
            ([complex(tiny, tiny)] * 2, [0j, complex(0.0, 2 * tiny)]),
            (
                [complex(tiny, 0.0), complex(3 * tiny, tiny)],
                [complex(tiny, tiny), 4 * tiny],
            ),
        ]
        for observed_values, expected_values in cases:
            observed_array = np.asarray(observed_values)
            expected_array = np.asarray(expected_values)
            pairs = [
                tuple(Fraction(part) for part in (o.real, o.imag, e.real, e.imag))
                for o, e in zip(observed_array.tolist(), expected_array.tolist())
            ]
            differences = [(o - e) ** 2 + (oi - ei) ** 2 for o, oi, e, ei in pairs]
            references = [e**2 + ei**2 for _, _, e, ei in pairs]
            relative_norm = math.sqrt(sum(differences) / sum(references))
            relative_maximum = math.sqrt(max(differences) / max(references))
            for mode in (
                hv.ComplexComparisonMode.Componentwise,
                hv.ComplexComparisonMode.Magnitude,
            ):
                for statistics in (False, True):
                    with self.subTest(
                        observed=observed_values, mode=mode, statistics=statistics
                    ):
                        options = hv.ComparisonOptions()
                        options.all_close = False
                        options.compute_elementwise_statistics = statistics
                        options.complex_comparison_mode = mode
                        options.relative_frobenius_tolerance = 0.75
                        report = hv.compare(
                            hv.copy_from_numpy(observed_array, layout="compact"),
                            hv.copy_from_numpy(expected_array, layout="compact"),
                            options,
                        )
                        self.assertLessEqual(
                            abs(report.relative_frobenius_error - relative_norm),
                            2 * math.ulp(relative_norm),
                        )
                        self.assertLessEqual(
                            abs(report.relative_maximum_error - relative_maximum),
                            2 * math.ulp(relative_maximum),
                        )
                        self.assertEqual(report.passed, relative_norm <= 0.75)

    def test_explicit_relative_norm_policy(self):
        options = hv.ComparisonOptions()
        options.all_close = False
        options.compute_frobenius = True
        options.relative_frobenius_tolerance = 1.0
        options.zero_expected_norm_is_nan = True
        options.non_finite_values_invalidate_relative_norms = True

        boundary = hv.compare(
            hv.copy_from_numpy(np.asarray([2.0], dtype=np.float64), layout="compact"),
            hv.copy_from_numpy(np.asarray([1.0], dtype=np.float64), layout="compact"),
            options,
        )
        self.assertEqual(boundary.relative_frobenius_error, 1.0)
        self.assertTrue(boundary.passed)

        zero = hv.copy_from_numpy(np.asarray([0.0], dtype=np.float64), layout="compact")
        zero_result = hv.compare(zero, zero, options)
        self.assertTrue(np.isnan(zero_result.relative_frobenius_error))
        self.assertTrue(np.isnan(zero_result.relative_maximum_error))
        self.assertFalse(zero_result.passed)

    def test_complex_allclose_modes_match_numpy_magnitude_policy(self):
        observed_values = np.asarray([1.0 + 1.0j], dtype=np.complex128)
        expected_values = np.asarray([0.0 + 0.0j], dtype=np.complex128)
        observed = hv.copy_from_numpy(observed_values, layout="compact")
        expected = hv.copy_from_numpy(expected_values, layout="compact")

        magnitude = hv.allclose_comparison_options(1.0, 0.0, equal_nans=False)
        self.assertEqual(
            magnitude.complex_comparison_mode,
            hv.ComplexComparisonMode.Magnitude,
        )
        self.assertFalse(hv.compare(observed, expected, magnitude).passed)
        self.assertEqual(
            hv.compare(observed, expected, magnitude).passed,
            bool(np.allclose(observed_values, expected_values, atol=1.0, rtol=0.0)),
        )

        componentwise = hv.allclose_comparison_options(1.0, 0.0, equal_nans=False)
        componentwise.complex_comparison_mode = hv.ComplexComparisonMode.Componentwise
        self.assertTrue(hv.compare(observed, expected, componentwise).passed)

        magnitude.compute_elementwise_statistics = False
        magnitude.compute_frobenius = False
        self.assertFalse(hv.compare(observed, expected, magnitude).passed)

        boundary_observed_values = np.asarray([0.0 + 0.0j], dtype=np.complex128)
        boundary_expected_values = np.asarray([3.0 + 4.0j], dtype=np.complex128)
        boundary = hv.allclose_comparison_options(0.0, 1.0, equal_nans=False)
        boundary_result = hv.compare(
            hv.copy_from_numpy(boundary_observed_values, layout="compact"),
            hv.copy_from_numpy(boundary_expected_values, layout="compact"),
            boundary,
        )
        reverse_result = hv.compare(
            hv.copy_from_numpy(boundary_expected_values, layout="compact"),
            hv.copy_from_numpy(boundary_observed_values, layout="compact"),
            boundary,
        )
        self.assertEqual(
            boundary_result.passed,
            bool(
                np.allclose(
                    boundary_observed_values,
                    boundary_expected_values,
                    atol=0.0,
                    rtol=1.0,
                )
            ),
        )
        self.assertEqual(
            reverse_result.passed,
            bool(
                np.allclose(
                    boundary_expected_values,
                    boundary_observed_values,
                    atol=0.0,
                    rtol=1.0,
                )
            ),
        )

        nan_observed = hv.copy_from_numpy(
            np.asarray([complex(np.nan, 1.0)], dtype=np.complex128), layout="compact"
        )
        nan_expected = hv.copy_from_numpy(
            np.asarray([complex(1.0, np.nan)], dtype=np.complex128), layout="compact"
        )
        equal_nan = hv.allclose_comparison_options(0.0, 0.0, True)
        nan_result = hv.compare(nan_observed, nan_expected, equal_nan)
        self.assertTrue(nan_result.passed)
        self.assertEqual(nan_result.matched_nans, 1)

        search_observed = hv.copy_from_numpy(
            np.asarray([0.09 + 0.09j], dtype=np.complex128), layout="compact"
        )
        search_expected = hv.copy_from_numpy(
            np.asarray([0.0 + 0.0j], dtype=np.complex128), layout="compact"
        )
        self.assertIsNone(
            hv.find_allclose_tolerance(
                search_observed,
                search_expected,
                [0.1],
                [0.0],
                options=hv.allclose_comparison_options(1e-8, 1e-5, False),
            )
        )
        componentwise_search = hv.allclose_comparison_options(
            absolute_tolerance=1e-8, relative_tolerance=1e-5, equal_nans=False
        )
        componentwise_search.complex_comparison_mode = (
            hv.ComplexComparisonMode.Componentwise
        )
        self.assertIsNotNone(
            hv.find_allclose_tolerance(
                search_observed,
                search_expected,
                [0.1],
                [0.0],
                componentwise_search,
            )
        )

    def test_allclose_policies_match_numpy(self):
        real_values = np.asarray(
            [
                -5.0,
                -4.0,
                -3.0,
                -2.25,
                -2.0,
                -1.1,
                -1.02,
                -1.0,
                -0.05,
                -0.005,
                -0.0,
                0.0,
                0.005,
                0.05,
                1.0,
                1.02,
                1.1,
                1.5,
                2.0,
                2.25,
                2.5,
                3.0,
                4.0,
                5.0,
                np.inf,
                -np.inf,
                np.nan,
            ],
            dtype=np.float64,
        )

        real_types = [
            hv.ScalarType.Float16,
            hv.ScalarType.BFloat16,
            hv.ScalarType.Float8E4M3,
            hv.ScalarType.Float8E5M2,
            hv.ScalarType.Float8E4M3Fnuz,
            hv.ScalarType.Float8E5M2Fnuz,
            hv.ScalarType.Float32,
            hv.ScalarType.Float64,
        ]
        for scalar_type in real_types:
            with self.subTest(scalar_type=scalar_type):
                observed = hv.copy_from_numpy_converted(
                    np.tile(real_values, real_values.size),
                    scalar_type,
                    CAST,
                )
                expected = hv.copy_from_numpy_converted(
                    np.repeat(real_values, real_values.size),
                    scalar_type,
                    CAST,
                )
                observed_values = hv.decode_to_numpy(observed, np.float64)
                expected_values = hv.decode_to_numpy(expected, np.float64)
                options = hv.allclose_comparison_options(
                    absolute_tolerance=1e-8, relative_tolerance=1e-5, equal_nans=False
                )
                options.compute_frobenius = False

                with np.errstate(invalid="ignore"):
                    oracle = np.isclose(
                        observed_values,
                        expected_values,
                        atol=options.absolute_tolerance,
                        rtol=options.relative_tolerance,
                        equal_nan=options.equal_nans,
                    )

                report = hv.compare(observed, expected, options)
                self.assertEqual(
                    report.mismatches,
                    int(np.count_nonzero(~oracle)),
                )
                self.assertEqual(report.passed, bool(np.all(oracle)))

        complex_values = np.asarray(
            [
                0.0 + 0.0j,
                -0.0 + 0.0j,
                1.0 + 1.0j,
                1.0002 + 1.0002j,
                1.001 + 1.0j,
                1.0 + 1.001j,
                complex(np.inf, 0.0),
                complex(0.0, np.inf),
                complex(np.nan, 0.0),
                complex(0.0, np.nan),
            ],
            dtype=np.complex128,
        )
        for scalar_type in [
            hv.ScalarType.ComplexFloat32,
            hv.ScalarType.ComplexFloat64,
        ]:
            with self.subTest(scalar_type=scalar_type):
                observed = hv.copy_from_numpy_converted(
                    np.tile(complex_values, complex_values.size),
                    scalar_type,
                    CAST,
                )
                expected = hv.copy_from_numpy_converted(
                    np.repeat(complex_values, complex_values.size),
                    scalar_type,
                    CAST,
                )
                observed_values = hv.decode_to_numpy(observed, np.complex128)
                expected_values = hv.decode_to_numpy(expected, np.complex128)
                options = hv.allclose_comparison_options(
                    absolute_tolerance=1e-8, relative_tolerance=1e-5, equal_nans=False
                )
                options.compute_frobenius = False

                with np.errstate(invalid="ignore"):
                    oracle = np.isclose(
                        observed_values,
                        expected_values,
                        atol=options.absolute_tolerance,
                        rtol=options.relative_tolerance,
                        equal_nan=options.equal_nans,
                    )
                report = hv.compare(observed, expected, options)
                self.assertEqual(
                    report.mismatches,
                    int(np.count_nonzero(~oracle)),
                )

        for dtype, scalar_type in [
            (np.int8, hv.ScalarType.Int8),
            (np.int32, hv.ScalarType.Int32),
            (np.uint32, hv.ScalarType.UInt32),
        ]:
            observed_values = np.asarray([0, 1, 2, 3], dtype=dtype)
            expected_values = np.asarray([0, 1, 7, 3], dtype=dtype)
            report = hv.compare(
                hv.copy_from_numpy_converted(observed_values, scalar_type, CAST),
                hv.copy_from_numpy_converted(expected_values, scalar_type, CAST),
                hv.ComparisonOptions(),
            )
            self.assertEqual(
                report.mismatches,
                int(np.count_nonzero(observed_values != expected_values)),
            )

    def test_explicit_tolerance_uses_numpy_boundary(self):
        observed = hv.copy_from_numpy(
            np.asarray([1.02, 0.0], dtype=np.float32), layout="compact"
        )
        expected = hv.copy_from_numpy(
            np.asarray([1.0, 1.0], dtype=np.float32), layout="compact"
        )

        defaults = hv.allclose_comparison_options(
            absolute_tolerance=1e-8, relative_tolerance=1e-5, equal_nans=False
        )
        defaults.compute_frobenius = False
        self.assertEqual(hv.compare(observed, expected, defaults).mismatches, 2)

        overridden = hv.allclose_comparison_options(0.01, 0.02, equal_nans=False)
        overridden.compute_frobenius = False
        self.assertEqual(
            hv.compare(observed, expected, overridden).mismatches,
            1,
        )

        exact_boundary = hv.allclose_comparison_options(0.0, 1.0, equal_nans=False)
        exact_boundary.compute_frobenius = False
        boundary_observed = hv.copy_from_numpy(
            np.asarray([0.0], dtype=np.float32), layout="compact"
        )
        boundary_expected = hv.copy_from_numpy(
            np.asarray([1.0], dtype=np.float32), layout="compact"
        )
        self.assertTrue(
            hv.compare(boundary_observed, boundary_expected, exact_boundary).passed
        )

    def test_relative_policy_scales_at_large_magnitudes(self):
        cases = [
            (
                np.float32,
                hv.ScalarType.Float32,
                np.float32(1.0e6),
                np.float32(100.0),
                np.float32(500.0),
            ),
            (
                np.float64,
                hv.ScalarType.Float64,
                np.float64(1.0e12),
                np.float64(1.0),
                np.float64(5.0),
            ),
        ]
        for dtype, scalar_type, base, accepted_delta, rejected_delta in cases:
            with self.subTest(scalar_type=scalar_type):
                tolerance = 0.0002 if scalar_type == hv.ScalarType.Float32 else 1e-12
                options = hv.allclose_comparison_options(
                    tolerance, 2.0 * tolerance, equal_nans=False
                )
                options.compute_frobenius = False
                accepted = hv.compare(
                    hv.copy_from_numpy(
                        np.asarray([base], dtype=dtype), layout="compact"
                    ),
                    hv.copy_from_numpy(
                        np.asarray([base + accepted_delta], dtype=dtype),
                        layout="compact",
                    ),
                    options,
                )
                rejected = hv.compare(
                    hv.copy_from_numpy(
                        np.asarray([base], dtype=dtype), layout="compact"
                    ),
                    hv.copy_from_numpy(
                        np.asarray([base + rejected_delta], dtype=dtype),
                        layout="compact",
                    ),
                    options,
                )
                self.assertTrue(accepted.passed)
                self.assertFalse(rejected.passed)

    def test_float32_policy_rejects_opposite_signs_near_zero(self):
        observed = hv.copy_from_numpy(
            np.asarray([-0.0001, -0.0002], dtype=np.float32), layout="compact"
        )
        expected = hv.copy_from_numpy(
            np.asarray([0.0001, 0.0002], dtype=np.float32), layout="compact"
        )
        options = hv.allclose_comparison_options(0.0002, 0.0004, equal_nans=False)
        options.compute_frobenius = False
        report = hv.compare(observed, expected, options)
        self.assertFalse(report.passed)
        self.assertEqual(report.mismatches, 1)

    def test_signed_zero_matches_numpy(self):
        observed = hv.copy_from_numpy(
            np.asarray([0.0, -0.0], dtype=np.float64), layout="compact"
        )
        expected = hv.copy_from_numpy(
            np.asarray([-0.0, 0.0], dtype=np.float64), layout="compact"
        )
        options = hv.ComparisonOptions()
        options.compute_frobenius = False
        self.assertTrue(hv.compare(observed, expected, options).passed)
