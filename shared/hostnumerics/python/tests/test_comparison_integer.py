# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from fractions import Fraction
from itertools import product

import ml_dtypes

from _hostnumerics_test_support import *  # noqa: F403


class ComparisonIntegerTests(unittest.TestCase):  # noqa: F405
    def test_integer_comparison_is_exact_beyond_float64_precision(self):
        observed_unsigned = np.asarray(
            [2**53, 2**63, np.iinfo(np.uint64).max],
            dtype=np.uint64,
        )
        expected_unsigned = np.asarray(
            [2**53 + 1, 2**63, np.iinfo(np.uint64).max - 1],
            dtype=np.uint64,
        )
        unsigned_report = hv.compare(
            hv.copy_from_numpy(observed_unsigned, layout="compact"),
            hv.copy_from_numpy(expected_unsigned, layout="compact"),
            options=hv.ComparisonOptions(),
        )
        self.assertEqual(
            unsigned_report.mismatches,
            int(np.count_nonzero(observed_unsigned != expected_unsigned)),
        )
        self.assertFalse(unsigned_report.passed)

        observed_signed = np.asarray(
            [np.iinfo(np.int64).min, 2**53, np.iinfo(np.int64).max],
            dtype=np.int64,
        )
        expected_signed = np.asarray(
            [np.iinfo(np.int64).max, 2**53 + 1, np.iinfo(np.int64).max],
            dtype=np.int64,
        )
        signed_report = hv.compare(
            hv.copy_from_numpy(observed_signed, layout="compact"),
            hv.copy_from_numpy(expected_signed, layout="compact"),
            options=hv.ComparisonOptions(),
        )
        self.assertEqual(
            signed_report.mismatches,
            int(np.count_nonzero(observed_signed != expected_signed)),
        )
        self.assertFalse(signed_report.passed)

    def test_mixed_integer_types_compare_exact_values(self):
        cases = (
            (np.int8, [-1, 5, 127], np.uint8, [255, 5, 127]),
            (np.uint64, [2**63, 0], np.int64, [2**63 - 1, -(2**63)]),
            (ml_dtypes.int4, [-8, 7, 0], np.int32, [-8, 7, 1]),
            (np.uint16, [65535, 1], np.uint32, [65535, 2**31]),
            (np.bool_, [True, False], np.uint8, [1, 1]),
        )
        for observed_type, observed_values, expected_type, expected_values in cases:
            differences = [
                abs(int(observed) - int(expected))
                for observed, expected in zip(observed_values, expected_values)
            ]
            report = hv.compare(
                hv.copy_from_numpy(
                    np.asarray(observed_values, dtype=observed_type), layout="compact"
                ),
                hv.copy_from_numpy(
                    np.asarray(expected_values, dtype=expected_type), layout="compact"
                ),
                options=hv.ComparisonOptions(),
            )
            with self.subTest(observed=observed_type, expected=expected_type):
                self.assertEqual(report.mismatches, sum(d != 0 for d in differences))
                self.assertEqual(report.max_absolute_difference, max(differences))

    def test_mixed_integer_differences_survive_floating_point_rounding(self):
        cases = (
            (2**53 + 1, float(2**53), np.uint64),
            (2**64 - 1, float(2**64), np.uint64),
            (-(2**63) + 1, -float(2**63), np.int64),
            (2**53 + 1, complex(2**53, 1), np.int64),
            (7, 7.25, np.int64),
            (2**53 + 1, -1.0, np.uint64),
            (2**53 + 1, -math.ulp(0.0), np.uint64),
        )
        for integer, floating, dtype in cases:
            real_difference = abs(Fraction(integer) - Fraction(floating.real))
            difference = math.hypot(float(real_difference), floating.imag)
            integer_tensor = hv.copy_from_numpy(
                np.asarray([integer], dtype=dtype), layout="compact"
            )
            floating_tensor = hv.copy_from_numpy(
                np.asarray([floating]), layout="compact"
            )
            for observed, expected in (
                (integer_tensor, floating_tensor),
                (floating_tensor, integer_tensor),
            ):
                for tolerance in (0.0, difference):
                    options = hv.allclose_comparison_options(tolerance, 0.0, False)
                    options.compute_ulp = True
                    options.ulp_type = hv.ScalarType.UInt64
                    report = hv.compare(observed, expected, options)
                    with self.subTest(
                        integer=integer, floating=floating, tolerance=tolerance
                    ):
                        self.assertEqual(report.passed, difference <= tolerance)
                        self.assertEqual(report.max_absolute_difference, difference)
                        self.assertEqual(report.frobenius_difference, difference)
                        self.assertEqual(
                            report.maximum_ulp,
                            max(float(real_difference), abs(floating.imag)),
                        )

    def test_encoded_ulp_rounds_the_stored_value_directly(self):
        formats = ((hv.ScalarType.Float32, 23), (hv.ScalarType.BFloat16, 7))
        for (target, mantissa_bits), exponent in product(formats, (27, 60)):
            midpoint = 2**exponent + 2 ** (exponent - 1 - mantissa_bits)
            options = hv.ComparisonOptions()
            options.compute_ulp = True
            options.ulp_type = target
            options.ulp_mode = hv.UlpComparisonMode.EncodedDistance
            above = hv.copy_from_numpy(
                np.array([midpoint + 1], dtype=np.uint64), layout="compact"
            )
            for dtype in (np.float64, np.uint64):
                tie = hv.copy_from_numpy(
                    np.array([midpoint], dtype=dtype), layout="compact"
                )
                with self.subTest(target=target, dtype=dtype, exponent=exponent):
                    self.assertEqual(hv.compare(above, tie, options).maximum_ulp, 1.0)
                    self.assertEqual(hv.compare(tie, above, options).maximum_ulp, 1.0)

    def test_tolerated_adjacent_integers_still_report_their_difference(self):
        options = hv.allclose_comparison_options(1.0, 0.0, False)
        options.compute_frobenius = False
        a = hv.copy_from_numpy(np.array([2**53], dtype=np.uint64), layout="compact")
        b = hv.copy_from_numpy(np.array([2**53 + 1], dtype=np.uint64), layout="compact")
        report = hv.compare(a, b, options)
        self.assertTrue(report.passed)
        self.assertEqual(report.max_absolute_difference, 1.0)
