# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import math
import unittest

import numpy as np

import hostnumerics as hv
from _scalar_oracle import (
    BINARY_FORMATS,
    finite_binary_value,
    pack_little_endian,
    unpack_little_endian,
)


# Conversions in these tests truncate and wrap integers, as a C++ cast does.
CAST = hv.ScalarConversionOptions(
    hv.IntegerRounding.TowardZero, hv.IntegerOverflow.ModuloWrap
)


PACKED_FORMATS = tuple(fmt for fmt in BINARY_FORMATS if fmt.storage_bits < 8)


def encode_codes(format_spec, values):
    tensor = hv.copy_from_numpy_converted(
        np.asarray(values, dtype=np.float32), format_spec.scalar_type, CAST
    )
    return unpack_little_endian(tensor.storage, len(values), format_spec.storage_bits)


def float32_from_bits(raw):
    return np.asarray([raw], dtype=np.uint32).view(np.float32)[0]


class ScalarEncodingOracleTests(unittest.TestCase):
    def test_zero_subnormal_and_normal_boundary_encodings(self):
        for format_spec in BINARY_FORMATS:
            maximum_subnormal_raw = (1 << format_spec.mantissa_bits) - 1
            minimum_normal_raw = 1 << format_spec.mantissa_bits
            values = [
                np.float32(0.0),
                np.float32(-0.0),
                np.float32(finite_binary_value(format_spec, 1)),
                np.float32(finite_binary_value(format_spec, maximum_subnormal_raw)),
                np.float32(finite_binary_value(format_spec, minimum_normal_raw)),
            ]
            expected = [
                0,
                format_spec.sign_mask if format_spec.signed_zero else 0,
                1,
                maximum_subnormal_raw,
                minimum_normal_raw,
            ]
            with self.subTest(format=format_spec.name):
                self.assertEqual(encode_codes(format_spec, values), expected)

        # E8M0 has neither zero nor subnormals: zero clamps to its minimum
        # exponent code, which also represents 2**-127.
        minimum = np.float32(math.ldexp(1.0, -127))
        next_value = np.float32(math.ldexp(1.0, -126))
        tensor = hv.copy_from_numpy_converted(
            np.asarray([0.0, -0.0, minimum, next_value], dtype=np.float32),
            hv.ScalarType.E8M0,
            CAST,
        )
        self.assertEqual(tensor.storage, bytes([0x00, 0x00, 0x00, 0x01]))

    def test_adjacent_midpoints_use_round_to_nearest_even(self):
        for fmt in BINARY_FORMATS:
            # Form each midpoint in double so that adding large BF16 neighbors
            # cannot overflow. All these midpoints are exactly representable in FP32.
            finite = np.array(
                [finite_binary_value(fmt, i) for i in range(fmt.maximum_finite_raw + 1)]
            )
            if fmt.finite_overflow_raw == fmt.infinity_raw:
                # The next power of two sets the overflow threshold. For FP16,
                # 65504 and 65536 have midpoint 65520, which rounds to infinity.
                finite = np.append(finite, finite[-1] + (finite[-1] - finite[-2]))
            lower = np.arange(len(finite) - 1, dtype=np.uint16)
            midpoint = ((finite[:-1] + finite[1:]) / 2).astype(np.float32)
            for values, expected in (
                (np.nextafter(midpoint, -np.float32(np.inf)), lower),
                (midpoint, lower + (lower % 2)),
                (np.nextafter(midpoint, np.float32(np.inf)), lower + 1),
            ):
                with self.subTest(format=fmt.name, first_value=values[0]):
                    np.testing.assert_array_equal(encode_codes(fmt, values), expected)
                    if fmt.signed:
                        negative = expected | fmt.sign_mask
                        if not fmt.signed_zero:
                            negative[expected == 0] = 0
                        np.testing.assert_array_equal(
                            encode_codes(fmt, -values), negative
                        )

        # E8M0 applies the same even-code tie rule between adjacent powers of
        # two. These pairs exercise both lower-even and lower-odd outcomes.
        values = []
        expected = []
        for lower_raw in (126, 127):
            lower = np.float32(math.ldexp(1.0, lower_raw - 127))
            upper = np.float32(math.ldexp(1.0, lower_raw + 1 - 127))
            midpoint = np.float32((float(lower) + float(upper)) / 2.0)
            values.extend(
                [
                    np.nextafter(midpoint, np.float32(-np.inf)),
                    midpoint,
                    np.nextafter(midpoint, np.float32(np.inf)),
                ]
            )
            expected.extend(
                [
                    lower_raw,
                    lower_raw if lower_raw % 2 == 0 else lower_raw + 1,
                    lower_raw + 1,
                ]
            )
        encoded = hv.copy_from_numpy_converted(
            np.asarray(values, dtype=np.float32), hv.ScalarType.E8M0, CAST
        )
        self.assertEqual(encoded.storage, bytes(expected))

    def test_finite_overflow_infinity_and_nan_policies(self):
        positive_nan = float32_from_bits(0x7FC00000)
        negative_nan = float32_from_bits(0xFFC00000)
        maximum_float32 = np.finfo(np.float32).max

        for format_spec in BINARY_FORMATS:
            maximum = np.float32(
                finite_binary_value(format_spec, format_spec.maximum_finite_raw)
            )
            values = [maximum, maximum_float32, np.float32(np.inf), positive_nan]
            expected = [
                format_spec.maximum_finite_raw,
                format_spec.finite_overflow_raw,
                (
                    format_spec.infinity_raw
                    if format_spec.infinity_raw is not None
                    else format_spec.maximum_finite_raw
                ),
                (
                    format_spec.nan_raw
                    if format_spec.nan_raw is not None
                    else format_spec.maximum_finite_raw
                ),
            ]

            if format_spec.signed:
                values.extend(
                    [-maximum, -maximum_float32, np.float32(-np.inf), negative_nan]
                )
                expected += [format_spec.sign_mask | code for code in expected]
            else:
                # Unsigned scale NaNs are canonical regardless of input sign.
                values.append(negative_nan)
                expected.append(format_spec.nan_raw)

            with self.subTest(format=format_spec.name):
                self.assertEqual(encode_codes(format_spec, values), expected)

        e8m0 = hv.copy_from_numpy_converted(
            np.asarray(
                [
                    math.ldexp(1.0, 127),
                    maximum_float32,
                    np.inf,
                    positive_nan,
                    negative_nan,
                ],
                dtype=np.float32,
            ),
            hv.ScalarType.E8M0,
            CAST,
        )
        self.assertEqual(e8m0.storage, bytes([0xFE, 0xFE, 0xFE, 0xFF, 0xFF]))

    def test_unsigned_scales_reject_negative_inputs(self):
        for scalar_type in (hv.ScalarType.E4M3, hv.ScalarType.E5M3, hv.ScalarType.E8M0):
            for invalid in (-1.0, -np.inf):
                values = np.array([invalid], dtype=np.float32)
                with self.subTest(format=scalar_type, value=invalid):
                    with self.assertRaisesRegex(RuntimeError, "negative values"):
                        hv.copy_from_numpy_converted(values, scalar_type, CAST)

    def test_subbyte_codes_pack_across_byte_boundaries(self):
        for format_spec in PACKED_FORMATS:
            maximum_subnormal_raw = (1 << format_spec.mantissa_bits) - 1
            minimum_normal_raw = 1 << format_spec.mantissa_bits
            unity_raw = format_spec.exponent_bias << format_spec.mantissa_bits
            codes = [
                0,
                1,
                maximum_subnormal_raw,
                minimum_normal_raw,
                unity_raw,
                unity_raw + 1,
                format_spec.maximum_finite_raw,
                format_spec.sign_mask | 1,
                format_spec.sign_mask | format_spec.maximum_finite_raw,
                format_spec.sign_mask,
            ]
            values = np.asarray(
                [finite_binary_value(format_spec, raw) for raw in codes],
                dtype=np.float32,
            )
            observed = hv.copy_from_numpy_converted(
                values, format_spec.scalar_type, CAST
            )
            with self.subTest(format=format_spec.name):
                self.assertEqual(
                    observed.storage,
                    pack_little_endian(codes, format_spec.storage_bits),
                )
                self.assertEqual(
                    unpack_little_endian(
                        observed.storage, len(codes), format_spec.storage_bits
                    ),
                    codes,
                )


if __name__ == "__main__":
    unittest.main()
