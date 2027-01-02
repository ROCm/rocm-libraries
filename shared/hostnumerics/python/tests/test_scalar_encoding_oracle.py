# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import numpy as np

import hostnumerics as hv
from _scalar_oracle import BINARY_FORMATS, finite_binary_value, unpack_little_endian


# Only the default floating-point options affect these conversions.
CAST = hv.ScalarConversionOptions(
    hv.IntegerRounding.TowardZero, hv.IntegerOverflow.ModuloWrap
)


def encode_codes(fmt, values):
    tensor = hv.copy_from_numpy_converted(
        np.asarray(values, dtype=np.float32), fmt.scalar_type, CAST
    )
    return unpack_little_endian(tensor.storage, len(values), fmt.storage_bits)


class ScalarEncodingOracleTests(unittest.TestCase):
    def test_adjacent_midpoints_use_round_to_nearest_even(self):
        for fmt in BINARY_FORMATS:
            # Form each midpoint in double so that adding large BF16 neighbors
            # cannot overflow. All these midpoints are exactly representable in FP32.
            finite = np.array(
                [finite_binary_value(fmt, i) for i in range(fmt.maximum_finite_raw + 1)]
            )
            if fmt.overflow_to_infinity:
                # The next power of two sets the overflow threshold. For FP16,
                # 65504 and 65536 have midpoint 65520, which rounds to infinity.
                finite = np.append(finite, finite[-1] + (finite[-1] - finite[-2]))
            lower = np.arange(len(finite) - 1, dtype=np.uint16)
            midpoint = ((finite[:-1] + finite[1:]) / 2).astype(np.float32)
            for position, values, expected in (
                ("below", np.nextafter(midpoint, np.float32(-np.inf)), lower),
                ("tie", midpoint, lower + (lower % 2)),
                ("above", np.nextafter(midpoint, np.float32(np.inf)), lower + 1),
            ):
                with self.subTest(format=fmt.scalar_type, magnitude=position):
                    np.testing.assert_array_equal(encode_codes(fmt, values), expected)
                    if fmt.signed:
                        negative = expected | fmt.sign_mask
                        negative[expected == 0] = fmt.negative_zero_raw
                        np.testing.assert_array_equal(
                            encode_codes(fmt, -values), negative
                        )

    def test_negative_zero_overflow_infinity_and_nan(self):
        # IEEE 754 binary32 quiet NaNs with only the top fraction bit set.
        positive_nan, negative_nan = np.array(
            [0x7FC00000, 0xFFC00000], dtype=np.uint32
        ).view(np.float32)
        for fmt in BINARY_FORMATS:
            largest = fmt.maximum_finite_raw
            values = [np.finfo(np.float32).max, np.inf, positive_nan]
            expected = [
                fmt.infinity_raw if fmt.overflow_to_infinity else largest,
                fmt.infinity_raw if fmt.infinity_raw is not None else largest,
                fmt.nan_raw if fmt.nan_raw is not None else largest,
            ]
            if fmt.signed:
                values.extend([-np.finfo(np.float32).max, -np.inf, negative_nan])
                expected += [fmt.sign_mask | code for code in expected]
            else:
                # Unsigned scale NaNs are canonical regardless of input sign.
                values.append(negative_nan)
                expected.append(fmt.nan_raw)

            values.append(-0.0)
            expected.append(fmt.negative_zero_raw)
            with self.subTest(format=fmt.scalar_type):
                np.testing.assert_array_equal(encode_codes(fmt, values), expected)

    def test_only_input_infinities_use_nan_codes(self):
        for precision in (
            hv.FloatingSourcePrecision.Float32,
            hv.FloatingSourcePrecision.Direct,
        ):
            conversion = hv.ScalarConversionOptions(
                hv.IntegerRounding.TowardZero,
                hv.IntegerOverflow.ModuloWrap,
                floating_source_precision=precision,
                floating_overflow=hv.FloatingOverflow.InfinityToNaN,
            )
            # Both finite values overflow Float32. Keep them distinct from input infinities.
            values = [1e100, -1e100, np.inf, -np.inf]
            for scalar_type, expected in (
                (hv.ScalarType.Float8E4M3, "7e fe 7f ff"),
                (hv.ScalarType.Float8E4M3Fnuz, "7f ff 80 80"),
                (hv.ScalarType.Float8E5M2Fnuz, "7f ff 80 80"),
            ):
                with self.subTest(precision=precision, scalar_type=scalar_type):
                    result = hv.Tensor.from_values(scalar_type, [4], values, conversion)
                    self.assertEqual(result.storage, bytes.fromhex(expected))
            scale = hv.Tensor.from_values(
                hv.ScalarType.E8M0, [2], [1e100, np.inf], conversion
            )
            self.assertEqual(scale.storage, bytes.fromhex("fe ff"))

    def test_e8m0_encoding(self):
        # OCP MX v1.0, Table 7 puts 2**127 at 0xFE and NaN at 0xFF.
        # HostNumerics clamps zero and infinity to the finite endpoints and
        # selects the even exponent code on ties (0.75 -> 0.5, 1.5 -> 2).
        # ml_dtypes 0.6.0 selects the upper code at both ties.
        ties = np.array([0.75, 1.5], dtype=np.float32)
        for values, expected in (
            ([0.0, -0.0, 2.0**-127, 2.0**-126], [0, 0, 0, 1]),
            (np.nextafter(ties, np.float32(-np.inf)), [126, 127]),
            (ties, [126, 128]),
            (np.nextafter(ties, np.float32(np.inf)), [127, 128]),
            (
                [2.0**127, np.finfo(np.float32).max, np.inf, np.nan, -np.nan],
                [0xFE, 0xFE, 0xFE, 0xFF, 0xFF],
            ),
        ):
            with self.subTest(values=values):
                encoded = hv.copy_from_numpy_converted(
                    np.asarray(values, dtype=np.float32), hv.ScalarType.E8M0, CAST
                )
                self.assertEqual(encoded.storage, bytes(expected))

    def test_unsigned_scales_reject_negative_inputs(self):
        for scalar_type in (hv.ScalarType.E4M3, hv.ScalarType.E5M3, hv.ScalarType.E8M0):
            for invalid in (-1.0, -np.inf):
                values = np.array([invalid], dtype=np.float32)
                with self.subTest(format=scalar_type, value=invalid):
                    with self.assertRaisesRegex(RuntimeError, "negative values"):
                        hv.copy_from_numpy_converted(values, scalar_type, CAST)

    def test_subbyte_codes_pack_across_byte_boundaries(self):
        # For E2M3 the codes 0x24, 0x2a and 0x2c start at bits 0, 6 and 12.
        # The second code straddles two bytes. Unused high bits stay zero.
        for scalar_type, values, storage in (
            (hv.ScalarType.Float4E2M1, [-0.5, -1.0, -1.5], "a9 0b"),
            (hv.ScalarType.Float6E2M3, [-0.5, -1.25, -1.5], "a4 ca 02"),
            (hv.ScalarType.Float6E3M2, [-0.5, -1.25, -1.5], "68 eb 02"),
        ):
            with self.subTest(format=scalar_type):
                tensor = hv.copy_from_numpy_converted(
                    np.array(values, dtype=np.float32), scalar_type, CAST
                )
                self.assertEqual(tensor.storage, bytes.fromhex(storage))


if __name__ == "__main__":
    unittest.main()
