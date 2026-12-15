# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import math
import unittest

import numpy as np

import hostnumerics as hv
from _scalar_oracle import BINARY_FORMATS, decode_binary, pack_little_endian


CAST = hv.ScalarConversionOptions(
    hv.IntegerRounding.TowardZero, hv.IntegerOverflow.ModuloWrap
)


class CodecTests(unittest.TestCase):
    def assert_values_equal(self, observed, expected):
        observed = np.asarray(observed)
        expected = np.asarray(expected)
        np.testing.assert_array_equal(np.isnan(observed), np.isnan(expected))
        np.testing.assert_array_equal(np.isposinf(observed), np.isposinf(expected))
        np.testing.assert_array_equal(np.isneginf(observed), np.isneginf(expected))
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(observed[finite], expected[finite])
        zeros = finite & (expected == 0)
        np.testing.assert_array_equal(
            np.signbit(observed[zeros]), np.signbit(expected[zeros])
        )

    def test_exhaustive_decode_and_non_nan_round_trip(self):
        for fmt in BINARY_FORMATS:
            with self.subTest(format=fmt.name):
                raw = np.arange(1 << fmt.storage_bits, dtype=np.uint16)
                tensor = hv.Tensor.from_storage(
                    fmt.scalar_type,
                    hv.Layout.contiguous_last_dimension_fastest(hv.Shape([raw.size])),
                    pack_little_endian(raw, fmt.storage_bits),
                )
                if fmt.scalar_type == hv.ScalarType.Float16:
                    expected = raw.view(np.float16).astype(np.float32)
                elif fmt.scalar_type == hv.ScalarType.BFloat16:
                    expected = (raw.astype(np.uint32) << 16).view(np.float32)
                else:
                    expected = np.array(
                        [decode_binary(fmt, int(code)) for code in raw], np.float32
                    )
                self.assert_values_equal(
                    hv.decode_to_numpy(tensor, np.float32), expected
                )

                # NaNs may lose their payload. The high bit of unsigned E4M3 is unused.
                keep = ~np.isnan(expected)
                encoded = hv.copy_from_numpy_converted(
                    expected[keep], fmt.scalar_type, CAST
                )
                if fmt.scalar_type == hv.ScalarType.E4M3:
                    raw &= 0x7F
                self.assertEqual(
                    encoded.storage, pack_little_endian(raw[keep], fmt.storage_bits)
                )

    def test_e8m0_has_no_zero_encoding(self):
        raw = bytes([0, 1, 127, 128, 254, 255])
        tensor = hv.Tensor.from_storage(
            hv.ScalarType.E8M0,
            hv.Layout.contiguous_last_dimension_fastest(hv.Shape([len(raw)])),
            raw,
        )
        observed = hv.decode_to_numpy(tensor, np.float32)
        expected = np.asarray(
            [
                math.ldexp(1.0, -127),
                math.ldexp(1.0, -126),
                1.0,
                2.0,
                math.ldexp(1.0, 127),
                math.nan,
            ],
            dtype=np.float32,
        )
        self.assert_values_equal(observed, expected)

    def test_e8m0_zero_uses_exponent_field_with_zero_sentinel(self):
        raw = bytes([0, 1, 127, 128, 254, 255])
        tensor = hv.Tensor.from_storage(
            hv.ScalarType.E8M0Zero,
            hv.Layout.contiguous_last_dimension_fastest(hv.Shape([len(raw)])),
            raw,
        )
        observed = hv.decode_to_numpy(tensor, np.float32)
        expected = np.asarray(
            [
                0.0,
                math.ldexp(1.0, -126),
                1.0,
                2.0,
                math.ldexp(1.0, 127),
                math.nan,
            ],
            dtype=np.float32,
        )
        self.assert_values_equal(observed, expected)

        encoded = hv.copy_from_numpy_converted(
            np.asarray([0.0, 1.75, -2.0, np.inf], dtype=np.float32),
            hv.ScalarType.E8M0Zero,
            CAST,
        )
        self.assertEqual(encoded.storage, bytes([0, 127, 128, 255]))


if __name__ == "__main__":
    unittest.main()
