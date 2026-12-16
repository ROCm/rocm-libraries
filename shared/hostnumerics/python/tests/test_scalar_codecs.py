# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import math
import unittest

import numpy as np

import hostnumerics as hv
from _scalar_oracle import (
    BINARY_FORMATS,
    assert_float_values_equal,
    decode_binary,
    pack_little_endian,
    unpack_little_endian,
)


CAST = hv.ScalarConversionOptions(
    hv.IntegerRounding.TowardZero, hv.IntegerOverflow.ModuloWrap
)


class CodecTests(unittest.TestCase):
    def test_exhaustive_decode_and_non_nan_encode(self):
        for fmt in BINARY_FORMATS:
            with self.subTest(format=fmt.scalar_type):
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
                assert_float_values_equal(
                    hv.decode_to_numpy(tensor, np.float32), expected
                )

                # NaNs may lose their payload. The high bit of unsigned E4M3 is unused.
                keep = ~np.isnan(expected)
                encoded = hv.copy_from_numpy_converted(
                    expected[keep], fmt.scalar_type, CAST
                )
                if fmt.scalar_type == hv.ScalarType.E4M3:
                    raw &= 0x7F
                codes = raw[keep]
                np.testing.assert_array_equal(
                    unpack_little_endian(encoded.storage, len(codes), fmt.storage_bits),
                    codes,
                )

    def test_e8m0_has_no_zero_encoding(self):
        # OCP MX v1.0, Table 7. Codes 0x00 through 0xFE encode 2**(code - 127).
        # Code 0xFF encodes NaN.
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
        assert_float_values_equal(observed, expected)

    def test_e8m0_zero_uses_exponent_field_with_zero_sentinel(self):
        # E8M0Zero decodes code 0 as zero and all other codes as in E8M0.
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
        assert_float_values_equal(observed, expected)

        encoded = hv.copy_from_numpy_converted(
            np.asarray([0.0, 1.75, -2.0, np.inf], dtype=np.float32),
            hv.ScalarType.E8M0Zero,
            CAST,
        )
        self.assertEqual(encoded.storage, bytes([0, 127, 128, 255]))


if __name__ == "__main__":
    unittest.main()
