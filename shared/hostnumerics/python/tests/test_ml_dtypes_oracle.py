# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import ml_dtypes
import numpy as np

import hostnumerics as hv
from _scalar_oracle import assert_float_values_equal, pack_little_endian


FORMATS = (
    ("bfloat16", hv.ScalarType.BFloat16, ml_dtypes.bfloat16, 16),
    ("float4_e2m1fn", hv.ScalarType.Float4E2M1, ml_dtypes.float4_e2m1fn, 4),
    ("float6_e2m3fn", hv.ScalarType.Float6E2M3, ml_dtypes.float6_e2m3fn, 6),
    ("float6_e3m2fn", hv.ScalarType.Float6E3M2, ml_dtypes.float6_e3m2fn, 6),
    ("float8_e4m3fn", hv.ScalarType.Float8E4M3, ml_dtypes.float8_e4m3fn, 8),
    ("float8_e5m2", hv.ScalarType.Float8E5M2, ml_dtypes.float8_e5m2, 8),
    (
        "float8_e4m3fnuz",
        hv.ScalarType.Float8E4M3Fnuz,
        ml_dtypes.float8_e4m3fnuz,
        8,
    ),
    (
        "float8_e5m2fnuz",
        hv.ScalarType.Float8E5M2Fnuz,
        ml_dtypes.float8_e5m2fnuz,
        8,
    ),
    ("float8_e8m0fnu", hv.ScalarType.E8M0, ml_dtypes.float8_e8m0fnu, 8),
)


class MlDtypesOracleTests(unittest.TestCase):
    def test_exhaustive_raw_decode_mappings(self):
        # ml_dtypes supplies the value oracle only. Host packing, quantization,
        # saturation, and NaN policies remain covered by the raw-bit tests.
        for name, scalar_type, oracle_type, bits in FORMATS:
            with self.subTest(format=name):
                storage_type = np.uint16 if bits == 16 else np.uint8
                raw = np.arange(1 << bits, dtype=storage_type)
                expected = raw.view(np.dtype(oracle_type)).astype(np.float32)
                imported = hv.copy_from_numpy(raw.view(oracle_type), layout="compact")
                self.assertEqual(imported.type, scalar_type)
                storage = pack_little_endian(raw, bits)
                np.testing.assert_array_equal(
                    np.frombuffer(imported.storage, dtype=np.uint8),
                    np.frombuffer(storage, dtype=np.uint8),
                )
                tensor = hv.Tensor.from_storage(
                    scalar_type,
                    hv.Layout.contiguous_last_dimension_fastest(hv.Shape([raw.size])),
                    storage,
                )
                observed = hv.decode_to_numpy(tensor, np.float32)
                assert_float_values_equal(observed, expected)

    def test_four_bit_integer_codes_in_a_reversed_gapped_view(self):
        codes = np.array([8, 1, 13, 2, 7], dtype=np.uint8)
        for dtype, decoded_dtype in (
            (ml_dtypes.int4, np.int8),
            (ml_dtypes.uint4, np.uint8),
        ):
            with self.subTest(dtype=dtype):
                values = codes.view(dtype)[::-2]
                tensor = hv.copy_from_numpy(values, layout="preserve")
                self.assertEqual(tensor.strides, [-2])
                self.assertEqual(tensor.offset, 4)
                self.assertEqual(tensor.storage, bytes.fromhex("08 0d 07"))
                decoded = hv.decode_to_numpy(tensor)
                self.assertEqual(decoded.dtype, decoded_dtype)
                np.testing.assert_array_equal(decoded, values.astype(decoded_dtype))


if __name__ == "__main__":
    unittest.main()
