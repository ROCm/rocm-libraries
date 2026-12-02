# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import numpy as np

import hostnumerics as hn


class NumpyImportTests(unittest.TestCase):
    def test_compact_copy_preserves_half_encodings(self):
        # Select columns 2 and 0 in that order. The inputs include a signed
        # zero, a subnormal, and two different NaN encodings.
        words = np.array(
            [[0x7C21, 0x3C00, 0x8000, 0x4000], [0xFE55, 0x4200, 0x0001, 0x4400]],
            dtype=np.uint16,
        )
        tensor = hn.from_numpy(words.view(np.float16)[:, 2::-2])
        words.fill(0)

        self.assertEqual(tensor.type, hn.ScalarType.Float16)
        self.assertEqual(tensor.shape, [2, 2])
        self.assertEqual(tensor.strides, [2, 1])
        self.assertEqual(tensor.offset, 0)
        np.testing.assert_array_equal(
            np.frombuffer(tensor.storage, dtype=np.uint16),
            [0x8000, 0x7C21, 0x0001, 0xFE55],
        )

    def test_scalar_and_empty_layouts(self):
        scalar = np.array(0x7FA00022, dtype=np.uint32).view(np.float32)
        tensor = hn.from_numpy(scalar)
        self.assertEqual(tensor.shape, [])
        self.assertEqual(tensor.storage, scalar.tobytes())

        empty = hn.from_numpy(np.empty((2, 0, 3), dtype=np.float32))
        self.assertEqual(empty.shape, [2, 0, 3])
        self.assertEqual(empty.strides, [0, 3, 1])
        self.assertEqual(empty.storage, b"")

    def test_non_native_byte_order_requires_conversion(self):
        values = np.array([1.25, -2.5], dtype=np.dtype(np.float32).newbyteorder("S"))
        with self.assertRaisesRegex(RuntimeError, "has no exact ScalarType"):
            hn.from_numpy(values)

        options = hn.ScalarConversionOptions(
            hn.IntegerRounding.TowardZero, hn.IntegerOverflow.Identity
        )
        converted = hn.from_numpy_converted(values, hn.ScalarType.Float32, options)
        np.testing.assert_array_equal(hn.to_numpy(converted), values)
