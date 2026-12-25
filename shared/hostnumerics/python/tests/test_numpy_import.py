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
        tensor = hn.copy_from_numpy(words.view(np.float16)[:, 2::-2], layout="compact")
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
        tensor = hn.copy_from_numpy(scalar, layout="compact")
        self.assertEqual(tensor.shape, [])
        self.assertEqual(tensor.storage, scalar.tobytes())

        empty = hn.copy_from_numpy(
            np.empty((2, 0, 3), dtype=np.float32), layout="compact"
        )
        self.assertEqual(empty.shape, [2, 0, 3])
        self.assertEqual(empty.strides, [0, 3, 1])
        self.assertEqual(empty.storage, b"")

    def test_non_native_byte_order_requires_conversion(self):
        values = np.array([1.25, -2.5], dtype=np.dtype(np.float32).newbyteorder("S"))
        with self.assertRaisesRegex(ValueError, "native byte order"):
            hn.copy_from_numpy(values, layout="compact")

        options = hn.ScalarConversionOptions(
            hn.IntegerRounding.TowardZero, hn.IntegerOverflow.Identity
        )
        converted = hn.copy_from_numpy_converted(values, hn.ScalarType.Float32, options)
        np.testing.assert_array_equal(hn.decode_to_numpy(converted), values)

    def test_preserve_uses_ndarray_strides_even_on_degenerate_axes(self):
        base = np.arange(7, dtype=np.int32)
        for array in (
            base[5:4:-1],
            base[None, :],
            base[None, :0],
            np.broadcast_to(base[1:2], (3, 4)),
        ):
            with self.subTest(shape=array.shape, strides=array.strides):
                tensor = hn.copy_from_numpy(array, layout="preserve")
                self.assertEqual(
                    tensor.strides, [s // array.itemsize for s in array.strides]
                )
                np.testing.assert_array_equal(hn.decode_to_numpy(tensor), array)
        with self.assertRaisesRegex(ValueError, "layout"):
            hn.copy_from_numpy(base, layout="K")

    def test_conversion_keeps_integer_precision_and_rejects_unknown_sources(self):
        value = 2**53 + 1
        options = hn.ScalarConversionOptions(
            hn.IntegerRounding.TowardZero, hn.IntegerOverflow.Identity
        )
        swapped = np.array([value], dtype=np.dtype(np.uint64).newbyteorder("S"))
        tensor = hn.copy_from_numpy_converted(swapped, hn.ScalarType.Int64, options)
        self.assertEqual(tensor.values, [value])
        unsupported = [np.dtype(object)]
        if np.dtype(np.longdouble).itemsize > np.dtype(np.float64).itemsize:
            unsupported.append(np.dtype(np.longdouble))
        for dtype in unsupported:
            with self.subTest(dtype=dtype), self.assertRaisesRegex(
                TypeError, "source dtype"
            ):
                hn.copy_from_numpy_converted(
                    np.array([value], dtype=dtype), hn.ScalarType.Int64, options
                )
