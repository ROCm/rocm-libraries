# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import numpy as np

import hostnumerics as hv


class TwoOfFourMetadataTests(unittest.TestCase):
    # Tutorial: each pair names the positions kept in one group of four.
    def test_pack_three_groups(self):
        exact = hv.ScalarConversionOptions(
            hv.IntegerRounding.TowardZero, hv.IntegerOverflow.Identity
        )
        indices = hv.Tensor.from_values(
            hv.ScalarType.UInt8, [6], [0, 2, 1, 3, 0, 1], exact
        )
        metadata = hv.encode_two_of_four_metadata(indices, axis=0)
        # 0 + 4*2 = 8, 1 + 4*3 = 13, 0 + 4*1 = 4. The last high nibble is zero.
        self.assertEqual(metadata.type, hv.ScalarType.UInt8)
        self.assertEqual(metadata.shape, [2])
        self.assertEqual(metadata.storage, bytes([0xD8, 0x04]))

    def test_each_pair_along_a_reversed_middle_axis(self):
        # All six possible pairs, with different bytes on neighboring lines.
        pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], np.uint8)
        lines = np.stack([np.roll(pairs, i, axis=0) for i in range(4)])
        values = lines.reshape(2, 2, 12).transpose(0, 2, 1)
        backing = values[:, ::-1, :].copy()
        indices = hv.copy_from_numpy(backing[:, ::-1, :], layout="preserve")
        result = hv.encode_two_of_four_metadata(indices, axis=1)
        self.assertEqual(result.shape, [2, 3, 2])
        self.assertEqual(result.strides, [6, 2, 1])
        # Unpack every two-bit field independently, including the high nibble.
        packed = hv.decode_to_numpy(result)
        for shift in range(4):
            np.testing.assert_array_equal(
                (packed >> (2 * shift)) & 3, values[:, shift::4, :]
            )

    def test_empty_lines_and_invalid_inputs(self):
        for shape, expected in [([0, 6], [0, 2]), ([3, 0], [3, 0])]:
            indices = hv.Tensor(hv.ScalarType.UInt8, hv.Shape(shape))
            self.assertEqual(hv.encode_two_of_four_metadata(indices, 1).shape, expected)

        for values in ([1, 1], [2, 0], [0, 4], [0, 1, 2]):
            with self.subTest(values=values), self.assertRaises(RuntimeError):
                hv.encode_two_of_four_metadata(
                    hv.copy_from_numpy(np.array(values, np.uint8), layout="compact"), 0
                )
        for kind, shape, axis in (
            (hv.ScalarType.Int8, [2], 0),
            (hv.ScalarType.UInt8, [], 0),
            (hv.ScalarType.UInt8, [2], 1),
        ):
            with self.subTest(kind=kind, shape=shape, axis=axis), self.assertRaises(
                RuntimeError
            ):
                hv.encode_two_of_four_metadata(hv.Tensor(kind, hv.Shape(shape)), axis)
