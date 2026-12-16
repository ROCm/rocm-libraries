# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import hostnumerics as hv


class MxStorageTests(unittest.TestCase):
    def test_padded_columns_and_partial_blocks(self):
        mx = hv.MxTensor.allocate(
            hv.Shape([3, 2]), hv.ScalarType.Float4E2M1, hv.ScalarType.E8M0, 5, 0, 2
        )
        self.assertEqual((mx.block_axis, mx.block_size), (0, 2))
        self.assertEqual(mx.scales.shape, [2, 2])
        self.assertEqual(mx.data.strides, [1, 5])
        self.assertEqual(mx.data.storage, bytes(5))
        self.assertEqual(mx.scales.storage, bytes(4))

        data = hv.Tensor.from_storage(
            mx.data.type,
            hv.Layout(hv.Shape([3, 2]), [1, 3], 0),
            bytes([0x21, 0x43, 0x65]),
        )
        scales = hv.Tensor.from_storage(
            mx.scales.type,
            hv.Layout(hv.Shape([2, 2]), [2, 1], 0),
            bytes([127, 128, 126, 129]),
        )
        mx.data.copy_logical_elements_from(data)
        mx.scales.copy_logical_elements_from(scales)
        self.assertEqual(mx.data.storage, bytes([0x21, 0x03, 0x40, 0x65, 0x00]))
        self.assertEqual(mx.scales.storage, scales.storage)
