# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import numpy as np

import hostnumerics as hv


class BlockDequantizationTests(unittest.TestCase):
    def test_decodes_stored_unsigned_codes(self):
        data = hv.Tensor.from_storage(
            hv.ScalarType.UInt4, hv.Layout(hv.Shape([1, 3]), [3, 1], 0), b"\x70\x0f"
        )
        scales = hv.copy_from_numpy(
            np.array([[2, 0.5]], dtype=np.float32), layout="compact"
        )
        zero = hv.Tensor.from_storage(
            hv.ScalarType.UInt4, hv.Layout(hv.Shape([]), [], 0), b"\x08"
        )
        result = hv.dequantize_blocks(
            data,
            scales,
            block_axis=1,
            block_size=2,
            output_type=hv.ScalarType.Float16,
            zero_points=zero,
        )
        np.testing.assert_array_equal(hv.decode_to_numpy(result), [[-16, -2, 3.5]])


if __name__ == "__main__":
    unittest.main()
