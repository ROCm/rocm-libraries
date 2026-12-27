# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import ml_dtypes
import numpy as np

import hostnumerics as hv


class BlockDequantizationTests(unittest.TestCase):
    def test_decodes_unsigned_codes_with_a_shared_zero_point(self):
        # Tutorial. Three codes at block size two require two scales.
        exact = hv.ScalarConversionOptions(
            hv.IntegerRounding.TowardZero, hv.IntegerOverflow.Identity
        )
        data = hv.Tensor.from_values(hv.ScalarType.UInt4, [1, 3], [0, 7, 15], exact)
        scales = hv.Tensor.from_values(hv.ScalarType.Float32, [1, 2], [2, 0.5], exact)
        zero = hv.Tensor.from_values(hv.ScalarType.UInt4, [], [8], exact)
        result = hv.dequantize_blocks(
            data,
            scales,
            block_axis=1,
            block_size=2,
            output_type=hv.ScalarType.Float16,
            zero_points=zero,
        )
        # Codes 0 and 7 form the first block and use scale 2. Code 15 forms the
        # partial second block and uses scale 0.5. Each code subtracts zero point 8:
        # (0 - 8) * 2 = -16, (7 - 8) * 2 = -2 and (15 - 8) * 0.5 = 3.5.
        np.testing.assert_array_equal(hv.decode_to_numpy(result), [[-16, -2, 3.5]])

    def test_scale_and_code_format_examples(self):
        cases = (
            (ml_dtypes.float4_e2m1fn, ml_dtypes.float8_e8m0fnu, hv.ScalarType.Float32),
            (ml_dtypes.float6_e2m3fn, ml_dtypes.bfloat16, hv.ScalarType.BFloat16),
            (ml_dtypes.uint4, np.float32, hv.ScalarType.Float16),
        )
        for code_type, scale_type, output_type in cases:
            with self.subTest(code_type=code_type, output_type=output_type):
                codes = np.arange(8).astype(code_type)[None, :]
                data = hv.copy_from_numpy(codes, layout="compact")
                scales = hv.copy_from_numpy(
                    np.array([[2]], dtype=scale_type), layout="compact"
                )
                zero = None
                expected = codes.astype(np.float32) * 2
                if code_type == ml_dtypes.uint4:
                    zero = hv.copy_from_numpy(
                        np.array(8, dtype=code_type), layout="compact"
                    )
                    expected = (codes.astype(np.float32) - 8) * 2
                result = hv.dequantize_blocks(data, scales, 1, 8, output_type, zero)
                self.assertEqual(result.type, output_type)
                np.testing.assert_array_equal(hv.decode_to_numpy(result), expected)

    def test_decodes_reversed_codes_and_scales_with_broadcast_zero_points(self):
        codes = np.arange(10).reshape(2, 5).astype(ml_dtypes.uint4)[::-1, :]
        scales = np.array([[2, 4, -1], [0.5, -2, 1]], dtype=np.float32)[:, ::-1]
        zeros = np.array([[1], [8]], dtype=ml_dtypes.uint4)
        result = hv.dequantize_blocks(
            hv.copy_from_numpy(codes, layout="preserve"),
            hv.copy_from_numpy(scales, layout="preserve"),
            1,
            2,
            hv.ScalarType.Float32,
            hv.copy_from_numpy(zeros, layout="compact"),
        )
        expected = (codes.astype(np.float32) - zeros.astype(np.float32)) * np.repeat(
            scales, 2, axis=1
        )[:, :5]
        self.assertEqual(result.strides, [1, 2])
        np.testing.assert_array_equal(hv.decode_to_numpy(result), expected)

    def test_rounds_once_at_the_output(self):
        data = hv.copy_from_numpy(
            np.array([[3]], dtype=ml_dtypes.int4), layout="compact"
        )
        scales = hv.copy_from_numpy(
            np.array([[1 + 2**-10]], dtype=np.float32), layout="compact"
        )
        exact = np.array([[3 + 3 * 2**-10]], dtype=np.float32)
        for output_type, dtype in (
            (hv.ScalarType.Float32, np.float32),
            (hv.ScalarType.Float16, np.float16),
            (hv.ScalarType.BFloat16, ml_dtypes.bfloat16),
        ):
            with self.subTest(output_type=output_type):
                result = hv.dequantize_blocks(data, scales, 0, 32, output_type)
                self.assertEqual(result.type, output_type)
                np.testing.assert_array_equal(
                    hv.decode_to_numpy(result), exact.astype(dtype).astype(np.float32)
                )

    def test_decodes_partial_column_blocks_across_uneven_chunks(self):
        rows, columns, block_size = 131, 65, 8
        codes = np.broadcast_to(np.int8(3), (rows, columns))
        # 17 blocks per column give 1105 blocks, an uneven split across two workers.
        scales = np.arange(1, 17 * columns + 1, dtype=np.float32).reshape(17, columns)
        result = hv.dequantize_blocks(
            hv.copy_from_numpy(codes, layout="preserve"),
            hv.copy_from_numpy(scales, layout="compact"),
            0,
            block_size,
            hv.ScalarType.Float32,
        )
        expected = 3 * np.repeat(scales, block_size, axis=0)[:rows]
        np.testing.assert_array_equal(hv.decode_to_numpy(result), expected)

    def test_decodes_mx_tensor_with_transposed_scales(self):
        # Both [ceil(3 / 2), 2] and [2, ceil(3 / 2)] are [2, 2], so distinct
        # off-diagonal scales detect forgetting to transpose MxTensor.scales.
        mx = hv.MxTensor.allocate(
            hv.Shape([3, 2]), hv.ScalarType.Float4E2M1, hv.ScalarType.E8M0, 5, 0, 2
        )
        codes = np.array(
            [[1.0, 2.0], [3.0, 4.0], [1.5, 0.5]], dtype=ml_dtypes.float4_e2m1fn
        )
        mx_scales = np.array([[1.0, 2.0], [4.0, 8.0]], dtype=ml_dtypes.float8_e8m0fnu)
        mx.data.copy_logical_elements_from(hv.copy_from_numpy(codes, layout="compact"))
        mx.scales.copy_logical_elements_from(
            hv.copy_from_numpy(mx_scales, layout="compact")
        )
        decoded = hv.dequantize_blocks(
            mx.data,
            mx.scales.permute(hv.Permutation([1, 0])),
            mx.block_axis,
            mx.block_size,
            hv.ScalarType.Float32,
        )
        expected = (
            codes.astype(np.float32)
            * np.repeat(mx_scales.T.astype(np.float32), mx.block_size, axis=0)[:3]
        )
        np.testing.assert_array_equal(hv.decode_to_numpy(decoded), expected)

    def test_validates_empty_matrices_and_metadata(self):
        data = hv.copy_from_numpy(
            np.empty((0, 3), dtype=ml_dtypes.int4), layout="compact"
        )
        scales = hv.copy_from_numpy(
            np.empty((0, 3), dtype=np.float32), layout="compact"
        )
        output = hv.ScalarType.Float16
        result = hv.dequantize_blocks(data, scales, 0, 32, output)
        self.assertEqual(result.shape, [0, 3])

        with self.assertRaisesRegex(RuntimeError, "valid block axis and size"):
            hv.dequantize_blocks(data, scales, 2, 32, output)
        with self.assertRaisesRegex(RuntimeError, "valid block axis and size"):
            hv.dequantize_blocks(data, scales, 0, 0, output)
        with self.assertRaisesRegex(RuntimeError, "Block scales"):
            hv.dequantize_blocks(data, scales, 1, 32, output)
        with self.assertRaisesRegex(
            RuntimeError, "requires Float16, BFloat16 or Float32"
        ):
            hv.dequantize_blocks(data, scales, 0, 32, hv.ScalarType.Int4)
        wrong_type_zero = hv.Tensor(hv.ScalarType.UInt4, hv.Shape([]))
        with self.assertRaisesRegex(RuntimeError, "same type"):
            hv.dequantize_blocks(data, scales, 0, 32, output, wrong_type_zero)
        zeros = hv.copy_from_numpy(np.zeros(4, dtype=ml_dtypes.int4), layout="compact")
        with self.assertRaisesRegex(RuntimeError, "cannot broadcast"):
            hv.dequantize_blocks(data, scales, 0, 32, output, zeros)


if __name__ == "__main__":
    unittest.main()
