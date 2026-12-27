# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import gc
import unittest
import weakref

import ml_dtypes
import numpy as np

import hostnumerics as hv


CAST = hv.ScalarConversionOptions(
    hv.IntegerRounding.TowardZero, hv.IntegerOverflow.ModuloWrap
)


class TensorApiTests(unittest.TestCase):
    # Tutorial. Import a NumPy array and decode it back into an independent array.
    def test_numpy_round_trip(self):
        values = np.arange(12, dtype=np.float32).reshape(3, 4)
        tensor = hv.copy_from_numpy(values, layout="compact")
        self.assertEqual(tensor.type, hv.ScalarType.Float32)
        self.assertEqual(tensor.shape, [3, 4])
        decoded = hv.decode_to_numpy(tensor)
        np.testing.assert_array_equal(decoded, values)
        decoded[0, 0] = -17.0
        self.assertEqual(tensor[0, 0].item(), values[0, 0])

    def test_from_values_preserves_integer_sources(self):
        identity = hv.ScalarConversionOptions(
            hv.IntegerRounding.TowardZero, hv.IntegerOverflow.Identity
        )
        for scalar_type, values in (
            (hv.ScalarType.Int64, [-(2**63), 2**53 + 1, 2**63 - 1]),
            (hv.ScalarType.UInt64, [2**64 - 1, 3.0, True]),
        ):
            with self.subTest(scalar_type=scalar_type):
                tensor = hv.Tensor.from_values(
                    scalar_type, [len(values)], values, identity
                )
                self.assertEqual(tensor.values, [int(value) for value in values])
        complex_tensor = hv.Tensor.from_values(
            hv.ScalarType.ComplexFloat64, [], [1 + 2j], identity
        )
        self.assertEqual(complex_tensor.item(), 1 + 2j)
        for value in (-(2**63) - 1, 2**64):
            with self.subTest(value=value), self.assertRaises(OverflowError):
                hv.Tensor.from_values(hv.ScalarType.UInt64, [], [value], identity)

    def test_numpy_tensor_preserves_strides_and_zero_fills_gaps(self):
        storage = np.asarray(
            [
                1.0,
                np.inf,
                2.0,
                np.inf,
                3.0,
                4.0,
                np.inf,
                5.0,
                np.inf,
                6.0,
            ],
            dtype=np.float32,
        )
        values = storage.reshape(2, 5)[:, ::2]
        view = hv.copy_from_numpy(values, layout="preserve")

        self.assertEqual(view.type, hv.ScalarType.Float32)
        self.assertEqual(view.shape, [2, 3])
        self.assertEqual(view.strides, [5, 2])
        self.assertEqual(view.offset, 0)
        self.assertEqual(
            view.storage, np.where(np.isinf(storage), 0, storage).tobytes()
        )
        np.testing.assert_array_equal(hv.decode_to_numpy(view), values)

    def test_numpy_tensor_preserves_negative_strides(self):
        values = np.arange(24, dtype=np.float32).reshape(4, 6)[::-1, ::-2]
        view = hv.copy_from_numpy(values, layout="preserve")

        self.assertEqual(view.shape, [4, 3])
        self.assertEqual(view.strides, [-6, -2])
        self.assertEqual(view.offset, 22)
        self.assertEqual(len(view.storage), 23 * values.itemsize)
        np.testing.assert_array_equal(hv.decode_to_numpy(view), values)

    def test_scalar_item_and_broadcast_view(self):
        scalar = hv.copy_from_numpy(np.asarray(3.5, dtype=np.float32), layout="compact")
        self.assertEqual(scalar.item(), 3.5)
        self.assertEqual(
            hv.copy_from_numpy(
                np.asarray(2**63 - 1, dtype=np.int64), layout="compact"
            ).item(),
            2**63 - 1,
        )
        self.assertEqual(
            hv.copy_from_numpy(
                np.asarray(2**64 - 1, dtype=np.uint64), layout="compact"
            ).item(),
            2**64 - 1,
        )
        self.assertEqual(
            hv.copy_from_numpy(
                np.asarray(1.25 - 2.5j, dtype=np.complex64), layout="compact"
            ).item(),
            complex(1.25, -2.5),
        )
        self.assertEqual(
            hv.copy_from_numpy_converted(
                np.asarray(1.5, dtype=np.float32), hv.ScalarType.Float4E2M1, CAST
            ).item(),
            1.5,
        )

        broadcast = scalar.broadcast_to([2, 3])
        self.assertEqual(broadcast.shape, [2, 3])
        self.assertEqual(broadcast.strides, [0, 0])
        np.testing.assert_array_equal(
            hv.decode_to_numpy(broadcast), np.full((2, 3), 3.5, dtype=np.float32)
        )

        vector = hv.copy_from_numpy(
            np.asarray([1.0, 2.0], dtype=np.float32), layout="compact"
        )
        expanded = vector.expand_dims(1)
        self.assertEqual(expanded.shape, [2, 1])
        self.assertEqual(expanded.strides, [1, 0])
        np.testing.assert_array_equal(
            hv.decode_to_numpy(expanded),
            np.asarray([[1.0], [2.0]], dtype=np.float32),
        )

        with self.assertRaisesRegex(RuntimeError, "rank-zero"):
            hv.copy_from_numpy(
                np.asarray([1.0], dtype=np.float32), layout="compact"
            ).item()

    def test_tensor_conversion_preserves_layout(self):
        values = np.arange(24, dtype=np.float32).reshape(4, 6)[::-1, ::-2]
        view = hv.copy_from_numpy(values, layout="preserve")

        copied = view.to(hv.ScalarType.Float32, CAST)
        self.assertEqual(copied.strides, view.strides)
        self.assertEqual(copied.offset, view.offset)
        np.testing.assert_array_equal(hv.decode_to_numpy(copied), values)

        converted = view.to(hv.ScalarType.Float16, CAST)
        self.assertEqual(converted.strides, view.strides)
        self.assertEqual(converted.offset, view.offset)
        np.testing.assert_array_equal(
            hv.decode_to_numpy(converted), values.astype(np.float16)
        )

        bfloat_source = hv.copy_from_numpy(
            np.asarray([1.1, -2.25], dtype=np.float32), layout="compact"
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(bfloat_source.to(hv.ScalarType.BFloat16, CAST)),
            np.asarray([1.1, -2.25], dtype=ml_dtypes.bfloat16).astype(np.float32),
        )

        packed = hv.copy_from_numpy_converted(
            np.asarray([-6.0, -0.5, 1.5, 6.0], dtype=np.float32),
            hv.ScalarType.Float4E2M1,
            CAST,
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(packed.to(hv.ScalarType.Float32, CAST)),
            np.asarray([-6.0, -0.5, 1.5, 6.0], dtype=np.float32),
        )

    def test_numpy_tensor_owns_an_independent_copy(self):
        values = np.arange(6, dtype=np.float32).reshape(2, 3)
        expected = values.copy()
        view = hv.copy_from_numpy(values, layout="preserve")

        values[1, 2] = -17.0
        np.testing.assert_array_equal(hv.decode_to_numpy(view), expected)

    def test_numpy_tensor_does_not_retain_source_owner(self):
        values = np.arange(6, dtype=np.float64)
        owner = weakref.ref(values)
        view = hv.copy_from_numpy(values, layout="preserve")

        del values
        gc.collect()
        self.assertIsNone(owner())
        np.testing.assert_array_equal(
            hv.decode_to_numpy(view), np.arange(6, dtype=np.float64)
        )

    def test_numpy_tensor_accepts_read_only_array(self):
        values = np.arange(6, dtype=np.int32).reshape(2, 3)
        values.flags.writeable = False
        view = hv.copy_from_numpy(values, layout="preserve")

        self.assertEqual(view.type, hv.ScalarType.Int32)
        np.testing.assert_array_equal(hv.decode_to_numpy(view), values)

    def test_numpy_tensor_requires_native_storage(self):
        with self.assertRaises(TypeError):
            hv.copy_from_numpy([1.0, 2.0], layout="preserve")
        with self.assertRaises(ValueError):
            hv.copy_from_numpy(
                np.arange(4, dtype=np.dtype(np.float32).newbyteorder("S")),
                layout="preserve",
            )

        byte_storage = np.arange(16, dtype=np.uint8)
        byte_strided = np.ndarray(
            shape=(3,),
            dtype=np.int16,
            buffer=byte_storage,
            strides=(3,),
        )
        with self.assertRaisesRegex(ValueError, "divisible by the item size"):
            hv.copy_from_numpy(byte_strided, layout="preserve")

    def test_affine_layout_decode(self):
        storage = np.asarray(
            [-99.0, 1.0, 2.0, -99.0, 3.0, 4.0, -99.0],
            dtype=np.float32,
        )
        layout = hv.Layout(hv.Shape([2, 2]), [1, 3], 1)
        encoded = storage.tobytes()
        tensor = hv.Tensor.from_storage(hv.ScalarType.Float32, layout, storage)
        storage.fill(0)
        self.assertEqual(tensor.storage, encoded)
        with self.assertRaisesRegex(ValueError, "C-contiguous"):
            hv.Tensor.from_storage(hv.ScalarType.Float32, layout, storage[::2])
        np.testing.assert_array_equal(
            hv.decode_to_numpy(tensor),
            np.asarray([[1.0, 3.0], [2.0, 4.0]], dtype=np.float32),
        )

    def test_multidimensional_slice_view(self):
        values = np.arange(120, dtype=np.float32).reshape(2, 5, 3, 4)
        tensor = hv.copy_from_numpy(values, layout="compact")
        view = tensor[:, ::2, -1, :]

        self.assertIsInstance(view, hv.Tensor)
        self.assertEqual(view.type, tensor.type)
        self.assertEqual(view.shape, [2, 3, 4])
        self.assertEqual(view.strides, [60, 24, 1])
        self.assertEqual(view.offset, 8)
        np.testing.assert_array_equal(hv.decode_to_numpy(view), values[:, ::2, -1, :])
        np.testing.assert_array_equal(hv.decode_to_numpy(tensor[-1]), values[-1])
        np.testing.assert_array_equal(hv.decode_to_numpy(tensor[()]), values)
        scalar = tensor[-1, -1, -1, -1]
        self.assertEqual(scalar.shape, [])
        self.assertEqual(scalar.item(), values[-1, -1, -1, -1].item())

    def test_slice_bounds_steps_and_empty_results(self):
        for extent in (0, 1, 2, 5):
            values = np.arange(extent, dtype=np.int32)
            tensor = hv.copy_from_numpy(values, layout="compact")
            for key in (
                slice(None),
                slice(None, None, 2),
                slice(None, None, -1),
                slice(None, None, -2),
                slice(1, 4),
                slice(4, 1),
                slice(-100, 100, 3),
                slice(100, -100, -3),
                slice(-(10**100), 10**100, 2),
                slice(None, None, 10**100),
                slice(None, None, -(10**100)),
            ):
                with self.subTest(extent=extent, key=key):
                    view = tensor[key]
                    expected = values[key]
                    self.assertEqual(view.shape, list(expected.shape))
                    np.testing.assert_array_equal(hv.decode_to_numpy(view), expected)
                    if expected.size > 1:
                        self.assertEqual(
                            view.strides,
                            [stride // values.itemsize for stride in expected.strides],
                        )
        values = np.arange(6, dtype=np.int32).reshape(2, 3)
        tensor = hv.copy_from_numpy(values, layout="compact")
        self.assertEqual(tensor[0, ::-3].strides, [-3])
        for key in ((slice(0, 0), -1), (slice(None), slice(3, 3, -1))):
            np.testing.assert_array_equal(hv.decode_to_numpy(tensor[key]), values[key])

    def test_slices_of_reversed_gapped_and_broadcast_views(self):
        values = np.arange(240, dtype=np.float32).reshape(2, 5, 3, 8)
        reversed_values = values[::-1, ::-1, :, ::2]
        tensor = hv.copy_from_numpy(reversed_values, layout="preserve")
        view = tensor[:, ::-2, -1, ::-1]
        np.testing.assert_array_equal(
            hv.decode_to_numpy(view), reversed_values[:, ::-2, -1, ::-1]
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(view[::-1, 1:, ::2]),
            reversed_values[:, ::-2, -1, ::-1][::-1, 1:, ::2],
        )

        scalar = hv.copy_from_numpy(np.asarray(3.5, dtype=np.float32), layout="compact")
        broadcast = scalar.broadcast_to([2, 5, 3, 4])[:, ::2, -1, :]
        self.assertEqual(broadcast.strides, [0, 0, 0])
        np.testing.assert_array_equal(
            hv.decode_to_numpy(broadcast),
            np.full((2, 3, 4), 3.5, dtype=np.float32),
        )

    def test_integer_index_protocol_and_scalar_tensors(self):
        class LastIndex:
            def __index__(self):
                return -1

        for values in (
            np.asarray([2**64 - 2, 2**64 - 1], dtype=np.uint64),
            np.asarray([1.0 + 2.0j, 3.0 - 4.0j], dtype=np.complex128),
            np.asarray([False, True], dtype=np.bool_),
        ):
            tensor = hv.copy_from_numpy(values, layout="compact")
            for key in (-1, np.int64(-1), LastIndex()):
                scalar = tensor[key]
                self.assertIsInstance(scalar, hv.Tensor)
                self.assertEqual(scalar.type, tensor.type)
                self.assertEqual(scalar.shape, [])
                self.assertEqual(scalar.item(), values[-1].item())
                self.assertEqual(scalar[()].item(), scalar.item())

    def test_slice_view_retains_storage(self):
        values = np.arange(120, dtype=np.float32).reshape(2, 5, 3, 4)
        tensor = hv.copy_from_numpy(values, layout="compact")
        view = tensor[:, ::2, -1, :]
        del tensor
        gc.collect()
        np.testing.assert_array_equal(hv.decode_to_numpy(view), values[:, ::2, -1, :])

    def test_iteration_selects_shared_rows_and_stops(self):
        values = np.arange(24, dtype=np.float32).reshape(4, 6)[::-2, ::-2]
        tensor = hv.copy_from_numpy(values, layout="preserve")
        self.assertEqual(len(tensor), len(values))
        iterator = iter(tensor)
        first = next(iterator)
        np.testing.assert_array_equal(hv.decode_to_numpy(first), values[0])
        del tensor
        gc.collect()
        np.testing.assert_array_equal(hv.decode_to_numpy(next(iterator)), values[1])
        for _ in range(2):
            with self.assertRaises(StopIteration):
                next(iterator)
        self.assertEqual(
            list(
                hv.copy_from_numpy(np.empty((0, 3), dtype=np.float32), layout="compact")
            ),
            [],
        )
        self.assertEqual(
            len(
                hv.copy_from_numpy(np.empty((0, 3), dtype=np.float32), layout="compact")
            ),
            0,
        )
        self.assertEqual(
            [
                value.item()
                for value in hv.copy_from_numpy(
                    np.asarray([2, 3], dtype=np.int32), layout="compact"
                )
            ],
            [2, 3],
        )
        with self.assertRaises(TypeError):
            iter(hv.copy_from_numpy(np.asarray(0, dtype=np.int32), layout="compact"))
        with self.assertRaises(TypeError):
            len(hv.copy_from_numpy(np.asarray(0, dtype=np.int32), layout="compact"))

    def test_truth_value_uses_the_sole_element(self):
        for value, dtype in (
            (0, np.int32),
            (2**64 - 1, np.uint64),
            (-0.0, np.float64),
            (np.nan, np.float64),
            (0j, np.complex128),
            (2j, np.complex128),
            (False, np.bool_),
            (True, np.bool_),
        ):
            for shape in ((), (1,), (1, 1)):
                with self.subTest(value=value, shape=shape):
                    array = np.asarray(value, dtype=dtype).reshape(shape)
                    self.assertEqual(
                        bool(hv.copy_from_numpy(array, layout="compact")), bool(array)
                    )
        packed = hv.copy_from_numpy_converted(
            np.asarray([0.0, 1.5], dtype=np.float32), hv.ScalarType.Float4E2M1, CAST
        )
        self.assertFalse(bool(packed[0]))
        self.assertTrue(bool(packed[1:]))
        for shape in ((0,), (1, 0), (2,), (2, 3)):
            with self.subTest(shape=shape), self.assertRaisesRegex(
                Exception, "ambiguous"
            ):
                bool(
                    hv.copy_from_numpy(
                        np.zeros(shape, dtype=np.int32), layout="compact"
                    )
                )

    def test_packed_slice_view_decodes_values(self):
        for scalar_type, samples in (
            (hv.ScalarType.Int4, [-8, -3, 0, 2, 7]),
            (hv.ScalarType.Float4E2M1, [-6.0, -0.5, 0.0, 1.5, 6.0]),
            (hv.ScalarType.Float6E2M3, [-2.0, -0.5, 0.0, 1.5, 2.0]),
        ):
            with self.subTest(scalar_type=scalar_type):
                values = np.resize(np.asarray(samples, dtype=np.float32), 100)
                tensor = hv.copy_from_numpy_converted(
                    values.reshape(2, 5, 2, 5), scalar_type, CAST
                )
                expected = values.reshape(2, 5, 2, 5)
                view = tensor[:, ::2, -1, :]
                self.assertEqual(view.offset, 5)
                np.testing.assert_array_equal(
                    hv.decode_to_numpy(view), expected[:, ::2, -1, :]
                )

    def test_invalid_tensor_indices(self):
        tensor = hv.copy_from_numpy(
            np.arange(6, dtype=np.float32).reshape(2, 3), layout="compact"
        )
        for index in (-3, 2, -(10**100), 10**100):
            with self.subTest(index=index), self.assertRaisesRegex(
                Exception, "Tensor index .*axis 0"
            ):
                tensor[index]
        for key in (
            1.5,
            True,
            np.bool_(True),
            np.asarray(0),
            np.asarray([0, 1]),
            [0, 1],
            "0",
        ):
            with self.subTest(key=key), self.assertRaisesRegex(
                Exception, "integer positions and slices"
            ):
                tensor[key]
        with self.assertRaisesRegex(Exception, "3 indices.*rank 2"):
            tensor[:, :, :]
        with self.assertRaisesRegex(Exception, "only one ellipsis"):
            tensor[..., ...]
        with self.assertRaisesRegex(Exception, "slice step cannot be zero"):
            tensor[::0]
        with self.assertRaisesRegex(Exception, "Tensor index .*axis 1"):
            tensor[:0, 3]
        with self.assertRaisesRegex(Exception, "Tensor index .*axis 0"):
            hv.copy_from_numpy(np.empty((0,), dtype=np.float32), layout="compact")[-1]
        with self.assertRaisesRegex(Exception, "1 indices.*rank 0"):
            hv.copy_from_numpy(np.asarray(1.0, dtype=np.float32), layout="compact")[:]
        huge_extent = hv.copy_from_numpy(
            np.asarray(1.0, dtype=np.float32), layout="compact"
        ).broadcast_to([int(np.iinfo(np.uintp).max)])
        with self.assertRaisesRegex(Exception, "extent exceeds Python"):
            huge_extent[:]

        class InvalidIndex:
            def __index__(self):
                raise RuntimeError("index conversion failed")

        with self.assertRaisesRegex(Exception, "index conversion failed"):
            tensor[InvalidIndex()]
        with self.assertRaisesRegex(Exception, "slice indices must be integers"):
            tensor[1.5:]
        with self.assertRaisesRegex(Exception, "Tensor index exceeds Python"):
            tensor[10**5000]

    def test_slicing_degenerate_axes_avoids_unused_stride_overflow(self):
        tensor = hv.Tensor.from_storage(
            hv.ScalarType.Float32,
            hv.Layout(hv.Shape([1]), [int(np.iinfo(np.intp).min)], 0),
            np.asarray([3.5], dtype=np.float32).tobytes(),
        )
        self.assertEqual(tensor[::-1][0].item(), 3.5)
        self.assertEqual(tensor[:0:-1].shape, [0])
        empty = hv.Tensor.from_storage(
            hv.ScalarType.Float32,
            hv.Layout(hv.Shape([0, 3]), [1, int(np.iinfo(np.intp).max)], 0),
            b"",
        )
        self.assertEqual(empty[:, ::2].shape, [0, 2])

    def test_ellipsis_and_newaxis_select_shared_views(self):
        values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        tensor = hv.copy_from_numpy(values, layout="preserve")
        for key in (
            Ellipsis,
            None,
            (Ellipsis, -1),
            (None, Ellipsis, -1, None),
            (slice(None, None, -1), None, Ellipsis, slice(None, None, 2)),
            (0, 1, 2, Ellipsis),
            (0, None, 1, None, 2, None),
            (slice(0, 0), Ellipsis, None),
        ):
            with self.subTest(key=key):
                view = tensor[key]
                self.assertEqual(view.shape, list(np.asarray(values[key]).shape))
                np.testing.assert_array_equal(hv.decode_to_numpy(view), values[key])
        scalar = tensor[0, 0, 0]
        self.assertEqual(scalar[...].item(), 0)
        self.assertEqual(scalar[None, ..., None].shape, [1, 1])

    # Tutorial: reshape a subspan and reorder its axes without copying values.
    def test_reshape_and_permute_share_storage(self):
        tensor = hv.Tensor.from_values(hv.ScalarType.Int32, [13], list(range(13)), CAST)
        matrix = tensor[1:].reshape([2, 2, 3])
        view = matrix[:, ::-1, :].permute(hv.Permutation([2, 0, 1]))
        expected = np.arange(1, 13).reshape(2, 2, 3)[:, ::-1, :].transpose(2, 0, 1)
        np.testing.assert_array_equal(hv.decode_to_numpy(view), expected)
        view[1, 0, 0].copy_logical_elements_from(tensor[12])
        self.assertEqual(tensor[5].item(), 12)

        with self.assertRaisesRegex(RuntimeError, "contiguous"):
            view.reshape([12])
        with self.assertRaisesRegex(RuntimeError, "element count"):
            matrix.reshape([13])
        with self.assertRaisesRegex(RuntimeError, "rank"):
            matrix.permute(hv.Permutation([1, 0]))
        with self.assertRaises(TypeError):
            matrix.permute([2, 0, 1])
        self.assertEqual(tensor[:0].reshape([2, 0]).shape, [2, 0])
        self.assertEqual(tensor[0].permute(hv.Permutation([])).shape, [])

    def test_expand_dims_normalizes_negative_axes(self):
        for shape in ((), (3,), (2, 3), (0, 3)):
            values = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
            tensor = hv.copy_from_numpy(values, layout="preserve")
            destination_rank = len(shape) + 1
            for axis in range(-destination_rank, destination_rank):
                with self.subTest(shape=shape, axis=axis):
                    np.testing.assert_array_equal(
                        hv.decode_to_numpy(tensor.expand_dims(axis)),
                        np.expand_dims(values, axis),
                    )
            for axis in (-destination_rank - 1, destination_rank):
                with self.assertRaisesRegex(Exception, "expansion axis"):
                    tensor.expand_dims(axis)
