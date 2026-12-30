# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from _hostnumerics_test_support import *  # noqa: F403


class TensorOperationsTests(unittest.TestCase):  # noqa: F405
    def test_tensor_clone_is_independent(self):
        tensor = hv.copy_from_numpy(np.arange(6, dtype=np.float32), layout="compact")
        cloned = tensor.clone()
        recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.constant(hv.ConstantGenerationParameters(value=-17.0)),
            seed=0,
        )
        hv.generate_at(cloned, 5, recipe, hv.Permutation.identity(1))
        np.testing.assert_array_equal(
            hv.decode_to_numpy(tensor), np.arange(6, dtype=np.float32)
        )
        self.assertEqual(hv.decode_to_numpy(cloned)[5], -17.0)

    def test_slice_views_share_writes_and_retain_storage(self):
        values = np.arange(120, dtype=np.float32).reshape(2, 5, 3, 4)
        tensor = hv.copy_from_numpy(values, layout="compact")
        view = tensor[:, ::2, -1, :]
        recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.constant(hv.ConstantGenerationParameters(value=-17.0)),
            seed=0,
        )
        hv.generate_at(view, 5, recipe, hv.Permutation.identity(len(view.shape)))
        values[0, 2, 2, 1] = -17.0
        np.testing.assert_array_equal(hv.decode_to_numpy(tensor), values)

        hv.generate_at(tensor, 119, recipe, hv.Permutation.identity(len(tensor.shape)))
        values[1, 4, 2, 3] = -17.0
        np.testing.assert_array_equal(hv.decode_to_numpy(view), values[:, ::2, -1, :])
        del tensor
        gc.collect()
        np.testing.assert_array_equal(hv.decode_to_numpy(view), values[:, ::2, -1, :])
        hv.generate_at(view, 0, recipe, hv.Permutation.identity(len(view.shape)))
        self.assertEqual(view[0, 0, 0].item(), -17.0)

    def test_packed_slice_views_preserve_neighboring_bits(self):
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
                expected = hv.decode_to_numpy(tensor)
                original_storage = tensor.storage
                view = tensor[:, ::2, -1, :]
                self.assertEqual(view.offset, 5)
                np.testing.assert_array_equal(
                    hv.decode_to_numpy(view), expected[:, ::2, -1, :]
                )
                recipe = hv.GenerationRecipe.real_only(
                    hv.GenerationRecipe.constant(
                        hv.ConstantGenerationParameters(value=2.0)
                    ),
                    seed=0,
                )
                hv.generate_at(
                    view, 0, recipe, hv.Permutation.identity(len(view.shape))
                )
                expected[0, 0, 1, 0] = 2
                np.testing.assert_array_equal(hv.decode_to_numpy(tensor), expected)
                bits = hv.scalar_type_info(scalar_type).storage_bits
                changed_bits = range(5 * bits, 6 * bits)
                updated_storage = tensor.storage
                for bit in range(len(original_storage) * 8):
                    if bit not in changed_bits:
                        self.assertEqual(
                            (original_storage[bit // 8] >> (bit % 8)) & 1,
                            (updated_storage[bit // 8] >> (bit % 8)) & 1,
                        )

    def test_iterated_row_shares_storage_for_writes(self):
        values = np.arange(24, dtype=np.float32).reshape(4, 6)[::-2, ::-2]
        tensor = hv.copy_from_numpy(values, layout="preserve")
        first = next(iter(tensor))
        recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.constant(hv.ConstantGenerationParameters(value=-17.0)),
            seed=0,
        )
        hv.generate_at(first, 0, recipe, hv.Permutation.identity(len(first.shape)))
        self.assertEqual(tensor[0, 0].item(), -17.0)

    def test_new_axes_share_storage_for_writes(self):
        values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        tensor = hv.copy_from_numpy(values, layout="preserve")
        recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.constant(hv.ConstantGenerationParameters(value=-17.0)),
            seed=0,
        )
        expanded = tensor[None, ..., None]
        hv.generate_at(
            expanded, 23, recipe, hv.Permutation.identity(len(expanded.shape))
        )
        self.assertEqual(tensor[-1, -1, -1].item(), -17.0)

    def test_arithmetic_on_a_sliced_tensor(self):
        values = np.arange(120, dtype=np.float32).reshape(2, 5, 3, 4)
        tensor = hv.copy_from_numpy(values, layout="compact")
        view = tensor[:, ::2, -1, :]
        np.testing.assert_array_equal(
            hv.decode_to_numpy(view * 2.0 + 1.0), values[:, ::2, -1, :] * 2.0 + 1.0
        )

    def test_number_operands_round_once_in_each_arithmetic_overload(self):
        # Rounding either value through FP32 loses the bit just above the tie.
        for dtype, value, rounded in (
            (hv.ScalarType.Float16, 1 + 2**-11 + 2**-30, 1 + 2**-10),
            (hv.ScalarType.BFloat16, 1 + 2**-8 + 2**-30, 1 + 2**-7),
        ):
            for op, into, initial, expected in (
                (hv.add, hv.add_into, 0, rounded),
                (hv.subtract, hv.subtract_into, 0, -rounded),
                (hv.multiply, hv.multiply_into, 1, rounded),
            ):
                with self.subTest(dtype=dtype, op=op.__name__):
                    x = hv.Tensor.from_values(dtype, [], [initial], CAST)
                    self.assertEqual(op(x, value, None, None).item(), expected)
                    for scalar in (np.float64(value), np.asarray(value)):
                        self.assertEqual(op(x, scalar, None, dtype).item(), expected)
                    out = hv.Tensor(hv.ScalarType.Float32, hv.Shape([]))
                    into(x, value, out, dtype)
                    self.assertEqual(out.item(), expected)

    def test_compute_rounding_precedes_the_output_conversion(self):
        fp32 = hv.ScalarType.Float32
        for compute, half_step, nan_code in (
            (hv.ScalarType.Float16, 2**-11, 0x7E00),
            (hv.ScalarType.BFloat16, 2**-8, 0x7FC0),
        ):
            with self.subTest(compute=compute):
                x = hv.Tensor.from_values(compute, [], [1], CAST)
                y = hv.Tensor.from_values(compute, [], [half_step], CAST)
                self.assertEqual(hv.add(x, y, fp32, fp32).item(), 1 + half_step)
                self.assertEqual(hv.add(x, y, fp32, compute).item(), 1)

                # Decoding the rounded intermediate canonicalizes the sign of a NaN.
                inf = hv.Tensor.from_values(compute, [], [np.inf], CAST)
                nan = hv.multiply(inf, 0.0, compute, compute)
                self.assertEqual(
                    np.frombuffer(nan.storage, dtype=np.uint16)[0], nan_code
                )

        # Matching FP16 storage still requires the explicitly requested BF16 rounding.
        x = hv.Tensor.from_values(hv.ScalarType.Float16, [], [1], CAST)
        y = hv.Tensor.from_values(x.type, [], [2**-8], CAST)
        self.assertEqual((x + y).item(), 1 + 2**-8)
        hv.add_into(x, y, x, hv.ScalarType.BFloat16)
        self.assertEqual(x.item(), 1)

    def test_tensor_arithmetic_matches_numpy(self):
        x_values = np.asarray(
            [[[1.0, -2.0], [3.0, 4.0]], [[-1.0, 2.0], [5.0, -6.0]]],
            dtype=np.float16,
        )
        y_source = np.asarray(
            [[[0.25, 1.1], [-3.5, 2.25]], [[4.0, -0.5], [1.75, 3.0]]],
            dtype=np.float32,
        )
        x = hv.copy_from_numpy(x_values, layout="compact")
        y = hv.copy_from_numpy_converted(y_source, hv.ScalarType.BFloat16, CAST)
        result = hv.add(
            hv.multiply(
                x,
                0.5,
                output_type=hv.ScalarType.Float32,
                compute_type=hv.ScalarType.Float32,
            ),
            hv.multiply(
                y,
                -1.25,
                output_type=hv.ScalarType.Float32,
                compute_type=hv.ScalarType.Float32,
            ),
            output_type=hv.ScalarType.Float32,
            compute_type=hv.ScalarType.Float32,
        )

        y_values = quantize_bfloat16(y_source)
        expected = np.empty(x_values.shape, dtype=np.float32)
        for index in np.ndindex(x_values.shape):
            value = np.float32(0.0)
            value = np.float32(value + np.float32(0.5) * np.float32(x_values[index]))
            value = np.float32(value + np.float32(-1.25) * y_values[index])
            expected[index] = value
        np.testing.assert_array_equal(hv.decode_to_numpy(result), expected)

        y_only = hv.multiply(y, 3.0, output_type=None, compute_type=None)
        self.assertEqual(y_only.type, hv.ScalarType.BFloat16)
        np.testing.assert_array_equal(
            hv.decode_to_numpy(y_only),
            quantize_bfloat16(np.float32(3.0) * y_values),
        )

        scalar_coefficient = hv.copy_from_numpy(
            np.asarray(2.0, dtype=np.float32), layout="compact"
        )
        tensor_scaled = hv.multiply(
            x,
            scalar_coefficient,
            output_type=hv.ScalarType.Float32,
            compute_type=hv.ScalarType.Float32,
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(tensor_scaled), np.float32(2.0) * x_values
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(hv.multiply(x, x, output_type=None, compute_type=None)),
            x_values * x_values,
        )

        float_values = hv.copy_from_numpy(
            np.asarray([1.0, 2.0], dtype=np.float32), layout="compact"
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(2.0 * float_values + 1.0),
            np.asarray([3.0, 5.0], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(1.0 + float_values),
            np.asarray([2.0, 3.0], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(
                hv.subtract(
                    float_values, np.float32(0.5), output_type=None, compute_type=None
                ),
            ),
            np.asarray([0.5, 1.5], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(10.0 - float_values * 2.0 - 1.0),
            np.asarray([7.0, 5.0], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(-float_values),
            np.asarray([-1.0, -2.0], dtype=np.float32),
        )

        # The low bits must survive Python scalar conversion before the
        # operation's documented Int32 modulo conversion is applied.
        large_integer = 2**53 + 1
        integer_value = hv.copy_from_numpy(
            np.asarray(0, dtype=np.int32), layout="compact"
        )
        self.assertEqual((integer_value + large_integer).item(), 1)
        self.assertEqual(
            hv.add(integer_value, np.uint64(2**64 - 1), None, None).item(), -1
        )
        integer_values = hv.copy_from_numpy(
            np.asarray([1, 2], dtype=np.int32), layout="compact"
        )
        integer_plus_fraction = integer_values + np.float64(1.75)
        self.assertEqual(integer_plus_fraction.type, hv.ScalarType.Int32)
        np.testing.assert_array_equal(
            hv.decode_to_numpy(integer_plus_fraction),
            np.asarray([2, 3], dtype=np.int32),
        )

        with self.assertRaises(RuntimeError):
            hv.add(x, y, output_type=None, compute_type=None)

        packed = hv.copy_from_numpy_converted(
            np.asarray([0.5, 1.0, -1.5, 3.0], dtype=np.float32),
            hv.ScalarType.Float4E2M1,
            CAST,
        )
        packed_product = hv.multiply(
            packed,
            2.0,
            output_type=hv.ScalarType.Float32,
            compute_type=hv.ScalarType.Float32,
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(packed_product),
            np.asarray([1.0, 2.0, -3.0, 6.0], dtype=np.float32),
        )

        padded_x = hv.Tensor.from_storage(
            hv.ScalarType.Float32,
            hv.Layout(hv.Shape([2, 2]), [3, 1], 0),
            np.asarray([1.0, 2.0, -99.0, 3.0, 4.0], dtype=np.float32).tobytes(),
        )
        contiguous = hv.multiply(padded_x, 1.0, output_type=None, compute_type=None)
        self.assertEqual(contiguous.strides, [2, 1])
        self.assertEqual(contiguous.offset, 0)
        np.testing.assert_array_equal(
            hv.decode_to_numpy(contiguous),
            np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        )

        column = np.asarray([[1.0], [2.0]], dtype=np.float32)
        row = np.asarray([[10.0, 20.0, 30.0]], dtype=np.float32)
        broadcast = hv.add(
            hv.multiply(
                hv.copy_from_numpy(column, layout="compact"),
                2.0,
                output_type=None,
                compute_type=None,
            ),
            hv.multiply(
                hv.copy_from_numpy(row, layout="compact"),
                -1.0,
                output_type=None,
                compute_type=None,
            ),
            output_type=None,
            compute_type=None,
        )
        np.testing.assert_array_equal(hv.decode_to_numpy(broadcast), 2.0 * column - row)

        empty = hv.add(
            hv.copy_from_numpy(np.empty((0, 3), dtype=np.float32), layout="compact"),
            hv.copy_from_numpy(row, layout="compact"),
            output_type=None,
            compute_type=None,
        )
        self.assertEqual(empty.shape, [0, 3])

        activation_values = np.asarray([-2.0, -0.5, 0.0, 2.0], dtype=np.float32)
        activation_input = hv.copy_from_numpy(activation_values, layout="compact")
        np.testing.assert_array_equal(
            hv.decode_to_numpy(hv.relu(activation_input)),
            np.maximum(activation_values, 0.0),
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(hv.clip(activation_input, -1.0, 1.0)),
            np.clip(activation_values, -1.0, 1.0),
        )

    def test_named_activations_match_numpy(self):
        values = np.asarray([-2.0, -0.5, 0.0, 2.0], dtype=np.float64)
        input_tensor = hv.copy_from_numpy(values, layout="compact")
        sigmoid = 1.0 / (1.0 + np.exp(-values))
        cases = (
            ("absolute", {}, np.abs(values)),
            ("relu", {}, np.maximum(values, 0.0)),
            (
                "gelu",
                {},
                0.5
                * values
                * (
                    1.0
                    + np.tanh(np.sqrt(2.0 / np.pi) * (values + 0.044715 * values**3))
                ),
            ),
            ("sigmoid", {}, sigmoid),
            (
                "tanh",
                {"input_scale": 0.75, "output_scale": 1.25},
                np.tanh(values * 0.75) * 1.25,
            ),
            ("silu", {}, values * sigmoid),
            ("swish", {"beta": 1.5}, values / (1.0 + np.exp(-1.5 * values))),
            ("clip", {"minimum": -1.0, "maximum": 1.0}, np.clip(values, -1.0, 1.0)),
        )
        for name, parameters, expected in cases:
            with self.subTest(operation=name):
                self.assertNotIn(name, vars(hv.Tensor))
                output = getattr(hv, name)(input_tensor, **parameters)
                self.assertEqual(output.type, hv.ScalarType.Float64)
                np.testing.assert_allclose(
                    hv.decode_to_numpy(output), expected, rtol=1e-14, atol=1e-14
                )

    def test_native_operation_direct_bindings(self):
        values = np.arange(6, dtype=np.float32).reshape(2, 3)
        input_tensor = hv.copy_from_numpy(values, layout="compact")
        reduction = hv.reference_reduce(
            input_tensor,
            [1],
            hv.ReductionOperation.Sum,
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(reduction),
            np.sum(values, axis=1, dtype=np.float32),
        )

        reduction_output = hv.Tensor(hv.ScalarType.Float32, hv.Shape([2]))
        hv.reference_reduce_into(
            input_tensor,
            reduction_output,
            [1],
            hv.ReductionOperation.Sum,
            hv.ScalarType.Float32,
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(reduction_output),
            np.sum(values, axis=1, dtype=np.float32),
        )

        mu = hv.mean(input_tensor, axis=1, keepdims=True)
        self.assertEqual(mu.shape, [2, 1])
        np.testing.assert_array_equal(
            hv.decode_to_numpy(input_tensor - mu),
            values - values.mean(axis=1, keepdims=True),
        )

        pattern = hv.StructuredSparsityPattern(
            axis=0,
            group_size=4,
            retained_elements=2,
            selection=hv.FixedStructuredSparsitySelection([0, 1]),
        )
        sparse = hv.apply_structured_sparsity(
            hv.copy_from_numpy(np.arange(1, 9, dtype=np.float32), layout="compact"),
            pattern,
            hv.Permutation.identity(1),
            emit_two_of_four_metadata=False,
        )
        self.assertIsNotNone(sparse.retained_indices)
        self.assertIsNone(sparse.two_of_four_metadata)
