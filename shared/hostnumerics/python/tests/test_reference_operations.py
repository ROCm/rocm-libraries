# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import numpy as np

import hostnumerics as hv
from _hostnumerics_test_support import CAST


def _epilogue_from_numpy(values, output_type, compute_type, **options):
    return hv.reference_epilogue(
        hv.copy_from_numpy(values, layout="compact"),
        output_type,
        compute_type,
        **options,
    )


class ReferenceEpilogueTests(unittest.TestCase):
    def setUp(self):
        self.f32 = hv.ScalarType.Float32
        self.input = hv.Tensor.from_values(self.f32, [2, 3], [1, 2, 3, 4, 5, 6], CAST)

    def test_tutorial_scaled_addend(self):
        """Combine row and column scales, then add an FP16 matrix in FP32."""
        rows = hv.Tensor.from_values(self.f32, [2, 1], [2, 4], CAST)
        columns = hv.Tensor.from_values(self.f32, [3], [1, 0.5, 0.25], CAST)
        addend = hv.Tensor.from_values(hv.ScalarType.Float16, [2, 3], [-1] * 6, CAST)
        # Rounding the coefficient or scaled addend to FP16 would lose delta.
        delta = 2**-12
        options = dict(
            input_scale_factors=[rows, columns],
            input_scale=0.5,
            addend=addend,
            addend_scale=hv.Tensor.from_values(self.f32, [], [1 + delta], CAST),
        )
        result = hv.reference_epilogue(
            self.input,
            self.f32,
            self.f32,
            **options,
        )
        expected = np.array([[0, 0, -0.25], [7, 4, 2]]) - delta
        np.testing.assert_array_equal(hv.decode_to_numpy(result.output), expected)

        # The primary output can reuse the input storage.
        hv.reference_epilogue_into(self.input, self.input, self.f32, **options)
        np.testing.assert_array_equal(hv.decode_to_numpy(self.input), expected)

    def test_tutorial_round_and_saturate_packed_output(self):
        """Round ties to even and clamp each Int4 value after activation."""
        conversion = hv.ScalarConversionOptions(
            hv.IntegerRounding.NearestEven, hv.IntegerOverflow.Saturate
        )
        result = _epilogue_from_numpy(
            np.array([[-9, 2.5, 7.5]], dtype=np.float32),
            hv.ScalarType.Int4,
            self.f32,
            output_conversion=conversion,
            auxiliary_output_type=hv.ScalarType.UInt4,
            auxiliary_output_conversion=CAST,
        )
        self.assertEqual(result.output.values, [-8, 2, 7])
        self.assertEqual(result.auxiliary_output.values, [7, 2, 7])

    def test_tutorial_broadcast_activation_factor(self):
        """Apply a function or its derivative to one row of factors."""
        relu = hv.Activation.relu()
        row = hv.Tensor.from_values(self.f32, [3], [-1, 0, 2], CAST)
        values = hv.decode_to_numpy(self.input)
        for function, factors in ((relu, [0, 0, 2]), (relu.derivative(), [0, 0, 1])):
            result = _epilogue_from_numpy(
                values,
                self.f32,
                self.f32,
                activation=hv.ActivationFactor(function, row),
                auxiliary_output_type=self.f32,
                auxiliary_scale=5,
                output_scale=3,
                include_raw_output=True,
                include_amax=True,
            )
            product = values * factors
            np.testing.assert_array_equal(
                hv.decode_to_numpy(result.auxiliary_output), 5 * values
            )
            self.assertEqual(result.amax.values, [np.max(np.abs(product))])
            for tensor in (result.raw_output, result.output):
                np.testing.assert_array_equal(hv.decode_to_numpy(tensor), 3 * product)

    def test_tutorial_affine_transform_after_raw_capture(self):
        """Use row multipliers and column offsets without expanding either tensor."""
        values = np.array([[1, 2], [3, 4]], dtype=np.float32)
        scale = hv.Tensor.from_values(self.f32, [2, 1], [2, 3], CAST)
        offset = hv.Tensor.from_values(self.f32, [2], [0, -1], CAST)
        result = _epilogue_from_numpy(
            values,
            self.f32,
            self.f32,
            output_transform=hv.AffineTransform(scale, offset),
            include_raw_output=True,
            include_amax=True,
        )
        np.testing.assert_array_equal(hv.decode_to_numpy(result.raw_output), values)
        np.testing.assert_array_equal(
            hv.decode_to_numpy(result.output), [[2, 3], [9, 11]]
        )
        self.assertEqual(result.amax.values, [4])

    def test_affine_product_rounds_before_offset(self):
        # (1 + 2^-10)^2 rounds to 1 + 2^-9 in FP16. Fusing leaves 2^-20.
        scale = hv.Tensor.from_values(self.f32, [], [1 + 2**-10], CAST)
        offset = hv.Tensor.from_values(self.f32, [], [-1 - 2**-9], CAST)
        result = _epilogue_from_numpy(
            np.array([[1 + 2**-10]], dtype=np.float16),
            self.f32,
            hv.ScalarType.Float16,
            output_transform=hv.AffineTransform(scale, offset),
        )
        self.assertEqual(result.output.values, [0])

    def test_broadcast_inputs_cannot_alias_output(self):
        output = hv.Tensor.from_values(self.f32, [2, 3], [-1] * 6, CAST)
        for option in (
            dict(activation=hv.ActivationFactor(hv.Activation.relu(), output[0])),
            dict(output_transform=hv.AffineTransform(output[0], self.input)),
            dict(output_transform=hv.AffineTransform(self.input, output[0])),
        ):
            with self.subTest(option=option), self.assertRaisesRegex(
                RuntimeError, "overlaps"
            ):
                hv.reference_epilogue_into(
                    self.input,
                    output,
                    self.f32,
                    **option,
                )
            self.assertEqual(output.values, [-1] * 6)

    def test_checked_integer_conversion_rejects_overflow(self):
        conversion = hv.ScalarConversionOptions(
            hv.IntegerRounding.NearestEven, hv.IntegerOverflow.Identity
        )
        with self.assertRaisesRegex(RuntimeError, "fit the destination"):
            _epilogue_from_numpy(
                np.array([[255.5]], dtype=np.float32),
                hv.ScalarType.UInt8,
                self.f32,
                output_conversion=conversion,
            )

    def test_real_computation_rejects_complex_operands_before_writing(self):
        z = hv.Tensor.from_values(
            hv.ScalarType.ComplexFloat32, [2, 3], [1 + 2j] * 6, CAST
        )
        out = hv.Tensor.from_values(self.f32, [2, 3], [-9] * 6, CAST)
        for option in (
            dict(addend=z),
            dict(bias=z[0]),
            dict(input_scale_factors=[z]),
            dict(activation=hv.ActivationFactor(hv.Activation.relu(), z)),
            dict(output_transform=hv.AffineTransform(z, self.input)),
            dict(output_transform=hv.AffineTransform(self.input, z)),
            dict(amax=z[:1, :1]),
        ):
            with self.subTest(option=option), self.assertRaisesRegex(
                RuntimeError, "complex"
            ):
                hv.reference_epilogue_into(
                    self.input,
                    out,
                    self.f32,
                    **option,
                )
            self.assertEqual(out.values, [-9] * 6)

    def test_complex_computation_promotes_real_operands_and_preserves_both_components(
        self,
    ):
        complex_type = hv.ScalarType.ComplexFloat32
        bias = hv.Tensor.from_values(complex_type, [3], [1j, -2j, 3j], CAST)
        out = hv.Tensor(complex_type, hv.Shape([2, 3]))
        hv.reference_epilogue_into(
            self.input,
            out,
            complex_type,
            input_scale_factors=[self.input[0]],
            bias=bias,
        )
        values = hv.decode_to_numpy(self.input)
        expected = values * values[0] + np.array([1j, -2j, 3j])
        np.testing.assert_array_equal(hv.decode_to_numpy(out), expected)
        for capture in ("raw_output", "auxiliary_output"):
            with self.subTest(capture=capture), self.assertRaisesRegex(
                RuntimeError, "complex"
            ):
                hv.reference_epilogue_into(
                    out,
                    out,
                    complex_type,
                    output_scale=2,
                    **{capture: self.input},
                )
            np.testing.assert_array_equal(hv.decode_to_numpy(out), expected)
            np.testing.assert_array_equal(hv.decode_to_numpy(self.input), values)

    def test_integer_computation_checks_only_selected_floating_values(self):
        integer = hv.ScalarType.Int32
        for invalid in (np.nan, np.inf, -np.inf):
            with self.subTest(invalid=invalid):
                values = np.array([[invalid, -3.75, 2**32 + 1]], dtype=np.float64)
                valid = _epilogue_from_numpy(
                    values,
                    integer,
                    integer,
                    indices={1, 2},
                    index_order=hv.Permutation.identity(2),
                )
                self.assertEqual(valid.output.values, [0, -3, 1])
                with self.assertRaisesRegex(RuntimeError, "NaN|infinity"):
                    _epilogue_from_numpy(
                        values,
                        integer,
                        integer,
                        indices={0},
                        index_order=hv.Permutation.identity(2),
                    )
                with self.assertRaisesRegex(RuntimeError, "NaN|infinity"):
                    hv.reference_sum(
                        hv.copy_from_numpy(values, layout="compact"),
                        integer,
                        integer,
                        [1],
                    )

    def test_integer_amax_rejects_nonfinite_initial_value_before_writing(self):
        output = hv.Tensor(hv.ScalarType.Int32, hv.Shape([2, 3]))
        amax = hv.Tensor.from_values(self.f32, [2], [0, np.nan], CAST)
        with self.assertRaisesRegex(RuntimeError, "NaN"):
            hv.reference_epilogue_into(
                self.input,
                output,
                output.type,
                amax=amax[1:],
                accumulate_amax=True,
            )
        self.assertEqual(output.values, [0] * 6)

    def test_output_and_auxiliary_infinity_conversion_are_independent(self):
        values = np.array([[np.inf, -np.inf, 1.5, 1000]], dtype=np.float32)
        fp8 = hv.ScalarType.Float8E4M3
        convert = hv.ScalarConversionOptions(
            hv.IntegerRounding.TowardZero,
            hv.IntegerOverflow.ModuloWrap,
            floating_overflow=hv.FloatingOverflow.InfinityToNaN,
        )
        default = None
        for primary, auxiliary in ((convert, default), (default, convert)):
            with self.subTest(primary=primary):
                result = _epilogue_from_numpy(
                    values,
                    fp8,
                    self.f32,
                    output_conversion=primary,
                    auxiliary_output_type=fp8,
                    auxiliary_output_conversion=auxiliary,
                )
                for tensor, policy in (
                    (result.output, primary),
                    (result.auxiliary_output, auxiliary),
                ):
                    limit = np.nan if policy == convert else 448.0
                    np.testing.assert_array_equal(
                        hv.decode_to_numpy(tensor), [[limit, -limit, 1.5, 448.0]]
                    )
        with self.assertRaisesRegex(RuntimeError, "Infinity-to-NaN"):
            _epilogue_from_numpy(values, self.f32, self.f32, output_conversion=convert)

    def test_index_order_and_selection_apply_to_owned_and_supplied_outputs(self):
        for order, selected in (
            (hv.Permutation.identity(2), [1, 4]),
            (hv.Permutation([1, 0]), [2, 3]),
        ):
            for indices in (hv.IndexRange(1, 6, 3), {1, 4}):
                with self.subTest(order=order, indices=indices):
                    options = dict(indices=indices, index_order=order)
                    result = hv.reference_epilogue(
                        self.input,
                        self.f32,
                        self.f32,
                        include_raw_output=True,
                        include_amax=True,
                        **options,
                    )
                    expected = np.zeros(6)
                    expected[selected] = np.array(self.input.values)[selected]
                    np.testing.assert_array_equal(result.output.values, expected)
                    np.testing.assert_array_equal(result.raw_output.values, expected)
                    self.assertEqual(result.amax.values, [max(expected)])

                    output = hv.Tensor.from_values(self.f32, [2, 3], [-1] * 6, CAST)
                    amax = hv.Tensor.from_values(self.f32, [1], [4.5], CAST)
                    hv.reference_epilogue_into(
                        self.input,
                        output,
                        self.f32,
                        amax=amax,
                        accumulate_amax=True,
                        **options,
                    )
                    expected[expected == 0] = -1
                    np.testing.assert_array_equal(output.values, expected)
                    self.assertEqual(amax.values, [max(4.5, max(expected))])

    def test_full_and_empty_selections_are_distinct(self):
        order = hv.Permutation.identity(2)
        output = hv.Tensor.from_values(self.f32, [2, 3], [-9] * 6, CAST)
        for selection in (dict(indices=[]), dict(index_order=order)):
            with self.assertRaisesRegex(TypeError, "supplied together"):
                hv.reference_epilogue(self.input, self.f32, self.f32, **selection)
            with self.assertRaisesRegex(TypeError, "supplied together"):
                hv.reference_epilogue_into(self.input, output, self.f32, **selection)
        hv.reference_epilogue_into(
            self.input, output, self.f32, indices=[], index_order=order
        )
        self.assertEqual(output.values, [-9] * 6)
        hv.reference_epilogue_into(self.input, output, self.f32)
        self.assertEqual(output.values, self.input.values)
        result = hv.reference_epilogue(self.input, self.f32, self.f32)
        self.assertEqual(result.output.values, self.input.values)
        self.assertIsNone(result.raw_output)
        self.assertIsNone(result.auxiliary_output)
        self.assertIsNone(result.amax)

    def test_indices_are_consumed_once(self):
        def run(indices):
            hv.reference_epilogue_into(
                self.input,
                output,
                self.f32,
                indices=indices,
                index_order=hv.Permutation.identity(2),
            )

        output = hv.Tensor(self.f32, hv.Shape([2, 3]))
        run(iter(np.array([1, 4])))
        self.assertEqual(output.values, [0, 2, 0, 0, 5, 0])
        with self.assertRaisesRegex(TypeError, "nonnegative integers"):
            run(iter([1, -1, 3]))
        self.assertEqual(output.values, [0, 2, 0, 0, 5, 0])

    def test_invalid_selection_and_scales(self):
        order = hv.Permutation.identity(2)
        for overrides, message in (
            (dict(indices=set(), index_order=hv.Permutation([])), "order rank"),
            # The only selected index is valid, but the range itself is not.
            (dict(indices=hv.IndexRange(0, 7, 8), index_order=order), "range stop"),
            (dict(indices={6}, index_order=order), "Explicit index"),
            (dict(input_scale=self.input), "rank-zero"),
            (dict(addend=self.input[:, :1]), "addend shape"),
            (dict(input_scale_factors=[self.input[:, :2]]), "broadcast-compatible"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(
                RuntimeError, message
            ):
                hv.reference_epilogue(
                    self.input,
                    self.f32,
                    self.f32,
                    **overrides,
                )


class ReferenceOperationsTests(unittest.TestCase):
    def test_reference_epilogue_matches_numpy(self):
        values = np.asarray([[-2.0, 1.0], [3.0, -4.0]], dtype=np.float32)
        bias = np.asarray([1.0, 2.0], dtype=np.float32)
        result = _epilogue_from_numpy(
            values,
            hv.ScalarType.Float16,
            hv.ScalarType.Float32,
            bias=hv.copy_from_numpy(bias[:, None], layout="compact"),
            activation=hv.Activation.relu(),
            auxiliary_output_type=hv.ScalarType.BFloat16,
            output_scale=2.0,
            auxiliary_scale=3.0,
            include_raw_output=True,
            include_amax=True,
        )
        pre_activation = values + bias[:, None]
        activated = np.maximum(pre_activation, 0.0)
        np.testing.assert_array_equal(
            hv.decode_to_numpy(result.output, np.float32), activated * 2.0
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(result.raw_output), activated * 2.0
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(result.auxiliary_output), pre_activation * 3.0
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(result.amax), np.asarray([5.0], dtype=np.float32)
        )

        gate = np.asarray([[0.5, 2.0], [-1.0, 0.25]], dtype=np.float32)
        coefficients = hv.copy_from_numpy(gate, layout="compact")
        gated = _epilogue_from_numpy(
            values,
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            output_transform=hv.AffineTransform(coefficients, coefficients),
            output_scale=2.0,
            include_raw_output=True,
        )
        raw = values * 2.0
        np.testing.assert_array_equal(hv.decode_to_numpy(gated.raw_output), raw)
        np.testing.assert_array_equal(
            hv.decode_to_numpy(gated.output), gate * raw + gate
        )

        # Sharing storage alone does not make the coefficients interchangeable.
        reversed_offset = _epilogue_from_numpy(
            values,
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            output_transform=hv.AffineTransform(coefficients, coefficients[:, ::-1]),
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(reversed_offset.output), gate * values + gate[:, ::-1]
        )

        selected = _epilogue_from_numpy(
            values,
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            activation=hv.Activation.relu(),
            include_raw_output=True,
            indices={1, 2},
            index_order=hv.Permutation.identity(2),
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(selected.output),
            np.asarray([[0.0, 1.0], [3.0, 0.0]], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(selected.raw_output),
            np.asarray([[0.0, 1.0], [3.0, 0.0]], dtype=np.float32),
        )
        int8_values = np.asarray([[-200.0, -128.5], [126.5, 300.0]], dtype=np.float32)
        saturated = _epilogue_from_numpy(
            int8_values,
            hv.ScalarType.Int8,
            hv.ScalarType.Float32,
            output_conversion=hv.ScalarConversionOptions(
                hv.IntegerRounding.NearestEven, hv.IntegerOverflow.Saturate
            ),
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(saturated.output),
            np.clip(np.rint(int8_values), -128, 127).astype(np.int8),
        )

    def test_reference_gradient_epilogue_matches_numpy(self):
        gradient = np.asarray([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
        activation_input = np.asarray([[-1.0, 1.0], [2.0, -2.0]], dtype=np.float32)
        result = _epilogue_from_numpy(
            gradient,
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            activation=hv.ActivationFactor(
                hv.Activation.relu().derivative(),
                hv.copy_from_numpy(activation_input, layout="compact"),
            ),
        )
        expected = gradient * (activation_input > 0)
        np.testing.assert_array_equal(hv.decode_to_numpy(result.output), expected)

        gelu = _epilogue_from_numpy(
            gradient,
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            activation=hv.ActivationFactor(
                hv.Activation.gelu().derivative(),
                hv.copy_from_numpy(activation_input, layout="compact"),
            ),
        )
        coefficient0 = np.float32(0.7978845608028654)
        coefficient1 = np.float32(0.044715)
        activation_argument = (
            coefficient0
            * activation_input
            * (1.0 + coefficient1 * activation_input * activation_input)
        )
        gelu_derivative = 0.5 * (1.0 + np.tanh(activation_argument))
        gelu_derivative += (
            0.5
            * activation_input
            * (1.0 - np.tanh(activation_argument) ** 2)
            * coefficient0
            * (1.0 + 3.0 * coefficient1 * activation_input * activation_input)
        )
        np.testing.assert_allclose(
            hv.decode_to_numpy(gelu.output),
            gradient * gelu_derivative,
            rtol=5e-6,
            atol=2e-5,
        )

    def test_tutorial_reuse_activation(self):
        """Use the same slope for a vector and the activation stage of a matrix computation."""
        activation = hv.Activation.leaky_relu(negative_slope=0.25)
        vector = hv.Tensor.from_values(hv.ScalarType.Float32, [3], [-4, 0, 2], CAST)
        self.assertEqual(hv.activate(vector, activation).values, [-1.0, 0.0, 2.0])
        matrix = vector.expand_dims(0)
        result = hv.reference_epilogue(
            matrix,
            vector.type,
            vector.type,
            activation=activation,
            output_scale=2.0,
        )
        self.assertEqual(result.output.values, [-2.0, 0.0, 4.0])

    def test_int32_activation_parameters_are_checked_before_writing(self):
        integer = hv.ScalarType.Int32
        matrix = hv.Tensor.from_values(integer, [1, 2], [-3, 2], CAST)
        output = hv.Tensor.from_values(integer, [1, 2], [7, 8], CAST)
        for activation in (hv.Activation.gelu(), hv.Activation.leaky_relu(0.25)):
            with self.subTest(activation=activation):
                with self.assertRaises(RuntimeError):
                    hv.activate(matrix, activation)
                with self.assertRaises(RuntimeError):
                    hv.reference_epilogue_into(
                        matrix,
                        output,
                        integer,
                        activation=activation,
                    )
                self.assertEqual(output.values, [7, 8])

    def test_absolute_clears_the_sign_bit(self):
        for dtype, bits in ((np.float32, np.uint32), (np.float64, np.uint64)):
            with self.subTest(dtype=dtype):
                values = np.array(
                    [[-0.0, 0.0, -np.nan, np.nan, -np.inf, np.inf]], dtype=dtype
                )
                tensor = hv.copy_from_numpy(values, layout="compact")
                expected = np.abs(values).view(bits)
                epilogue = _epilogue_from_numpy(
                    values,
                    tensor.type,
                    tensor.type,
                    activation=hv.Activation.absolute(),
                )
                for result in (hv.absolute(tensor), epilogue.output):
                    np.testing.assert_array_equal(
                        hv.decode_to_numpy(result).view(bits), expected
                    )

    def test_configured_activation_family_matches_numpy(self):
        values = np.asarray([[-2.0, -0.5, 0.0], [0.5, 1.0, 2.0]], dtype=np.float32)
        parameter0 = np.float32(0.5)
        parameter1 = np.float32(1.5)

        def gelu(array):
            coefficient0 = np.float32(0.7978845608028654)
            coefficient1 = np.float32(0.044715)
            return (
                np.float32(0.5)
                * array
                * (
                    np.float32(1.0)
                    + np.tanh(
                        coefficient0
                        * array
                        * (np.float32(1.0) + coefficient1 * array * array)
                    )
                )
            )

        def gelu_derivative(array):
            coefficient0 = np.float32(0.0535161)
            coefficient1 = np.float32(0.398942)
            coefficient2 = np.float32(0.0356774)
            coefficient3 = np.float32(0.797885)
            cube = array * array * array
            first = coefficient0 * cube + coefficient1 * array
            second = coefficient2 * cube + coefficient3 * array
            return (
                np.float32(0.5) * np.tanh(second)
                + first * (np.float32(4.0) / (np.exp(-second) + np.exp(second)) ** 2)
                + np.float32(0.5)
            )

        sigmoid = np.float32(1.0) / (np.float32(1.0) + np.exp(-values))
        swish_sigmoid = np.float32(1.0) / (
            np.float32(1.0) + np.exp(-parameter0 * values)
        )
        cases = {
            hv.Activation.absolute(): np.abs(values),
            hv.Activation.clipped_relu(parameter0, parameter1): np.where(
                values > parameter0,
                np.minimum(values, parameter1),
                np.minimum(np.float32(0.0), parameter1),
            ),
            hv.Activation.gelu(): gelu(values),
            hv.Activation.gelu().derivative(): gelu_derivative(values),
            hv.Activation.gelu(scale=parameter0): gelu(values) * parameter0,
            hv.Activation.leaky_relu(parameter0): np.where(
                values > 0, values, values * parameter0
            ),
            hv.Activation.relu(): np.maximum(values, 0),
            hv.Activation.relu().derivative(): (values > 0).astype(np.float32),
            hv.Activation.sigmoid(): sigmoid,
            hv.Activation.tanh(parameter0, parameter1): np.tanh(values * parameter0)
            * parameter1,
            hv.Activation.swish(): values * sigmoid,
            hv.Activation.swish(parameter0): values * swish_sigmoid,
            hv.Activation.clamp(parameter0, parameter1): np.maximum(
                parameter0, np.minimum(values, parameter1)
            ),
        }

        for activation, expected in cases.items():
            with self.subTest(activation=activation):
                result = _epilogue_from_numpy(
                    values,
                    hv.ScalarType.Float32,
                    hv.ScalarType.Float32,
                    activation=activation,
                )
                standalone = hv.activate(
                    hv.copy_from_numpy(values, layout="compact"), activation
                )
                for output in (standalone, result.output):
                    np.testing.assert_allclose(
                        hv.decode_to_numpy(output), expected, rtol=5e-6, atol=2e-5
                    )

        gradient = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        hyperbolic_tangent = np.tanh(values * parameter0)
        for derivative in (
            hv.Activation.relu().derivative(),
            hv.Activation.gelu().derivative(),
        ):
            with self.assertRaisesRegex(RuntimeError, "Second activation derivatives"):
                derivative.derivative()
        gradient_factors = {
            hv.Activation.identity(): np.ones_like(values),
            hv.Activation.absolute(): np.sign(values),
            hv.Activation.clipped_relu(parameter0, parameter1): (
                (values > parameter0) & (values < parameter1)
            ).astype(np.float32),
            hv.Activation.gelu(): gelu_derivative(values),
            hv.Activation.gelu(scale=parameter0): gelu_derivative(values) * parameter0,
            hv.Activation.leaky_relu(parameter0): np.where(
                values > 0, np.float32(1.0), parameter0
            ),
            hv.Activation.relu(): (values > 0).astype(np.float32),
            hv.Activation.sigmoid(): sigmoid * (np.float32(1.0) - sigmoid),
            hv.Activation.tanh(parameter0, parameter1): parameter0
            * parameter1
            * (np.float32(1.0) - hyperbolic_tangent * hyperbolic_tangent),
            hv.Activation.swish(): sigmoid
            + values * sigmoid * (np.float32(1.0) - sigmoid),
            hv.Activation.swish(parameter0): swish_sigmoid
            + parameter0 * values * swish_sigmoid * (np.float32(1.0) - swish_sigmoid),
            hv.Activation.clamp(parameter0, parameter1): (
                (values > parameter0) & (values < parameter1)
            ).astype(np.float32),
        }
        factor_input = hv.copy_from_numpy(values, layout="compact")
        for activation, factor in gradient_factors.items():
            with self.subTest(gradient_activation=activation):
                derivative = activation.derivative()
                standalone = hv.activate(factor_input, derivative)
                np.testing.assert_allclose(
                    hv.decode_to_numpy(standalone), factor, rtol=5e-6, atol=2e-5
                )
                result = _epilogue_from_numpy(
                    gradient,
                    hv.ScalarType.Float32,
                    hv.ScalarType.Float32,
                    activation=hv.ActivationFactor(derivative, factor_input),
                )
                np.testing.assert_allclose(
                    hv.decode_to_numpy(result.output),
                    gradient * factor,
                    rtol=5e-6,
                    atol=2e-5,
                )

    def test_float64_activation_retains_float64_precision(self):
        values = np.asarray([[1.0000000001]], dtype=np.float64)
        result = _epilogue_from_numpy(
            values,
            hv.ScalarType.Float64,
            hv.ScalarType.Float64,
            activation=hv.Activation.sigmoid(),
        )
        expected = 1.0 / (1.0 + np.exp(-values))
        np.testing.assert_allclose(
            hv.decode_to_numpy(result.output), expected, rtol=0.0, atol=1e-15
        )

    def test_reference_sum_matches_numpy(self):
        values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        observed = hv.reference_sum(
            hv.copy_from_numpy(values, layout="compact"),
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            [0, 2],
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(observed),
            np.sum(values, axis=(0, 2), dtype=np.float32),
        )

        complex_values = values.astype(np.complex64) * np.complex64(1.0 + 2.0j)
        complex_observed = hv.reference_sum(
            hv.copy_from_numpy(complex_values, layout="compact"),
            hv.ScalarType.ComplexFloat32,
            hv.ScalarType.ComplexFloat32,
            [1],
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(complex_observed),
            np.sum(complex_values, axis=1, dtype=np.complex64),
        )

        integer_values = np.arange(12, dtype=np.int8).reshape(3, 4)
        integer_observed = hv.reference_sum(
            hv.copy_from_numpy(integer_values, layout="compact"),
            hv.ScalarType.Int32,
            hv.ScalarType.Int32,
            [1],
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(integer_observed),
            np.sum(integer_values, axis=1, dtype=np.int32),
        )

        wrapping_values = np.asarray([np.iinfo(np.int32).max, 1], dtype=np.int32)
        wrapping_observed = hv.reference_sum(
            hv.copy_from_numpy(wrapping_values, layout="compact"),
            hv.ScalarType.Int32,
            hv.ScalarType.Int32,
            [0],
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(wrapping_observed),
            np.sum(wrapping_values, dtype=np.int32),
        )

    def test_reference_maximum_absolute_matches_numpy(self):
        values = np.asarray(
            [[-1.5, 2.25, np.nan], [-7.0, 3.5, 0.25]],
            dtype=np.float32,
        )
        observed = hv.reference_maximum_absolute(
            hv.copy_from_numpy(values, layout="compact"),
            hv.ScalarType.Float16,
            hv.ScalarType.Float32,
        )
        expected = np.asarray(
            np.max(np.where(np.isnan(values), 0.0, np.abs(values))),
            dtype=np.float16,
        )
        np.testing.assert_array_equal(hv.decode_to_numpy(observed), expected)

        all_nan = np.full((2, 3), np.nan, dtype=np.float32)
        all_nan_observed = hv.reference_maximum_absolute(
            hv.copy_from_numpy(all_nan, layout="compact"),
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(all_nan_observed),
            np.asarray(0.0, dtype=np.float32),
        )
