# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""ComplexFloat16 and ComplexBFloat16 against NumPy and ml_dtypes oracles.

An element stores the code of its real component and then the code of its imaginary
component. Every operation treats each component as Float16 or BFloat16 treats a real value.
"""

import unittest

import ml_dtypes
import numpy as np

import hostnumerics as hv

CAST = hv.ScalarConversionOptions(
    hv.IntegerRounding.TowardZero, hv.IntegerOverflow.ModuloWrap
)

# Each complex type with its component type and the NumPy dtype of that component.
TYPES = (
    (hv.ScalarType.ComplexFloat16, hv.ScalarType.Float16, np.dtype(np.float16)),
    (
        hv.ScalarType.ComplexBFloat16,
        hv.ScalarType.BFloat16,
        np.dtype(ml_dtypes.bfloat16),
    ),
)


def complex64(real, imaginary):
    """Combine components without arithmetic, which would turn an infinite part into NaN."""
    result = np.empty(np.shape(real), dtype=np.complex64)
    result.real = real
    result.imag = imaginary
    return result


def round_components(values, dtype):
    """Round each FP32 component of complex64 values once to dtype and widen it again."""
    values = np.asarray(values, dtype=np.complex64)
    with np.errstate(over="ignore"):
        return complex64(
            values.real.astype(dtype).astype(np.float32),
            values.imag.astype(dtype).astype(np.float32),
        )


def component_codes(tensor):
    """The 16-bit codes of a compact complex tensor, with a trailing axis of extent 2."""
    return np.frombuffer(tensor.storage, dtype=np.uint16).reshape(*tensor.shape, 2)


def matmul(a, b, output_type, conjugate_a):
    return hv.matmul(
        a,
        b,
        output_type=output_type,
        accumulator_type=hv.ScalarType.ComplexFloat32,
        compute_type_a=None,
        compute_type_b=None,
        math_mode=hv.MathMode.Default,
        accumulation_rounding=hv.AccumulationRounding.TypeDefault,
        conjugate_a=conjugate_a,
        conjugate_b=False,
        output_layout=None,
        backend=hv.GemmBackend.Automatic,
    )


class ComplexLowPrecisionTests(unittest.TestCase):
    def test_metadata_is_the_component_metadata(self):
        for complex_type, component_type, _ in TYPES:
            with self.subTest(type=complex_type):
                info = hv.scalar_type_info(complex_type)
                component = hv.scalar_type_info(component_type)
                self.assertEqual(info.category, hv.ScalarCategory.Complex)
                self.assertEqual(info.storage_bits, 2 * component.storage_bits)
                self.assertEqual(
                    (info.exponent_bits, info.mantissa_bits, info.exponent_bias),
                    (
                        component.exponent_bits,
                        component.mantissa_bits,
                        component.exponent_bias,
                    ),
                )
                self.assertEqual(hv.scalar_component_type(complex_type), component_type)
                self.assertEqual(hv.default_decoded_dtype(complex_type), np.complex64)
        self.assertEqual(hv.scalar_type_info(hv.ScalarType.ComplexFloat16).name, "cf16")
        self.assertEqual(
            hv.scalar_type_info(hv.ScalarType.ComplexBFloat16).name, "cbf16"
        )
        self.assertEqual(
            hv.scalar_component_type(hv.ScalarType.Float32), hv.ScalarType.Float32
        )

    def test_encoding_rounds_each_component_as_its_real_type(self):
        rng = np.random.default_rng(10553)
        count = 4096
        magnitudes = np.exp2(rng.uniform(-30.0, 20.0, 2 * count))
        signs = rng.choice([-1.0, 1.0], 2 * count)
        parts = (magnitudes * signs).astype(np.float32)
        # Subnormals, the FP16 subnormal tie 2^-25, the FP16 overflow tie 65520, the FP32
        # maximum, which overflows BF16, and the signed zeros and infinities.
        edges = np.asarray(
            [
                0.0,
                -0.0,
                2.0**-24,
                2.0**-25,
                3 * 2.0**-26,
                2.0**-133,
                65504.0,
                65520.0,
                np.finfo(np.float32).max,
                np.inf,
                -np.inf,
            ],
            dtype=np.float32,
        )
        real = np.concatenate([parts[:count], edges, edges[::-1]])
        imaginary = np.concatenate([parts[count:], edges[::-1], edges])
        values = complex64(real, imaginary)
        for complex_type, _, dtype in TYPES:
            with self.subTest(type=complex_type), np.errstate(over="ignore"):
                tensor = hv.copy_from_numpy_converted(values, complex_type, CAST)
                expected = np.stack(
                    [
                        real.astype(dtype).view(np.uint16),
                        imaginary.astype(dtype).view(np.uint16),
                    ],
                    axis=-1,
                )
                np.testing.assert_array_equal(component_codes(tensor), expected)

    def test_every_code_decodes_exactly(self):
        codes = np.arange(1 << 16, dtype=np.uint16)
        # A different imaginary code in each element shows that the components are not swapped.
        storage = np.stack([codes, codes[::-1]], axis=-1)
        layout = hv.Layout.contiguous_last_dimension_fastest(hv.Shape([codes.size]))
        for complex_type, _, dtype in TYPES:
            with self.subTest(type=complex_type):
                tensor = hv.Tensor.from_storage(complex_type, layout, storage.tobytes())
                decoded = hv.decode_to_numpy(tensor)
                self.assertEqual(decoded.dtype, np.complex64)
                np.testing.assert_array_equal(
                    decoded.real, codes.view(dtype).astype(np.float32)
                )
                np.testing.assert_array_equal(
                    decoded.imag, codes[::-1].view(dtype).astype(np.float32)
                )

    def test_nan_and_infinity_stay_in_their_component(self):
        values = complex64(
            np.asarray([np.nan, 1.0, np.inf], dtype=np.float32),
            np.asarray([2.0, np.nan, -np.inf], dtype=np.float32),
        )
        for complex_type, _, _ in TYPES:
            with self.subTest(type=complex_type):
                decoded = hv.decode_to_numpy(
                    hv.copy_from_numpy_converted(values, complex_type, CAST)
                )
                np.testing.assert_array_equal(
                    np.isnan(decoded.real), [True, False, False]
                )
                np.testing.assert_array_equal(
                    np.isnan(decoded.imag), [False, True, False]
                )
                self.assertEqual(decoded[0].imag, 2.0)
                self.assertEqual(decoded[1].real, 1.0)
                self.assertEqual(decoded[2], values[2])

    def test_real_values_convert_with_a_zero_imaginary_part(self):
        for complex_type, component_type, _ in TYPES:
            with self.subTest(type=complex_type):
                real = hv.Tensor.from_values(
                    hv.ScalarType.Float32, [2], [1.5, -2.0], CAST
                )
                as_complex = real.to(complex_type, CAST)
                self.assertEqual(as_complex.values, [1.5 + 0j, -2.0 + 0j])
                self.assertEqual(
                    as_complex.to(component_type, CAST).values, [1.5, -2.0]
                )
                with self.assertRaises(RuntimeError):
                    hv.Tensor.from_values(complex_type, [1], [1 + 1j], CAST).to(
                        component_type, CAST
                    )

    def test_arithmetic_rounds_each_result_component_once(self):
        rng = np.random.default_rng(17)
        for complex_type, _, dtype in TYPES:
            with self.subTest(type=complex_type):
                left = round_components(complex64(*rng.standard_normal((2, 64))), dtype)
                right = round_components(
                    complex64(*rng.standard_normal((2, 64))), dtype
                )
                a = hv.copy_from_numpy_converted(left, complex_type, CAST)
                b = hv.copy_from_numpy_converted(right, complex_type, CAST)
                for operation, oracle in (
                    (hv.add, np.add),
                    (hv.subtract, np.subtract),
                    (hv.multiply, np.multiply),
                ):
                    result = operation(a, b)
                    self.assertEqual(result.type, complex_type)
                    np.testing.assert_array_equal(
                        hv.decode_to_numpy(result),
                        round_components(oracle(left, right), dtype),
                    )
                np.testing.assert_array_equal(hv.decode_to_numpy(-a), -left)

    def test_matmul_rounds_each_output_component_once(self):
        rng = np.random.default_rng(29)

        def integers(shape):
            return complex64(
                rng.integers(-48, 49, shape).astype(np.float32),
                rng.integers(-48, 49, shape).astype(np.float32),
            )

        # Each component of the result is an integer of magnitude at most 8 * 2 * 48^2 = 36864,
        # which the complex FP32 accumulator holds exactly and FP16 does not overflow. The
        # output is the only rounding: FP16 and BF16 round integers above 2^11 and 2^8.
        left = integers((5, 8))
        right = integers((8, 3))
        exact = (np.conjugate(left).astype(np.complex128) @ right).astype(np.complex64)
        for complex_type, _, dtype in TYPES:
            a = hv.copy_from_numpy_converted(left, complex_type, CAST)
            b = hv.copy_from_numpy_converted(right, complex_type, CAST)
            rounded = round_components(exact, dtype)
            self.assertTrue(np.any(rounded != exact))
            for output_type, expected in (
                (complex_type, rounded),
                (hv.ScalarType.ComplexFloat32, exact),
            ):
                with self.subTest(type=complex_type, output=output_type):
                    product = matmul(a, b, output_type, conjugate_a=True)
                    self.assertEqual(product.type, output_type)
                    np.testing.assert_array_equal(hv.decode_to_numpy(product), expected)

    def test_comparison_uses_component_values_and_ulps(self):
        expected_values = complex64(
            np.asarray([1.0, 2.0, 0.5], dtype=np.float32),
            np.asarray([1.0, -3.0, 0.25], dtype=np.float32),
        )
        for complex_type, _, _ in TYPES:
            with self.subTest(type=complex_type):
                # Two units in the last place of 3 in the imaginary part of element 1.
                spacing = 2.0 ** (1 - hv.scalar_type_info(complex_type).mantissa_bits)
                observed_values = expected_values.copy()
                observed_values[1] = complex(2.0, -3.0 - 2 * spacing)
                observed = hv.copy_from_numpy_converted(
                    observed_values, complex_type, CAST
                )
                for expected_type in (complex_type, hv.ScalarType.ComplexFloat32):
                    expected = hv.copy_from_numpy_converted(
                        expected_values, expected_type, CAST
                    )
                    exact = hv.compare(observed, expected, hv.ComparisonOptions())
                    self.assertEqual(exact.mismatches, 1)

                    options = hv.ComparisonOptions()
                    options.ulp_type = complex_type
                    options.compute_ulp = True
                    options.maximum_ulp_tolerance = 2.0
                    report = hv.compare(observed, expected, options)
                    self.assertEqual(report.maximum_ulp, 2.0)
                    self.assertEqual(report.ulp_compared, 6)
                    self.assertTrue(report.ulp_passed)
                    options.maximum_ulp_tolerance = 1.0
                    self.assertFalse(hv.compare(observed, expected, options).ulp_passed)

    def test_generation_rounds_complex_fp32_generation(self):
        order = hv.LastDimensionFastest()
        normal = hv.GenerationRecipe.normal(hv.NormalGenerationParameters(0.0, 2.0))
        uniform = hv.GenerationRecipe.uniform_real(
            hv.UniformRealGenerationParameters(-3.0, 3.0)
        )
        recipes = {
            "real only": hv.GenerationRecipe.real_only(
                normal, seed=3, index_order=order
            ),
            "replicated": hv.GenerationRecipe.replicated(
                hv.GenerationRecipe.sine(), seed=3, index_order=order
            ),
            "cartesian": hv.GenerationRecipe.cartesian(
                uniform, normal, seed=3, index_order=order
            ),
        }
        for name, recipe in recipes.items():
            # Generated values round to FP32 before FP16 or BF16 by default, so each component
            # matches the complex FP32 value rounded once more.
            wide = hv.decode_to_numpy(
                hv.generate_tensor(hv.ScalarType.ComplexFloat32, [7, 9], recipe)
            )
            for complex_type, _, dtype in TYPES:
                with self.subTest(recipe=name, type=complex_type):
                    narrow = hv.generate_tensor(complex_type, [7, 9], recipe)
                    np.testing.assert_array_equal(
                        hv.decode_to_numpy(narrow), round_components(wide, dtype)
                    )

        # The real component is generated as the real type would be.
        for complex_type, component_type, _ in TYPES:
            with self.subTest(type=complex_type):
                narrow = hv.generate_tensor(complex_type, [7, 9], recipes["cartesian"])
                real = hv.generate_tensor(
                    component_type,
                    [7, 9],
                    hv.GenerationRecipe.real_only(uniform, seed=3, index_order=order),
                )
                np.testing.assert_array_equal(
                    hv.decode_to_numpy(narrow).real,
                    hv.decode_to_numpy(real).astype(np.float32),
                )


if __name__ == "__main__":
    unittest.main()
