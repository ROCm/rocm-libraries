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


def component_codes(tensor):
    """The 16-bit codes of a compact complex tensor, with a trailing axis of extent 2."""
    return np.frombuffer(tensor.storage, dtype=np.uint16).reshape(*tensor.shape, 2)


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


if __name__ == "__main__":
    unittest.main()
