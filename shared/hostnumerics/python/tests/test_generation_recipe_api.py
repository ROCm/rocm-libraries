# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import numpy as np

import sys

import hostnumerics as hv


class GenerationRecipeApiTests(unittest.TestCase):
    def test_recipes_require_seed_and_index_order(self):
        component = hv.GenerationRecipe.zero()
        with self.assertRaises(TypeError):
            hv.GenerationRecipe.real_only(component)
        with self.assertRaises(TypeError):
            hv.GenerationRecipe.real_only(component, 37)
        with self.assertRaises(TypeError):
            hv.IndexOrder()
        with self.assertRaises(TypeError):
            hv.IndexRange(0, 2)

    def test_strict_and_named_recipe_orders(self):
        component = hv.GenerationRecipe.uniform_integer(
            hv.UniformIntegerGenerationParameters(lower=-7, upper=7)
        )
        scalar = hv.GenerationRecipe.real_only(component, 37, hv.Permutation([]))
        self.assertEqual(scalar.index_order(0), hv.Permutation([]))
        with self.assertRaises(RuntimeError):
            hv.GenerationRecipe.real_only(component, 37, hv.Permutation([0, 0]))
        with self.assertRaises(RuntimeError):
            hv.generate_tensor(hv.ScalarType.Float32, [2, 3], scalar)
        for factory, components in (
            (hv.GenerationRecipe.real_only, [component]),
            (hv.GenerationRecipe.replicated, [component]),
            (hv.GenerationRecipe.cartesian, [component, component]),
        ):
            named = factory(*components, seed=37, index_order=hv.LastDimensionFastest())
            explicit = named.with_index_order(hv.Permutation([0, 1]))
            self.assertEqual(named.index_order(2), hv.Permutation([0, 1]))
            self.assertEqual(named.index_order(3), hv.Permutation([0, 1, 2]))
            self.assertEqual(named.seed, 37)
            for scalar_type in (hv.ScalarType.Float32, hv.ScalarType.ComplexFloat32):
                left = hv.generate_tensor(scalar_type, [2, 3], named)
                right = hv.generate_tensor(scalar_type, [2, 3], explicit)
                self.assertEqual(left.storage, right.storage)
            with self.assertRaises(RuntimeError):
                explicit.index_order(3)
            with self.assertRaises(RuntimeError):
                named.with_index_order(hv.Permutation([0, 0]))

    def test_recipes_take_permutation_orders(self):
        order = hv.Permutation([2, 1, 0])
        base = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.serial_index(),
            seed=0,
            index_order=hv.LastDimensionFastest(),
        )
        recipe = base.with_index_order(order)
        self.assertEqual(hv.IndexOrder(order).for_rank(3), order)
        self.assertEqual(
            hv.IndexOrder(hv.LastDimensionFastest()).for_rank(2), hv.Permutation([0, 1])
        )
        with self.assertRaises(RuntimeError):
            hv.IndexOrder(order).for_rank(2)
        self.assertEqual(recipe.index_order(3), order)
        tensor = hv.generate_tensor(hv.ScalarType.Float32, [2, 3, 4], recipe)
        np.testing.assert_array_equal(
            hv.decode_to_numpy(tensor),
            np.arange(24, dtype=np.float32).reshape((2, 3, 4), order="F"),
        )
        # Orders must be Permutations; plain sequences are rejected.
        for source in ([2, 1, 0], (2, 1, 0)):
            with self.assertRaises(TypeError):
                hv.GenerationRecipe.real_only(
                    hv.GenerationRecipe.serial_index(), seed=0, index_order=source
                )
            with self.assertRaises(TypeError):
                base.with_index_order(source)

    def test_named_parameters_and_real_only_recipe(self):
        component = hv.GenerationRecipe.uniform_integer(
            hv.UniformIntegerGenerationParameters(lower=1, upper=1)
        )
        component = component.with_affine_value_mapping(
            hv.GenerationAffineValueParameters(scale=2.0, offset=-1.0)
        )
        component = component.with_alternating_sign(
            hv.AlternatingSignGenerationParameters(
                dimensions=[0, 1],
                negative_when_odd=True,
            )
        )
        recipe = hv.GenerationRecipe.real_only(
            component, seed=37, index_order=hv.Permutation([0, 1])
        )

        observed = hv.decode_to_numpy(
            hv.generate_tensor(hv.ScalarType.Float32, [2, 3], recipe)
        )
        np.testing.assert_array_equal(
            observed,
            np.asarray([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]], dtype=np.float32),
        )
        self.assertEqual(recipe.seed, 37)
        self.assertEqual(
            recipe.index_order(2),
            hv.Permutation([0, 1]),
        )

    def test_explicit_complex_policy_factories(self):
        real = hv.GenerationRecipe.constant(hv.ConstantGenerationParameters(value=2.0))
        imaginary = hv.GenerationRecipe.constant(
            hv.ConstantGenerationParameters(value=-3.0)
        )

        real_only = hv.generate_tensor(
            hv.ScalarType.ComplexFloat32,
            hv.Shape([2]),
            hv.GenerationRecipe.real_only(
                real, seed=0, index_order=hv.LastDimensionFastest()
            ),
        )
        replicated = hv.generate_tensor(
            hv.ScalarType.ComplexFloat32,
            [2],
            hv.GenerationRecipe.replicated(
                real, seed=0, index_order=hv.LastDimensionFastest()
            ),
        )
        cartesian = hv.generate_tensor(
            hv.ScalarType.ComplexFloat32,
            [2],
            hv.GenerationRecipe.cartesian(
                real, imaginary, seed=0, index_order=hv.LastDimensionFastest()
            ),
        )

        np.testing.assert_array_equal(
            hv.decode_to_numpy(real_only),
            np.asarray([2.0 + 0.0j, 2.0 + 0.0j], dtype=np.complex64),
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(replicated),
            np.asarray([2.0 + 2.0j, 2.0 + 2.0j], dtype=np.complex64),
        )
        np.testing.assert_array_equal(
            hv.decode_to_numpy(cartesian),
            np.asarray([2.0 - 3.0j, 2.0 - 3.0j], dtype=np.complex64),
        )

    def test_layout_generation_and_generate_at_use_native_recipe_api(self):
        layout = hv.Layout(hv.Shape([2, 2]), [3, 1], 1)
        recipe = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.serial_index(),
            seed=0,
            index_order=hv.LastDimensionFastest(),
        )
        tensor = hv.generate_tensor(hv.ScalarType.Float32, layout, recipe)

        np.testing.assert_array_equal(
            hv.decode_to_numpy(tensor),
            np.asarray([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32),
        )
        storage = np.frombuffer(tensor.storage, dtype=np.float32)
        np.testing.assert_array_equal(
            storage,
            np.asarray([0.0, 0.0, 1.0, 0.0, 2.0, 3.0], dtype=np.float32),
        )

        replacement = hv.GenerationRecipe.real_only(
            hv.GenerationRecipe.constant(hv.ConstantGenerationParameters(value=9.0)),
            seed=0,
            index_order=hv.LastDimensionFastest(),
        )
        self.assertIs(hv.generate_at(tensor, 1, replacement), tensor)
        np.testing.assert_array_equal(
            hv.decode_to_numpy(tensor),
            np.asarray([[0.0, 9.0], [2.0, 3.0]], dtype=np.float32),
        )

    def test_typed_factories_validate_named_parameters(self):
        with self.assertRaises(RuntimeError):
            hv.GenerationRecipe.choice(hv.ChoiceGenerationParameters(values=[]))
        with self.assertRaises(RuntimeError):
            hv.GenerationRecipe.uniform_real(
                hv.UniformRealGenerationParameters(lower=2.0, upper=-1.0)
            )
        with self.assertRaises(RuntimeError):
            hv.GenerationRecipe.replicated(
                hv.GenerationRecipe.raw_constant(
                    hv.RawConstantGenerationParameters(bits=1)
                ),
                seed=0,
                index_order=hv.LastDimensionFastest(),
            )

    def test_all_named_parameter_factories_are_bound(self):
        components = [
            hv.GenerationRecipe.constant(hv.ConstantGenerationParameters(value=1.0)),
            hv.GenerationRecipe.choice(
                hv.ChoiceGenerationParameters(values=[-1.0, 1.0])
            ),
            hv.GenerationRecipe.uniform_integer(
                hv.UniformIntegerGenerationParameters(lower=-2, upper=2)
            ),
            hv.GenerationRecipe.absolute_uniform_integer(
                hv.UniformIntegerGenerationParameters(lower=-2, upper=2)
            ),
            hv.GenerationRecipe.uniform_real(
                hv.UniformRealGenerationParameters(lower=-1.0, upper=1.0)
            ),
            hv.GenerationRecipe.normal(
                hv.NormalGenerationParameters(
                    mean=0.25,
                    standard_deviation=0.5,
                )
            ),
            hv.GenerationRecipe.serial_dimension(
                hv.DimensionGenerationParameters(dimension=0)
            ),
            hv.GenerationRecipe.affine_index_remainder(
                hv.AffineIndexRemainderGenerationParameters(
                    dimension_coefficients=[2],
                    offset=1,
                    positive_divisor=3,
                )
            ),
            hv.GenerationRecipe.checkerboard_uniform_integer(
                hv.UniformIntegerGenerationParameters(lower=1, upper=2)
            ),
            hv.GenerationRecipe.random_encoded_exponent(
                hv.RandomEncodedExponentGenerationParameters(
                    lower_unbiased_exponent=-2,
                    upper_unbiased_exponent=2,
                    source_type=hv.ScalarType.Float32,
                )
            ),
            hv.GenerationRecipe.raw_constant(
                hv.RawConstantGenerationParameters(bits=1)
            ),
            hv.GenerationRecipe.uniform_raw_integer(
                hv.UniformIntegerGenerationParameters(lower=0, upper=3)
            ),
            hv.GenerationRecipe.raw_serial_dimension(
                hv.DimensionGenerationParameters(dimension=0)
            ),
        ]
        self.assertTrue(
            all(
                isinstance(component, hv.GenerationRecipe.Component)
                for component in components
            )
        )

    def test_mutable_generation_bags_are_not_exposed(self):
        for name in (
            "GenerationOptions",
            "GenerationPattern",
            "GenerationPatternSpec",
            "GenerationTransform",
        ):
            with self.subTest(name=name):
                self.assertFalse(hasattr(hv, name))
        self.assertNotIn("GenerationOptions", hv.generate_tensor.__doc__)
        self.assertNotIn("GenerationOptions", hv.generate_at.__doc__)

    def test_decoded_dtype_is_distinct_from_storage_encoding(self):
        self.assertEqual(
            hv.default_decoded_dtype(hv.ScalarType.Float4E2M1),
            np.dtype(np.float32),
        )
        tensor = hv.Tensor.from_storage(
            hv.ScalarType.Float4E2M1,
            hv.Layout.contiguous_last_dimension_fastest(hv.Shape([2])),
            bytes([0x21]),
        )
        self.assertEqual(len(tensor.storage), 1)
        self.assertEqual(hv.decode_to_numpy(tensor).dtype, np.dtype(np.float32))

    def test_only_canonical_index_order_name_is_exposed(self):
        self.assertFalse(hasattr(hv, "LogicalIndexOrder"))
        self.assertFalse(hasattr(hv, "ComparisonIndexOrder"))


if __name__ == "__main__":
    unittest.main()
