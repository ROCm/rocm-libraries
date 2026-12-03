# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import hostnumerics as hn


class IndexOrderTests(unittest.TestCase):
    def test_orders_are_explicit(self):
        with self.assertRaises(TypeError):
            hn.IndexOrder()
        for axes in ([1, 0], (1, 0)):
            with self.subTest(axes=axes), self.assertRaises(TypeError):
                hn.IndexOrder(axes)

    def test_for_rank(self):
        last_fastest = hn.IndexOrder(hn.LastDimensionFastest())
        for rank in range(5):
            self.assertEqual(
                last_fastest.for_rank(rank), hn.Permutation(list(range(rank)))
            )
        explicit = hn.IndexOrder(hn.Permutation([2, 0, 1]))
        self.assertEqual(explicit.for_rank(3), hn.Permutation([2, 0, 1]))
        for rank in (0, 2, 4):
            with self.subTest(rank=rank), self.assertRaisesRegex(
                RuntimeError, "Index order rank does not match the tensor rank"
            ):
                explicit.for_rank(rank)
        scalar = hn.IndexOrder(hn.Permutation([]))
        self.assertEqual(scalar.for_rank(0), hn.Permutation([]))
        with self.assertRaises(RuntimeError):
            scalar.for_rank(1)


if __name__ == "__main__":
    unittest.main()
