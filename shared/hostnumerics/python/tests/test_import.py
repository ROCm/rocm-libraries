# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import hostnumerics


class ImportTests(unittest.TestCase):
    def test_version(self):
        self.assertEqual(hostnumerics.__version__, "0.1.0")

    def test_public_exports(self):
        self.assertLessEqual(
            {
                "__version__",
                "Tensor",
                "copy_from_numpy",
                "scalar_component_type",
                "matmul",
            },
            set(hostnumerics.__all__),
        )
