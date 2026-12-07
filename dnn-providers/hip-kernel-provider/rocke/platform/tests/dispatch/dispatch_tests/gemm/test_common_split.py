# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``dispatch.gemm.common`` after its split into ``request`` and
``vgpr_staged``: every moved name is still importable from ``common``, as the
owning module's own object."""

from __future__ import annotations

import unittest

from rocke.dispatch import GemmRequest
from rocke.dispatch.gemm import common as C
from rocke.dispatch.gemm import request as R
from rocke.dispatch.gemm import vgpr_staged as V


class TestCommonReExports(unittest.TestCase):
    def test_every_moved_name_is_the_owners_object(self):
        for module in (R, V):
            for name in module.__all__:
                with self.subTest(module=module.__name__, name=name):
                    self.assertIs(getattr(C, name), getattr(module, name))

    def test_request_type_is_shared(self):
        self.assertIs(C.GemmRequest, GemmRequest)


if __name__ == "__main__":
    unittest.main()
