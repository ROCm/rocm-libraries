# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The activation cache is per target.

KernelWriter shares one ActivationModule (``ExternClasses.activation``) across every
kernel in the process. A cached activation body bakes in arch caps: on gfx1250
``TransOpWait`` adds an ``s_nop`` after each transcendental op, and gfx1151 has no
such wait. A body cached for one target must not be returned for another.
"""

import pytest

from toolchain_test_helpers import use_isa

from tensilelite.Activation import ActivationModule
from tensilelite.Common.DataType import DataType
from tensilelite.KernelWriter import ExternClasses


pytestmark = pytest.mark.unit


def _gelu(module, vgprIn, vgprOut):
    return str(module.getModule(DataType("s"), "gelu", vgprIn, vgprOut))


def _cachingModule():
    module = ActivationModule()
    module.setUseCache(True)
    return module


def _fresh(arch):
    use_isa(arch, 32)
    return _gelu(ActivationModule(), 0, 1)


def test_writers_share_one_activation_module():
    # The reason the cache must be keyed by target: it outlives each kernel.
    assert ExternClasses().activation is ExternClasses().activation


@pytest.mark.parametrize("first, second", [("gfx1151", "gfx1250"), ("gfx1250", "gfx1151")])
def test_cached_body_is_not_reused_for_another_target(first, second):
    expected = _fresh(second)
    assert ("s_nop" in expected) == (second == "gfx1250")

    module = _cachingModule()
    use_isa(first, 32)
    _gelu(module, 0, 1)
    use_isa(second, 32)
    assert _gelu(module, 0, 1) == expected


def test_cached_body_is_reused_for_the_same_target():
    module = _cachingModule()
    use_isa("gfx1250", 32)
    _gelu(module, 0, 1)
    assert len(module.cacheDict["gelu"]["S"]) == 1
    use_isa("gfx1151", 32)
    _gelu(module, 0, 1)
    use_isa("gfx1250", 32)
    _gelu(module, 0, 1)
    # One entry per target; the second gfx1250 call hit the first entry.
    assert [info.target for info in module.cacheDict["gelu"]["S"]] == [((12, 5, 0), 32), ((11, 5, 1), 32)]
