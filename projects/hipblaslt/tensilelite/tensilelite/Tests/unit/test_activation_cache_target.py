# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The activation cache is per target.

KernelWriter shares one ActivationModule (``ExternClasses.activation``) across every
kernel in the process. The cache is keyed by ``(isa, wavefrontSize)``. The
transcendental wait is now emitted as a target-agnostic ``SNopTransOpWait`` composite
and materialised (or dropped) per target only later, in the logical
``CompositeInstructionLoweringPass`` -- so the pre-lowering body no longer differs
between gfx1250 and gfx1151, but the cache still owns one entry per target so a body
built for one target is never returned for another.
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


# Cache key per target: ``(isa, wavefrontSize)``. Mirrors the tuples asserted in
# ``test_cached_body_is_reused_for_the_same_target``.
_CACHE_TARGET = {"gfx1151": ((11, 5, 1), 32), "gfx1250": ((12, 5, 0), 32)}


def test_writers_share_one_activation_module():
    # The reason the cache must be keyed by target: it outlives each kernel.
    assert ExternClasses().activation is ExternClasses().activation


@pytest.mark.parametrize("first, second", [("gfx1151", "gfx1250"), ("gfx1250", "gfx1151")])
def test_cached_body_is_not_reused_for_another_target(first, second):
    # TransOpWait is now a target-agnostic SNopTransOpWait composite, materialised per
    # target only in the logical CompositeInstructionLoweringPass, so the pre-lowering
    # gelu body is identical for gfx1250 and gfx1151 (no explicit "s_nop" at this layer).
    assert "s_nop" not in _fresh("gfx1250")
    assert _fresh("gfx1250") == _fresh("gfx1151")

    expected = _fresh(second)
    module = _cachingModule()
    use_isa(first, 32)
    _gelu(module, 0, 1)
    use_isa(second, 32)
    assert _gelu(module, 0, 1) == expected
    # The body matches across targets now, so correctness rests on the cache being
    # keyed by target: two distinct targets must produce two distinct entries, never a
    # cross-target reuse.
    assert [info.target for info in module.cacheDict["gelu"]["S"]] == [
        _CACHE_TARGET[first], _CACHE_TARGET[second]]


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
