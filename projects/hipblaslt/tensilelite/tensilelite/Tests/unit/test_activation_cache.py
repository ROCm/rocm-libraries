# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest

from tensilelite.Activation import ActivationModule
from tensilelite.Common.DataType import DataType
from toolchain_test_helpers import use_isa

pytestmark = pytest.mark.unit


def test_reuse_in_place_activation_with_independent_registers():
    use_isa((12, 5, 0), 32)
    activation = ActivationModule()
    activation.setUseCache(True)
    dtype = DataType("S")

    first = activation.getModule(dtype, "sigmoid", 40, 40)
    second = activation.getCache(dtype, "sigmoid", 44, 44)
    third = activation.getCache(dtype, "sigmoid", 48, 48)

    assert second is not None
    assert third is not None
    assert "v_exp_f32 v40, v40 " in str(first)
    assert "v_exp_f32 v44, v44 " in str(second)
    assert "v_exp_f32 v48, v48 " in str(third)


@pytest.mark.parametrize("prefix", ["", "ValuC+%u"], ids=["absolute", "symbolic"])
def test_cached_activation_preserves_value_and_temporary_registers(prefix):
    use_isa((12, 5, 0), 32)
    dtype = DataType("S")
    reference = ActivationModule()
    reference.setVgprPrefixFormat(prefix)
    activation = ActivationModule()
    activation.setVgprPrefixFormat(prefix)
    activation.setUseCache(True)

    def generate(generator, value, result, temp_vgpr, temp_sgpr):
        module = generator.getModule(dtype, "gelu", value, result)
        return generator.assignGpr(module, temp_vgpr, temp_sgpr)

    operands = [(0, 0, 60, 10), (4, 4, 64, 12)]
    actual = [generate(activation, *regs) for regs in operands]
    expected = [generate(reference, *regs) for regs in operands]

    # The writer clears the ValuC prefix after emitting its in-place activation.
    activation.setVgprPrefixFormat("")
    reference.setVgprPrefixFormat("")
    actual.append(generate(activation, 8, 9, 68, 14))
    expected.append(generate(reference, 8, 9, 68, 14))

    assert [str(module) for module in actual] == [str(module) for module in expected]


def test_in_place_templates_preserve_guard_setting():
    use_isa((12, 5, 0), 32)
    dtype = DataType("S")
    activation = ActivationModule()
    activation.setUseCache(True)
    activation.setAlt(True)

    outputs = []
    for guard in (False, True, False, True):
        activation.setGuard(guard)
        module = activation.getModule(dtype, "dgelu", 40, 40)
        outputs.append(str(activation.assignGpr(module, 80, 12)))

    unguarded, guarded, cached_unguarded, cached_guarded = outputs
    assert unguarded != guarded
    assert unguarded == cached_unguarded
    assert guarded == cached_guarded
