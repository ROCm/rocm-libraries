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


@pytest.mark.parametrize("prefix", ["", "ValuC+%u"], ids=["absolute", "symbolic"])
@pytest.mark.parametrize("activation_type", ["gelu", "sigmoid", "silu"])
def test_scratch_bound_activation_reuses_binding(monkeypatch, prefix, activation_type):
    use_isa((12, 5, 0), 32)
    dtype = DataType("S")
    reference = ActivationModule()
    reference.setVgprPrefixFormat(prefix)
    activation = ActivationModule()
    activation.setVgprPrefixFormat(prefix)
    activation.setUseCache(True)

    bindings = []
    assign_gpr = activation.assignGpr

    def count_binding(module, vgpr, sgpr):
        bindings.append((vgpr, sgpr))
        return assign_gpr(module, vgpr, sgpr)

    monkeypatch.setattr(activation, "assignGpr", count_binding)
    # Include a scratch VGPR that has the same numeric index as the value in
    # the first emission. Later rebinding must not change those scratch uses.
    registers = [(60, (60, 10)), (4, (64, 12)), (8, (60, 10)), (12, (64, 12))]
    expected = [
        reference.assignGpr(reference.getModule(dtype, activation_type, value, value), *scratch)
        for value, scratch in registers
    ]
    actual = [
        activation.getModule(dtype, activation_type, value, value, scratch=scratch)
        for value, scratch in registers
    ]

    assert bindings == ([] if activation_type == "sigmoid" else [(60, 10), (64, 12)])
    assert [str(module) for module in actual] == [str(module) for module in expected]
    assert (activation.vgprCounter, activation.sgprCounter) == (
        reference.vgprCounter, reference.sgprCounter
    )


def test_scratch_bound_activation_keeps_fallbacks_independent():
    use_isa((12, 5, 0), 32)
    dtype = DataType("S")
    reference = ActivationModule()
    activation = ActivationModule()
    activation.setUseCache(True)

    # Exercise more scratch pairs than the cache retains, then use the
    # unbound API and the existing separate-input/output cache.
    for value, scratch in enumerate([(n, n) for n in range(80, 100)] + [(80, 80)]):
        actual = activation.getModule(dtype, "gelu", value, value, scratch=scratch)
        expected = reference.assignGpr(reference.getModule(dtype, "gelu", value, value), *scratch)
        assert str(actual) == str(expected)
    template, = activation.inPlaceCache["gelu"].values()
    assert len(template.bound) == 4

    for value, result in [(40, 40), (40, 41), (44, 45)]:
        actual = activation.assignGpr(activation.getModule(dtype, "gelu", value, result), 60, 10)
        expected = reference.assignGpr(reference.getModule(dtype, "gelu", value, result), 60, 10)
        assert str(actual) == str(expected)
