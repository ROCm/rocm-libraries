# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A certificate depends on its candidate alone.

The same candidates derived in order, reversed, one generator session each, and one per fresh
process give identical certificates (verdict, reasons, derived state, digest). This is what
lets derivation be split across processes. Real generator on the CPU; skipped without it or
without the ROCm compiler, and never for an error of the oracle.
"""

import re
from pathlib import Path

import pytest

from . import derivation_cases as cases
from .advisor_cases import needs_generator

ARCH = "gfx1201"


# How TensileLite's lookup starts its error when the machine has no ROCm installation.
NO_ROCM = "ROCm installation not found."


def requires_compiler():
    """Skip without the ROCm compiler TensileLite assembles with. TensileLite's own lookup
    answers, not the oracle under test, so an oracle that fails with the compiler present
    fails the test. The lookup reports a compiler that is missing from the ROCm installation
    as FileNotFoundError and a missing installation in the words of ``NO_ROCM``. Any other
    error of the lookup fails the test."""
    from tensilelite._rocm import TensileLiteRuntimeError
    from tensilelite.Toolchain import Validators

    try:
        Validators.validateToolchain(Validators.ToolchainDefaults.CXX_COMPILER)
    except FileNotFoundError as error:
        pytest.skip(f"requires the ROCm compiler of the TensileLite generator: {error}")
    except TensileLiteRuntimeError as error:
        if not str(error).startswith(NO_ROCM):
            raise
        pytest.skip(f"requires the ROCm compiler of the TensileLite generator: {error}")


@needs_generator
def test_only_a_missing_compiler_skips(monkeypatch):
    import tensilelite._rocm as rocm
    from tensilelite.Toolchain import Validators

    def lookup(error):
        def raises(*_components):
            raise error

        monkeypatch.setattr(Validators, "validateToolchain", raises)

    # Every place where the lookup finds no installation starts its error with these words.
    source = Path(rocm.__file__).read_text()
    raised = r'raise TensileLiteRuntimeError\(\s*"([^"\n]*not found[^"\n]*)\\n"'
    assert set(re.findall(raised, source)) == {NO_ROCM}
    for error in (
        FileNotFoundError("`amdclang++` either not found or not executable"),
        rocm.TensileLiteRuntimeError(f"{NO_ROCM}\n  selected root: /nowhere"),
    ):
        lookup(error)
        with pytest.raises(pytest.skip.Exception):
            requires_compiler()
    for error in (
        rocm.TensileLiteRuntimeError("ROCM_PATH is set but empty."),
        rocm.TensileLiteRuntimeError("The resolved ROCm installation has no readable metadata."),
        rocm.TensileLiteRuntimeError(f"Unreadable release value. {NO_ROCM}"),
        ImportError(NO_ROCM),
        ValueError("`cc` is not a supported toolchain component on Linux"),
    ):
        lookup(error)
        with pytest.raises(type(error)) as raised:
            requires_compiler()
        assert raised.value is error


@needs_generator
@pytest.mark.parametrize(
    "label, layout, mode", [("f16->f16/f32", "NN", "mi"), ("f32->f32/f32", "NN", "mac")]
)
def test_certificates_do_not_depend_on_order_session_or_process(label, layout, mode):
    requires_compiler()
    problem = cases.problem(label, layout)
    # No skip from here on. A ToolError of either mode's oracle fails the test.
    shape = cases.instruction(ARCH, label, layout) if mode == "mi" else None
    assert mode == "mac" or shape is not None
    params = cases.candidates(shape, 12)
    reference = cases.derive(ARCH, problem, params)
    assert any(item["legal"] for item in reference)
    assert any(not item["legal"] for item in reference)
    assert cases.derive(ARCH, problem, params[::-1])[::-1] == reference
    order = [*range(1, len(params), 2), *range(0, len(params), 2)]
    each = cases.derive(ARCH, problem, [params[i] for i in order], sessions="each")
    assert [each[order.index(i)] for i in range(len(params))] == reference
    fresh = cases.derive_in_processes(ARCH, problem, [[item] for item in params], 4)
    assert [found[0] for found in fresh] == reference
