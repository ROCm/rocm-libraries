# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The ActivationCalls build option.

A kernel that fuses every activation type emits, per store path, one store loop for each
type. With the option, each store path has a store loop that calls the activation and a
store loop without activation, which the kernel takes for type none.
"""

import os
import re

import pytest

from codegen_harness import emit_kernels_from_logic

pytestmark = pytest.mark.unit

# gfx950 HSS with bias and ActivationType hipblaslt_all; its solution leaves ActivationFuncCall off.
_LOGIC = os.path.join(os.path.dirname(__file__), "characterization", "_codegen", "data", "gfx950", "HSS.yaml")

_LABEL = re.compile(r"^(label_\w+):", re.M)


def _emit(monkeypatch, calls):
    from tensilelite.Common.GlobalParameters import globalParameters

    monkeypatch.setitem(globalParameters, "ActivationCalls", calls)
    (name, asm, err), = emit_kernels_from_logic(_LOGIC, canonical=False, limit=1)
    assert err == 0
    return name, asm


def _regions(asm, prefix):
    """Text from each store-loop label of the prefix up to the next activation-loop label."""
    starts = [(m.start(), m.group(1)) for m in _LABEL.finditer(asm)]
    out = {}
    for i, (pos, label) in enumerate(starts):
        if not re.fullmatch(r"label_%s(_Beta)?(_\d+)?" % prefix, label):
            continue
        end = next((p for p, l in starts[i + 1:] if re.fullmatch(r"label_Activation_[A-Za-z]+(_Beta)?(_\d+)?", l)),
                   len(asm))
        out[label] = asm[pos:end]
    return out


def _instructions(text):
    lines = (l.split("//")[0].strip() for l in text.splitlines())
    return [l for l in lines if l and not l.startswith(".") and not _LABEL.match(l)]


def _symbol(asm):
    return re.search(r"^\.amdhsa_kernel (\S+)", asm, re.M).group(1)


def _canonical_store_loop(text):
    """Instructions with scalar register numbers and label names replaced, branches dropped."""
    out = []
    for line in _instructions(text):
        if re.match(r"s_(branch|setpc_b64|getpc_b64)\b", line) or re.search(r"\blabel_\w+", line):
            continue
        out.append(re.sub(r"\bs\[?\d+(:\d+)?\]?", "s", line))
    return out


def test_default_emits_a_store_loop_per_activation(monkeypatch):
    _, asm = _emit(monkeypatch, False)
    assert _regions(asm, "Activation_Gelu") and _regions(asm, "Activation_None")
    assert not _regions(asm, "Activation_Call")
    assert "s_swappc_b64" not in asm


def test_calls_keep_type_none_inline(monkeypatch):
    defaultName, defaultAsm = _emit(monkeypatch, False)
    name, asm = _emit(monkeypatch, True)
    # The option changes how activations are applied, not which kernel this is: the
    # library looks the kernel up by this name.
    assert name == defaultName
    assert _symbol(asm) == _symbol(defaultAsm)
    assert len(_instructions(asm)) < len(_instructions(defaultAsm))

    callLoops = _regions(asm, "Activation_Call")
    noneLoops = _regions(asm, "Activation_None")
    assert callLoops and len(callLoops) == len(noneLoops)
    assert not _regions(asm, "Activation_Gelu")
    for loop in callLoops.values():
        assert "s_swappc_b64" in loop
    for loop in noneLoops.values():
        assert "s_swappc_b64" not in loop

    # Each store path tests for type none and otherwise falls through to its call loop.
    for label in callLoops:
        before = asm[:asm.index("\n" + label + ":")].splitlines()[-4:]
        assert any("activationType == 0" in line for line in before), before
        assert re.search(r"\blabel_Activation_None", before[-1]), before

    # The none loop runs the instructions of the default build's none loop.
    defaultNone = [_canonical_store_loop(t) for t in _regions(defaultAsm, "Activation_None").values()]
    callsNone = [_canonical_store_loop(t) for t in noneLoops.values()]
    assert sorted(callsNone) == sorted(defaultNone)
