# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Only `Lowering/gir/st_contract.py` hands StinkyTofu a GIR frame contract (K4).

`install_contract` is where a contract's facts become `rocisa.GirFrameContract` calls, for the
recorder's `LegacyFrame` and for the loop model's `install_frame_contract` alike. Outside it, no
package module may name `GirFrameContract`, under any name, or call `setGirFrameContract`,
directly, as a bound method or through `getattr`. `_EXCEPTIONS` names the modules that still hand
over a contract of their own, and each of them must still do so.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_PACKAGE_DIR = Path(__file__).resolve().parents[3]
_HELPER = "Lowering/gir/st_contract.py"
_NAMES = frozenset({"GirFrameContract", "setGirFrameContract"})
#: Develop's GirContract.py orders the 3-LDS TDM kernels with a contract it builds itself, which
#: KernelWriter installs, until the GIR frame recorder takes those kernels over.
_EXCEPTIONS = {"GirContract.py": {"GirFrameContract"}, "KernelWriter.py": {"setGirFrameContract"}}


def _find_contract_uses(source: str) -> list[tuple[int, str]]:
    """`(lineno, name)` for every use of `GirFrameContract` or `setGirFrameContract` in `source`."""
    findings = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            findings += [(node.lineno, alias.name) for alias in node.names if alias.name in _NAMES]
        elif isinstance(node, ast.Name) and node.id in _NAMES:
            findings.append((node.lineno, node.id))
        elif isinstance(node, ast.Attribute) and node.attr in _NAMES:
            findings.append((node.lineno, node.attr))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "getattr" and len(node.args) >= 2 \
                and isinstance(node.args[1], ast.Constant) and node.args[1].value in _NAMES:
            findings.append((node.lineno, node.args[1].value))
    return sorted(set(findings))


@pytest.mark.parametrize("snippet, name", [
    ("stModule.setGirFrameContract(contract)", "setGirFrameContract"),
    ("install = stModule.setGirFrameContract\ninstall(contract)", "setGirFrameContract"),
    ("getattr(stModule, 'setGirFrameContract')(contract)", "setGirFrameContract"),
    ("contract = rocisa.GirFrameContract()", "GirFrameContract"),
    ("from rocisa import GirFrameContract", "GirFrameContract"),
    ("from rocisa import GirFrameContract as Contract\nContract()", "GirFrameContract"),
    ("getattr(rocisa, 'GirFrameContract')()", "GirFrameContract"),
])
def test_detects_contract_uses(snippet, name):
    assert name in {found for _, found in _find_contract_uses(snippet)}


@pytest.mark.parametrize("snippet", [
    "# stModule.setGirFrameContract(contract)\n",
    '"""Hand StinkyTofu a rocisa.GirFrameContract."""\n',
    "install_contract(stModule, generations=generations)\n",
    "install_frame_contract(prog, stModule)\n",
    "contract = parseGirFrameContract(text)\n",
])
def test_ignores_other_code(snippet):
    assert _find_contract_uses(snippet) == []


def test_the_package_hands_over_contracts_only_through_st_contract():
    offenders, used = [], {}
    for path in sorted(_PACKAGE_DIR.rglob("*.py")):
        rel = path.relative_to(_PACKAGE_DIR).as_posix()
        if rel.startswith("Tests/") or rel == _HELPER:
            continue
        for lineno, name in _find_contract_uses(path.read_text(encoding="utf-8")):
            if name in _EXCEPTIONS.get(rel, ()):
                used.setdefault(rel, set()).add(name)
            else:
                offenders.append(f"{rel}:{lineno}: {name}")
    assert offenders == [], "GIR frame contracts handed over outside %s:\n%s" % (
        _HELPER, "\n".join(offenders))
    assert used == _EXCEPTIONS, "exceptions no longer used: %s" % {
        rel: sorted(names - used.get(rel, set())) for rel, names in _EXCEPTIONS.items()
        if names - used.get(rel, set())}
