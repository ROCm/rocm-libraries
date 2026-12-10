# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tier of each public name of the atom modules (AICK-3607, F11).

`atom_tiers.json` gives each public name one tier (`hardware`, `schedule`, `pattern`, `tool`, `value`)
and a reason. `tiling_atoms_api.md` section 13 gives the tiers and the admission rule. This test checks:

1. Each public name has a tier and a reason. A new name without a tier fails.
2. No entry names a removed name.
3. A `tool` or `value` name calls no builder op: it emits no IR.
4. A `pattern` name calls only arithmetic builder ops: no memory, cross-lane, MMA, sync or schedule op,
   and no approximate math. An entry with `exception` is exempt; the exception text gives the reason.

The op scan reads the source of each name and collects the calls `b.<op>(...)`. It does not follow
calls into other names: a `pattern` that calls an atom method is correct.
"""

from __future__ import annotations

import ast
import collections
import importlib
import inspect
import json
import pathlib
import textwrap

from .test_atom_api_frozen import MODULES, current_api

TIERS_FILE = pathlib.Path(__file__).with_name("atom_tiers.json")
TIERS = ("hardware", "schedule", "pattern", "tool", "value")
ATOM_TIERS = ("hardware", "schedule")

# Builder ops that express the algorithm or the integer address math. The compiler picks the
# instruction. Every op outside this set is a machine decision.
ARITHMETIC = {
    "add", "sub", "mul", "div", "mod", "shl", "xor", "land", "smin",
    "const_i32", "const_i64", "const_f32", "select",
    "cmp_lt", "cmp_le", "cmp_ge", "cmp_ne", "fcmp",
    "fadd", "fsub", "fmul", "fma", "fmax", "fneg", "rcp", "exp2", "tanh",
    "vec_extract", "vec_pack", "vec_concat", "vec_bitcast", "bitcast", "zext", "sext",
    "cast_to_f32", "cast_f32_to", "vec_cast_f32_to", "zero_vec",
    "scf_for_iter", "scf_yield", "scf_if",
}  # fmt: skip


def _public_names() -> dict:
    out = {}
    for mod_name, entry in current_api().items():
        mod = importlib.import_module(f"rocke.tiling.{mod_name}")
        for name in entry:
            out[f"{mod_name}.{name}"] = getattr(mod, name)
    return out


def builder_ops(obj) -> set:
    """The `b.<op>` calls in the source of `obj`."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(obj)))
    except (OSError, TypeError):
        return set()
    return {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "b"
    }


def _tiers() -> dict:
    return json.loads(TIERS_FILE.read_text())["names"]


def test_every_public_name_has_a_tier():
    names, tiers = _public_names(), _tiers()
    missing = sorted(k for k in names if k not in tiers)
    stale = sorted(k for k in tiers if k not in names)
    assert not missing and not stale, {"no tier": missing, "not public": stale}
    bad = {
        k: v for k, v in tiers.items() if v["tier"] not in TIERS or not v.get("reason")
    }
    assert not bad, bad


def test_tool_and_value_names_emit_no_ir():
    names, tiers = _public_names(), _tiers()
    emit = {
        k: sorted(builder_ops(names[k]))
        for k, v in tiers.items()
        if v["tier"] in ("tool", "value") and builder_ops(names[k])
    }
    assert not emit, emit


def test_pattern_names_call_only_arithmetic():
    names, tiers = _public_names(), _tiers()
    machine = {}
    for k, v in tiers.items():
        if v["tier"] != "pattern":
            continue
        ops = sorted(builder_ops(names[k]) - ARITHMETIC)
        if ops and not v.get("exception"):
            machine[k] = ops
        if not ops and v.get("exception"):
            machine[k] = "exception listed, but no machine op: remove it"
    assert not machine, machine


def test_the_op_scan_sees_machine_ops():
    names = _public_names()
    assert "mma" in builder_ops(names["mma_atom.MmaAtom"])
    assert "s_setprio" in builder_ops(names["sync.priority"])
    assert builder_ops(names["sync.priority"]) - ARITHMETIC


def test_modules_match_the_api_snapshot():
    assert set(MODULES) == {k.split(".")[0] for k in _tiers()}


def atom_count_per_family() -> dict:
    """`{family: {tier: count}}`. Only `hardware` and `schedule` names count as atoms."""
    out = collections.defaultdict(collections.Counter)
    for v in _tiers().values():
        out[v["family"]][v["tier"]] += 1
    return {f: dict(c) for f, c in out.items()}
