# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""geko --specialize diagnostics: shipped Stream-K support, non-matmul functions,
derivation errors and missing-TensileLite messages.

Pass/break pairs are recorded beside each case. Production paths are real.
"""

import sys

import pytest

from tests.specialize_test_support import (
    RECIPES, build_fixture, effective_solution, input_fixture, invoke, one_solution, row, specialize,
)
from tests.test_specialize_recipe_unit import command


# Pass: the shipped generator honours beta-off on the real Stream-K recipe.
# Break: withhold beta narrowing despite known support in the shipped generator.
@pytest.mark.usefixtures("tensilelite_sys_path")
def test_streamk_recipe_narrows_beta_with_shipped_generator(tmp_path, monkeypatch):
    result = specialize(tmp_path, [row("sk")], monkeypatch)
    assert result["code"] == 0 and result["refusals"] == []
    logic = one_solution(result)
    assert logic["ProblemType"]["UseBeta"] is False
    assert effective_solution(logic)["BespokeNarrowing"] is True
    assert not any(n["fact"] == "UseBeta" for n in result["manifest"]["calls"][0]["facts_not_applied"])


# Pass: a record whose function is not matmul is a route refusal that names the logged
# function and the accepted route; an unlogged function is a missing route fact.
# Break: read an unknown function as matmul, or refuse it without naming it.
@pytest.mark.usefixtures("tensilelite_sys_path")
@pytest.mark.parametrize("value,code", [
    ("extension_matmul", "route"), ("matmul_unknown", "route"), (None, "missing-generation-fact"),
], ids=["extension", "unknown", "not-logged"])
def test_non_matmul_function_is_refused_with_the_accepted_route(value, code, tmp_path, monkeypatch):
    record = row(call_count=7)
    if value is None:
        del record["function"]
    else:
        record["function"] = value
    result = specialize(tmp_path, [record, row(N=619, call_count=3)], monkeypatch)
    assert result["code"] == 1
    assert len(result["refusals"]) == 1 and len(result["logic"]) == 1
    entry = result["refusals"][0]
    assert entry["code"] == code and entry["call_count"] == 7
    assert "route" in entry["reason"]
    if value:
        assert value in entry["reason"] and "ordinary matmul API" in entry["reason"]
    else:
        assert "function is not logged" in entry["reason"]
    assert [c["call_count"] for c in result["manifest"]["calls"]] == [3]


# Pass: a TensileLite error names the stock recipe file, not the scratch file.
@pytest.mark.usefixtures("tensilelite_sys_path")
def test_derivation_error_names_the_recipe_source(tmp_path, monkeypatch):
    import tensilelite.LibraryIO as library_io

    def parse(path, *args, **kwargs):
        raise RuntimeError("synthetic TensileLite failure")

    monkeypatch.setattr(library_io, "parseLibraryLogicFile", parse)
    result = specialize(tmp_path, [row("f32", call_count=7)], monkeypatch)
    assert result["code"] == 1
    reason = result["refusals"][0]["reason"]
    assert RECIPES["f32"]["logic_file"].split("/")[-1] in reason
    assert "stock_" not in reason and "candidate.yaml" not in reason
    assert "synthetic TensileLite failure" in reason


# Pass: the missing-TensileLite diagnostic gives generic setup, no private names.
def test_tensilelite_import_error_is_generic(tmp_path, monkeypatch, capsys):
    build_fixture(tmp_path / "baseline")
    logs = input_fixture(tmp_path, [row()])
    monkeypatch.setitem(sys.modules, "tensilelite.LibraryIO", None)
    code = invoke(command(tmp_path, logs.parent, tmp_path / "out"), monkeypatch)
    text = capsys.readouterr().err
    assert code == 2
    # The whole diagnostic is the public setup text: nothing else (no path, host or project name).
    assert text == ("geko --specialize: usage: TensileLite is not importable (import of tensilelite.LibraryIO "
                    "halted; None in sys.modules); put the source checkout's projects/hipblaslt/tensilelite "
                    "directory and its built rocisa package on PYTHONPATH (see the README, Specialize setup)\n")
