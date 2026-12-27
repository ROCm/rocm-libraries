# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""geko --specialize resilience: call aggregation and isolated derivation errors.

Injected failures sit at the external TensileLite parser boundary; successful
calls still use real recipe confirmation, derivation, naming and output writes.
"""
from pathlib import Path

import pytest
import yaml

from geko.specialize import calls
from tests.specialize_test_support import DATA, RECIPES, row, specialize, write_rows


# Pass: all printed NaN signs canonicalize for activation identity only, while
# signed infinities and unrelated finite facts stay distinct. Break: text-only
# NaN keys or float NaN equality inserts one row for each observation.
@pytest.mark.parametrize("argument", ["activation_arg0", "activation_arg1"])
def test_nonfinite_activation_arguments_aggregate_without_merging_infinity_signs(argument, tmp_path):
    values = [("nan", 2), ("-nan", 3), ("nan", 5),
              ("inf", 7), ("inf", 11), ("-inf", 13), ("-inf", 17)]
    trace = write_rows(tmp_path / "hipblaslt_101.log", [row(**{argument: v, "call_count": n}) for v, n in values])
    table = calls.load_calls(trace)
    assert len(table) == 3, "NaN is one activation-argument identity; +inf and -inf remain separate"
    assert sorted(entry.call_count for entry in table.values()) == [10, 18, 30]
    assert all(sum(entry.observations.values()) == entry.call_count for entry in table.values())
    assert all(sum(entry.sources.values()) == entry.call_count for entry in table.values())


# Pass: convert any target RuntimeError into a per-call refusal with its original
# text, preserving successful real calls. Break: re-raise all errors except the
# old assertion-contradiction special case, or catch once around the whole run.
@pytest.mark.usefixtures("tensilelite_sys_path")
@pytest.mark.parametrize("stage", ["stock", "bespoke"])
def test_tensile_runtime_error_refuses_only_the_affected_call(stage, tmp_path, monkeypatch):
    import tensilelite.LibraryIO as library_io

    records = [row(call_count=3), row("f32", call_count=7), row(N=620, call_count=5)]
    control = specialize(tmp_path / "control", records, monkeypatch)
    assert control["code"] == 0
    assert len(control["manifest"]["calls"]) == 3
    target = yaml.safe_load((DATA / "stock" / RECIPES["f32"]["logic_file"]).read_text())["Solutions"][0]["SolutionIndex"]
    original = library_io.parseLibraryLogicFile

    def parse(path, *args, **kwargs):
        logic = yaml.safe_load(Path(path).read_text())
        solution = logic["Solutions"][0]
        is_bespoke = solution.get("BespokeNarrowing", False)
        if solution["SolutionIndex"] == target and is_bespoke == (stage == "bespoke"):
            raise RuntimeError("unsupported synthetic derivation feature")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(library_io, "parseLibraryLogicFile", parse)
    escaped = None
    result = None
    try:
        result = specialize(tmp_path / "failure", records, monkeypatch)
    except RuntimeError as exc:
        escaped = str(exc)
    assert escaped is None, f"TensileLite RuntimeError escaped instead of refusing one call: {escaped}"
    assert result["code"] == 1
    assert len(result["refusals"]) == 1
    assert result["refusals"][0]["call_count"] == 7
    assert "unsupported synthetic derivation feature" in result["refusals"][0]["reason"]
    assert sorted(call["call_count"] for call in result["manifest"]["calls"]) == [3, 5]
    assert len(result["logic"]) == 2


