# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ..parameters import SCHEMA, TABLE, tunable_parameter, tunable_parameters


def test_table_lists_split_and_mapping():
    parameters = tunable_parameters()
    assert list(parameters) == ["GlobalSplitU", "WorkGroupMapping"]
    split = parameters["GlobalSplitU"]
    assert (split.label, split.cache_column, split.bench_option) == ("GSU", "gsu", "--splitk")
    assert (split.neutral, split.alternative, split.automatic) == (1, 2, -1)
    assert split.automatic_resolver == "auto_gsu"
    assert split.blocked_by == {"problem_type": ("GroupedGemm",)}
    assert split.runtime["problem_setter"] == "setGSU"
    mapping = tunable_parameter("WorkGroupMapping")
    assert (mapping.label, mapping.automatic, mapping.directional) == ("WGM", 0, False)
    assert mapping.automatic_resolver is None
    assert mapping.blocked_by == {"internal_support": ("useSFC",)}


def test_edit_direction():
    split = tunable_parameter("GlobalSplitU")
    assert split.direction(4, 1) == "removal"
    assert split.direction(1, 2) == "addition"
    assert split.direction(4, 2) == "change"
    assert tunable_parameter("WorkGroupMapping").direction(8, 1) == "change"
    with pytest.raises(ValueError, match="does not change"):
        split.direction(2, 2)


def test_override_range():
    split = tunable_parameter("GlobalSplitU")
    assert split.accepts(1) and split.accepts(255)
    assert not any(split.accepts(value) for value in (0, 256, -1, 2.0, True, "2"))


def test_unknown_parameter_names_supported_ones():
    with pytest.raises(ValueError, match="GlobalSplitU, WorkGroupMapping"):
        tunable_parameter("StaggerU")


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda entry: entry.pop("cache_column"), "Incomplete"),
        (lambda entry: entry.update(range=[True, 255]), "must be integers"),
        (lambda entry: entry.update(range=[0, 255]), "invalid override range"),
        (lambda entry: entry.update(alternative=1), "alternative"),
        (lambda entry: entry.update(automatic=3), "automatic"),
        (lambda entry: entry.update(automatic_resolver=""), "automatic_resolver must be"),
        (lambda entry: entry.update(automatic_resolver=[]), "automatic_resolver must be"),
        (lambda entry: entry.update(automatic=None), "requires an automatic value"),
        (lambda entry: entry.update(blocked_by={"unknown": []}), "blocked_by"),
        (lambda entry: entry.update(blocked_by={"internal_support": "useSFC"}), "list of flag"),
        (lambda entry: entry.update(blocked_by={"problem_type": [False]}), "list of flag"),
        (lambda entry: entry.update(directional="yes"), "directional"),
        (lambda entry: entry.update(label=""), "non-empty"),
    ],
)
def test_invalid_entries_are_rejected(tmp_path, change, message):
    document = json.loads(TABLE.read_text())
    change(document["parameters"][0])
    table = tmp_path / "table.json"
    table.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=message):
        tunable_parameters(table)


def test_duplicates_and_schema_are_rejected(tmp_path):
    document = json.loads(TABLE.read_text())
    document["parameters"][1]["cache_column"] = "gsu"
    table = tmp_path / "table.json"
    table.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="duplicate cache_column"):
        tunable_parameters(table)
    table.write_text(json.dumps(dict(document, schema="other/1")))
    with pytest.raises(ValueError, match=SCHEMA):
        tunable_parameters(table)
    for entries, reason in (([], "lists no parameters"), ([None], "must be a JSON object")):
        table.write_text(json.dumps(dict(document, parameters=entries)))
        with pytest.raises(ValueError, match=reason):
            tunable_parameters(table)


def test_table_import_does_not_load_the_generator():
    root = Path(__file__).resolve().parents[3]
    probe = (
        "import sys; from tensilelite.Kintsugi.parameters import tunable_parameters; "
        "tunable_parameters(); "
        "print(sorted(name for name in sys.modules if name.split('.')[0] in "
        "('rocisa', 'yaml', 'origami') "
        "or name.startswith(('tensilelite.SolutionStructs', 'tensilelite.Contractions'))))"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-c", probe],
        cwd=root,
        env={"PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "[]"


def test_utility_install_needs_only_loader_and_table(tmp_path):
    package = tmp_path / "tensilelite" / "Kintsugi"
    package.mkdir(parents=True)
    for source in (TABLE, TABLE.with_name("parameters.py")):
        shutil.copy(source, package)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-S",
            "-c",
            "from tensilelite.Kintsugi.parameters import tunable_parameters; "
            "print(list(tunable_parameters()))",
        ],
        cwd=tmp_path,
        env={"PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(list(tunable_parameters()))
