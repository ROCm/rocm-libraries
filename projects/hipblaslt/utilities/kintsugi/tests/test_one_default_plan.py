# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A plan made from the default methodology when the client's default request cannot be read,
or is another one than the shipped values; CPU fakes only, under a library-free session guard."""

import pytest
from kintsugi.advisor.zeroshot import conditions

from .test_conditions import REAL_TEXT, _patched
from .test_default_conditions import LEFT, _planned, _rows_of
from .test_mechanized import LABEL, session_guard  # noqa: F401 - the session fixture

SIZE = ": 128 * 1024 * 1024)"  # the end of the client's default of --workspace


@pytest.fixture(autouse=True)
def _fresh_sources():
    conditions.clear_cache()
    yield
    conditions.clear_cache()


def _client(monkeypatch, new):
    """Serve the client's option table with the end of its workspace default replaced, or,
    for text that starts on a new line, with that text added at its end."""
    assert REAL_TEXT("bench").count(SIZE) == 1
    if new.startswith("\n"):
        _patched(monkeypatch, {"bench": lambda text: text + new})
    else:
        _patched(monkeypatch, {"bench": lambda text: text.replace(SIZE, new)})


# The tests carry the generator mark because, as in test_default_conditions.py, a plan made
# from the default names its types from TensileLite's table of problem types.


@pytest.mark.generator
@pytest.mark.parametrize(
    "written",
    [
        ": defaultWorkspace)",  # no number
        ": 128 * 1024 * 1024)->default_value (4096)",  # a later default the reader skips
        # the option declared again, in a second group
        "\n    more.add_options ( )\n"
        '        ("workspace", value<size_t>(&other)->default_value(4096), "second");\n',
    ],
)
def test_a_plan_says_that_it_cannot_read_the_clients_default(tmp_path, monkeypatch, written):
    """Whether the shipped values are the client's default request is then unknown, so nothing
    is taken as left to the base cases, and the plan is diagnostic for that reason."""
    _client(monkeypatch, written)
    _, _, _, plan, document = _planned(tmp_path, monkeypatch)
    reason = "clients/bench/src/client.cpp: the default of --workspace changed"
    assert plan["label"] == "diagnostic"
    assert f"conditions: the catalog is unavailable: {reason}" in plan["diagnostic_reasons"]
    catalog = document["conditions"]
    assert (catalog["status"], catalog["reason"]) == ("unavailable", reason)
    assert not [entry for entry in document["steps"]["timing"] if entry.get("condition")]


@pytest.mark.generator
def test_a_shipped_value_that_is_not_the_clients_default_is_not_left_to_the_base_cases(
    tmp_path, monkeypatch
):
    """The same library and document as the plan that excludes the workspace condition
    (``test_the_default_leaves_a_split_kernel_the_benchs_own_workspace``), with a client whose
    default workspace is another size. The base cases then do not time the shipped value."""
    split = [{"GlobalSplitU": -1, "_WorkspaceSizePerElemC": 4}, {}]
    libraries = {(LABEL, "NT"): {"solutions": split}}
    _client(monkeypatch, ": 64 * 1024 * 1024)")
    _, _, _, plan, document = _planned(tmp_path, monkeypatch, libraries=libraries)
    row = _rows_of(document, "NT")["workspace"]
    assert row["status"] == "planned" and LEFT not in row.get("reason", "")
    # it gets no case, because the shipped size is no workspace below the runtime's cap, and
    # the plan names that
    assert row["cases"] == 0 and row["not_timed_because"]
    below = "workspace_bytes is 134217728: it must be below the cap"
    assert all(below in reason for reason in row["not_timed_because"]), row["not_timed_because"]
    assert plan["label"] == "diagnostic"
    for reason in row["not_timed_because"]:
        assert f"methodology: workspace: {reason}" in plan["diagnostic_reasons"]
    assert not [
        entry for entry in document["steps"]["timing"] if entry.get("condition") == "workspace"
    ]
    # the other parameters are still the client's default request
    for name in ("padded_leading_dimensions", "alpha_host_scalar"):
        left = _rows_of(document, "NT")[name]
        assert left["status"] == "excluded" and LEFT in left["reason"]
