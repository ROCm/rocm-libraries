# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""An MX record of the coverage cache is read only for the data type its cases are of.

``mx._load`` takes a record by its schema, its key and the type its header names. Every type
of an architecture has the same key, and each row of a record names its case, which names
its type. A record that holds another type's cases under this type's file name and header
is a miss. Read as a hit, a job of this type would plan the other type's MX libraries and
leave out its own. The probes are the stand-ins of ``test_mx_command``; the cases are
TensileLite's catalog, so the tests need the generator. CPU only.
"""

import json
from types import SimpleNamespace

import pytest
from kintsugi.advisor.zeroshot import coverage, mx

from .advisor_cases import needs_generator
from .test_mx_command import ARCH, F8, FP4, PRE, probes, verdict  # noqa: F401 - the fixture

# What the generation stage of a served case holds for the plan of its library.
KERNEL = {
    "instruction": [16, 16, 128, 1],
    "pins": {"UseSubtileImpl": True},
    "probe": {"wt0": 4},
    "lattice": {"m": 1, "n": 1, "k": 32},
}


def served(label):
    """A scaled case of ``label`` and the answer of a probe that serves it with a kernel."""
    case = mx.Case(label, "TN", PRE, PRE, mx.COLUMN, mx.COLUMN)
    answer = verdict(case)
    passed = {"status": "pass", "reason": "", "kernel": KERNEL}
    answer["stages"] = dict(answer["stages"], generation=passed)
    return case, answer


def records(cache):
    """``{type: (path, record)}`` of the MX records in ``cache``, by the type each names."""
    found = {}
    for path in sorted(cache.glob("mx-*.json")):
        record = json.loads(path.read_text())
        found[record["label"]] = (path, record)
    return found


@pytest.fixture
def listed(probes, tmp_path, monkeypatch):  # noqa: F811 - the fixture
    """Two types with one served case each, listed once into a cache.

    ``case`` and ``first`` hold each type's case and what the listing gave, ``stored`` its
    record and where it is, ``probed`` every case probed so far, and ``later()`` forgets what
    this process listed, as a later process has listed nothing."""
    cases = dict(served(label) for label in (F8, FP4))
    probes.answers.update(cases)
    coverage.set_cache_dir(tmp_path)
    state = SimpleNamespace(
        case={case.label: case for case in cases},
        first=mx.matrix(ARCH, only=[F8, FP4]),
        stored=records(tmp_path),
        probed=probes.probed,
        later=lambda: monkeypatch.setattr(mx, "_MATRIX", {}),
    )
    assert state.probed == [state.case[F8], state.case[FP4]] and set(state.stored) == {F8, FP4}
    # Untouched, each record is a hit, so a later process probes nothing.
    state.later()
    assert mx.matrix(ARCH, only=[F8, FP4]) == state.first and len(state.probed) == 2
    return state


@needs_generator
@pytest.mark.parametrize(
    "own, other", [(FP4, F8), (F8, FP4)], ids=["f8-filed-as-fp4", "fp4-filed-as-f8"]
)
def test_a_record_that_holds_another_types_cases_is_probed_again_and_replaced(listed, own, other):
    path, record = listed.stored[own]
    # The other type's record under this type's file name, its header naming this type.
    path.write_text(json.dumps(dict(listed.stored[other][1], label=own)))
    listed.later()
    found = mx.matrix(ARCH, only=[own])
    assert [row["type"] for row in found[own][0]] == [own]
    assert found == {own: listed.first[own]}
    # A job of this type plans the MX library of its own case, not of the other type's.
    assert [plan["case"] for plan in mx.plans(found, [own])] == [mx.case_id(listed.case[own])]
    # The type was probed again, and its record is its own again.
    assert listed.probed[2:] == [listed.case[own]]
    assert json.loads(path.read_text()) == record


@needs_generator
@pytest.mark.parametrize("where", ["last", "first"])
def test_a_record_with_a_case_of_another_type_among_its_own_is_probed_again(listed, where):
    path, record = listed.stored[F8]
    # Each record holds one row, whose evidence is the first of the record's table.
    own, other = record["rows"], listed.stored[FP4][1]["rows"]
    mixed = dict(record, rows=own + other if where == "last" else other + own)
    path.write_text(json.dumps(mixed))
    listed.later()
    found = mx.matrix(ARCH, only=[F8])
    assert [row["type"] for row in found[F8][0]] == [F8]
    assert found == {F8: listed.first[F8]} and listed.probed[2:] == [listed.case[F8]]
    assert json.loads(path.read_text()) == record
