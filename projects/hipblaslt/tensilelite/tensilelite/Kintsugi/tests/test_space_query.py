# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Moves, slices and "why absent", answered by the isolated oracle from one base witness."""

import json
import random
import statistics
import subprocess
import sys
import time
from copy import deepcopy

import pytest
import yaml

from .. import plan_structure
from ..space import parity, query
from ..space.activate import activation
from ..space.query import Oracle, moves, slice_query, why
from ..space.schema import (
    REQUEST_STATES,
    SpaceError,
    SupportIndex,
    bindings_digest,
    classify,
    content_hash,
    delta_triples,
    identity,
    slot_bindings,
    support,
    untyped,
    validate,
    validate_query,
    value_key,
    witness_rows,
)
from ..structure import MI_FAMILY, Incumbent, Library, _differs, stored_solutions
from .space_cases import ARCHITECTURES, FIXTURES, GRID, PACKAGE, SHIPPED_SAMPLES, shipped, space_cli

LDS = "Kernel Uses 148992 > 65536 bytes of LDS"


@pytest.fixture(scope="module")
def oracle():
    return Oracle.open(FIXTURES / "gfx942.yaml", 0)


def result_witness(section, slot: int, delta) -> str:
    """The identifier of a query result, the base slot's bindings with ``delta`` applied."""
    found = slot_bindings(section, slot)
    found.update(delta_triples(delta))
    return bindings_digest(section["context"]["id"], found)


# A star's latency is judged on every cold sample. All are kept, and their median must be
# within the budget. The statistic and the number of samples are fixed in advance.
STAR_SAMPLES = 3
STAR_SECONDS = 5.0


def cold_star(arch: str) -> tuple:
    """One cold star, with a fresh oracle, an empty cache, and the wall-clock time of the star."""
    kernel = Oracle.open(FIXTURES / f"{arch}.yaml", 0)
    query.cache_clear()
    started = time.perf_counter()
    record = moves(kernel)
    return kernel, record, time.perf_counter() - started


@pytest.fixture(scope="module")
def stars():
    """The default star of each fixture, asked once with an empty cache, and its wall time."""
    return {arch: cold_star(arch) for arch in ARCHITECTURES}


def fresh(path, slot=0) -> Incumbent:
    """An incumbent that shares no library and no cache with any oracle."""
    act = activation(path)
    entries, defaults, _ = stored_solutions(path)
    library = Library(path, act.logic.solutions)
    return Incumbent(library, act.logic.solutions[slot], slot, entries[slot], defaults)


# The oracle ---------------------------------------------------------------------------


def test_the_isolated_base_is_the_witness_the_whole_file_derived(stars):
    for arch, (kernel, record, _) in stars.items():
        assert kernel.isolated, arch
        assert record["base"] == {"witness": kernel.base, "slot": 0, "isolated": True}


@pytest.mark.parametrize("name", sorted(SHIPPED_SAMPLES))
def test_shipped_bases_load_alone_as_in_their_file(name):
    act = activation(shipped(SHIPPED_SAMPLES[name]))
    states = witness_rows(act.document["witnesses"][0])
    accepted = [row["slot"] for row in states if row["state"] == "accepted"]
    if not accepted:  # every kernel of the file bypasses its checks, so none is a base
        with pytest.raises(ValueError, match="declaration with no moves"):
            Oracle(act, states[0]["slot"])
        return
    assert Oracle(act, accepted[0]).isolated, name


@pytest.mark.parametrize(
    "request_",
    [
        {"NoReject": True},
        {"PrefetchGlobalRead": 3, "NoReject": True},
        {"CustomKernelName": "handwritten"},
        {"CustomKernel": {"name": "handwritten"}, "DepthU": 32},
    ],
)
def test_bypassed_and_handwritten_candidates_are_indeterminate(oracle, request_):
    record = oracle.ask(request_)
    assert record["state"] == "indeterminate" and record["cause"]
    assert record["move"] is None and record["released"] is None and record["result"] is None


def test_the_candidate_must_pass_the_checks_the_incumbent_passed(oracle, monkeypatch):
    """A candidate that derives with NoReject set, whatever was asked, certifies nothing."""
    kernel = fresh(FIXTURES / "gfx942.yaml")
    load = kernel.library.load

    def carries(entry):
        solution = load(entry)
        solution["NoReject"] = True
        return solution

    monkeypatch.setattr(kernel.library, "load", carries)
    answer = kernel.answer({"DepthU": 32})
    assert classify(answer.fixed) == "indeterminate"
    assert answer.fixed["indeterminate"] == "NoReject suppresses the candidate's legality checks"


def test_fixed_and_released_answers_are_kept_apart(oracle):
    """MIWaveTile [2, 8] is refused fixed and accepted with VectorWidthA released to 2."""
    record = oracle.ask({"MIWaveTile": [2, 8]})
    assert record["state"] == "refused"
    assert record["reasons"] == ["MIWaveTile0(2) should be multiple of VectorWidthA(4)"]
    released = record["released"]
    assert released["state"] == "accepted"
    assert released["closure"]["solution/VectorWidthA"] == [4, 2]
    move = record["move"]
    assert move["mode"] == "released" and move["result"] == released["result"]
    assert move["closure"] == released["closure"] and move["kernel_changed"] is True
    # Pinning the companion asks the fixed request only, with no release, and it stays refused.
    pinned = oracle.ask({"MIWaveTile": [2, 8], "VectorWidthA": 4})
    assert pinned["state"] == "refused" and pinned["released"] is None and pinned["move"] is None
    # Without release, the oracle answers the fixed request alone.
    answer = oracle.incumbent.answer({"MIWaveTile": [2, 8]}, release=False)
    assert answer.released is None and classify(answer.fixed) == "refused"


def test_the_positive_and_negative_cases_of_the_planner_hold(oracle):
    lds = oracle.ask({"PrefetchGlobalRead": 3})
    assert lds["state"] == "refused" and lds["reasons"] == [LDS]
    assert lds["lds"] == {"used": 148992, "limit": 65536} and lds["released"] is None
    automatic = oracle.ask({"1LDSBuffer": -1})
    assert automatic["state"] == "normalized" and automatic["move"] is None
    assert automatic["effective"] == {"solution/1LDSBuffer": 1}
    # This is the same kernel, asked for another way. A witness also binds the requested value.
    assert automatic["result"] != oracle.base
    depth = oracle.ask({"DepthU": 32})
    assert depth["state"] == "accepted" and depth["move"]["mode"] == "fixed"


def test_companions_are_searched_lazily_and_never_free_the_mi_family():
    kernel = fresh(FIXTURES / "gfx942.yaml")
    assert "companions" not in kernel.__dict__
    kernel.answer({"DepthU": 32})  # accepted fixed, so no release is needed
    assert "companions" not in kernel.__dict__
    kernel.answer({"MIWaveTile": [2, 8]})
    assert "companions" in kernel.__dict__
    assert kernel.companions and not set(kernel.companions) & MI_FAMILY
    assert {"MIWaveTile", "MIWaveGroup", "MatrixInstruction", "WorkGroup"} <= MI_FAMILY


def test_a_value_of_the_wrong_type_is_refused_with_its_mismatch_kept(oracle):
    record = why(oracle, {"BufferLoad": 1})
    assert record["state"] == "refused" and record["domain"]["retyped"] == ["solution/BufferLoad"]
    assert record["type_mismatches"] == ["TensileLite expects bool for BufferLoad, not int 1"]
    assert record["reasons"] == record["type_mismatches"]
    assert oracle.ask({"BufferLoad": True})["type_mismatches"] == []


def test_an_exception_is_indeterminate_and_a_raised_refusal_names_its_rule(oracle, monkeypatch):
    divided = oracle.ask({"NumLoadsCoalescedA": 0})
    assert divided["state"] == "indeterminate" and "ZeroDivisionError" in divided["cause"]
    assert divided["rules"] == []
    policy = why(oracle, {"StreamKAtomic": 1})
    assert policy["state"] == "refused" and policy["cause"] is None
    assert policy["reasons"][0].startswith("UnsupportedExecutionPolicy: StreamKAtomic requires")
    ((rule,),) = [entry["rules"] for entry in policy["rules"]]
    assert rule["kind"] == "raise" and rule["module"] == "ExecutionPolicy.py"

    kernel = Oracle.open(FIXTURES / "gfx942.yaml", 0)

    def fail(*args, **kwargs):
        raise RuntimeError("the compiler is missing")

    monkeypatch.setattr(kernel.incumbent, "answer", fail)
    record = kernel.ask({"DepthU": 16})
    assert record["state"] == "indeterminate" and "compiler is missing" in record["cause"]


def test_why_names_the_rule_that_refused(oracle):
    record = why(oracle, {"PrefetchGlobalRead": 3})
    assert record["kind"] == "why" and record["state"] == "refused"
    ((entry,),) = [record["rules"]]
    assert entry["reason"] == LDS
    (rule,) = entry["rules"]
    assert rule["kind"] == "reject" and rule["function"] == "depthUIteration"
    assert "bytes of LDS" in rule["message"] and rule["module"] == "SolutionStructs/Solution.py"
    assert record["support"]["witnesses"] == 0  # no stored kernel of the file holds it
    validate_query(record)


def test_why_of_an_unregistered_value_asks_nothing(oracle, monkeypatch):
    monkeypatch.setattr(oracle, "ask", lambda *args, **kwargs: pytest.fail("asked"))
    record = why(oracle, {"1LDSBuffer": 2})
    assert record["state"] == "unprobed" and record["domain"]["outside"] == ["solution/1LDSBuffer"]
    assert "not refused" in record["cause"]


def test_why_counts_the_stored_witnesses_that_bind_the_request(oracle):
    record = why(oracle, {"DepthU": 64})
    assert record["state"] == "accepted" and record["result"] == oracle.base
    assert 0 in record["support"]["slots"] and record["support"]["witnesses"] >= 1


def test_a_request_names_stored_inputs_only(oracle):
    with pytest.raises(ValueError, match="pins at least one"):
        oracle.request({})
    with pytest.raises(ValueError, match="unknown patch operation 'unset'"):
        oracle.apply([{"op": "unset", "key": "DepthU"}])
    for name in ("problem/DataType", "NoSuchName", "derived/LdsNumBytes", "mi/DepthU"):
        with pytest.raises(ValueError):
            oracle.request({name: 1})
    assert oracle.request({"solution/DepthU": 32, "mi/MIWaveTile": [2, 8]}) == {
        "DepthU": 32,
        "MIWaveTile": [2, 8],
    }
    with pytest.raises(ValueError, match="pinned twice"):
        oracle.request({"DepthU": 32, "solution/DepthU": 64})


def test_an_unchecked_slot_has_no_oracle():
    from .space_cases import BYPASS, BYPASS_SLOT

    act = activation(shipped(BYPASS))
    with pytest.raises(ValueError, match="declaration with no moves"):
        Oracle(act, BYPASS_SLOT)


@pytest.mark.parametrize(
    "command, options, message",
    [
        ("light", {}, "unknown query"),
        ("moves", {"assignments": ["DepthU=32"]}, "moves takes no --set"),
        ("why", {"assignments": ["DepthU=32", "DepthU=64"]}, "DepthU is set twice"),
        ("slice", {}, "one to three --fields"),
        ("slice", {"fields": ["DepthU"], "values": ["32"]}, "expected NAME=VALUES"),
        ("slice", {"fields": ["DepthU"], "values": ["DepthU=[32"]}, "expected a JSON list"),
    ],
)
def test_query_rejects_ambiguous_or_missing_inputs(logic_file, command, options, message):
    with pytest.raises(ValueError, match=message):
        query.run(command, logic_file, 0, **options)


# The cache ----------------------------------------------------------------------------


def test_answers_are_cached_by_context_and_full_request(oracle):
    query.cache_clear()
    first = oracle.ask({"DepthU": 32})
    assert query.cache_stats() == {"hits": 0, "misses": 1, "size": 1}
    assert oracle.ask({"DepthU": 32}) == first
    assert query.cache_stats()["hits"] == 1
    # True is not 1, so a typed request is another key.
    oracle.ask({"BufferLoad": True})
    oracle.ask({"BufferLoad": 1})
    assert query.cache_stats()["misses"] == 3
    # The same request of another file, or of another kernel, is another request.
    assert query.cache_stats()["misses"] == 3
    other = Oracle.open(FIXTURES / "gfx950.yaml", 0)
    assert other.key({"DepthU": 32}, True) != oracle.key({"DepthU": 32}, True)
    second = Oracle(oracle.activation, 1)
    assert second.input != oracle.input
    assert second.key({"DepthU": 32}, True) != oracle.key({"DepthU": 32}, True)
    assert oracle.key({"DepthU": 32}, True) != oracle.key({"DepthU": 32}, False)
    # A cached answer is a copy, so changing it changes nothing cached.
    first["state"] = "changed"
    assert oracle.ask({"DepthU": 32})["state"] == "accepted"


def test_a_cached_star_equals_an_uncached_one(stars):
    """The second sweep is answered from the cache, every request of it, and is identical."""
    kernel, _, _ = stars["gfx942"]
    query.cache_clear()
    record = moves(kernel)
    before = query.cache_stats()
    assert before["hits"] == 0 and before["misses"] == len(record["requests"])
    assert moves(kernel) == record
    after = query.cache_stats()
    assert after["hits"] == len(record["requests"]) and after["misses"] == before["misses"]


# Moves --------------------------------------------------------------------------------


@pytest.mark.timing
def test_one_star_within_five_seconds(stars, record_property):
    """A cold star, from a fresh oracle and an empty cache, takes at most five seconds.

    Wall-clock time is measured. ``STAR_SAMPLES`` cold samples are taken of every fixture,
    whatever each one measures, all are recorded, and their median is judged.
    """
    for arch, (_, record, seconds) in stars.items():
        samples = [seconds] + [cold_star(arch)[2] for _ in range(STAR_SAMPLES - 1)]
        record_property(f"star_seconds_{arch}", [round(sample, 3) for sample in samples])
        median = statistics.median(samples)
        assert median <= STAR_SECONDS, (
            f"{arch}: median {median:.2f} s of {[round(sample, 2) for sample in samples]} "
            f"for {len(record['requests'])} requests"
        )


def test_the_star_matches_the_golden_star(stars):
    """Moves are the golden star, request for request. They are the same probes in the same
    order, each with its fixed state, and the same released requests."""
    recorded = golden_classes()
    for arch, (kernel, record, _) in stars.items():
        expected = recorded["fixtures"][arch]
        assert len(record["requests"]) == expected["probes"], arch
        counts = {state: n for state, n in record["counts"].items() if state != "unprobed"}
        assert counts == expected["classes"] and record["released"] == expected["released"]
        results, released = [], []
        for item in record["requests"]:
            ((field, value),) = item["request"].items()
            name = kernel.fields[field]["name"]
            results.append([name, value, item["state"]])
            if item["released"] and item["released"]["state"] == "accepted":
                released.append([name, value])
        digest = content_hash({"results": results, "released": released})
        assert digest == expected["sha256"], arch


def golden_classes() -> dict:
    from .space_cases import GOLDENS

    return json.loads((GOLDENS / "space_star_classes.json").read_text(encoding="utf-8"))


def test_per_field_states_sum_to_the_domain(stars):
    for arch, (kernel, record, _) in stars.items():
        assert record["coverage"], arch
        # Every field the default policy sweeps is reported, one with no alternative too.
        swept = set(query._swept(kernel, None, False))
        asked = {field for item in record["requests"] for field in item["request"]}
        assert set(record["coverage"]) == swept | asked, arch
        enumerated = 0
        for field, entry in record["coverage"].items():
            total = sum(entry[state] for state in REQUEST_STATES)
            if entry["domain"] is None:
                assert total == sum(
                    1 for item in record["requests"] if list(item["request"]) == [field]
                )
                continue
            enumerated += 1
            assert total == entry["domain"], (arch, field, entry)
            assert entry["accepted"] >= 1  # the kernel's own value is bound by the base
            assert entry["outside"] == 0, (arch, field)
        assert enumerated == sum(1 for field in swept if query._domain(kernel.fields[field]))


def test_a_complete_field_sweep_covers_its_domain(oracle):
    record = moves(oracle, field="1LDSBuffer", complete=True)
    (entry,) = record["coverage"].values()
    assert entry["unprobed"] == 0 and entry["domain"] == 3
    assert record["policy"] == "complete" and record["field"] == "solution/1LDSBuffer"
    depth = moves(oracle, field="DepthU")
    (entry,) = depth["coverage"].values()
    assert entry["unprobed"] > 1000 and sum(entry[state] for state in REQUEST_STATES) == 1024


def test_no_default_star_holds_a_bypass_or_an_active_diagnostic_value(stars):
    for arch, (kernel, record, _) in stars.items():
        for item in record["requests"]:
            ((field, value),) = item["request"].items()
            facets = kernel.fields[field]["facets"]
            assert "bypass" not in facets, (arch, field)
            if "diagnostic" in facets:
                assert value_key(value) == value_key(kernel.fields[field]["default"])
    # Asked by name, they are labelled.
    kernel = stars["gfx942"][0]
    explicit = moves(kernel, field="NoReject", complete=True)
    (item,) = explicit["requests"]
    assert item["probe"] == "bypass" and item["state"] == "indeterminate"


def test_complete_probes_keep_diagnostics_neutral_unless_named(oracle):
    probes = query.probes(oracle, complete=True)
    assert ("DepthU", 32) in probes
    assert not any(key == "NoReject" for key, _ in probes)
    assert ("DebugDisableInstrMask", 1) not in probes
    assert ("DebugDisableInstrMask", 1) in query.probes(
        oracle, field="DebugDisableInstrMask", complete=True
    )


def test_moves_are_accepted_answers_from_the_base(stars):
    for arch, (kernel, record, _) in stars.items():
        validate_query(record)
        for move in record["moves"]:
            assert move["base"] == kernel.base and move["scope"] == "isolated"
            assert move["query"] == record["id"] and move["class"] in query.CLASSES
            assert move["patch"] and all(op["op"] in ("set", "remove") for op in move["patch"])
        released = [move for move in record["moves"] if move["mode"] == "released"]
        assert len(released) == record["released"]
        assert all(move["class"] == "released" and move["closure"] for move in released)


def test_a_result_identifier_is_computed_like_a_stored_witness(oracle, stars):
    """Binding only what a result changes gives the identifier binding everything gives."""
    _, record, _ = stars["gfx942"]
    chosen = [move for move in record["moves"] if move["mode"] == "released"]
    chosen += random.Random(1).sample(
        [move for move in record["moves"] if move["mode"] == "fixed"], 40
    )
    for move in chosen:
        ((field, value),) = move["request"].items()
        answer = oracle.incumbent.answer({field.partition("/")[2]: untyped(value)})
        verdict = answer.released if move["mode"] == "released" else answer.fixed
        solution = answer.solutions[move["mode"]]
        entry = oracle._patched(verdict)
        found, delta = oracle._result(entry, solution)
        assert found == oracle.result_of(entry, solution) == move["result"]
        assert delta == move["delta"]
        assert result_witness(oracle.section, oracle.slot, move["delta"]) == move["result"]


def test_a_patch_keeps_a_value_whose_type_differs_from_the_default(tmp_path):
    """``True`` is a registered alias of ``1`` for SwInstructionPrefetch, but not ``1``.

    With ``1`` as the file's default, the patch must still store ``True``, and a full
    reload of it must derive the move's result.
    """
    stored = yaml.load((FIXTURES / "gfx942.yaml").read_bytes(), Loader=yaml.CSafeLoader)
    stored["DefaultSolution"]["SwInstructionPrefetch"] = 1
    logic = tmp_path / "gfx942.yaml"
    logic.write_text(yaml.dump(stored, Dumper=yaml.CSafeDumper), encoding="utf-8")
    kernel = Oracle.open(logic, 0)
    request = {"SwInstructionPrefetch": True}
    record = kernel.ask(request)
    assert record["state"] == "accepted" and record["result"] != kernel.base
    assert record["move"]["patch"] == [{"op": "set", "key": "SwInstructionPrefetch", "value": True}]
    assert parity.check(parity.FullFile(kernel), kernel, request, record)["agrees"]


def test_a_move_that_reaches_another_stored_kernel_names_it(oracle, tmp_path):
    """In a file whose second kernel is the first with a move's patch, the move names that slot.

    The patched copy also loads, with its whole file, as exactly the move's result witness.
    """
    move = oracle.ask({"DepthU": 32})["move"]
    stored = yaml.load((FIXTURES / "gfx942.yaml").read_bytes(), Loader=yaml.CSafeLoader)
    first, second = stored["Solutions"][0], stored["Solutions"][1]
    copy = deepcopy(first)
    for op in move["patch"]:
        if op["op"] == "set":
            copy[op["key"]] = untyped(op["value"])
        else:
            copy.pop(op["key"], None)
    copy["SolutionIndex"] = second["SolutionIndex"]
    stored["Solutions"][1] = copy
    logic = tmp_path / "gfx942.yaml"
    logic.write_text(yaml.dump(stored, Dumper=yaml.CSafeDumper), encoding="utf-8")
    act = activation(logic)
    rows = witness_rows(act.document["witnesses"][0])
    assert rows[1]["state"] == "accepted" and rows[1]["id"] == move["result"]
    record = Oracle(act, 0).ask({"DepthU": 32})
    assert record["move"]["result"] == move["result"] and record["move"]["stored"] == [1]


def test_plan_structure_and_the_star_agree_on_the_old_table(oracle):
    """On the 25 annotated parameters the planner's legal and refused sets are the oracle's.

    The oracle is asked exactly the planner's requests, and each answer is also replayed
    in full scope. The reload of the whole file, which shares no code with either, must
    agree with it. A planner candidate the default star does not ask is asked all the same.
    """
    plan = plan_structure(FIXTURES / "gfx942.yaml")
    solution = next(item for item in plan["solutions"] if item["solution_index"] == 0)
    full = parity.FullFile(oracle)
    compared, reloaded = 0, 0
    for parameter in solution["parameters"]:
        for candidate in parameter["candidates"]:
            request = {parameter["name"]: candidate["to"]}
            record = oracle.ask(request)
            if record["state"] in ("accepted", "refused", "normalized"):
                outcome = parity.check(full, oracle, request, record)
                assert outcome["agrees"] is True, (request, outcome)
                reloaded += 1
            if record["released"] and record["released"]["state"] == "accepted":
                outcome = parity.check(full, oracle, request, record, "released")
                assert outcome["agrees"] is True, (request, outcome)
            final = record["released"]["state"] if record["released"] else record["state"]
            if candidate["legal"]:
                assert final == "accepted", (parameter["name"], candidate["to"])
            elif record["state"] == "indeterminate":
                assert any(
                    reason.startswith("TensileLite raised")
                    for reason in candidate["reject_reasons"]
                )
            else:
                assert final == "refused" and record["state"] == "refused"
                assert (
                    candidate["reject_reasons"]
                    == (record["released"]["reasons"] if record["released"] else record["reasons"])
                    or candidate["reject_reasons"] == record["reasons"]
                )
            compared += 1
    assert compared >= 50 and reloaded >= 50


# Slices -------------------------------------------------------------------------------


def test_bounded_slices_equal_independent_evaluations(oracle):
    """Every cell of a one-, two- and three-axis slice equals a fresh evaluation of its request."""
    independent = fresh(FIXTURES / "gfx942.yaml")
    slices = [
        {"PrefetchGlobalRead": None},
        {"DepthU": [16, 32, 64, 128], "1LDSBuffer": None},
        {"DepthU": [32, 64], "1LDSBuffer": [0, 1], "MIWaveTile": [[2, 8], [4, 8]]},
    ]
    for axes in slices:
        record = slice_query(oracle, axes)
        validate_query(record)
        names = [axis["field"].partition("/")[2] for axis in record["axes"]]
        for cell in record["cells"]:
            request = dict(zip(names, (untyped(value) for value in cell["values"])))
            answer = independent.answer(request)
            assert cell["state"] == classify(answer.fixed), request
            released = classify(answer.released) if answer.released else None
            assert (cell["released"] or {}).get("state") == released, request
            if released == "accepted":  # the released answer is kept whole, with its move
                assert cell["released"]["result"] and cell["released"]["closure"]
                assert cell["move"]["mode"] == "released"
                assert cell["move"]["result"] == cell["released"]["result"]
        assert record["tested"] == len(record["cells"])
    golden_table = json.loads(
        (FIXTURES.parent / "goldens" / "space_slice_depth_lds.json").read_text(encoding="utf-8")
    )["table"]
    record = slice_query(oracle, {"DepthU": [8, 16, 32, 64, 128, 256], "1LDSBuffer": None})
    table = [[*map(untyped, cell["values"]), cell["state"]] for cell in record["cells"]]
    assert table == golden_table


def test_a_slice_is_closed_only_over_whole_domains_without_undecided_cells(oracle):
    closed = slice_query(oracle, {"1LDSBuffer": None, "PrefetchGlobalRead": None})
    assert closed["closed"] and all(axis["domain"] == "full" for axis in closed["axes"])
    assert closed["axes"][0]["domain_sha256"]
    partial = slice_query(oracle, {"1LDSBuffer": [0, 1]})
    assert not partial["closed"] and partial["axes"][0]["domain"] == "partial"
    undecided = slice_query(oracle, {"NumLoadsCoalescedA": [0, 1]})
    assert undecided["indeterminate"] >= 1 and not undecided["closed"]
    pinned = slice_query(oracle, {"1LDSBuffer": [0]}, {"DepthU": 32})
    assert pinned["pins"] == {"solution/DepthU": 32}
    assert pinned["cells"][0]["state"] == "accepted"


@pytest.mark.parametrize(
    "axes, pins, message",
    [
        ({}, None, "one to 3 axes"),
        (
            {"DepthU": [32], "1LDSBuffer": [0], "PrefetchGlobalRead": [1], "StaggerU": [0]},
            None,
            "one to 3",
        ),
        ({"MIWaveTile": None}, None, "open domain"),
        ({"ThreadTile": None}, None, "cells"),
        ({"DepthU": [32]}, {"DepthU": 64}, "both an axis and a pin"),
        ({"DepthU": []}, None, "at least one value"),
        ({"DepthU": [32, 32]}, None, "each value once"),
        ({"problem/DataType": [0]}, None, "not a stored solution parameter"),
    ],
)
def test_slices_are_bounded(oracle, axes, pins, message):
    with pytest.raises(ValueError, match=message):
        slice_query(oracle, axes, pins)


# Support ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["fixture", *sorted(SHIPPED_SAMPLES)])
def test_the_indexed_support_equals_the_reference_scan(name):
    path = FIXTURES / "gfx942.yaml" if name == "fixture" else shipped(SHIPPED_SAMPLES[name])
    document = activation(path).document
    section = document["witnesses"][0]
    rows = witness_rows(section)
    index = SupportIndex(rows)
    context = section["context"]["id"]
    generator = random.Random(name)
    accepted = [row for row in rows if row["state"] == "accepted"] or rows
    for _ in range(60):
        row = generator.choice(accepted)
        facet = generator.choice(("effective", "requested"))
        names = sorted(row[facet])
        pins = [
            (field, facet, json.loads(row[facet][field]))
            for field in generator.sample(names, min(len(names), generator.randint(1, 4)))
        ]
        if generator.random() < 0.3:  # a value no witness binds
            pins.append(("solution/DepthU", "effective", -12345))
        expected = support(rows, pins, profile="logic-load", context=context)
        assert index.support(pins, profile="logic-load", context=context) == expected
    assert index.support([], profile="logic-load", context="another") == []


# The document -------------------------------------------------------------------------


def test_queries_attach_to_a_document_that_holds_no_refused_move(oracle):
    star = moves(oracle, field="PrefetchGlobalRead")
    cut = slice_query(oracle, {"1LDSBuffer": None})
    asked = why(oracle, {"PrefetchGlobalRead": 3})
    document = dict(oracle.document, queries=[star, cut, asked])
    validate(document)
    text = json.dumps(document)
    for word in ('"outcome"', '"edges"', '"nodes"', '"edits"', '"candidates"', '"guard"'):
        assert word not in text

    refused = next(item for item in star["requests"] if item["state"] == "refused")
    broken = deepcopy(star)
    for item in broken["requests"]:
        if item["request"] == refused["request"]:
            move = dict(broken["moves"][0], request=item["request"])
            move["id"] = identity(
                "move", {key: move[key] for key in ("base", "result", "request", "mode")}
            )
            item["move"] = move
    with pytest.raises(SpaceError, match="not accepted|answers another|exactly"):
        validate_query(broken)
    broken = deepcopy(star)
    broken["coverage"]["solution/PrefetchGlobalRead"]["unprobed"] += 1
    with pytest.raises(SpaceError, match="sum to the domain"):
        validate_query(broken)
    broken = deepcopy(cut)
    broken["closed"] = not broken["closed"]
    with pytest.raises(SpaceError, match="closed"):
        validate_query(broken)
    broken = dict(star, outcome={})
    with pytest.raises(SpaceError, match="not part of the space"):
        validate(dict(oracle.document, queries=[broken]))


# Full-file parity and the released-move display --------------------------------------


def test_full_reloads_agree_with_isolated_answers_on_the_fixtures():
    """Full-file parity at the size of a unit test, with every stratum of the fixtures, zero
    disagreements, and a complete gate. Every stratum and the type reach their targets."""
    files = [FIXTURES / f"{arch}.yaml" for arch in ARCHITECTURES]
    report = parity.sweep(files, per_stratum=9, per_type=60, seed=3)
    assert report["disagreements"] == [] and report["quarantine"] == []
    (summary,) = report["types"].values()
    assert summary["checked"] >= 60 and summary["disagree"] == 0 and summary["refused"] >= 9
    classes = {key.split("|")[2] for key in report["strata"]}
    assert classes == set(query.CLASSES)
    gate = report["gate"]
    exhausted = {}
    for key, entry in report["strata"].items():
        # A stratum below its target is one the corpus cannot fill. Every candidate in it
        # was checked, agreed, and is reported as an exhausted shortfall.
        if entry.get("agree", 0) < 9:
            assert entry["agree"] == entry["pool"], (key, entry)
            exhausted[key] = entry["pool"]
    assert gate["complete"] and gate["passed"]
    assert {
        shortfall["stratum"]: shortfall["pool"] for shortfall in gate["shortfalls"]
    } == exhausted
    assert all(shortfall["reason"] == "exhausted" for shortfall in gate["shortfalls"])
    assert len(exhausted) <= 1, exhausted


def test_a_full_reload_notices_what_the_isolated_load_missed(oracle, monkeypatch):
    """The check is not vacuous. A file in which the patch is refused, or derives another
    kernel, disagrees with the isolated answer."""
    full = parity.FullFile(oracle)
    accepted = oracle.ask({"DepthU": 32})
    assert parity.check(full, oracle, {"DepthU": 32}, accepted)["agrees"]
    refused = oracle.ask({"PrefetchGlobalRead": 3})
    assert parity.check(full, oracle, {"PrefetchGlobalRead": 3}, refused)["agrees"]
    found = full.reload(0, {**oracle.entry, "PrefetchGlobalRead": 3})
    assert found["loaded"] is False or found["valid"] is False
    reload = full.reload
    monkeypatch.setattr(
        full, "reload", lambda slot, entry: reload(slot, {**entry, "PrefetchGlobalRead": 3})
    )
    outcome = parity.check(full, oracle, {"DepthU": 32}, accepted)
    assert not outcome["agrees"] and outcome["full"] == "refused"
    monkeypatch.setattr(full, "reload", lambda slot, entry: reload(slot, {**entry, "DepthU": 64}))
    outcome = parity.check(full, oracle, {"DepthU": 32}, accepted)
    assert not outcome["agrees"] and outcome["full"] == "different"
    unstable = parity.check(full, oracle, {"DepthU": 32}, dict(accepted, state="refused"))
    assert not unstable["agrees"] and unstable["cause"] == "unstable"


@pytest.mark.parametrize(
    "request_data, mode", [({"DepthU": 32}, "fixed"), ({"MIWaveTile": [2, 8]}, "released")]
)
def test_parity_needs_the_exported_move(oracle, request_data, mode):
    record = oracle.ask(request_data)
    assert record.pop("move")["mode"] == mode
    result = parity.check(parity.FullFile(oracle), oracle, request_data, record, mode)
    assert result["agrees"] is False and result["cause"] == f"no {mode} move to replay"


def test_parity_requires_the_pinned_request_to_fail_before_accepting_a_release(oracle, monkeypatch):
    pins = {"MIWaveTile": [2, 8]}
    record = oracle.ask(pins)
    full = parity.FullFile(oracle)
    original = full.reload(oracle.slot, oracle.entry)
    monkeypatch.setattr(full, "reload", lambda slot, entry: original)
    result = parity.check(full, oracle, pins, record, "released")
    assert result["agrees"] is False and result["full"] == "fixed accepted"
    monkeypatch.setattr(full, "reload", lambda slot, entry: {"decided": False})
    result = parity.check(full, oracle, pins, record, "released")
    assert result["agrees"] is None and result["cause"] == "the fixed request"


def test_parity_replays_an_unsettled_patch_against_the_whole_file(logic_file, monkeypatch):
    kernel = Oracle.open(logic_file, 0)
    library = kernel.incumbent.library
    request = {"TileProcessingStrategy": "DataParallel"}
    load = library.load

    def stale(entry):
        # Only the isolated loader loses the launch settings written by this patch.
        return load(kernel.entry if "InternalSupportParams" in entry else entry)

    monkeypatch.setattr(library, "load", stale)
    query.cache_clear()
    try:
        record = kernel.ask(request)
        assert record["state"] == "refused" and "do not load as derived" in record["reasons"][0]
        full = parity.FullFile(kernel)
        checked = parity.check(full, kernel, request, record)
        assert checked["agrees"] is False and checked["full"] == "accepted"
        assert "patch reloads" in checked["cause"]
        monkeypatch.setattr(full, "reload", lambda slot, entry: {"decided": False})
        checked = parity.check(full, kernel, request, record)
        assert checked["agrees"] is None and checked["full"] == "indeterminate"
    finally:
        query.cache_clear()


def test_the_released_display_follows_its_threshold():
    measured = query.RELEASED_DISPLAY
    assert measured["kernels"] >= 50
    toggle = measured["median"] > 2 or measured["max"] > 10
    assert measured["display"] == ("toggle" if toggle else "bundle")


def test_the_space_cli_answers_queries(tmp_path):
    logic = FIXTURES / "gfx942.yaml"
    output = tmp_path / "why.json"
    result = space_cli(
        "why", "--logic", logic, "--slot", 0, "--set", "PrefetchGlobalRead=3", "-o", output
    )
    assert result.returncode == 0, result.stderr.decode()
    record = json.loads(output.read_bytes())
    assert record["kind"] == "why" and record["state"] == "refused"
    result = space_cli(
        "slice",
        "--logic",
        logic,
        "--slot",
        0,
        "--fields",
        "DepthU,1LDSBuffer",
        "--values",
        "DepthU=32,64",
    )
    assert result.returncode == 0, result.stderr.decode()
    record = json.loads(result.stdout)
    assert record["tested"] == 6 and record["axes"][0]["values"] == [32, 64]
    result = space_cli("moves", "--logic", logic, "--slot", 0, "--field", "1LDSBuffer")
    assert result.returncode == 0 and json.loads(result.stdout)["kind"] == "moves"
    result = space_cli("slice", "--logic", logic, "--slot", 0, "--fields", "MIWaveTile")
    assert result.returncode == 2 and b"open domain" in result.stderr


# Edge cases of pins, typed keys, domains, failures, records ------------------------


def test_an_accepted_answer_certifies_exactly_the_explicit_pins(oracle):
    """A pinned workgroup is never replaced by the one the wave geometry converts to, and a
    flag inside a wave group is never read as a number. An accepted answer holds every pin."""
    pins = {"MIWaveGroup": [2, 1], "WorkGroup": [64, 4, 1]}
    record = why(oracle, pins)
    # The generator holds both pins as given; the answer is for exactly this request.
    assert record["state"] == "accepted"
    entry = oracle.apply(record["move"]["patch"])
    for key, value in pins.items():
        assert entry[key] == value and all(type(item) is int for item in entry[key])
    assert record["move"]["request"] == {"mi/MIWaveGroup": [2, 1], "solution/WorkGroup": [64, 4, 1]}
    assert not any(op["key"] == "WorkGroup" for op in record["move"]["patch"])
    full = parity.FullFile(oracle)
    assert parity.check(full, oracle, oracle.request(pins), record)["agrees"] is True
    # Asked alone, the converted workgroup is filled in.
    alone = oracle.ask({"MIWaveGroup": [2, 1]})
    assert alone["state"] == "accepted"
    assert {"op": "set", "key": "WorkGroup", "value": [32, 4, 1]} in alone["move"]["patch"]
    flagged = why(oracle, {"MIWaveGroup": [True, 1]})
    assert flagged["domain"]["retyped"] == ["mi/MIWaveGroup"]
    # The generator keeps the flag and accepts; the oracle does not certify that.
    assert oracle.incumbent.answer({"MIWaveGroup": [True, 1]}).fixed["legal"]
    assert flagged["state"] == "indeterminate" and flagged["move"] is None
    assert flagged["cause"] == query.UNCERTIFIED_TYPE


def test_the_cache_key_is_typed_and_names_the_base_witness(tmp_path):
    """``{1: 64}`` and ``{"1": 64}`` are two inputs. Each file gets its own answer."""
    assert query._digest({"AssertSizeEqual": {1: 64}}) != query._digest(
        {"AssertSizeEqual": {"1": 64}}
    )
    assert query._digest({True: 1}) != query._digest({1: 1})
    assert query._digest({1: 64, "1": 64}) == query._digest({"1": 64, 1: 64})  # no TypeError
    stored = yaml.load((FIXTURES / "gfx942.yaml").read_bytes(), Loader=yaml.CSafeLoader)
    stored["Solutions"][0]["AssertSizeEqual"] = {1: 64}
    (tmp_path / "integer.yaml").write_text(yaml.dump(stored, Dumper=yaml.CSafeDumper))
    (tmp_path / "text.json").write_text(json.dumps(stored))  # JSON keys are text, here "1"
    query.cache_clear()
    answers = {}
    for name in ("integer.yaml", "text.json"):
        kernel = Oracle(activation(tmp_path / name), 0)
        record = kernel.ask({"DepthU": 32})
        answers[name] = (kernel, record)
        assert record["move"]["base"] == kernel.base
    assert query.cache_stats() == {"hits": 0, "misses": 2, "size": 2}
    (first, one), (second, two) = answers.values()
    assert first.input != second.input and first.base != second.base
    assert one["result"] != two["result"]
    query.cache_clear()
    assert second.ask({"DepthU": 32})["result"] == two["result"]
    # The base witness is part of the key, beside the loader input.
    keyed = second.key({"DepthU": 32}, True)
    second.base = first.base
    assert second.key({"DepthU": 32}, True) != keyed


def test_typed_incumbent_parity_is_enforced(oracle, monkeypatch):
    """``True`` loaded alone where the file derived ``1`` is another incumbent, and a kernel
    whose isolated load differs from its file's witness answers nothing."""
    base = oracle.incumbent.base
    copied = deepcopy(base)
    assert type(base["SwInstructionPrefetch"]) is int and base["SwInstructionPrefetch"] == 1
    copied["SwInstructionPrefetch"] = True
    assert _differs(base, copied)
    assert not oracle.incumbent._same(base, copied, ["SwInstructionPrefetch"])
    act = oracle.activation
    library = act.shared["library"]
    load = library.load

    def retyped(entry):
        solution = load(entry)
        solution["SwInstructionPrefetch"] = bool(solution["SwInstructionPrefetch"])
        return solution

    monkeypatch.setattr(library, "load", retyped)
    with pytest.raises(ValueError, match="cannot be asked alone"):
        Oracle(act, 0)
    monkeypatch.undo()
    lonely = Oracle(act, 0)
    lonely.isolated = False
    record = lonely.ask({"DepthU": 32})
    assert record["state"] == "indeterminate" and record["move"] is None
    assert record["cause"] == query.NOT_ISOLATED


def test_the_exported_patch_is_the_witness_and_parity_replays_it():
    """The default value is removed, never set; a tampered patch disagrees in full."""
    path = shipped(SHIPPED_SAMPLES["FreeSize-dict"])
    kernel = Oracle.open(path, 0)
    default = kernel.activation.stored["defaults"]["AssertFree0ElementMultiple"]
    assert default == 1 and type(default) is int and "AssertFree0ElementMultiple" in kernel.entry
    request = {"AssertFree0ElementMultiple": 1}
    record = kernel.ask(request)
    assert record["state"] == "accepted"
    assert {"op": "remove", "key": "AssertFree0ElementMultiple"} in record["move"]["patch"]
    assert not any(
        op["op"] == "set" and op["key"] == "AssertFree0ElementMultiple"
        for op in record["move"]["patch"]
    )
    # The witness is the one the exported operations leave, and a full reload agrees.
    entry = kernel.apply(record["move"]["patch"])
    answer = kernel.incumbent.answer(request)
    assert entry == kernel._patched(answer.fixed) and "AssertFree0ElementMultiple" not in entry
    assert kernel.result_of(entry, answer.solutions["fixed"]) == record["result"]
    full = parity.FullFile(kernel)
    assert parity.check(full, kernel, request, record)["agrees"] is True
    fixture = Oracle.open(FIXTURES / "gfx942.yaml", 0)
    depth = fixture.ask({"DepthU": 32})
    full = parity.FullFile(fixture)
    assert parity.check(full, fixture, {"DepthU": 32}, depth)["agrees"] is True
    tampered = deepcopy(depth)
    tampered["move"]["patch"] = [{"op": "set", "key": "DepthU", "value": 64}]
    outcome = parity.check(full, fixture, {"DepthU": 32}, tampered)
    assert outcome["agrees"] is False and outcome["full"] == "different"


# The released moves gfx1201 holds once the depth stays pinned, each closure exact.
GFX1201_RELEASED = {
    ("solution/LocalReadVectorWidth", "8"): {
        "solution/GlobalReadVectorWidthA": [16, 8],
        "solution/GlobalReadVectorWidthB": [16, 8],
    },
    ("solution/LocalReadVectorWidthB", "8"): {"solution/GlobalReadVectorWidthB": [16, 8]},
    ("solution/VectorWidthA", "1"): {"solution/StoreVectorWidth": [4, 1]},
    ("solution/VectorWidthA", "2"): {"solution/StoreVectorWidth": [4, 2]},
    ("mi/MIWaveTile", "[2,4]"): {
        "solution/StoreVectorWidth": [4, 2],
        "solution/VectorWidthA": [4, 2],
    },
    ("mi/MIWaveTile", "[3,4]"): {
        "solution/StoreVectorWidth": [4, 1],
        "solution/VectorWidthA": [4, 1],
    },
    ("mi/MIWaveTile", "[5,4]"): {
        "solution/StoreVectorWidth": [4, 1],
        "solution/VectorWidthA": [4, 1],
    },
}


def test_gfx1201_releases_its_companions_when_the_depth_cannot_be(stars):
    """Releasing every companion together fails on gfx1201, where the depth cannot be left
    to the generator. The others are released without it, the MI family never, and each
    of the seven released moves reloads in full as the witness it names."""
    kernel, record, _ = stars["gfx1201"]
    companions = kernel.incumbent.companions
    assert companions and "DepthU" not in companions and not set(companions) & MI_FAMILY
    assert {"VectorWidthA", "StoreVectorWidth", "GlobalReadVectorWidthB"} <= set(companions)
    found = {}
    for item in record["requests"]:
        if item["released"] and item["released"]["state"] == "accepted":
            ((field, value),) = item["request"].items()
            found[(field, value_key(value))] = item
    assert {key: item["released"]["closure"] for key, item in found.items()} == GFX1201_RELEASED
    full = parity.FullFile(kernel)
    for (field, value), item in found.items():
        assert item["state"] == "refused" and item["move"]["mode"] == "released"
        request = {field.partition("/")[2]: untyped(json.loads(value))}
        assert parity.check(full, kernel, request, item, "released")["agrees"] is True


def test_every_query_holds_values_to_their_registered_domain(oracle, monkeypatch):
    """A value outside its domain is unprobed in why, in a slice axis and in a slice pin; a
    slice holding one is never closed; a retyped value is never certified."""
    asked = []
    answer = oracle.incumbent.answer
    monkeypatch.setattr(
        oracle.incumbent,
        "answer",
        lambda *args, **kwargs: asked.append(args) or answer(*args, **kwargs),
    )
    record = slice_query(oracle, {"1LDSBuffer": [2]})
    assert [cell["state"] for cell in record["cells"]] == ["unprobed"] and not record["closed"]
    validate_query(record)
    pinned = slice_query(oracle, {"1LDSBuffer": None}, {"StaggerU": 3})
    assert pinned["counts"]["unprobed"] == 3 and not pinned["closed"]
    validate_query(pinned)
    mixed = slice_query(oracle, {"1LDSBuffer": [0, 1, 2]})
    assert [cell["state"] for cell in mixed["cells"]][2] == "unprobed" and not mixed["closed"]
    assert not asked[1:] or all(2 not in call[0].values() for call in asked)
    retyped = why(oracle, {"WorkGroup": [64, True, 1]})
    assert retyped["domain"]["retyped"] == ["solution/WorkGroup"]
    assert retyped["state"] == "indeterminate" and retyped["move"] is None
    cell = slice_query(oracle, {"WorkGroup": [[64, True, 1]]})["cells"][0]
    assert cell["state"] == retyped["state"] and cell["move"] is None


def test_versions_keep_their_tag_through_sweeps_slices_and_the_cli(oracle):
    record = moves(oracle, field="ISA", complete=True)
    entry = record["coverage"]["solution/ISA"]
    assert entry["outside"] == 0 and entry["unprobed"] == 0 and entry["accepted"] == 1
    assert sum(entry[state] for state in REQUEST_STATES) == entry["domain"]
    assert all(set(item["request"]["solution/ISA"]) == {"v"} for item in record["requests"])
    cut = slice_query(oracle, {"ISA": None})
    assert cut["axes"][0]["domain"] == "full" and cut["tested"] == entry["domain"]
    assert cut["closed"] == (cut["counts"]["indeterminate"] == 0)
    own = why(oracle, {"ISA": [9, 4, 2]})
    assert own["state"] == "accepted" and own["result"] == oracle.base
    assert own["request"] == {"solution/ISA": {"v": [9, 4, 2]}}
    assert (
        query.run("why", FIXTURES / "gfx942.yaml", 0, assignments=["ISA=[9,4,2]"])["result"]
        == oracle.base
    )


def test_complete_sweeps_cover_every_kind_of_enumerated_domain(oracle):
    """One small field per kind of registered value (numbers, flags, text, lists, versions).
    A complete sweep of it leaves nothing outside or unprobed, and a full slice of it is
    closed exactly when every cell was decided."""
    kinds = {}
    for field in oracle.catalog["fields"]:
        values = query._domain(field)
        if field["namespace"] != "solution" or not values or len(values) > 64:
            continue
        if "bypass" in field["facets"]:
            continue
        first = values[0]
        kind = "version" if isinstance(first, dict) and "v" in first else type(first).__name__
        kinds.setdefault(kind, field["id"])
    assert {"int", "bool", "str", "list", "version"} <= set(kinds), kinds
    for kind, field in sorted(kinds.items()):
        record = moves(oracle, field=field, complete=True)
        entry = record["coverage"][field]
        assert entry["outside"] == 0 and entry["unprobed"] == 0, (kind, field, entry)
        assert sum(entry[state] for state in REQUEST_STATES) == entry["domain"]
        cut = slice_query(oracle, {field: None})
        assert cut["axes"][0]["domain"] == "full", (kind, field)
        decided = not cut["counts"]["indeterminate"] and not cut["counts"]["unprobed"]
        assert cut["closed"] == decided, (kind, field)
        validate_query(record)
        validate_query(cut)


def test_failures_are_indeterminate_never_refusals(oracle, monkeypatch):
    kernel = fresh(FIXTURES / "gfx942.yaml")
    # A conversion that divides by zero.
    answer = kernel.answer({"MIWaveGroup": [0, 1]})
    assert classify(answer.fixed) == "indeterminate"
    assert "ZeroDivisionError" in answer.fixed["indeterminate"]
    # A tool that fails on the second load of a request, the one that settles its patch.
    library = kernel.library
    load = library.load
    calls = []

    def second_fails(entry):
        calls.append(entry)
        if len(calls) == 2:
            raise RuntimeError("tool unavailable")
        return load(entry)

    monkeypatch.setattr(library, "load", second_fails)
    settled = kernel.answer({"TileProcessingStrategy": "DataParallel"})
    assert len(calls) >= 2
    assert classify(settled.fixed) == "indeterminate"
    assert "tool unavailable" in settled.fixed["indeterminate"]
    monkeypatch.undo()
    # A release retry that fails is an undecided released answer, never dropped.
    kernel = fresh(FIXTURES / "gfx942.yaml")
    companions = kernel.companions
    load = kernel.library.load

    def released_fails(entry):
        if any(entry.get(key) == -1 for key in companions):
            raise RuntimeError("tool unavailable")
        return load(entry)

    monkeypatch.setattr(kernel.library, "load", released_fails)
    retried = kernel.answer({"MIWaveTile": [2, 8]})
    assert classify(retried.fixed) == "refused"
    assert retried.released is not None and classify(retried.released) == "indeterminate"
    monkeypatch.undo()
    # A full reload that fails for want of a tool, or that bypasses the checks, decides nothing.
    full = parity.FullFile(oracle)
    refused = oracle.ask({"PrefetchGlobalRead": 3})

    def missing(data):
        raise RuntimeError("the compiler is missing")

    monkeypatch.setattr(full, "_load", missing)
    outcome = parity.check(full, oracle, {"PrefetchGlobalRead": 3}, refused)
    assert outcome["agrees"] is None and outcome["full"] == "indeterminate"
    monkeypatch.undo()
    reload = full.reload

    def bypassed(slot, entry):
        found = reload(slot, entry)
        if found.get("solution") is not None:
            found["bypass"] = "NoReject suppresses the candidate's legality checks"
        return found

    monkeypatch.setattr(full, "reload", bypassed)
    depth = oracle.ask({"DepthU": 32})
    assert parity.check(full, oracle, {"DepthU": 32}, depth)["agrees"] is None
    assert (
        parity.outcome(
            {"loaded": True, "decided": True, "valid": False, "mismatch": [], "bypass": "x"}
        )
        == "indeterminate"
    )


def test_the_default_star_asks_the_values_in_use(stars):
    """Slot 1 of the gfx942 fixture binds NumLoadsCoalescedA 3; slot 0's star asks it."""
    kernel, record, _ = stars["gfx942"]
    asked = [
        item["request"]["solution/NumLoadsCoalescedA"]
        for item in record["requests"]
        if "solution/NumLoadsCoalescedA" in item["request"]
    ]
    assert 3 in query.in_use(kernel)["NumLoadsCoalescedA"] and 3 in asked


def test_a_complete_sweep_of_an_unbound_field_enumerates_it(oracle):
    assert "PrefetchGlobalReadA" not in oracle.incumbent.base.getAttributes()
    record = moves(oracle, field="PrefetchGlobalReadA", complete=True)
    entry = record["coverage"]["solution/PrefetchGlobalReadA"]
    assert len(record["requests"]) == entry["domain"] == 18
    assert sum(entry[state] for state in REQUEST_STATES) == 18 and entry["unprobed"] == 0


def test_a_field_with_nothing_to_ask_is_still_covered(stars):
    for arch, (kernel, record, _) in stars.items():
        asked = {field for item in record["requests"] for field in item["request"]}
        idle = [field for field in record["coverage"] if field not in asked]
        assert idle, arch
        for field in idle:
            entry = record["coverage"][field]
            if entry["domain"] is not None:
                assert entry["accepted"] + entry["unprobed"] == entry["domain"], (arch, field)


def test_moves_carry_their_result_witness(oracle, stars):
    """A result is the base witness with the move's typed delta applied, and the document
    checks every move that way; a slice keeps a released answer whole; support maps split
    into their support fields."""
    depth = oracle.ask({"DepthU": 32})["move"]
    assert len(depth["delta"]) > 10 and "derived/LdsNumBytes" in depth["delta"]
    assert result_witness(oracle.section, oracle.slot, depth["delta"]) == depth["result"]
    for arch, (kernel, record, _) in stars.items():
        for move in record["moves"]:
            assert result_witness(kernel.section, kernel.slot, move["delta"]) == move["result"]
        validate(dict(kernel.document, queries=[record]))
        broken = deepcopy(record)
        changed = next(move for move in broken["moves"] if move["delta"])
        name = sorted(changed["delta"])[0]
        changed["delta"][name] = None if changed["delta"][name] else {"origin": "derived"}
        for item in broken["requests"]:
            if item["move"] and item["move"]["id"] == changed["id"]:
                item["move"] = changed
        with pytest.raises(SpaceError, match="delta"):
            validate(dict(kernel.document, queries=[broken]))
    support_move = oracle.ask({"TileProcessingStrategy": "DataParallel"})["move"]
    assert support_move and not any(
        name.startswith("unclassified/") for name in support_move["changes"]
    )
    assert any(name.startswith("support/") for name in support_move["changes"])


def _broken_slice(oracle):
    return slice_query(oracle, {"1LDSBuffer": None, "PrefetchGlobalRead": [1, 2]})


@pytest.mark.parametrize(
    "case",
    [
        "duplicate cell",
        "missing cell",
        "undecided cell",
        "retyped request",
        "unrelated base",
        "full scope",
        "edges",
        "no mode",
    ],
)
def test_contradictory_records_are_schema_errors(oracle, case):
    if case in ("duplicate cell", "missing cell", "undecided cell"):
        record = _broken_slice(oracle)
        validate_query(record)
        if case == "duplicate cell":
            record["cells"][1] = deepcopy(record["cells"][0])
        elif case == "missing cell":
            record["cells"][-1] = dict(record["cells"][0], values=[{"v": [1, 1, 1]}, 9])
        else:
            record["cells"][0] = dict(
                record["cells"][0],
                state="indeterminate",
                cause="x",
                reasons=["x"],
                move=None,
                result=None,
                released=None,
            )
        with pytest.raises(SpaceError):
            validate_query(record)
        return
    record = (
        why(oracle, {"BufferLoad": True})
        if case == "retyped request"
        else why(oracle, {"DepthU": 32})
    )
    validate_query(record)
    if case == "retyped request":  # the move answers true; the record says 1
        record["request"] = {"solution/BufferLoad": 1}
        record["id"] = query.query_id(record)
        record["move"]["query"] = record["id"]
    elif case == "unrelated base":
        record["move"]["base"] = "0" * 32
    elif case == "full scope":
        record["move"]["scope"] = "full"
    elif case == "edges":
        record["edges"] = []
    else:
        del record["move"]["mode"]
    with pytest.raises(SpaceError):
        validate_query(record)


def test_parity_redistributes_quota_and_reports_every_shortfall():
    pools = {"a": list(range(500)), "b": list(range(30)), "c": list(range(900))}
    quota = parity.allocate(pools, 200, 1000)
    assert quota["b"] == 30 and quota["a"] + quota["c"] == 970 and sum(quota.values()) == 1000
    assert quota["a"] >= 200 and quota["c"] >= 200
    assert parity.allocate(pools, 200, 431) == {"a": 201, "b": 30, "c": 200}
    starved = parity.allocate({"a": list(range(50))}, 200, 2000)
    assert starved == {"a": 50}
    report = {
        "strata": {
            "T|dict|scalar": {"agree": 200, "pool": 900},
            "T|dict|released": {"agree": 30, "pool": 30},
        },
        "types": {
            "T": {"checked": 230, "pool": 930, "indeterminate": 0, "all_starred": False},
        },
        "disagreements": [],
    }
    gate = parity.gate(report, 200, 2000)
    assert not gate["complete"] and not gate["passed"]
    reasons = {
        item.get("stratum") or item.get("type"): item["reason"] for item in gate["shortfalls"]
    }
    assert reasons == {
        "T|dict|released": "sampling stopped before the target",
        "T": "sampling stopped before the target",
    }
    report["types"]["T"]["all_starred"] = True
    report["types"]["T"]["pool"] = 230
    report["strata"]["T|dict|scalar"]["pool"] = 200
    gate = parity.gate(report, 200, 2000)
    assert gate["complete"] and {item["reason"] for item in gate["shortfalls"]} == {"exhausted"}
    report["disagreements"].append({"stratum": "T|dict|scalar"})
    assert not parity.gate(report, 200, 2000)["passed"]
    assert not parity.gate({"strata": {}, "types": {}, "disagreements": []}, 9, 9)["complete"]
    with pytest.raises(ValueError, match="at least one logic file"):
        parity.sweep([])
    for bad in ({"per_stratum": 0}, {"per_type": -1}, {"kernels": -1}, {"budget": float("inf")}):
        with pytest.raises(ValueError):
            parity.sweep([FIXTURES / "gfx942.yaml"], **bad)


def test_parity_expiring_before_the_first_kernel_does_not_pass(logic_file, monkeypatch):
    from types import SimpleNamespace

    moments = iter((0, 2))
    monkeypatch.setattr(parity, "time", SimpleNamespace(monotonic=lambda: next(moments, 2)))
    report = parity.sweep([logic_file], budget=3)
    (summary,) = report["types"].values()
    assert summary["kernels"] == summary["checked"] == 0
    assert not report["gate"]["complete"] and not report["gate"]["passed"]


def test_a_disagreeing_stratum_is_hidden(oracle):
    """One disagreement in a stratum makes its isolated answers indeterminate and hidden."""
    try:
        query.quarantine(["Equality|dict|large"])
        record = oracle.ask({"DepthU": 32})
        assert record["state"] == "indeterminate" and record["move"] is None
        assert "parity disagreed" in record["cause"]
        assert oracle.ask({"PrefetchGlobalRead": 3})["state"] == "refused"
        query.quarantine(["Equality|dict|released"])
        released = oracle.ask({"MIWaveTile": [2, 8]})
        assert released["released"]["state"] == "indeterminate" and released["move"] is None
        star = moves(oracle, field="DepthU")
        assert star["quarantine"] == ["Equality|dict|large", "Equality|dict|released"]
        assert not star["moves"]
        validate_query(star)
    finally:
        query.quarantine_clear()
    assert oracle.ask({"DepthU": 32})["state"] == "accepted"
    with pytest.raises(ValueError):
        query.quarantine(["Equality|dict|nothing"])


def test_labels_reach_every_request_record(oracle):
    record = why(oracle, {"DebugDisableInstrMask": 1})
    assert record["probe"] == "diagnostic"
    cell = slice_query(oracle, {"DebugDisableInstrMask": [0, 1]})["cells"][1]
    assert cell["probe"] == "diagnostic"
    joint = why(oracle, {"DepthU": 32, "NoReject": True})
    assert joint["probe"] == "bypass" and joint["state"] == "indeterminate"
    assert why(oracle, {"DepthU": 32})["probe"] is None


def test_duplicate_slice_axes_are_refused(oracle):
    with pytest.raises(ValueError, match="twice"):
        query.slice_axes(oracle, ["1LDSBuffer", "solution/1LDSBuffer"], [])
    with pytest.raises(ValueError, match="twice"):
        query.slice_axes(oracle, ["1LDSBuffer"], ["1LDSBuffer=0,1", "1LDSBuffer=1"])
    with pytest.raises(ValueError, match="twice"):
        query.slice_axes(oracle, ["1LDSBuffer"], ["1LDSBuffer=0", "solution/1LDSBuffer=1"])
    for argv in (
        ["--fields", "1LDSBuffer,1LDSBuffer"],
        ["--fields", "1LDSBuffer", "--values", "1LDSBuffer=0,1", "--values", "1LDSBuffer=1"],
    ):
        result = space_cli("slice", "--logic", FIXTURES / "gfx942.yaml", "--slot", 0, *argv)
        assert result.returncode == 2 and b"twice" in result.stderr, result.stderr


def test_the_parity_cli_exits_by_what_it_measured(tmp_path):
    result = space_cli("parity", "--logic", tmp_path / "missing.yaml", "--kernels", -1)
    assert result.returncode == 2
    output = tmp_path / "parity.json"
    result = space_cli("parity", "--logic", tmp_path / "missing.yaml", "-o", output)
    assert result.returncode == 3 and not json.loads(output.read_bytes())["gate"]["complete"]
    result = space_cli(
        "parity",
        "--logic",
        FIXTURES / "gfx942.yaml",
        "--per-stratum",
        2,
        "--per-type",
        6,
        "--kernels",
        1,
        "-o",
        output,
    )
    report = json.loads(output.read_bytes())
    assert result.returncode == (0 if report["gate"]["complete"] else 3), result.stderr
    assert report["disagreements"] == []


def test_a_direct_invalidation_records_its_site_and_rules_need_their_span():
    from ..derivation_trace import trace_derivation
    from ..space.rules import _surveys, rules_at

    def invalidate(state):
        state["Valid"] = False

    with trace_derivation(
        {"ProblemType": type("P", (), {"state": {}})(), "InternalSupportParams": {}}, reads=False
    ) as (state, trace):
        invalidate(state)
    assert trace.reject_reasons == [""]
    ((filename, line),) = trace.reject_sites
    assert filename == __file__ and line == invalidate.__code__.co_firstlineno + 1
    spanning = [(rule, span) for rule, span in _surveys() if span[1] > span[0]]
    assert spanning
    from ..space.rules import GENERATOR

    for rule, (first, last) in spanning:
        filename = str(GENERATOR / rule["module"])
        # A line of the call names the narrowest rule covering it; never one it lies outside.
        assert rule["id"] in rules_at(filename, last) or rules_at(filename, last)
        assert rule["id"] not in rules_at(filename, last + 1)
        assert rule["id"] not in rules_at(filename, first - 1)
    direct = [rule for rule, _ in _surveys() if rule["kind"] == "invalidate"]
    assert any(rule["module"] == "SolutionStructs/Solution.py" for rule in direct)


@pytest.mark.slow
@pytest.mark.resource
def test_grid_query_initialization_stays_within_its_memory_budget():
    """Activation, the oracle and one answer of the 8,192-slot Grid file take at most 1.5 GB."""
    path = shipped(GRID)
    script = (
        "import resource, sys\n"
        "from tensilelite.Kintsugi.space.query import Oracle, why\n"
        "from tensilelite.Kintsugi.space.activate import activation\n"
        "from tensilelite.Kintsugi.space.schema import slot_states\n"
        f"act = activation({str(path)!r})\n"
        "slot = slot_states(act.document['witnesses'][0]).index('accepted')\n"
        "oracle = Oracle(act, slot)\n"
        "oracle.ask({'DepthU': 32})\n"
        "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)\n"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", script], cwd=PACKAGE, capture_output=True, timeout=900
    )
    assert result.returncode == 0, result.stderr.decode()[-2000:]
    peak_mb = int(result.stdout.split()[-1]) / 1024
    assert peak_mb <= 1536, f"{peak_mb:.0f} MB"
