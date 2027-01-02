# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Evidence attaches to witnesses without changing them, and never becomes one."""

import ast
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from ..space import evidence, schema
from ..space.activate import activate
from ..space.evidence import (
    BLIND,
    TIE,
    attach,
    comparison,
    forecast,
    forecast_text,
    frozen,
    invocation,
    joins,
    move,
    realization,
    record,
    request,
    rules_for_message,
    strip_evidence,
    validate_evidence,
    witness_subject,
)
from ..space.schema import (
    SpaceError,
    identity,
    light,
    row_index,
    row_key,
    validate,
    validate_query,
)
from .space_cases import oracle_queries, space_cli

PRODUCER = {"name": "test"}
QUERIES = Path(__file__).with_name("fixtures") / "phase3_queries_gfx942.json"
GENERATOR = Path(__file__).resolve().parents[2]
SOLUTION = "SolutionStructs/Solution.py"


@pytest.fixture(scope="module")
def document(logic_file):
    return activate(logic_file)


@pytest.fixture(scope="module")
def queries():
    """The oracle's records for the six requests of the saved queries file, asked once."""
    return oracle_queries()


def stored(document, slot=0):
    return document["witnesses"][0]["ids"][slot]


def key(document, row):
    return row_key(row_index(document["witnesses"][0]), row)


def launch_move(document, slot=0, value=4):
    # Exact row ``slot`` of the fixture selects slot ``slot``.
    witness = stored(document, slot)
    pins = {"launch/GlobalSplitU": value}
    return move(witness, slot, pins, "launch", result=witness, row=slot)


def pair(document, base=0, trial=1, row=0, launch=None):
    at = key(document, row)
    first = invocation(stored(document, base), base, row, at, {}, device="gfx942")
    second = invocation(stored(document, trial), trial, row, at, launch or {}, device="gfx942")
    return comparison(first, second)


def reads(consumed):
    return {
        "copy": "returned",
        "identified": True,
        "copies": 1,
        "consumed": consumed,
        "read": consumed,
        "union": consumed,
        "discarded": [],
    }


def asked(document, queries):
    """The fixture with the oracle's query records (moves and why), as the oracle writes them."""
    return dict(document, queries=deepcopy(queries))


def storing(logic_file, directory, **values):
    """The document of a copy of the fixture whose first kernel also stores ``values``."""
    data = yaml.safe_load(logic_file.read_bytes())
    data["Solutions"][0].update(values)
    copy = directory / logic_file.name
    copy.write_text(yaml.safe_dump(data), encoding="utf-8")
    return activate(copy)


def reject_call(source, function, text):
    """The one ``reject`` call in ``function`` whose message holds ``text``.

    ``source`` is the syntax tree of a generator module. The call is found by the function
    around it and by its text, without the rule inventory.
    """
    found = [
        call
        for scope in ast.walk(source)
        if isinstance(scope, ast.FunctionDef) and scope.name == function
        for call in ast.walk(scope)
        if isinstance(call, ast.Call)
        and getattr(call.func, "id", None) == "reject"
        and any(
            isinstance(part, ast.Constant) and isinstance(part.value, str) and text in part.value
            for part in ast.walk(call)
        )
    ]
    assert len(found) == 1, (function, text, [call.lineno for call in found])
    return found[0]


def some_records(document):
    witness = stored(document)
    return [
        record(
            launch_move(document),
            "move",
            {"state": "accepted", "realization": ["launch_override"]},
            producer=PRODUCER,
            source_digest=None,
        ),
        record(
            request(witness, 0, {"solution/DepthU": 4096}, row=0),
            "refusal",
            {"reasons": ["Kernel Uses 98816 > 65536 bytes of LDS"]},
            producer=PRODUCER,
            source_digest=None,
        ),
        record(
            pair(document),
            "forecast",
            forecast("ok", model="m", base_us=100.0, trial_us=94.0),
            producer=PRODUCER,
            source_digest=None,
        ),
        record(
            witness_subject(witness, 0),
            "reads",
            reads(["solution/DepthU"]),
            producer=PRODUCER,
            source_digest=None,
        ),
        record(
            {"kind": "unbound"},
            "unbound",
            {"reason": "no witness section holds this logic file", "fact": {"to": 1}},
            producer=PRODUCER,
            source_digest="0" * 64,
        ),
    ]


def test_the_evidence_module_needs_only_the_standard_library():
    tree = ast.parse(Path(evidence.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.add(node.module.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.module == "schema", node.module
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}, imported


def test_attaching_evidence_changes_no_byte_of_catalog_witnesses_or_queries(document, queries):
    before = json.dumps(document, sort_keys=True)
    frozen_before = frozen(document)
    attached = attach(document, some_records(document))
    validate(attached)
    assert json.dumps(document, sort_keys=True) == before  # the input is not mutated
    assert frozen(attached) == frozen_before
    for name in ("catalog", "witnesses", "queries"):
        assert attached[name] is document[name]
    assert len(attached["evidence"]) == 5
    # Real oracle queries keep every byte too.
    queried = asked(document, queries)
    written = json.dumps(queried["queries"], sort_keys=True)
    with_queries = attach(queried, some_records(document))
    assert json.dumps(with_queries["queries"], sort_keys=True) == written
    assert frozen(with_queries) == frozen(queried)
    # Records are kept once, sorted by identifier, whatever order they come in.
    again = attach(attached, list(reversed(some_records(document))))
    assert again["evidence"] == attached["evidence"]
    # Without any evidence the space still builds, validates and lights the same kernel.
    stripped = strip_evidence(attached)
    validate(stripped)
    assert stripped["evidence"] == []
    assert light(stripped, 0, 0) == light(document, 0, 0) == light(attached, 0, 0)
    assert schema.light(attached, 1)["witness"]["id"] == stored(document, 1)


def test_a_record_never_mints_a_witness(document):
    witness = stored(document)
    with pytest.raises(SpaceError, match="never mints"):
        attach(
            document,
            [
                record(
                    move(witness, 0, {"solution/DepthU": 32}, "fixed", result="f" * 32),
                    "move",
                    {"state": "accepted"},
                    producer=PRODUCER,
                    source_digest=None,
                )
            ],
        )
    with pytest.raises(SpaceError, match="keeps its kernel"):
        attach(
            document,
            [
                record(
                    move(
                        witness, 0, {"launch/GlobalSplitU": 2}, "launch", result=stored(document, 1)
                    ),
                    "move",
                    {"state": "accepted"},
                    producer=PRODUCER,
                    source_digest=None,
                )
            ],
        )
    stranger = witness_subject("0" * 32, 0)
    with pytest.raises(SpaceError, match="stored witness"):
        attach(document, [record(stranger, "reads", {}, producer=PRODUCER, source_digest=None)])
    wrong_slot = witness_subject(witness, 1)
    with pytest.raises(SpaceError, match="stored witness"):
        attach(document, [record(wrong_slot, "reads", {}, producer=PRODUCER, source_digest=None)])
    with pytest.raises(SpaceError, match="stored witness"):
        attach(
            document,
            [
                record(
                    witness_subject(witness, False),
                    "reads",
                    reads([]),
                    producer=PRODUCER,
                    source_digest=None,
                )
            ],
        )


def test_an_unidentified_copy_cannot_claim_consumed_fields(document):
    item = record(
        witness_subject(stored(document), 0),
        "reads",
        dict(reads(["solution/DepthU"]), identified=False),
        producer=PRODUCER,
        source_digest=None,
    )
    with pytest.raises(SpaceError, match="unidentified copy consumes nothing"):
        attach(document, [item])


def test_records_are_checked_whole(document):
    good = attach(document, some_records(document))
    cases = []
    tampered = deepcopy(good)
    tampered["evidence"][0]["payload"]["extra"] = 1
    cases.append((tampered, "identifier is its content"))
    renamed = deepcopy(good)
    renamed["evidence"][0]["payload"] = {"edits": []}
    renamed["evidence"][0]["id"] = evidence.record_id(renamed["evidence"][0])
    cases.append((renamed, "not part of the space"))
    reordered = deepcopy(good)
    reordered["evidence"].reverse()
    cases.append((reordered, "sorted"))
    wrong = deepcopy(good)
    item = next(item for item in wrong["evidence"] if item["kind"] == "reads")
    item["kind"] = "forecast"
    item["id"] = evidence.record_id(item)
    cases.append((wrong, "not about that"))
    for broken, message in cases:
        with pytest.raises(SpaceError, match=message):
            validate(broken)
            validate_evidence(broken)


def test_comparisons_hold_one_row_and_one_device(document):
    zero, one = key(document, 0), key(document, 1)
    first = invocation(stored(document), 0, 0, zero, {}, device="gfx942")
    with pytest.raises(SpaceError, match="one row"):
        comparison(first, invocation(stored(document, 1), 1, 1, one, {}, device="gfx942"))
    with pytest.raises(SpaceError, match="one row"):
        comparison(first, invocation(stored(document, 1), 1, 0, one, {}, device="gfx942"))
    with pytest.raises(SpaceError, match="one device"):
        comparison(first, invocation(stored(document, 1), 1, 0, zero, {}, device="gfx950"))
    with pytest.raises(SpaceError, match="two different"):
        comparison(first, dict(first))

    def measured(base, trial):
        payload = {"measurement": {}, "preview": True}
        return record(
            comparison(base, trial), "measurement", payload, producer=PRODUCER, source_digest=None
        )

    beyond = invocation(stored(document), 0, 99, [1], {}, device="gfx942")
    item = measured(beyond, invocation(stored(document, 1), 1, 99, [1], {}, device="gfx942"))
    with pytest.raises(SpaceError, match="exact row"):
        attach(document, [item])
    # A row's key must be the key that exact row stores, not any key.
    lying = invocation(stored(document), 0, 0, one, {}, device="gfx942")
    item = measured(lying, invocation(stored(document, 1), 1, 0, one, {}, device="gfx942"))
    with pytest.raises(SpaceError, match="not the key of that exact row"):
        attach(document, [item])
    keyless = invocation(stored(document), 0, 0, None, {}, device="gfx942")
    item = measured(keyless, invocation(stored(document, 1), 1, 0, None, {}, device="gfx942"))
    with pytest.raises(SpaceError, match="row has its key"):
        attach(document, [item])
    # A measured structural comparison names one build; a preview may not.
    timed = {"measurement": {}, "preview": False, "base_us": 10.0, "trial_us": 9.0}
    timed["delta_pct"] = -10.0
    for build in (None, "b1"):
        base = invocation(stored(document), 0, 0, zero, {}, device="gfx942", build=build)
        trial = invocation(stored(document, 1), 1, 0, zero, {}, device="gfx942")
        item = record(
            comparison(base, trial), "measurement", timed, producer=PRODUCER, source_digest=None
        )
        with pytest.raises(SpaceError, match="one build"):
            attach(document, [item])
    # The base and the trial keep their order, so reversing a comparison is another one.
    assert pair(document)["id"] != pair(document, 1, 0)["id"]


def test_only_an_ok_forecast_is_a_number():
    ok = forecast("ok", model="m", base_us=100.0, trial_us=94.0)
    assert schema.untyped(ok["delta_pct"]) == pytest.approx(-6.0)
    assert forecast_text(ok) == "-6.00%"
    tie = forecast("ok", model="m", base_us=50.0, trial_us=50.0)
    assert forecast_text(tie) == TIE == "tie"
    assert forecast_text(forecast("blind", model="m")) == BLIND == "model cannot see this change"
    assert forecast_text(forecast("not_asked", model="m")) == "not asked"
    assert forecast_text(forecast("error", model="m", detail="boom")) == "error: boom"
    split = forecast("unsupported", model="m", reason="split-not-read")
    assert forecast_text(split) == evidence.UNSUPPORTED["split-not-read"]
    for status in ("blind", "unsupported", "error", "not_asked"):
        reason = "launch-changed" if status == "unsupported" else None
        payload = forecast(status, model="m", base_us=1.0, trial_us=2.0, reason=reason)
        assert all(payload[name] is None for name in evidence.NUMBERS)
    with pytest.raises(SpaceError, match="names its reason"):
        forecast("unsupported", model="m")
    with pytest.raises(SpaceError, match="unknown forecast status"):
        forecast("maybe", model="m")
    with pytest.raises(SpaceError, match="positive base"):
        forecast("ok", model="m", base_us=0, trial_us=1.0)
    assert evidence.STATUSES == ("ok", "blind", "unsupported", "error", "not_asked")


def test_a_saved_forecast_must_agree_with_its_times(document):
    item = record(
        pair(document),
        "forecast",
        forecast("ok", model="m", base_us=100.0, trial_us=94.0),
        producer=PRODUCER,
        source_digest=None,
    )
    item["payload"]["delta_pct"] = schema.typed(-7.0)
    item["id"] = evidence.record_id(item)
    with pytest.raises(SpaceError, match="follows from its times"):
        attach(document, [item])
    blind = record(
        pair(document),
        "forecast",
        dict(forecast("blind", model="m"), base_us=schema.typed(1.0)),
        producer=PRODUCER,
        source_digest=None,
    )
    with pytest.raises(SpaceError, match="carries no number"):
        attach(document, [blind])
    for times, reason in (
        ({}, "an ok forecast has times"),
        (dict(base_us=True, trial_us=1, delta_pct=0), "positive times"),
    ):
        item["payload"] = dict(status="ok", model="m", **times)
        item["id"] = evidence.record_id(item)
        with pytest.raises(SpaceError, match=reason):
            attach(document, [item])


def test_realization_options_follow_from_the_move(document):
    fields = {field["id"]: field for field in document["catalog"]["fields"]}
    launch = {"launch/GlobalSplitU": 4}
    assert realization(launch, fields, kernel_changed=None) == ["launch_override"]
    assert realization(launch, fields, kernel_changed=False) == [
        "launch_override",
        "rebuild_library",
    ]
    assert realization(launch, fields, kernel_changed=True) == ["rebuild_kernel"]
    assert realization({"launch/GlobalSplitU": 256}, fields, kernel_changed=None) == []
    assert realization({"launch/GlobalSplitU": True}, fields, kernel_changed=None) == []
    assert realization({"launch/M": 4}, fields, kernel_changed=None) == []
    assert realization(launch, fields, kernel_changed=None, supported=False) == []
    assert realization(launch, fields, kernel_changed=None, blocked="DisableOverride") == []
    assert realization({"solution/DepthU": 32}, fields, kernel_changed=True) == ["rebuild_kernel"]
    assert realization({"solution/DepthU": 32}, fields, kernel_changed=False) == ["rebuild_library"]


def test_joins_find_records_by_slot_subject_alias_and_query_move(
    document, queries, logic_file, tmp_path
):
    records = some_records(document)
    subject = records[0]["subject"]
    alias = record(
        subject,
        "alias",
        {"scheme": "logic-row-v1", "id": "a" * 64},
        producer=PRODUCER,
        source_digest=None,
    )
    witness = stored(document)

    def made(subject, kind, payload):
        return record(subject, kind, payload, producer=PRODUCER, source_digest=None)

    pins = {"solution/NumLoadsCoalescedA": 2}
    accepted = next(
        entry
        for query in queries
        for entry in query.get("requests", [])
        if entry["request"] == pins
    )
    assert accepted["state"] == "accepted" and accepted["move"]["mode"] == "fixed"
    # The move stores the request and nothing else, so it reaches the witness of the fixture
    # with that value stored. Loading that file whole derives the witness without the oracle.
    assert accepted["move"]["patch"] == [{"op": "set", "key": "NumLoadsCoalescedA", "value": 2}]
    reached = stored(storing(logic_file, tmp_path, NumLoadsCoalescedA=2))
    assert accepted["move"]["result"] == reached != witness
    fixed = made(move(witness, 0, pins, "fixed"), "move", {"state": "accepted"})
    released = made(
        move(witness, 0, {"mi/MIWaveTile": [2, 8]}, "released"), "move", {"state": "accepted"}
    )
    # A fixed record never joins a released answer, because they answer different requests.
    unreleased = made(
        move(witness, 0, {"mi/MIWaveTile": [2, 8]}, "fixed"), "move", {"state": "accepted"}
    )
    refused = made(
        request(witness, 0, {"solution/NumLoadsCoalescedA": 64}), "refusal", {"reasons": ["no"]}
    )
    undecided = made(
        request(witness, 0, {"solution/NumLoadsCoalescedA": 0}), "refusal", {"reasons": ["no"]}
    )
    extra = [fixed, released, unreleased, refused, undecided]
    attached = attach(asked(document, queries), [*records, alias, *extra])
    found = joins(attached)
    assert found["aliases"][("logic-row-v1", "a" * 64)] == subject
    assert set(found["subjects"][subject["id"]]) == {records[0]["id"], alias["id"]}
    matched = found["queries"]
    assert matched[fixed["id"]]["mode"] == "fixed"
    assert matched[fixed["id"]]["result"] == reached
    assert matched[released["id"]]["mode"] == "released"
    assert matched[released["id"]]["closure"]
    assert matched[refused["id"]]["state"] == "refused"
    for loose in (unreleased, undecided, records[0], records[1], alias):
        assert loose["id"] not in matched
    assert {records[2]["id"], records[3]["id"]} <= set(found["slots"][(0, 0)])
    assert evidence.summary(attached)["forecasts"] == {"ok": 1}
    # An alias that names two subjects is refused.
    twice = made(records[1]["subject"], "alias", alias["payload"])
    with pytest.raises(SpaceError, match="names two subjects"):
        joins(attach(document, [alias, twice]))


def test_query_joins_require_the_context_file_and_base_witness(document, queries):
    section = document["witnesses"][0]
    mismatches = [
        dict(section, context=dict(section["context"], id="0" * 32)),
        dict(section, source=dict(section["source"], logic_sha256="0" * 64)),
        dict(section, ids=list(reversed(section["ids"]))),
    ]
    combined = dict(asked(document, queries), witnesses=[*mismatches, section])
    assert evidence.query_requests(combined, section=0) == []
    rows = evidence.query_requests(asked(document, queries))
    assert rows and evidence.query_requests(combined) == [dict(row, section=3) for row in rows]


def test_queries_join_only_a_document_of_the_generator_that_answered_them(
    document, queries, logic_file, monkeypatch
):
    """A context names the fingerprint of the generator's sources within its identifier.

    The same file activated by sources of another fingerprint is a valid document of
    another context, and the oracle's records join none of its witnesses.
    """
    activation = sys.modules[activate.__module__]  # the package's ``activate`` is the function
    monkeypatch.setattr(activation, "generator_fingerprint", lambda: "0" * 64)
    other = activate(logic_file)
    validate(other)
    here, there = document["witnesses"][0], other["witnesses"][0]
    assert there["context"]["generator"] == "0" * 64 != here["context"]["generator"]
    assert there["context"]["id"] != here["context"]["id"]
    assert there["ids"][0] != here["ids"][0]
    assert other["catalog"]["id"] == document["catalog"]["id"]
    assert there["source"]["logic_sha256"] == here["source"]["logic_sha256"]
    assert evidence.query_requests(asked(document, queries))
    assert evidence.query_requests(asked(other, queries)) == []
    with pytest.raises(SpaceError, match="no stored witness"):
        evidence.check_queries(asked(other, queries))


def test_effective_fields_match_the_selected_slot(document):
    section = document["witnesses"][0]
    target = {f"target/{name}": value for name, value in section["context"]["target"].items()}
    for field in document["catalog"]["fields"]:
        if field["namespace"] == "target" and "assumed" in field:
            target.setdefault(field["id"], field["assumed"])
    for slot in range(section["slots"]):
        values = evidence.effective(section, slot)
        assert target and target.keys().isdisjoint(values)
        assert {**values, **target} == {
            cell["field"]: cell["effective"]
            for cell in light(document, slot)["fields"]
            if "effective" in cell
        }


def test_phase3_queries_are_read_as_the_oracle_wrote_them(document, queries):
    # The rules the records must name are read first, from the catalog and from the
    # generator's own source, before the code under test sees the document.
    inventory = document["catalog"]["rules"]
    source = ast.parse((GENERATOR / SOLUTION).read_text(encoding="utf-8"))

    def rejecting(function, message):
        """The identifier of the reject call with this message, computed from the source.

        A rule is identified by its module, its function, its kind, the syntax of its call
        and its place among equal calls. The catalog must hold one reject rule with the
        message, at that call and under that identifier.
        """
        call = reject_call(source, function, message)
        syntax = hashlib.sha256(ast.dump(call).encode("utf-8")).hexdigest()[:16]
        site = {"module": SOLUTION, "function": function, "kind": "reject"}
        rule = identity("rule", {**site, "syntax": syntax, "ordinal": 0})
        named = [
            entry
            for entry in inventory
            if entry["kind"] == "reject" and message in entry["message"]
        ]
        assert len(named) == 1, message
        assert {**site, "line": call.lineno, "id": rule}.items() <= named[0].items()
        return rule

    lds = rejecting("depthUIteration", "bytes of LDS")
    tile = rejecting(
        "assignDerivedParameters", "MIWaveTile0(%u) should be multiple of VectorWidthA(%u)"
    )
    ids = {rule["id"] for rule in inventory}
    found = evidence.query_requests(asked(document, queries))
    states = {}
    for entry in found:
        states[entry["state"]] = states.get(entry["state"], 0) + 1
    assert states == {"refused": 13, "normalized": 3, "indeterminate": 1, "accepted": 1}
    modes = sorted((entry["move"] or {}).get("mode") or "" for entry in found)
    assert modes.count("fixed") == 1 and modes.count("released") == 10
    for entry in found:
        mode = (entry["move"] or {}).get("mode")
        assert (mode == "fixed") == (entry["state"] == "accepted")
        if mode == "released":
            assert entry["state"] == "refused" and entry["released"]["state"] == "accepted"
    why = {
        next(iter(entry["request"])): entry["rules"] for entry in found if entry["kind"] == "why"
    }
    assert why == {
        "solution/PrefetchGlobalRead": [lds],
        "mi/MIWaveTile": [tile],
        "solution/1LDSBuffer": [],
    }
    assert all(rule in ids for rules in why.values() for rule in rules)


@pytest.mark.parametrize(
    "tamper, message",
    [
        (
            lambda q: next(r for r in q[1]["requests"] if r["state"] == "accepted").pop("move"),
            "exactly an accepted answer",
        ),
        (lambda q: q[1]["moves"].clear(), "accepted answers"),
        (lambda q: q[0].update(catalog="0" * 32), "catalog"),
        (lambda q: q[0]["base"].update(witness="0" * 32), "stored witness"),
        (lambda q: q[2].update(kind="star"), "query kind"),
        (lambda q: q[4]["move"].update(mode="fixed"), "fixed move of a request not accepted"),
    ],
)
def test_query_records_are_checked_against_phase3_rules(document, queries, tamper, message):
    broken = asked(document, queries)
    tamper(broken["queries"])
    with pytest.raises(SpaceError, match=message):
        evidence.check_queries(broken)


def test_saved_queries_join_only_documents_of_the_generator_that_wrote_them(document, queries):
    """The saved file holds the oracle's records of the six requests as one generator wrote them.

    The records name that generator's catalog and context, the logic file and its base
    witness. A document that carries those four joins them, and a document that differs in
    one of them refuses them.
    """
    saved = json.loads(QUERIES.read_text())
    for query in saved:
        validate_query(query)

    def requests(found):
        return [(query["kind"], query.get("field") or query["request"]) for query in found]

    assert requests(saved) == requests(queries)
    assert requests(saved) == [
        ("moves", "solution/1LDSBuffer"),
        ("moves", "solution/NumLoadsCoalescedA"),
        ("moves", "mi/MIWaveTile"),
        ("why", {"solution/PrefetchGlobalRead": 3}),
        ("why", {"mi/MIWaveTile": [2, 8]}),
        ("why", {"solution/1LDSBuffer": -1}),
    ]
    named = {
        (
            query["catalog"],
            query["context"],
            query["source"]["logic_sha256"],
            query["base"]["slot"],
            query["base"]["witness"],
        )
        for query in saved
    }
    assert len(named) == 1
    catalog, context, digest, slot, base = named.pop()
    section = document["witnesses"][0]
    assert slot == 0 and digest == section["source"]["logic_sha256"]
    # The fixture's document under the catalog, the context and the base witness the records
    # name. It stands for a document of the generator that wrote them.
    fitting = dict(
        section, context=dict(section["context"], id=context), ids=[base, *section["ids"][1:]]
    )
    fits = dict(
        document, catalog=dict(document["catalog"], id=catalog), witnesses=[fitting], queries=saved
    )
    evidence.check_queries(fits)
    found = evidence.query_requests(fits)
    states = {}
    for entry in found:
        states[entry["state"]] = states.get(entry["state"], 0) + 1
    assert states == {"refused": 13, "normalized": 3, "indeterminate": 1, "accepted": 1}
    modes = [(entry["move"] or {}).get("mode") for entry in found]
    assert modes.count("fixed") == 1 and modes.count("released") == 10
    fixed = found[modes.index("fixed")]
    assert fixed["request"] == {"solution/NumLoadsCoalescedA": 2}
    assert fixed["move"]["result"] == fixed["result"] == "bc78c3a2d84d11944a173cdeb5f49eb5"
    assert {
        next(iter(entry["request"])): entry["rules"] for entry in found if entry["kind"] == "why"
    } == {
        "solution/PrefetchGlobalRead": ["e6fcd999a6e6573220d17edff4022ce8"],
        "mi/MIWaveTile": ["a417459a5bbf8bb2b473a7abb0388b5a"],
        "solution/1LDSBuffer": [],
    }
    other = "0" * 32
    differing = [
        (dict(fits, catalog=dict(fits["catalog"], id=other)), "another catalog"),
        (dict(fitting, context=dict(fitting["context"], id=other)), "no stored witness"),
        (
            dict(fitting, source=dict(fitting["source"], logic_sha256=other * 2)),
            "no stored witness",
        ),
        (dict(fitting, ids=[other, *fitting["ids"][1:]]), "no stored witness"),
    ]
    for changed, message in differing:
        if "witnesses" not in changed:
            changed = dict(fits, witnesses=[changed])
            assert evidence.query_requests(changed) == []
        with pytest.raises(SpaceError, match=message):
            evidence.check_queries(changed)


def test_rule_templates_match_refusal_texts(document):
    rules = document["catalog"]["rules"]
    found = rules_for_message("Kernel Uses 98816 > 65536 bytes of LDS", rules)
    assert found and all("bytes of LDS" in r["message"] for r in rules if r["id"] in found)
    assert rules_for_message("nothing like any template at all", rules) == []
    # The keys a template formats in are not text, so they never have to appear.
    assert evidence._fragments("Kernel Uses %u > %u bytes of LDS%s MaxLDS") == [
        "Kernel Uses",
        "bytes of LDS",
    ]
    assert evidence._fragments("invalid MIWaveGroup") == ["invalid MIWaveGroup"]


def test_witnesses_can_carry_consumed_reads_without_changing(tmp_path, logic_file):
    plain, read = tmp_path / "plain.json", tmp_path / "reads.json"
    for output, extra in ((plain, ()), (read, ("--reads",))):
        result = space_cli("witnesses", "--logic", logic_file, "-o", output, *extra)
        assert result.returncode == 0, result.stderr.decode()
    plain, read = json.loads(plain.read_bytes()), json.loads(read.read_bytes())
    validate(read)
    assert frozen(read) == frozen(plain) and plain["evidence"] == []
    found = {item["subject"]["slot"]: item["payload"] for item in read["evidence"]}
    assert sorted(found) == [0, 1]
    for payload in found.values():
        assert payload["identified"] and payload["copy"] == "returned"
        assert "solution/DepthU" in payload["consumed"] and "mi/MIWaveTile" in payload["consumed"]
        assert payload["hint"] == "returned-copy" and payload["read"] == payload["consumed"]
        assert set(payload["consumed"]) <= set(payload["union"])
        assert set(payload["discarded"]) == set(payload["union"]) - set(payload["consumed"])
        containers = {"unclassified/ProblemType", "unclassified/InternalSupportParams"}
        assert not containers & set(payload["read"])
    # Saved evidence attaches the same way; a record that names no witness is refused.
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps(read["evidence"]))
    again = tmp_path / "again.json"
    result = space_cli("witnesses", "--logic", logic_file, "--evidence", saved, "-o", again)
    assert result.returncode == 0, result.stderr.decode()
    assert json.loads(again.read_bytes()) == read
    broken = [dict(read["evidence"][0], subject=witness_subject("0" * 32, 0))]
    broken[0]["id"] = evidence.record_id(broken[0])
    saved.write_text(json.dumps(broken))
    result = space_cli("witnesses", "--logic", logic_file, "--evidence", saved, "-o", again)
    assert result.returncode != 0 and b"stored witness" in result.stderr


def test_evidence_input_and_output_never_alias(tmp_path, logic_file):
    saved = tmp_path / "saved.json"
    saved.write_text("[]")
    result = space_cli("witnesses", "--logic", logic_file, "--evidence", saved, "-o", saved)
    assert result.returncode == 2 and b"cannot overwrite --evidence input" in result.stderr
    assert saved.read_text() == "[]"
    # The path is compared resolved, not as typed.
    alias = tmp_path / "sub" / ".." / "saved.json"
    (tmp_path / "sub").mkdir()
    result = space_cli("witnesses", "--logic", logic_file, "--evidence", saved, "-o", alias)
    assert result.returncode == 2 and saved.read_text() == "[]"


@pytest.mark.parametrize(
    "content, message",
    [
        ({"schema": "kintsugi.report/1", "candidates": []}, b"no evidence list"),
        ({"evidence": "x"}, b"no evidence list"),
        ([1, 2], b"is not a mapping"),
        ("{not json", b"not JSON"),
    ],
)
def test_malformed_evidence_is_refused_without_a_traceback(tmp_path, logic_file, content, message):
    saved = tmp_path / "saved.json"
    saved.write_text(content if isinstance(content, str) else json.dumps(content))
    output = tmp_path / "out.json"
    result = space_cli("witnesses", "--logic", logic_file, "--evidence", saved, "-o", output)
    assert result.returncode == 2 and message in result.stderr, result.stderr.decode()
    assert b"Traceback" not in result.stderr and not output.exists()


def test_the_example_report_is_not_evidence(tmp_path, logic_file):
    example = Path(__file__).parents[4] / "utilities/kintsugi/tests/fixtures/viz/example.json"
    output = tmp_path / "out.json"
    result = space_cli("witnesses", "--logic", logic_file, "--evidence", example, "-o", output)
    assert result.returncode == 2 and b"Traceback" not in result.stderr
    assert b"no evidence list" in result.stderr


def test_a_failed_write_leaves_the_previous_output(tmp_path, logic_file):
    output = tmp_path / "out.json"
    output.write_text("previous")
    broken = tmp_path / "broken.json"
    broken.write_text("{}")
    result = space_cli("witnesses", "--logic", logic_file, "--evidence", broken, "-o", output)
    assert result.returncode == 2 and output.read_text() == "previous"
    assert {path.name for path in tmp_path.iterdir()} == {"out.json", "broken.json"}


def test_reads_attach_only_to_the_file_they_were_derived_from(document, logic_file):
    from ..space.copies import consumed_records

    other = logic_file.with_name("gfx950.yaml")
    with pytest.raises(SpaceError, match="not a logic file this document was activated from"):
        consumed_records(document, other)
    # A document whose section has another slot count is refused, never truncated.
    fewer = deepcopy(document)
    section = fewer["witnesses"][0]
    section["slots"] = 1
    with pytest.raises(SpaceError, match="2 solutions, but its witness section has 1 slots"):
        consumed_records(fewer, logic_file)
    # The records name the section the file was activated as, not the first one.
    two = dict(document, witnesses=[deepcopy(document["witnesses"][0])] * 2)
    two["witnesses"][0] = dict(
        two["witnesses"][0], source=dict(section["source"], logic_sha256="0" * 64)
    )
    found = consumed_records(two, logic_file)
    assert found and {item["subject"]["section"] for item in found} == {1}


def test_a_copy_of_an_untraced_merge_stays_unidentified():
    from ..derivation_trace import DerivationTrace
    from ..space.copies import CopyLedger, _CopyState, _identified

    trace, ledger = DerivationTrace(), CopyLedger()
    state = _CopyState({"A": 1}, trace, "", ledger)
    state.update({"B": 2})  # values whose reads nobody saw
    assert not _identified(ledger, state.copy_id, set())
    copied = deepcopy(state)
    assert copied.copy_id != state.copy_id
    assert not _identified(ledger, copied.copy_id, set())
    # A copy of a copy that merged a traced copy keeps that source too.
    clean = _CopyState({"A": 1}, trace, "", ledger)
    other = _CopyState({"C": 3}, trace, "", ledger)
    other["C"]
    clean.update(other)
    child = deepcopy(clean)
    assert ledger.sources[child.copy_id] == [other.copy_id]
    assert "C" in ledger.reads[child.copy_id]
    assert _identified(ledger, child.copy_id, set())
    clean.clear()
    assert _identified(ledger, clean.copy_id, set()) and ledger.sources[clean.copy_id] == []


def test_writing_back_values_a_copy_returned_keeps_it_identified():
    """The generator saves some scalars of a state before a retry and restores them with
    ``update``. The copy stays identified after the restore. Any other plain mapping leaves
    it unidentified."""
    from types import MappingProxyType

    from ..derivation_trace import DerivationTrace
    from ..space.copies import CopyLedger, _CopyState, _identified

    trace, ledger = DerivationTrace(), CopyLedger()
    content = {"A": 10**6, "B": -1, "C": 3, "L": [2]}

    def identified(state):
        return _identified(ledger, state.copy_id, set())

    state = _CopyState(dict(content), trace, "", ledger)
    saved = {key: state[key] for key in ("A", "B", "Absent") if key in state}
    state["A"], state["B"] = 5, 6
    state.update(saved)
    assert (state["A"], state["B"]) == (10**6, -1)
    assert identified(state)
    # ``get`` holds the value it returns for a present key. It does not hold a default.
    fetched = {"C": state.get("C"), "D": state.get("D", 4)}
    state.update({"C": fetched["C"]})
    assert identified(state)
    state.update(fetched)
    assert not identified(state)
    # A copy made after the save never returned the saved values itself.
    parent = _CopyState(dict(content), trace, "", ledger)
    kept = {"A": parent["A"]}
    child = deepcopy(parent)
    child.update(kept)
    assert identified(parent) and not identified(child)
    # An equal scalar that is another object, a key the copy never read, a container even
    # when the copy returned it, and a mapping that is not a ``dict`` are of unknown origin.
    for mapping in (
        lambda read: {"A": int("1000000")},
        lambda read: {"C": 3},
        lambda read: {"L": read["L"]},
        lambda read: MappingProxyType({"A": read["A"]}),
    ):
        fresh = _CopyState(dict(content), trace, "", ledger)
        read = {key: fresh[key] for key in ("A", "L")}
        fresh.update(mapping(read))
        assert not identified(fresh)
    # ``clear`` forgets what the copy returned, as it forgets its reads.
    emptied = _CopyState({"A": 1}, trace, "", ledger)
    kept = {"A": emptied["A"]}
    emptied.clear()
    emptied.update(kept)
    assert not identified(emptied)
