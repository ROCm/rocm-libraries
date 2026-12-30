# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The frozen ``kintsugi.space/1`` contract of typed values, support, strokes, request states."""

import ast
import base64
import sys
from itertools import combinations
from pathlib import Path

import pytest

from ..space import schema
from ..space.schema import (
    SpaceError,
    classify,
    decode_column,
    encode_column,
    light,
    pack_integers,
    row_index,
    row_key,
    strokes,
    support,
    typed,
    unpack_integers,
    untyped,
    validate,
    value_key,
)

CONTEXT = "context-a"


def witness(name, values, *, profile="logic-load", context=CONTEXT, state="accepted"):
    bound = {field: value_key(typed(value)) for field, value in values.items()}
    return {
        "id": name,
        "profile": profile,
        "context": context,
        "state": state,
        "effective": bound,
        "requested": dict(bound),
    }


def pins(values):
    return [(field, "effective", typed(value)) for field, value in values.items()]


def test_contract_names_are_frozen():
    assert schema.SCHEMA == "kintsugi.space/1"
    assert schema.SECTIONS == ("catalog", "witnesses", "queries", "evidence")
    assert schema.PROFILES == ("logic-load", "benchmark-config")
    assert schema.SCOPES == ("isolated", "full")
    assert schema.REQUEST_STATES == (
        "accepted",
        "refused",
        "normalized",
        "indeterminate",
        "unprobed",
    )
    assert schema.ORIGINS == ("stored", "file-default", "generator-default", "derived")
    assert schema.DISTINCT_STROKES == 12
    assert "kintsugi.graph" not in schema.SCHEMA


def test_schema_needs_only_the_standard_library():
    """A reader without the generator imports the contract, which imports nothing of TensileLite."""
    tree = ast.parse(Path(schema.__file__).read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "the contract imports no sibling module"
            modules.add(node.module.partition(".")[0])
    assert modules <= set(sys.stdlib_module_names)


def test_typed_values_keep_their_type():
    keys = [value_key(typed(value)) for value in (True, 1, 1.0, "1", None, [1], "True", "true")]
    assert len(set(keys)) == len(keys)
    assert value_key(typed(True)) != value_key(typed(1))
    assert value_key(typed((8, 4))) == value_key(typed([8, 4]))  # tuples are atomic sequences
    assert typed(2**60) == {"i": str(2**60)} and untyped(typed(2**60)) == 2**60
    assert typed(0.25) == {"f": "0.25"} and type(untyped(typed(1.0))) is float
    assert typed({1: "a", "1": 2}) == {"m": [["1", 2], [1, "a"]]}  # integer keys stay integers
    assert untyped(typed({3: [1, 2], 2: None})) == {3: [1, 2], 2: None}
    assert typed({3, 1}) == typed(frozenset([1, 3])) == {"s": [1, 3]}
    assert untyped({"s": [1, 3]}) == (1, 3)
    with pytest.raises(SpaceError, match="unknown value tag"):
        untyped({"future": []})
    assert [pair[0] for pair in typed({3: 0, 2: 0})["m"]] == [2, 3]  # integer keys, fixed order
    for value in (True, 1, -1, 0.5, "x", None, [1, [2, True]], {"a": 1}):
        assert untyped(typed(value)) == value and type(untyped(typed(value))) is type(value)
    with pytest.raises(SpaceError):
        typed(float("nan"))
    with pytest.raises(SpaceError):
        typed(object())


def test_identities_separate_kinds_and_content():
    assert schema.identity("witness", {"a": 1}) != schema.identity("context", {"a": 1})
    assert schema.identity("witness", {"a": 1}) != schema.identity("witness", {"a": True})
    assert schema.identity("witness", {"a": 1, "b": 2}) == schema.identity(
        "witness", {"b": 2, "a": 1}
    )


def test_columns_round_trip():
    for column in ([3] * 5, [0, -1, 5, 62], [0, 63, -1], list(range(200))):
        assert decode_column(encode_column(column), len(column)) == column
    assert encode_column([7, 7]) == 7 and isinstance(encode_column([0, 1]), str)
    numbers = [5, 3, -7, 2**40, 0, 0, 16384]
    assert unpack_integers(pack_integers(numbers)) == numbers
    with pytest.raises(SpaceError):
        unpack_integers(pack_integers([2**20])[:-1])


# The tile rule accepts three triples of (WorkGroup, ThreadTile, MacroTile). Each pair of the
# fourth appears in an accepted triple, and the fourth itself is refused.
TILE = ("solution/WorkGroup", "solution/ThreadTile", "solution/MacroTile")
ACCEPTED = (
    ([16, 8, 1], [8, 4], [128, 32]),
    ([16, 8, 1], [4, 4], [64, 32]),
    ([8, 8, 1], [8, 4], [64, 32]),
)
REFUSED = ([16, 8, 1], [8, 4], [64, 32])


def test_tile_counterexample_has_no_support_although_each_pair_has():
    rows = [witness(f"w{index}", dict(zip(TILE, triple))) for index, triple in enumerate(ACCEPTED)]
    request = dict(zip(TILE, REFUSED))
    for pair in combinations(TILE, 2):
        chosen = pins({field: request[field] for field in pair})
        assert support(rows, chosen, profile="logic-load", context=CONTEXT), pair
    assert support(rows, pins(request), profile="logic-load", context=CONTEXT) == []
    for triple in ACCEPTED:
        found = support(rows, pins(dict(zip(TILE, triple))), profile="logic-load", context=CONTEXT)
        assert len(found) == 1


def test_support_never_crosses_profiles_or_contexts():
    values = {"solution/DepthU": 64, "solution/1LDSBuffer": 1}
    rows = [
        witness("a", values),
        witness("b", values, profile="benchmark-config"),
        witness("c", values, context="another-architecture"),
        witness("d", values, context="another-problem-type"),
        witness("e", values, state="indeterminate"),
        witness("f", values, state="refused"),
    ]
    chosen = pins(values)
    assert [row["id"] for row in support(rows, chosen, profile="logic-load", context=CONTEXT)] == [
        "a"
    ]
    other = support(rows, chosen, profile="benchmark-config", context=CONTEXT)
    assert [row["id"] for row in other] == ["b"]
    arch = support(rows, chosen, profile="logic-load", context="another-architecture")
    assert [row["id"] for row in arch] == ["c"]
    seen = [
        {row["id"] for row in support(rows, chosen, profile=profile, context=context)}
        for profile in schema.PROFILES
        for context in (CONTEXT, "another-architecture", "another-problem-type")
    ]
    assert all(not first & second for first, second in combinations(seen, 2))
    with pytest.raises(SpaceError):
        support(rows, chosen, profile="replay", context=CONTEXT)
    with pytest.raises(SpaceError):
        support(rows, [("solution/DepthU", "launch", 64)], profile="logic-load", context=CONTEXT)


def test_support_distinguishes_facets_and_types():
    row = witness("a", {"solution/1LDSBuffer": 1})
    row["requested"]["solution/1LDSBuffer"] = value_key(typed(-1))
    asked = [("solution/1LDSBuffer", "requested", -1)]
    assert support([row], asked, profile="logic-load", context=CONTEXT)
    held = [("solution/1LDSBuffer", "effective", -1)]
    assert not support([row], held, profile="logic-load", context=CONTEXT)
    flag = [("solution/1LDSBuffer", "effective", True)]
    assert not support([row], flag, profile="logic-load", context=CONTEXT)


def test_strokes_never_join_two_witnesses():
    rows = [witness(f"w{index}", dict(zip(TILE, triple))) for index, triple in enumerate(ACCEPTED)]
    drawn = strokes(rows, ["w0", "w1", "w2"], TILE)
    assert len(drawn) == 6
    cells = {row["id"]: row["effective"] for row in rows}
    for stroke in drawn:
        owner = stroke["witness"]
        assert stroke["from"]["witness"] == stroke["to"]["witness"] == owner
        for end in (stroke["from"], stroke["to"]):
            assert cells[owner][end["field"]] == end["value"]
    # The refused triple is lit cell by cell by the three witnesses, yet draws no stroke.
    assert strokes(rows, ["spliced"], TILE) == []
    assert strokes(rows, [], TILE) == []
    refused = dict(zip(TILE, (value_key(typed(value)) for value in REFUSED)))
    routes = [
        {
            stroke["from"]["field"]: stroke["from"]["value"],
            stroke["to"]["field"]: stroke["to"]["value"],
        }
        for stroke in drawn
    ]
    by_witness = {}
    for stroke, route in zip(drawn, routes):
        by_witness.setdefault(stroke["witness"], {}).update(route)
    assert refused not in by_witness.values()


def test_a_large_selection_is_counts_not_strokes():
    rows = [
        witness(f"w{index}", {"solution/DepthU": index, "solution/K": 1}) for index in range(13)
    ]
    order = ("solution/DepthU", "solution/K")
    assert len(strokes(rows, [row["id"] for row in rows[:12]], order)) == 12
    assert strokes(rows, [row["id"] for row in rows], order) == []
    refused = [witness("r", {"solution/DepthU": 1, "solution/K": 1}, state="refused")]
    assert strokes(refused, ["r"], order) == []


def verdict(**fields):
    return {
        "legal": False,
        "reject_reasons": [],
        "replaced": False,
        "indeterminate": None,
        **fields,
    }


def test_classifier_gives_each_request_one_state():
    assert classify(None) == "unprobed"
    assert classify(verdict(legal=True)) == "accepted"
    assert classify(verdict(reject_reasons=["Kernel Uses 99328 > 65536 bytes of LDS"])) == "refused"
    replaced = verdict(replaced=True, reject_reasons=["TensileLite normalized 1LDSBuffer to 1"])
    assert classify(replaced) == "normalized"
    bypassed = verdict(
        indeterminate="NoReject suppresses the candidate's legality checks",
        reject_reasons=["NoReject suppresses the candidate's legality checks"],
    )
    assert classify(bypassed) == "indeterminate"
    assert classify(verdict(legal=True, indeterminate="bypassed")) == "indeterminate"
    assert classify(error=RuntimeError("no compiler")) == "indeterminate"
    assert classify(verdict(legal=True), error=KeyError("x")) == "indeterminate"
    raised = verdict(reject_reasons=["TensileLite raised KeyError: 'MIBlock'"])
    assert classify(raised) == "indeterminate"
    assert classify(verdict()) == "indeterminate"  # refused without any reason
    for state in (classify(None), classify(replaced), classify(bypassed), classify(raised)):
        assert state in schema.REQUEST_STATES


def packed(numbers):
    return base64.b64encode(pack_integers(numbers)).decode("ascii")


def sealed(section):
    """Give a section's context the identifier and capability hash its fields give, and
    its slots the identifiers that context gives them."""
    context = section["context"]
    context["capabilities"] = schema.content_hash(context.setdefault("target", {}))
    context["id"] = schema.identity(
        "context", {key: value for key, value in context.items() if key not in ("id", "target")}
    )
    section["ids"] = schema.witness_ids(section)
    return section


def document():
    """Two witnesses of two fields, DepthU, which has a default, and a derived MacroTile0."""
    fields = [
        {
            "id": "solution/DepthU",
            "name": "DepthU",
            "lane": "depth",
            "at": [0, 0, 0],
            "default": -1,
        },
        {"id": "derived/MacroTile0", "name": "MacroTile0", "lane": "depth", "at": [0, 0, 1]},
        {"id": "record/SolutionIndex", "name": "SolutionIndex", "lane": "depth", "at": [0, 0, 2]},
    ]
    section = {
        "profile": "logic-load",
        "scope": "full",
        "context": {"id": "c", "profile": "logic-load"},
        "source": {
            "logic_file": "logic.yaml",
            "logic_sha256": "0" * 64,
            "library_type": "Matching",
            "layout": "Equality",
        },
        "attestation": {
            "derives": {"profile": "logic-load", "scope": "full"},
            "type_mismatches": 0,
        },
        "slots": 2,
        "states": 0,
        "unchecked": {},
        "refused": {},
        "mismatched": {},
        "columns": {
            "solution/DepthU": {"values": [32, 64], "e": "BC", "o": 0},
            "derived/MacroTile0": {"values": [128, 256], "e": "CB", "o": 3},
            "record/SolutionIndex": {"values": [0, 1], "e": "BC", "o": 0},
        },
        "rows": {
            "state": "accepted",
            "count": 2,
            "sizes": [packed([4096, 8]), packed([1024, 8]), packed([1, 1]), packed([16, 2])],
            "width": 4,
            "slot": packed([1, 0]),
        },
    }
    sealed(section)
    return {
        "schema": schema.SCHEMA,
        "catalog": {"id": "k", "lanes": [{"id": "depth"}], "fields": fields},
        "witnesses": [section],
        "queries": [],
        "evidence": [],
    }


def test_a_context_identifier_covers_the_generator_it_names():
    """A context that names another generator is another context, with other witnesses."""
    made = document()
    section = made["witnesses"][0]
    before, ids = section["context"]["id"], list(section["ids"])
    section["context"]["generator"] = "0" * 64
    with pytest.raises(SpaceError, match="context identifier is not that of its fields"):
        validate(made)
    sealed(section)
    validate(made)
    assert section["context"]["id"] != before and section["ids"] != ids


def test_document_invariants():
    validate(document())
    rows = schema.witness_rows(document()["witnesses"][0])
    assert [row["effective"]["solution/DepthU"] for row in rows] == ["32", "64"]

    def broken(change):
        changed = document()
        change(changed)
        with pytest.raises(SpaceError):
            validate(changed)

    broken(lambda d: d.update(schema="kintsugi.graph/2"))
    broken(lambda d: d.pop("queries"))
    broken(lambda d: d.update(edges=[]))
    broken(lambda d: d["witnesses"][0].update(profile="replay"))
    broken(lambda d: d["witnesses"][0].update(scope="sampled"))
    broken(lambda d: d["witnesses"][0].pop("scope"))
    broken(lambda d: d["witnesses"][0]["context"].update(profile="benchmark-config"))
    broken(lambda d: d["witnesses"][0].update(ids=["a"]))
    broken(lambda d: d["witnesses"][0].update(ids=["a", "b"]))  # not what the columns give
    broken(lambda d: d["witnesses"][0]["columns"].update({"solution/Unknown": {}}))
    broken(lambda d: d["witnesses"][0]["columns"]["solution/DepthU"].update(values=[32, 32]))
    broken(lambda d: d["witnesses"][0]["columns"]["solution/DepthU"].update(e="BD"))
    broken(lambda d: d["witnesses"][0].update(unchecked={"0": "NoReject"}))
    broken(lambda d: d["witnesses"][0]["rows"].update(state="indeterminate"))
    broken(lambda d: d["catalog"]["fields"].append({"id": "edit/DepthU", "lane": "depth"}))
    # No outcome, guard or edit node, and no pairwise edge, anywhere in the document.
    for name in ("outcome", "guard", "edit", "edges", "candidates", "nodes"):
        broken(lambda d, name=name: d["evidence"].append({name: 1}))
        broken(lambda d, name=name: d["witnesses"][0].update({name: []}))


def test_a_witness_is_a_complete_assignment():
    """validate() refuses a section whose columns do not hold what its witnesses bind."""
    valid = document()
    validate(valid)
    assert len(set(valid["witnesses"][0]["ids"])) == 2

    def broken(change, match):
        changed = document()
        change(changed["witnesses"][0])
        with pytest.raises(SpaceError, match=match):
            validate(changed)

    # Without the completeness check, a section with no columns would pass as two "accepted"
    # witnesses.
    broken(lambda s: s.update(columns={}), "has a default")
    broken(lambda s: s["columns"].pop("solution/DepthU"), "has a default")
    broken(lambda s: s["columns"].pop("derived/MacroTile0"), "identifiers")
    broken(lambda s: s["columns"]["derived/MacroTile0"].update(values=[128, 512]), "identifiers")
    broken(lambda s: s["columns"]["derived/MacroTile0"].update(e="BC"), "identifiers")
    broken(lambda s: s["columns"]["solution/DepthU"].update(e="AC", r="BC"), "accepted slot 0")
    broken(lambda s: s["columns"]["solution/DepthU"].update(e="AC", r="AC", o="AB"), "no request")
    broken(lambda s: s["columns"]["solution/DepthU"].pop("o"), "origins")
    broken(lambda s: s["columns"]["solution/DepthU"].update(o=-1), "origin")
    broken(lambda s: s["columns"]["derived/MacroTile0"].update(r="BB"), "derived value")
    broken(lambda s: s["columns"]["solution/DepthU"].update(same=[[0, 5]]), "equal values")
    # Bookkeeping is an occurrence. It changes no identifier, yet it must still be sound.
    record = document()
    record["witnesses"][0]["columns"]["record/SolutionIndex"].update(values=[7, 9])
    validate(record)
    assert record["witnesses"][0]["ids"] == valid["witnesses"][0]["ids"]


def test_attestations_are_reconciled_with_the_slot_states():
    def changed(change):
        made = document()
        change(made["witnesses"][0])
        made["witnesses"][0]["ids"] = schema.witness_ids(made["witnesses"][0])
        return made

    def broken(change, match):
        with pytest.raises(SpaceError, match=match):
            validate(changed(change))

    broken(lambda s: s.pop("attestation"), "attestation")
    broken(lambda s: s["attestation"].update(derives={"profile": "logic-load"}), "attestation")
    broken(lambda s: s.update(scope="isolated"), "attestation")
    broken(lambda s: s["attestation"].update(type_mismatches=-1), "type-mismatch")
    broken(lambda s: s["attestation"].update(type_mismatches=1), "names its slots")
    broken(lambda s: s.update(mismatched={"0": ["DepthU is bool"]}), "names its slots")

    def refuse(section):
        section.update(states="CB", refused={"0": "a type mismatch"})
        section.update(mismatched={"0": ["DepthU is bool"]})
        section["attestation"].update(type_mismatches=1)

    validate(changed(refuse))
    broken(lambda s: (refuse(s), s.update(states=0, refused={})), "never accepted")
    # A state names its cause, and a cause names a slot in that state.
    broken(lambda s: s.update(states="CB"), "refused")
    broken(lambda s: s.update(states="EB"), "unchecked")
    broken(lambda s: s.update(refused={"0": "invalid"}), "refused")
    broken(lambda s: s.update(states="EB", unchecked={"0": ""}), "says why")
    broken(lambda s: s.update(states="DB"), "accepted, refused or indeterminate")
    unchecked = changed(lambda s: s.update(states="EB", unchecked={"0": "NoReject"}))
    validate(unchecked)
    rows = schema.witness_rows(unchecked["witnesses"][0])
    context = unchecked["witnesses"][0]["context"]["id"]
    assert [row["slot"] for row in support(rows, [], profile="logic-load", context=context)] == [1]


def test_row_index_contents_are_checked():
    index = row_index(document()["witnesses"][0])
    assert index["slot"] == [1, 0] and index["width"] == [4, 4]
    assert row_key(index, 0) == [4096, 1024, 1, 16] and row_key(index, 1) == [8, 8, 1, 2]

    def broken(change, match):
        changed = document()
        change(changed["witnesses"][0]["rows"])
        with pytest.raises(SpaceError, match=match):
            validate(changed)

    broken(lambda rows: rows.update(slot=packed([1, 2])), "slot the file lacks")
    broken(lambda rows: rows.update(slot=packed([1, -1])), "slot the file lacks")
    broken(lambda rows: rows.update(slot=packed([1])), "one slot per row")
    broken(lambda rows: rows.update(count=3), "one slot per row")
    broken(lambda rows: rows["sizes"].__setitem__(0, packed([4096])), "ragged")
    broken(lambda rows: rows.update(sizes=rows["sizes"][:3]), "wider")
    broken(lambda rows: rows.update(width=3), "unused size column")
    broken(lambda rows: rows.update(width=packed([4])), "one width per row")
    broken(lambda rows: rows.update(width=packed([4, 3])), "beyond its width")
    broken(lambda rows: rows["sizes"].__setitem__(0, packed([2**53, 8])), "represent")
    broken(lambda rows: rows.update(slot="not base64!"), "packed column")
    broken(lambda rows: rows.pop("sizes"), "size columns")


def test_rows_of_different_widths_keep_their_whole_key():
    """A six-component key beside a four-component one. Neither is cut to the shorter."""
    keys = [[4096, 1024, 1, 16384], [3, 5, 7, 11, 13, 2**40], [9, 9]]
    made = document()
    section = made["witnesses"][0]
    widest = max(map(len, keys))
    section["rows"] = {
        "state": "accepted",
        "count": 3,
        "sizes": [
            packed(key[place] if place < len(key) else 0 for key in keys) for place in range(widest)
        ],
        "width": packed(map(len, keys)),
        "slot": packed([0, 1, 1]),
    }
    validate(made)
    index = row_index(section)
    assert [row_key(index, row) for row in range(3)] == keys
    lit = light(made, 1, row=1)["row"]
    assert lit["sizes"] == keys[1] and lit["launch"]["launch/M"] == 3
    short = light(made, 1, row=2)["row"]
    assert short["sizes"] == [9, 9] and "launch" not in short and "fewer sizes" in short["cause"]
    assert unpack_integers(pack_integers([2**53 - 1, -(2**53 - 1), 2**40])) == [
        2**53 - 1,
        -(2**53 - 1),
        2**40,
    ]


def test_strokes_follow_the_selected_occurrence_of_a_duplicated_witness():
    """Two slots with one identifier. A (witness, slot) selection never returns the other slot."""
    order = ("record/SolutionIndex", "solution/DepthU")
    rows = []
    for slot, index in enumerate((0, 1, 2)):
        row = witness("w" if slot != 1 else "x", {order[0]: index, order[1]: 64})
        rows.append({**row, "slot": slot})
    for slot in (0, 2):
        (stroke,) = strokes(rows, [("w", slot)], order)
        assert stroke["slot"] == slot and stroke["witness"] == "w"
        assert stroke["from"]["value"] == rows[slot]["effective"][order[0]]
    both = strokes(rows, ["w"], order)
    assert [stroke["slot"] for stroke in both] == [0, 2]
    assert [stroke["from"]["value"] for stroke in both] == ["0", "2"]
    assert strokes(rows, [("w", 1)], order) == [] and strokes(rows, [("x", 1)], order)
    assert strokes(rows, [["w", 2], ("w", 2)], order) == strokes(rows, [("w", 2)], order)
    with pytest.raises(SpaceError):
        strokes(rows, [("w", 0, 1)], order)


def test_light_binds_the_capability_facts_of_the_context():
    made = document()
    made["catalog"]["fields"] += [
        {
            "id": "target/asmCaps.HasMFMA",
            "namespace": "target",
            "name": "asmCaps.HasMFMA",
            "lane": "depth",
            "at": [0, 1, 0],
        },
        {
            "id": "target/archCaps.Later",
            "namespace": "target",
            "name": "archCaps.Later",
            "lane": "depth",
            "at": [0, 1, 1],
            "assumed": True,
        },
        {
            "id": "target/asmCaps.Unknown",
            "namespace": "target",
            "name": "asmCaps.Unknown",
            "lane": "depth",
            "at": [0, 1, 2],
        },
    ]
    made["witnesses"][0]["context"]["target"] = {"asmCaps.HasMFMA": True}
    sealed(made["witnesses"][0])
    validate(made)
    cells = {cell["field"]: cell for cell in light(made, 0)["fields"]}
    assert cells["target/asmCaps.HasMFMA"] == {
        "field": "target/asmCaps.HasMFMA",
        "lane": "depth",
        "origin": "context",
        "effective": True,
    }
    assert cells["target/archCaps.Later"]["effective"] is True
    assert cells["target/archCaps.Later"]["assumed"] is True
    assert "target/asmCaps.Unknown" not in cells  # neither probed nor read with a default
    assert cells["solution/DepthU"]["origin"] == "stored"
    assert schema.CONTEXT_ORIGIN == "context" and "context" not in schema.ORIGINS
