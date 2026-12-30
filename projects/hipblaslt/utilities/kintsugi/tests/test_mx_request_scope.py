# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A zero-shot request's MX fields against the MX cases selected, built, recorded and gated.

A request is read four ways that must agree. They are the selection its parse answers with,
the libraries the driver builds, the scope the job record seals, and the gate, replayed from
that record. The MX matrix is a fixture; the gate is the real one, over logic files it accepts.
"""

import json
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import coverage, driver, mx, oracle
from kintsugi.mcp import constraints
from kintsugi.mcp.tools import InvalidArguments

from . import test_request_constraints as base
from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_axes import every_form
from .test_mx import PRE, TILE, case, logic_text, mx_row

ARCH, MIXED = base.ARCH, base.MIXED
FP4, FP6, F6F4 = "fp4->f32/f32", "fp6->f32/f32", "fp6xfp4->f32/f32"
NARROW = (FP4, FP6, F6F4)  # a 4- or 6-bit input, whose base libraries are built from a plan
UNSCALED = (base.FP16, base.BF16, base.HALF)  # types with no MX case at all
EVERY = (*UNSCALED, MIXED, *NARROW)
VEC16, E4M3 = "VEC16_UE8M0_EXT", "VEC32_UE4M3_EXT"  # a 16-element block; an E4M3 scale
FIELDS = coverage.fields  # the real one, since the server fixture answers for its base types only
server, forms = base.server, base.forms


def _row(label, layout, scale=None, store="column", status="served", stage=None, reason=""):
    return mx_row(case(label, layout, scale, scale, store, store), status, stage, reason)


# The MX matrix of the fixture by a short name, with one scale mode and storage for both
# operands, but for the mixed type.
ROWS = {
    # An 8-bit input has scaled cases in column and swizzled storage, one with a 16-element
    # block, a gap, and a case the generator rules out.
    "f8": _row(MIXED, "TN", PRE),
    "f8_swizzled": _row(MIXED, "TN", PRE, "swizzled"),
    "f8_16": _row(MIXED, "TN", VEC16),
    "f8_gap": _row(MIXED, "NN", PRE, status="gap", stage="scoring", reason="scoring: no type"),
    "f8_out": _row(MIXED, "TT", PRE, status="excluded", stage="generation", reason="a rule"),
    # A 4-bit input has its plain case (the TN base library), and unscaled swizzled cases
    # beside the scaled ones; the one in TT can swizzle A alone (a swizzled B is op(B) = N).
    "fp4_plain": _row(FP4, "TN"),
    "fp4_unscaled": _row(FP4, "TN", None, "swizzled"),
    "fp4": _row(FP4, "TN", PRE),
    "fp4_e4m3": _row(FP4, "TN", E4M3),
    "fp4_open": mx_row(
        case(FP4, "TT", None, None, "swizzled", "column"),
        "inconclusive",
        "generation",
        "generation: no kernel",
    ),
    # A 6-bit input. Its swizzled storage is the tiled order, which the API takes only with
    # the 128x4 scale mode; in column storage a block scale is a gap here.
    "fp6": _row(FP6, "TN", TILE, "tiled"),
    "fp6_gap": _row(FP6, "TN", PRE, status="gap", stage="scoring", reason="scoring: no type"),
    # A 6-bit A with a 4-bit B, unscaled with the 4-bit operand swizzled, and scaled.
    "f6f4_unscaled": mx_row(case(F6F4, "TN", None, None, "column", "swizzled")),
    "f6f4": _row(F6F4, "TN", PRE),
}
# A second matrix for the 8-bit type alone, of served cases that differ by operand.
OPERANDS = {
    "a_only": mx_row(case(MIXED, "TN", VEC16, None)),
    "b_only": mx_row(case(MIXED, "TN", None, PRE)),
    "a_swizzled": mx_row(case(MIXED, "TN", PRE, PRE, "swizzled", "column")),
    "b_swizzled": mx_row(case(MIXED, "TN", PRE, PRE, "column", "swizzled")),
    "both": _row(MIXED, "TN", PRE),
}
NAMED = {**ROWS, **OPERANDS}
PLAIN = ("fp4_plain",)  # a base library of its type, never an MX library, in no restriction
SERVED = [n for n, row in ROWS.items() if row["status"] == "served" and n not in PLAIN]
F8_SERVED, FP4_SERVED = "f8 f8_swizzled f8_16", "fp4_unscaled fp4 fp4_e4m3"


def _block(size, scale="E8", sides="AB", swizzled=""):
    found = {f"SwizzleTensor{side}": True for side in swizzled}
    for side in sides:
        found.update({f"MXBlock{side}": size, f"DataTypeMXS{side}": scale})
    return found


# The ProblemType fields each case adds to its base type, written out here. They are what the
# driver must hand a worker for the case, whatever ``mx.problem`` says.
ADDED = {
    "f8": _block(32),
    "f8_swizzled": _block(32, swizzled="AB"),
    "f8_16": _block(16),
    "f8_gap": _block(32),
    "f8_out": _block(32),
    "fp4_plain": {},
    "fp4_unscaled": {"SwizzleTensorA": True, "SwizzleTensorB": True},
    "fp4": _block(32),
    "fp4_e4m3": _block(32, "F8"),
    "fp4_open": {"SwizzleTensorA": True},
    "fp6": _block(32, swizzled="AB"),
    "fp6_gap": _block(32),
    "f6f4_unscaled": {"SwizzleTensorB": True},
    "f6f4": _block(32),
    "a_only": {"MXBlockA": 16, "DataTypeMXSA": "E8"},
    "b_only": {"MXBlockB": 32, "DataTypeMXSB": "E8"},
    "a_swizzled": _block(32, swizzled="A"),
    "b_swizzled": _block(32, swizzled="B"),
    "both": _block(32),
}
ADDS = {NAMED[name]["case"]: added for name, added in ADDED.items()}  # by case id


def matrix(*rows):
    """Make ``rows`` the MX matrix of ``ARCH``, as ``mx.matrix`` gives it; their case ids."""
    found = {}
    for row in rows:
        found.setdefault(row["type"], ([], {}))[0].append(row)
    coverage._MX[ARCH] = found
    return [row["case"] for row in rows]


def ids(names):
    """The sorted case ids of space-separated short names."""
    return sorted(NAMED[name]["case"] for name in names.split())


def _logic(arch, label, layout, plan, uids):
    """A library's logic file as the gate reads one, with the header of its case and a scale
    layout its scale modes can use. First the plan the driver dispatched is held to the
    case. Synthesis builds from its ``problem``, which must be the fields written above."""
    if plan is None:
        assert label not in NARROW, f"{label} {layout}: a narrow base library has a plan"
        wanted = mx.plain_case(label, layout)
    else:
        name = plan["case"]
        plain = name == f"{label} {layout} none+none column/column"
        assert plan["base"] is plain and (label in NARROW or not plain), plan
        assert plan["problem"] == ({} if plain else ADDS[name]), (name, plan["problem"])
        wanted = mx.parse_id(name)
        assert (wanted.label, wanted.layout) == (label, layout), (name, label, layout)
    allowed = mx.API["layouts"][mx.need(wanted)]
    return logic_text(arch, wanted, uids, solutions=tuple(allowed[:1]) or (None,))


def _no_probe(arch, wanted, *_):
    raise AssertionError(f"the fixture probes nothing: {mx.case_id(wanted)} on {arch}")


@pytest.fixture
def world(server, monkeypatch):
    """The fixture's types and MX matrix behind the real gate; nothing is probed."""
    kept, passed = {}, {"status": "pass", "reason": ""}
    for label in NARROW:
        found = coverage.candidates()[label]
        base.serve(server, label, dict(found["fields"]))
        coverage.matrix(ARCH)[-1]["key"] = list(found["key"])
        # The driver builds a narrow type's base libraries from the plan of their plain case
        # (``mx.plan``), read from the stage verdicts ``mx`` keeps per case, which are given here.
        for layout in coverage.LAYOUTS:
            stages = dict.fromkeys(mx.CPU_STAGES, passed)
            stages["generation"] = mx_row(mx.plain_case(label, layout))["stages"]["generation"]
            kept[(ARCH, label, layout, "{}", "Any")] = stages
    monkeypatch.setattr(mx, "_LIBRARY", kept)
    monkeypatch.setattr(mx, "_probe", _no_probe)
    table = server.table
    # An MX case is a form of its type, so its fields are the generator's, not the table's.
    monkeypatch.setattr(
        coverage, "fields", lambda label: dict(table[label]) if label in table else FIELDS(label)
    )
    monkeypatch.setattr(fakes.Pool, "worker", fakes.worker(text=_logic))
    monkeypatch.setattr(coverage, "report", base.REAL_REPORT)
    # No owner list is left over from another test. It would drop the forms a test settles.
    monkeypatch.setattr(coverage, "_VARIANT_OWNERS", {})
    matrix(*ROWS.values())


def settle(monkeypatch):
    """Give every form of every type a verdict (refused), so no form is left to probe."""
    settled = [
        form for row in coverage.matrix(ARCH) for form in every_form(row["type"], coverage.LAYOUTS)
    ]
    monkeypatch.setitem(coverage._VARIANTS, ARCH, settled)


def build(server, failing="", **arguments):
    """Parse a request and build it. Returns the parse answer and the finished job, whose
    state and verdict follow its gate (``failing`` names the cases that fail it)."""
    parsed, job = base.submit(server, **arguments)
    state, status = (
        ("checks_failed", "checks_failed") if failing else ("succeeded", "checks_passed")
    )
    assert parsed["ready"] and job["state"] == state, (parsed, job)
    verdict = job["result"]["verdict"]
    # A job whose gate fails is partial. Its verdict has that and the gate's reasons, and
    # nothing else.
    expected = [f"problem-type coverage: {why}" for why in reasons(failing)]
    expected += ["job outcome: partial"] if failing else []
    assert sorted(verdict["reasons"]) == sorted(expected) and verdict["status"] == status
    return parsed, job


def sealed(parsed, result):
    """The scope a job seals, the same in its answer, on disk and under the freeze, and in
    step with the request the parse answered with."""
    directory = Path(result["out_dir"])
    saved = fakes.load(directory / "zero-shot-job.json")
    scope = saved["scope"]
    assert result["scope"] == scope == fakes.load(directory / "scope.json")
    assert fakes.load(directory / "freeze.json")["scope"] == scope
    effective = saved["effective_request"]
    assert parsed["effective_request"] == result["effective_request"] == effective
    assert effective["constraints"] == scope["constraints"]
    assert effective.get("mx_cases") == scope.get("mx_cases")
    assert ("mx_cases" in effective) == ("mx_cases" in scope)
    listed = [row["mx"] for row in saved["mx_libraries"]]
    assert listed == [row["mx"] for row in result["mx_libraries"]]
    return scope


def consistent(result):
    """The stated MX fields of a job, none contradicted by a library it sealed.

    Every MX library holds every one of them. No library, base or MX, has a field the request
    states false. A field stated true or with a value is held by an MX library, built beside
    the base libraries of its type.
    """
    defaults = constraints._defaults()
    stated = {
        name: value
        for name, value in result["scope"].get("constraints", {}).items()
        if set(constraints._keys(name)) & set(mx.PROBLEM_KEYS)
    }
    plain = {
        (lib["type"], lib["layout"]): oracle.problem_type(lib["type"], lib["layout"], False)
        for lib in result["libraries"]
    }
    scaled = []
    for row in result["mx_libraries"]:
        wanted = mx.parse_id(row["mx"])
        assert (row["type"], row["layout"]) == (wanted.label, wanted.layout), row
        scaled.append({**plain[(wanted.label, wanted.layout)], **ADDS[row["mx"]]})
    for name, value in stated.items():
        for row, fields in zip(result["mx_libraries"], scaled):
            assert constraints._holds(name, value, fields, defaults), (name, value, row["mx"])
        if value is False:
            for pair, fields in plain.items():
                assert constraints._holds(name, False, fields, defaults), (name, pair)
        else:
            assert scaled, (name, value)
    return stated


def gates(server, job, tmp_path, variants=False):
    """A job's gate as its build ran it, and replayed from the record by the CLI and by the
    MCP tool."""
    result = job["result"]
    output = tmp_path / "gate.json"
    record = Path(result["out_dir"]) / "zero-shot-job.json"
    argv = ["--arch", ARCH, "--job", str(record), "--output", str(output)]
    code = coverage.main(argv + ["--variants"] * variants)
    replayed = fakes.load(output)
    assert code == (0 if replayed["passes"] else 1)
    asked = {"job_id": job["job_id"], **({"variants": True} if variants else {})}
    tool = server.handlers.call("kintsugi_problem_type_support", asked)
    return {"build": result["coverage"], "cli": replayed, "tool": tool}


def reasons(failing):
    """What a gate says about the failing cases of its scope, one reason each."""
    rows = [NAMED[name] for name in failing.split()]
    return sorted(f"{row['status']}: MX {row['case']}: {row['reason']}" for row in rows)


def cell(name, arguments, types, stated, required, excluded=None, failing=""):
    """One request, with the types it selects, the MX fields it states, the cases its job builds
    and leaves out (None where no restriction is recorded), and the cases that fail its gate."""
    return pytest.param(arguments, types, stated, required, excluded, failing, id=name)


CELLS = [
    # An 8-bit input.
    cell("fp8", {"a_type": "fp8"}, [MIXED], {}, F8_SERVED, None, "f8_gap"),
    cell("fp8 mx", {"a_type": "fp8", "mx": True}, [MIXED], {"mx": True}, F8_SERVED, "", "f8_gap"),
    cell("mxfp8", {"a_type": "mxfp8"}, [MIXED], {"mx": True}, F8_SERVED, "", "f8_gap"),
    cell(
        "fp8 no mx",
        {"a_type": "fp8", "mx": False},
        [MIXED],
        {"mx": False},
        "",
        f"{F8_SERVED} f8_gap",
    ),
    cell(
        "fp8 swizzled",
        {"description": "fp8 library with swizzle"},
        [MIXED],
        {"swizzle": True},
        "f8_swizzled",
        "f8 f8_16 f8_gap",
    ),
    cell(
        "fp8 not swizzled",
        {"description": "fp8 library without swizzle"},
        [MIXED],
        {"swizzle": False},
        "f8 f8_16",
        "f8_swizzled",
        "f8_gap",
    ),
    cell(
        "fp8 mx not swizzled",
        {"description": "fp8 library without swizzle", "mx": True},
        [MIXED],
        {"mx": True, "swizzle": False},
        "f8 f8_16",
        "f8_swizzled",
        "f8_gap",
    ),
    cell(
        "fp8 block of 16",
        {"a_type": "fp8", "mx_block_a": 16},
        [MIXED],
        {"mx": True, "mx_block_a": 16},
        "f8_16",
        "f8 f8_swizzled f8_gap",
    ),
    cell(
        "fp8 block of 16 on B",
        {"a_type": "fp8", "mx_block_b": 16},
        [MIXED],
        {"mx": True, "mx_block_b": 16},
        "f8_16",
        "f8 f8_swizzled f8_gap",
    ),
    cell(
        "fp8 block of 32",
        {"a_type": "fp8", "mx_block_a": 32},
        [MIXED],
        {"mx": True, "mx_block_a": 32},
        "f8 f8_swizzled",
        "f8_16",
        "f8_gap",
    ),
    cell(
        "fp8 mx swizzled",
        {"description": "fp8 library with swizzle", "mx": True},
        [MIXED],
        {"mx": True, "swizzle": True},
        "f8_swizzled",
        "f8 f8_16 f8_gap",
    ),
    # A 4-bit input.
    cell("fp4", {"a_type": "fp4"}, [FP4], {}, FP4_SERVED, None, "fp4_open"),
    cell(
        "fp4 mx",
        {"a_type": "fp4", "mx": True},
        [FP4],
        {"mx": True},
        "fp4 fp4_e4m3",
        "fp4_unscaled fp4_open",
    ),
    cell(
        "mxfp4 in prose",
        {"description": "library with mxfp4 inputs"},
        [FP4],
        {"mx": True},
        "fp4 fp4_e4m3",
        "fp4_unscaled fp4_open",
    ),
    cell(
        "fp4 no mx",
        {"a_type": "fp4", "mx": False},
        [FP4],
        {"mx": False},
        "fp4_unscaled",
        "fp4 fp4_e4m3",
        "fp4_open",
    ),
    cell(
        "fp4 swizzled",
        {"description": "fp4 library with swizzle"},
        [FP4],
        {"swizzle": True},
        "fp4_unscaled",
        "fp4 fp4_e4m3",
        "fp4_open",
    ),
    cell(
        "fp4 swizzled A",
        {"a_type": "fp4", "swizzle_a": True},
        [FP4],
        {"swizzle_a": True},
        "fp4_unscaled",
        "fp4 fp4_e4m3",
        "fp4_open",
    ),
    cell(
        "fp4 not swizzled",
        {"description": "fp4 library without swizzle"},
        [FP4],
        {"swizzle": False},
        "fp4 fp4_e4m3",
        "fp4_unscaled fp4_open",
    ),
    cell(
        "fp4 no mx swizzled",
        {"description": "fp4 library with swizzle", "mx": False},
        [FP4],
        {"mx": False, "swizzle": True},
        "fp4_unscaled",
        "fp4 fp4_e4m3",
        "fp4_open",
    ),
    cell(
        "fp4 e4m3 scale",
        {"a_type": "fp4", "mx_scale_type_a": "e4m3"},
        [FP4],
        {"mx": True, "mx_scale_type_a": "F8"},
        "fp4_e4m3",
        "fp4_unscaled fp4 fp4_open",
    ),
    cell(
        "fp4 e8 scale on B",
        {"a_type": "fp4", "mx_scale_type_b": "e8m0"},
        [FP4],
        {"mx": True, "mx_scale_type_b": "E8"},
        "fp4",
        "fp4_unscaled fp4_e4m3 fp4_open",
    ),
    cell(
        "fp4 swizzled B",
        {"a_type": "fp4", "swizzle_b": True},
        [FP4],
        {"swizzle_b": True},
        "fp4_unscaled",
        "fp4 fp4_e4m3 fp4_open",
    ),
    cell(
        "fp4 no mx not swizzled",
        {"description": "fp4 library without swizzle", "mx": False},
        [FP4],
        {"mx": False, "swizzle": False},
        "",
        f"{FP4_SERVED} fp4_open",
    ),
    # A 6-bit input.
    cell("fp6 mx", {"a_type": "fp6", "mx": True}, [FP6], {"mx": True}, "fp6", "", "fp6_gap"),
    cell("fp6 no mx", {"a_type": "fp6", "mx": False}, [FP6], {"mx": False}, "", "fp6 fp6_gap"),
    cell(
        "fp6 not tiled",
        {"description": "fp6 library without swizzle"},
        [FP6],
        {"swizzle": False},
        "",
        "fp6",
        "fp6_gap",
    ),
    # A 6-bit A with a 4-bit B.
    cell(
        "fp6xfp4 no mx",
        {"a_type": "fp6", "b_type": "fp4", "mx": False},
        [F6F4],
        {"mx": False},
        "f6f4_unscaled",
        "f6f4",
    ),
    cell(
        "fp6xfp4 mx",
        {"a_type": "fp6", "b_type": "fp4", "mx": True},
        [F6F4],
        {"mx": True},
        "f6f4",
        "f6f4_unscaled",
    ),
    cell(
        "fp6xfp4 swizzled B",
        {"a_type": "fp6", "b_type": "fp4", "swizzle_b": True},
        [F6F4],
        {"swizzle_b": True},
        "f6f4_unscaled",
        "f6f4",
    ),
    # Types with no MX case.
    cell("fp16 no mx", {"a_type": "fp16", "mx": False}, [base.FP16, base.HALF], {"mx": False}, ""),
    cell(
        "fp16 not swizzled",
        {"description": "fp16 library without swizzle"},
        [base.FP16, base.HALF],
        {"swizzle": False},
        "",
    ),
    # Every type.
    cell(
        "all types",
        {"all_types": True},
        EVERY,
        {},
        " ".join(SERVED),
        None,
        "f8_gap fp4_open fp6_gap",
    ),
    cell(
        "all types to bf16",
        {"all_types": True, "d_type": "bf16"},
        [base.BF16, MIXED],
        {},
        F8_SERVED,
        None,
        "f8_gap",
    ),
    cell(
        "all types mx",
        {"all_types": True, "mx": True},
        [MIXED, *NARROW],
        {"mx": True},
        f"{F8_SERVED} fp4 fp4_e4m3 fp6 f6f4",
        "fp4_unscaled fp4_open f6f4_unscaled",
        "f8_gap fp6_gap",
    ),
    cell(
        "all types no mx",
        {"all_types": True, "mx": False},
        EVERY,
        {"mx": False},
        "fp4_unscaled f6f4_unscaled",
        f"{F8_SERVED} f8_gap fp4 fp4_e4m3 fp6 fp6_gap f6f4",
        "fp4_open",
    ),
    cell(
        "all types swizzled",
        {"all_types": True, "description": "library with swizzle"},
        [MIXED, *NARROW],
        {"swizzle": True},
        "f8_swizzled fp4_unscaled fp6 f6f4_unscaled",
        "f8 f8_16 f8_gap fp4 fp4_e4m3 fp6_gap f6f4",
        "fp4_open",
    ),
    cell(
        "all types not swizzled",
        {"all_types": True, "description": "library without swizzle"},
        EVERY,
        {"swizzle": False},
        "f8 f8_16 fp4 fp4_e4m3 f6f4",
        "f8_swizzled fp4_unscaled fp4_open fp6 f6f4_unscaled",
        "f8_gap fp6_gap",
    ),
]


def agree(server, tmp_path, rows, arguments, types, stated, required, excluded, failing):
    """Build one request against the matrix ``rows`` and hold its four views to the cases
    expected of it. The views are the selection, the libraries built, the sealed record and
    the gate."""
    recorded = None if excluded is None else {"required": ids(required), "excluded": ids(excluded)}
    parsed, job = build(server, failing, **arguments)
    result = job["result"]
    # The selection has the types, the restriction, and the gate the parse answers with.
    assert sorted(parsed["data_types"]["served"]) == sorted(types)
    assert parsed["effective_request"].get("mx_cases") == recorded
    assert sorted(parsed["coverage"]["reasons"]) == reasons(failing)
    assert parsed["coverage"]["passes"] is (not failing)
    # The driver builds every base layout of each type, and exactly the cases the request holds.
    pairs = sorted((lib["type"], lib["layout"]) for lib in result["libraries"])
    assert pairs == sorted((label, layout) for label in types for layout in coverage.LAYOUTS)
    assert all(lib["mx"] is None for lib in result["libraries"])
    assert sorted(row["mx"] for row in result["mx_libraries"]) == ids(required)
    assert consistent(result) == stated
    if not stated:
        # With nothing stated the job builds every served case of the scope's types.
        every = [row for name, row in rows.items() if row["type"] in types and name not in PLAIN]
        assert ids(required) == sorted(row["case"] for row in every if row["status"] == "served")
    # The record has one scope, with the restriction or without the key.
    scope = sealed(parsed, result)
    assert scope["types"] == sorted(types)
    assert scope.get("mx_cases") == recorded and ("mx_cases" in scope) == (recorded is not None)
    seen = {row["mx"] for row in result["mx_libraries"]}
    seen.update(*(scope.get("mx_cases") or {}).values())
    # The gates are the build's and the replays from the record.
    for name, gate in gates(server, job, tmp_path).items():
        section = gate["mx"]
        assert sorted(section["required"]) == ids(required), name
        assert sorted(section["covered"]) == ids(required) and section["uncovered"] == [], name
        if recorded is None:
            assert "excluded_by_scope" not in section, name
        else:
            assert section["excluded_by_scope"] == recorded["excluded"], name
        assert sorted(gate["reasons"]) == reasons(failing), name
        assert gate["passes"] is (not failing), name
        restricted = [item for item in gate["incomplete"] if "restricts its MX cases" in item]
        if recorded is None:
            assert restricted == [], name
        else:
            # With any recorded restriction the job does not read as the whole architecture.
            count = len(recorded["excluded"])
            assert restricted == [
                f"the job's scope restricts its MX cases ({count} excluded)"
            ], name
            assert not gate["architecture_complete"], name
        seen.update(section["required"], section.get("excluded_by_scope", ()))
    # A plain case is the base library of its type, in every view.
    assert not seen & set(ids(" ".join(PLAIN)))


@needs_generator
@pytest.mark.parametrize("arguments,types,stated,required,excluded,failing", CELLS)
def test_selection_driver_record_and_gate_agree_on_the_mx_cases_of_a_request(
    world, server, tmp_path, arguments, types, stated, required, excluded, failing
):
    agree(server, tmp_path, ROWS, arguments, types, stated, required, excluded, failing)


NO_LIBRARY = "no library the build generates has"


def operand(name, arguments, stated, required, excluded):
    """A request for the 8-bit type against ``OPERANDS``, with what it builds and leaves out."""
    arguments = arguments if "description" in arguments else {"a_type": "fp8", **arguments}
    return pytest.param(arguments, stated, required, excluded, id=name)


EVERY_OPERAND = "a_only b_only a_swizzled b_swizzled both"
OPERAND_CELLS = [
    operand(
        "A swizzled",
        {"swizzle_a": True},
        {"swizzle_a": True},
        "a_swizzled",
        "a_only b_only b_swizzled both",
    ),
    operand(
        "A not swizzled",
        {"swizzle_a": False},
        {"swizzle_a": False},
        "a_only b_only b_swizzled both",
        "a_swizzled",
    ),
    operand(
        "B swizzled",
        {"swizzle_b": True},
        {"swizzle_b": True},
        "b_swizzled",
        "a_only b_only a_swizzled both",
    ),
    operand(
        "B not swizzled",
        {"swizzle_b": False},
        {"swizzle_b": False},
        "a_only b_only a_swizzled both",
        "b_swizzled",
    ),
    operand(
        "either swizzled",
        {"description": "fp8 library with swizzle"},
        {"swizzle": True},
        "a_swizzled b_swizzled",
        "a_only b_only both",
    ),
    operand(
        "neither swizzled",
        {"description": "fp8 library without swizzle"},
        {"swizzle": False},
        "a_only b_only both",
        "a_swizzled b_swizzled",
    ),
    operand(
        "block of 16 on A",
        {"mx_block_a": 16},
        {"mx": True, "mx_block_a": 16},
        "a_only",
        "b_only a_swizzled b_swizzled both",
    ),
    operand(
        "block of 32 on A",
        {"mx_block_a": 32},
        {"mx": True, "mx_block_a": 32},
        "a_swizzled b_swizzled both",
        "a_only b_only",
    ),
    operand(
        "block of 32 on B",
        {"mx_block_b": 32},
        {"mx": True, "mx_block_b": 32},
        "b_only a_swizzled b_swizzled both",
        "a_only",
    ),
    # A scale type or a free block is an operand's only where that operand has a block.
    operand(
        "E8 scale on A",
        {"mx_scale_type_a": "e8m0"},
        {"mx": True, "mx_scale_type_a": "E8"},
        "a_only a_swizzled b_swizzled both",
        "b_only",
    ),
    operand(
        "E8 scale on B",
        {"mx_scale_type_b": "e8m0"},
        {"mx": True, "mx_scale_type_b": "E8"},
        "b_only a_swizzled b_swizzled both",
        "a_only",
    ),
    operand(
        "free block of 1 on A",
        {"mx_block_free_a": 1},
        {"mx": True, "mx_block_free_a": 1},
        "a_only a_swizzled b_swizzled both",
        "b_only",
    ),
    operand(
        "free block of 1 on B",
        {"mx_block_free_b": 1},
        {"mx": True, "mx_block_free_b": 1},
        "b_only a_swizzled b_swizzled both",
        "a_only",
    ),
    operand("mx on either", {"mx": True}, {"mx": True}, EVERY_OPERAND, ""),
    operand("mx on neither", {"mx": False}, {"mx": False}, "", EVERY_OPERAND),
]


@needs_generator
@pytest.mark.parametrize("arguments,stated,required,excluded", OPERAND_CELLS)
def test_a_field_of_one_operand_scopes_the_mx_cases_by_that_operand(
    world, server, tmp_path, arguments, stated, required, excluded
):
    matrix(*OPERANDS.values())
    agree(server, tmp_path, OPERANDS, arguments, [MIXED], stated, required, excluded, "")


@needs_generator
def test_a_block_size_that_only_the_other_operand_has_starts_no_job(world, server):
    matrix(*OPERANDS.values())  # a 16-element block on A alone
    questions = base.refused(server, "mx_block_b", a_type="fp8", mx_block_b=16)
    said = f"{NO_LIBRARY} mx_block_b=16. "
    assert any(said[1:] in why for why in questions), questions


@needs_generator
def test_each_fixture_case_adds_the_fields_written_for_it():
    assert set(ADDED) == set(NAMED)
    for name, row in NAMED.items():
        assert mx.problem(mx.parse_id(row["case"])) == ADDED[name], name


def _refusals():
    stopped = ROWS["fp6_gap"]
    stage = f"{stopped['case']} is gap at the scoring stage ({stopped['reason']})"
    together = f"{NO_LIBRARY} these fields together"
    return [
        # An 8-bit type swizzles only its scaled cases, a 4-bit one only its unscaled ones.
        ("swizzle", {"description": "fp8 library with swizzle", "mx": False}, together),
        ("swizzle", {"description": "fp4 library with swizzle", "mx": True}, together),
        # Types with no MX case, and the mixed type, of which only B is swizzled. A case of
        # another type holds the field.
        ("mx", {"a_type": "fp16", "mx": True}, together),
        ("swizzle", {"description": "fp16 library with swizzle"}, together),
        ("swizzle_a", {"a_type": "fp6", "b_type": "fp4", "swizzle_a": True}, together),
        # No case of any type has a 64-element block.
        ("mx_block_a", {"a_type": "fp8", "mx_block_a": 64}, f"{NO_LIBRARY} mx_block_a=64. "),
        # The 6-bit type's scaled case in column storage is not served, and the stage says why.
        (
            "mx",
            {"description": "fp6 library without swizzle", "mx": True},
            f"no MX case with mx=True, swizzle=False is supported. {stage}",
        ),
        # The scaled cases are TN; the base libraries built beside them are not all op(A) = T.
        (
            "trans_a",
            {"a_type": "fp8", "mx": True, "trans_a": True},
            f"{constraints.EVERY_LAYOUT}. {MIXED} would include {MIXED} NN, {MIXED} NT",
        ),
    ]


@needs_generator
@pytest.mark.parametrize("field,arguments,said", _refusals())
def test_mx_fields_that_no_served_case_holds_together_start_no_job(
    world, server, field, arguments, said
):
    questions = base.refused(server, field, **arguments)
    # The reason selection gives, after the fields the question echoes.
    assert any(said[1:] in why for why in questions), questions


@needs_generator
def test_the_gate_refuses_a_library_of_a_case_the_recorded_scope_excludes(world, server, tmp_path):
    _, job = build(server, a_type="fp8", mx=False)
    result = job["result"]
    left_out = ROWS["f8"]["case"]
    assert result["coverage"]["passes"] and left_out in result["scope"]["mx_cases"]["excluded"]
    record = fakes.load(Path(result["out_dir"]) / "zero-shot-job.json")
    logic = str(Path(result["out_dir"]) / "extra.yaml")
    record["mx_libraries"].append(
        dict(type=MIXED, layout="TN", mx=left_out, outcome="built", logic_file=logic)
    )
    tampered, output = tmp_path / "tampered.json", tmp_path / "gate.json"
    tampered.write_text(json.dumps(record))
    argv = ["--arch", ARCH, "--job", str(tampered), "--output", str(output)]
    assert coverage.main(argv) == 1
    libraries, scope, where, _ = coverage.load_job(record)
    direct = coverage.report(
        ARCH,
        libraries=libraries,
        types=scope,
        out_dir=where,
        mx_cases=coverage.job_mx_cases(record),
    )
    for gate in (fakes.load(output), direct):
        assert not gate["passes"] and gate["mx"]["required"] == []
        assert gate["reasons"] == [f"MX library {left_out}: not an MX case of the job's scope"]


@needs_generator
def test_a_restricted_job_without_a_library_it_requires_fails_the_replayed_gate(
    world, server, tmp_path, monkeypatch
):
    _, job = build(server, a_type="fp8", mx_block_a=16)
    (name,) = ids("f8_16")
    record = fakes.load(Path(job["result"]["out_dir"]) / "zero-shot-job.json")
    restriction = {"required": [name], "excluded": ids("f8 f8_swizzled f8_gap")}
    assert record["scope"]["mx_cases"] == record["effective_request"]["mx_cases"] == restriction
    assert [row["mx"] for row in record["mx_libraries"]] == [name]
    # The copy loses the library and keeps the restriction, in its scope and in its request.
    record["mx_libraries"] = []
    replayed, output = tmp_path / "replayed.json", tmp_path / "gate.json"
    replayed.write_text(json.dumps(record))
    argv = ["--arch", ARCH, "--job", str(replayed), "--output", str(output)]
    assert coverage.main(argv) == 1
    monkeypatch.setattr(server.jobs.get(job["job_id"]), "result", record)
    tool = server.handlers.call("kintsugi_problem_type_support", {"job_id": job["job_id"]})
    for gate in (fakes.load(output), tool):
        assert not gate["passes"] and gate["reasons"] == [f"uncovered: MX {name}"]
        assert gate["mx"]["required"] == [name] and gate["mx"]["covered"] == []
        assert gate["mx"]["uncovered"] == [{"case": name, "outcome": "not built"}]


def _restrictions():
    served = ids(f"{F8_SERVED} {FP4_SERVED}")
    gap, plain = ROWS["f8_gap"]["case"], ROWS["fp4_plain"]["case"]
    other, ruled_out = ROWS["fp6"]["case"], ROWS["f8_out"]["case"]
    return [
        # (restriction, what the refusal says, what it names)
        ({"required": served, "excluded": [other]}, "names no MX case", other),  # another type
        ({"required": served, "excluded": [ruled_out]}, "names no MX case", ruled_out),
        # A served plain case is a base library of its type, so no restriction can name it.
        ({"required": served, "excluded": [plain]}, "names no MX case", plain),
        ({"required": [*served, plain], "excluded": []}, "names no MX case", plain),
        ({"required": served, "excluded": served[:1]}, "requires and excludes", served[0]),
        ({"required": served[1:], "excluded": [gap]}, "must require the served", served[0]),
        ({"required": [*served, gap], "excluded": []}, "must require the served", gap),
        ({"required": served}, "mx_cases is", "excluded"),
        (served, "mx_cases is", "excluded"),
    ]


@needs_generator
@pytest.mark.parametrize("cases,words,named", _restrictions())
def test_the_driver_refuses_a_restriction_that_is_not_its_cases_before_it_writes(
    world, tmp_path, cases, words, named
):
    out = tmp_path / "job"
    with pytest.raises(ValueError, match=words) as refusal:
        driver.build_all(ARCH, out, types=[MIXED, FP4], progress=lambda _m: None, mx_cases=cases)
    assert named in str(refusal.value)
    assert not out.exists() or not list(out.iterdir())


@needs_generator
def test_the_driver_builds_and_records_a_restriction_of_its_own_cases(world, tmp_path):
    guarded = {"status": "guarded", "violations": 0}
    kept, left_out = ids("f8 f8_16"), ids("f8_swizzled f8_gap")
    result = driver.build_all(
        ARCH,
        tmp_path / "job",
        types=[MIXED],
        progress=lambda _m: None,
        attestation=lambda: guarded,
        mx_cases={"required": kept[::-1], "excluded": left_out[::-1]},
    )
    assert result["scope"]["mx_cases"] == {"required": kept, "excluded": left_out}
    assert fakes.load(tmp_path / "job" / "scope.json") == result["scope"]
    assert sorted(row["mx"] for row in result["mx_libraries"]) == kept
    assert len(result["libraries"]) == len(coverage.LAYOUTS)
    gate = result["coverage"]
    assert gate["passes"] and gate["mx"]["excluded_by_scope"] == left_out, gate["reasons"]
    assert result["verdict"] == {"status": "checks_passed", "reasons": []}


@pytest.mark.parametrize(
    "found",
    [
        None,
        [],
        {},
        {"required": []},
        {"required": [], "excluded": [], "optional": []},
        {"required": "a case", "excluded": []},
        {"required": [], "excluded": None},
        {"required": [1], "excluded": []},
    ],
)
def test_a_record_with_a_malformed_mx_restriction_is_refused(found):
    record = {"source": "zero-shot", "scope": {"types": ["a"], "mx_cases": found}}
    for given in (record, {"result": record}):
        with pytest.raises(coverage.JobError, match="mx_cases"):
            coverage.job_mx_cases(given)
    del record["scope"]["mx_cases"]
    assert coverage.job_mx_cases(record) is None


@needs_generator
def test_a_record_with_a_malformed_mx_restriction_is_not_gated(
    world, server, tmp_path, monkeypatch, capsys
):
    _, job = build(server, a_type="fp8", mx=False)
    record = fakes.load(Path(job["result"]["out_dir"]) / "zero-shot-job.json")
    # Both copies lose the same list. They agree, and neither is two lists of case ids.
    for copy in (record["scope"], record["effective_request"]):
        del copy["mx_cases"]["excluded"]
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(record))
    shape = "scope.mx_cases must be {required: [case ids], excluded: [case ids]}"
    assert coverage.main(["--arch", ARCH, "--job", str(tampered)]) == 2
    assert shape in capsys.readouterr().err
    monkeypatch.setattr(server.jobs.get(job["job_id"]), "result", record)
    with pytest.raises(InvalidArguments) as refusal:
        server.handlers.call("kintsugi_problem_type_support", {"job_id": job["job_id"]})
    assert shape in str(refusal.value)


@needs_generator
def test_only_a_job_that_leaves_no_mx_case_out_can_be_architecture_complete(
    world, server, tmp_path, monkeypatch
):
    # With every MX case served and every form settled, only a restriction is left to report.
    matrix(*(row for row in ROWS.values() if row["status"] == "served"))
    settle(monkeypatch)
    _, whole = build(server, all_types=True)
    assert "mx_cases" not in whole["result"]["scope"]
    for name, gate in gates(server, whole, tmp_path, variants=True).items():
        assert gate["passes"] and gate["incomplete"] == [], (name, gate["incomplete"])
        assert gate["architecture_complete"] and "excluded_by_scope" not in gate["mx"], name
    _, part = build(server, all_types=True, mx=False)
    left_out = ids(f"{F8_SERVED} fp4 fp4_e4m3 fp6 f6f4")
    assert part["result"]["scope"]["mx_cases"]["excluded"] == left_out
    for name, gate in gates(server, part, tmp_path, variants=True).items():
        # It passes its own gate and still does not read as the whole architecture.
        assert gate["passes"] and gate["mx"]["excluded_by_scope"] == left_out, name
        assert not gate["architecture_complete"], name
        said = f"the job's scope restricts its MX cases ({len(left_out)} excluded)"
        assert gate["incomplete"] == [said], name


@needs_generator
def test_a_restriction_that_leaves_nothing_out_is_still_not_the_whole_architecture(
    world, server, tmp_path, monkeypatch
):
    # No gap anywhere and every form settled, so the restriction is all there is to say.
    matrix(*(row for row in ROWS.values() if row["status"] == "served"))
    settle(monkeypatch)
    _, unrestricted = build(server, a_type="fp8")
    assert "mx_cases" not in unrestricted["result"]["scope"]
    for name, gate in gates(server, unrestricted, tmp_path, variants=True).items():
        assert gate["passes"] and gate["incomplete"] == [], (name, gate["incomplete"])
        assert gate["architecture_complete"], name
    _, restricted = build(server, a_type="fp8", mx=True)
    kept = {"required": ids(F8_SERVED), "excluded": []}
    assert restricted["result"]["scope"]["mx_cases"] == kept
    for name, gate in gates(server, restricted, tmp_path, variants=True).items():
        assert gate["passes"] and gate["mx"]["excluded_by_scope"] == [], name
        assert gate["incomplete"] == ["the job's scope restricts its MX cases (0 excluded)"], name
        assert not gate["architecture_complete"], name


# --- layouts, forms and replayed records ---


@needs_generator
def test_an_mx_case_in_a_layout_the_request_rules_out_is_refused_not_built(world, server):
    # A 4-bit type whose base serves NN only, with an unscaled swizzled case in TN.
    rows = {row["type"]: row for row in coverage.matrix(ARCH)}
    rows[FP4]["layouts"] = {"NN": {"status": "served"}}
    (name,) = matrix(ROWS["fp4_unscaled"])
    result = base.built(server, [FP4], a_type="fp4", mx=False)
    assert [row["mx"] for row in result["mx_libraries"]] == [name]
    assert [lib["layout"] for lib in result["libraries"]] == ["NN"]
    server.jobs.jobs.clear()
    # With op(A) stated, the TN case would contradict the request, which gets a question, not
    # a library.
    questions = base.refused(server, "trans_a", a_type="fp4", mx=False, trans_a=False)
    assert any(
        constraints.EVERY_LAYOUT[1:] in why and "would include" in why and name in why
        for why in questions
    ), questions


@needs_generator
def test_a_base_library_in_a_layout_the_request_rules_out_is_refused_not_built(world, server):
    # The same type from the other side. Its TN case holds op(A) = T, its NN base does not.
    rows = {row["type"]: row for row in coverage.matrix(ARCH)}
    rows[FP4]["layouts"] = {"NN": {"status": "served"}}
    matrix(ROWS["fp4_unscaled"])
    questions = base.refused(server, "trans_a", a_type="fp4", mx=False, trans_a=True)
    assert any(
        constraints.EVERY_LAYOUT[1:] in why and "would include" in why and f"{FP4} NN" in why
        for why in questions
    ), questions


@needs_generator
def test_an_mx_case_in_a_layout_the_request_rules_out_is_refused_without_an_mx_field(world, server):
    rows = {row["type"]: row for row in coverage.matrix(ARCH)}
    rows[FP4]["layouts"] = {"NN": {"status": "served"}}
    (name,) = matrix(ROWS["fp4_unscaled"])
    # Without an MX field no restriction is recorded and every served case of the type is built,
    result = base.built(server, [FP4], a_type="fp4")
    assert [row["mx"] for row in result["mx_libraries"]] == [name]
    assert "mx_cases" not in result["scope"]
    server.jobs.jobs.clear()
    # so a stated op(A) that the TN case contradicts gets the question a base layout gets.
    questions = base.refused(server, "trans_a", a_type="fp4", trans_a=False)
    assert any(
        constraints.EVERY_LAYOUT[1:] in why and "would include" in why and name in why
        for why in questions
    ), questions


@needs_generator
def test_a_form_request_keeps_the_mx_cases_of_its_type(server, forms):
    # The form's field is the form's to hold. The scaled case is built beside it, as the
    # base libraries are, and nothing is restricted.
    (name,) = matrix(ROWS["f8"])
    result = base.built(server, [MIXED], all_types=True, scale_ab=True, d_type="bf16")
    assert [row["mx"] for row in result["mx_libraries"]] == [name]
    assert "mx_cases" not in result["scope"]
    assert forms == [([MIXED], base.selected("UseScaleAB=Scalar"))]


@needs_generator
def test_a_form_request_with_an_mx_field_restricts_the_mx_cases_of_its_type(
    server, forms, monkeypatch
):
    # A form on a 4-bit type, and mx=false. The unscaled case holds mx=false and, like the
    # base libraries, need not hold the form's field.
    base.serve(server, FP4, dict(coverage.candidates()[FP4]["fields"]))
    monkeypatch.setitem(base.CATALOG, "UseScaleCD", ({"UseScaleCD": True}, {FP4: ["TN"]}))
    unscaled, scaled = matrix(ROWS["fp4_unscaled"], ROWS["fp4"])
    result = base.built(server, [FP4], a_type="fp4", scale_cd=True, mx=False)
    assert [row["mx"] for row in result["mx_libraries"]] == [unscaled]
    assert result["scope"]["mx_cases"] == {"required": [unscaled], "excluded": [scaled]}
    assert forms == [([FP4], base.selected("UseScaleCD"))]


@needs_generator
def test_a_type_selected_through_a_converted_form_builds_no_mx_case_against_a_layout(server, forms):
    # The form stores other input types than its type. The type's MX cases are built beside
    # it all the same, and are held to the layout the request states.
    rows = {row["type"]: row for row in coverage.matrix(ARCH)}
    rows[base.FP16]["layouts"] = {"TN": {"status": "served"}}
    (name,) = matrix(_row(base.FP16, "NN", PRE))
    words = "fp32 converted inputs with fp16 output"
    questions = base.refused(server, "trans_a", description=words, transpose="TN")
    assert any(
        constraints.EVERY_LAYOUT[1:] in why and "would include" in why and name in why
        for why in questions
    ), questions
    assert not forms
    # In the stated layout the case is built beside the form.
    (name,) = matrix(_row(base.FP16, "TN", PRE))
    result = base.built(server, [base.FP16], description=words, transpose="TN")
    assert [row["mx"] for row in result["mx_libraries"]] == [name]


@needs_generator
def test_a_type_the_batch_count_leaves_out_does_not_refuse_the_request(server, monkeypatch):
    base.serve(server, FP4, dict(coverage.candidates()[FP4]["fields"]))
    for row in coverage.matrix(ARCH):
        row["layouts"] = {"NN": {"status": "served"}}
    base.sampler(monkeypatch, lambda label: {"batch": [1, 32 if label == MIXED else 16]})
    (name,) = matrix(ROWS["fp4_unscaled"])
    # The 4-bit type's TN case contradicts op(A) = N, but its batch range leaves the type out.
    result = base.built(server, [MIXED], all_types=True, trans_a=False, batch=32)
    assert result["mx_libraries"] == []
    server.jobs.jobs.clear()
    # Within its range the type is selected, and the case gets the question.
    questions = base.refused(server, "trans_a", all_types=True, trans_a=False, batch=16)
    assert any("would include" in why and name in why for why in questions), questions


@needs_generator
def test_a_request_that_selects_nothing_lists_no_mx_cases(server, monkeypatch):
    def never(*_args, **_kwargs):
        raise AssertionError("the MX cases were listed")

    monkeypatch.setattr(coverage, "mx_matrix", never)
    # Refused by its base layouts, so the answer needs no MX case.
    questions = base.refused(server, "trans_a", a_type="fp16", trans_a=False)
    assert any("would include" in why for why in questions), questions
    # Nor with an MX field, by which a case could otherwise select the type.
    questions = base.refused(server, "trans_a", a_type="fp16", trans_a=False, mx=False)
    assert any("would include" in why for why in questions), questions
    # Nothing selected, and no MX field that a case could be selected by.
    base.refused(server, "scale_cd", a_type="fp16", scale_cd=True)


def _replays():
    f8, other = ROWS["f8"]["case"], ROWS["fp4"]["case"]
    rest = ids("f8_swizzled f8_16 f8_gap")
    return [
        pytest.param({"required": [other]}, other, id="requires a case of no type in scope"),
        pytest.param({"required": [f8]}, f8, id="requires a case it excludes"),
        pytest.param({"excluded": rest}, f8, id="leaves a served case in neither list"),
    ]


@needs_generator
@pytest.mark.parametrize("change,offending", _replays())
def test_a_replayed_record_whose_mx_scope_is_not_its_cases_fails_the_gate(
    world, server, tmp_path, monkeypatch, change, offending
):
    # The record is edited in a copy, its scope and its effective request alike; the job's
    # own record stays as it was sealed.
    _, job = build(server, a_type="fp8", mx=False)
    record = fakes.load(Path(job["result"]["out_dir"]) / "zero-shot-job.json")
    assert record["scope"]["mx_cases"] == {"required": [], "excluded": ids(f"{F8_SERVED} f8_gap")}
    record["scope"]["mx_cases"].update(change)
    record["effective_request"]["mx_cases"] = dict(record["scope"]["mx_cases"])
    replayed, output = tmp_path / "replayed.json", tmp_path / "gate.json"
    replayed.write_text(json.dumps(record))
    code = coverage.main(["--arch", ARCH, "--job", str(replayed), "--output", str(output)])
    assert code == 1, "the replay gates the record and fails it: it neither passes nor stops"
    # The MCP tool gates the job of its session, here one that carries the edited record.
    monkeypatch.setattr(server.jobs.get(job["job_id"]), "result", record)
    tool = server.handlers.call("kintsugi_problem_type_support", {"job_id": job["job_id"]})
    for gate in (fakes.load(output), tool):
        assert not gate["passes"]
        cited = [why for why in gate["reasons"] if why.startswith("MX scope: ")]
        assert cited and all(offending in why for why in cited), gate["reasons"]


def _disagreements():
    def fewer(record):  # the scope alone lets a served case back in
        record["scope"]["mx_cases"]["excluded"].remove(ROWS["f8"]["case"])

    def scope_only(record):  # a restriction of the matrix's own cases that hides the gap
        record["scope"]["mx_cases"] = {
            "required": ids(F8_SERVED),
            "excluded": [ROWS["f8_gap"]["case"]],
        }

    def request_only(record):
        del record["scope"]["mx_cases"]

    def null_request(record):  # a key that is there is not a key that is not there
        record["effective_request"]["mx_cases"] = None

    return [
        pytest.param({"mx": False}, "", fewer, id="the scope leaves fewer cases out"),
        pytest.param({}, "f8_gap", scope_only, id="only the scope restricts"),
        pytest.param({"mx": False}, "", request_only, id="only the request restricts"),
        pytest.param({}, "f8_gap", null_request, id="the request records null"),
    ]


@needs_generator
@pytest.mark.parametrize("stated,failing,change", _disagreements())
def test_a_record_whose_scope_and_request_disagree_on_the_mx_cases_is_not_gated(
    world, server, tmp_path, monkeypatch, capsys, stated, failing, change
):
    _, job = build(server, failing, a_type="fp8", **stated)
    record = fakes.load(Path(job["result"]["out_dir"]) / "zero-shot-job.json")
    assert ("mx_cases" in record["effective_request"]) == bool(stated)
    change(record)  # the record states its restriction in one place only, or two of them
    replayed = tmp_path / "replayed.json"
    replayed.write_text(json.dumps(record))
    assert coverage.main(["--arch", ARCH, "--job", str(replayed)]) == 2
    assert "effective request" in capsys.readouterr().err
    monkeypatch.setattr(server.jobs.get(job["job_id"]), "result", record)
    with pytest.raises(InvalidArguments, match="mx_cases"):
        server.handlers.call("kintsugi_problem_type_support", {"job_id": job["job_id"]})


@needs_generator
@pytest.mark.parametrize("given", [None, [], "library"], ids=["null", "a list", "a string"])
def test_a_record_whose_effective_request_is_no_object_is_not_gated(
    world, server, tmp_path, capsys, given
):
    _, job = build(server, a_type="fp8", mx=False)
    record = fakes.load(Path(job["result"]["out_dir"]) / "zero-shot-job.json")
    recorded = record["scope"]["mx_cases"]
    record["effective_request"] = given  # present, and nothing a build writes
    replayed = tmp_path / "replayed.json"
    replayed.write_text(json.dumps(record))
    assert coverage.main(["--arch", ARCH, "--job", str(replayed)]) == 2
    assert "effective_request must be an object" in capsys.readouterr().err
    # Only a record without the key is one built without a request, so its scope stands alone.
    del record["effective_request"]
    assert coverage.job_mx_cases(record) == recorded


@needs_generator
def test_a_gate_whose_mx_scope_excludes_a_case_is_not_of_the_whole_architecture(world):
    # No type is left out, and the restriction still makes the scope a subset.
    served, left_out = ids(" ".join(SERVED)), ROWS["f8"]["case"]
    kept = [name for name in served if name != left_out]
    whole = coverage.report(ARCH, types=None, mx_cases={"required": served, "excluded": []})
    assert whole["scope"] == coverage.report(ARCH, types=None)["scope"] == "architecture"
    part = coverage.report(ARCH, types=None, mx_cases={"required": kept, "excluded": [left_out]})
    assert part["mx"]["excluded_by_scope"] == [left_out]
    assert part["scope"] == "subset"
