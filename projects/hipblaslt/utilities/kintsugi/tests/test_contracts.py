# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Pin the small contracts that are written more than once.

The edit identity and the canonical JSON it hashes exist here, in TensileLite's planner and
in Origami's scorer. Two callers derive a solution through the same generator call with
different policies. Each test states where the copies must agree and where they differ on
purpose, so that sharing code later cannot change either silently.
"""

import ast
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from tensilelite.Kintsugi import schema as planner_schema

from .. import schema, structure
from .advisor_cases import needs_generator

PACKAGE = Path(__file__).resolve().parents[1]
PLANNER = PACKAGE.parents[1] / "tensilelite" / "tensilelite" / "Kintsugi"
SCORER = PACKAGE.parents[3] / "shared" / "origami" / "edit_delta" / "score.py.in"
EXPORTS = Path(__file__).with_name("fixtures") / "exports.json"
EDIT = {"exact_index": 3, "solution_index": 1, "param": "GlobalSplitU", "from": 4, "to": 1}
SOURCE = {"logic_sha256": "ab" * 32, "edit_id_scheme": "logic-row-v1"}


@pytest.fixture(scope="module")
def scorer():
    """The identity functions of ``origami-score``, read from its source without building it."""
    if not SCORER.is_file():
        pytest.skip(f"requires the Origami source {SCORER}")
    tree = ast.parse(SCORER.read_text(encoding="utf-8"))
    wanted = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in ("encode", "edit_digest", "scores")
    ]
    namespace = {"hashlib": hashlib, "json": json}
    exec(compile(ast.Module(wanted, type_ignores=[]), str(SCORER), "exec"), namespace)  # noqa: S102
    return SimpleNamespace(**namespace)


# Identity ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "document", [{"b": True, "a": "µs", "c": [1, 2.5, None]}, [], "text", {"nested": {"z": 0}}]
)
def test_canonical_json_is_the_same_bytes_in_all_three(scorer, document):
    data = schema.encode(document)
    assert planner_schema.canonical_json(document).encode("utf-8") == data
    assert scorer.encode(document) == data
    assert planner_schema.digest(document) == schema.sha256(data)


def test_a_marked_edit_has_one_identity_in_all_three(scorer):
    for edit in (EDIT, dict(EDIT, param="WorkGroupMapping", to=-1, kernel_name="not part of it")):
        identity = schema.edit_id(edit, SOURCE)
        assert planner_schema.edit_id(SOURCE["logic_sha256"], edit) == identity
        assert scorer.edit_digest(edit, SOURCE) == identity


def test_an_unknown_scheme_is_refused_here_and_by_the_scorer(scorer):
    source = dict(SOURCE, edit_id_scheme="logic-row-v2")
    with pytest.raises(schema.SchemaError, match="unknown edit ID scheme"):
        schema.edit_id(EDIT, source)
    with pytest.raises(ValueError, match="unknown edit ID scheme"):
        scorer.scores({"arch": "gfx942", "edits": [], "source": source}, None, "all", "")


def test_only_the_scorer_accepts_an_unmarked_record(scorer, monkeypatch):
    """A record without the scheme marker. The scorer hashes the whole edit but its ID.

    This package requires the marker, and the planner always writes it.
    """
    source = {"logic_sha256": SOURCE["logic_sha256"], "tensilelite_git": "0" * 40}
    edit = dict(EDIT, kernel_name="part of the old identity")
    with pytest.raises(schema.SchemaError, match="missing field edit_id_scheme"):
        schema.edit_id(edit, source)
    edit["id"] = schema.sha256(schema.encode(edit))
    assert scorer.edit_digest(edit, source) == edit["id"] != scorer.edit_digest(edit, SOURCE)

    # The scorer's entry point takes the record. No backend is asked, so nothing is scored.
    native = SimpleNamespace(backends=dict, hardware_profile=lambda arch: {"arch": arch})
    monkeypatch.setitem(vars(scorer)["scores"].__globals__, "native", native)
    monkeypatch.setitem(vars(scorer)["scores"].__globals__, "load_logic", lambda *args: None)
    document = {"arch": "gfx942", "edits": [edit], "source": source}
    scorer.scores(document, None, "all", "")
    with pytest.raises(ValueError, match="invalid or duplicate edit id"):
        scorer.scores(dict(document, edits=[dict(edit, id="0" * 64)]), None, "all", "")
    assert '"edit_id_scheme": ROW_SCHEME' in (PLANNER / "planner.py").read_text("utf-8")


def test_the_scheme_and_structure_names_are_the_planners():
    """One definition each, in the planner's schema module, which the benchmarks package
    installs; this package and the planner's structure module take them from there."""
    assert structure.SCHEMA is planner_schema.STRUCTURE_SCHEMA == "kintsugi.structure/1"
    assert structure.ID_SCHEME is planner_schema.SOLUTION_SCHEME == "logic-solution-v1"
    assert planner_schema.ROW_SCHEME == SOURCE["edit_id_scheme"]
    tree = ast.parse((PLANNER / "structure.py").read_text(encoding="utf-8"))
    assigned = {
        node.targets[0].id: node.value.id
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name)
    }
    assert (assigned["SCHEMA"], assigned["ID_SCHEME"]) == ("STRUCTURE_SCHEMA", "SOLUTION_SCHEME")


# Deriving one solution -----------------------------------------------------------------
#
# ``space.config._derive`` and ``Oracle._derive`` make the same generator call. The first
# answers accepted, refused or indeterminate; the second a certificate with at most four
# reasons, and it survives the generator exiting.


class Derivations:
    """Both callers over a stand-in for ``_build_and_validate_solution``."""

    def __init__(self, monkeypatch):
        pytest.importorskip("rocisa", reason="requires the TensileLite rocisa module")
        import tensilelite.BenchmarkProblems as generator
        from tensilelite.Kintsugi.space import config
        from tensilelite.SolutionStructs import Utilities

        from ..advisor.zeroshot import oracle

        self.config, self.reject, self.patch = config, Utilities, monkeypatch
        self.generator = generator
        self.oracle = oracle.Oracle.__new__(oracle.Oracle)
        vars(self.oracle).update(
            derived=0,
            problem=SimpleNamespace(state={}),
            isa=(9, 4, 2),
            constants={},
            assembler=None,
            debug=None,
            capabilities={},
            _codegen=lambda solution: getattr(solution, "codegen", None),
        )
        monkeypatch.setattr(oracle, "solution_state", lambda solution: {"DepthU": 32})

    def both(self, behave):
        """Run both callers on a generator that does ``behave(outcome)``."""

        def stand_in(request, assembler, debug, capabilities, silent=False, outcome=None):
            assert silent is True and outcome is not None
            return behave(outcome)

        # Two places hold the call, the generator module and the name space.config binds at
        # import.
        self.patch.setattr(self.generator, "_build_and_validate_solution", stand_in)
        self.patch.setattr(self.config, "_build_and_validate_solution", stand_in, raising=False)
        space = self.config._derive({}, None, None, {})
        certificate = self.oracle._derive({"MatrixInstruction": [16, 16, 4, 1]})
        return space, certificate

    def refuse(self, *reasons):
        for reason in reasons:
            assert self.reject.reject({}, False, reason)


@pytest.fixture
def derive(monkeypatch):
    return Derivations(monkeypatch)


@needs_generator
def test_an_accepted_solution(derive):
    solution = SimpleNamespace(codegen=None)
    space, certificate = derive.both(lambda outcome: solution)
    assert space == ("accepted", solution, None)
    assert (certificate.legal, certificate.reasons) == (True, [])
    assert certificate.solution is solution and certificate.state == {"DepthU": 32}
    assert len(certificate.digest) == 64


@needs_generator
def test_a_solution_whose_kernel_cannot_be_written(derive):
    """Only the oracle writes the kernel, so only it refuses here."""
    solution = SimpleNamespace(codegen="out of registers")
    space, certificate = derive.both(lambda outcome: solution)
    assert space[0] == "accepted"
    assert (certificate.legal, certificate.reasons) == (False, ["codegen: out of registers"])


@needs_generator
def test_a_refusal_with_reasons(derive):
    refused = object()

    def behave(outcome):
        derive.refuse("too wide", "too wide", "too deep", "c", "d", "e")
        outcome.update(check="Valid", solution=refused)

    space, certificate = derive.both(behave)
    assert space == ("refused", refused, "too wide; too deep; c; d; e")
    assert (certificate.legal, certificate.reasons) == (False, ["too wide", "too deep", "c", "d"])


@needs_generator
@pytest.mark.parametrize(
    "check, state, cause, reasons",
    [
        ("Valid", "refused", "TensileLite marked the solution invalid", ["Valid"]),
        (
            "validateMIParameters",
            "refused",
            "validateMIParameters refused the matrix instruction",
            ["validateMIParameters"],
        ),
        (
            None,
            "indeterminate",
            "TensileLite returned no solution and named no check",
            ["refused without a reason"],
        ),
    ],
)
def test_a_refusal_without_a_reason(derive, check, state, cause, reasons):
    def behave(outcome):
        if check:
            outcome.update(check=check, solution=None)

    space, certificate = derive.both(behave)
    assert (space[0], space[2]) == (state, cause)
    assert (certificate.legal, certificate.reasons) == (False, reasons)


@needs_generator
def test_an_error_the_generator_swallowed(derive):
    """Indeterminate for the parameter space; one more refusal for the oracle."""
    space, certificate = derive.both(lambda outcome: outcome.update(error="KeyError: 'ISA'"))
    assert space == ("indeterminate", None, "TensileLite raised KeyError: 'ISA'")
    assert (certificate.legal, certificate.reasons) == (False, ["KeyError: 'ISA'"])


@needs_generator
def test_a_value_of_the_wrong_type(derive):
    from tensilelite.Common.TypeValidationErrors import ConfigTypeError

    def behave(outcome):
        raise ConfigTypeError("DepthU must be an int")

    space, certificate = derive.both(behave)
    assert space == (
        "refused",
        None,
        "TensileLite refuses the type of a requested value: DepthU must be an int",
    )
    assert (certificate.legal, certificate.reasons) == (
        False,
        ["type refused: DepthU must be an int"],
    )


@needs_generator
def test_only_the_oracle_survives_the_generator_exiting(derive):
    def behave(outcome):
        derive.refuse("a", "b", "c", "d")
        raise SystemExit(1)

    with pytest.raises(SystemExit):
        derive.both(behave)
    certificate = derive.oracle._derive({"DepthU": 32})
    assert (certificate.legal, certificate.reasons) == (
        False,
        ["a", "b", "c", "TensileLite exited"],
    )


# Exported names ------------------------------------------------------------------------


def exported(path):
    """The names a module lists in ``__all__``, read without importing it; None without one."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    literals = {
        target.id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    names = literals.get("__all__")
    if names is None:
        return None
    if isinstance(names, ast.Call):  # sorted(_EXPORTS), the lazy table of a package
        names = literals[names.args[0].id]
    return sorted(ast.literal_eval(names))


def export_lists():
    found = {}
    for prefix, root in (("kintsugi", PACKAGE), ("tensilelite.Kintsugi", PLANNER)):
        for path in sorted(root.rglob("*.py")):
            parts = path.relative_to(root).with_suffix("").parts
            if "tests" in parts or "scripts" in parts:
                continue
            names = exported(path)
            if names is not None:
                module = ".".join([prefix, *(part for part in parts if part != "__init__")])
                found[module] = names
    return found


def test_no_exported_name_has_gone():
    """A name in a module's ``__all__`` stays there until its removal is decided.

    The record is ``fixtures/exports.json``. A name the record lacks need not be recorded to
    pass; record it, with ``KINTSUGI_UPDATE_GOLDENS=1``, when it becomes something callers may
    rely on.
    """
    current = export_lists()
    if os.environ.get("KINTSUGI_UPDATE_GOLDENS") == "1":
        EXPORTS.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    recorded = json.loads(EXPORTS.read_text(encoding="utf-8"))
    gone = {
        module: sorted(set(names) - set(current.get(module, ())))
        for module, names in recorded.items()
        if set(names) - set(current.get(module, ()))
    }
    assert not gone
