# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The catalog follows the generator. A key TensileLite knows without a field fails here."""

import ast
import json
import re

import pytest

from ...Common import ValidParameters
from ...Common.GlobalParameters import defaultInternalSupportParams, defaultSolution
from ...SolutionStructs.Problem import _defaultProblemType
from ...SolutionStructs.Validators import MatrixInstruction
from .. import structural_parameters
from ..parameters import tunable_parameters
from ..space import catalog as catalogs
from ..space.catalog import (
    LANES,
    QUANTITIES,
    SMALL,
    build_catalog,
    capability_reads,
    catalog_bytes,
    expand,
    generator_fingerprint,
    supported_architectures,
)
from ..space.rules import GENERATOR, rule_inventory, rule_kind, rule_modules
from ..space.schema import NAMESPACES, typed, untyped, value_key
from .space_cases import space_cli

WIDENED = {"LdsPadA", "LdsPadB", "LdsBlockSizePerPadA", "LdsBlockSizePerPadB"}


@pytest.fixture(scope="module")
def catalog():
    return build_catalog("gfx942")


def names(catalog, namespace):
    return {field["name"] for field in catalog["fields"] if field["namespace"] == namespace}


def by_id(catalog):
    return {field["id"]: field for field in catalog["fields"]}


def same(first, second):
    """Equal in value and in type, all the way down."""
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(map(same, first, second))
    return type(first) is type(second) and first == second


@pytest.mark.parametrize("arch", supported_architectures())
def test_solution_fields_equal_the_live_registry(arch):
    """Sets are compared, not counts, so any key added to or dropped from the registry fails."""
    catalog = build_catalog(arch, capabilities={})
    registry = ValidParameters.validParametersForArch(arch)
    assert names(catalog, "solution") == set(registry)
    assert names(catalog, "problem") == set(_defaultProblemType)
    assert names(catalog, "support") == set(defaultInternalSupportParams)
    overlay = ValidParameters.newMIValidParameters
    assert names(catalog, "mi") == set(overlay) - set(registry)
    ids = [field["id"] for field in catalog["fields"]]
    assert len(ids) == len(set(ids))
    lanes = {lane["id"] for lane in catalog["lanes"]}
    assert all(field["lane"] in lanes for field in catalog["fields"])
    assert "unclassified" in lanes
    stray = [field["id"] for field in catalog["fields"] if field["lane"] == "unclassified"]
    assert stray == [], "give these fields a lane in space/catalog.py"
    assert {field["namespace"] for field in catalog["fields"]} <= set(NAMESPACES)


def test_counts_at_this_revision(catalog):
    """Pin the sizes of TensileLite's parameter tables.

    A count changes when TensileLite adds or removes a parameter or a value. Check that the
    catalog covers it, then update the count.
    """
    registry = ValidParameters.validParameters
    listed = [values for values in registry.values() if isinstance(values, (list, tuple))]
    assert (len(registry), len(listed), len(registry) - len(listed)) == (225, 205, 20)
    assert sum(len(values) for values in listed) == 21900
    assert len(names(catalog, "mi")) == 17
    assert (len(names(catalog, "problem")), len(names(catalog, "support"))) == (68, 14)
    assert len(defaultSolution) == 201


def test_every_registered_list_round_trips_in_order_and_type(catalog):
    registry = ValidParameters.validParametersForArch("gfx942")
    fields = by_id(catalog)
    listed = 0
    for name, values in registry.items():
        domain = fields[f"solution/{name}"]["domain"]
        if not isinstance(values, (list, tuple)):
            assert domain["kind"] in ("open", "mi-language") and "values" not in domain
            continue
        listed += 1
        assert domain["size"] == len(values)
        assert domain["kind"] == ("enum" if len(values) <= SMALL else "large")
        decoded = [untyped(value) for value in domain["values"]]
        assert len(decoded) == len(values)
        for stored, live in zip(decoded, values):
            if hasattr(live, "_fields"):  # a version stays a version
                assert isinstance(stored, tuple) and stored == tuple(live), name
            else:
                assert same(stored, live), (name, stored, live)
        assert [value_key(value) for value in domain["values"]] == [
            value_key(typed(value)) for value in values
        ]
        if "descriptor" in domain:
            assert same(expand(domain["descriptor"]), list(values)), name
    assert listed == sum(1 for values in registry.values() if isinstance(values, (list, tuple)))
    assert any("descriptor" in field["domain"] for field in catalog["fields"])


def test_true_and_one_stay_distinct(catalog):
    domain = by_id(catalog)["solution/SwInstructionPrefetch"]["domain"]["values"]
    live = ValidParameters.validParameters["SwInstructionPrefetch"]
    assert any(value is True for value in live) and any(
        value == 1 and value is not True for value in live
    )
    keys = [value_key(value) for value in domain]
    assert "true" in keys and "1" in keys and "false" in keys and "0" in keys


def test_open_domains_name_a_validator_or_are_opaque(catalog):
    registry = ValidParameters.validParameters
    fields = by_id(catalog)
    opened = [name for name, values in registry.items() if not isinstance(values, (list, tuple))]
    assert len(opened) == 20
    sources = (ValidParameters, MatrixInstruction)
    opaque = set()
    for name in opened:
        field = fields[f"solution/{name}"]
        domain = field["domain"]
        assert "open" in field["facets"] and domain["size"] is None
        if domain.get("opaque"):
            opaque.add(name)
            assert "validators" not in domain
            continue
        assert domain["validators"]
        for validator in domain["validators"]:
            assert any(callable(getattr(source, validator, None)) for source in sources), validator
    assert {"CustomKernel", "StinkyTofuParameters"} <= opaque
    assert fields["solution/AssertSizeEqual"]["domain"]["validators"] == [
        "checkAssertSizeMapIsValid"
    ]
    assert fields["solution/MatrixInstruction"]["domain"]["kind"] == "mi-language"


def test_lds_widenings_appear_only_on_the_solver_targets():
    """Only the architectures that resolve LdsPad through a solver widen the domains in WIDENED."""
    plain = by_id(build_catalog("gfx942", capabilities={}))

    def changed(first, second):
        return {
            field["name"]
            for name, field in first.items()
            if field["namespace"] == "solution"
            and field["domain"].get("sha256") != second[name]["domain"].get("sha256")
        }

    architectures = supported_architectures()
    assert {"gfx942", "gfx1201"} <= set(architectures)
    widened = set()
    for arch in architectures:
        fields = by_id(build_catalog(arch, capabilities={}))
        if changed(fields, plain):
            widened.add(arch)
            assert changed(fields, plain) == WIDENED, arch
            for name in WIDENED:
                assert (
                    fields[f"solution/{name}"]["domain"]["size"]
                    > plain[f"solution/{name}"]["domain"]["size"]
                ), (arch, name)
            assert (
                plain["solution/LdsPadA"]["domain"]["size"],
                fields["solution/LdsPadA"]["domain"]["size"],
            ) == (11, 148), arch
    assert widened == {"gfx1250", "gfx1250-strict", "gfx1251"}


def test_mi_keys_are_fields_and_the_overlay_is_not_merged(catalog):
    fields = by_id(catalog)
    overlay = ValidParameters.newMIValidParameters
    assert {"MIWaveTile", "MIWaveGroup", "MIBlock", "MatrixInstM"} <= names(catalog, "mi")
    for name in ("ISA", "ThreadTile", "WorkGroup", "WavefrontSize", "Sparse"):
        assert overlay[name] == -1  # the overlay would make each of these a wildcard
        domain = fields[f"solution/{name}"]["domain"]
        assert domain["kind"] in ("enum", "large") and domain["size"] > 1
        assert f"mi/{name}" not in fields
    assert fields["mi/MIWaveTile"]["domain"]["kind"] == "mi-language"
    assert fields["mi/EnableMatrixInstruction"]["domain"]["size"] == 2


def test_facets(catalog):
    fields = by_id(catalog)
    assert "bypass" in fields["solution/NoReject"]["facets"]
    bypass = [field["id"] for field in catalog["fields"] if "bypass" in field["facets"]]
    assert bypass == ["solution/NoReject"]
    diagnostic = {field["name"] for field in catalog["fields"] if "diagnostic" in field["facets"]}
    assert diagnostic == {
        name for name in ValidParameters.validParameters if name.startswith("Debug")
    }
    assert {
        "DebugStreamK",
        "DebugPersistentKernelLoopForever",
        "DebugDisableInstrMask",
    } <= diagnostic
    automatic = {field["name"] for field in catalog["fields"] if "automatic" in field["facets"]}
    assert len(automatic) == 72 and {"GlobalSplitU", "DepthU"} <= automatic
    # A field has facets, not one role. GlobalSplitU is an input, automatic and a launch override.
    split = fields["solution/GlobalSplitU"]["facets"]
    assert {"registered", "automatic", "launch"} <= set(split)
    assert fields["launch/GlobalSplitU"]["id"] != fields["solution/GlobalSplitU"]["id"]
    assert fields["launch/GlobalSplitU"]["domain"]["descriptor"] == {"range": [1, 255, 1]}
    assert fields["solution/GlobalSplitU"]["domain"]["size"] > 255
    launch = {field["name"]: field for field in catalog["fields"] if field["namespace"] == "launch"}
    quantities = {name for name, _, _, _ in QUANTITIES}
    assert set(launch) == {*tunable_parameters(), "M", "N", "Batch", "K", *quantities}
    # Besides its sizes and overrides, a launch has a tile grid, an occupancy and a workspace.
    assert {"Tiles", "TileGrid", "GridOccupancy", "WorkspaceBytes"} <= quantities
    for name in quantities:
        field = launch[name]
        assert field["block"] == "derived" and "quantity" in field["facets"]
        assert field["builder"] and field["unit"] and field["description"]
        assert field["lane"] == "launch" and "default" not in field
    assert launch["WorkspaceBytes"]["unit"] == "bytes"
    assert len({field["builder"] for field in launch.values() if "builder" in field}) == len(
        quantities
    )


def test_registry_changes_reach_the_catalog(monkeypatch):
    """Nothing is listed by hand. A key added to any live source becomes a field."""
    monkeypatch.setitem(ValidParameters.validParameters, "DriftSolution", [0, 1, True])
    monkeypatch.setitem(ValidParameters.newMIValidParameters, "DriftMI", -1)
    monkeypatch.setitem(_defaultProblemType, "DriftProblem", 3)
    monkeypatch.setitem(defaultInternalSupportParams, "DriftSupport", False)
    fields = by_id(build_catalog("gfx942", capabilities={"asmCaps.DriftCap": True}))
    drift = fields["solution/DriftSolution"]
    assert [value_key(value) for value in drift["domain"]["values"]] == ["0", "1", "true"]
    assert drift["lane"] == "unclassified"  # drawn, and reported by the lane test
    assert fields["mi/DriftMI"]["domain"]["kind"] == "mi-language"
    assert fields["problem/DriftProblem"]["default"] == 3
    assert fields["support/DriftSupport"]["default"] is False
    assert "target/asmCaps.DriftCap" in fields
    fewer = {
        key: values for key, values in ValidParameters.validParameters.items() if key != "DepthU"
    }
    monkeypatch.setattr(ValidParameters, "validParameters", fewer)
    assert "solution/DepthU" not in by_id(build_catalog("gfx942", capabilities={}))


def test_annotations_label_fields_and_gate_nothing(catalog):
    fields = by_id(catalog)
    table = structural_parameters()
    for name, parameter in table.items():
        field = fields.get(f"solution/{name}") or fields[f"mi/{name}"]
        assert field["label"] == parameter.label and field["probe"] == parameter.neighbors
        assert field["description"] == parameter.description
    unannotated = names(catalog, "solution") - set(table)
    assert len(unannotated) > 150
    described = [field for field in catalog["fields"] if field.get("description")]
    assert len(described) > 100  # the comments above the registry's keys
    assert fields["derived/LdsNumBytes"]["unit"] == "bytes"


CAPABILITY_READ = re.compile(
    r"\b(asmCaps|archCaps|regCaps|asmBugs)[\"']?\]?\s*(?:\[|\.get\(\s*)[\"'](\w+)[\"']"
)


def test_capability_reads_have_fields(catalog):
    """Every capability key the generator reads has a field, however it is read.

    The reads are found here in the source text, independently of the catalog's own
    syntax-tree survey, by subscript and by ``.get()``, whose key may be missing from
    the probed map.
    """
    target = names(catalog, "target")
    assert target and "target" not in catalog
    read, by_get = set(), set()
    for path in rule_modules():
        lines = path.read_text("utf-8").splitlines()
        text = "\n".join(line.split("#")[0] for line in lines)  # a comment reads nothing
        for match in CAPABILITY_READ.finditer(text):
            read.add(f"{match[1]}.{match[2]}")
            if ".get(" in match[0]:
                by_get.add(f"{match[1]}.{match[2]}")
    assert read and by_get and read <= target, sorted(read - target)
    assert read == set(capability_reads())
    # The two keys the probe of this toolchain does not report are read with a default.
    fields = by_id(catalog)
    unprobed = {field["name"] for field in catalog["fields"] if "unprobed" in field["facets"]}
    assert {"archCaps.HasTDMMulticast", "asmCaps.HasWMMA_f4_32x16"} <= by_get
    assert {"archCaps.HasTDMMulticast", "asmCaps.HasWMMA_f4_32x16"} <= target
    assert unprobed <= by_get
    for name in unprobed:
        assert fields[f"target/{name}"]["assumed"] is capability_reads()[name]["assumed"]
    assert capability_reads()["archCaps.HasTDMMulticast"] == {"assumed": True}
    assert capability_reads()["asmCaps.HasTHModifier"] == {"assumed": False}
    assert capability_reads()["asmCaps.HasNTModifier"] == {}  # a bare subscript has no default
    # Without a probe every key read still has a field, and it says it was not probed.
    bare = by_id(build_catalog("gfx942", capabilities={}))
    assert {name for name in bare if name.startswith("target/")} == {f"target/{n}" for n in read}
    assert all("unprobed" in bare[f"target/{name}"]["facets"] for name in read)


def test_layout_is_static_and_complete(catalog):
    places = [tuple(field["at"]) + (field["block"],) for field in catalog["fields"]]
    lanes = [lane["id"] for lane in catalog["lanes"]]
    assert lanes == [lane for lane, _, _ in LANES]
    for field in catalog["fields"]:
        lane, row, column = field["at"]
        assert lanes[lane] == field["lane"] and 0 <= column < catalog["width"] and row >= 0
    assert len(set(places)) == len(places)
    registry = list(ValidParameters.validParameters)
    for lane in lanes:
        inputs = [
            field
            for field in catalog["fields"]
            if field["lane"] == lane and field["namespace"] == "solution"
        ]
        order = sorted(inputs, key=lambda field: field["at"])
        assert [registry.index(field["name"]) for field in order] == sorted(
            registry.index(field["name"]) for field in order
        )  # registry order inside a lane
    assert sum(lane["fields"] for lane in catalog["lanes"]) == len(catalog["fields"])


def refusal_sites(path):
    """Lines of one generator module that refuse a solution, found in its text alone."""
    patterns = (
        r"^(?!\s*def )[^#\n]*\breject\(",
        r"\[[\"']Valid[\"']\]\s*=\s*False",
        r"\braise\s+Unsupported\w+",
    )
    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        number
        for number, line in enumerate(lines, start=1)
        if any(re.search(pattern, line) for pattern in patterns)
    ]


def test_rule_modules_are_every_module_that_refuses_a_solution():
    """The module list is checked against a scan of the whole generator, not against itself."""
    refusing = set()
    for path in sorted(GENERATOR.rglob("*.py")):
        relative = path.relative_to(GENERATOR)
        if relative.parts[0] in ("Kintsugi", "Tests") or not refusal_sites(path):
            continue
        refusing.add(relative.as_posix())
    # ``reject`` itself is defined in Utilities.py. Its body is the mechanism, not a rule.
    mechanism = "SolutionStructs/Utilities.py"
    assert mechanism in refusing
    source = (GENERATOR / mechanism).read_text(encoding="utf-8")
    functions = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)]
    reject = next(node for node in functions if node.name == "reject")
    assert all(
        reject.lineno < line <= reject.end_lineno for line in refusal_sites(GENERATOR / mechanism)
    )
    listed = {path.relative_to(GENERATOR).as_posix() for path in rule_modules()}
    assert refusing - {mechanism} <= listed, sorted(refusing - {mechanism} - listed)
    assert "ExecutionPolicy.py" in listed and "SolutionStructs/Solution.py" in listed

    # Every raise of UnsupportedExecutionPolicy is a rule of the inventory.
    policy = GENERATOR / "ExecutionPolicy.py"
    raised = [
        number
        for number, line in enumerate(policy.read_text(encoding="utf-8").splitlines(), start=1)
        if re.search(r"\braise UnsupportedExecutionPolicy\(", line)
    ]
    assert len(raised) >= 5
    rules = {
        rule["line"]: rule
        for rule in rule_inventory()
        if rule["module"] == "ExecutionPolicy.py" and rule["kind"] == "raise"
    }
    assert set(raised) <= set(rules)
    messages = " ".join(rules[line]["message"] for line in raised)
    assert "supports WorkAssignment=StaticGrid only" in messages
    assert "requires a persistent TileProcessingStrategy" in messages


def test_rule_inventory_equals_the_reject_calls_in_the_source():
    """Compared as a set of call sites, found here by an independent walk of the syntax tree."""
    found = set()
    writes, raises = set(), set()
    modules = [
        GENERATOR / "SolutionStructs" / "Solution.py",
        *sorted((GENERATOR / "SolutionStructs" / "Validators").glob("*.py")),
        GENERATOR / "ExecutionPolicy.py",
    ]
    assert modules == rule_modules()
    for path in modules:
        module = path.relative_to(GENERATOR).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                called = node.func
                name = getattr(called, "id", None) or getattr(called, "attr", None)
                if name == "reject":
                    found.add((module, node.lineno, node.col_offset))
            elif isinstance(node, ast.Raise):
                raises.add((module, node.lineno, node.col_offset))
            elif isinstance(node, ast.Assign) and ast.unparse(node.value) == "False":
                if any(
                    ast.unparse(target).endswith(("['Valid']", '["Valid"]'))
                    for target in node.targets
                ):
                    writes.add((module, node.lineno, node.col_offset))
    rules = rule_inventory()
    site = lambda rule: (rule["module"], rule["line"], rule["column"])
    assert {site(rule) for rule in rules if rule["kind"] == "reject"} == found
    assert {site(rule) for rule in rules if rule["kind"] == "invalidate"} == writes
    assert {site(rule) for rule in rules if rule["kind"] == "raise"} == raises
    assert found and writes and raises
    assert len({rule["id"] for rule in rules}) == len(rules)
    assert all(rule["incidence"] == "static" for rule in rules)
    lds = [rule for rule in rules if "bytes of LDS" in rule["message"]]
    assert lds and all("MaxLDS" in rule["fields"] for rule in lds)
    assert rule_kind(ast.parse("x = 1").body[0]) is None


def test_catalog_carries_its_identity(catalog):
    assert catalog["generator"] == generator_fingerprint() and len(catalog["generator"]) == 64
    assert catalog["id"] == build_catalog("gfx942")["id"]
    assert catalog["id"] != build_catalog("gfx950")["id"]
    assert len(catalog["rules"]) == len(rule_inventory())
    assert "kintsugi.graph" not in json.dumps(catalog)


def test_two_fresh_runs_give_identical_bytes(catalog):
    first = space_cli("catalog", "--arch", "gfx942", seed="1")
    second = space_cli("catalog", "--arch", "gfx942", seed="2")
    assert first.returncode == second.returncode == 0, first.stderr.decode()
    assert first.stdout == second.stdout and first.stdout
    assert json.loads(first.stdout)["id"] == catalog["id"]
    assert catalog_bytes(catalog) == catalog_bytes(build_catalog("gfx942"))
    refused = space_cli("catalog", "--arch", "gfx000")
    assert refused.returncode == 2 and b"does not support" in refused.stderr


def test_survey_finds_keys_built_from_loop_variables():
    derived = set(catalogs._survey()["derived"])
    assert {
        "LSCA",
        "LSPB",
        "NumLoadsA",
        "NumTotalPackedLoadsB",
        "LdsNumBytes",
        "MacroTile0",
    } <= derived
    assert "CUOccupancy" in catalogs._survey()["artifact"]
