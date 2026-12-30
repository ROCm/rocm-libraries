# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests of the kernel genes of a zero-shot search.

Every catalog parameter has a role, gene domains and moves come from the catalog, the cost
model's fields are covered, and the features a target takes are produced, recorded and ranked
by a stated rule.
"""

import ast
import inspect
import random
import re
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from .advisor_cases import needs_generator
from .test_zeroshot import needs_scorer

pytestmark = needs_generator
BINDING = Path(__file__).resolve().parents[5] / "shared/origami/edit_delta/bindings.cpp"


@pytest.fixture(scope="module")
def genes():
    from kintsugi.advisor.zeroshot import genes as module

    return module


def _architectures():
    from tensilelite.Kintsugi.space.catalog import supported_architectures

    return supported_architectures()


# --- classification ----------------------------------------------------------------------------


def test_every_catalog_parameter_has_exactly_one_role(genes):
    for arch in (None, "gfx942", "gfx950", "gfx1201", "gfx1250"):
        roles = genes.classify(arch)
        assert set(roles) == set(genes.parameters(arch))
        for name, role in roles.items():
            assert role["role"] in ("searched", "pinned", "excluded"), name
            if role["role"] == "searched":
                assert role["searched_as"] and role["modes"], name
            else:
                assert len(role["reason"]) > 20, name
    counts = {
        kind: sum(r["role"] == kind for r in roles.values()) for kind in ("searched", "pinned")
    }
    assert counts["searched"] >= 25 and counts["pinned"] >= 150


def test_the_registry_is_the_same_for_every_architecture_but_its_lds_solver(genes):
    # One classification serves every architecture, because the names never differ.
    base = set(genes.parameters(None))
    for arch in _architectures():
        assert set(genes.parameters(arch)) == base, arch


def test_a_parameter_the_catalog_gains_must_be_classified(genes, monkeypatch):
    fields = dict(genes.parameters(None))
    fields["BrandNewKnob"] = {
        "name": "BrandNewKnob",
        "namespace": "solution",
        "facets": ["registered"],
        "domain": {"kind": "enum", "values": [0, 1]},
        "default": 0,
    }
    monkeypatch.setattr(genes, "parameters", lambda arch=None: fields)
    with pytest.raises(genes.Unclassified, match="BrandNewKnob"):
        genes.classify.__wrapped__(None)
    # a matrix-instruction key is excluded only where the catalog saw the generator write it
    del fields["BrandNewKnob"]
    fields["MINewInput"] = dict(fields["MIWaveTile"], name="MINewInput", facets=["mi"])
    with pytest.raises(genes.Unclassified, match="MINewInput"):
        genes.classify.__wrapped__(None)


def test_a_table_entry_the_catalog_lost_is_an_error(genes, monkeypatch):
    fields = {k: v for k, v in genes.parameters(None).items() if k != "SourceSwap"}
    monkeypatch.setattr(genes, "parameters", lambda arch=None: fields)
    with pytest.raises(genes.Unclassified, match="SourceSwap"):
        genes.classify.__wrapped__(None)


def test_the_features_of_shipped_libraries_are_genes_and_the_split_is_pinned(genes):
    roles = genes.classify()
    for name in (
        "MatrixInstruction",
        "StreamK",
        "UseSubtileImpl",
        "DirectToLds",
        "WorkGroup",  # LocalSplitU is its third entry
        "MIWaveTile",
        "DirectToVgprA",
        "DirectToVgprB",
        "SourceSwap",
        "UseDualFMAC",
    ):
        assert roles[name]["role"] == "searched", name
    split = roles["GlobalSplitU"]
    assert (
        split["role"] == "pinned" and split["value"] == -1 and "automatic split" in split["reason"]
    )


def test_pinned_values_and_gene_domains_are_registry_values(genes):
    for name, (value, _) in genes.PINNED.items():
        values = value.values() if isinstance(value, dict) else [value]
        for item in values:
            assert item == genes.DEFAULT or item in genes.registry(name), name
    for mode in genes.MODES:
        space = genes.Space(mode)
        for key, item in space.genes.items():
            domain = space.domains[key]
            if domain is None or item.select in ("shapes", "tiles"):
                continue
            known = genes.registry(item.parameters[0])
            if item.select == "sides":
                known = {pair[0] for pair in known}
            elif item.select == "third":
                known = {group[2] for group in known}
            assert set(domain) - {0} <= set(known), (mode, key)
            # nothing but the automatic values is left out
            left = [v for v in set(known) - set(domain) if not (type(v) is int and v < 0)]
            assert not left or item.select == "automatic or explicit" and left == [], (mode, key)
    for grid in genes.MAC_SEED_GROUPS:
        assert [*grid, 1] in genes.registry("WorkGroup")


def test_moves_are_the_catalogs_probe_policies(genes):
    fields = genes.parameters()
    for item in genes.GENES:
        policy = fields[item.parameters[-1 if item.key in ("wt0", "wt1", "wg") else 0]].get("probe")
        if item.key == "mi" or policy is None:
            continue
        assert genes.PROBE_STEP[policy] == item.step, item.key
    space = genes.Space("mi")
    genome = space.seeds()[0] | {"wt0": 4, "wt1": 6, "wg0": 2, "wg1": 2, "du": 64}
    assert space.moves(space.genes["wt0"], genome) == [2, 3, 5, 8]
    assert space.moves(space.genes["wt1"], genome) == [3, 5, 7, 12]
    # the catalog's scale move, then the neighbouring registry values
    assert space.moves(space.genes["du"], genome) == [32, 48, 96, 128, 63, 65]
    assert (1, 2) in space.moves(space.genes["wg"], genome)
    assert space.moves(space.genes["sk"], genome) == [3, 4, 5]
    # wave tiles have no table to end at, so the generator bounds them per kernel
    assert space.moves(space.genes["wt0"], genome | {"wt0": 33}) == [32, 34, 66]


# --- cost-model coverage -------------------------------------------------------------------------


# Binding functions that must be there. Each reads a solution or a loader's record of one.
SOLUTION_READERS = ("make_config", "check_compute_units")
RECORD_READERS = ("make_runtime_config", "stream_k_mode", "check_record_units", "selection_refusal")
# Binding functions whose ``record`` is a device's, not a solution's.
DEVICE_READERS = {
    "number": "const nb::dict& record",
    "positive": "const nb::dict& record",
    "optional_number": "const nb::dict& record",
    "stated": "const nb::dict& record",
    "handle_order": "const nb::dict& record",
    "reference_device": "const std::string& arch",
}
# Binding functions that take a loader record under the name solution.
RECORD_AS_SOLUTION = {"rank_inputs": "const nb::dict& solution"}
# Calls on the solution that another scan of this test follows (the execution policy's source).
FOLLOWED_ELSEWHERE = ("normalize_execution_policy",)
# Every other dict the binding names. None holds a solution, and a new name must be placed.
OTHER_DICTS = {"device", "edit", "flags", "shape", "source", "type"}
OTHER_READS = r'(?:field\(type, |type\[|shape\[)"(\w+)"'
SOLUTION = r"\w*[sS]olution\w*"
RECORD = r"\w*[rR]ecord\w*"


def _reads(name):
    """A pattern for reads of a quoted key of a dict called ``name``, through any accessor, by
    index or by ``contains``."""
    return rf'(?:\b\w+\(\s*{name}\s*,\s*|\b{name}\s*\[\s*|\b{name}\s*\.\s*contains\(\s*)"(\w+)"'


def _definitions(source, name, takes=""):
    """``(start, end, parameters)`` of the body of every binding function ``name`` whose
    parameters hold ``takes``; at least one must be there."""
    found = []
    for match in re.finditer(rf"\b{name}\(", source):
        depth, at = 1, match.end()
        while depth and at < len(source):
            depth += {"(": 1, ")": -1}.get(source[at], 0)
            at += 1
        parameters, start, depth = source[match.end() : at - 1], None, 0
        # on to the brace of a body, over qualifiers and a trailing return type; a call ends
        # in the expression or statement it is part of
        for here in range(at, len(source)):
            depth += {"(": 1, ")": -1}.get(source[here], 0)
            if depth < 0 or (depth == 0 and source[here] in ";,=}"):
                break
            if depth == 0 and source[here] == "{":
                start = here
                break
        if start is None or takes not in parameters:
            continue  # a call, a declaration or an overload of other arguments
        if any(start == known for known, _, _ in found):
            continue  # the same body, reached from a mention of the name before it
        depth = 0
        for end in range(start, len(source)):
            depth += {"{": 1, "}": -1}.get(source[end], 0)
            if depth == 0:
                found.append((start, end, parameters))
                break
    if not found:
        wanted = f" that takes {takes}" if takes else ""
        raise AssertionError(f"the binding defines no function {name}{wanted}")
    return found


def _bodies(source, name, takes="nb::dict"):
    """``(parameters, body)`` of every overload of the binding function ``name`` that takes a
    dict."""
    return [
        (parameters, source[start:end])
        for start, end, parameters in _definitions(source, name, takes)
    ]


def _without(binding, names):
    """The binding without the bodies of the functions ``names`` that take what each is listed
    with. Another overload of the name stays in the scan."""
    for name, takes in names.items():
        for start, end, _ in reversed(_definitions(binding, name, takes)):
            binding = binding[:start] + binding[end:]
    return binding


def _of_record(parameters):
    """Whether a function takes a dict whose name says record."""
    return re.search(rf"nb::dict&?\s+{RECORD}\s*(?:,|$)", parameters) is not None


def _quoted(binding, names):
    """``(solution fields, record keys)``, every name quoted by each overload of the functions
    ``names`` that takes a dict, but those read of the type and the shape. An overload's names
    are a loader record's keys if it takes a record, else a solution's fields."""
    fields, keys = set(), set()
    for name in names:
        for parameters, body in _bodies(binding, name):
            quoted = set(re.findall(r'"(\w+)"', body)) - set(re.findall(OTHER_READS, body))
            if _of_record(parameters):
                keys |= quoted
            else:
                fields |= quoted
    return fields, keys


def _placed(binding):
    """Check that every dict the binding names is a solution's, a loader record's or a listed
    other one, and that only a dict called record is made a runtime config elsewhere than in
    the functions listed for it."""
    names = set(re.findall(r"nb::dict&?\s+(\w+)\s*[,)]", binding))
    names |= set(re.findall(r"auto&?\s+(\w+)\s*=\s*nb::cast<nb::dict>", binding))
    unplaced = sorted(
        name
        for name in names - OTHER_DICTS
        if not re.fullmatch(SOLUTION, name) and not re.fullmatch(RECORD, name)
    )
    if unplaced:
        raise AssertionError(f"the binding names dicts this test does not place: {unplaced}")
    for name, takes in RECORD_AS_SOLUTION.items():
        for _, body in _bodies(binding, name, takes):
            others = sorted(set(re.findall(rf"\b{SOLUTION}\b", body)) - {"solution"})
            if "make_runtime_config(solution)" not in body or others:
                raise AssertionError(
                    f"{name} is listed as given a loader record called solution, but does not "
                    f"make it a runtime config or names another solution: {others}"
                )
    rest = _without(binding, RECORD_AS_SOLUTION)
    loaded = set(re.findall(r"\bmake_runtime_config\(\s*(\w+)\s*\)", rest))
    wrong = sorted(name for name in loaded if not re.fullmatch(RECORD, name))
    if wrong:
        raise AssertionError(f"make_runtime_config is given a dict called {wrong}")


def _solution_reads(binding):
    """Every read of a dict whose name says solution, anywhere in the binding but in the
    functions that are given a loader record under that name."""
    return set(re.findall(_reads(SOLUTION), _without(binding, RECORD_AS_SOLUTION)))


def _record_keys(binding):
    """Every key the binding reads of the record a loader holds of a solution. That is each
    name the runtime config quotes, each read of a dict called record anywhere outside the
    functions that read a device's, and the reads of the functions given such a record as a
    solution."""
    for name in RECORD_READERS:
        _definitions(binding, name, "const nb::dict& record")
    keys = _quoted(binding, ("make_runtime_config",))[1]
    keys |= set(re.findall(_reads(RECORD), _without(binding, DEVICE_READERS)))
    for name, takes in RECORD_AS_SOLUTION.items():
        for _, body in _bodies(binding, name, takes):
            keys |= set(re.findall(_reads("solution"), body))
    return keys


class _Conversion:
    """The solution fields a conversion function reads, from the source of its module. They
    are kept per keyword of the object it returns and per key it stores, with local names and
    the module's own helpers followed. A read it cannot follow is an error."""

    def __init__(self, module):
        self.tree = ast.parse(module)
        self.active = []

    def scope(self, owner=None):
        if owner is None:
            return self.tree.body
        return [
            item
            for node in self.tree.body
            if isinstance(node, ast.ClassDef) and node.name == owner
            for item in node.body
        ]

    def function(self, name, owner=None):
        return next(
            (
                node
                for node in self.scope(owner)
                if isinstance(node, ast.FunctionDef) and node.name == name
            ),
            None,
        )

    def called(self, callee, owner):
        """``(function, owner)`` of a call a conversion makes on its solution, if it is here."""
        if isinstance(callee, ast.Name):
            return self.function(callee.id), None
        if isinstance(callee, ast.Attribute) and isinstance(callee.value, ast.Name):
            owner = owner if callee.value.id == "cls" else callee.value.id
            return self.function(callee.attr, owner), owner
        return None, None

    def reads(self, function, owner=None):
        """The reads of ``function``. ``keywords`` holds fields by keyword of the call it
        returns, ``stored`` fields by key it stores, ``constant`` the keys and keywords given a
        literal, and ``every`` each field it reads."""
        empty = SimpleNamespace(keywords={}, stored={}, constant=set(), every=set())
        if function is None or function in self.active:
            return empty
        self.active.append(function)
        subject = next(arg.arg for arg in function.args.args if arg.arg != "cls")
        env, aliases, used = {}, {subject}, set()
        returned = {
            node.value.id
            for node in ast.walk(function)
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Name)
        }
        found = SimpleNamespace(keywords={}, stored={}, constant=set(), every=set())

        def text(node):
            return isinstance(node, ast.Constant) and isinstance(node.value, str)

        def getter(node):
            return (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
            )

        def held(node):  # the solution, a local name made from it, or a part of either
            if isinstance(node, ast.Name):
                return node.id in aliases or bool(env.get(node.id))
            if isinstance(node, ast.Subscript):
                return held(node.value)
            return getter(node) and held(node.func.value)

        def passes(node):
            return isinstance(node, ast.Call) and any(
                isinstance(arg, ast.Name) and arg.id in aliases
                for arg in [*node.args, *(keyword.value for keyword in node.keywords)]
            )

        def helper(callee):
            called, own = self.called(callee, owner)
            if called is None and ast.unparse(callee) not in FOLLOWED_ELSEWHERE:
                raise AssertionError(
                    f"{function.name} line {callee.lineno}: cannot follow {ast.unparse(callee)}, "
                    "which is given the solution"
                )
            return self.reads(called, own)

        def key(node, at):
            if text(node):
                return {node.value}
            if isinstance(node, ast.Constant):
                return set()  # a position in a list
            raise AssertionError(
                f"{function.name} line {at.lineno}: cannot follow a read of the solution by a "
                "key that is not a literal"
            )

        def root(node):
            while not isinstance(node, ast.Name):
                node = node.func.value if isinstance(node, ast.Call) else node.value
            return node

        def follow(node):  # the solution's name under a read this reader knows
            used.add(id(root(node)))

        def fields(node):
            out = set()
            if isinstance(node, ast.Name):
                if node.id in aliases and isinstance(node.ctx, ast.Load) and id(node) not in used:
                    raise AssertionError(
                        f"{function.name} line {node.lineno}: cannot follow a use of the solution "
                        "that is not a read of a key"
                    )
                return set(env.get(node.id, ()))
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Name):
                if node.value.id in aliases:  # another name of the solution
                    used.add(id(node.value))
            if isinstance(node, ast.Subscript) and held(node.value):
                follow(node.value)
                if isinstance(node.ctx, ast.Load):
                    out |= key(node.slice, node)
                elif root(node.value).id in aliases:
                    raise AssertionError(
                        f"{function.name} line {node.lineno}: changes the solution it converts"
                    )
            elif isinstance(node, ast.Compare) and text(node.left) and held(node.comparators[0]):
                follow(node.comparators[0])
                out.add(node.left.value)
            elif isinstance(node, ast.Attribute) and passes(node.value):
                made = helper(node.value.func).keywords
                if node.attr in made:  # one attribute of what a helper returns
                    return set(made[node.attr])
            elif getter(node) and held(node.func.value):
                follow(node.func.value)
                if not node.args:
                    raise AssertionError(f"{function.name} line {node.lineno}: a get without a key")
                out |= key(node.args[0], node)
            elif passes(node):
                out |= helper(node.func).every
                for arg in [*node.args, *(keyword.value for keyword in node.keywords)]:
                    if isinstance(arg, ast.Name) and arg.id in aliases:
                        used.add(id(arg))
            for child in ast.iter_child_nodes(node):
                out |= fields(child)
            return out

        def run(statements, under=frozenset()):
            for statement in statements:
                if isinstance(statement, (ast.FunctionDef, ast.ClassDef)):
                    continue
                if isinstance(statement, ast.If):
                    inner = under | fields(statement.test)
                    run(statement.body, inner)
                    run(statement.orelse, inner)
                    continue
                if isinstance(statement, ast.AugAssign) and held(statement.target):
                    if root(statement.target).id in aliases:
                        raise AssertionError(
                            f"{function.name} line {statement.lineno}: changes the solution it "
                            "converts"
                        )
                if isinstance(statement, ast.Assign) and not (
                    isinstance(statement.value, ast.Name)
                    or isinstance(statement.value, ast.Call)
                    and ast.unparse(statement.value.func) in FOLLOWED_ELSEWHERE
                ):
                    if any(getattr(target, "id", None) in aliases for target in statement.targets):
                        raise AssertionError(
                            f"{function.name} line {statement.lineno}: changes the solution it "
                            "converts"
                        )
                if isinstance(statement, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    given = statement.value
                    same = isinstance(given, ast.Name) and given.id in aliases
                    value = set() if same or given is None else set(under | fields(given))
                    literal = isinstance(given, ast.Constant) and isinstance(statement, ast.Assign)
                    for target in getattr(statement, "targets", None) or [statement.target]:
                        if isinstance(target, ast.Name) and same:
                            aliases.add(target.id)  # another name of the solution
                        elif isinstance(target, ast.Name) and target.id not in aliases:
                            env[target.id] = env.get(target.id, set()) | value
                        elif (
                            isinstance(target, ast.Subscript)
                            and text(target.slice)
                            and getattr(target.value, "id", None) in returned
                        ):  # a key of the dict the function returns
                            name = target.slice.value
                            if literal and name not in found.stored:
                                found.constant.add(name)
                            elif not literal:
                                found.constant.discard(name)
                            found.stored[name] = found.stored.get(name, set()) | value
                elif isinstance(statement, ast.Return) and isinstance(statement.value, ast.Call):
                    for keyword in statement.value.keywords:
                        name, literal = keyword.arg, isinstance(keyword.value, ast.Constant)
                        if literal and name not in found.keywords:
                            found.constant.add(name)
                        elif not literal:
                            found.constant.discard(name)
                        found.keywords[name] = found.keywords.get(name, set()) | set(
                            under | fields(keyword.value)
                        )
                for block in ("body", "orelse", "finalbody"):
                    run(getattr(statement, block, ()), under)

        run(function.body)
        found.every = set().union(*env.values(), *(fields(item) for item in function.body))
        self.active.pop()
        return found


def _record_sources(conversion, loader):
    """``({record key: the solution fields it is made of}, the keys given a literal)`` for the
    record ``scoring.loader_record`` hands the scorer. The keys are those TensileLite's size
    mapping serializes (``SizeMapping.StateKeys``), each from the keyword ``FromOriginalState``
    gives it, then the keys the loader function stores itself."""
    module = _Conversion(conversion)
    mapping = module.function("FromOriginalState", "SizeMapping")
    listed = [
        node.value
        for node in module.scope("SizeMapping")
        if isinstance(node, ast.Assign)
        and [getattr(target, "id", None) for target in node.targets] == ["StateKeys"]
    ]
    if mapping is None or len(listed) != 1:
        raise AssertionError("TensileLite has no SizeMapping.FromOriginalState and StateKeys")
    made = module.reads(mapping, "SizeMapping")
    serialized = ast.literal_eval(listed[0])
    lost = sorted(set(serialized) - set(made.keywords))
    if lost:
        raise AssertionError(f"SizeMapping serializes keys its conversion does not set: {lost}")
    (function,) = ast.parse(textwrap.dedent(loader)).body
    # The loader function copies the serialized keys of that conversion, and only stores keys.
    nodes = list(ast.walk(function))
    branches = (ast.If, ast.While, ast.Try, ast.With, ast.Continue, ast.Break, ast.Delete)
    for node in nodes:
        if isinstance(node, branches):
            raise AssertionError(
                f"loader_record line {node.lineno}: the record depends on a branch"
            )
    loops = [node for node in function.body if isinstance(node, ast.For)]
    key = getattr(loops[0].target, "id", None) if len(loops) == 1 else None
    copy = [f"value = getattr(mapping, {key})", f"record[{key}] = getattr(value, 'value', value)"]
    if (
        key is None
        or ast.unparse(loops[0].iter) != "SizeMapping.StateKeys"
        or [ast.unparse(item) for item in loops[0].body] != copy
        or loops[0].orelse
    ):
        raise AssertionError("loader_record no longer copies SizeMapping.StateKeys")
    plain = ("mapping = SizeMapping.FromOriginalState(solution)", "record = {}", "return record")
    seen = []
    for node in function.body:
        line = ast.unparse(node)
        stores = (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Subscript)
            and ast.unparse(node.targets[0].value) == "record"
            and isinstance(node.targets[0].slice, ast.Constant)
        )
        words = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        if stores and node.lineno < loops[0].lineno:
            raise AssertionError(
                f"loader_record line {node.lineno}: a key stored before the copy, which the "
                "copy may replace"
            )
        if not (stores or words or isinstance(node, ast.ImportFrom) or node in loops):
            if line not in plain:
                raise AssertionError(
                    f"loader_record line {node.lineno}: a statement this test does not follow: "
                    f"{line}"
                )
            seen.append(line)
    if seen != list(plain) or ast.unparse(function.body[-1]) != plain[-1]:
        raise AssertionError("loader_record no longer copies SizeMapping.StateKeys")
    for node in nodes:
        if isinstance(node, ast.Attribute) and getattr(node.value, "id", None) == "record":
            raise AssertionError(f"loader_record changes the record through record.{node.attr}")
    added = module.reads(function)
    sources = {name: made.keywords[name] for name in serialized}
    sources.update(added.stored)
    constant = (made.constant & set(serialized)) - set(added.stored) | added.constant
    return sources, constant


def _first_body(source, name):
    """The body after the first signature of ``name`` that takes a solution, found by text,
    whatever stands around it."""
    start = source.index(f" {name}(const nb::dict& solution")
    depth, at = 0, source.index("{", start)
    for end in range(at, len(source)):
        depth += {"{": 1, "}": -1}.get(source[end], 0)
        if depth == 0:
            return source[at:end]
    raise AssertionError(name)


def _body_fields(binding, replay, policy):
    """A scan by function body. It gives every name quoted in the bodies of ``make_config``,
    ``check_compute_units`` and, where a signature of it takes a solution,
    ``make_runtime_config``, but those read of the type and the shape, and what
    ``scoring.runtime_fields`` and the execution policy read."""
    found = set()
    for name in ("make_config", "make_runtime_config", "check_compute_units"):
        if name == "make_runtime_config" and f" {name}(const nb::dict& solution" not in binding:
            continue
        body = _first_body(binding, name)
        literals = set(re.findall(r'"(\w+)"', body))
        other = set(re.findall(r'(?:field\(type, |type\[|shape\[)"(\w+)"', body))
        found |= literals - other
    found |= set(re.findall(r'fields(?:\.get\(|\[)"(\w+)"', replay))
    found |= set(re.findall(r'state\.get\("(\w+)"', policy))
    found |= set(re.findall(r'"(\w+)" (?:not )?in state', policy))
    return found


def _direct_fields(binding, replay, policy):
    """The solution fields read directly, without the loader record. They are any access to a
    dict whose name says solution in the binding, the hint helper's argument, and what
    ``scoring.runtime_fields`` and the execution policy read."""
    found = set(re.findall(r'field\(\s*\w*[sS]olution\w*\s*,\s*"(\w+)"', binding))
    found |= set(re.findall(r'\w*[sS]olution\w*\[\s*"(\w+)"\s*\]', binding))
    found |= set(re.findall(r'\w*[sS]olution\w*\.contains\(\s*"(\w+)"', binding))
    found |= set(re.findall(r'hint\(\s*"(\w+)"', binding))
    found |= set(re.findall(r'fields(?:\.get\(|\[)"(\w+)"', replay))
    found |= set(re.findall(r'support\.get\("(\w+)"', replay))
    found |= set(re.findall(r'state\.get\("(\w+)"', policy))
    found |= set(re.findall(r'"(\w+)" (?:not )?in state', policy))
    return found


def _model_fields(binding, replay, policy, conversion, loader):
    """Every solution field the scorer binding, ``scoring.runtime_fields`` and the execution
    policy read, from their source text.

    The fields are every name the binding's solution functions quote, any read of a dict whose
    name says solution, the hint helper's argument, the support switches read through
    InternalSupportParams and, for each key the binding reads of a loader record, the fields
    TensileLite's conversion makes that key from. A key the loader does not write, or one made
    from nothing that is not a literal, is an error.
    """
    for name in SOLUTION_READERS:  # each must have an overload that takes a solution
        if all(_of_record(parameters) for parameters, _ in _bodies(binding, name)):
            raise AssertionError(f"the binding defines no function {name} that takes a solution")
    found = _quoted(binding, SOLUTION_READERS + ("make_runtime_config",))[0]
    # The body scan and the direct-read scan are part of the union, whatever the scans below
    # make of the same source.
    found |= _body_fields(binding, replay, policy) | _direct_fields(binding, replay, policy)
    _placed(binding)
    found |= _solution_reads(binding)
    found |= set(re.findall(r'hint\(\s*"(\w+)"', binding))
    sources, constant = _record_sources(conversion, loader)
    keys = _record_keys(binding)
    unknown = sorted(keys - set(sources))
    if unknown:
        raise AssertionError(f"the binding reads record keys the loader does not write: {unknown}")
    unread = sorted(key for key in keys - constant if not sources[key])
    if unread:
        raise AssertionError(f"record keys the binding reads are made of no known field: {unread}")
    for key in keys:
        found |= sources[key]
    found |= set(re.findall(r'fields(?:\.get\(|\[)"(\w+)"', replay))
    found |= set(re.findall(r'support\.get\("(\w+)"', replay))
    found |= set(re.findall(r'state\.get\("(\w+)"', policy))
    found |= set(re.findall(r'"(\w+)" (?:not )?in state', policy))
    return found


def _sources():
    from kintsugi.advisor.zeroshot import scoring
    from tensilelite import Contractions, ExecutionPolicy

    return (
        BINDING.read_text(),
        inspect.getsource(scoring.runtime_fields),
        inspect.getsource(ExecutionPolicy),
        inspect.getsource(Contractions),
        inspect.getsource(scoring.loader_record),
    )


def _grown(text, old, new):
    """``text`` with ``new`` put in place of the one ``old`` it holds."""
    assert text.count(old) == 1, old
    return text.replace(old, new)


@pytest.mark.skipif(not BINDING.is_file(), reason="the scorer binding source is not checked out")
def test_every_field_the_cost_model_reads_is_a_gene_or_pinned(genes):
    from tensilelite.Contractions import SizeMapping

    binding, replay, policy, conversion, loader = _sources()
    fields = _model_fields(binding, replay, policy, conversion, loader)
    # the direct reads stand on their own, and the loader record adds to them and replaces none
    direct = _direct_fields(binding, replay, policy)
    assert {"MacroTile0", "UseSubtileImpl", "LocalSplitU", "TileProcessingStrategy"} <= direct
    assert "SupportStreamKPerTileExtraIters" in direct  # read through InternalSupportParams
    plain = genes.model_coverage(direct)
    assert set(plain) == direct <= fields
    assert plain["SupportStreamKPerTileExtraIters"]["role"] == "support"
    grown = binding + '\n    field(solution, "NewBindingRead");'
    assert grown != binding
    for name, texts in (
        ("NewBindingRead", (grown, replay, policy)),
        ("NewReplayRead", (binding, replay + '\n    fields.get("NewReplayRead")', policy)),
        ("NewSupportRead", (binding, replay + '\n    support.get("NewSupportRead")', policy)),
        ("NewPolicyRead", (binding, replay, policy + '\n    state.get("NewPolicyRead")')),
    ):
        more = _direct_fields(*texts)
        assert name in more
        with pytest.raises(genes.Unclassified, match=name):
            genes.model_coverage(more)
    with pytest.raises(genes.Unclassified, match="FieldTheModelStartedReading"):
        genes.model_coverage(direct | {"FieldTheModelStartedReading"})
    bodies = _body_fields(binding, replay, policy)
    assert {"MacroTile0", "UseSubtileImpl", "LocalSplitU", "TileProcessingStrategy"} <= bodies
    before = genes.model_coverage(bodies)
    assert set(before) == bodies <= fields
    with pytest.raises(genes.Unclassified, match="FieldTheModelStartedReading"):
        genes.model_coverage(bodies | {"FieldTheModelStartedReading"})
    for name in ("make_config", "check_compute_units"):
        with pytest.raises(ValueError):
            _body_fields(
                binding.replace(f" {name}(const nb::dict& solution", " x("), replay, policy
            )
    # The runtime ranks the record a library loader holds. Each key the binding reads of it is
    # one the loader writes, and stands for the solution fields TensileLite makes it from.
    keys = _record_keys(binding)
    sources, constant = _record_sources(conversion, loader)
    assert {"TDMFuse", "macroTile", "workGroupMapping", "globalSplitU", "index"} <= keys
    assert keys <= set(sources), sorted(keys - set(sources))
    extra = {"perTileExtraIters", "mxScaleFormat", "index", "CUCount"}
    assert set(sources) == set(SizeMapping.StateKeys) | extra
    assert sources["TDMFuse"] == {"TDMFuse"} and sources["index"] == {"SolutionIndex"}
    assert sources["macroTile"] == {"MacroTile0", "MacroTile1"}
    assert sources["workGroupMapping"] == {"WorkGroupMapping", "SpaceFillingAlgo", "SFCWGM"}
    assert sources["perTileExtraIters"] == {
        "InternalSupportParams",
        "SupportStreamKPerTileExtraIters",
    }
    assert sources["globalAccumulation"] == {"_GlobalAccumulation"}
    assert sources["mxScaleFormat"] == {"MXScaleFormat"}
    assert {key for key in keys if not sources[key]} == {"packBatchDims"} <= constant
    assert {name for key in keys for name in sources[key]} <= fields
    covered = genes.model_coverage(fields)
    assert covered["SupportStreamKPerTileExtraIters"]["role"] == "support"
    assert covered["TDMFuse"]["role"] == "pinned"
    # a read added anywhere in the sources is seen, and fails until it is classified
    rest = (replay, policy, conversion, loader)
    config = "config_t make_runtime_config(const nb::dict& record) {"
    units = "void check_compute_units(const nb::dict& solution, const hardware_t& hardware) {"
    local = "const auto record = nb::cast<nb::dict>(records[row]);"
    inputs = "const auto c        = make_runtime_config(solution);"
    fuse = "int(d.get('TDMFuse', 0))"
    stored = "    return record\n"
    made = "config_t make_config(const nb::dict& solution, const nb::dict& type) {"
    first = "        pgr = int(d['PrefetchGlobalRead'])\n"
    copy = "        value = getattr(mapping, key)\n"
    for name, texts in (
        ("NewBindingRead", (binding + '\n    field(solution, "NewBindingRead");', *rest)),
        (
            "NewUnitsRead",
            (_grown(binding, units, units + '\n  later(solution, "NewUnitsRead");'), *rest),
        ),
        (  # an overload of a function given a record as a solution, with a solution of its own
            "NewHandleRead",
            (
                binding
                + "\nint rank_inputs(nb::handle item) {\n  auto solution = nb::cast<nb::dict>(item);"
                + '\n  return field(solution, "NewHandleRead");\n}',
                *rest,
            ),
        ),
        (  # an overload of rank_inputs that takes a solution under another name
            "depthU",
            (
                binding
                + "\nint rank_inputs(const nb::dict& raw_solution) {"
                + '\n  return field(raw_solution, "depthU");\n}',
                *rest,
            ),
        ),
        (  # an overload of the runtime config that takes a solution, so its names are fields
            "grvwA",
            (
                "int make_runtime_config(const nb::dict& solution, int) {"
                + '\n  const char* key = "grvwA";\n  return field(solution, key);\n}\n'
                + binding,
                *rest,
            ),
        ),
        (  # a signature in a comment before an overload that takes a solution
            "grvwA",
            (
                _grown(
                    binding,
                    "config_t make_runtime_config(const nb::dict& record) {",
                    "// See make_runtime_config(const nb::dict& record)"
                    + "\nint make_runtime_config(const nb::dict& solution, bool) {"
                    + '\n  const char* key = "grvwA";\n  return field(solution, key);\n}\n'
                    + "config_t make_runtime_config(const nb::dict& record) {",
                ),
                *rest,
            ),
        ),
        (  # what another overload reads of the type does not take a name from a solution's
            "NewUnitKey",
            (
                _grown(
                    binding,
                    units,
                    units + '\n  const char* key = "NewUnitKey";\n  (void)field(solution, key);',
                )
                + '\nint check_compute_units(const nb::dict& type) { return field(type, "NewUnitKey"); }',
                *rest,
            ),
        ),
        (  # a definition with a trailing return type
            "NewTrailingRead",
            (
                "auto make_config(const nb::dict& solution) -> decltype(0) {"
                + '\n  const char* key = "NewTrailingRead";\n  return field(solution, key);\n}\n'
                + binding,
                *rest,
            ),
        ),
        (  # a solution read in a function that is otherwise left out of a scan
            "NewOverloadRead",
            (
                'int number(const nb::dict& solution) { return solution["NewOverloadRead"]; }\n'
                + binding,
                *rest,
            ),
        ),
        (
            "NewAddedRead",
            (binding, replay, policy)
            + (_grown(conversion, first, first + "        pgr += int(d.get('NewAddedRead', 0))\n"),)
            + (loader,),
        ),
        (
            "NewAliasRead",
            (binding, replay, policy)
            + (
                _grown(
                    _grown(conversion, first, "        alias = d\n" + first),
                    fuse,
                    "int(alias.get('NewAliasRead', 0))",
                ),
                loader,
            ),
        ),
        ("NewReplayRead", (binding, replay + '\n    fields.get("NewReplayRead")', *rest[1:])),
        ("NewSupportRead", (binding, replay + '\n    support.get("NewSupportRead")', *rest[1:])),
        (
            "NewPolicyRead",
            (binding, replay, policy + '\n    state.get("NewPolicyRead")', *rest[2:]),
        ),
        (
            "NewConversionRead",
            (
                binding,
                replay,
                policy,
                _grown(conversion, fuse, "int(d.get('NewConversionRead', 0))"),
            )
            + (loader,),
        ),
        (
            "NewNestedRead",
            (binding, replay, policy)
            + (_grown(conversion, fuse, "int(d['InternalSupportParams'].get('NewNestedRead', 0))"),)
            + (loader,),
        ),
        (
            "NewLoaderRead",
            (binding, replay, policy, conversion)
            + (
                _grown(
                    loader, stored, '    record["index"] = solution.get("NewLoaderRead")\n' + stored
                ),
            ),
        ),
        (  # a new key of the record, read by the binding, whose source field must be placed
            "NewSolutionField",
            (
                _grown(binding, config, config + '\n  optional(record, "NewRecordKey", 0);'),
                replay,
                policy,
                _grown(
                    _grown(conversion, "'TDMFuse',\n", "'TDMFuse', 'NewRecordKey',\n"),
                    fuse,
                    fuse + ", NewRecordKey=d.get('NewSolutionField', 0)",
                ),
                loader,
            ),
        ),
    ):
        more = _model_fields(*texts)
        assert name in more
        with pytest.raises(genes.Unclassified, match=name):
            genes.model_coverage(more)
    # A read the scanner cannot place is an error. The cases are a record key the loader does not
    # write (read through any accessor, by index, or of a local record), a serialized key that
    # went, a dict under a new name, a key made of nothing, a read by a computed key and a
    # changed loader.
    for match, texts in (
        (
            "NewRecordRead",
            (_grown(binding, config, config + '\n  optional(record, "NewRecordRead", 0);'), *rest),
        ),
        (
            "NewQuotedRead",
            (_grown(binding, config, config + '\n  later(record)["NewQuotedRead"];'), *rest),
        ),
        (
            "NewLocalRead",
            (_grown(binding, local, local + '\n    get(record, "NewLocalRead");'), *rest),
        ),
        (
            "NewReader",
            (
                binding + '\nint later(const nb::dict& record) { return record["NewReader"]; }',
                *rest,
            ),
        ),
        ("kernel", (binding + "\nint later(const nb::dict& kernel) { return 0; }", *rest)),
        (  # rank_inputs is given a loader record, where a solution's name for a field is no key
            "DepthU",
            (_grown(binding, inputs, inputs + '\n  optional(solution, "DepthU", 0);'), *rest),
        ),
        (
            "make_runtime_config is given",
            (
                binding
                + "\nvoid later(const nb::dict& solution) { make_runtime_config(solution); }",
                *rest,
            ),
        ),
        (  # a key stored in another dict than the record
            "does not follow: scratch",
            (binding, replay, policy, conversion)
            + (
                _grown(
                    loader,
                    '    record["mxScaleFormat"] = mxScaleFormatId(solution)\n',
                    '    scratch = {}\n    scratch["mxScaleFormat"] = mxScaleFormatId(solution)\n',
                ),
            ),
        ),
        (
            r"does not follow: record \|=",
            (binding, replay, policy, conversion)
            + (
                _grown(
                    loader, stored, '    record |= {"TDMFuse": solution.get("NewFlag")}\n' + stored
                ),
            ),
        ),
        (
            "not a read of a key",
            (binding, replay, policy)
            + (
                _grown(
                    _grown(conversion, first, "        alias = d.copy()\n" + first),
                    fuse,
                    "int(alias.get('NewCopyRead', 0))",
                ),
                loader,
            ),
        ),
        (  # an overload of other arguments does not stand for the function that reads a solution
            "no function make_config that takes nb::dict",
            (_grown(binding, made, "config_t make_config(int solution, int type) {"), *rest),
        ),
        (
            "changes the solution",
            (binding, replay, policy)
            + (
                _grown(
                    conversion,
                    first,
                    "        d['PrefetchGlobalRead'] += int(d.get('NewField', 0))\n" + first,
                ),
                loader,
            ),
        ),
        (
            "changes the solution",
            (binding, replay, policy)
            + (
                _grown(
                    conversion,
                    first,
                    "        d |= {'PrefetchGlobalRead': d.get('NewField', 0)}\n" + first,
                ),
                loader,
            ),
        ),
        (
            "changes the solution",
            (binding, replay, policy)
            + (_grown(conversion, first, "        d = d['Nested']\n" + first), loader),
        ),
        (
            "stored before the copy",
            (binding, replay, policy, conversion)
            + (
                _grown(
                    loader,
                    "    record = {}\n",
                    '    record = {}\n    record["adaptiveGemm"] = solution.get("AdaptiveGemm", 0)\n',
                ),
            ),
        ),
        (
            "cannot follow helper",
            (binding, replay, policy, _grown(conversion, fuse, "int(helper(d))"), loader),
        ),
        (
            "depends on a branch",
            (binding, replay, policy, conversion)
            + (
                _grown(
                    loader,
                    copy,
                    '        if solution.get("NewFlag"):\n            continue\n' + copy,
                ),
            ),
        ),
        (
            "TDMFuse",
            (binding, replay, policy, _grown(conversion, "'TDMFuse',\n", "\n"), loader),
        ),
        ("TDMFuse", (binding, replay, policy, _grown(conversion, fuse, "int(unknown)"), loader)),
        (
            "not a literal",
            (binding, replay, policy, _grown(conversion, fuse, "int(d.get(name, 0))"), loader),
        ),
        (
            "record.update",
            (binding, replay, policy, conversion)
            + (_grown(loader, stored, "    record.update(solution)\n" + stored),),
        ),
        (
            "StateKeys",
            (binding, replay, policy, conversion)
            + (_grown(loader, "in SizeMapping.StateKeys:", "in SizeMapping.StateKeys[:9]:"),),
        ),
    ):
        with pytest.raises(AssertionError, match=match):
            _model_fields(*texts)
    # each binding function that reads a solution must be found
    for name in SOLUTION_READERS + RECORD_READERS:
        gone = re.sub(rf"\b{name}\(", f"renamed_{name}(", binding)
        assert gone != binding
        with pytest.raises(AssertionError, match=f"no function {name}"):
            _model_fields(gone, *rest)
    assert set(covered) == fields
    # a derived field is a field the catalog derives, and its sources are classified inputs
    names = {field["name"]: field["namespace"] for field in genes.catalog()["fields"]}
    for roles in (before, plain, covered):
        for name, role in roles.items():
            if role["role"] == "derived":
                assert names.get(name, "derived") in ("derived", "artifact", "mi"), name
                assert all(source in genes.parameters() for source in role["from"]), name
            elif role["role"] == "pinned":
                assert (
                    name in genes.MODEL_PINNED
                ), f"{name} is read by the model: give its own reason"
    with pytest.raises(genes.Unclassified, match="FieldTheModelStartedReading"):
        genes.model_coverage(fields | {"FieldTheModelStartedReading"})


def test_requests_set_only_gene_parameters_and_stated_pins(genes):
    from kintsugi.advisor.zeroshot import synth

    allowed = {name for item in genes.GENES for name in item.parameters} | set(genes.PINNED)
    rng = random.Random(7)
    for mode in genes.MODES:
        space = genes.Space(mode, shapes=[[16, 16, 16, 1], [32, 32, 8, 1]])
        genomes = space.seeds()[::37]
        genomes += [space.mutate(rng.choice(genomes), rng) for _ in range(300)]
        for genome in genomes:
            params = (
                synth.mi_params(genome, [16, 16, 16, 1])
                if mode == "mi"
                else synth.mac_params(genome)
            )
            assert set(params) <= allowed, set(params) - allowed
            if mode == "mac":
                assert params["ScheduleIterAlg"] == genes.PINNED["ScheduleIterAlg"][0]["mac"]
            if not genes.stream_k(genome):
                assert params["GlobalSplitU"] == genes.PINNED["GlobalSplitU"][0]


# --- seeds, mutation, pins -----------------------------------------------------------------------


def test_seed_grids_are_stable_and_inside_the_domains(genes):
    from kintsugi.advisor.zeroshot import synth

    mi, mac = synth.seed_genomes("mi"), synth.seed_genomes("mac")
    assert (len(mi), len(mac)) == (832, 1680)
    assert mi[0] == dict(wt0=1, wt1=1, wg0=1, wg1=1, du=16, pgr=2, lds1=0, sk=0, grvw=0)
    assert [(g["wg0"], g["wg1"]) for g in mi[:40:5]] == [
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
        (1, 4),
        (4, 1),
        (2, 4),
        (4, 2),
    ]
    # the first vector seeds are the probes of the coverage gate, so their order is part of it
    assert {(g["tt0"], g["tt1"]) for g in mac[:24]} == {(2, 2)}
    assert [(g["wg0"], g["wg1"]) for g in mac[:24:6]] == list(genes.MAC_SEED_GROUPS[:4])
    for mode, seeds in (("mi", mi), ("mac", mac)):
        space = genes.Space(mode)
        for genome in seeds:
            for key, item in space.genes.items():
                if key != "mi":
                    assert space.admits(item, space.get(genome, item)), (mode, key, genome)
    assert set(synth.GENES) == set(genes.MODES) and synth.GENES["mi"]["sk"] == (0, 3, 4, 5)


def test_mutation_is_deterministic_moves_every_gene_and_keeps_frozen_ones(genes):
    space = genes.Space("mi", shapes=[[16, 16, 16, 1], [32, 32, 8, 1]])
    parent = space.seeds()[100]

    def children(seed, frozen=()):
        rng = random.Random(seed)
        return [space.mutate(parent, rng, frozen) for _ in range(600)]

    assert children(5) == children(5) and children(5) != children(6)
    moved = {key for child in children(5) for key in child if child[key] != parent.get(key)}
    assert moved >= {"mi", "wt0", "wt1", "wg0", "du", "pgr", "lds1", "sk", "grvw", "lsu"}
    assert moved >= {"dtl", "dtva", "dtvb", "swap", "subtile", "tlds", "ldstr", "dual"}
    frozen = children(5, frozen=("sk", "dual"))
    assert all("dual" not in child and child["sk"] == parent["sk"] for child in frozen)
    for child in children(9):
        for key, item in space.genes.items():
            assert space.admits(item, space.get(child, item)), (key, child)


def test_pins_freeze_their_gene_and_reach_every_request(genes):
    from kintsugi.advisor.zeroshot import always_on
    from kintsugi.advisor.zeroshot.synth import Synthesis, seed_genomes

    # every pinnable parameter is a gene's, with the registry's values
    assert set(always_on.IN_PROCESS) == set(genes.PINNABLE)
    for name, values in always_on.IN_PROCESS.items():
        assert [type(v)(x) for v, x in zip(genes.registry(name), values)] == genes.registry(name)
    # a pin on a gene no cost model reads is set on requests and leaves the search alone
    assert genes.shadow({"UseDualFMAC": 0, "StreamK": 5}) == {"UseDualFMAC": 0}
    assert genes.frozen({"UseDualFMAC": 0, "StreamK": 5}) == ("sk",)
    genome = dict(seed_genomes("mac")[0], tt0=4, tt1=4)
    for pinned, expected in ((1, True), (0, False)):
        fake = SimpleNamespace(pins={"UseDualFMAC": pinned})
        (params,) = Synthesis.params(fake, [dict(genome, dual=not expected)], None)
        assert params["UseDualFMAC"] is expected
    (params,) = Synthesis.params(SimpleNamespace(pins={"StreamK": 5}), [genome], None)
    assert params["StreamK"] == 5 and "GlobalSplitU" not in params
    assert genes.pinned_genome({"sk": 0}, {"StreamK": 4}) == {"sk": 4}
    assert genes.stream_k({"sk": 1}) == 3  # 1 is the flag of earlier records, read as Stream-K 3


# --- what the target takes -------------------------------------------------------------------------


def _certificate(legal, state=None, reasons=(), genome=None):
    kernel = {k: v for k, v in (genome or {}).items() if k[:2] in ("tt", "wg", "du", "gr", "vw")}
    digest = repr(sorted((state or {}).items())) + repr(sorted(kernel.items()))
    return SimpleNamespace(legal=legal, state=state or {}, reasons=list(reasons), digest=digest)


def test_probe_keeps_what_the_generator_and_the_assembler_take(genes):
    space = genes.Space("mac")
    references = space.seeds()[:3]

    def derive(genomes):
        out = []
        for genome in genomes:
            if genome.get("dtl"):
                out.append(_certificate(False, reasons=["DirectToLds not supported on this ISA"]))
                continue
            if genome.get("ldstr") and not genome.get("sk"):
                out.append(_certificate(False, reasons=["needs a persistent kernel"]))
                continue
            if genome.get("lsu", 1) > 4:
                out.append(_certificate(False, reasons=["LoopIters need to greater than 0"]))
                continue
            state = {
                "UseDualFMAC": bool(genome.get("dual")),
                "SourceSwap": bool(genome.get("swap")),
                "UseSubtileImpl": False,  # the generator drops the request
                # the automatic layout resolves to 1
                "TransposeLDS": genome["tlds"] if genome.get("tlds", -1) != -1 else 1,
                "DirectToVgprA": bool(genome.get("dtva")),
                "DirectToVgprB": bool(genome.get("dtvb")),
                "LDSTrInst": bool(genome.get("ldstr")),
                "LocalSplitU": genome.get("lsu", 1),
                "TileProcessingStrategy": "StreamK" if genome.get("sk") else "None",
                "WorkAssignment": {4: "DynamicWorkQueue", 5: "Hybrid"}.get(
                    genome.get("sk"), "StaticGrid"
                ),
            }
            out.append(_certificate(True, state, genome=genome))
        return out

    def assembles(certificate):
        return "invalid instruction" if certificate.state["SourceSwap"] else None

    census = space.probe(references, derive, assembles)
    assert space.domains["sk"] == (0, 3, 4, 5) and space.domains["dual"] == (False, True)
    assert census["dtl"]["1"]["status"] == "refused" and "ISA" in census["dtl"]["1"]["reason"]
    assert census["subtile"]["True"]["status"] == "dropped"
    assert census["tlds"]["1"]["status"] == "same kernel" and space.domains["tlds"] == (-1, 0, 2)
    # the whole record, with the counts, the verdict and the first companion it was tried beside
    assert census["swap"]["True"] == {
        "tried": 3,
        "carried": 3,
        "status": "not assembled",
        "reason": "invalid instruction",
        "not_assembled": 3,
        "not_assembled_beside": {"dtva": True, "reason": "invalid instruction"},
    }
    assert ("swap", True) in space.fragile  # each kernel that carries it would be assembled
    assert space.domains["lsu"] == (1, 2, 4) and census["lsu"]["8"]["status"] == "refused"
    assert {"dtl", "subtile", "swap"} <= set(space.inactive)
    # refused alone and taken beside the first legal feature value, so kept with that companion
    assert census["ldstr"]["True"]["beside"] == {"sk": 3}
    assert census["ldstr"]["True"]["alone"] == "needs a persistent kernel"
    assert "dtl" not in space.active() and "dual" in space.active()
    # the preferred value is what seeds carry; every other value is seeded on legal parents
    assert space.seed_values == {"dual": True} and all(g["dual"] for g in space.seeds()[:50])
    featured = space.feature_seeds(space.seeds()[:64], per_value=4)
    by_gene = {}
    for genome in featured:
        for key in ("sk", "dtva", "dtvb", "lsu", "tlds", "ldstr", "dual"):
            if genome.get(key, space.genes[key].default) != space.seeds()[0].get(
                key, space.genes[key].default
            ):
                by_gene.setdefault(key, set()).add(genome[key])
    assert by_gene == {
        "sk": {3, 4, 5},
        "dtva": {True},
        "dtvb": {True},
        "lsu": {2, 4},
        "tlds": {0, 2},
        "ldstr": {True},
        "dual": {False},
    }
    assert all(g["sk"] == 3 for g in featured if g.get("ldstr"))  # seeded with its companion
    record = space.record()
    assert record["schema"] == genes.SCHEMA and record["parameters"]["dtl"]["searched"] is False
    assert (
        record["parameters"]["dual"]["starting_values"] is True
        and record["parameters"]["wg"]["domain"] == "open"
    )
    assert record["parameters"]["du"]["domain"] == {"values": 1023, "low": 2, "high": 1024}
    roles = genes.classify()
    assert sum(role["role"] == "searched" for role in roles.values()) == 32
    assert record["pinned"] + record["excluded"] + 32 == len(genes.parameters()) == len(roles)


def test_the_blind_rule_counts_departures_from_the_preferred_values(genes):
    space = genes.Space("mac")
    base = space.seeds()[0]
    assert space.departures(base) == 0 and space.departures(base | {"sk": 4, "dtva": True}) == 2
    space.seed_values["dual"] = True  # the target takes the dual-issue form
    assert space.departures(base | {"dual": True}) == 0 and space.departures(base) == 1


# --- with the generator and the scorer -------------------------------------------------------------


# The number of reference kernels a space is probed with, a job's own and four.
REFERENCES = pytest.mark.parametrize("references", (None, 4), ids=("default", "four"))


def _space(search, references):
    return search.open_space() if references is None else search.open_space(references)


def _opened(arch, label, layout="NN", pins=None, references=None):
    from kintsugi.advisor.zeroshot import synth

    search = synth.Synthesis(arch, label, layout, progress=lambda _m: None, pins=pins)
    search.choose_mode()
    search.make_sizes()
    return search, _space(search, references)


@needs_scorer
@REFERENCES
def test_gfx1201_fp16_takes_stream_k_modes_direct_to_vgpr_and_source_swap(references):
    from kintsugi.advisor.zeroshot.scoring import runtime_fields

    search, record = _opened("gfx1201", "f16->f16/f32", references=references)
    table = record["parameters"]
    assert table["sk"]["domain"] == [0, 3, 4, 5] and table["swap"]["domain"] == [False, True]
    assert table["dtva"]["searched"] and table["dtvb"]["searched"]
    # refusals and silent drops are TensileLite's, recorded in its words
    assert all(v["status"] == "refused" for v in table["dtl"]["probe"].values())
    assert "not supported on ISA" in table["dtl"]["probe"]["1"]["reason"]
    assert table["subtile"]["probe"]["True"]["status"] == "dropped"
    assert table["dual"]["searched"] is False and table["mi"]["why_not"].startswith("one usable")
    spread = search.space.seeds()[::34]
    parents = [genome for genome, c in zip(spread, search._derive(spread)) if c.legal]
    rows = search.add(search.space.feature_seeds(parents, per_value=len(parents)))
    states = [search.kernels[row].state for row in rows]
    assert {runtime_fields(state)["StreamK"] for state in states} >= {3, 4, 5}
    assert any(state["WorkAssignment"] == "Hybrid" for state in states)
    assert any(state["DirectToVgprA"] for state in states)
    assert any(state["DirectToVgprB"] for state in states)
    assert any(state["SourceSwap"] for state in states)
    assert any(state["LocalSplitU"] == 2 for state in states)
    # Stream-K 3, 4 and 5 of one tile are one class for the model, and one of them stands for it
    blind = search.blind()
    assert blind["classes_differing_in"].get("sk", 0) >= 1
    assert blind["classes"] < blind["kernels"]
    model = [search._model_key(row) for row in range(len(search.kernels))]
    for row in range(len(search.kernels)):
        # the first-derived member of the row's own model class is searched
        assert search.representative(row) == model.index(model[row]) <= row
        chosen = search.kernels[search.preferred(row)].genome_compact
        assert search.space.departures(chosen) <= search.space.departures(
            search.kernels[row].genome_compact
        )


@needs_scorer
@REFERENCES
def test_no_pinned_model_input_has_a_value_the_model_ranks_higher(genes, references):
    search, _ = _opened("gfx1201", "f16->f16/f32", references=references)
    roles = genes.classify()
    sources = {source for found in genes.MODEL_DERIVED.values() for source in found}
    names = {name for name in set(genes.MODEL_PINNED) | sources if roles[name]["role"] == "pinned"}
    report = search.audit_pins(names=names)
    assert set(report) <= names and len(report) >= 20
    # only a pin whose registry lists no other value has nothing to audit
    listed = {name for name in names if len(genes.registry(name, "gfx1201") or ()) >= 2}
    assert set(report) == listed and {"SpaceFillingAlgo", "SFCWGM"} <= names - listed
    verdicts = {v["verdict"] for entry in report.values() for v in entry.values()}
    assert verdicts <= {"refused", "same kernel", "blind", "never better", "better somewhere"}
    better = {name: e for name, e in report.items() for v in e.values() if "gain" in v}
    assert not better, f"the model ranks another value above a pin: make it a gene: {better}"
    # the facts some pins rest on, in TensileLite's words
    assert "PrefetchGlobalRead" in report["BufferLoad"]["False"]["reason"]
    assert report["TDMInst"]["1"]["verdict"] == "refused"


@needs_scorer
@REFERENCES
def test_the_vector_roofline_prefers_only_the_pins_that_say_so(genes, references):
    search, _ = _opened("gfx1201", "f32->f32/f32", references=references)
    names = set(genes.ROOFLINE_ONLY) | {"ScheduleIterAlg", "StoreVectorWidth", "BufferLoad"}
    report = search.audit_pins(names=names | {"ClusterDim", "WavefrontSize", "PrefetchLocalRead"})
    better = {name for name, entry in report.items() for v in entry.values() if "gain" in v}
    assert better <= set(genes.ROOFLINE_ONLY), better
    # the generator refuses the matrix-instruction schedules on a vector kernel (the pin's reason)
    assert "MatrixInstruction" in report["ScheduleIterAlg"]["3"]["reason"]
    split = genes.classify()["GlobalSplitU"]
    assert split["value"] == -1 and "automatic split" in split["reason"]


@needs_scorer
@REFERENCES
def test_gfx1201_fp32_vector_kernels_take_dual_issue_and_prefer_it(references):
    import numpy as np

    search, record = _opened("gfx1201", "f32->f32/f32", references=references)
    assert search.mode == "mac"
    table = record["parameters"]
    assert table["dual"]["domain"] == [False, True] and table["dual"]["starting_values"] is True
    assert table["sk"]["domain"] == [0, 3, 4, 5]
    base = dict(search.space.seeds()[0], tt0=4, tt1=4, wg0=16, wg1=16, du=16, grvw=4, vw=4)
    assert base["dual"] is True
    rows = search.add([base, dict(base, dual=False), dict(base, tt0=3, tt1=3, vw=1, grvw=1)])
    on, off, odd = (search.kernels[row] for row in rows)
    assert on.state["UseDualFMAC"] is True and off.state["UseDualFMAC"] is False
    assert odd.state["UseDualFMAC"] is False  # the generator's own rule for an odd tile
    # No model input differs, so the pair is one class. The first-derived kernel is searched and
    # the dual-issue one is what a library holds, also when it was derived second.
    assert search.representative(rows[1]) == rows[0] == search.preferred(rows[1])
    assert search.blind()["classes_differing_in"] == {"dual": 1}
    late = dict(base, tt0=8, tt1=8)
    off_first, on_second = search.add([dict(late, dual=False), late])
    assert search.representative(on_second) == off_first
    assert search.preferred(off_first) == on_second
    # a kernel the search only derived without dual-issue gets its dual-issue variant on demand
    (alone,) = search.add([dict(base, tt0=8, tt1=4, dual=False)])
    twin = search.preferred(alone)
    assert twin != alone and search.kernels[twin].state["UseDualFMAC"] is True
    # the model cannot tell either pair apart on unseen sizes either
    for member, row in ((on_second, off_first), (twin, alone)):
        pair = search._utility([search.kernels[member], search.kernels[row]], search.unseen[:40])
        assert len(pair) == 3 and all(np.array_equal(part[0], part[1]) for part in pair)
    # the choice rests on the training sizes, so no other sample can change the library
    assert "shapes" not in inspect.signature(search.preferred).parameters
    search.unseen, search.final_test = search.final_test[:7], search.unseen[:9]
    assert search.preferred(alone) == twin and search.settle([alone], [alone]) == ([twin], [twin])
    # usage counts what TensileLite derived apart from what was requested
    usage = search.space.usage([search.kernels[k] for k in (rows[2], twin)])["dual"]
    assert usage == {"requested": {"True": 2}, "derived": {"False": 1, "True": 1}}


@needs_scorer
@REFERENCES
def test_a_dual_issue_pin_is_never_dropped(references):
    # a pin to off is set on every request of the ordinary starting grid and leaves the search alone
    search, record = _opened(
        "gfx1201", "f32->f32/f32", pins={"UseDualFMAC": 0}, references=references
    )
    dual = record["parameters"]["dual"]
    assert dual["pinned"] == 0 and dual["searched"] is True and dual["domain"] == [False, True]
    # the seeds ask for dual-issue, as without the pin; every request of the grid has it off
    seeds = search.space.seeds()
    assert all(genome["dual"] is True for genome in seeds)
    requests = search.params(seeds, None)
    assert len(requests) == len(seeds) > 6
    assert all(params["UseDualFMAC"] is False for params in requests)
    assert search.add(search.space.seeds()[:6]) and not any(
        kernel.state["UseDualFMAC"] for kernel in search.kernels
    )
    assert not search.refusals.get("the generator dropped the pinned UseDualFMAC")
    on, record = _opened("gfx1201", "f32->f32/f32", pins={"UseDualFMAC": 1}, references=references)
    assert record["parameters"]["dual"]["pinned"] == 1 and record["parameters"]["dual"]["searched"]
    base = dict(on.space.seeds()[0], wg0=16, wg1=16, du=16)
    rows = on.add([dict(base, tt0=4, tt1=4, grvw=4, vw=4), dict(base, tt0=3, tt1=3, grvw=1, vw=1)])
    assert len(rows) == 1 and on.kernels[rows[0]].state["UseDualFMAC"] is True
    assert on.refusals["the generator dropped the pinned UseDualFMAC"] == 1


@needs_scorer
def test_builds_with_and_without_dual_issue_hold_the_same_kernels(monkeypatch, genes):
    from kintsugi.advisor.zeroshot import synth

    small = {"mi": genes.SEED_OCTAVES["mi"], "mac": {"tt": (4, 8), "du": (16, 16)}}
    monkeypatch.setattr(genes, "SEED_OCTAVES", small)
    monkeypatch.setattr(genes, "FEATURE_SEEDS", 4)

    def run(pins):
        search = synth.Synthesis(
            "gfx1201", "f32->f32/f32", "NN", seed=7, progress=lambda _m: None, pins=pins
        )
        search.choose_mode()
        search.make_sizes()
        search.open_space(references=4)
        search.add(search.space.seeds())
        search.add(search.space.feature_seeds([c.genome_compact for c in search.kernels]))
        archive, _ = search.map_elites(3, 16)
        shortlist = search.shortlist(archive)
        rows = search.choose(shortlist)["rows"]
        strip = lambda genome: {k: v for k, v in genome.items() if k != "dual"}  # noqa: E731
        picked = [strip(search.kernels[row].genome_compact) for row in rows]
        return picked, {search.kernels[row].state["UseDualFMAC"] for row in rows}, search

    with_it, flags_on, on = run(None)
    without, flags_off, off = run({"UseDualFMAC": 0})
    assert with_it == without and len(with_it) >= 1
    assert True in flags_on and flags_off == {False}
    assert not any(kernel.state["UseDualFMAC"] for kernel in off.kernels)
    # the unpinned search also holds the dual-issue-off copies, which the model cannot rank
    assert len(on.kernels) > len(off.kernels) and on.blind()["classes_differing_in"]["dual"] > 0


def _has_profile(arch):
    from kintsugi.advisor.zeroshot import scoring

    return scoring.probe_native(arch=arch)["available"]


@needs_scorer
@REFERENCES
def test_gfx950_fp16_takes_several_shapes_direct_to_lds_and_wide_wave_tiles(references):
    if not _has_profile("gfx950"):
        pytest.skip("the scorer has no gfx950 profile")
    search, record = _opened("gfx950", "f16->f16/f32", references=references)
    table = record["parameters"]
    assert len(table["mi"]["domain"]) >= 2 and table["mi"]["searched"]
    assert table["dtl"]["domain"] == [0, 1, 2, 3]
    wide = dict(search.space.seeds()[0], wt0=1, wt1=12, wg0=1, wg1=1, du=32)
    assert 12 in search.space.moves(search.space.genes["wt1"], dict(wide, wt1=11))
    other = table["mi"]["domain"][1]
    rows = search.add([wide, dict(wide, wt1=2, mi=other), dict(wide, wt1=2, dtl=1)])
    states = [search.kernels[row].state for row in rows]
    assert len(rows) == 3
    assert states[0]["MIWaveTile"] == [1, 12]
    assert states[1]["MatrixInstruction"] == other
    # the generator may settle a request for both operands on one of them
    assert states[2]["DirectToLds"] in (1, 2, 3)
    assert states[2]["DirectToLdsA"] or states[2]["DirectToLdsB"]
    shaped = search.space.feature_seeds([wide | {"wt1": 2}], per_value=1)
    assert {tuple(g["mi"]) for g in shaped if "mi" in g} == {
        tuple(s) for s in table["mi"]["domain"][1:]
    }


@needs_scorer
@REFERENCES
def test_a_search_is_the_same_for_the_same_seed(monkeypatch, genes, references):
    from kintsugi.advisor.zeroshot import synth

    # a small seed lattice keeps two searches short
    small = {"mi": {"wt": (1, 2), "du": (32, 32)}, "mac": genes.SEED_OCTAVES["mac"]}
    monkeypatch.setattr(genes, "SEED_OCTAVES", small)
    monkeypatch.setattr(genes, "FEATURE_SEEDS", 4)

    def run(seed):
        search = synth.Synthesis(
            "gfx1201", "f16->f16/f32", "NN", seed=seed, progress=lambda _m: None
        )
        search.choose_mode()
        search.make_sizes()
        record = _space(search, references)
        search.add(search.space.seeds())
        search.add(search.space.feature_seeds([c.genome_compact for c in search.kernels]))
        archive, _ = search.map_elites(3, 16)
        shortlist = search.shortlist(archive)
        kernels = [(c.genome_compact, c.digest) for c in search.kernels]
        return record, kernels, shortlist, search.choose(shortlist)["rows"], search.blind()

    first, again = run(11), run(11)
    assert first == again
    record, kernels, shortlist, rows, blind = first
    assert set(rows) <= set(shortlist) and blind["classes"] < blind["kernels"] == len(kernels)
    assert {genome.get("sk") for genome, _ in kernels} >= {0, 3, 4, 5}


def test_every_registry_value_is_reachable_by_moves(genes):
    # from the seeds, the moves reach every listed value, so no part of a domain is cut off
    for mode in genes.MODES:
        space = genes.Space(mode, shapes=[[16, 16, 16, 1], [32, 32, 8, 1]])
        seeds = space.seeds()
        for key, item in space.genes.items():
            if item.select in ("positive", "waves"):
                continue  # open domains are checked below
            if key == "wg":
                wanted = set(space.grids)
            else:
                wanted = set(space.domains[key])
            reached = {space.get(genome, item) for genome in seeds}
            todo = list(reached)
            while todo:
                genome = dict(seeds[0])
                space.put(genome, item, todo.pop())
                for value in space.moves(item, genome):
                    if value not in reached:
                        reached.add(value)
                        todo.append(value)
            assert reached >= wanted, (mode, key, sorted(wanted - reached, key=str)[:8])
    space = genes.Space("mi", wavefront=32)
    genome = dict(space.seeds()[0], wt0=7, wg0=3, wg1=5)
    assert {6, 8} <= set(space.moves(space.genes["wt0"], genome))
    assert {(2, 5), (4, 5), (3, 4), (3, 6)} <= set(space.moves(space.genes["wg"], genome))


def test_a_value_taken_only_on_another_shape_beside_a_feature_is_kept_and_seeded(genes):
    space = genes.Space("mi", shapes=[[16, 16, 16, 1], [16, 16, 32, 1]])
    references = space.seeds()[:4]

    def derive(genomes):
        out = []
        for genome in genomes:
            shape = tuple(genome.get("mi") or (16, 16, 16, 1))
            if genome.get("subtile") and not genome.get("sk"):
                out.append(_certificate(False, reasons=["needs persistence"]))
                continue
            state = {
                "UseSubtileImpl": bool(genome.get("subtile")),
                "MatrixInstruction": list(shape),
                "TileProcessingStrategy": "StreamK" if genome.get("sk") else "None",
                "WorkAssignment": "StaticGrid",
                "LocalSplitU": 1,
            }
            out.append(_certificate(True, state, genome=genome))
        return out

    def assembles(certificate):  # the 16-deep instruction's subtile kernel does not assemble
        state = certificate.state
        bad = state["UseSubtileImpl"] and state["MatrixInstruction"][2] == 16
        return "invalid operand for instruction" if bad else None

    census = space.probe(references, derive, assembles)
    entry = census["subtile"]["True"]
    assert entry["status"] == "legal" and entry["beside"] == {"mi": [16, 16, 32, 1], "sk": 3}
    assert entry["alone"] == "needs persistence" and ("subtile", True) in space.fragile
    seeded = [g for g in space.feature_seeds(references, per_value=2) if g.get("subtile")]
    assert seeded and all(g["mi"] == [16, 16, 32, 1] and g["sk"] == 3 for g in seeded)
    parents = references[::2]
    assert all(g["du"] == 2 * p["du"] for g, p in zip(seeded, parents))  # same loop count
    good, bad = derive([seeded[0], dict(seeded[0], mi=[16, 16, 16, 1])])
    assert space.unassembled(good, assembles) is None
    assert space.unassembled(bad, assembles) == "assembler: invalid operand for instruction"


def test_a_tie_between_refusal_reasons_does_not_depend_on_the_hash_seed(genes):
    import subprocess
    import sys

    code = (
        "from types import SimpleNamespace as N\n"
        "from kintsugi.advisor.zeroshot import genes\n"
        "space = genes.Space('mac')\n"
        "def derive(genomes):\n"
        "    return [N(legal=not g.get('swap'), state={'SourceSwap': False}, digest=str(i),\n"
        "              reasons=['reason B' if i % 2 else 'reason A']) for i, g in enumerate(genomes)]\n"
        "space.genes = {'swap': space.genes['swap']}\n"
        "print(space.probe(space.seeds()[:4], derive)['swap']['True']['reason'])\n"
    )
    seen = set()
    for seed in ("0", "4", "11"):
        env = dict(__import__("os").environ, PYTHONHASHSEED=seed)
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        assert done.returncode == 0, done.stderr[-400:]
        seen.add(done.stdout.strip().splitlines()[-1])
    assert seen == {"reason A"}
