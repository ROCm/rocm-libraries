# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""tools/check_emission_order.py: the scanner, and the C++ tree held to it.

Source-tree only (it reads cpp/ and tools/); excluded from the installed tree.
The pre-commit hooks rocke-emission-order and rocke-emission-order-tests run
the tree check and this file, on the same changes: some tests here name
functions in cpp/, so a C++ change can break them.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

PLATFORM = Path(__file__).resolve().parents[2]


def _load():
    path = PLATFORM / "tools" / "check_emission_order.py"
    spec = importlib.util.spec_from_file_location("check_emission_order", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # @dataclass resolves its module here
    spec.loader.exec_module(module)
    return module


ceo = _load()


def _callees(src: str, emitters=frozenset()) -> list[str]:
    return [site.callee for site in ceo.find_sites(src, frozenset(emitters))]


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        (
            "x = rocke_b_add(b, rocke_b_mul(b, p, q), rocke_b_sub(b, r, s));",
            ["rocke_b_add"],
        ),
        # A constant takes an SSA number like any other op.
        (
            "x = rocke_b_add(b, rocke_b_mul(b, p, q), rocke_b_const_i32(b, 1));",
            ["rocke_b_add"],
        ),
        (
            "x = rocke_b_mul(b, rocke_b_const_i32(b, 2), rocke_b_const_i32(b, 3));",
            ["rocke_b_mul"],
        ),
        # One emitting argument has nothing to reorder against.
        ("x = rocke_b_add(b, p, rocke_b_mul(b, q, rocke_b_const_i32(b, 4)));", []),
        ("x = rocke_b_add(b, p, q);", []),
        # Type and info helpers emit nothing.
        ("x = rocke_b_zext(b, rocke_b_io_ir_type(b, d), rocke_b_get_param(b, n));", []),
        # Any callee counts, not just builder ops.
        ("helper(ctx, rocke_b_mul(b, p, q), rocke_b_const_i32(b, 1));", ["helper"]),
        # A helper that returns a type and emits nothing does not emit.
        (
            (
                "T* rocke_vector_type(rocke_ir_builder_t* b, int t, int n) { return 0; }\n"
                "x = rocke_b_bitcast(b, rocke_b_mul(b, p, q), rocke_vector_type(b, t, 4));"
            ),
            [],
        ),
        # Nested sites are each reported.
        (
            (
                "x = rocke_b_add(b, rocke_b_mul(b, rocke_b_const_i32(b, 1), "
                "rocke_b_const_i32(b, 2)), rocke_b_const_i32(b, 3));"
            ),
            ["rocke_b_add", "rocke_b_mul"],
        ),
        # A lambda body runs when the callee calls it, not with the arguments.
        ("e.if_(rocke_b_cmp_lt(b, x, y), [&]() { rocke_b_store(b, p, v); });", []),
        ("e.if_(rocke_b_cmp_lt(b, x, y), [&] { rocke_b_store(b, p, v); });", []),
        (
            (
                "e.if_(rocke_b_cmp_lt(b, x, y), [&]() mutable -> void { "
                "rocke_b_store(b, p, v); });"
            ),
            [],
        ),
        # A braced list is evaluated with its argument, so it counts.
        (
            "f(rocke_b_mul(b, p, q), Pair{rocke_b_const_i32(b, 1), y});",
            ["f"],
        ),
        # A lambda the argument calls on the spot runs with the arguments.
        (
            (
                "x = rocke_b_add(b, [&] { return rocke_b_neg(b, p); }(), "
                "rocke_b_const_i32(b, 1));"
            ),
            ["rocke_b_add"],
        ),
        (
            (
                "x = rocke_b_add(b, [&](V a) { return rocke_b_neg(b, a); }(p), "
                "rocke_b_const_i32(b, 1));"
            ),
            ["rocke_b_add"],
        ),
        # A lambda bound to a name emits when its body does.
        (
            (
                "auto neg = [&](V a) { return rocke_b_neg(b, a); };\n"
                "x = rocke_b_add(b, neg(p), rocke_b_const_i32(b, 1));"
            ),
            ["rocke_b_add"],
        ),
        (
            (
                "T* rocke_vector_type(rocke_ir_builder_t* b, int t, int n) { return 0; }\n"
                "auto ty = [&](int n) { return rocke_vector_type(b, t, n); };\n"
                "x = rocke_b_bitcast(b, rocke_b_mul(b, p, q), ty(4));"
            ),
            [],
        ),
    ],
)
def test_find_sites(src, expected):
    assert _callees(src) == expected


def test_a_call_through_a_sequenced_macro_is_not_a_site():
    # DENSE_OP passes its operands through std::tuple{...}, whose elements are
    # evaluated left to right, so two emitting operands are ordered. The plain
    # call of the same shape is still a site.
    src = "v = {}(add, rocke_b_mul(b, p, q), rocke_b_const_i32(b, 1));"
    assert _callees(src.format("DENSE_OP")) == []
    assert _callees(src.format("OP")) == []
    assert _callees(
        "v = rocke_b_add(b, rocke_b_mul(b, p, q), rocke_b_const_i32(b, 1));"
    ) == ["rocke_b_add"]


def _define_sites(name: str) -> list[tuple[Path, str]]:
    """Every `#define <name>` in the scanned trees, with its replacement text."""
    pattern = re.compile(rf"^[ \t]*#[ \t]*define[ \t]+{re.escape(name)}\b[^\n]*", re.M)
    found = []
    for root in ceo.DEFAULT_ROOTS:
        for path in sorted(root.rglob("*")):
            if path.suffix not in ceo.SUFFIXES:
                continue
            for line in pattern.findall(
                path.read_text(encoding="utf-8", errors="replace")
            ):
                found.append((path, line))
    return found


@pytest.mark.parametrize("name", sorted(ceo.SEQUENCED_CALLS))
def test_each_sequenced_call_is_bound_to_a_sequencing_macro(name):
    """The exemption is by NAME, so the name must mean what the comment says.

    ``_sites`` skips every call through a ``SEQUENCED_CALLS`` name in all four
    scanned trees. Nothing in the scanner checks that the name is bound to a
    macro that actually sequences its operands, so an unrelated macro of the
    same name (``OP`` is a common one) would silently bury real sites. This
    pins each name to exactly one definition that reaches ``std::tuple{``,
    directly or through another exempt name.
    """
    defines = _define_sites(name)
    assert len(defines) == 1, (
        f"{name} is exempt in SEQUENCED_CALLS, so it must have exactly one "
        f"definition in the scanned trees; found {len(defines)}: "
        f"{[str(p) for p, _ in defines]}"
    )
    _, text = defines[0]
    if "std::tuple{" not in text:
        # An alias is fine, but only of another name that is itself exempt.
        aliased = {w for w in re.findall(r"\b\w+\b", text.split(None, 2)[-1])}
        assert aliased & (ceo.SEQUENCED_CALLS - {name}), (
            f"{name} neither expands through std::tuple{{...}} nor aliases "
            f"another SEQUENCED_CALLS name: {text.strip()}"
        )


def test_the_sequenced_call_exemption_is_load_bearing(monkeypatch):
    """Emptying SEQUENCED_CALLS must change the verdict on the real tree.

    The tree being clean as shipped is asserted elsewhere. What this adds is
    the other direction: if the exemption suppresses nothing, the set has gone
    stale, and a stale exemption is one nobody notices has stopped matching
    the macro it was written for.
    """
    monkeypatch.setattr(ceo, "SEQUENCED_CALLS", frozenset())
    assert ceo.problems(
        ceo.scan(ceo.DEFAULT_ROOTS)
    ), "SEQUENCED_CALLS exempts nothing; drop it or fix it"


def _tree_definitions() -> dict[str, set[str]]:
    """{name: names called} across every scanned file, merged."""
    merged: dict[str, set[str]] = {}
    for root in ceo.DEFAULT_ROOTS:
        for path in sorted(root.rglob("*")):
            if path.suffix not in ceo.SUFFIXES:
                continue
            text = ceo.strip_source(path.read_text(encoding="utf-8", errors="replace"))
            for name, calls in ceo._definitions(text).items():
                merged.setdefault(name, set()).update(calls)
    return merged


@pytest.fixture(scope="module")
def tree_definitions():
    return _tree_definitions()


@pytest.mark.parametrize("name", sorted(ceo.NON_OP))
def test_each_non_op_name_is_defined_and_calls_no_op(name, tree_definitions):
    """The exemption is by NAME, so the name must still mean what it claims.

    ``_calls_an_op`` treats every ``rocke_b_`` name as emitting except these.
    Nothing checks that the exempt name still exists, or that its body is still
    free of emitting calls, so a helper that grows one would keep its exemption
    and take every caller out of the scan with it. A name nobody defines any
    more is the other failure: dead weight that reads like a live decision.
    """
    assert name in tree_definitions, (
        f"{name} is exempt in NON_OP but nothing in the scanned trees defines "
        "it; drop the entry"
    )
    callees = tree_definitions[name]
    emitting = sorted(
        n for n in callees if n == ceo._CALLBACK or n.startswith("rocke_b_")
    )
    emitting = [n for n in emitting if n not in ceo.NON_OP]
    assert not emitting, (
        f"{name} is exempt in NON_OP as a type or info helper, but its body "
        f"calls {emitting}, so it emits; remove the exemption"
    )


def test_the_non_op_exemption_is_load_bearing(monkeypatch):
    """Emptying NON_OP must change the verdict on the real tree.

    The same argument as the SEQUENCED_CALLS vacuity test: an exemption that
    suppresses nothing has gone stale, and nobody notices a stale one.
    """
    monkeypatch.setattr(ceo, "NON_OP", frozenset())
    assert ceo.problems(
        ceo.scan(ceo.DEFAULT_ROOTS)
    ), "NON_OP exempts nothing; drop it or fix it"


@pytest.mark.parametrize(
    "src,why",
    [
        ("if(x) { f(b, g(b)); }", "control flow is not a definition"),
        ("while(x) { f(b, g(b)); }", "control flow is not a definition"),
        ("auto f = [&](int i) { return i; };", "a lambda has no definition name"),
    ],
)
def test_header_refuses_what_is_not_a_function_definition(src, why):
    """``_header`` decides what owns a body, and a wrong answer is silent.

    Mistaking an ``if`` block for a function definition would register an
    emitting function under the name before it, which then exempts or
    implicates every call to that name across the trees.
    """
    text = ceo.strip_source(src)
    brace = text.find("{")
    head = ceo._header(text, brace)
    assert head is None or head[0] is None, f"{why}: got {head!r} for {src!r}"


def test_a_lambda_body_is_not_found_past_a_statement_end():
    """``_lambda_body`` must not walk over a ``;`` to find an unrelated brace.

    ``auto f = [&]();`` is a declaration, and the next ``{`` belongs to
    whatever follows it. Treating that block as f's body would judge f by code
    it does not run.
    """
    text = ceo.strip_source("auto f = [&](int i); struct S { void g() { } };")
    capture = text.find("[")
    assert ceo._lambda_body(text, capture) is None


def test_a_wrapper_passed_in_emits():
    # Not given the builder or a build context, so nothing says it emits until
    # the tree's derivation does.
    src = "x = rocke_b_mul(b, fh_lane_rg(c), rocke_b_const_i32(b, 4));"
    assert _callees(src) == []
    assert _callees(src, {"fh_lane_rg"}) == ["rocke_b_mul"]


# A callback is a callee the scan cannot see into, so a call to it is assumed to
# emit: a parameter of the enclosing function or lambda, whatever it is declared
# as, and a name nothing defines that is handed the builder or a build context.
_ADD = "x = rocke_b_add(b, {call}, rocke_b_const_i32(b, 1));"


@pytest.mark.parametrize(
    "src",
    [
        # A function pointer.
        (
            "void f(rocke_ir_builder_t* b, "
            "rocke_value_t* (*addr_fn)(rocke_ir_builder_t*, int)) {\n"
            + _ADD.format(call="addr_fn(b, 1)")
            + "\n}"
        ),
        # A std::function, whose template arguments hold commas.
        (
            "void f(rocke_ir_builder_t* b, const "
            "std::function<rocke_value_t*(rocke_ir_builder_t*, int)>& addr_fn) {\n"
            + _ADD.format(call="addr_fn(b, 1)")
            + "\n}"
        ),
        # A template callable.
        (
            "template <class F> void f(rocke_ir_builder_t* b, F&& addr_fn) {\n"
            + _ADD.format(call="addr_fn(b, 1)")
            + "\n}"
        ),
        # A lambda's parameter.
        "auto g = [&](auto&& addr_fn) {\n" + _ADD.format(call="addr_fn(b, 1)") + "\n};",
        # Called without the builder: a parameter emits whatever it is given.
        "void f(rocke_ir_builder_t* b, F&& addr_fn) {\n"
        + _ADD.format(call="addr_fn(1)")
        + "\n}",
        # A named lambda that calls a parameter of the function around it.
        (
            "void f(rocke_ir_builder_t* b, F&& addr_fn) {\n"
            "auto g = [&](int i) { return addr_fn(b, i); };\n"
            "x = rocke_b_add(b, g(1), rocke_b_const_i32(b, 1));\n}"
        ),
    ],
)
def test_a_call_through_a_parameter_emits(src):
    assert _callees(src) == ["rocke_b_add"]


def test_a_parameter_of_another_function_does_not_leak():
    src = (
        "void g(F&& op) { op(1); }\n"
        "void h(rocke_ir_builder_t* b) {\n" + _ADD.format(call="op(1)") + "\n}"
    )
    assert _callees(src) == []


def test_a_parameter_shadows_a_function_of_the_same_name():
    src = (
        "int op(int v) { return v; }\n"
        "void f(rocke_ir_builder_t* b, F&& op) {\n"
        + _ADD.format(call="op(b, 1)")
        + "\n}"
    )
    assert _callees(src) == ["rocke_b_add"]


@pytest.mark.parametrize(
    "call",
    [
        "cfg.k_row_base_fn(b, i)",
        "cfg->extra_score_transform(ctx, s)",
        "spec->hook(ctx->b, s)",
        "spec.hook(e.b, s)",
        "hook(b)",
    ],
)
def test_an_undefined_callee_given_the_builder_emits(call):
    assert _callees(_ADD.format(call=call)) == ["rocke_b_add"]


@pytest.mark.parametrize(
    "call",
    [
        # Not handed the builder or a build context.
        "hook(s, b)",
        "hook(i)",
        # A macro, a cast, the error boundary and a std:: function.
        "LD_ROW(b, i)",
        "static_cast<int>(b)",
        "guard_builder(b, fn)",
        "memset(ctx, 0, 8)",
        "std::move(b)",
    ],
)
def test_other_calls_the_scan_cannot_see_into_do_not_emit(call):
    assert _callees(_ADD.format(call=call)) == []


def test_a_defined_function_is_not_assumed_to_emit():
    src = "int make(rocke_ir_builder_t* b, int n) { return n; }\n" + _ADD.format(
        call="make(b, 1)"
    )
    assert _callees(src) == []


def test_a_named_lambda_is_judged_by_its_body():
    src = "auto f = [&](int n) { return n; };\n" + _ADD.format(call="f(b, 1)")
    assert _callees(src) == []


def test_a_by_value_b_is_not_the_builder():
    number = "void f(rocke_ir_builder_t* ir, long long b) {\n{add}\n}"
    builder = "void f(rocke_ir_builder_t* b) {\n{add}\n}"
    add = "x = rocke_b_add(ir, to_text(b), rocke_b_const_i32(ir, 1));"
    assert _callees(number.replace("{add}", add)) == []
    assert _callees(builder.replace("{add}", add.replace("ir", "b"))) == ["rocke_b_add"]


def test_a_function_that_passes_its_callback_the_builder_emits():
    src = "V apply(rocke_ir_builder_t* b, F&& op) { return op(b, 1); }"
    assert "apply" in ceo.emitting_functions([ceo.strip_source(src)])
    assert _callees(src + "\n" + _ADD.format(call="apply(b, f)")) == ["rocke_b_add"]


def test_an_error_boundary_that_just_runs_its_callback_does_not_emit():
    src = (
        "template <class Fn> int boundary(int* err, Fn&& fn) { fn(); return 0; }\n"
        "int caps(int* err) { return boundary(err, [&] { check(); }); }"
    )
    emitting = ceo.emitting_functions([ceo.strip_source(src)])
    assert "boundary" not in emitting and "caps" not in emitting


# A call may spell out template arguments, which can nest.
@pytest.mark.parametrize(
    "call",
    [
        "lane<4>(x)",
        "lane < 4 > (x)",
        "lane<2 * N>(x)",
        "lane<std::array<int, 2>, 4>(x)",
    ],
)
def test_a_call_with_template_arguments_is_a_call(call):
    assert _callees(_ADD.format(call=call), {"lane"}) == ["rocke_b_add"]


def test_a_template_function_defined_in_the_source_emits():
    src = (
        "template <int N> V lane(rocke_ir_builder_t* b) { return rocke_b_const_i32(b, N); }\n"
        + _ADD.format(call="lane<4>(b)")
    )
    assert "lane" in ceo.emitting_functions([ceo.strip_source(src)])
    assert _callees(src) == ["rocke_b_add"]


@pytest.mark.parametrize(
    "arg",
    [
        "i < n && j > (k)",
        "(i < n) ? (j) : k",
        "i < n; j > (k)",
    ],
)
def test_a_comparison_is_not_a_call_with_template_arguments(arg):
    src = "y = rocke_b_add(b, " + arg + ", rocke_b_const_i32(b, 1));"
    assert _callees(src, {"i", "j", "n", "k"}) == []


# Pinned so a change to what the scan can see is deliberate: a call through a
# pointer expression is not matched, because no name stands before the "(".
def test_a_call_through_a_pointer_expression_is_a_documented_blind_spot():
    src = (
        "void f(rocke_ir_builder_t* b, F* addr_fn) {\n"
        + _ADD.format(call="(*addr_fn)(b, 1)")
        + "\n}"
    )
    assert _callees(src) == []


def test_emitting_functions_are_derived_transitively():
    src = (
        "static V lane(Ctx* c) { if(!c->v) { c->v = rocke_b_div(c->b, c->t, k); } "
        "return c->v; }\n"
        "static V lane2(Ctx* c) { return lane(c); }\n"
        "static V lane3(Ctx* c) { return lane2(c); }\n"
        "static const T* vec_t(B* b, int n) { return rocke_vector(rocke_i32(), n); }\n"
        "static V info(B* b) { return rocke_b_get_param(b, 0); }\n"
    )
    text = ceo.strip_source(src)
    assert ceo.emitting_functions([text]) == {"lane", "lane2", "lane3"}


def test_named_lambdas_are_derived_transitively():
    src = (
        "void f(B* b, V p) {\n"
        "    auto neg = [&](V a) { return rocke_b_neg(b, a); };\n"
        "    auto twice = [&](V a) { return neg(a); };\n"
        "    auto thrice = [&](V a) mutable -> V { return twice(a); };\n"
        "    V x = pick(thrice(p), rocke_b_const_i32(b, 1));\n"
        "}\n"
    )
    assert set(ceo.named_lambdas(ceo.strip_source(src))) == {"neg", "twice", "thrice"}
    assert _callees(src) == ["pick"]


def test_named_lambdas_count_only_in_their_own_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ceo, "KNOWN_SITES", {})
    (tmp_path / "a.cpp").write_text(
        "void f(B* b) { auto lane = [&] { return rocke_b_mul(b, p, q); }; }\n"
    )
    (tmp_path / "b.cpp").write_text(
        "x = rocke_b_add(b, lane(), rocke_b_mul(b, p, q));\n"
    )
    assert ceo.scan([tmp_path]) == {}
    (tmp_path / "a.cpp").write_text(
        "void f(B* b) { auto lane = [&] { return rocke_b_mul(b, p, q); };\n"
        "x = rocke_b_add(b, lane(), rocke_b_mul(b, p, q)); }\n"
    )
    found = ceo.scan([tmp_path])
    assert [[s.callee for s in sites] for sites in found.values()] == [["rocke_b_add"]]


def test_member_functions_are_derived():
    src = (
        "struct Em {\n"
        "    rocke_ir_builder_t* b;\n"
        "    V ci(int64_t v) const { return rocke_b_const_i32(b, v); }\n"
        "    V mul(V x, V y) const\n    {\n        return rocke_b_mul(b, x, y);\n    }\n"
        "};\n"
        "V f(Em e, V x, V y) { return e.add(e.mul(x, y), e.ci(1)); }\n"
    )
    assert _callees(src) == ["add"]


def test_control_flow_and_lambdas_are_not_definitions():
    src = (
        "void f(B* b) {\n"
        "    if(x) { rocke_b_store(b, p, v); }\n"
        "    for(int i = 0; i < 4; ++i) { rocke_b_store(b, p, v); }\n"
        "    auto g = [&](V a) { return rocke_b_neg(b, a); };\n"
        "}\n"
    )
    assert ceo.emitting_functions([ceo.strip_source(src)]) == {"f"}


def test_comments_strings_and_preprocessor_lines_are_ignored():
    src = (
        "/* rocke_b_add(b, rocke_b_mul(b, p, q), rocke_b_const_i32(b, 1)) */\n"
        "// rocke_b_add(b, rocke_b_mul(b, p, q), rocke_b_const_i32(b, 1))\n"
        "#define X rocke_b_add(b, rocke_b_mul(b, p, q), rocke_b_const_i32(b, 1))\n"
        'log("rocke_b_add(b, rocke_b_mul(b, p, q), rocke_b_const_i32(b, 1))");\n'
        "x = rocke_b_select(b, c, rocke_b_mul(b, p, q), y);\n"
    )
    assert _callees(src) == []


def test_reports_the_line_of_the_call():
    src = "int a;\n\nx = rocke_b_add(b,\n    rocke_b_mul(b, p, q),\n    rocke_b_const_i32(b, 1));\n"
    assert ceo.find_sites(src) == [ceo.Site(3, "rocke_b_add")]


@pytest.fixture(scope="module")
def tree_emitters():
    texts = [
        ceo.strip_source(p.read_text(encoding="utf-8", errors="replace"))
        for root in ceo.DEFAULT_ROOTS
        for p in root.rglob("*")
        if p.is_file() and p.suffix in ceo.SUFFIXES
    ]
    return ceo.emitting_functions(texts)


def test_tree_derivation_finds_the_lane_and_member_wrappers(tree_emitters):
    for name in (
        "fh_lane_rg",
        "lane_rg_of",
        "rocke__lane_half_base",
        "lm_lane_rg",
        "rocke_rdna_attention_scaled_ptr",
        "ci",
        "mul",
    ):
        assert name in tree_emitters, name
    assert "rocke_vector_type" not in tree_emitters


@pytest.mark.parametrize(
    "mutant",
    [
        "V m = e.add(e.mul(x, y), e.ci(1));",
        "V m = rocke_b_mul(b, fh_lane_rg(ctx), rocke_b_const_i32(b, 4));",
        "V m = rocke_b_add(b, rocke_rdna_attention_scaled_ptr(b, p, i, s, 2), lane_rg_of(ctx));",
    ],
)
def test_a_new_site_through_a_tree_function_is_reported(mutant, tree_emitters):
    assert len(ceo.find_sites(mutant, tree_emitters)) == 1


def test_cpp_tree_has_no_sites_outside_known_sites():
    assert ceo.problems(ceo.scan(ceo.DEFAULT_ROOTS)) == []


def test_a_new_site_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(ceo, "KNOWN_SITES", {})
    bad = tmp_path / "new.cpp"
    bad.write_text(
        "v = rocke_b_add(b, rocke_b_mul(b, p, q), rocke_b_const_i32(b, 1));\n"
    )
    found = ceo.scan([tmp_path])
    errors = ceo.problems(found)
    assert len(errors) == 1 and ": rocke_b_add(...) has two or more" in errors[0]
    monkeypatch.setattr(ceo, "DEFAULT_ROOTS", ())
    assert ceo.main(["--also", str(tmp_path)]) == 1


def test_a_fixed_known_site_must_leave_the_allowlist(monkeypatch):
    monkeypatch.setattr(
        ceo, "KNOWN_SITES", {("cpp/instances/gone.cpp", "rocke_b_add"): 1}
    )
    assert ceo.problems({}) == [
        (
            "cpp/instances/gone.cpp: KNOWN_SITES allows 1 rocke_b_add site(s) but 0 "
            "remain; lower or delete the entry"
        )
    ]


def test_known_sites_are_keyed_by_the_path_scan_reports():
    found = ceo.scan(ceo.DEFAULT_ROOTS)
    for rel, _ in ceo.KNOWN_SITES:
        assert rel in found, rel
        assert (ceo.PLATFORM / rel).is_file() or (ceo.ROCKE / rel).is_file(), rel


def test_the_library_trees_are_scanned_by_default():
    for tree in (("library", "cpp"), ("library", "tests", "parity")):
        root = ceo.ROCKE.joinpath(*tree)
        assert root.is_dir() and root in ceo.DEFAULT_ROOTS, root


def test_a_site_outside_platform_is_reported_relative_to_rocke(tmp_path, monkeypatch):
    monkeypatch.setattr(ceo, "KNOWN_SITES", {})
    monkeypatch.setattr(ceo, "ROCKE", tmp_path)
    lib = tmp_path / "library" / "cpp" / "instances"
    lib.mkdir(parents=True)
    (lib / "new.cpp").write_text(
        "v = rocke_b_add(b, rocke_b_mul(b, p, q), rocke_b_const_i32(b, 1));\n"
    )
    errors = ceo.problems(ceo.scan([tmp_path / "library" / "cpp"]))
    assert [e.split(":")[0] for e in errors] == ["library/cpp/instances/new.cpp"]


def test_a_local_lambda_shadows_a_like_named_function_in_another_file(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ceo, "KNOWN_SITES", {})
    (tmp_path / "global.cpp").write_text(
        "V param(E& e, int n) { return rocke_b_const_i32(e.b, n); }\n"
    )
    (tmp_path / "local.cpp").write_text(
        "void f(B* b, V head) {\n"
        "    auto param = [&](const char* n) { return rocke_b_get_param(b, n); };\n"
        '    x = scaled(b, param("p"), head, param("s"));\n'
        "}\n"
    )
    assert ceo.scan([tmp_path]) == {}
    (tmp_path / "local.cpp").write_text(
        'void f(B* b, V head) { x = scaled(b, param("p"), head, param("s")); }\n'
    )
    found = ceo.scan([tmp_path])
    assert [[s.callee for s in sites] for sites in found.values()] == [["scaled"]]


def test_a_local_lambda_that_emits_still_counts():
    src = (
        "void f(B* b) {\n"
        "    auto param = [&](int n) { return rocke_b_const_i32(b, n); };\n"
        "    x = g(b, param(1), param(2));\n"
        "}\n"
    )
    assert _callees(src) == ["g"]


def test_a_function_defined_in_the_file_shadows_a_like_named_one_elsewhere(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ceo, "KNOWN_SITES", {})
    (tmp_path / "global.cpp").write_text(
        "V lane(E& e) { return rocke_b_const_i32(e.b, 1); }\n"
    )
    (tmp_path / "local.cpp").write_text(
        "int lane(int n) { return n; }\n"
        "void f(B* b) { x = scaled(b, lane(1), lane(2)); }\n"
    )
    assert ceo.scan([tmp_path]) == {}
    (tmp_path / "local.cpp").write_text(
        "void f(B* b) { x = scaled(b, lane(1), lane(2)); }\n"
    )
    found = ceo.scan([tmp_path])
    assert [[s.callee for s in sites] for sites in found.values()] == [["scaled"]]


def test_a_function_defined_in_the_file_that_emits_still_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(ceo, "KNOWN_SITES", {})
    (tmp_path / "global.cpp").write_text("int lane(int n) { return n; }\n")
    (tmp_path / "local.cpp").write_text(
        "V lane(B* b) { return rocke_b_const_i32(b, 1); }\n"
        "void f(B* b) { x = scaled(b, lane(b), lane(b)); }\n"
    )
    found = ceo.scan([tmp_path])
    assert [[s.callee for s in sites] for sites in found.values()] == [["scaled"]]


def test_host_lookups_do_not_inherit_an_emitter_through_a_shared_name(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ceo, "KNOWN_SITES", {})
    (tmp_path / "conv.hpp").write_text(
        "V eq(B* b, V x, V y) { return rocke_b_cmp_eq(b, x, y); }\n"
    )
    (tmp_path / "sched.cpp").write_text(
        "bool eq(const char* a, const char* b) { return a == b; }\n"
        "struct G { int at(const char* k) const { return eq(k, name) ? 1 : 0; } };\n"
    )
    (tmp_path / "driver.cpp").write_text(
        "int ival(const M& f, const char* k) { return atoi(f.at(k).c_str()); }\n"
        "void run(const M& m, const M& f) {\n"
        '    g(m.at("a"), m.at("b"));\n'
        '    h(ival(f, "x"), ival(f, "y"));\n'
        "}\n"
    )
    assert ceo.scan([tmp_path]) == {}


def test_a_forwarder_to_a_like_named_function_elsewhere_emits(tmp_path, monkeypatch):
    monkeypatch.setattr(ceo, "KNOWN_SITES", {})
    (tmp_path / "common.cpp").write_text(
        "V oob_sel(B* b, V ok, V off) { return rocke_b_select(b, ok, off); }\n"
    )
    (tmp_path / "fwd.cpp").write_text(
        "V oob_sel(E& e, V ok, V off) { return rocke_wino::oob_sel(e.b, ok, off); }\n"
        "void f(E& e) { x = pick(oob_sel(e, p, q), oob_sel(e, r, s)); }\n"
    )
    found = ceo.scan([tmp_path])
    assert [[s.callee for s in sites] for sites in found.values()] == [["pick"]]
    (tmp_path / "common.cpp").write_text(
        "V oob_sel(B* b, V ok, V off) { return ok; }\n"
    )
    assert ceo.scan([tmp_path]) == {}
