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
        # An undefined helper (e.g. one returning a type) does not emit.
        (
            "x = rocke_b_bitcast(b, rocke_b_mul(b, p, q), rocke_vector_type(b, t, 4));",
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
                "auto ty = [&](int n) { return rocke_vector_type(b, t, n); };\n"
                "x = rocke_b_bitcast(b, rocke_b_mul(b, p, q), ty(4));"
            ),
            [],
        ),
    ],
)
def test_find_sites(src, expected):
    assert _callees(src) == expected


def test_a_wrapper_passed_in_emits():
    src = "x = rocke_b_mul(b, fh_lane_rg(ctx), rocke_b_const_i32(b, 4));"
    assert _callees(src) == []
    assert _callees(src, {"fh_lane_rg"}) == ["rocke_b_mul"]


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
        "rocke_g950a2d_lane_rg",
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
