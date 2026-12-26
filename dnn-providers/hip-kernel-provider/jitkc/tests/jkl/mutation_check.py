#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Mutation check of jkl's tests: each mutation below breaks one of the semantics that must match Lua exactly
(floor division, number text, the length of constructor tables, evaluation and store order, table.sort's
order, source lines, value names in errors, tail calls, error levels, ...). For each, the interpreter is rebuilt
from a mutated copy of src/jkl and the semantic cases (tests/jkl/cases against semantics.expected) and the unit
test run; every mutation must make one of them fail. A developer tool (it compiles the interpreter once per
mutation with one compiler job), not a CTest test.

  mutation_check.py [--cxx g++] [--only NAME] [-j N]
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# name, file, original text, mutated text (the original must occur exactly once)
MUTATIONS = [
    ("floor division truncates", "number.cpp", "        q -= 1;", "        q -= 0;"),
    (
        "float modulo keeps the dividend's sign",
        "number.cpp",
        "        m += b;",
        "        m += 0;",
    ),
    ("floats print with 17 digits", "number.cpp", '"%.14g", d);', '"%.17g", d);'),
    (
        "integral floats lose '.0'",
        "number.cpp",
        '        s += ".0";',
        '        s += "";',
    ),
    (
        "# of a constructor table ending in nil",
        "table.cpp",
        "            return static_cast<int64_t>(n - 1);",
        "            return static_cast<int64_t>(n);",
    ),
    (
        "right operand evaluated first",
        "interp.cpp",
        "        const Value a = eval(e->a, f);\n        const Value b = eval(e->b, f);\n        setLine(f, e->line);\n        return arith(",
        "        const Value b = eval(e->b, f);\n        const Value a = eval(e->a, f);\n        setLine(f, e->line);\n        return arith(",
    ),
    (
        "stores of a multiple assignment in order",
        "interp.cpp",
        "for(size_t i = n; i-- > 0;)",
        "for(size_t i = 0, j = n; j-- > 0; ++i)",
    ),
    (
        "table.sort pivot",
        "sort_lua_derived.cpp",
        "IdxT p = (lo + up) / 2;",
        "IdxT p = (lo + up + 1) / 2;",
    ),
    (
        "call line after the arguments",
        "parse.cpp",
        "        call->line = line;",
        "        call->line = _lx.lastLine();",
    ),
    (
        "concatenation chain at its first operator",
        "parse.cpp",
        "                    e->line = r->line;",
        "                    e->line = line;",
    ),
    (
        "comparison at the operator line",
        "parse.cpp",
        "                e = newExpr(EK::CMP);\n                e->line = _lx.lastLine();",
        "                e = newExpr(EK::CMP);\n                e->line = line;",
    ),
    (
        "index loads not needed at a ','",
        "parse.cpp",
        "        while(testNext(','))\n        {\n            discharge(es.back());",
        "        while(testNext(','))\n        {",
    ),
    (
        "globals named as fields",
        "interp.cpp",
        '            what = isEnvRef(e->a) ? "global" : "field";\n            name = std::string(e->b->sval.str()->view());',
        '            what = "field";\n            name = std::string(e->b->sval.str()->view());',
    ),
    (
        "tail calls keep the caller's frame",
        "interp.cpp",
        "        if(fl == Flow::TAIL)\n        {",
        "        if(false)\n        {",
    ),
    (
        "error() positions at level 2",
        "capi.cpp",
        "    jklL_where(l, 1);\n    jkl_pushvfstring(l, fmt, argp);",
        "    jklL_where(l, 2);\n    jkl_pushvfstring(l, fmt, argp);",
    ),
    (
        "integer for loops ignore the step in the count",
        "interp.cpp",
        "                count /= static_cast<uint64_t>(st);",
        "                count /= 1;",
    ),
    (
        "select('#') counts the selector",
        "lib_base.cpp",
        "        jkl_pushinteger(l, n - 1);",
        "        jkl_pushinteger(l, n);",
    ),
    ("method argument numbers count self", "capi.cpp", "        --arg;\n", "\n"),
    (
        "tracebacks skip after 9 levels",
        "interp.cpp",
        "    constexpr int LEVELS1 = 10;",
        "    constexpr int LEVELS1 = 9;",
    ),
    (
        "closures share one loop variable",
        "interp.cpp",
        "    if(v->captured)\n    {\n        Value c = Value::object(newCell(std::move(val)));\n        slot(f, v) = std::move(c);\n    }",
        "    if(v->captured && slot(f, v).tag() == Tag::CELL)\n    {\n        static_cast<Cell*>(slot(f, v).obj())->v = std::move(val);\n    }\n    else if(v->captured)\n    {\n        Value c = Value::object(newCell(std::move(val)));\n        slot(f, v) = std::move(c);\n    }",
    ),
    (
        "strings do not convert in arithmetic",
        "lib_string.cpp",
        '{.name = "__add", .func = arithAdd},',
        "",
    ),
    (
        "the memory budget ignores tables",
        "interp.cpp",
        "    void* mem = allocRaw(sizeof(Table));",
        "    void* mem = ::operator new(sizeof(Table));",
    ),
]


def build(src_dir, out_dir, cxx):
    objs = []
    for f in sorted(os.listdir(os.path.join(src_dir, "jkl"))):
        if f.endswith(".cpp"):
            o = os.path.join(out_dir, f[:-4] + ".o")
            subprocess.run(
                [
                    cxx,
                    "-std=c++20",
                    "-O1",
                    "-w",
                    "-c",
                    "-I",
                    src_dir,
                    os.path.join(src_dir, "jkl", f),
                    "-o",
                    o,
                ],
                check=True,
            )
            objs.append(o)
    mock = os.path.join(out_dir, "mock")
    unit = os.path.join(out_dir, "unit")
    subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-O1",
            "-w",
            "-I",
            src_dir,
            os.path.join(HERE, "mock_front.cpp"),
        ]
        + objs
        + ["-o", mock],
        check=True,
    )
    subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-O1",
            "-w",
            "-I",
            src_dir,
            os.path.join(HERE, "test_jkl.cpp"),
        ]
        + objs
        + ["-o", unit, "-lpthread"],
        check=True,
    )
    return mock, unit


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    ap.add_argument("--only")
    ap.add_argument("-j", type=int, default=2, help="parallel case runs")
    a = ap.parse_args()
    missed = []
    for name, fname, old, new in MUTATIONS:
        if a.only and a.only not in name:
            continue
        tmp = tempfile.mkdtemp(prefix="jkl-mut-")
        src = os.path.join(tmp, "src")
        shutil.copytree(os.path.join(ROOT, "src", "jkl"), os.path.join(src, "jkl"))
        p = os.path.join(src, "jkl", fname)
        text = open(p).read()
        if text.count(old) != 1:
            print(
                "%-45s BAD MUTATION (the text occurs %d times)"
                % (name, text.count(old))
            )
            missed.append(name)
            continue
        open(p, "w", newline="\n").write(text.replace(old, new))
        mock, unit = build(src, tmp, a.cxx)
        sem = subprocess.run(
            [
                sys.executable,
                os.path.join(HERE, "differential.py"),
                mock,
                "--expected",
                os.path.join(HERE, "cases", "semantics.expected"),
                "-j",
                str(a.j),
            ],
            capture_output=True,
            text=True,
        )
        un = subprocess.run([unit], capture_output=True, text=True, timeout=600)
        caught = []
        if sem.returncode != 0:
            caught.append("semantics: " + sem.stdout.split("\n")[0].split(": ", 1)[-1])
        if un.returncode != 0:
            caught.append(
                "unit: "
                + " ".join(l for l in un.stdout.split("\n") if l.startswith("FAIL "))[
                    :120
                ]
            )
        print(
            "%-45s %s"
            % (name, "caught (" + "; ".join(caught) + ")" if caught else "MISSED"),
            flush=True,
        )
        if not caught:
            missed.append(name)
        shutil.rmtree(tmp)
    print(
        "%d mutations missed%s"
        % (len(missed), (": " + ", ".join(missed)) if missed else "")
    )
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
