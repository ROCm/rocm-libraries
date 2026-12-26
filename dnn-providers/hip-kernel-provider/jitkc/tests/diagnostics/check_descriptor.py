#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Descriptor loader checks for the "tensor", "let" and "op" sections and unknown keys. CPU only.

Every validation rule has one mutation of a valid base descriptor that breaks exactly that rule and must be
rejected with its diagnostic; then the base's lets, tensors and op binding are evaluated through the C API
(jitkcKernelResolveJson, jitkcKernelBindJson, jitkcKernelCheckArgs, jitkcCheck) and one compile checks that
an artifact carries its lets (launch dims from the artifact, and from its metadata alone).

  python3 tests/diagnostics/check_descriptor.py <build-dir>
"""
import copy
import ctypes
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(B, "tools"))
from jitkc_run import capi  # noqa: E402

KERNEL = """kernel: lets
language: jkl
code:
  local i = jitkc.global_id(0)
  jitkc.if_(i:lt(n), function()
    c[i] = a[i] + b[i]
  end)
"""

BASE = {
    "schema": "jitkc.descriptor/v0",
    "name": "lets",
    "params": [
        {
            "name": "a",
            "type": "ptr<${dtype},global>",
            "readonly": True,
            "tensor": {"dims": ["n"]},
        },
        {
            "name": "b",
            "type": "ptr<${dtype},global>",
            "readonly": True,
            "tensor": {"dims": ["n"], "strides": ["1"]},
        },
        {
            "name": "c",
            "type": "ptr<${dtype},global>",
            "writeonly": True,
            "tensor": {"dims": ["blocks", "block"], "strides": ["block", "1"]},
        },
        {"name": "n", "type": "i32", "facts": ["n >= 1"]},
        {"name": "alpha", "type": "f32"},
        {"name": "lay", "type": "struct", "fields": [{"name": "lay_n", "type": "i32"}]},
    ],
    "knobs": [
        {"name": "dtype", "type": "enum", "values": ["f16", "f32"], "default": "f32"},
        {"name": "block", "type": "int", "values": [32, 64, 256], "default": 256},
    ],
    "let": {
        "blocks": "ceil_div(n, block)",
        "chain": "blocks * 2",
        "threads": "block",
        "wave_ok": "block % target.wave_size == 0",
    },
    "constraints": ["wave_ok"],
    "applicability": ["chain >= 4"],
    "launch": {"workgroup": ["threads"], "grid": ["blocks"]},
    "op": {
        "name": "add",
        "bind": {
            "n": "len",
            "alpha": "scale",
            "lay_n": "len",
            "block": "lanes",
            "c": "out",
        },
        "require": ["len >= 1"],
    },
}


def mutate(path, value):
    """BASE with the value at `path` (a list of keys and indices) replaced; value None deletes it."""
    d = copy.deepcopy(BASE)
    node = d
    for k in path[:-1]:
        node = node[k]
    if value is None:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return d


# (what, descriptor, diagnostic substring): one rule each.
MUTATIONS = [
    # unknown keys
    (
        "unknown top-level key",
        mutate(["aplicability"], ["n > 0"]),
        "unknown key 'aplicability' in the descriptor",
    ),
    (
        "unknown param key",
        mutate(["params", 3, "tensors"], {}),
        "unknown key 'tensors' in param 'n'",
    ),
    (
        "unknown field key",
        mutate(["params", 5, "fields", 0, "align"], 4),
        "unknown key 'align' in a field of 'lay'",
    ),
    (
        "unknown knob key",
        mutate(["knobs", 1, "defualt"], 64),
        "unknown key 'defualt' in knob 'block'",
    ),
    (
        "unknown launch key",
        mutate(["launch", "grids"], ["1"]),
        "unknown key 'grids' in launch",
    ),
    (
        "unknown fusion key",
        mutate(["fusion"], {"epilogue": []}),
        "unknown key 'epilogue' in fusion",
    ),
    (
        "unknown hook key",
        mutate(
            ["fusion"],
            {"epilogues": [{"name": "c", "param": "c", "coords": ["i"], "coord": "i"}]},
        ),
        "unknown key 'coord' in fusion.epilogues",
    ),
    (
        "unknown hipdnn key",
        mutate(["hipdnn"], {"engine": "test:x", "behaviour_notes": []}),
        "unknown key 'behaviour_notes' in hipdnn",
    ),
    (
        "unknown hipdnn.symbols key",
        mutate(["hipdnn"], {"symbols": {"graph_match": "a", "graphmatch": "b"}}),
        "unknown key 'graphmatch' in hipdnn.symbols",
    ),
    (
        "hipdnn.revision without a minor",
        mutate(["hipdnn"], {"engine": "test:x", "revision": "1"}),
        "hipdnn.revision must be a string",
    ),
    (
        "hipdnn.revision as a number",
        mutate(["hipdnn"], {"engine": "test:x", "revision": 1.1}),
        "hipdnn.revision must be a string",
    ),
    (
        "hipdnn.revision with a non-digit part",
        mutate(["hipdnn"], {"engine": "test:x", "revision": "1.x"}),
        "hipdnn.revision must be a string",
    ),
    (
        "hipdnn not an object",
        mutate(["hipdnn"], ["jitkc:x"]),
        "hipdnn must be an object",
    ),
    # tensor
    (
        "tensor on a scalar param",
        mutate(["params", 3, "tensor"], {"dims": ["n"]}),
        "is not a pointer",
    ),
    (
        "tensor on a struct param",
        mutate(["params", 5, "tensor"], {"dims": ["n"]}),
        "is not a pointer",
    ),
    (
        "tensor without dims",
        mutate(["params", 0, "tensor"], {"strides": ["1"]}),
        "needs dims",
    ),
    (
        "tensor dims empty",
        mutate(["params", 0, "tensor"], {"dims": []}),
        "dims must be a non-empty list",
    ),
    (
        "tensor dims vs strides count",
        mutate(["params", 1, "tensor", "strides"], ["1", "n"]),
        "has 1 dims but 2 strides",
    ),
    (
        "tensor unknown name",
        mutate(["params", 0, "tensor", "dims"], ["m"]),
        "reads unknown name 'm'",
    ),
    (
        "tensor unknown target fact",
        mutate(["params", 0, "tensor", "dims"], ["target.lanes"]),
        "reads unknown name 'target.lanes'",
    ),
    (
        "tensor bad expression",
        mutate(["params", 0, "tensor", "dims"], ["n +"]),
        "param 'a' tensor.dims",
    ),
    (
        "tensor unknown key",
        mutate(["params", 0, "tensor", "shape"], ["n"]),
        "unknown key 'shape' in param 'a' tensor",
    ),
    (
        "tensor not an object",
        mutate(["params", 0, "tensor"], ["n"]),
        "must be an object",
    ),
    # let
    ("let not an object", mutate(["let"], ["blocks"]), "let must be an object"),
    (
        "let name not an identifier",
        mutate(["let", "two words"], "1"),
        "is not an identifier",
    ),
    (
        "let shadows a param",
        mutate(["let", "n"], "1"),
        "let 'n' is also a param or knob",
    ),
    (
        "let shadows a knob",
        mutate(["let", "block"], "1"),
        "let 'block' is also a param or knob",
    ),
    (
        "let unknown name",
        mutate(["let", "chain"], "blocks * m"),
        "let 'chain' reads unknown name 'm'",
    ),
    ("let cycle", mutate(["let", "blocks"], "chain + 1"), "depends on itself"),
    ("let bad expression", mutate(["let", "chain"], "blocks *"), "let 'chain'"),
    (
        "constraint through a param-reading let",
        mutate(["constraints"], ["chain > 0"]),
        "constraint 'chain > 0' uses param 'n'",
    ),
    (
        "workgroup through a param-reading let",
        mutate(["launch", "workgroup"], ["blocks"]),
        "launch.workgroup uses param 'n'",
    ),
    # op
    ("op not an object", mutate(["op"], "add"), "op must be an object"),
    ("op without a name", mutate(["op", "name"], None), "op needs a name"),
    ("op unknown key", mutate(["op", "binds"], {}), "unknown key 'binds' in op"),
    (
        "op bind of an unknown name",
        mutate(["op", "bind", "len"], "len"),
        "'len', which is not a param, struct field or knob",
    ),
    (
        "op bind of a let",
        mutate(["op", "bind", "blocks"], "len"),
        "'blocks', which is not a param",
    ),
    (
        "op bind of a struct param",
        mutate(["op", "bind", "lay"], "len"),
        "bind its fields",
    ),
    (
        "op bind not an object",
        mutate(["op", "bind"], ["n"]),
        "op.bind must be an object",
    ),
    ("op bind bad expression", mutate(["op", "bind", "n"], "len *"), "op.bind 'n'"),
    ("op require bad expression", mutate(["op", "require"], ["len >="]), "op.require"),
]

FAILS = []


def check(cond, what, detail=""):
    print("%s %s%s" % ("PASS" if cond else "FAIL", what, "" if cond else "  " + detail))
    if not cond:
        FAILS.append(what)


def load(api, desc):
    return api.load_text(json.dumps(desc), KERNEL)


def expect_error(what, fn, needle):
    try:
        fn()
    except capi.JitkcError as e:
        check(
            needle in e.message, what, "diagnostic: %r (want %r)" % (e.message, needle)
        )
        return
    check(False, what, "accepted")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    api = capi.Api(os.path.abspath(sys.argv[1]))

    k = load(api, BASE)
    check(True, "base descriptor loads")
    # Every key kb/language/descriptor.md documents for the hipdnn section loads (auxiliaries included).
    load(
        api,
        mutate(
            ["hipdnn"],
            {
                "engine": "test:x",
                "sdk_version": "1.2.0",
                "revision": "1.1",
                "metadata_knobs": ["block"],
                "catalog": [],
                "behavior_notes": [],
                "numerical_notes": [],
                "auxiliaries": [],
                "doc": "every documented key",
                "symbols": {
                    "graph_match": "a",
                    "kernel_match": "b",
                    "score": "c",
                    "dispatch": "d",
                },
            },
        ),
    )
    check(True, "every documented hipdnn key loads")
    for what, desc, needle in MUTATIONS:
        expect_error("rejects: " + what, lambda: load(api, desc), needle)

    # schema
    s = k.schema
    check(
        [p.get("tensor") for p in s["params"][:3]]
        == [
            {"dims": ["n"]},
            {"dims": ["n"], "strides": ["1"]},
            {"dims": ["blocks", "block"], "strides": ["block", "1"]},
        ],
        "schema: tensor per pointer param",
        json.dumps(s["params"][:3]),
    )
    check(
        [l["name"] for l in s["let"]].index("blocks")
        < [l["name"] for l in s["let"]].index("chain"),
        "schema: lets ordered by dependency",
        json.dumps(s["let"]),
    )
    check(
        s.get("op", {}).get("name") == "add"
        and s["op"]["bind"]["n"] == "len"
        and s["op"]["require"] == ["len >= 1"],
        "schema: op binding",
        json.dumps(s.get("op")),
    )

    # resolve: lets and tensors, null where a param is missing
    kn = k.knobs({"block": 64})
    r = k.resolve(kn, "gfx1151", {"n": 1000})
    check(
        r["let"] == {"blocks": 16, "chain": 32, "threads": 64, "wave_ok": True},
        "resolve: lets",
        json.dumps(r["let"]),
    )
    check(
        r["tensors"]
        == {
            "a": {"dims": [1000], "strides": [1]},
            "b": {"dims": [1000], "strides": [1]},
            "c": {"dims": [16, 64], "strides": [64, 1]},
        },
        "resolve: tensors (packed strides where none are given)",
        json.dumps(r["tensors"]),
    )
    r = k.resolve(kn, "gfx1151", {})
    check(
        r["let"]["blocks"] is None
        and r["let"]["threads"] == 64
        and r["tensors"]["c"]["dims"] == [None, 64],
        "resolve: a let or dim over a missing param is null",
        json.dumps(r),
    )

    # pow2(n) = 2^n for 0 <= n <= 62 (host-side magic numbers: 2^l with l = ceil(log2 d))
    d2 = copy.deepcopy(BASE)
    d2["let"] = dict(
        d2["let"],
        p10="pow2(10)",
        ceil_l="n == 1 ? 0 : log2(n - 1) + 1",
        p_l="pow2(ceil_l)",
        p62="pow2(62)",
    )
    k2 = api.load_text(json.dumps(d2), KERNEL)
    r2 = k2.resolve(k2.knobs({"block": 64}), "gfx1151", {"n": 1000})
    check(
        r2["let"]["p10"] == 1024
        and r2["let"]["ceil_l"] == 10
        and r2["let"]["p_l"] == 1024
        and r2["let"]["p62"] == 2**62,
        "pow2: 2^n for 0 <= n <= 62",
        json.dumps(r2["let"]),
    )

    # udiv_shift / udiv_magic32 / udiv_magic64: the biased magic numbers std.index.divisor_from /
    # divisor64_from take, against the definition m = floor(2^N (2^l - d) / d) + 1, l = ceil(log2 d)
    def magic(d, bits):
        l = (d - 1).bit_length()
        m = ((1 << bits) * ((1 << l) - d)) // d + 1
        biased = (m - (1 << (bits - 1))) % (1 << bits)
        return l, biased - (1 << bits) if biased >= (1 << (bits - 1)) else biased

    for d in (1, 2, 3, 7, 641, 65537, 2**31 - 1, 2**31, 2**32 - 1):
        dm = copy.deepcopy(BASE)
        lets = {"l": "udiv_shift(n)", "m64": "udiv_magic64(n)"}
        if d < 2**31:
            lets["m32"] = "udiv_magic32(n)"
        dm["let"] = dict(dm["let"], **lets)
        km = api.load_text(json.dumps(dm), KERNEL)
        r = km.resolve(km.knobs({"block": 64}), "gfx1151", {"n": d})["let"]
        l, m64 = magic(d, 64)
        ok = r["l"] == l and r["m64"] == m64
        if d < 2**31:
            ok = ok and r["m32"] == magic(d, 32)[1]
        check(
            ok,
            "udiv_* of %d: l %s, m64 %s, m32 %s" % (d, r["l"], r["m64"], r.get("m32")),
            "",
        )
    dm = copy.deepcopy(BASE)
    dm["let"] = dict(dm["let"], m32="udiv_magic32(n)")
    km = api.load_text(json.dumps(dm), KERNEL)
    expect_error(
        "udiv_magic32 past 2^31",
        lambda: km.resolve(km.knobs({"block": 64}), "gfx1151", {"n": 2**31}),
        "udiv_magic32 of 2147483648",
    )
    d3 = copy.deepcopy(d2)
    d3["let"]["p63"] = "n > 0 ? pow2(63) : 0"
    k3 = api.load_text(json.dumps(d3), KERNEL)
    expect_error(
        "pow2 past 62",
        lambda: k3.resolve(k3.knobs({"block": 64}), "gfx1151", {"n": 1000}),
        "pow2 of 63 (0 <= n <= 62)",
    )

    # lets in constraints and applicability
    expect_error(
        "constraint through a let fails for the target",
        lambda: k.check(k.knobs({"block": 32}), "gfx942"),
        "constraint violated: wave_ok",
    )
    # target.name is the processor, without target-id features (as jitkcTargetFactsJson reports it)
    kt = load(api, mutate(["let", "is942"], 'target.name == "gfx942"'))
    for tgt in ("gfx942", "gfx942:sramecc+:xnack-", "gfx942:xnack+"):
        r = kt.resolve(kt.knobs({"block": 64}), tgt, {"n": 1000})
        check(
            r["let"]["is942"] is True,
            "target.name drops features: " + tgt,
            json.dumps(r["let"]),
        )
    r = kt.resolve(kt.knobs({"block": 64}), "gfx90a:sramecc+:xnack-", {"n": 1000})
    check(
        r["let"]["is942"] is False,
        "target.name of another processor",
        json.dumps(r["let"]),
    )
    k.check_args(kn, "gfx1151", {"n": 1000})
    check(True, "applicability through a let holds")
    expect_error(
        "applicability through a let fails",
        lambda: k.check_args(kn, "gfx1151", {"n": 64}),
        "applicability does not hold: chain >= 4",
    )
    # a launch past one dispatch: at most 2^32 - 1 work items (workgroups x threads) an axis
    kd = load(api, mutate(["launch", "grid"], ["blocks * 4096"]))
    kdn = kd.knobs({"block": 256})
    kd.check_args(kdn, "gfx1151", {"n": 4095 * 256})
    check(True, "launch: 4095 x 4096 workgroups of 256 threads fit one dispatch")
    expect_error(
        "launch: 2^32 work items are refused",
        lambda: kd.check_args(kdn, "gfx1151", {"n": 4096 * 256}),
        "pass one dispatch's 2^32 - 1 work items",
    )
    # an integer arg that is not a param but names a let or a knob would replace it everywhere
    expect_error(
        "check args: an arg naming a let is refused",
        lambda: k.check_args(kn, "gfx1151", {"n": 1000, "blocks": 1}),
        "arg 'blocks' is not a param of the kernel",
    )
    expect_error(
        "check args: an arg naming a knob is refused",
        lambda: k.check_args(kn, "gfx1151", {"n": 1000, "block": 32}),
        "arg 'block' is not a param of the kernel",
    )
    expect_error(
        "resolve: an arg naming a let is refused",
        lambda: k.resolve(kn, "gfx1151", {"n": 1000, "chain": 2}),
        "arg 'chain' is not a param of the kernel",
    )

    # op binding
    v = k.bind_op({"len": 1000, "scale": 0.5, "lanes": 64, "out": 0}, None, "gfx1151")
    check(
        v
        == {
            "n": 1000,
            "alpha": 0.5,
            "lay_n": 1000,
            "block": 64,
            "a": "a",
            "b": "b",
            "c": "out",
        },
        "bind: values, float by bare name, implicit pointer roles",
        json.dumps(v),
    )
    v = k.bind_op({"scale": 0.5}, None, "gfx1151")
    check(
        v["n"] is None and v["block"] is None,
        "bind: an entry over a missing role is null",
        json.dumps(v),
    )
    expect_error(
        "bind: a false require",
        lambda: k.bind_op({"len": 0, "scale": 1.0}, None, "gfx1151"),
        "lets computes add only when: len >= 1",
    )
    k2 = load(api, mutate(["op", "bind", "n"], "len * scale"))
    expect_error(
        "bind: a float role inside an expression",
        lambda: k2.bind_op({"len": 4, "scale": 0.5}, None, "gfx1151"),
        "reads role 'scale', which is not an integer",
    )
    k5 = load(api, mutate(["op", "bind", "c"], 'len > 4 ? "out" : "a"'))
    v = k5.bind_op({"len": 8, "scale": 1.0}, None, "gfx1151")
    w = k5.bind_op({"len": 2, "scale": 1.0}, None, "gfx1151")
    check(
        v["c"] == "out" and w["c"] == "a",
        "bind: a pointer through an expression giving a role name",
        json.dumps([v, w]),
    )
    k6 = load(api, mutate(["op", "bind", "c"], "len + 1"))
    expect_error(
        "bind: a pointer expression that gives no role name",
        lambda: k6.bind_op({"len": 8, "scale": 1.0}, None, "gfx1151"),
        "it must give a tensor role's name",
    )
    k3 = load(api, mutate(["op"], None))
    expect_error(
        "bind: a descriptor without op",
        lambda: k3.bind_op({}, None, "gfx1151"),
        "names no operation",
    )
    k4 = load(api, mutate(["op", "bind", "n"], 'dtype == "f32" ? len : 2 * len'))
    try:
        v = k4.bind_op({"len": 4, "scale": 1.0, "lanes": 64}, None, "gfx1151")
        check(
            v["n"] is None,
            "bind: an entry reading an unset knob is null without knobs",
            json.dumps(v),
        )
    except capi.JitkcError as e:
        check(
            False,
            "bind: an entry reading an unset knob is null without knobs",
            e.message,
        )

    # an artifact carries its lets: launch dims from the artifact and from its metadata alone
    art = k.compile(kn, "gfx1151")
    check(
        art.meta.get("let")
        and {l["name"]: l["expr"] for l in art.meta["let"]}["blocks"]
        == "ceil_div(n, block)",
        "artifact metadata: let",
        json.dumps(art.meta.get("let")),
    )
    scalars = {"n": 1000, "alpha": 1.0, "lay_n": 0}
    ptrs = {"a": 1 << 20, "b": 2 << 20, "c": 3 << 20}
    _, grid, block, _ = art.bind(ptrs, scalars)
    check(
        grid == (16, 1, 1) and block == (64, 1, 1),
        "launch dims through lets",
        "%s %s" % (grid, block),
    )
    co = art.code_object()
    h, d = ctypes.c_void_p(), ctypes.c_void_p()
    buf = ctypes.create_string_buffer(co, len(co))
    api._ok(
        api.lib.jitkcArtifactLoad(
            buf,
            len(co),
            json.dumps(art.meta).encode(),
            ctypes.byref(h),
            ctypes.byref(d),
        ),
        d,
        "artifact_load",
    )
    loaded = capi.Artifact(api, h)
    _, grid, _, _ = loaded.bind(ptrs, scalars)
    check(
        grid == (16, 1, 1), "launch dims through lets of a loaded artifact", str(grid)
    )
    expect_error(
        "applicability through lets of a loaded artifact",
        lambda: loaded.bind(ptrs, dict(scalars, n=64)),
        "applicability does not hold: chain >= 4",
    )
    for what, a in (("an artifact", art), ("a loaded artifact", loaded)):
        expect_error(
            "bind: an arg naming a let of %s is refused" % what,
            lambda a=a: a.bind(ptrs, dict(scalars, blocks=1)),
            "arg 'blocks' is not a param of the kernel",
        )
        expect_error(
            "bind: an arg naming a knob of %s is refused" % what,
            lambda a=a: a.bind(ptrs, dict(scalars, block=32)),
            "arg 'block' is not a param of the kernel",
        )

    print("%d failures" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
