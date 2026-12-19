#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A3 fuzzer: jitkc must never abort, crash or hang; every failure is a status plus a diagnostic.

Mutates the descriptors and kernel files of the test kernels in tests/kernels (plus any --corpus kernel trees) and drives the
C API through ctypes in a *child process* (a worker that runs one case at a time), so a crash or
hang is observed by this harness instead of taking it down. Each case is classified:

  ok          JITKC_STATUS_SUCCESS
  diagnosed   non-OK status with a non-empty diagnostic
  nodiag      non-OK status with an empty diagnostic           (A3 finding)
  internal    JITKC_STATUS_INTERNAL_ERROR (an exception reached the C boundary; diagnosed, but unanticipated)
  crash       the worker died on a signal or exited (abort, SIGSEGV, LLVM report_fatal_error -> exit)
  hang        the case did not finish within --timeout seconds

Crashing and hanging inputs are written to --out (default <build-dir>/robust-fuzz) as JSON for replay:

  python3 tests/robust/fuzz.py <build-dir> [--seconds 600] [--cases 5000] [--seed 1] [--timeout 10]
  python3 tests/robust/fuzz.py <build-dir> --replay <build-dir>/robust-fuzz/crash-123.json
  python3 tests/robust/fuzz.py <build-dir> --regressions      # the fixed-crash corpus only

CPU-light by design: one worker at a time, run under nice, short per-case timeouts, and an address
space cap on the worker so runaway memory fails inside the process instead of swapping the machine.
"""
import argparse
import collections
import copy
import json
import os
import random
import re
import resource
import select
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))

WORKER_AS_LIMIT = (
    12 << 30
)  # bytes of address space for the worker (LLVM maps a lot of VA)

# --------------------------------------------------------------------------------------------- corpus


# Seeds the fuzzer leaves out: test kernels built to compile slowly (tests/kernels/unrolled makes long compiles for
# the worker's deadline tests), where any mutation that keeps them valid reads as a hang at --timeout.
SLOW_SEEDS = ("unrolled",)


def load_corpus(extra=()):
    """Every descriptor under tests/kernels (one directory per kernel) and under the --corpus trees, except
    SLOW_SEEDS."""
    seeds = []
    dirs = []
    for root in [os.path.join(ROOT, "tests", "kernels")] + list(extra):
        for d, _, files in os.walk(root):
            if any(f.endswith(".jitkcd.json") for f in files):
                dirs.append(d)
    for d in sorted(dirs):
        name = os.path.basename(d)
        if name in SLOW_SEEDS:
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".jitkcd.json"):
                desc = open(os.path.join(d, f)).read()
                dj = json.loads(desc)
                kern = open(
                    os.path.join(d, dj.get("kernel", dj["name"] + ".jitkc"))
                ).read()
                seeds.append({"name": name, "desc": desc, "kernel": kern})
    return seeds


def fusion_for(dj, rng):
    """A valid fusion request for the descriptor's hooks (or None when it declares none)."""
    hooks = dj.get("fusion", {}).get("prologues", []) + dj.get("fusion", {}).get(
        "epilogues", []
    )
    if not hooks:
        return None
    h = rng.choice(hooks)
    chain = [
        {
            "op": rng.choice(
                ["relu", "gelu", "silu", "tanh", "neg", "abs", "exp", "sigmoid"]
            )
        }
    ]
    params = []
    if rng.random() < 0.7 and h.get("coords"):
        params.append({"name": "fz_scale", "type": "ptr<f32,global>", "readonly": True})
        chain.insert(
            0,
            {
                "op": "mul",
                "rhs": {"param": "fz_scale", "index": [rng.choice(h["coords"])]},
            },
        )
    if rng.random() < 0.3:
        params.append({"name": "fz_bias", "type": "f32"})
        chain.append({"op": "add", "rhs": {"param": "fz_bias"}})
    if rng.random() < 0.3:
        chain.append({"op": "clamp", "lo": -1.0, "hi": 1.0})
    return {
        "schema": "jitkc.fusion/v0",
        "params": params,
        "hooks": {h["name"]: chain},
    }


# --------------------------------------------------------------------------------------------- mutators

INTERESTING_INTS = [
    0,
    -1,
    1,
    2,
    3,
    7,
    31,
    32,
    33,
    63,
    64,
    65,
    255,
    1023,
    1024,
    1025,
    4096,
    65536,
    65537,
    2**31 - 1,
    2**31,
    -(2**31),
    2**32,
    2**53,
    2**62,
    2**63 - 1,
    -(2**63),
]
INTERESTING_EXPRS = [
    "",
    "(",
    ")",
    "1 +",
    "?",
    "a ? b",
    "x ? 1 : 2",
    "1 / 0",
    "1 % 0",
    "ceil_div(1, 0)",
    "align_up(3, 0)",
    "log2(0)",
    "log2(-5)",
    "log2(9223372036854775807)",
    "log2(4611686018427387905)",
    "9223372036854775807 + 1",
    "9223372036854775807 * 2",
    "(-9223372036854775807 - 1) / -1",
    "(-9223372036854775807 - 1) % -1",
    "-(-9223372036854775807 - 1)",
    "99999999999999999999",
    "0x7fffffffffffffff",
    "0xffffffffffffffff",
    "1e9",
    "min()",
    "max(1)",
    "ceil_div(1)",
    "is_pow2(1, 2)",
    "unknown_fn(1)",
    "true + 1",
    '"a" < 1',
    '"a" == 1',
    "target.nope",
    'target.wave_size == "32"',
    "!1",
    "-true",
    '"unterminated',
    "1 ? 2 : 3",
    "(" * 5000 + "1" + ")" * 5000,
    "-" * 100000 + "1",
    "!" * 100000 + "true",
    "1" + " + 1" * 20000,
    "a" * 100000,
    "1 ?" * 3000 + " 1" + " : 1" * 3000,
]
TYPE_STRINGS = [
    "f32",
    "f16",
    "bf16",
    "f64",
    "i1",
    "i8",
    "i16",
    "i32",
    "i64",
    "bool",
    "void",
    "garbage",
    "",
    "vec<f32,0>",
    "vec<f32,-1>",
    "vec<f32,1>",
    "vec<f32,3>",
    "vec<f16,100000>",
    "vec<i32,4294967297>",
    "vec<f32,2147483648>",
    "vec<i1,7>",
    "vec<f32,4",
    "vec<,4>",
    "ptr<f32,global>",
    "ptr<f32,lds>",
    "ptr<i1,private>",
    "ptr<f32,buffer>",
    "ptr<f32,constant>",
    "ptr<void,global>",
    "ptr<f32,nowhere>",
    "ptr<vec<f32,4>,global>",
    "ptr<f32>",
    "${dtype}",
    "${nope}",
    "${",
    "ptr<${dtype},lds>",
]
TARGETS = [
    "gfx1151",
    "gfx1100",
    "gfx1030",
    "gfx90a",
    "gfx942",
    "gfx950",
    "gfx1201",
    "gfx1250",
    "gfx11-generic",
    "gfx12-generic",
    "",
    "gfx",
    "gfx9999",
    "GFX1151",
    "gfx1151:xnack+",
    "gfx1151:xnack-",
    "gfx90a:xnack+",
    "gfx942:sramecc+:xnack-",
    "gfx1151:garbage",
    "gfx90a:sramecc-:xnack+:extra",
    ":",
    "gfx1151:",
    "gfx1151 ",
    " gfx1151",
    "gfx1151é",
    "x" * 5000,
    "gfx1151;rm -rf /",
    "../../gfx1151",
]

LUA_SNIPPETS = [
    # runaway compile-time work and memory
    "while true do end",
    "local function rec(n) return rec(n + 1) + 1 end rec(0)",
    "local t = {} for i = 1, 1e9 do t[i] = {i} end",
    "local s = string.rep('x', 1 << 40)",
    "local s = 'x' for i = 1, 45 do s = s .. s end",
    "local s = string.rep('ab', 3e8)",
    "for i = 1, 1e8 do jitkc.const('i32', i) end",
    "local t = setmetatable({}, {__index = function(t, k) return t[k] end}) local _ = t.x",
    "string.find(string.rep('a', 40), string.rep('a*', 40) .. 'b')",
    "local s = string.format('%099999999d', 1)",
    "table.concat({}, ',', 1, 1e9)",
    "local t = {} for i = 1, 1e7 do t[#t + 1] = tostring(i) end",
    "local function deep(n) if n == 0 then return end jitkc.if_(jitkc.const('i1', 1), function() deep(n - 1) end) end deep(500)",
    "local function deepf(n) if n == 0 then return end jitkc.for_(0, 2, 1, function(i) deepf(n - 1) end) end deepf(300)",
    "error(setmetatable({}, {__tostring = function() error('x') end}))",
    "error(nil)",
    "error({})",
    "error(42)",
    "error(string.rep('E', 1e6))",
    # bad receivers for methods and metamethods
    "local v = jitkc.const('i32', 1) local f = v.type f(5)",
    "local v = jitkc.const('i32', 1) local f = v.load f(5, 1)",
    "local v = jitkc.const('i32', 1) local f = v.cast f({}, 'f32')",
    "local v = jitkc.const('i32', 1) local f = v.extract f(nil, 0)",
    "local v = jitkc.const('i32', 1) local f = v.store f('x', 1, 2)",
    "local v = jitkc.const('i32', 1) local mt = getmetatable(v) mt.__index(5, 1)",
    "local v = jitkc.const('i32', 1) local mt = getmetatable(v) mt.__newindex(5, 1, 2)",
    "local v = jitkc.const('i32', 1) local mt = getmetatable(v) mt.__tostring(5)",
    "local v = jitkc.const('i32', 1) local mt = getmetatable(v) mt.__add(nil, nil)",
    "local v = jitkc.const('i32', 1) local mt = getmetatable(v) mt.__idiv({}, {})",
    "local v = jitkc.const('i32', 1) local mt = getmetatable(v) mt.__unm('a')",
    "local v = jitkc.const('i32', 1) local _ = 3 // v",
    "local v = jitkc.const('f32', 1) local _ = 3 // v",
    "local v = jitkc.var('i32') local f = v.get f(5)",
    "local v = jitkc.const('i32', 1) local _ = v.nosuchmethod",
    "local v = jitkc.const('i32', 1) v.x = 3",
    "local v = jitkc.const('i32', 1) local _ = v[1]",
    "local v = jitkc.const('i32', 1) v[1] = 2",
    "local v = jitkc.const('i32', 1) local _ = v[{}]",
    "local v = jitkc.const('i32', 1) local _ = #v",
    "local v = jitkc.const('i32', 1) v()",
    "local v = jitkc.const('i32', 1) local _ = v .. 'x'",
    "local v = jitkc.const('i32', 1) local _ = v ^ 2",
    "setmetatable(jitkc.const('i32', 1), {})",
    # wrong arities / types to jitkc.*
    "jitkc.for_()",
    "jitkc.for_(0, 10)",
    "jitkc.for_(0, 10, 1)",
    "jitkc.for_(0, 10, 1, 5)",
    "jitkc.for_(0.5, 10, 1, function() end)",
    "jitkc.for_(jitkc.const('i64', 0), 10, 1, function() end)",
    "jitkc.for_(jitkc.const('f32', 0), 1, 1, function() end)",
    "jitkc.for_(0, 10, 0, function(i) end)",
    "jitkc.if_()",
    "jitkc.if_(1)",
    "jitkc.if_(1, 2)",
    "jitkc.if_(true, function() end, 5)",
    "jitkc.if_(jitkc.const('i32', 1), function() end)",
    "jitkc.if_(jitkc.splat(jitkc.const('i1', 1), 4), function() end)",
    "jitkc.vec()",
    "jitkc.vec(1, 2.5)",
    "jitkc.vec(jitkc.const('f32', 1), jitkc.const('i32', 1))",
    "jitkc.vec(table.unpack({}))",
    "jitkc.splat()",
    "jitkc.splat(1)",
    "jitkc.splat(jitkc.const('f32', 1), 0)",
    "jitkc.splat(jitkc.const('f32', 1), -1)",
    "jitkc.splat(jitkc.const('f32', 1), 100000000)",
    "jitkc.splat(jitkc.const('f32', 1), 4294967297)",
    "jitkc.splat(jitkc.splat(jitkc.const('f32', 1), 4), 4)",
    "jitkc.const()",
    "jitkc.const('f32')",
    "jitkc.const('i32', 1.5)",
    "jitkc.const('ptr<f32,global>', 0)",
    "jitkc.const('void', 0)",
    "jitkc.const('vec<i32,100000>', 1)",
    "jitkc.const('f16', 1e300)",
    "jitkc.const('i8', 1 << 62)",
    "jitkc.const('f32', 0/0)",
    "jitkc.const('bf16', -1e999)",
    "jitkc.const('vec<f32,0>', 1)",
    "jitkc.const('i1', 7)",
    "jitkc.cast(jitkc.const('f32', 1), 'vec<i32,4>')",
    "jitkc.cast(jitkc.const('f32', 1), 'ptr<f32,global>')",
    "jitkc.cast(jitkc.const('f32', 1), 'void')",
    "jitkc.cast(1, 'f32')",
    "jitkc.cast(jitkc.const('f32', 1))",
    "jitkc.cast(jitkc.const('i1', 1), 'f16')",
    "jitkc.cast(jitkc.const('f64', 1), 'i1')",
    "jitkc.bitcast(jitkc.const('f32', 1), 'ptr<f32,global>')",
    "jitkc.bitcast(jitkc.const('f32', 1), 'i64')",
    "jitkc.bitcast(jitkc.const('i1', 1), 'vec<i1,1>')",
    "jitkc.bitcast(jitkc.splat(jitkc.const('f16', 1), 2), 'f32')",
    "jitkc.lds()",
    "jitkc.lds('f32')",
    "jitkc.lds('f32', 0)",
    "jitkc.lds('f32', -5)",
    "jitkc.lds('f32', 1 << 40)",
    "jitkc.lds('f32', 1 << 62)",
    "jitkc.lds('vec<f32,4>', 16)",
    "jitkc.lds('ptr<f32,global>', 4)",
    "jitkc.lds('i1', 1e6)",
    "jitkc.lds('f32', 70000)",
    "jitkc.lds('f64', 1 << 29)",
    "jitkc.var()",
    "jitkc.var('void')",
    "jitkc.var('vec<f32,1000000>')",
    "jitkc.var('ptr<f32,global>')",
    "jitkc.var('i32', 'x')",
    "jitkc.var('f32', jitkc.const('i32', 1))",
    "jitkc.var('vec<f32,4>', 1)",
    "jitkc.thread_id(3)",
    "jitkc.thread_id(-1)",
    "jitkc.block_id(1 << 40)",
    "jitkc.block_size(7)",
    "jitkc.global_id(5)",
    "jitkc.global_id(-1)",
    "jitkc.barrier('x')",
    "jitkc.barrier(5)",
    "jitkc.ret(1, 2, 3)",
    "jitkc.sqrt(jitkc.const('i32', 4))",
    "jitkc.exp(1)",
    "jitkc.not_(jitkc.const('f32', 1))",
    "jitkc.abs(jitkc.const('i1', 1))",
    "jitkc.min(jitkc.const('f16', 1), jitkc.const('f32', 1))",
    "jitkc.fma(1, 2, 3)",
    "jitkc.fma(jitkc.const('i32', 1), 2, 3)",
    "jitkc.select(1, 2, 3)",
    "jitkc.select(jitkc.const('i1', 1), jitkc.const('f32', 1), jitkc.const('f16', 1))",
    "jitkc.select(jitkc.splat(jitkc.const('i1', 1), 4), jitkc.const('f32', 1), jitkc.const('f32', 2))",
    "jitkc.select(jitkc.const('i1', 1), jitkc.splat(jitkc.const('f32', 1), 4), jitkc.splat(jitkc.const('f32', 1), 4))",
    "jitkc.select(jitkc.const('i8', 1), jitkc.const('f32', 1), jitkc.const('f32', 2))",
    "jitkc.udiv(jitkc.const('f32', 1), 2)",
    "jitkc.ushr(jitkc.const('i32', 1), 40)",
    "jitkc.urem(1, 0)",
    "local _ = jitkc.const('i64', 1) // jitkc.const('i64', 0)",
    "local _ = jitkc.const('i32', -2147483648) // -1",
    "local _ = jitkc.const('i32', 1) << 64",
    "local _ = jitkc.const('i1', 1) + jitkc.const('i1', 1)",
    "local _ = jitkc.const('i1', 1) // jitkc.const('i1', 0)",
    "local _ = jitkc.const('f64', 1) % jitkc.const('f64', 0)",
    "local _ = jitkc.splat(jitkc.const('i1', 1), 4) // jitkc.splat(jitkc.const('i1', 1), 4)",
    "local p = jitkc.lds('f32', 16) local _ = p + 1",
    "local p = jitkc.lds('f32', 16) local _ = p:lt(p)",
    "local p = jitkc.lds('f32', 16) local _ = p:load(0, 'vec<f32,64>')",
    "local p = jitkc.lds('f32', 16) p:load(0, 'f32', 3)",
    "local p = jitkc.lds('f32', 16) p:load(0, 'f32', -1)",
    "local p = jitkc.lds('f32', 16) p:load(0, 'f32', 1 << 31)",
    "local p = jitkc.lds('f32', 16) p:store(0, 1, 6)",
    "local p = jitkc.lds('f32', 16) p:store(0, jitkc.splat(jitkc.const('f32', 1), 3), 1 << 30)",
    "local p = jitkc.lds('f32', 16) p:load(0, 'f16')",
    "local p = jitkc.lds('f32', 16) p:load(jitkc.const('f32', 0))",
    "local p = jitkc.lds('f32', 16) p:load(0, 'ptr<f32,global>')",
    "local p = jitkc.lds('f32', 16) p:load(0, 'void')",
    "local p = jitkc.lds('f32', 16) p[jitkc.const('i64', 1 << 40)] = 1",
    "local p = jitkc.lds('f32', 16) p[0] = jitkc.const('f64', 1)",
    "local p = jitkc.lds('f32', 16) p[0] = jitkc.splat(jitkc.const('f32', 1), 4)",
    "local p = jitkc.lds('f32', 16) p[0] = p",
    "local p = jitkc.lds('f32', 16) p:at(1):at(2):store(0, 1)",
    "local p = jitkc.lds('f32', 16) local _ = p:extract(0)",
    "local v = jitkc.splat(jitkc.const('f32', 1), 4) v:extract(4)",
    "local v = jitkc.splat(jitkc.const('f32', 1), 4) v:extract(-1)",
    "local v = jitkc.splat(jitkc.const('f32', 1), 4) v:insert(1 << 40, 1)",
    "local v = jitkc.splat(jitkc.const('f32', 1), 4) v:insert(0, jitkc.const('i32', 1))",
    "jitkc.atomic_add(jitkc.lds('f16', 4), jitkc.const('f16', 1))",
    "jitkc.atomic_add(jitkc.lds('bf16', 4), jitkc.const('bf16', 1))",
    "jitkc.atomic_add(jitkc.lds('i1', 4), true)",
    "jitkc.atomic_add(jitkc.lds('i8', 4), jitkc.const('i8', 1))",
    "jitkc.atomic_add(jitkc.lds('f64', 4), jitkc.const('f64', 1))",
    "jitkc.atomic_add(jitkc.lds('i64', 4), jitkc.const('i64', 1))",
    "jitkc.atomic_add(jitkc.var('f32'), 1)",
    "jitkc.atomic_add(jitkc.const('i32', 1), 1)",
    "jitkc.atomic_add(jitkc.lds('i16', 4), jitkc.const('i16', 1))",
    # memory model and native forms: valid on some targets, diagnosed elsewhere, never a crash
    "jitkc.atomic('add', c:at(0), 1.0, {md = {'no_fine_grained', 'no_remote', 'ignore_denormal'}})",
    "jitkc.atomic('max', c:at(0), 1.0, {order = 'seq_cst', scope = 'system'})",
    "jitkc.atomic('umin', jitkc.lds('i32', 4), 1, {scope = 'workgroup'})",
    "jitkc.atomic('xchg', jitkc.lds('i64', 4), jitkc.const('i64', 1), {order = 'acq_rel', scope = 'wave'})",
    "jitkc.atomic('add', jitkc.lds('f16', 8), jitkc.splat(jitkc.const('f16', 1), 2))",
    "jitkc.atomic('add', jitkc.lds('bf16', 8), jitkc.splat(jitkc.const('bf16', 1), 2))",
    "jitkc.atomic('add', c:bitcast('ptr<f16,global>'), jitkc.splat(jitkc.const('f16', 1), 2), {md = 'no_fine_grained'})",
    "jitkc.atomic('add', c:bitcast('ptr<bf16,global>'), jitkc.splat(jitkc.const('bf16', 1), 2))",
    "jitkc.atomic('add', c:at(0), 1.0, {scope = 'cluster'})",
    "jitkc.atomic('fsub', c:at(0), 1.0, {order = 'release'})",
    "jitkc.atomic('and', c:bitcast('ptr<i8,global>'), jitkc.const('i8', 1))",
    "jitkc.atomic('add', jitkc.var('i32'), 1)",
    "jitkc.atomic_cas(c:bitcast('ptr<i32,global>'), 0, 1, {order = 'acq_rel', fail_order = 'acquire', weak = true})",
    "jitkc.atomic_cas(jitkc.lds('i64', 2), jitkc.const('i64', 0), jitkc.const('i64', 1), {scope = 'workgroup'})",
    "jitkc.fence('release', 'agent') jitkc.fence('acquire', 'workgroup') jitkc.fence('seq_cst', 'system')",
    "jitkc.fence('acq_rel', 'cluster')",
    "jitkc.fence('acq_rel', 'wave')",
    "c:store(0, 1.0, {order = 'release', scope = 'agent'})",
    "local v = c:load(0, 'f32', {order = 'acquire', scope = 'system'})",
    "local v = c:load(0, 'f32', {md = 'last_use'})",
    "local v = c:load(0, 'f32', {md = {'invariant_load'}})",
    "local v = c:load(0, 'vec<f32,4>', {order = 'acquire'})",
    "jitkc.repeat_until(function() return c:bitcast('ptr<i32,global>'):load(0, 'i32', {order = 'acquire'}):eq(1) end)",
    # device while_ / break_ / continue_ (well-formed, then each misuse)
    "local k = jitkc.while_({jitkc.thread_id(0)}, function(k) return k:lt(n) end, function(k) jitkc.if_(k:eq(7), function() jitkc.break_(k) end) return k + 64 end) c[k % 64] = 1.0",
    "local s = jitkc.for_(0, n, 1, {jitkc.const('f32', 0)}, function(j, s) jitkc.if_(a[j]:lt(0.0), function() jitkc.continue_(s) end) return s + a[j] end) c[0] = s",
    "jitkc.while_(function() return jitkc.thread_id(0):lt(n) end, function() jitkc.for_(0, n, 1, function(j) jitkc.if_(a[j]:gt(1.0), function() jitkc.break_() end) end) jitkc.break_() end)",
    "local x = jitkc.while_({jitkc.const('f32', 1)}, function(x) return x:lt(1e6) end, function(x) local y = jitkc.if_(x:gt(10.0), function() jitkc.break_(x) end, function() return x * 2.0 end) return y end) c[0] = x",
    "jitkc.while_({jitkc.const('i32', 0)}, function(k) return false end, function(k) return k end)",
    "jitkc.break_()",
    "jitkc.continue_(1, 2)",
    "jitkc.while_()",
    "jitkc.while_(1, 2)",
    "jitkc.while_({}, function() return true end, function() end)",
    "jitkc.while_({1}, function(k) return true end, function(k) return k end)",
    "jitkc.while_(function() return 1 end, function() end)",
    "jitkc.while_(function() return jitkc.splat(jitkc.const('i1', 1), 4) end, function() end)",
    "jitkc.while_(function() jitkc.continue_() return true end, function() end)",
    "jitkc.for_(0, n, 1, function(j) jitkc.break_() jitkc.break_() end)",
    "jitkc.for_(0, n, 1, {jitkc.const('i32', 0)}, function(j, s) jitkc.break_(1.5) end)",
    "jitkc.for_(0, n, 1, {jitkc.const('i32', 0)}, function(j, s) jitkc.continue_({}) end)",
    "jitkc.repeat_until(function() jitkc.break_() return true end)",
    "jitkc.for_(0, n, 1, function(j) local f = jitkc.func{name = 'g', body = function() jitkc.continue_() end} f() end)",
    "jitkc.while_({jitkc.const('i32', 0)}, function(k) return k:lt(n) end, function(k) jitkc.ret() return k + 1 end)",
    "jitkc.wait{vm = 0, lgkm = 0, exp = 0, vs = 0}",
    "jitkc.wait{vm = 63, lgkm = 15}",
    "jitkc.wait{lgkm = 63}",
    "jitkc.barrier('lds_nowait')",
    "jitkc.asm('s_nop 0', '', 'void')",
    "jitkc.asm('v_mov_b32 $0, $1', '=v,v', 'i32', jitkc.thread_id(0))",
    "jitkc.asm('s_waitcnt_vscnt null, 0', '', 'void')",
    "jitkc.asm('v_mfma_f32_32x32x8f16 v[0:15], v[0:1], v[0:1], v[0:15]', '', 'void')",
    "jitkc.asm('', '=v', 'i32')",
    "jitkc.asm('', '=q,v', 'i32', 1)",
    "jitkc.asm('$0 $1 $2 $3', '=v,v', 'i32', 1)",
    "local x = jitkc.shuffle(jitkc.splat(1.0, 4), jitkc.splat(2.0, 4), {0, 4, 1, 5, -1, 7})",
    "local x = jitkc.concat(jitkc.splat(jitkc.const('f16', 1), 32), jitkc.splat(jitkc.const('f16', 1), 32))",
    "local x = jitkc.fcmp('uno', jitkc.const('f32', 1), jitkc.const('f32', 2))",
    "local x = jitkc.const('i64', 5):trunc('i1')",
    "local x = jitkc.select(jitkc.const('i1', 1), c, b)",
    "local x = c:bitcast('i32')",
    "local d = jitkc.alias_domain('d') local s1 = jitkc.alias_scope(d, 'a') jitkc.alias({scope = {s1}}, function() c[0] = 1.0 end)",
    # intrinsics: names, signatures, immargs, target-specific instructions
    "jitkc.intrinsic()",
    "jitkc.intrinsic('llvm.foo.bar', 'i32')",
    "jitkc.intrinsic('notllvm', 'i32')",
    "jitkc.intrinsic('llvm.trap', 'void')",
    "jitkc.intrinsic('llvm.debugtrap', 'void')",
    "jitkc.intrinsic('llvm.amdgcn.s.sleep', 'void', jitkc.thread_id(0))",
    "jitkc.intrinsic('llvm.amdgcn.s.sleep', 'void', 1)",
    "jitkc.intrinsic('llvm.amdgcn.s.sleep', 'i32', 1)",
    "jitkc.intrinsic('llvm.amdgcn.s.sleep', 'void')",
    "jitkc.intrinsic('llvm.amdgcn.readfirstlane', 'i32', jitkc.const('f32', 1))",
    "jitkc.intrinsic('llvm.amdgcn.readfirstlane.i32', 'i32', jitkc.const('f32', 1))",
    "jitkc.intrinsic('llvm.amdgcn.readfirstlane.i32', 'i32', 1)",
    "jitkc.intrinsic('llvm.amdgcn.readfirstlane.f16', 'f16', jitkc.const('f16', 1))",
    "jitkc.intrinsic('llvm.amdgcn.ds.bpermute', 'i32', 1, 2)",
    "jitkc.intrinsic('llvm.amdgcn.ds.bpermute', 'f32', 1, 2)",
    "jitkc.intrinsic('llvm.amdgcn.wmma.f32.16x16x16.f16', 'vec<f32,8>', jitkc.splat(jitkc.const('f16', 1), 16), jitkc.splat(jitkc.const('f16', 1), 16), jitkc.splat(jitkc.const('f32', 0), 8))",
    "jitkc.intrinsic('llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16', 'vec<f32,8>', jitkc.splat(jitkc.const('f16', 1), 16), jitkc.splat(jitkc.const('f16', 1), 16), jitkc.splat(jitkc.const('f32', 0), 8))",
    "jitkc.intrinsic('llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16', 'vec<f32,8>', jitkc.splat(jitkc.const('f16', 1), 8), jitkc.splat(jitkc.const('f16', 1), 8), jitkc.splat(jitkc.const('f32', 0), 8))",
    "jitkc.intrinsic('llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16', 'vec<f32,8>', jitkc.splat(jitkc.const('f16', 1), 8), jitkc.splat(jitkc.const('f16', 1), 8), jitkc.splat(jitkc.const('f32', 0), 8))",
    "jitkc.intrinsic('llvm.amdgcn.wmma.f16.16x16x16.f16.v16f16.v16f16', 'vec<f16,16>', jitkc.splat(jitkc.const('f16', 1), 16), jitkc.splat(jitkc.const('f16', 1), 16), jitkc.splat(jitkc.const('f16', 0), 16), jitkc.thread_id(0):lt(1))",
    "jitkc.intrinsic('llvm.amdgcn.mfma.f32.32x32x8f16', 'vec<f32,16>', jitkc.splat(jitkc.const('f16', 1), 4), jitkc.splat(jitkc.const('f16', 1), 4), jitkc.splat(jitkc.const('f32', 0), 16), 0, 0, 0)",
    "jitkc.intrinsic('llvm.amdgcn.mfma.f32.32x32x8f16', 'vec<f32,16>', jitkc.splat(jitkc.const('f16', 1), 4), jitkc.splat(jitkc.const('f16', 1), 4), jitkc.splat(jitkc.const('f32', 0), 16), jitkc.thread_id(0), 0, 0)",
    "jitkc.intrinsic('llvm.amdgcn.mfma.f32.16x16x32.bf16', 'vec<f32,4>', jitkc.splat(jitkc.const('bf16', 1), 8), jitkc.splat(jitkc.const('bf16', 1), 8), jitkc.splat(jitkc.const('f32', 0), 4), 0, 0, 0)",
    "jitkc.intrinsic('llvm.amdgcn.permlanex16', 'i32', 1, 2, 3, 4, false, false)",
    "jitkc.intrinsic('llvm.amdgcn.permlanex16.i32', 'i32', 1, 2, 3, 4, false, false)",
    "jitkc.intrinsic('llvm.amdgcn.permlane64', 'i32', 1)",
    "jitkc.intrinsic('llvm.amdgcn.permlane64.i32', 'i32', 1)",
    "jitkc.intrinsic('llvm.amdgcn.s.setprio', 'void', 99999)",
    "jitkc.intrinsic('llvm.amdgcn.s.setprio', 'void', jitkc.const('i16', 3))",
    "jitkc.intrinsic('llvm.amdgcn.sched.group.barrier', 'void', 1, 2, 3)",
    # Intrinsics the merged kernels and std modules use (integration round 2): each must compile on
    # the targets that have it and be diagnosed elsewhere.
    "jitkc.intrinsic('llvm.amdgcn.mfma.f32.32x32x16.f16', 'vec<f32,16>', jitkc.splat(jitkc.const('f16', 1), 8), jitkc.splat(jitkc.const('f16', 1), 8), jitkc.splat(jitkc.const('f32', 0), 16), 0, 0, 0)",
    "jitkc.intrinsic('llvm.amdgcn.mfma.f32.32x32x16.bf16', 'vec<f32,16>', jitkc.splat(jitkc.const('bf16', 1), 8), jitkc.splat(jitkc.const('bf16', 1), 8), jitkc.splat(jitkc.const('f32', 0), 16), 0, 0, 0)",
    "jitkc.intrinsic('llvm.amdgcn.mfma.f32.32x32x8bf16.1k', 'vec<f32,16>', jitkc.splat(jitkc.const('i16', 1), 4), jitkc.splat(jitkc.const('i16', 1), 4), jitkc.splat(jitkc.const('f32', 0), 16), 0, 0, 0)",
    "jitkc.intrinsic('llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16', 'vec<f32,8>', jitkc.splat(jitkc.const('i16', 1), 8), jitkc.splat(jitkc.const('i16', 1), 8), jitkc.splat(jitkc.const('f32', 0), 8))",
    "jitkc.intrinsic('llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16', 'vec<f32,8>', jitkc.splat(jitkc.const('i16', 1), 16), jitkc.splat(jitkc.const('i16', 1), 16), jitkc.splat(jitkc.const('f32', 0), 8))",
    "jitkc.intrinsic('llvm.amdgcn.iglp.opt', 'void', 0)",
    "jitkc.intrinsic('llvm.amdgcn.sched.barrier', 'void', 0)",
    "local _ = jitkc.intrinsic('llvm.amdgcn.exp2.f32', 'f32', jitkc.const('f32', 1))",
    "local _ = jitkc.intrinsic('llvm.amdgcn.rcp.f32', 'f32', jitkc.const('f32', 2))",
    "local _ = jitkc.intrinsic('llvm.amdgcn.ds.swizzle', 'i32', jitkc.thread_id(0), 0x041F)",
    "local _ = jitkc.intrinsic('llvm.amdgcn.ds.swizzle', 'i32', jitkc.thread_id(0), jitkc.const('i32', (16 << 10) | 0x1F))",
    "jitkc.intrinsic('llvm.amdgcn.sched.group.barrier', 'void', jitkc.const('i32', 8), jitkc.const('i32', 1), jitkc.const('i32', 0))",
    "jitkc.intrinsic('llvm.amdgcn.s.waitcnt', 'void', jitkc.const('i32', 0))",
    "jitkc.intrinsic('llvm.amdgcn.s.barrier.signal', 'void', jitkc.const('i32', -1))",
    "jitkc.intrinsic('llvm.amdgcn.global.load.lds', 'void', jitkc.const('i32', 0), jitkc.lds('f32', 4), 4, 0, 0)",
    "jitkc.intrinsic('llvm.amdgcn.make.buffer.rsrc.p8.p1', 'ptr<f32,buffer>', jitkc.lds('f32', 4), jitkc.const('i16', 0), 0, 0)",
    "jitkc.intrinsic('llvm.amdgcn.raw.ptr.buffer.load.f32', 'f32', jitkc.lds('f32', 4), 0, 0, 0)",
    # Integration round 3: the buffer-load/store overloads, permlanex16 and FP intrinsics that
    # ported kernels use, plus the fn_attr / llvm_option allow-lists.
    "local r = jitkc.intrinsic('llvm.amdgcn.make.buffer.rsrc.p8.p1', 'ptr<i8,buffer>', a, jitkc.const('i16', 0), jitkc.const('i64', 1024), target.buffer_rsrc_word3) local _ = jitkc.intrinsic('llvm.amdgcn.raw.ptr.buffer.load.i16', 'i16', r, 0, 0, 0)",
    "local r = jitkc.intrinsic('llvm.amdgcn.make.buffer.rsrc.p8.p1', 'ptr<i8,buffer>', a, jitkc.const('i16', 0), jitkc.const('i64', 1024), target.buffer_rsrc_word3) local _ = jitkc.intrinsic('llvm.amdgcn.raw.ptr.buffer.load.v4i32', 'vec<i32,4>', r, 0, 0, 0)",
    "local r = jitkc.intrinsic('llvm.amdgcn.make.buffer.rsrc.p8.p1', 'ptr<i8,buffer>', a, jitkc.const('i16', 0), jitkc.const('i64', 1024), target.buffer_rsrc_word3) jitkc.intrinsic('llvm.amdgcn.raw.ptr.buffer.store.f32', 'void', jitkc.const('f32', 1), r, 0, 0, 0)",
    "local r = jitkc.intrinsic('llvm.amdgcn.make.buffer.rsrc.p8.p1', 'ptr<i8,buffer>', a, jitkc.const('i16', 0), jitkc.const('i64', 1024), target.buffer_rsrc_word3) jitkc.intrinsic('llvm.amdgcn.raw.ptr.buffer.store.i16', 'void', jitkc.const('i16', 1), r, 0, 0, 0)",
    "local r = jitkc.intrinsic('llvm.amdgcn.make.buffer.rsrc.p8.p1', 'ptr<i8,buffer>', a, jitkc.const('i16', 0), jitkc.const('i64', 1024), target.buffer_rsrc_word3) jitkc.intrinsic('llvm.amdgcn.raw.ptr.buffer.store.v4i32', 'void', jitkc.splat(jitkc.const('i32', 1), 4), r, 0, 0, 0)",
    "local _ = jitkc.intrinsic('llvm.maxnum.f32', 'f32', jitkc.const('f32', 1), jitkc.const('f32', 2))",
    "local _ = jitkc.intrinsic('llvm.maximum.f32', 'f32', jitkc.const('f32', 1), jitkc.const('f32', 2))",
    "local _ = jitkc.fast_math('fast', function() return jitkc.intrinsic('llvm.vector.reduce.fadd.v8f32', 'f32', jitkc.const('f32', 0), jitkc.splat(jitkc.const('f32', 1), 8)) end)",
    "jitkc.fn_attr('denormal-fp-math-f32', 'preserve-sign,preserve-sign')",
    "jitkc.fn_attr('denormal-fp-math', 'ieee')",
    "jitkc.fn_attr('denormal-fp-math-f32', 'banana')",
    "jitkc.fn_attr('denormal-fp-math', 'ieee,ieee,ieee')",
    "jitkc.fn_attr('amdgpu-sched-strategy', 'iterative-ilp')",
    "jitkc.fn_attr('amdgpu-sched-strategy', 'max-memory-clause')",
    "jitkc.fn_attr('amdgpu-sched-strategy', 'banana')",
    "jitkc.llvm_option('enable-post-misched', 'false')",
    "jitkc.llvm_option('lsr-drop-solution', 'true')",
    "jitkc.llvm_option('amdgpu-use-amdgpu-trackers', 'true')",
    "jitkc.llvm_option('amdgpu-use-amdgpu-trackers', 'banana')",
    "jitkc.llvm_option('no-such-option', '1')",
    "jitkc.llvm_option('print-after-all', 'true')",
    "jitkc.llvm_option('enable-post-misched', 'false -mllvm -debug')",
    # Struct results and CDNA intrinsics (permlane swaps, LDS DMA, transposing LDS read, MODE
    # write, f32 MFMA), funnel shift.
    "local r = jitkc.intrinsic('llvm.amdgcn.permlane32.swap', '{i32,i32}', jitkc.thread_id(0), jitkc.thread_id(0), false, false) local _ = r:extract(1)",
    "local r = jitkc.intrinsic('llvm.amdgcn.permlane16.swap', '{i32,i32}', jitkc.thread_id(0), jitkc.thread_id(0), false, false) local _ = r:extract(0)",
    "local _ = jitkc.intrinsic('llvm.amdgcn.permlane32.swap', '{i32}', jitkc.thread_id(0), jitkc.thread_id(0), false, false)",
    "local _ = jitkc.intrinsic('llvm.amdgcn.permlane32.swap', '{i32,f32}', jitkc.thread_id(0), jitkc.thread_id(0), false, false)",
    "local _ = jitkc.intrinsic('llvm.amdgcn.permlane32.swap', '{}', jitkc.thread_id(0), jitkc.thread_id(0), false, false)",
    "local _ = jitkc.intrinsic('llvm.amdgcn.permlane32.swap', '{f32,f32}', jitkc.thread_id(0), jitkc.thread_id(0), false, false)",
    "local _ = jitkc.intrinsic('llvm.amdgcn.permlane32.swap', '{i32,i32,i32}', jitkc.thread_id(0), jitkc.thread_id(0), false, false)",
    "local _ = jitkc.intrinsic('llvm.amdgcn.permlane32.swap', '{i32,i32}', jitkc.thread_id(0), jitkc.thread_id(0), jitkc.thread_id(0):lt(1), false)",
    "local _ = jitkc.intrinsic('llvm.amdgcn.readfirstlane.i32', '{i32,i32}', jitkc.thread_id(0))",
    "local _ = jitkc.intrinsic('llvm.amdgcn.readfirstlane.i32', '{ptr<f32,global>,ptr<f32,global>}', jitkc.thread_id(0))",
    "local _ = jitkc.intrinsic('llvm.amdgcn.readfirstlane.i32', '{' .. string.rep('i32,', 4095) .. 'i32}', jitkc.thread_id(0))",
    "local _ = jitkc.intrinsic('llvm.amdgcn.ds.read.tr16.b64.v4bf16', 'vec<bf16,4>', jitkc.lds('bf16', 64))",
    "local _ = jitkc.intrinsic('llvm.amdgcn.ds.read.tr16.b64.v4f16', 'vec<f16,4>', jitkc.lds('f16', 64):at(jitkc.thread_id(0) * 4))",
    "local r = jitkc.intrinsic('llvm.amdgcn.make.buffer.rsrc.p8.p1', 'ptr<i8,buffer>', a, jitkc.const('i16', 0), jitkc.const('i64', 1024), target.buffer_rsrc_word3) jitkc.intrinsic('llvm.amdgcn.raw.ptr.buffer.load.lds', 'void', r, jitkc.lds('i8', 1024), 16, jitkc.thread_id(0) * 16, 0, 0, 0)",
    "local r = jitkc.intrinsic('llvm.amdgcn.make.buffer.rsrc.p8.p1', 'ptr<i8,buffer>', a, jitkc.const('i16', 0), jitkc.const('i64', 1024), target.buffer_rsrc_word3) jitkc.intrinsic('llvm.amdgcn.raw.ptr.buffer.load.lds', 'void', r, jitkc.lds('i8', 1024), 4, jitkc.thread_id(0) * 4, 0, 0, 0)",
    "local r = jitkc.intrinsic('llvm.amdgcn.make.buffer.rsrc.p8.p1', 'ptr<i8,buffer>', a, jitkc.const('i16', 0), jitkc.const('i64', 1024), target.buffer_rsrc_word3) jitkc.intrinsic('llvm.amdgcn.raw.ptr.buffer.load.lds', 'void', r, jitkc.lds('i8', 1024), 8, 0, 0, 0, 0)",
    "local r = jitkc.intrinsic('llvm.amdgcn.make.buffer.rsrc.p8.p1', 'ptr<i8,buffer>', a, jitkc.const('i16', 0), jitkc.const('i64', 1024), target.buffer_rsrc_word3) jitkc.intrinsic('llvm.amdgcn.raw.ptr.buffer.load.lds', 'void', r, jitkc.lds('i8', 1024), jitkc.thread_id(0), 0, 0, 0, 0)",
    "local r = jitkc.intrinsic('llvm.amdgcn.make.buffer.rsrc.p8.p1', 'ptr<i8,buffer>', a, jitkc.const('i16', 0), jitkc.const('i64', 1024), target.buffer_rsrc_word3) jitkc.intrinsic('llvm.amdgcn.raw.ptr.buffer.load.lds', 'void', r, jitkc.lds('i8', 1024), 4, 0, 0, 99999, 0)",
    "jitkc.intrinsic('llvm.amdgcn.s.setreg', 'void', 1 | (8 << 6), 0)",
    "jitkc.intrinsic('llvm.amdgcn.s.setreg', 'void', 1 | (8 << 6), jitkc.thread_id(0))",
    "jitkc.intrinsic('llvm.amdgcn.s.setreg', 'void', jitkc.thread_id(0), 0)",
    "jitkc.intrinsic('llvm.amdgcn.s.setreg', 'void', 1 | (9 << 6), 0)",
    "jitkc.intrinsic('llvm.amdgcn.s.waitcnt', 'void', 3952)",
    "jitkc.intrinsic('llvm.amdgcn.sched.group.barrier', 'void', 512, 1, 0)",
    "local _ = jitkc.intrinsic('llvm.amdgcn.mfma.f32.32x32x2f32', 'vec<f32,16>', jitkc.const('f32', 1), jitkc.const('f32', 1), jitkc.splat(jitkc.const('f32', 0), 16), 0, 0, 0)",
    "local _ = jitkc.intrinsic('llvm.amdgcn.perm', 'i32', jitkc.thread_id(0), 2, 0x05040100)",
    "local _ = jitkc.intrinsic('llvm.fshr.i32', 'i32', jitkc.thread_id(0), 2, jitkc.thread_id(0))",
    "jitkc.fn_attr('amdgpu-waves-per-eu', '2')",
    "jitkc.fn_attr('amdgpu-waves-per-eu', '4')",
    "jitkc.intrinsic('llvm.amdgcn.ds.swizzle', 'i32', 1, jitkc.thread_id(0))",
    "jitkc.intrinsic('llvm.amdgcn.ds.swizzle', 'i32', 1, 99999)",
    "jitkc.intrinsic('llvm.amdgcn.update.dpp.i32', 'i32', 0, 1, 999, 15, 15, false)",
    "jitkc.intrinsic('llvm.amdgcn.mov.dpp8.i32', 'i32', 1, jitkc.thread_id(0))",
    "jitkc.intrinsic('llvm.amdgcn.cvt.pkrtz', 'vec<f16,2>', jitkc.const('f32', 1), jitkc.const('f32', 2))",
    "jitkc.intrinsic('llvm.amdgcn.fdot2', 'f32', jitkc.splat(jitkc.const('f16', 1), 2), jitkc.splat(jitkc.const('f16', 1), 2), jitkc.const('f32', 0), false)",
    "jitkc.intrinsic('llvm.amdgcn.sdot4', 'i32', 1, 2, 3, false)",
    "jitkc.intrinsic('llvm.amdgcn.ballot.i64', 'i64', jitkc.thread_id(0):lt(3))",
    "jitkc.intrinsic('llvm.amdgcn.ballot.i32', 'i32', jitkc.thread_id(0):lt(3))",
    "jitkc.intrinsic('llvm.amdgcn.s.sendmsg', 'void', 3, jitkc.const('i32', 0))",
    "jitkc.intrinsic('llvm.amdgcn.s.sethalt', 'void', 1)",
    "jitkc.intrinsic('llvm.amdgcn.endpgm', 'void')",
    "jitkc.intrinsic('llvm.amdgcn.unreachable', 'void')",
    "jitkc.intrinsic('llvm.amdgcn.s.dcache.inv', 'void')",
    "jitkc.intrinsic('llvm.amdgcn.s.memtime', 'i64')",
    "jitkc.intrinsic('llvm.amdgcn.s.getreg', 'i32', 99999)",
    "jitkc.intrinsic('llvm.amdgcn.s.setreg', 'void', 99999, 1)",
    "jitkc.intrinsic('llvm.amdgcn.interp.p1', 'f32', jitkc.const('f32', 1), 0, 0, 0)",
    "jitkc.intrinsic('llvm.amdgcn.image.sample.2d.v4f32.f32', 'vec<f32,4>', 15, jitkc.const('f32', 0), jitkc.const('f32', 0), 0, 0, false, 0, 0)",
    "jitkc.intrinsic('llvm.memcpy.p3.p3.i32', 'void', jitkc.lds('f32', 4), jitkc.lds('f32', 4), 16, false)",
    "jitkc.intrinsic('llvm.memset.p3.i64', 'void', jitkc.lds('i8', 16), jitkc.const('i8', 0), jitkc.const('i64', 1 << 40), false)",
    "jitkc.intrinsic('llvm.stacksave', 'ptr<i8,private>')",
    "jitkc.intrinsic('llvm.frameaddress.p5', 'ptr<i8,private>', 0)",
    "jitkc.intrinsic('llvm.returnaddress', 'ptr<i8,global>', 0)",
    "jitkc.intrinsic('llvm.amdgcn.implicitarg.ptr', 'ptr<i8,constant>')",
    "jitkc.intrinsic('llvm.amdgcn.dispatch.ptr', 'ptr<i8,constant>')",
    "jitkc.intrinsic('llvm.amdgcn.queue.ptr', 'ptr<i8,constant>')",
    "jitkc.intrinsic('llvm.amdgcn.kernarg.segment.ptr', 'ptr<i8,constant>')",
    "jitkc.intrinsic('llvm.amdgcn.workitem.id.x', 'i64')",
    "jitkc.intrinsic('llvm.amdgcn.workitem.id.w', 'i32')",
    "jitkc.intrinsic('llvm.amdgcn.wave.barrier', 'void')",
    "jitkc.intrinsic('llvm.amdgcn.wavefrontsize', 'i32')",
    "jitkc.intrinsic('llvm.amdgcn.icmp.i32.i32', 'i32', 1, 2, 999)",
    "jitkc.intrinsic('llvm.amdgcn.fcmp.i32.f32', 'i32', jitkc.const('f32', 1), jitkc.const('f32', 2), 999)",
    "jitkc.intrinsic('llvm.amdgcn.div.scale.f32', 'f32', jitkc.const('f32', 1), jitkc.const('f32', 2), true)",
    "jitkc.intrinsic('llvm.vector.reduce.fadd.v4f32', 'f32', jitkc.const('f32', 0), jitkc.splat(jitkc.const('f32', 1), 4))",
    "jitkc.intrinsic('llvm.vector.reduce.add.v1000i32', 'i32', jitkc.splat(jitkc.const('i32', 1), 1000))",
    "jitkc.intrinsic('llvm.fshl.i32', 'i32', 1, 2, 3)",
    "jitkc.intrinsic('llvm.ctpop.i1', 'i1', true)",
    "jitkc.intrinsic('llvm.bswap.i8', 'i8', jitkc.const('i8', 1))",
    "jitkc.intrinsic('llvm.bitreverse.i1', 'i1', true)",
    "jitkc.intrinsic('llvm.experimental.vector.reverse.v4f32', 'vec<f32,4>', jitkc.splat(jitkc.const('f32', 1), 4))",
    "jitkc.intrinsic('llvm.vector.insert.v8f32.v4f32', 'vec<f32,8>', jitkc.splat(jitkc.const('f32', 1), 8), jitkc.splat(jitkc.const('f32', 1), 4), jitkc.const('i64', 3))",
    "jitkc.intrinsic('llvm.vector.extract.v4f32.v8f32', 'vec<f32,4>', jitkc.splat(jitkc.const('f32', 1), 8), jitkc.const('i64', 7))",
    "jitkc.intrinsic('llvm.masked.load.v4f32.p1', 'vec<f32,4>', jitkc.lds('f32', 4), 3, jitkc.splat(jitkc.const('i1', 1), 4), jitkc.splat(jitkc.const('f32', 1), 4))",
    "jitkc.intrinsic('llvm.assume', 'void', jitkc.const('i1', 0))",
    "jitkc.intrinsic('llvm.expect.i32', 'i32', 1, jitkc.thread_id(0))",
    "jitkc.intrinsic('llvm.ptrmask.p3.i32', 'ptr<f32,lds>', jitkc.lds('f32', 4), 0)",
    "jitkc.intrinsic('llvm.amdgcn.s.wait.tensorcnt', 'void', jitkc.const('i16', 0))",
    "jitkc.intrinsic('llvm.amdgcn.ds.read.tr16.b64.v4f16', 'vec<f16,4>', jitkc.lds('f16', 64))",
    "jitkc.intrinsic('llvm.amdgcn.global.load.tr.b128.v8f16', 'vec<f16,8>', jitkc.lds('f16', 64))",
    "jitkc.intrinsic('llvm.amdgcn.s.barrier.init', 'void', jitkc.lds('i32', 1), 2)",
    "jitkc.intrinsic('llvm.amdgcn.ds.gws.init', 'void', 1, 2)",
    "jitkc.intrinsic('llvm.amdgcn.ds.append', 'i32', jitkc.lds('i32', 1), false)",
    "jitkc.intrinsic('llvm.amdgcn.ds.ordered.add', 'i32', jitkc.lds('i32', 1), 1, 0, 0, false, 0, true, true)",
    "jitkc.intrinsic('llvm.amdgcn.s.ttracedata', 'void', 1)",
    "jitkc.intrinsic('llvm.amdgcn.init.exec', 'void', jitkc.const('i64', 0))",
    "jitkc.intrinsic('llvm.amdgcn.set.inactive.i32', 'i32', 1, 2)",
    "jitkc.intrinsic('llvm.amdgcn.strict.wwm.i32', 'i32', 1)",
    "jitkc.intrinsic('llvm.amdgcn.wqm.f32', 'f32', jitkc.const('f32', 1))",
    "jitkc.intrinsic('llvm.amdgcn.kill', 'void', jitkc.const('i1', 0))",
    "jitkc.intrinsic('llvm.amdgcn.ps.live', 'i1')",
    "jitkc.intrinsic('llvm.amdgcn.live.mask', 'i1')",
    "jitkc.intrinsic('llvm.amdgcn.s.sleep.var', 'void', jitkc.thread_id(0))",
    "jitkc.intrinsic('llvm.amdgcn.global.atomic.fadd.f32.p1.f32', 'f32', jitkc.lds('f32', 1), jitkc.const('f32', 1))",
    "jitkc.intrinsic('llvm.amdgcn.flat.atomic.fadd.v2bf16.p0.v2bf16', 'vec<bf16,2>', jitkc.lds('bf16', 2), jitkc.splat(jitkc.const('bf16', 1), 2))",
    "jitkc.intrinsic('llvm.amdgcn.raw.buffer.load.f32', 'f32', jitkc.splat(jitkc.const('i32', 0), 4), 0, 0, 0)",
    "jitkc.intrinsic('llvm.amdgcn.s.buffer.load.i32', 'i32', jitkc.splat(jitkc.const('i32', 0), 4), 0, 0)",
    "jitkc.intrinsic('llvm.amdgcn.struct.ptr.buffer.load.f32', 'f32', jitkc.lds('f32', 1), 0, 0, 0, 0)",
    "jitkc.intrinsic('llvm.amdgcn.cvt.pk.fp8.f32', 'i32', jitkc.const('f32', 1), jitkc.const('f32', 1), 0, false)",
    "jitkc.intrinsic('llvm.amdgcn.cvt.f32.fp8', 'f32', 0, 9)",
    "jitkc.intrinsic('llvm.amdgcn.swmmac.f32.16x16x32.f16.v8f32.v8f16.v16f16.i16', 'vec<f32,8>', jitkc.splat(jitkc.const('f16', 1), 8), jitkc.splat(jitkc.const('f16', 1), 16), jitkc.splat(jitkc.const('f32', 0), 8), jitkc.const('i16', 0))",
    "jitkc.intrinsic('llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16', 'vec<f32,8>', jitkc.splat(jitkc.const('f16', 1), 8), jitkc.splat(jitkc.const('f16', 1), 8), jitkc.splat(jitkc.const('f32', 0), 8))",
    "jitkc.intrinsic('llvm.amdgcn.wmma.i32.16x16x16.iu4.v8i32.v2i32', 'vec<i32,8>', true, jitkc.splat(jitkc.const('i32', 1), 2), true, jitkc.splat(jitkc.const('i32', 1), 2), jitkc.splat(jitkc.const('i32', 0), 8), false)",
    # function attributes
    "jitkc.fn_attr('amdgpu-flat-work-group-size', '0,0')",
    "jitkc.fn_attr('amdgpu-flat-work-group-size', '2048,4096')",
    "jitkc.fn_attr('amdgpu-flat-work-group-size', 'x')",
    "jitkc.fn_attr('amdgpu-flat-work-group-size', '64,32')",
    "jitkc.fn_attr('amdgpu-waves-per-eu', 'abc')",
    "jitkc.fn_attr('amdgpu-waves-per-eu', '0,0')",
    "jitkc.fn_attr('amdgpu-waves-per-eu', '99,1')",
    "jitkc.fn_attr('amdgpu-waves-per-eu', '-1')",
    "jitkc.fn_attr('target-features', '+wavefrontsize64')",
    "jitkc.fn_attr('target-features', '+wavefrontsize32')",
    "jitkc.fn_attr('target-features', '-wavefrontsize32,-wavefrontsize64')",
    "jitkc.fn_attr('target-features', '+wavefrontsize16')",
    "jitkc.fn_attr('target-features', '+garbage')",
    "jitkc.fn_attr('target-features', '+gfx950-insts,+mai-insts')",
    "jitkc.fn_attr('target-features', '+xnack,+sramecc')",
    "jitkc.fn_attr('target-features', '+real-true16')",
    "jitkc.fn_attr('target-features', ',,,')",
    "jitkc.fn_attr('target-features', '+cumode')",
    "jitkc.fn_attr('target-features', '+dynamic-vgpr')",
    "jitkc.fn_attr('amdgpu-num-vgpr', '0')",
    "jitkc.fn_attr('amdgpu-num-vgpr', '1')",
    "jitkc.fn_attr('amdgpu-num-sgpr', '1')",
    "jitkc.fn_attr('amdgpu-num-vgpr', '-1')",
    "jitkc.fn_attr('amdgpu-lds-size', '999999999')",
    "jitkc.fn_attr('amdgpu-lds-size', '1,0')",
    "jitkc.fn_attr('amdgpu-max-num-workgroups', '0,0,0')",
    "jitkc.fn_attr('amdgpu-agpr-alloc', '0')",
    "jitkc.fn_attr('amdgpu-agpr-alloc', '9999')",
    "jitkc.fn_attr('amdgpu-no-workitem-id-x', 'true')",
    "jitkc.fn_attr('amdgpu-implicitarg-num-bytes', '-8')",
    "jitkc.fn_attr('amdgpu-ieee', 'banana')",
    "jitkc.fn_attr('amdgpu-unsafe-fp-atomics', '1')",
    "jitkc.fn_attr('amdgpu-git-ptr-high', 'q')",
    "jitkc.fn_attr('amdgpu-dynamic-vgpr-block-size', '17')",
    "jitkc.fn_attr('amdgpu-cluster-dims', '0,0,0')",
    "jitkc.fn_attr('amdgpu-promote-alloca-to-vector-limit', '-5')",
    # hooks
    "jitkc.epilogue('nohook', jitkc.const('f32', 1), {})",
    "jitkc.epilogue()",
    "jitkc.epilogue('c')",
    "jitkc.epilogue('c', jitkc.const('i32', 1), {i = 1})",
    "jitkc.epilogue('c', jitkc.const('f32', 1), {1, 2})",
    "jitkc.epilogue('c', jitkc.const('f32', 1), {i = 'x'})",
    "jitkc.epilogue('c', jitkc.const('f32', 1), {i = 1}, 5)",
    "jitkc.epilogue('c', jitkc.splat(jitkc.const('f32', 1), 4), {i = 1})",
    "jitkc.prologue('x', 1, {n = 1}, 5)",
    "jitkc.prologue('x', jitkc.splat(jitkc.const('f16', 1), 64), {n = 0, h = 0, w = 0, c = 0}, jitkc.const('i1', 1))",
    "jitkc.epilogue('y', jitkc.const('f32', 1), {n = 0, p = 0, q = 0, k = jitkc.const('i64', 0)})",
    "jitkc.epilogue('y', jitkc.const('f32', 1), {n = 0, p = 0, q = 0, k = 0}, jitkc.splat(jitkc.const('i1', 1), 4))",
    # sandbox escapes and globals
    "os.exit(1)",
    "io.write('x')",
    "require('os')",
    "load('return 1')()",
    "dofile('/etc/passwd')",
    "collectgarbage()",
    "debug.traceback()",
    "package.loadlib('libc.so.6', 'abort')()",
    "string.dump(print)",
    "math.random()",
    "jitkc = nil",
    "knob = nil",
    "target = nil",
    "_G.jitkc = 5",
    "rawset(_G, 'jitkc', {})",
    "print(string.rep('p', 1e6))",
    "print(setmetatable({}, {__tostring = function() return 5 end}))",
    "print(setmetatable({}, {__tostring = function() error('boom') end}))",
    "print(setmetatable({}, {__name = 5}))",
    "getmetatable('').__index = nil",
    "string.rep = nil",
    "table.unpack = nil",
    "setmetatable(_G, {__index = function() error('g') end})",
    "knob.dtype = 'f64'",
    "knob.nope = 1",
    "target.lds_bytes = 1 << 40",
    "target.wave_size = 0",
    "jitkc.require(false)",
    "jitkc.require(false, string.rep('m', 1e6))",
    "jitkc.require(false, {})",
    "jitkc.require()",
    "select('#', table.unpack({}, 1, 1e7))",
    "table.unpack({}, 1, 1e8)",
    "string.char(table.unpack({}, 1, 1e6))",
    "('x'):rep(1e9, ',')",
    "string.format('%s', setmetatable({}, {__tostring = function() return {} end}))",
    "tostring(setmetatable({}, {__name = 'jitkc.Value'}))",
    "local _ = 1 // 0",
    "local _ = math.mininteger // -1",
    "local _ = math.mininteger % -1",
    "local _ = 1 << 1e9",
    "local _ = 2 ^ 1e9",
    "string.format('%d', 2^63)",
    "string.format('%5000000s', 'x')",
    "string.pack and string.pack('i17', 1)",
    "utf8 and utf8.char(-1)",
]
LUA_IDENTS = [
    "jitkc",
    "knob",
    "target",
    "nil",
    "true",
    "false",
    "function",
    "end",
    "local",
    "return",
    "if",
    "then",
    "else",
    "for",
    "do",
    "while",
    "repeat",
    "until",
    "and",
    "or",
    "not",
    "..",
    "...",
    "#",
    "{",
    "}",
    "(",
    ")",
    "[",
    "]",
    ",",
    ";",
    ":",
    "=",
    "==",
    "~=",
    "//",
    "<<",
    ">>",
    "~",
]
LUA_NUMBERS = [
    "0",
    "-1",
    "1",
    "3",
    "1e9",
    "1e300",
    "-1e300",
    "0.5",
    "1 << 40",
    "1 << 62",
    "math.huge",
    "-math.huge",
    "0/0",
    "2^31",
    "4294967296",
    "math.mininteger",
    "math.maxinteger",
    "65537",
    "1024",
    "16",
    "64",
    "128",
]


def mutate_json_value(v, rng):
    choices = [
        None,
        True,
        False,
        0,
        -1,
        1.5,
        2**63 - 1,
        -(2**63),
        1e308,
        "",
        "x",
        "${dtype}",
        [],
        {},
        [1, 2, 3],
        {"a": 1},
        "\u0000",
        "a" * 10000,
        [[[[[]]]]],
    ]
    if isinstance(v, str):
        choices += [
            rng.choice(INTERESTING_EXPRS),
            rng.choice(TYPE_STRINGS),
            v + v,
            v[: len(v) // 2],
        ]
    if isinstance(v, int) and not isinstance(v, bool):
        choices += INTERESTING_INTS
    if isinstance(v, list):
        choices += [v[:-1], v + v, list(reversed(v)), [v]]
    return rng.choice(choices)


def all_paths(j, prefix=()):
    out = [prefix]
    if isinstance(j, dict):
        for k, v in j.items():
            out += all_paths(v, prefix + (k,))
    elif isinstance(j, list):
        for i, v in enumerate(j):
            out += all_paths(v, prefix + (i,))
    return out


def get_at(j, path):
    for p in path:
        j = j[p]
    return j


def set_at(j, path, v):
    get_at(j, path[:-1])[path[-1]] = v


def mutate_descriptor(desc_text, rng):
    """Returns (descriptor text, what) after one structural mutation."""
    r = rng.random()
    if r < 0.08:  # textual damage
        t = desc_text
        op = rng.randrange(5)
        if op == 0:
            i = rng.randrange(len(t))
            return t[:i], "truncate"
        if op == 1:
            i = rng.randrange(len(t))
            return (
                t[:i]
                + rng.choice(
                    ["{", "}", "[", "]", ",", '"', ":", "\\", "\x00", "\xff", "/*"]
                )
                + t[i:],
                "insert-char",
            )
        if op == 2:
            return "[" * 100000 + "]" * 100000, "deep-json"
        if op == 3:
            return (
                rng.choice(["", "null", "[]", "3", '"s"', "{}", "true"]),
                "trivial-json",
            )
        return '{"a":' * 50000 + "1" + "}" * 50000, "deep-json-obj"
    j = json.loads(desc_text)
    paths = [p for p in all_paths(j) if p]
    p = rng.choice(paths)
    parent = get_at(j, p[:-1])
    op = rng.randrange(7)
    if op == 0:  # drop
        if isinstance(parent, dict):
            del parent[p[-1]]
        else:
            parent.pop(p[-1])
        what = "drop " + "/".join(map(str, p))
    elif op == 1 and isinstance(parent, dict):  # rename
        parent[
            rng.choice(
                [
                    "nme",
                    "Name",
                    "",
                    p[-1] + "_",
                    "type",
                    "name",
                    "values",
                    "range",
                    "default",
                ]
            )
        ] = parent.pop(p[-1])
        what = "rename " + "/".join(map(str, p))
    elif op == 2:  # wrong type / weird value
        set_at(j, p, mutate_json_value(get_at(j, p), rng))
        what = "value " + "/".join(map(str, p))
    elif op == 3:  # bad expression in an expression slot
        exprs = [
            q
            for q in paths
            if q[0] in ("constraints", "applicability", "launch")
            or (len(q) > 2 and q[-2] == "facts")
        ]
        if exprs:
            q = rng.choice(exprs)
            if isinstance(get_at(j, q), (str, int)):
                set_at(j, q, rng.choice(INTERESTING_EXPRS))
                return json.dumps(j), "expr " + "/".join(map(str, q))
        j.setdefault("constraints", []).append(rng.choice(INTERESTING_EXPRS))
        what = "expr constraint"
    elif op == 4:  # knob domains
        knobs = j.get("knobs", [])
        if knobs:
            k = rng.choice(knobs)
            m = rng.randrange(8)
            if m == 0:
                k["default"] = rng.choice(INTERESTING_INTS + ["zz", True])
            elif m == 1:
                k["range"] = [
                    rng.choice(INTERESTING_INTS),
                    rng.choice(INTERESTING_INTS),
                ]
                k.pop("values", None)
                k["type"] = "int"
            elif m == 2:
                k["range"] = [1, 2**62]
                k["pow2"] = True
                k.pop("values", None)
                k["type"] = "int"
                k["default"] = 1
            elif m == 3:
                k["step"] = rng.choice([0, -1, 2**62, 3])
            elif m == 4:
                k["values"] = []
            elif m == 5:
                k["type"] = rng.choice(["int", "enum", "bool", "float", ""])
            elif m == 6:
                k["range"] = [-(2**63), 2**63 - 1]
                k["step"] = 2**62
                k.pop("values", None)
                k["type"] = "int"
                k["default"] = 0
            else:
                k["values"] = [rng.choice(INTERESTING_INTS) for _ in range(3)] + [
                    "s",
                    None,
                ]
        what = "knob-domain"
    elif op == 5:  # params
        ps = j.get("params", [])
        if ps:
            pr = rng.choice(ps)
            m = rng.randrange(4)
            if m == 0:
                pr["type"] = rng.choice(TYPE_STRINGS)
            elif m == 1:
                pr["name"] = rng.choice(
                    [
                        "jitkc",
                        "knob",
                        "target",
                        "print",
                        "_G",
                        "",
                        "a b",
                        "1x",
                        "string",
                        "end",
                        ps[0]["name"],
                        "x" * 10000,
                    ]
                )
            elif m == 2:
                pr["align"] = rng.choice([0, 3, 2**31, -1, 1 << 40])
            else:
                ps.append(copy.deepcopy(pr))
        what = "param"
    else:  # launch / entry / fusion hooks
        m = rng.randrange(7)
        if m == 0:
            j.setdefault("launch", {})["workgroup"] = rng.choice(
                [
                    [0],
                    [2048],
                    [-1],
                    [1, 1, 1, 1],
                    [],
                    ["x"],
                    [64, 64, 64],
                    [1024, 2],
                    ["1 << 40"],
                    ["4294967296"],
                    [2**31],
                ]
            )
        elif m == 1:
            j.setdefault("launch", {})["grid"] = rng.choice(
                [[0], [], ["1/0"], ["nope"], [1, 1, 1, 1]]
            )
        elif m == 2:
            j.setdefault("launch", {})["dynamic_lds"] = rng.choice(
                ["1 << 40", "-1", "x", "70000", 2**40, "9223372036854775807"]
            )
        elif m == 3:
            j["entry"] = rng.choice(
                [
                    "",
                    "llvm.trap",
                    "a b",
                    "x" * 100000,
                    "é",
                    "main",
                    "_Z3foov",
                    "amdgpu_kernel",
                ]
            )
        elif m == 4:
            j["kernel"] = rng.choice(
                ["", "/etc/passwd", "../../x.jitkc", "nope.jitkc", "/dev/zero", "."]
            )
        elif m == 5:
            f = j.setdefault("fusion", {})
            f.setdefault("epilogues", []).append(
                rng.choice(
                    [
                        {
                            "name": "z",
                            "param": "nope",
                            "coords": ["i"],
                            "compute": "f64",
                        },
                        {"name": "z", "coords": [1, 2]},
                        {"param": "x"},
                        {"name": "z", "compute": "i32"},
                        {"name": "z", "vector_axis": "q", "coords": []},
                        5,
                        {
                            "name": (
                                (f.get("epilogues") or [{}])[0].get("name", "c")
                                if isinstance((f.get("epilogues") or [{}])[0], dict)
                                else "c"
                            )
                        },
                    ]
                )
            )
        else:
            j["name"] = rng.choice(["", "x", 5, None, "x" * 10000])
        what = "launch/entry/fusion"
    else_text = json.dumps(j)
    return else_text, what


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|'[^']*'|\"[^\"]*\"|\S")


def mutate_kernel(text, rng):
    """Returns (kernel file text, what) after one mutation of the code section."""
    lines = text.split("\n")
    try:
        code_at = (
            next(i for i, l in enumerate(lines) if l.strip().startswith("code:")) + 1
        )
    except StopIteration:
        code_at = 0
    body = list(range(code_at, len(lines)))
    if not body:
        return text, "none"
    indent = "  "
    op = rng.randrange(10)
    i = rng.choice(body)
    if op == 0:
        n = rng.choice([1, 1, 1, 2, 5])
        del lines[i : i + n]
        what = "delete-lines"
    elif op == 1:
        lines.insert(i, lines[i])
        what = "dup-line"
    elif op == 2:
        k = rng.choice(body)
        lines[i], lines[k] = lines[k], lines[i]
        what = "swap-lines"
    elif op in (3, 4, 5):
        toks = [(m.start(), m.end()) for m in TOKEN_RE.finditer(lines[i])]
        if not toks:
            return mutate_kernel(text, rng)
        s, e = rng.choice(toks)
        tok = lines[i][s:e]
        if op == 3:
            all_toks = TOKEN_RE.findall("\n".join(lines[code_at:]))
            new = rng.choice(all_toks)
            what = "swap-token"
        elif op == 4:
            if tok[0].isdigit():
                new = rng.choice(LUA_NUMBERS)
            elif tok[0] in "'\"":
                new = repr(rng.choice(TYPE_STRINGS))
            else:
                new = rng.choice(LUA_IDENTS + LUA_NUMBERS)
            what = "replace-token"
        else:
            new = ""
            what = "delete-token"
        lines[i] = lines[i][:s] + new + lines[i][e:]
    elif op == 6:  # truncate a jitkc.* call's argument list or add junk args
        calls = [(n, m) for n in body for m in re.finditer(r"jitkc\.\w+\(", lines[n])]
        if not calls:
            return mutate_kernel(text, rng)
        n, m = rng.choice(calls)
        if rng.random() < 0.5:
            lines[n] = (
                lines[n][: m.end()]
                + rng.choice([")", "nil)", "{})", "'x')"])
                + " --[[cut]]"
            )
            what = "cut-call"
        else:
            lines[n] = (
                lines[n][: m.end()]
                + rng.choice(
                    ["nil, ", "{}, ", "'f32', ", "1e9, ", "function() end, ", "-1, "]
                )
                + lines[n][m.end() :]
            )
            what = "extra-arg"
    else:
        snip = rng.choice(LUA_SNIPPETS)
        lines.insert(i, indent + snip)
        what = "snippet: " + snip[:80]
    return "\n".join(lines), what


def mutate_knobs(dj, rng):
    knobs = dj.get("knobs", []) if isinstance(dj, dict) else []
    out = {}
    for k in knobs if isinstance(knobs, list) else []:
        if not isinstance(k, dict) or "name" not in k or not isinstance(k["name"], str):
            continue
        if rng.random() < 0.3 and isinstance(k.get("values"), list) and k["values"]:
            out[k["name"]] = rng.choice(k["values"])
    r = rng.random()
    if r < 0.3 and knobs:
        name = (
            rng.choice(knobs).get("name", "x")
            if isinstance(rng.choice(knobs), dict)
            else "x"
        )
        out[str(name)] = rng.choice(
            INTERESTING_INTS + ["f64", "", True, None, 1.5, [], {}]
        )
    elif r < 0.4:
        out["no_such_knob"] = 1
    elif r < 0.45:
        return rng.choice(["", "[", "[]", "null", '{"a":', "1", '{"dtype": {"x": 1}}'])
    return json.dumps(out)


def make_case(cid, seeds, rng):
    s = rng.choice(seeds)
    desc, kern = s["desc"], s["kernel"]
    what = []
    dj = json.loads(desc)
    fusion = fusion_for(dj, rng) if rng.random() < 0.4 else None
    target = "gfx1151"
    knobs = None
    r = rng.random()
    if r < 0.35:
        try:
            desc, w = mutate_descriptor(desc, rng)
        except (
            Exception
        ) as e:  # a mutator tripped over an earlier mutation; damage the text instead
            i = rng.randrange(len(desc))
            desc, w = desc[:i], "truncate(" + type(e).__name__ + ")"
        what.append("desc:" + w)
    elif r < 0.75:
        for _ in range(rng.choice([1, 1, 1, 2, 3])):
            kern, w = mutate_kernel(kern, rng)
            what.append("jkl:" + w)
    elif r < 0.85:
        target = rng.choice(TARGETS)
        what.append("target:" + target[:40])
    elif r < 0.95:
        fusion = mutate_fusion(
            fusion_for(dj, rng) or {"schema": "jitkc.fusion/v0", "hooks": {}}, rng
        )
        what.append("fusion")
    else:
        knobs = None
        what.append("knobs")
    if "knobs" in what or rng.random() < 0.15:
        try:
            knobs = mutate_knobs(json.loads(desc), rng)
        except Exception:
            knobs = mutate_knobs(dj, rng)
    if rng.random() < 0.08:
        target = rng.choice(TARGETS)
        what.append("target:" + target[:40])
    case = {
        "id": cid,
        "seed": s["name"],
        "what": what,
        "desc": desc,
        "kernel": kern,
        "target": target,
        "knobs": knobs,
        "fusion": (
            fusion
            if (fusion is None or isinstance(fusion, str))
            else json.dumps(fusion)
        ),
        "md_seed": rng.randrange(1 << 30),
        "md_mutate": rng.random() < 0.3,
    }
    return case


def mutate_fusion(f, rng):
    f = copy.deepcopy(f)
    m = rng.randrange(12)
    hooks = f.get("hooks", {})
    hname = next(iter(hooks), "c")
    if m == 0:
        f["schema"] = rng.choice(["", "jitkc.fusion/v1", 5])
    elif m == 1:
        f["params"] = [
            {
                "name": rng.choice(["fz", "", "a", "n", "jitkc"]),
                "type": rng.choice(TYPE_STRINGS),
            }
        ]
        hooks[hname] = [
            {"op": "mul", "rhs": {"param": f["params"][0]["name"], "index": ["i"]}}
        ]
    elif m == 2:
        hooks[hname] = [{"op": rng.choice(["fma", "", "relu6", "pow", None, 5])}]
    elif m == 3:
        hooks["nohook"] = [{"op": "relu"}]
    elif m == 4:
        hooks[hname] = [
            {
                "op": "mul",
                "rhs": rng.choice(
                    [
                        None,
                        "x",
                        [],
                        {},
                        {"param": "nope"},
                        {"param": 5},
                        {"param": "fz_scale", "index": []},
                        {"param": "fz_scale", "index": ["zz"]},
                        {"param": "fz_scale", "index": [5]},
                        {"param": "fz_scale", "index": ["a", "b"]},
                        1e308,
                        float("inf") if False else -1e308,
                    ]
                ),
            }
        ]
        f.setdefault("params", []).append(
            {"name": "fz_scale", "type": "ptr<f32,global>"}
        )
    elif m == 5:
        hooks[hname] = [{"op": "relu"}] * rng.choice([100, 5000])
    elif m == 6:
        hooks[hname] = rng.choice([5, "relu", {"op": "relu"}, None, [None], [[]]])
    elif m == 7:
        f["params"] = [{"name": "fz", "type": "f32"}, {"name": "fz", "type": "f32"}]
    elif m == 8:
        f["params"] = [
            {
                "name": "fz",
                "type": rng.choice(
                    [
                        "void",
                        "vec<f32,100000>",
                        "ptr<f32,lds>",
                        "i1",
                        "ptr<f32,private>",
                        "vec<i1,3>",
                        "ptr<f32,buffer>",
                    ]
                ),
            }
        ]
        hooks[hname] = [{"op": "add", "rhs": {"param": "fz"}}]
    elif m == 9:
        hooks[hname] = [
            {"op": "clamp", "lo": rng.choice(["x", None, 1e308]), "hi": [1]}
        ]
    elif m == 10:
        f["params"] = [
            {"name": "p%d" % i, "type": "f32"} for i in range(rng.choice([100, 2000]))
        ]
    else:
        return rng.choice(
            [
                "",
                "{",
                "[]",
                "null",
                '{"schema": "jitkc.fusion/v0", "hooks": []}',
                "x" * 1000,
            ]
        )
    f["hooks"] = hooks
    return json.dumps(f)


# ------------------------------------------------------------------------------------- fixed API cases


def api_misuse_cases():
    """Hand-written C-API misuse (NULLs, bad structs, corrupted artifacts); run once per fuzz session."""
    return [
        {"id": -i - 1, "api": name}
        for i, name in enumerate(
            [
                "null_everything",
                "knobs_null_enum",
                "artifact_load_garbage",
                "artifact_load_bad_offsets",
                "artifact_load_wrong_types",
                "artifact_load_short_struct",
                "compile_short_opts",
                "pack_small_buffer",
                "launch_dims_overflow",
                "check_args_types",
                "load_file_dir",
                "load_file_missing",
                "load_file_devzero_kernel",
                "schema_huge_enumeration",
            ]
        )
    ]


# --------------------------------------------------------------------------------------------- worker


def worker_main(build):
    import ctypes
    import jitkc_ctypes as B

    api = B.Api(build)
    lib = api.lib
    ctx = api.context()
    out = sys.stdout

    def report(cid, st, msg, where):
        out.write("@@E %d %d %s %s\n" % (cid, st, where, json.dumps(msg[:300])))
        out.flush()

    def exercise(a, rng, mutate_md):
        """Launch helpers and metadata round trip on a compiled artifact."""
        md = api.metadata(a)
        mj = json.loads(md)
        args = _p_args(lib)
        for p in mj.get("params", []):
            if p["type"].startswith("ptr"):
                lib.jitkcArgsSetPtr(args, p["name"].encode(), ctypes.c_void_p(0x1000))
            elif p["type"].startswith(("f", "bf")):
                lib.jitkcArgsSetFloat(
                    args,
                    p["name"].encode(),
                    rng.choice([0.0, 1.5, -1e300, float("nan")]),
                )
            else:
                lib.jitkcArgsSetInt(
                    args, p["name"].encode(), rng.choice(INTERESTING_INTS)
                )
        d = ctypes.c_void_p()
        lib.jitkcArtifactCheckArgs(a, args, ctypes.byref(d))
        api.take_diag(d)
        g = (ctypes.c_uint32 * 3)()
        b = (ctypes.c_uint32 * 3)()
        lds = ctypes.c_uint32()
        lib.jitkcArtifactLaunchDims(a, args, g, b, ctypes.byref(lds), ctypes.byref(d))
        api.take_diag(d)
        n = ctypes.c_size_t()
        lib.jitkcArtifactPackKernargs(
            a, args, None, 0, ctypes.byref(n), ctypes.byref(d)
        )
        api.take_diag(d)
        if n.value < (1 << 20):
            buf = ctypes.create_string_buffer(n.value)
            lib.jitkcArtifactPackKernargs(
                a, args, buf, n.value, ctypes.byref(n), ctypes.byref(d)
            )
            api.take_diag(d)
        co = api.code_object(a)
        if mutate_md:
            mj = mutate_metadata(mj, rng)
        md2 = json.dumps(mj) if not isinstance(mj, str) else mj
        a2, d = ctypes.c_void_p(), ctypes.c_void_p()
        st = lib.jitkcArtifactLoad(
            co, len(co), md2.encode(), ctypes.byref(a2), ctypes.byref(d)
        )
        api.take_diag(d)
        if st == 0:
            lib.jitkcArtifactLaunchDims(
                a2, args, g, b, ctypes.byref(lds), ctypes.byref(d)
            )
            api.take_diag(d)
            lib.jitkcArtifactCheckArgs(a2, args, ctypes.byref(d))
            api.take_diag(d)
            n = ctypes.c_size_t()
            lib.jitkcArtifactPackKernargs(
                a2, args, None, 0, ctypes.byref(n), ctypes.byref(d)
            )
            api.take_diag(d)
            if n.value < (1 << 20):
                buf = ctypes.create_string_buffer(n.value)
                lib.jitkcArtifactPackKernargs(
                    a2, args, buf, n.value, ctypes.byref(n), ctypes.byref(d)
                )
                api.take_diag(d)
            offs = (ctypes.c_uint32 * 64)()
            lib.jitkcArtifactArgOffsets(a2, offs, 64, ctypes.byref(n))
            lib.jitkcArtifactDestroy(a2)
        lib.jitkcArgsDestroy(args)

    for line in sys.stdin:
        c = json.loads(line)
        cid = c["id"]
        out.write("@@B %d\n" % cid)
        out.flush()
        if "api" in c:
            st, msg = run_api_case(api, ctx, c["api"])
            report(cid, st, msg, "api")
            continue
        st, k, msg = api.kernel(ctx, c["desc"], c["kernel"])
        if st:
            report(cid, st, msg, "load")
            continue
        lib.jitkcKernelSchemaJson(k)
        st, kn, msg = api.knobs(k, c.get("knobs"))
        if st:
            lib.jitkcKnobsDestroy(kn)
            lib.jitkcKernelDestroy(k)
            report(cid, st, msg, "knobs")
            continue
        d = ctypes.c_void_p()
        lib.jitkcCheck(k, kn, B.enc(c["target"]), ctypes.byref(d))
        api.take_diag(d)
        st, a, msg = api.compile(ctx, k, kn, c["target"], c.get("fusion"))
        where = "compile"
        if st == 0:
            exercise(a, random.Random(c["md_seed"]), c.get("md_mutate"))
            lib.jitkcArtifactDestroy(a)
            where = "artifact"
        lib.jitkcKnobsDestroy(kn)
        lib.jitkcKernelDestroy(k)
        report(cid, st, msg, where)


def _p_args(lib):
    import ctypes

    a = ctypes.c_void_p()
    lib.jitkcArgsCreate(ctypes.byref(a))
    return a


def mutate_metadata(mj, rng):
    """Corrupts a jitkc.artifact/v0 metadata document the way a damaged cache entry might be."""
    m = rng.randrange(10)
    if m == 0:
        return rng.choice(["", "{", "[]", "null", '{"schema": "jitkc.artifact/v0"}'])
    if m == 1 and mj.get("params"):
        p = rng.choice(mj["params"])
        p[rng.choice(["offset", "size"])] = rng.choice(
            [4294967295, 4294967290, 2**40, -1, -8, "x", None, 1 << 31]
        )
    elif m == 2:
        mj.setdefault("launch", {})["workgroup"] = rng.choice(
            [[], [1], ["x"], None, [2**40, 1, 1], [-1, -1, -1], {}]
        )
    elif m == 3:
        mj.setdefault("launch", {})["grid"] = rng.choice(
            [
                [],
                ["1/0", "1", "1"],
                [1, 2, 3],
                ["(" * 10000, "1", "1"],
                ["9223372036854775807 * 4", "1", "1"],
                None,
            ]
        )
    elif m == 4:
        mj.setdefault("launch", {})["dynamic_lds"] = rng.choice(
            ["1 << 2", "-5", "x", 5, None, "9223372036854775807"]
        )
    elif m == 5 and mj.get("params"):
        rng.choice(mj["params"])["type"] = rng.choice(TYPE_STRINGS)
    elif m == 6:
        mj["kernarg_size"] = rng.choice([0, -1, 2**40, "x", 1 << 31])
    elif m == 7:
        mj["knobs"] = rng.choice([[], {"a": None}, {"a": 1.5}, {"a": [1]}, "x"])
    elif m == 8:
        mj["applicability"] = rng.choice([["1/0"], [5], "x", [None], ["nope > 1"]])
    else:
        mj["target"] = rng.choice(["", "gfx9999", 5, None])
        mj.setdefault("resources", {})["lds_bytes"] = rng.choice([-1, 2**40, "x"])
    return mj


def run_api_case(api, ctx, name):
    import ctypes
    import jitkc_ctypes as B

    lib = api.lib
    P = ctypes.c_void_p
    d = P()
    vecadd = os.path.join(ROOT, "tests", "kernels", "vadd", "vadd.jitkcd.json")
    if name == "null_everything":
        for f, args in [
            ("jitkcContextCreate", (None, None)),
            ("jitkcKernelLoad", (None, None, None, None, None)),
            ("jitkcKernelLoadFile", (None, None, None, None)),
            ("jitkcKnobsCreate", (None, None)),
            ("jitkcKnobsSetJson", (None, None, None)),
            ("jitkcKnobsSetInt", (None, None, 0, None)),
            ("jitkcKnobsSetEnum", (None, None, None, None)),
            ("jitkcCheck", (None, None, None, None)),
            ("jitkcCompile", (None, None, None, None, None, None, None)),
            ("jitkcArtifactCodeObject", (None, None, None)),
            ("jitkcArtifactLoad", (None, 0, None, None, None)),
            ("jitkcArgsCreate", (None,)),
            ("jitkcArgsSetInt", (None, None, 0)),
            ("jitkcArgsSetPtr", (None, None, None)),
            ("jitkcArtifactCheckArgs", (None, None, None)),
            ("jitkcKernelCheckArgs", (None, None, None, None, None)),
            ("jitkcArtifactPackKernargs", (None, None, None, 0, None, None)),
            ("jitkcArtifactLaunchDims", (None, None, None, None, None, None)),
        ]:
            st = getattr(lib, f)(*args)
            if st == 0:
                return 7, f + " accepted NULLs"
        for f in [
            "jitkcKernelDestroy",
            "jitkcKnobsDestroy",
            "jitkcArtifactDestroy",
            "jitkcArgsDestroy",
            "jitkcDiagDestroy",
            "jitkcContextDestroy",
        ]:
            getattr(lib, f)(None)
        lib.jitkcKernelName(None)
        lib.jitkcKernelSchemaJson(None)
        lib.jitkcArtifactSymbol(None)
        lib.jitkcArtifactMetadataJson(None)
        lib.jitkcArtifactKey(None)
        lib.jitkcArtifactText(None, None)
        lib.jitkcDiagMessage(None)
        lib.jitkcTargetFactsJson(None)
        lib.jitkcStatusString(99)
        return 1, "all NULL calls rejected"
    st, k, msg = api.kernel_file(ctx, vecadd)
    if st:
        return st, msg
    _, kn, _ = api.knobs(k)
    try:
        if name == "knobs_null_enum":
            st = lib.jitkcKnobsSetEnum(kn, b"dtype", None, ctypes.byref(d))
            return st, api.take_diag(d)
        if name == "load_file_dir":
            st, _, m = api.kernel_file(ctx, ROOT)
            return st, m
        if name == "load_file_missing":
            st, _, m = api.kernel_file(ctx, "/nonexistent/x.jitkcd.json")
            return st, m
        if name == "load_file_devzero_kernel":
            import tempfile

            t = tempfile.mkdtemp(prefix="jitkc-robust-")
            p = os.path.join(t, "z.jitkcd.json")
            open(p, "w", newline="\n").write(
                json.dumps(
                    {
                        "schema": "jitkc.descriptor/v0",
                        "name": "z",
                        "kernel": "/dev/null",
                    }
                )
            )
            st, _, m = api.kernel_file(ctx, p)
            return st, m
        if name == "schema_huge_enumeration":
            desc = json.dumps(
                {
                    "schema": "jitkc.descriptor/v0",
                    "name": "vadd",
                    "knobs": [
                        {
                            "name": "k",
                            "type": "int",
                            "range": [1, 2**62],
                            "pow2": True,
                            "default": 1,
                        }
                    ],
                }
            )
            st, k2, m = api.kernel(
                ctx,
                desc,
                open(
                    os.path.join(ROOT, "tests", "kernels", "vadd", "vadd.jitkc")
                ).read(),
            )
            if st == 0:
                lib.jitkcKernelSchemaJson(k2)
                lib.jitkcKernelDestroy(k2)
            return st, m or "loaded"
        if name == "compile_short_opts":
            o = B.CompileOptions(
                4, 7, b"{"
            )  # structSize too small to reach emit/fusionJson
            a = P()
            st = lib.jitkcCompile(
                ctx,
                k,
                kn,
                b"gfx1151",
                ctypes.byref(o),
                ctypes.byref(a),
                ctypes.byref(d),
            )
            if st == 0:
                lib.jitkcArtifactDestroy(a)
            return st, api.take_diag(d) or "ok"
        st, a, m = api.compile(ctx, k, kn, "gfx1151")
        if st:
            return st, m
        co = api.code_object(a)
        mj = json.loads(api.metadata(a))
        args = _p_args(lib)
        for p in mj["params"]:
            if p["type"].startswith("ptr"):
                lib.jitkcArgsSetPtr(args, p["name"].encode(), P(16))
            else:
                lib.jitkcArgsSetInt(args, p["name"].encode(), 100)

        def load_md(doc):
            a2 = P()
            s = lib.jitkcArtifactLoad(
                co, len(co), doc.encode(), ctypes.byref(a2), ctypes.byref(d)
            )
            return s, a2, api.take_diag(d)

        if name == "artifact_load_garbage":
            for doc in [
                "",
                "x",
                "[]",
                "{}",
                '{"schema": "jitkc.artifact/v0", "params": 5}',
                '{"schema": "jitkc.artifact/v0", "launch": []}',
            ]:
                s, a2, m = load_md(doc)
                if s == 0:
                    lib.jitkcArtifactDestroy(a2)
            return 1, "garbage metadata handled"
        if name == "artifact_load_bad_offsets":
            for off, size in [
                (4294967295, 8),
                (4294967290, 8),
                (60, 4),
                (1 << 31, 1 << 31),
            ]:
                mj2 = copy.deepcopy(mj)
                mj2["params"][0]["offset"] = off
                mj2["params"][0]["size"] = size
                s, a2, m = load_md(json.dumps(mj2))
                if s == 0:
                    n = ctypes.c_size_t()
                    s1 = lib.jitkcArtifactPackKernargs(
                        a2, args, None, 0, ctypes.byref(n), ctypes.byref(d)
                    )
                    api.take_diag(d)
                    if s1 == 0 and n.value < (1 << 24):
                        buf = ctypes.create_string_buffer(max(n.value, 1))
                        lib.jitkcArtifactPackKernargs(
                            a2, args, buf, n.value, ctypes.byref(n), ctypes.byref(d)
                        )
                        api.take_diag(d)
                    lib.jitkcArtifactDestroy(a2)
            return 1, "bad offsets handled"
        if name == "artifact_load_wrong_types":
            for mut in [
                ("kernarg_size", "x"),
                ("kernarg_size", -1),
                ("params", [{"name": 5}]),
                (
                    "params",
                    [{"name": "a", "type": "ptr<f32,global>", "offset": -1, "size": 8}],
                ),
                ("launch", {"workgroup": [1]}),
                ("launch", {"workgroup": "x"}),
                ("launch", {"grid": [1, 2, 3]}),
                ("knobs", {"a": 1.5}),
                ("knobs", {"a": None}),
                ("applicability", [1]),
            ]:
                mj2 = copy.deepcopy(mj)
                mj2[mut[0]] = mut[1]
                s, a2, m = load_md(json.dumps(mj2))
                if s == 0:
                    g = (ctypes.c_uint32 * 3)()
                    b = (ctypes.c_uint32 * 3)()
                    lib.jitkcArtifactLaunchDims(a2, args, g, b, None, ctypes.byref(d))
                    api.take_diag(d)
                    lib.jitkcArtifactDestroy(a2)
            return 1, "wrong types handled"
        if name == "artifact_load_short_struct":
            s, a2, m = load_md(json.dumps({"schema": "jitkc.artifact/v0"}))
            if s == 0:
                g = (ctypes.c_uint32 * 3)()
                b = (ctypes.c_uint32 * 3)()
                lib.jitkcArtifactLaunchDims(a2, args, g, b, None, ctypes.byref(d))
                api.take_diag(d)
                n = ctypes.c_size_t()
                lib.jitkcArtifactPackKernargs(
                    a2, args, None, 0, ctypes.byref(n), ctypes.byref(d)
                )
                api.take_diag(d)
                lib.jitkcArtifactDestroy(a2)
            return 1, "short metadata handled"
        if name == "pack_small_buffer":
            n = ctypes.c_size_t()
            buf = ctypes.create_string_buffer(4)
            s = lib.jitkcArtifactPackKernargs(
                a, args, buf, 4, ctypes.byref(n), ctypes.byref(d)
            )
            return s, api.take_diag(d)
        if name == "launch_dims_overflow":
            lib.jitkcArgsSetInt(args, b"n", 2**63 - 1)
            g = (ctypes.c_uint32 * 3)()
            b = (ctypes.c_uint32 * 3)()
            s = lib.jitkcArtifactLaunchDims(a, args, g, b, None, ctypes.byref(d))
            return s, api.take_diag(d) or "grid %d" % g[0]
        if name == "check_args_types":
            lib.jitkcArgsSetFloat(args, b"n", 1.5)
            s = lib.jitkcArtifactCheckArgs(a, args, ctypes.byref(d))
            return s, api.take_diag(d)
        return 7, "unknown api case"
    finally:
        lib.jitkcKnobsDestroy(kn)
        lib.jitkcKernelDestroy(k)


# --------------------------------------------------------------------------------------------- harness


class Worker:
    def __init__(self, build):
        def pre():
            os.nice(10)
            if "asan" not in os.environ.get(
                "LD_PRELOAD", ""
            ):  # ASan reserves terabytes of shadow address space
                resource.setrlimit(
                    resource.RLIMIT_AS, (WORKER_AS_LIMIT, WORKER_AS_LIMIT)
                )
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        self.p = subprocess.Popen(
            [sys.executable, "-I", os.path.abspath(__file__), "--child", build],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=pre,
            bufsize=0,
        )
        self.buf = b""
        self.errbuf = collections.deque(maxlen=60)

    def _drain_err(self):
        while True:
            r, _, _ = select.select([self.p.stderr], [], [], 0)
            if not r:
                return
            chunk = os.read(self.p.stderr.fileno(), 65536)
            if not chunk:
                return
            for l in chunk.decode("utf-8", "replace").splitlines():
                self.errbuf.append(l[:300])

    def run(self, case, timeout):
        """Returns (cls, status, where, msg, stderr_tail)."""
        self.errbuf.clear()
        try:
            self.p.stdin.write((json.dumps(case) + "\n").encode())
        except BrokenPipeError:
            return self._dead()
        deadline = time.time() + timeout
        while True:
            line = self._line(deadline)
            if line is None:
                if self.p.poll() is not None:
                    return self._dead()
                self.p.kill()
                self.p.wait()
                self._drain_err()
                return (
                    "hang",
                    None,
                    "",
                    "no result within %ss" % timeout,
                    list(self.errbuf),
                )
            if line.startswith("@@E"):
                _, cid, st, where, msg = line.split(" ", 4)
                st = int(st)
                msg = json.loads(msg)
                self._drain_err()
                if st == 0:
                    return "ok", st, where, msg, []
                if st == 7:
                    return "internal", st, where, msg, list(self.errbuf)
                return (
                    failure_class(msg) or ("diagnosed" if msg.strip() else "nodiag"),
                    st,
                    where,
                    msg,
                    list(self.errbuf),
                )

    def _line(self, deadline):
        while b"\n" not in self.buf:
            rem = deadline - time.time()
            if rem <= 0:
                return None
            r, _, _ = select.select([self.p.stdout, self.p.stderr], [], [], rem)
            if self.p.stderr in r:
                chunk = os.read(self.p.stderr.fileno(), 65536)
                for l in chunk.decode("utf-8", "replace").splitlines():
                    self.errbuf.append(l[:300])
            if self.p.stdout in r:
                chunk = os.read(self.p.stdout.fileno(), 65536)
                if not chunk:
                    return None
                self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line.decode("utf-8", "replace")

    def _dead(self):
        self.p.wait()
        self._drain_err()
        rc = self.p.returncode
        sig = -rc if rc < 0 else 0
        how = ("signal %s" % signal.Signals(sig).name) if sig else "exit %d" % rc
        return "crash", None, "", how, list(self.errbuf)

    def alive(self):
        return self.p.poll() is None

    def close(self):
        if self.alive():
            self.p.stdin.close()
            try:
                self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        for f in (self.p.stdin, self.p.stdout, self.p.stderr):
            if f is not None and not f.closed:
                f.close()

    def restart(self, build):
        """A fresh child, after closing this one's process and pipes (a crash class also covers a contained
        worker failure, where the child is still alive: replacing it without closing leaks its pipes).
        """
        self.close()
        return Worker(build)


MATRIX_TARGETS = [
    "gfx90a",
    "gfx942",
    "gfx950",
    "gfx1030",
    "gfx1100",
    "gfx1151",
    "gfx1201",
    "gfx1250",
    "gfx11-generic",
    "gfx12-generic",
    "gfx906",
    "gfx908",
    "gfx9-4-generic",
    "gfx1031",
    "gfx1032",
    "gfx1033",
    "gfx1034",
    "gfx1035",
    "gfx1036",
]


def intrinsic_matrix(a, seeds):
    """Compiles each target-sensitive snippet on every target class in a crash-safe worker.
    Prints one row per snippet: '.' ok, 'd' diagnosed, 'F' caught LLVM fatal error (a BIR check is
    missing), 'C' crash, 'H' hang."""
    va = next(s for s in seeds if s["name"] == "vadd")
    if a.probes:
        # one probe per intrinsic form (tests/robust/intrinsic_probes.py), results sunk to memory
        probes = json.load(
            open(
                os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "intrinsic_probes.json"
                )
            )
        )
        if a.probe_names:
            want = set(open(a.probe_names).read().split())
            probes = [p for p in probes if p["name"] in want]
        return run_matrix(a, va, [(p["name"], p["snippet"]) for p in probes])
    snips = [
        s
        for s in LUA_SNIPPETS
        if any(
            t in s
            for t in (
                "intrinsic(",
                "atomic",
                "fn_attr",
                "llvm_option",
                "lds(",
                "splat",
                "fence(",
                "wait{",
                "barrier(",
                "asm(",
                "shuffle",
                "fcmp",
                "trunc",
                "alias",
                "repeat_until",
                "while_",
                "break_",
                "continue_",
                "order",
            )
        )
    ]
    return run_matrix(a, va, [(None, sn) for sn in snips])


def failure_class(msg):
    """The class of a diagnostic that reports an infrastructure failure, not a diagnosis of the input: compiles run
    in jitkc-worker, so a crash there (an LLVM crash included) or a worker that never started comes back as a
    status with a message. None for a real diagnostic. Every mode (random fuzzing, --regressions,
    --intrinsic-matrix) classifies through this, so none of them can file a crash as "diagnosed".
    """
    if msg.startswith(
        ("compile worker: crash", "compile worker: abort", "JIT unavailable")
    ):
        return "crash"
    if msg.startswith("compile worker: timeout"):
        return "hang"
    if "LLVM rejected the kernel with a fatal error" in msg:
        return "crash"
    return None


def run_matrix(a, va, items):
    """items: (name or None, snippet). One row per snippet; --matrix-json writes {snippet: {target: class}}."""
    worker = Worker(a.build)
    bad = 0
    table = {}
    print(
        "%-10s %s"
        % (
            "".join(
                t[3:5] if not t.endswith("generic") else "g" + t[3:5]
                for t in MATRIX_TARGETS
            ),
            "",
        )
    )
    for i, (pname, sn) in enumerate(items):
        row = ""
        for t in MATRIX_TARGETS:
            case = {
                "id": i,
                "desc": va["desc"],
                "kernel": va["kernel"].replace("code:\n", "code:\n  " + sn + "\n", 1),
                "target": t,
                "knobs": None,
                "fusion": None,
                "md_seed": 0,
                "md_mutate": False,
                "what": [sn],
            }
            if not worker.alive():
                worker = worker.restart(a.build)
            cls, st, where, msg, err = worker.run(case, a.timeout)
            if cls in ("crash", "hang"):
                worker = worker.restart(a.build)
                print(
                    "    %s on %s: %s | %s" % (cls, t, msg, " / ".join(err[-4:])[:600])
                )
            c = {
                "ok": ".",
                "diagnosed": "d",
                "nodiag": "n",
                "internal": "i",
                "crash": "C",
                "hang": "H",
            }[cls]
            if "LLVM rejected the kernel with a fatal error" in msg:
                c = "F"  # (failure_class: a crash) a caught fatal error, shown apart
            row += c
            table.setdefault(pname or sn, {})[t] = {"class": c, "msg": msg[:300]}
        if any(c in row for c in "FCHni"):
            bad += 1
        print(
            "%s %s %s"
            % (
                row,
                "  " if not any(c in row for c in "FCHni") else "<-",
                (pname or sn)[:140],
            )
        )
        sys.stdout.flush()
    worker.close()
    if a.matrix_json:
        json.dump(
            {"targets": MATRIX_TARGETS, "rows": table},
            open(a.matrix_json, "w", newline="\n"),
            indent=1,
        )
    print(
        "%d snippets, %d with a crash, hang or caught fatal error" % (len(items), bad)
    )
    if a.matrix_baseline:
        rows = {
            k: "".join(v[t]["class"] for t in MATRIX_TARGETS) for k, v in table.items()
        }
        if a.write_baseline:
            json.dump(
                {
                    "schema": "jitkc.intrinsic-matrix/v0",
                    "doc": "fuzz.py --intrinsic-matrix classes per snippet, one character per target in "
                    "`targets` order (. compiles, d diagnosed). Regenerate on purpose only: "
                    "fuzz.py BUILD --intrinsic-matrix --matrix-baseline <this file> --write-baseline",
                    "targets": MATRIX_TARGETS,
                    "rows": rows,
                },
                open(a.matrix_baseline, "w", newline="\n"),
                indent=1,
                sort_keys=True,
            )
            open(a.matrix_baseline, "a", newline="\n").write("\n")
            print("wrote %d rows to %s" % (len(rows), a.matrix_baseline))
        else:
            bad += matrix_vs_baseline(rows, json.load(open(a.matrix_baseline)))
    return 1 if bad else 0


def matrix_vs_baseline(rows, base):
    """Failures against the recorded matrix: a cell that compiled (.) and no longer does, a snippet or target the
    baseline has and this run does not, or one this run has and the baseline does not. A cell that now compiles
    where the baseline has a diagnostic is reported, not failed (regenerate the baseline).
    """
    fails, better = [], []
    if base.get("targets") != MATRIX_TARGETS:
        fails.append("targets %s, baseline %s" % (MATRIX_TARGETS, base.get("targets")))
    else:
        for k in sorted(set(base["rows"]) | set(rows)):
            if k not in rows:
                fails.append("%s: in the baseline, not in this run" % k[:120])
                continue
            if k not in base["rows"]:
                fails.append("%s: not in the baseline (%s)" % (k[:120], rows[k]))
                continue
            for t, was, now in zip(MATRIX_TARGETS, base["rows"][k], rows[k]):
                if was == "." and now != ".":
                    fails.append(
                        "%s on %s: compiled in the baseline, now %s" % (k[:120], t, now)
                    )
                elif was != now and now == ".":
                    better.append("%s on %s: %s -> ." % (k[:120], t, was))
    for line in better:
        print("NOTE (now compiles; regenerate the baseline): " + line)
    for line in fails:
        print("BASELINE " + line)
    print(
        "baseline: %d rows, %d failures, %d cells that now compile"
        % (len(base.get("rows", {})), len(fails), len(better))
    )
    return len(fails)


def signature(cls, msg, err):
    tail = [l for l in err if l.strip()][-3:]
    return cls + " | " + msg[:60] + " | " + " / ".join(t[:100] for t in tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("build")
    ap.add_argument(
        "--child",
        action="store_true",
        help="internal: the child process that runs the cases",
    )
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--cases", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=10)
    ap.add_argument(
        "--out",
        default="",
        help="where crashing / hanging inputs go (default <build-dir>/robust-fuzz)",
    )
    ap.add_argument("--replay", nargs="*")
    ap.add_argument(
        "--regressions",
        action="store_true",
        help="run tests/robust/regressions/*.json only",
    )
    ap.add_argument("--no-api", action="store_true")
    ap.add_argument(
        "--probe-names",
        help="--probes: only the probes named in this file (whitespace-separated)",
    )
    ap.add_argument(
        "--probes",
        action="store_true",
        help="--intrinsic-matrix over tests/robust/intrinsic_probes.json",
    )
    ap.add_argument(
        "--matrix-json",
        help="--intrinsic-matrix: write {snippet: {target: class, msg}} here",
    )
    ap.add_argument(
        "--matrix-baseline",
        help="--intrinsic-matrix: compare the classes with this recorded matrix (fail where a cell that "
        "compiled no longer does)",
    )
    ap.add_argument(
        "--write-baseline",
        action="store_true",
        help="--matrix-baseline: write the file instead of comparing",
    )
    ap.add_argument(
        "--corpus",
        nargs="*",
        default=[],
        help="kernel trees to mutate besides tests/kernels",
    )
    ap.add_argument(
        "--intrinsic-matrix",
        action="store_true",
        help="every intrinsic/atomic/fn_attr snippet x every target class; must never crash",
    )
    a = ap.parse_args()
    if a.child:
        return worker_main(a.build)
    a.out = a.out or os.path.join(a.build, "robust-fuzz")
    os.makedirs(a.out, exist_ok=True)
    seeds = load_corpus(a.corpus)
    rng = random.Random(a.seed)

    if a.intrinsic_matrix:
        return intrinsic_matrix(a, seeds)
    if a.replay is not None or a.regressions:
        files = a.replay or []
        if a.regressions:
            rdir = os.path.join(HERE, "regressions")
            files += sorted(
                os.path.join(rdir, f) for f in os.listdir(rdir) if f.endswith(".json")
            )
        cases = []
        for f in files:
            c = json.load(open(f))
            c["_file"] = os.path.basename(f)
            cases.append(c)
        if not cases:
            print("fuzz: no regression or replay input to run")
            return 1
        gen = iter(cases)
    else:

        def g():
            if not a.no_api:
                yield from api_misuse_cases()
            for i in range(a.cases):
                yield make_case(i, seeds, rng)

        gen = g()

    counts = collections.Counter()
    by_where = collections.Counter()
    findings = collections.OrderedDict()
    worker = Worker(a.build)
    t0 = time.time()
    n = 0
    bad = 0
    for case in gen:
        if a.replay is None and not a.regressions and time.time() - t0 > a.seconds:
            break
        if not worker.alive():
            worker = worker.restart(a.build)
        # A regression input may carry its own timeout: two inputs (a large spilling GEMM and a large
        # unrolled kernel) compile successfully but take longer than a fuzz case.
        cls, st, where, msg, err = worker.run(
            case, max(a.timeout, case.get("timeout", 0))
        )
        # (Worker.run classifies a worker crash, timeout or start failure, and an LLVM fatal error the codegen
        # stage catches, as crash / hang: failure_class.)
        n += 1
        counts[cls] += 1
        by_where[where] += 1
        expect = case.get("expect")
        if expect and cls not in expect:
            bad += 1
            print(
                "REGRESSION %s: got %s (%s), expected %s"
                % (case.get("_file", case["id"]), cls, msg[:200], expect)
            )
        elif case.get("_file"):
            print("%-40s %-10s %s" % (case["_file"], cls, msg[:100].replace("\n", " ")))
        if cls in ("crash", "hang", "nodiag", "internal"):
            sig = signature(cls, msg, err)
            if cls == "hang" or not [
                l for l in err if l.strip()
            ]:  # no stderr to tell them apart: key on the mutation
                sig += " | " + ",".join(case.get("what", [case.get("api", "")]))[:60]
            if sig not in findings:
                findings[sig] = case["id"]
                path = os.path.join(a.out, "%s-%s.json" % (cls, case["id"]))
                c2 = dict(case)
                c2["result"] = {"class": cls, "msg": msg, "stderr": err[-20:]}
                json.dump(c2, open(path, "w", newline="\n"), indent=1)
                print(
                    "[%6.0fs] %-8s case %s (%s): %s\n          %s"
                    % (
                        time.time() - t0,
                        cls.upper(),
                        case["id"],
                        ",".join(case.get("what", [case.get("api", "")]))[:120],
                        msg[:160].replace("\n", " "),
                        " / ".join(err[-3:])[:300],
                    )
                )
                sys.stdout.flush()
            if cls in ("crash", "hang"):
                worker = worker.restart(a.build)
        if n % 250 == 0:
            print("[%6.0fs] %d cases: %s" % (time.time() - t0, n, dict(counts)))
            sys.stdout.flush()
    worker.close()
    dt = time.time() - t0
    print(
        "\n%d cases in %.0f s (%.1f/s): %s" % (n, dt, n / max(dt, 1e-9), dict(counts))
    )
    print("stage reached: %s" % dict(by_where))
    print("distinct findings: %d (inputs in %s)" % (len(findings), a.out))
    for s, cid in findings.items():
        print("  case %-6s %s" % (cid, s[:250]))
    if a.regressions or a.replay is not None:
        return 1 if bad else 0
    return 1 if (counts["crash"] or counts["hang"] or counts["nodiag"]) else 0


if __name__ == "__main__":
    sys.exit(main())
