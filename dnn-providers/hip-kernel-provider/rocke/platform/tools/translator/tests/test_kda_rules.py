# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Repeating translator rules added for gfx942 kda_chunkwise:
float constants, None-to-int C sentinels (align=None), varargs *idx forwarding,
kernel_name_join owned string tuples and starred displays, bound-method local
aliases, contextlib.nullcontext, chained attribute assignment, nonlocal +
dict.update, int-list kernel attrs, and integer ** (py::ipow).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys

import pytest
from trtest import ROCKE, TR, platform_probe, strip_holes

PROBE = """\
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Tuple

from rocke.core.ir import F32, IRBuilder, Value
from rocke.helpers.spec import kernel_name_join

LOG2E = 1.4426950408889634
EXP2_CLAMP = 126.0
ALLOWED_SIZES = frozenset({32, 16})


@dataclass(frozen=True)
class ProbeSpec:
    chunk: int = 16
    waves_per_eu: int = 2
    name: str = "probe_kda"

    def name_parts(self) -> Tuple[str, ...]:
        parts = (f"c{self.chunk}",)
        if self.waves_per_eu:
            parts += (f"wpe{self.waves_per_eu}",)
        return parts

    def kernel_name(self) -> str:
        parts = (
            *self.name_parts(),
            *((f"wpe{self.waves_per_eu}",) if self.waves_per_eu else ()),
        )
        return kernel_name_join(self.name, *parts)


def probe_global_vn(b: IRBuilder, ptr: Value, idx: Value, val: Value) -> Value:
    v = b.global_load_vN(ptr, idx, F32, 4)
    b.global_store_vN(ptr, idx, val, 4)
    return v


def probe_nullcontext(b: IRBuilder, cond: Value, use_guard: bool) -> None:
    guard = b.scf_if(cond) if use_guard else nullcontext()
    with guard:
        _ = b.const_f32(LOG2E)


def probe_nonlocal_dict(n: int) -> int:
    off = 0

    def take(sz: int) -> int:
        nonlocal off
        o = off
        off += sz
        return o

    lay = {"a": take(n)}
    lay.update({"b": take(n * 2)})
    lay["c"], lay["d"] = take(4), take(8)
    return lay["a"] + lay["b"] + lay["c"] + lay["d"]


def probe_ipow_and_attrs(b: IRBuilder, n: int, wpe: int) -> int:
    b.kernel.attrs["waves_per_eu"] = (wpe, wpe)
    return n ** 2


def probe_chained_and_method_alias(b: IRBuilder, x: Value) -> Value:
    a = c = x
    return b.fadd(a, c)


def probe_star_fixed(a: int, b: int) -> int:
    return a + b


def probe_call_star_fixed(n: int) -> int:
    pair = (n, n + 1)
    return probe_star_fixed(*pair)


def probe_sorted_fstring(n: int) -> str:
    return f"got {n}; have {sorted(ALLOWED_SIZES)}"


def _use_opt_spec(s: ProbeSpec | None) -> int:
    return s.chunk if s is not None else -1


def probe_optional_struct_ptr(flag: bool) -> int:
    s = None
    if flag:
        s = ProbeSpec(chunk=32)
    return _use_opt_spec(s)

__all__ = list(__all__) + ["LOG2E", "EXP2_CLAMP", "ProbeSpec"]
"""


def _run(env, abi, out=None):
    run = None
    for args in (
        ["tr.abi", "batched_transpose", "--header", str(abi)],
        ["tr.translate", "batched_transpose", "--abi", str(abi)]
        + (["--out", str(out)] if out else ["--analyze"]),
    ):
        run = subprocess.run(
            [sys.executable, "-m", *args, "--rocke", str(ROCKE)],
            cwd=TR,
            env=env,
            capture_output=True,
            text=True,
        )
        assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout + run.stderr


@pytest.fixture(scope="module")
def probe(tmp_path_factory, clang_format):
    root = tmp_path_factory.mktemp("kda_rules")
    env = platform_probe(root, PROBE)
    abi = root / "abi"
    (abi / "rocke").mkdir(parents=True)
    out = root / "batched_transpose.cpp"
    _run(env, abi / "rocke", out)
    cpp = out.read_text()
    hdr = (abi / "rocke" / "instance_batched_transpose.h").read_text()
    return _run(env, abi / "rocke"), re.sub(r"\s+", " ", cpp), cpp, hdr, abi


@pytest.mark.parametrize(
    "name",
    [
        "ProbeSpec.name_parts",
        "ProbeSpec.kernel_name",
        "probe_global_vn",
        "probe_nullcontext",
        "probe_nonlocal_dict",
        "probe_ipow_and_attrs",
        "probe_chained_and_method_alias",
        "probe_star_fixed",
        "probe_call_star_fixed",
        "probe_sorted_fstring",
        "probe_optional_struct_ptr",
    ],
)
def test_translates(probe, name):
    assert re.search(rf"^translated +{re.escape(name)}$", probe[0], re.M), probe[0]


def test_float_constants_exported(probe):
    hdr = probe[3]
    assert "LOG2E" in hdr and "1.4426950408889634" in hdr, hdr
    assert "EXP2_CLAMP" in hdr and "126.0" in hdr, hdr


def test_global_vn_align_sentinel(probe):
    assert "rocke_b_global_load_vN(b, ptr, idx, rocke_f32(), 4, 0)" in probe[1]
    assert "rocke_b_global_store_vN(b, ptr, idx, val, 4, 0)" in probe[1]


def test_nullcontext_and_int_list_and_ipow(probe):
    assert "rocke_b_region_enter(b," in probe[1]
    assert "rocke_attr_set_int_list(" in probe[1]
    assert "py::ipow(" in probe[1]
    assert "; have [16, 32]" in probe[1]
    assert "s.has_value() ? &(*s) : nullptr" in probe[1]


def test_source_compiles(probe, tmp_path):
    exe = shutil.which("g++")
    if exe is None:
        pytest.skip("g++ not on PATH")
    src = tmp_path / "probe.cpp"
    src.write_text(strip_holes(probe[2]))
    p = subprocess.run(
        [
            exe,
            "-std=c++17",
            "-fsyntax-only",
            "-Wall",
            "-Werror",
            f"-I{probe[4]}",
            f"-I{ROCKE / 'platform' / 'cpp' / 'include'}",
            f"-I{TR / 'tr' / 'prelude'}",
            str(src),
        ],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr


def test_ipow_rejects_dynamic_and_negative_exponents(tmp_path):
    bad = """\
def probe_ipow_dynamic(n: int, k: int) -> int:
    return n ** k


def probe_ipow_negative(n: int) -> int:
    return n ** -1
"""
    env = platform_probe(tmp_path, bad)
    abi = tmp_path / "abi"
    (abi / "rocke").mkdir(parents=True)
    analyze = _run(env, abi / "rocke")
    assert re.search(
        r"^hole +probe_ipow_dynamic \(.*non-negative constant integer exponent",
        analyze,
        re.M,
    ), analyze
    assert re.search(
        r"^hole +probe_ipow_negative \(.*non-negative constant integer exponent",
        analyze,
        re.M,
    ), analyze


def test_ipow_runtime_semantics(tmp_path):
    exe = shutil.which("g++")
    if exe is None:
        pytest.skip("g++ not on PATH")
    driver = tmp_path / "test_ipow.cpp"
    driver.write_text(
        """\
#include <cassert>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include "rocke_py.hpp"

static bool throws_value_error(int64_t base, int64_t exp)
{
    try
    {
        (void)py::ipow(base, exp);
        return false;
    }
    catch(const ckc::ValueError&)
    {
        return true;
    }
}

int main()
{
    assert(py::ipow(2, 0) == 1);
    assert(py::ipow(0, 0) == 1);
    assert(py::ipow(2, 1) == 2);
    assert(py::ipow(-3, 3) == -27);
    assert(py::ipow(0, 5) == 0);
    assert(py::ipow(1, INT64_MAX) == 1);
    assert(py::ipow(-1, INT64_MAX) == -1);
    assert(py::ipow(-1, 100) == 1);
    /* Boundary powers near INT64_MAX / INT64_MIN (would overflow if squaring on last bit). */
    assert(py::ipow(INT64_MAX, 1) == INT64_MAX);
    assert(py::ipow(INT64_MIN, 1) == INT64_MIN);
    assert(py::ipow(2, 62) == (int64_t{1} << 62));
    assert(py::ipow(-2, 63) == INT64_MIN);
    assert(py::ipow(3037000499LL, 2) == 9223372030926249001LL);
    /* Overflows and negative exponents must throw ckc::ValueError cleanly. */
    assert(throws_value_error(2, 63));
    assert(throws_value_error(2, 64));
    assert(throws_value_error(3037000500LL, 2));
    assert(throws_value_error(INT64_MIN, 2));
    assert(throws_value_error(2, -1));
    assert(throws_value_error(1, -5));
    return 0;
}
"""
    )
    bin_path = tmp_path / "test_ipow"
    comp = subprocess.run(
        [
            exe,
            "-std=c++17",
            "-Wall",
            "-Werror",
            f"-I{ROCKE / 'platform' / 'cpp' / 'include'}",
            f"-I{TR / 'tr' / 'prelude'}",
            str(driver),
            "-o",
            str(bin_path),
        ],
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(bin_path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
