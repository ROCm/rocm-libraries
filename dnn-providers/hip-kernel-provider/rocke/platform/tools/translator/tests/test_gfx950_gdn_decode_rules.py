# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Repeating translator rules added for gfx950 gdn_decode:
optional string returns (str | None -> std::optional<std::string> + py::keep shim),
walrus operator (NamedExpr :=), static type(x) is T & numbers.Integral/Real checks,
@classmethod calls, private @dataclass construction with Optional container defaults
and **record unpacking, @contextmanager functions with yield, zero-arg value-capture
lambdas, functools.partial, module functions as std::function values, TemporalHint
and rocke_mem_opts_t (_ex loads/stores), io/grid/spec/warp_shuffle_xor_quad adapters,
reversed(), slice(), pydict.items() + dict ** unpacking, zip/add over std::variant,
straight-line rebinding, and reassigned struct parameters by value.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys

import pytest
from trtest import ROCKE, TR, overlay_root, platform_probe, strip_holes

PROBE = """\
import math
import numbers
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import Iterator, Optional, Tuple

from rocke.core.ir import F32, IRBuilder, PtrType, TemporalHint, Value
from rocke.helpers.grid import NUM_XCDS_GFX950, xcd_remap
from rocke.helpers.io import (
    load_scalar_as_f32,
    load_vec_as_f32,
    pack_f32_to,
    store_scalar_from_f32,
    store_vec,
)
from rocke.helpers.reduction import tree_reduce
from rocke.helpers.spec import bool_flag_reason, ceil_div_grid, kernel_name_join

_TOKENS = {"first": "rlf", "late": "rll"}
_TEMPORAL = {"default": TemporalHint.DEFAULT, "streaming": TemporalHint.STREAMING}


def probe_opt_str_error(n: int) -> str | None:
    if n <= 0:
        return f"n must be positive, got {n}"
    return None


def probe_type_and_walrus(flag: bool, n: int, x: float, s: str) -> str | None:
    if (_why := bool_flag_reason("flag", flag)) is not None:
        return _why
    for _f in ("n",):
        _v = n
        if isinstance(_v, bool) or not isinstance(_v, numbers.Integral):
            return f"{_f} bad"
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        return f"bad real {x}"
    if not (type(s) is str and s in ("auto", "first", "late")):
        return f"bad str {s!r}"
    if not math.isfinite(x):
        return f"non-finite {x}"
    return None


@dataclass(frozen=True)
class _Cfg:
    n: int
    opt_vals: Optional[list] = None

    @classmethod
    def of(cls, n: int) -> "_Cfg":
        return cls(n=n)


def _make_cfg(b: IRBuilder, n: int) -> _Cfg:
    c = _Cfg.of(n)
    extra = {}
    if n > 1:
        extra["opt_vals"] = [b.const_f32(1.0)]
    return _Cfg(c.n, **extra)


def _reassigned_cfg(c: _Cfg, b: IRBuilder) -> _Cfg:
    c = replace(c, opt_vals=[b.const_f32(0.0)])
    return c


def probe_classmethod_record_and_replace(b: IRBuilder, n: int) -> int:
    c = _make_cfg(b, n)
    c2 = _reassigned_cfg(c, b)
    return c2.n


def _act_a(b: IRBuilder, x: Value) -> Value:
    return b.fneg(x)


def _act_b(b: IRBuilder, x: Value) -> Value:
    return b.fadd(x, b.const_f32(1.0))


def _pick_act(use_a: bool):
    return _act_a if use_a else _act_b


def _apply_thunk(b: IRBuilder, g: Value, thunk) -> Value:
    return b.fadd(g, thunk())


def probe_callables_and_partial(b: IRBuilder, x: Value, use_a: bool) -> Value:
    act = _pick_act(use_a)
    y = act(b, x)
    z = _apply_thunk(b, y, lambda v=y: b.fmul(v, b.const_f32(2.0)))
    red = partial(tree_reduce, b, b.fadd)
    return red([y, z])


@contextmanager
def _guarded(b: IRBuilder, cond: Value) -> Iterator[Value]:
    with b.scf_if(cond):
        yield b.const_f32(1.0)


def probe_contextmanager_and_adapters(
    b: IRBuilder, ptr: Value, idx: Value, cond: Value, hint: str
) -> Value:
    remapped = xcd_remap(
        b,
        b.block_id_x(),
        num_wgs=b.const_i32(64),
        num_xcds=NUM_XCDS_GFX950,
        mode="contiguous",
    )
    vals = load_vec_as_f32(
        b, ptr, idx, dtype="bf16", n=4, temporal_hint=_TEMPORAL[hint]
    )
    packed = pack_f32_to(b, vals, dtype="bf16")
    store_vec(b, ptr, idx, packed, n=4, temporal_hint=_TEMPORAL[hint])
    s = load_scalar_as_f32(b, ptr, remapped, dtype="bf16")
    s = b.warp_shuffle_xor_quad(s, 1)
    with _guarded(b, cond) as one:
        store_scalar_from_f32(b, ptr, idx, b.fadd(s, one), dtype="bf16")
    return s


def _rev_slice_variant(b: IRBuilder, xs: list[Value], ys, mode: bool) -> list[Value]:
    if mode:
        xs = [b.fadd(x, b.const_f32(math.sqrt(4.0))) for x in reversed(xs)]
    sl = slice(0, 2)
    return [b.fmul(a, c) for a, c in zip(xs[sl], ys)]


def probe_reversed_slice_and_variant(b: IRBuilder, x: Value, mode: bool) -> Value:
    xs = [x, b.const_f32(1.0), b.const_f32(2.0)]
    if mode:
        ys = [x, x]
    else:
        ys = x
    out = _rev_slice_variant(b, xs, ys, mode)
    return out[0]


def probe_dict_star_kernel_name(order: str) -> str:
    return kernel_name_join(
        "probe_gdn",
        "k",
        flags={
            "a": True,
            **{tok: order == k for k, tok in _TOKENS.items()},
        },
    )


def probe_ceil_div_grid_adapter(batch: int) -> Tuple[int, int, int]:
    return ceil_div_grid((batch * 4, 1))


def _vec_param_varkw(b: IRBuilder, **access) -> Value:
    return b.param("p", PtrType(F32, "global"), noalias=True, **access, align=16)


def probe_call_vec_param(b: IRBuilder) -> Value:
    return _vec_param_varkw(b, readonly=True)


__all__ = [
    "BatchedTranspose2DSpec",
    "is_valid_spec",
    "build_batched_transpose2d",
    "batched_transpose2d_grid",
    "probe_opt_str_error",
    "probe_type_and_walrus",
    "probe_classmethod_record_and_replace",
    "probe_callables_and_partial",
    "probe_contextmanager_and_adapters",
    "probe_reversed_slice_and_variant",
    "probe_dict_star_kernel_name",
    "probe_ceil_div_grid_adapter",
    "probe_call_vec_param",
]
"""


def _run(env, abi_dir, out_cpp=None):
    p = subprocess.run(
        [sys.executable, "-m", "tr.abi", "batched_transpose", "--header", str(abi_dir)],
        cwd=TR,
        env=env,
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    cmd = [
        sys.executable,
        "-m",
        "tr.translate",
        "batched_transpose",
        "--abi",
        str(abi_dir),
    ]
    cmd += ["--out", str(out_cpp)] if out_cpp else ["--analyze"]
    p2 = subprocess.run(cmd, cwd=TR, env=env, capture_output=True, text=True)
    return p2.stdout + p2.stderr


@pytest.fixture(scope="module")
def probe(tmp_path_factory, clang_format):
    root = tmp_path_factory.mktemp("gfx950_gdn_decode_rules")
    extra_facts = {
        "funcs": {
            "probe_opt_str_error": {
                "args": ["n"],
                "params": {"n": ["int"]},
                "return": ["None", "str"],
                "calls": 2,
            },
            "probe_type_and_walrus": {
                "args": ["flag", "n", "x", "s"],
                "params": {
                    "flag": ["bool"],
                    "n": ["int"],
                    "x": ["float"],
                    "s": ["str"],
                },
                "return": ["None", "str"],
                "calls": 2,
            },
            "_Cfg.of": {
                "args": ["cls", "n"],
                "params": {"cls": ["type"], "n": ["int"]},
                "return": ["_Cfg"],
                "calls": 1,
            },
            "_pick_act": {
                "args": ["use_a"],
                "params": {"use_a": ["bool"]},
                "return": ["callable"],
                "calls": 2,
            },
            "_apply_thunk": {
                "args": ["b", "g", "thunk"],
                "params": {"b": ["IRBuilder"], "g": ["Value"], "thunk": ["callable"]},
                "return": ["Value"],
                "calls": 1,
            },
            "_guarded": {
                "args": ["b", "cond"],
                "params": {"b": ["IRBuilder"], "cond": ["Value"]},
                "return": ["None", "Value"],
                "calls": 1,
            },
            "_rev_slice_variant": {
                "args": ["b", "xs", "ys", "mode"],
                "params": {
                    "b": ["IRBuilder"],
                    "xs": ["list[Value]"],
                    "ys": ["Value", "list[Value]"],
                    "mode": ["bool"],
                },
                "return": ["list[Value]"],
                "calls": 2,
            },
            "_reassigned_cfg": {
                "args": ["c", "b"],
                "params": {"c": ["_Cfg"], "b": ["IRBuilder"]},
                "return": ["_Cfg"],
                "calls": 1,
            },
        },
        "attrs": {
            "_Cfg": {"n": ["int"], "opt_vals": ["None", "list[Value]"]},
        },
    }
    env = platform_probe(root, PROBE)
    probe_py = (
        root / "python" / "rocke" / "instances" / "common" / "batched_transpose.py"
    ).read_text()
    ov = overlay_root(
        root / "ov",
        {"platform/python/rocke/instances/common/batched_transpose.py": probe_py},
    )
    mine = subprocess.run(
        [sys.executable, "tools/mine_maps.py", "--rocke", str(ov)]
        + ["--out", str(root / "maps"), "--only", "sigmap", "--only", "twin_map"],
        cwd=TR,
        env=env,
        capture_output=True,
        text=True,
    )
    assert mine.returncode == 0, mine.stdout + mine.stderr
    facts_dir = root / "data" / "facts"
    facts_dir.mkdir(parents=True, exist_ok=True)
    (facts_dir / "batched_transpose.json").write_text(json.dumps(extra_facts))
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
        "probe_opt_str_error",
        "probe_type_and_walrus",
        "_Cfg.of",
        "_make_cfg",
        "_reassigned_cfg",
        "probe_classmethod_record_and_replace",
        "_pick_act",
        "_apply_thunk",
        "probe_callables_and_partial",
        "_guarded",
        "probe_contextmanager_and_adapters",
        "_rev_slice_variant",
        "probe_reversed_slice_and_variant",
        "probe_dict_star_kernel_name",
        "probe_ceil_div_grid_adapter",
        "_vec_param_varkw",
        "probe_call_vec_param",
    ],
)
def test_rules_translate_mechanically(probe, name):
    assert re.search(rf"^translated +{re.escape(name)}$", probe[0], re.M), probe[0]


def test_generated_cpp_compiles_cleanly(probe, tmp_path):
    exe = shutil.which("g++")
    if exe is None:
        pytest.skip("no g++")
    src = tmp_path / "probe.cpp"
    src.write_text(strip_holes(probe[2]))
    p = subprocess.run(
        [
            exe,
            "-std=c++20",
            "-fsyntax-only",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-function",
            "-I",
            str(probe[4]),
            "-isystem",
            str(ROCKE / "platform" / "cpp" / "include"),
            "-I",
            str(TR / "tr" / "prelude"),
            str(src),
        ],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr
