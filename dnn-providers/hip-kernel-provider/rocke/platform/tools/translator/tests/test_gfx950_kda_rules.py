# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Repeating translator rules added for gfx950 kda_chunkwise:
double equality and :g f-string formatting (py::fmt_g), nested dataclass
defaults with non-default field overrides, Optional[std::variant<...>] tag
sets, attribute narrowing (isinstance / is not None), bound IRBuilder methods
as rocke_combine_fn callbacks, explicit local builder forwarding in C twin
calls, starred sequences covering fixed+varargs, and mixed-arity heterogeneous
tuple variants (len / slice / index).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from trtest import ROCKE, TR, overlay_root, platform_probe, strip_holes

sys.path.insert(0, str(TR))
from tr.env import CFunc, CStruct  # noqa: E402
from tr.translate import derived_default  # noqa: E402

PROBE = """\
from dataclasses import dataclass
from typing import Tuple

from rocke.core.ir import IRBuilder, Value
from rocke.helpers.activations import _sigmoid_via_exp2
from rocke.helpers.reduction import butterfly_allreduce
from rocke.helpers.spec import kernel_name_join


@dataclass(frozen=True)
class FloatNameSpec:
    lower_bound: float = -5.0
    name: str = "probe_f"

    def kernel_name(self) -> str:
        parts = [self.name]
        if self.lower_bound != -5.0:
            parts.append(f"lb{self.lower_bound:g}")
        return kernel_name_join(*parts)


class _Holder:
    def __init__(self, b: IRBuilder, off):
        self.b = b
        self.off = off

    def shifted(self, x: Value) -> Value:
        b = self.b
        if isinstance(self.off, int):
            if self.off == 0:
                return x
            return b.add(b.const_i32(self.off), x)
        return b.add(self.off, x)


def probe_local_builder_sigmoid(h: _Holder, x: Value) -> Value:
    b = h.b
    return _sigmoid_via_exp2(b, x)


def probe_reduce_fadd(b: IRBuilder, v: Value) -> Value:
    return butterfly_allreduce(b, v, b.fadd, stages=4)


class _Box:
    def __init__(self, x: int):
        self.x = x


def probe_mixed_arity_tuple(inp) -> int:
    a, b_ = inp[:2]
    extra = inp[2] if len(inp) > 2 else None
    return a + b_ + (extra.x if extra is not None else 0)


def probe_call_mixed_arity(flag: bool) -> int:
    if flag:
        return probe_mixed_arity_tuple((1, 2, _Box(3)))
    return probe_mixed_arity_tuple((4, 5))


def probe_opt_variant(v) -> int:
    if v is not None:
        return 1
    return 0


def probe_call_opt_variant(b: IRBuilder, mode: int) -> int:
    if mode == 0:
        return probe_opt_variant(None)
    if mode == 1:
        return probe_opt_variant(b.const_i32(1))
    return probe_opt_variant(_Box(7))


def probe_use_holder(b: IRBuilder, x: Value, dynamic: bool) -> Value:
    h = _Holder(b, b.const_i32(4) if dynamic else 0)
    return probe_local_builder_sigmoid(h, h.shifted(x))


def _use_opt_box(box) -> int:
    return box.x if box is not None else -1


class _OptHolder:
    def __init__(self, box=None):
        self.box = box


def probe_ptr_to_opt_and_opt_variant_unwrap(flag: bool, b: IRBuilder) -> int:
    h = _OptHolder(_Box(9) if flag else None)
    v = b.const_i32(1) if flag else None
    r = probe_opt_variant(v)
    return _use_opt_box(h.box) + r


__all__ = list(__all__) + ["FloatNameSpec"]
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
    root = tmp_path_factory.mktemp("gfx950_kda_rules")
    # Provide recorded facts for the unannotated internal helpers in PROBE.
    extra_facts = {
        "funcs": {
            "_Holder.__init__": {
                "args": ["self", "b", "off"],
                "params": {
                    "self": ["_Holder"],
                    "b": ["IRBuilder"],
                    "off": ["Value", "int"],
                },
                "return": ["None"],
                "calls": 2,
            },
            "_Holder.shifted": {
                "args": ["self", "x"],
                "params": {"self": ["_Holder"], "x": ["Value"]},
                "return": ["Value"],
                "calls": 2,
            },
            "_Box.__init__": {
                "args": ["self", "x"],
                "params": {"self": ["_Box"], "x": ["int"]},
                "return": ["None"],
                "calls": 2,
            },
            "probe_mixed_arity_tuple": {
                "args": ["inp"],
                "params": {
                    "inp": [
                        "tuple[int,int]",
                        "tuple[int,int,_Box]",
                        "tuple[int,int,None]",
                    ]
                },
                "return": ["int"],
                "calls": 2,
            },
            "probe_opt_variant": {
                "args": ["v"],
                "params": {"v": ["None", "Value", "_Box"]},
                "return": ["int"],
                "calls": 3,
            },
            "_use_opt_box": {
                "args": ["box"],
                "params": {"box": ["None", "_Box"]},
                "return": ["int"],
                "calls": 2,
            },
            "_OptHolder.__init__": {
                "args": ["self", "box"],
                "params": {"self": ["_OptHolder"], "box": ["None", "_Box"]},
                "return": ["None"],
                "calls": 2,
            },
        },
        "attrs": {
            "_Holder": {"b": ["IRBuilder"], "off": ["Value", "int"]},
            "_Box": {"x": ["int"]},
            "_OptHolder": {"box": ["None", "_Box"]},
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
        "FloatNameSpec.kernel_name",
        "_Holder.__init__",
        "_Holder.shifted",
        "probe_local_builder_sigmoid",
        "probe_reduce_fadd",
        "probe_mixed_arity_tuple",
        "probe_call_mixed_arity",
        "probe_opt_variant",
        "probe_call_opt_variant",
        "probe_use_holder",
        "_OptHolder.__init__",
        "probe_ptr_to_opt_and_opt_variant_unwrap",
    ],
)
def test_translates(probe, name):
    assert re.search(rf"^translated +{re.escape(name)}$", probe[0], re.M), probe[0]


def test_double_eq_fmt_g_and_starred_varargs(probe):
    flat = probe[1]
    assert "py::fmt_g(" in flat
    assert "rocke_kernel_name_join(" in flat
    assert "py::slice(" in flat


def test_combine_callback_and_local_builder_forwarding(probe):
    flat = probe[1]
    assert "rocke_butterfly_allreduce(" in flat
    assert "rocke_b_fadd(b_, x_, y_)" in flat
    assert "rocke_sigmoid_via_exp2(b, x)" in flat


def test_ptr_to_opt_null_check(probe):
    flat = probe[1]
    assert re.search(
        r"box != nullptr \? std::optional<[\w:]+>\(\*box\) : std::optional<[\w:]+>\(\)",
        flat,
    ), flat


def test_qualify_artifacts_arch_qualifies_build_symbol():
    env = dict(os.environ)
    env["TR_PACKAGE"] = "gfx950_kda_chunkwise"
    p = subprocess.run(
        [
            sys.executable,
            "-c",
            "from tr.abi import Abi; "
            "a = Abi.__new__(Abi); "
            "print(a.func_name('build_kda_chunk_prep')); "
            "print(a.func_name('build_gfx950_gdn_decode'))",
        ],
        cwd=TR,
        env=env,
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    lines = p.stdout.strip().splitlines()
    assert lines == [
        "rocke_build_gfx950_kda_chunk_prep_new",
        "rocke_build_gfx950_gdn_decode_new",
    ], lines


def test_source_compiles(probe, tmp_path):
    exe = shutil.which("g++")
    if exe is None:
        pytest.skip("no g++")
    src = tmp_path / "probe.cpp"
    src.write_text(strip_holes(probe[2]))
    p = subprocess.run(
        [
            exe,
            "-std=c++17",
            "-fsyntax-only",
            "-Wall",
            "-Wextra",
            "-Wno-unused-function",
            "-Wno-unused-parameter",
            "-I",
            str(probe[4]),
            "-I",
            str(ROCKE / "platform" / "cpp" / "include"),
            "-I",
            str(TR / "tr" / "prelude"),
            str(src),
        ],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr


def test_nested_dataclass_default_with_overrides():
    @dataclass(frozen=True)
    class Inner:
        block_size: int = 256
        pad_dk: int = 8
        tag: str = "a"

    @dataclass(frozen=True)
    class Outer:
        tile: Inner = Inner(block_size=512, pad_dk=16)
        flag: bool = True

    hdr = "instance_probe.h"
    funcs = {
        "rocke_probe_outer_default": CFunc(
            "rocke_probe_outer_default", "rocke_probe_outer_t", [], hdr, 1
        ),
        "rocke_probe_inner_default": CFunc(
            "rocke_probe_inner_default", "rocke_probe_inner_t", [], hdr, 2
        ),
    }
    structs = {
        "rocke_probe_outer_t": CStruct(
            "rocke_probe_outer_t", {"tile": "rocke_probe_inner_t", "flag": "bool"}
        ),
        "rocke_probe_inner_t": CStruct(
            "rocke_probe_inner_t",
            {"block_size": "int", "pad_dk": "int", "tag": "const char*"},
        ),
    }
    env = SimpleNamespace(headers=SimpleNamespace(funcs=funcs, structs=structs))
    mod = SimpleNamespace(
        class_struct={"Outer": "rocke_probe_outer_t", "Inner": "rocke_probe_inner_t"},
        family=lambda cls: None,
        pymod=SimpleNamespace(Outer=Outer, Inner=Inner),
    )
    out = derived_default(env, mod, hdr)
    body = out["rocke_probe_outer_default"]
    assert "    s.tile = rocke_probe_inner_default();" in body, body
    assert "    s.tile.block_size = 512;" in body, body
    assert "    s.tile.pad_dk = 16;" in body, body
    assert not any("s.tile.tag" in ln for ln in body), body
    assert "    s.flag = true;" in body, body


def test_fmt_g_runtime_matches_python(tmp_path):
    exe = shutil.which("g++")
    if exe is None:
        pytest.skip("no g++")
    cases = [
        -5.0,
        -3.5,
        0.0,
        -0.0,
        1.25,
        1e-4,
        1e-5,
        1e5,
        1e6,
        float("inf"),
        float("-inf"),
        float("nan"),
        -float("nan"),
    ]
    checks = []
    for val in cases:
        want = f"{val:g}"
        if val != val:
            expr = (
                "-std::numeric_limits<double>::quiet_NaN()"
                if str(val).startswith("-")
                else "std::numeric_limits<double>::quiet_NaN()"
            )
        elif val == float("inf"):
            expr = "std::numeric_limits<double>::infinity()"
        elif val == float("-inf"):
            expr = "-std::numeric_limits<double>::infinity()"
        else:
            expr = repr(val)
        checks.append(
            f'    if(py::fmt_g({expr}) != "{want}") {{ fprintf(stderr, "mismatch: got %s want {want}\\n", py::fmt_g({expr}).c_str()); return 1; }}'
        )
    src = tmp_path / "test_fmt_g.cpp"
    bin_path = tmp_path / "test_fmt_g"
    src.write_text(
        "#include <cstdio>\n"
        "#include <limits>\n"
        '#include "rocke_py.hpp"\n'
        "int main() {\n" + "\n".join(checks) + "\n    return 0;\n}\n"
    )
    p = subprocess.run(
        [
            exe,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-I",
            str(ROCKE / "platform" / "cpp" / "include"),
            "-I",
            str(TR / "tr" / "prelude"),
            str(src),
            "-o",
            str(bin_path),
        ],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    run = subprocess.run([str(bin_path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


def test_ptr_to_opt_variant_preserves_null_as_none_runtime(probe, tmp_path):
    """rocke_value_t* nullptr coerced into optional<variant> must remain disengaged (None)."""
    exe = shutil.which("g++")
    if exe is None:
        pytest.skip("no g++")
    flat = probe[1]
    assert (
        "v != nullptr ? std::optional<std::variant<" in flat
    ), "expected NULL check when coercing rocke_value_t* into optional<variant>"
    # Compile and execute probe_ptr_to_opt_and_opt_variant_unwrap for both flag=False and flag=True.
    src = tmp_path / "test_opt_var_rt.cpp"
    bin_path = tmp_path / "test_opt_var_rt"
    src.write_text(
        strip_holes(probe[2]).replace(
            "} // namespace\n",
            'extern "C" int run_opt_var_probe() {\n'
            "    int64_t f_res = py_probe_ptr_to_opt_and_opt_variant_unwrap(false, nullptr);\n"
            "    int64_t t_res = py_probe_ptr_to_opt_and_opt_variant_unwrap(true, nullptr);\n"
            '    if(f_res != -1) { fprintf(stderr, "flag=False: got %lld want -1\\n", (long long)f_res); return 1; }\n'
            '    if(t_res != 10) { fprintf(stderr, "flag=True: got %lld want 10\\n", (long long)t_res); return 2; }\n'
            "    return 0;\n"
            "}\n"
            "} // namespace\n",
            1,
        )
    )
    driver = tmp_path / "driver.cpp"
    driver.write_text(
        '#include "rocke/ir.h"\n'
        'extern "C" {\n'
        "int run_opt_var_probe();\n"
        "rocke_value_t* rocke_b_const_i32(rocke_ir_builder_t*, int64_t) {\n"
        "    static int dummy = 42;\n"
        "    return reinterpret_cast<rocke_value_t*>(&dummy);\n"
        "}\n"
        "}\n"
        "int main() { return run_opt_var_probe(); }\n"
    )
    # Only compile the function under test + minimal stubs via -Wl,--unresolved-symbols=ignore-all
    p = subprocess.run(
        [
            exe,
            "-std=c++17",
            "-I",
            str(probe[4]),
            "-I",
            str(ROCKE / "platform" / "cpp" / "include"),
            "-I",
            str(TR / "tr" / "prelude"),
            str(src),
            str(driver),
            "-Wl,--unresolved-symbols=ignore-all",
            "-o",
            str(bin_path),
        ],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    run = subprocess.run([str(bin_path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


def test_eq_int_f64_exact_above_2_to_53(tmp_path):
    """Mixed int64_t / double equality must stay exact above 2^53 (matching Python)."""
    exe = shutil.which("g++")
    if exe is None:
        pytest.skip("no g++")
    src = tmp_path / "test_eq_int_f64.cpp"
    bin_path = tmp_path / "test_eq_int_f64"
    src.write_text(
        "#include <cstdint>\n"
        "#include <cstdio>\n"
        "#include <limits>\n"
        '#include "rocke_py.hpp"\n'
        "int main() {\n"
        "    if(py::eq_int_f64(9007199254740993LL, 9007199254740992.0)) return 1;\n"
        "    if(!py::eq_int_f64(9007199254740992LL, 9007199254740992.0)) return 2;\n"
        "    if(py::eq_int_f64(INT64_MAX, 9223372036854775808.0)) return 3;\n"
        "    if(!py::eq_int_f64(INT64_MIN, -9223372036854775808.0)) return 4;\n"
        "    if(!py::eq_int_f64(0, -0.0)) return 5;\n"
        "    if(py::eq_int_f64(1, 1.5)) return 6;\n"
        "    if(py::eq_int_f64(0, std::numeric_limits<double>::quiet_NaN())) return 7;\n"
        "    if(py::eq_int_f64(0, std::numeric_limits<double>::infinity())) return 8;\n"
        "    return 0;\n"
        "}\n"
    )
    p = subprocess.run(
        [
            exe,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-I",
            str(ROCKE / "platform" / "cpp" / "include"),
            "-I",
            str(TR / "tr" / "prelude"),
            str(src),
            "-o",
            str(bin_path),
        ],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    run = subprocess.run([str(bin_path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
