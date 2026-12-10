# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""MfmaAtom (factory classmethods, attributes, lane_to_output/zero_acc/emit)
and int-keyed constant dicts holding MfmaAtom factories or instances."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys

import pytest
from trtest import ROCKE, TR, platform_probe, strip_holes

PROBE = """\
from rocke.helpers.atoms import MfmaAtom

_PROBE_ATOMS = {
    16: MfmaAtom.bf16_16x16x16,
    32: MfmaAtom.bf16_32x32x8,
}

_PROBE_ATOM_INSTS = {
    16: MfmaAtom.bf16_16x16x16(),
    32: MfmaAtom.bf16_32x32x8(),
}


def probe_atom_factory(chunk: int) -> MfmaAtom:
    return MfmaAtom.bf16_16x16x16() if chunk == 16 else MfmaAtom.bf16_32x32x8()


def probe_atom_dict_get(m: int) -> MfmaAtom:
    make = _PROBE_ATOMS.get(m)
    if make is None:
        raise ValueError(f"no atom for {m}; have {sorted(_PROBE_ATOMS)}")
    return make()


def probe_atom_dict_in(m: int) -> bool:
    return m in _PROBE_ATOMS


def probe_atom_dict_at(m: int) -> int:
    a = _PROBE_ATOM_INSTS[m]
    return a.m + a.k + a.c_per_lane


def probe_atom_methods(spec: BatchedTranspose2DSpec) -> KernelDef:
    atom = probe_atom_dict_get(16)
    b = IRBuilder("probe_atom_methods")
    lane = b.mod(b.thread_id_x(), b.const_i32(64))
    row, col = atom.lane_to_output(b, lane, 0)
    b.add(row, col)
    acc = atom.zero_acc(b)
    a_v = b.zero_vec(io_ir_type("bf16"), atom.a_per_lane)
    b_v = b.zero_vec(io_ir_type("bf16"), atom.b_per_lane)
    _ = atom.emit(b, a_v, b_v, acc)
    return b.kernel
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
    return run.stdout + run.stderr


@pytest.fixture(scope="module")
def probe(tmp_path_factory, clang_format):
    """(analyze output, source with whitespace folded, raw source, abi dir)."""
    root = tmp_path_factory.mktemp("mfma_atom")
    env = platform_probe(root, PROBE)
    abi = root / "abi"
    abi.mkdir()
    out = root / "batched_transpose.cpp"
    _run(env, abi, out)
    cpp = out.read_text()
    return _run(env, abi), re.sub(r"\s+", " ", cpp), cpp, abi


def _body(cpp: str, fn: str) -> str:
    m = re.search(rf"\b{fn}\(.*?\{{(.*?)\}} /\* py:|\b{fn}\(.*?\{{(.*?)$", cpp)
    assert m, fn
    return m.group(1) or m.group(2)


@pytest.mark.parametrize(
    "name",
    [
        "probe_atom_factory",
        "probe_atom_dict_get",
        "probe_atom_dict_in",
        "probe_atom_dict_at",
        "probe_atom_methods",
    ],
)
def test_translates(probe, name):
    assert re.search(rf"^translated +{re.escape(name)}$", probe[0], re.M), probe[0]


def test_mfma_atom_emission(probe):
    body = _body(probe[1], "py_probe_atom_methods")
    assert "py_adapt::mfma_lane_to_output(" in body, body
    assert "py_adapt::mfma_zero_acc(" in body, body
    assert "py_adapt::mfma_emit(" in body, body
    assert 'rocke_mfma_atom("bf16", 16, 16, 16)' in probe[1], probe[1]
    assert 'rocke_mfma_atom("bf16", 32, 32, 8)' in probe[1], probe[1]


def test_source_compiles(probe, tmp_path):
    exe = shutil.which("g++")
    if exe is None:
        pytest.skip("no g++")
    cpp, abi = probe[2], probe[3]
    inc = tmp_path / "inc"
    shutil.copytree(abi, inc / "rocke")
    src = tmp_path / "src.cpp"
    src.write_text(strip_holes(cpp))
    cmd = [exe, "-std=c++20", "-fsyntax-only", "-Wall", "-Werror", "-I", str(inc)]
    cmd += ["-isystem", str(ROCKE / "platform" / "cpp" / "include")]
    cmd += ["-I", str(TR / "tr" / "prelude"), str(src)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
