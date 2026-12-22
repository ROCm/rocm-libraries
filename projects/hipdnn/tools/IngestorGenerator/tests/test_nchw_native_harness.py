# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The native-NCHW geometry harness (tools/nchw_native_harness.py + .cpp) as a test.

For each direction the test regenerates the native catalogs from the committed label
list (``fixtures/nchw_native``, with ``--mirror``: the tool's round trip), emits rocKE's
launch plans for synthetic problems around every label (no graph corpus), builds the
C++ half against the engine's geometry headers with the host compiler (no HIP needed)
and asserts that the engines' C++ restatement matches rocKE on every (problem, label)
pair: accept or decline, grid, block, kernargs, byte counts, workspace, staging."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="the rocKE builders need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import launch_surface  # noqa: E402
import make_conv_nchw_native_kdp as kdp_tool  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_HKP = _REPO / "dnn-providers" / "hip-kernel-provider"
_ROCKE = _HKP / "rocke"
_SRC = _HKP / "src"
_DESCRIPTORS = _SRC / "engines/kernel_ingestor_engine/descriptors/rocKE"
_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "nchw_native"
_HARNESS = _TOOLS / "nchw_native_harness.py"
_CPP = {
    "fwd": _TOOLS / "nchw_native_harness.cpp",
    "dgrad": _TOOLS / "nchw_native_dgrad_harness.cpp",
    "wgrad": _TOOLS / "nchw_native_harness.cpp",
}
_SPLIT_UDD = {
    ("gfx950", "fwd"): "gfx950_conv_fwd_aot_split_c.udd.json",
    ("gfx950", "dgrad"): "gfx950_conv_dgrad_aot_nchw_split_c.udd.json",
    ("gfx942", "fwd"): "gfx942_conv_fwd_aot_split_c.udd.json",
    ("gfx942", "dgrad"): "gfx942_conv_dgrad_aot_nchw_split_c.udd.json",
}
_LABELS = {
    ("gfx950", "fwd"): "fwd_labels.txt",
    ("gfx950", "dgrad"): "dgrad_labels.txt",
    ("gfx942", "fwd"): "gfx942_fwd_labels.txt",
    ("gfx942", "dgrad"): "gfx942_dgrad_labels.txt",
    ("gfx950", "wgrad"): "wgrad_labels.txt",
}
#: The wgrad packs (recipe -> UDD) and the catalogs the label list regenerates: the
#: depthwise / patch fold pack and the two-stage packs
#: of the plain, pw:, pwf: and stem: entries, per dtype (--wgrad-two-stage leaves the
#: listed labels no single-launch split-1 entry).
_WGRAD_UDD = {
    "fold": "gfx950_conv_wgrad_aot_nchw_fold.udd.json",
    "ts": "gfx950_conv_wgrad_aot_nchw_ts.udd.json",
    "pwts": "gfx950_conv_wgrad_aot_nchw_pw_ts.udd.json",
    "pwfts": "gfx950_conv_wgrad_aot_nchw_pw_ts.udd.json",
    "stemts": "gfx950_conv_wgrad_aot_nchw_stem_ts.udd.json",
}
_KDPS = {"fwd": 4, "dgrad": 4, "wgrad": 10}


def _tool_args(arch, direction, bundle):
    """The catalog tool's per-direction arguments (as the bundle's catalogs were made)."""
    if direction != "wgrad":
        return ["--split-c-udd", str(bundle / _SPLIT_UDD[arch, direction])]
    args = ["--wgrad-two-stage", "--ordinal-field", "q_tiles"]
    args += ["--single-udd", str(bundle / "gfx950_conv_wgrad_aot_nchw_single.udd.json")]
    for recipe, udd in _WGRAD_UDD.items():
        args += ["--recipe-udd", f"{recipe}={bundle / udd}"]
    return args


_MIN_PAIRS = 1000


def _tensor(uid, dims, dtype="half"):
    strides = [dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1]
    return {"uid": uid, "dims": dims, "strides": strides, "data_type": dtype}


def _graph(direction, out_w=16):
    """A one-node all-NCHW fp16 graph: 1 x 64 x 16 x 16, 64 filters 3x3 s1 p1; the
    output (Y, or dY) is ``out_w`` wide (16 matches the convolution)."""
    params = {
        "pre_padding": [1, 1],
        "post_padding": [1, 1],
        "stride": [1, 1],
        "dilation": [1, 1],
    }
    image, out, w = [1, 64, 16, 16], [1, 64, 16, out_w], [64, 64, 3, 3]
    if direction == "fwd":
        node = {
            "type": "ConvolutionFwdAttributes",
            "inputs": {"x_tensor_uid": 1, "w_tensor_uid": 2},
            "outputs": {"y_tensor_uid": 3},
            "parameters": params,
        }
        tensors = [_tensor(1, image), _tensor(2, w), _tensor(3, out)]
    elif direction == "wgrad":
        node = {
            "type": "ConvolutionWrwAttributes",
            "inputs": {"dy_tensor_uid": 1, "x_tensor_uid": 2},
            "outputs": {"dw_tensor_uid": 3},
            "parameters": params,
        }
        tensors = [_tensor(1, out), _tensor(2, image), _tensor(3, w)]
    else:
        node = {
            "type": "ConvolutionBwdAttributes",
            "inputs": {"dy_tensor_uid": 1, "w_tensor_uid": 2},
            "outputs": {"dx_tensor_uid": 3},
            "parameters": params,
        }
        tensors = [_tensor(1, out), _tensor(2, w), _tensor(3, image)]
    return {"nodes": [node], "tensors": tensors}


def _host_compiler():
    """A host C++ compiler: $CXX, then g++, clang++ and c++; None if there is none."""
    candidates = [os.environ.get("CXX"), "g++", "clang++", "c++"]
    for candidate in candidates:
        if candidate and shutil.which(candidate.split()[0]):
            return candidate.split()
    return None


@pytest.fixture(scope="module")
def compiler():
    found = _host_compiler()
    if found is None:
        pytest.skip("no host C++ compiler ($CXX, g++, clang++ or c++) on PATH")
    return found


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("nchw_native_harness")


def _run(*argv):
    return subprocess.run(
        [str(a) for a in argv],
        capture_output=True,
        text=True,
        check=False,
    )


# Native wgrad is packaged for gfx950 only.
@pytest.mark.parametrize(
    "arch, direction",
    [(a, d) for a in ("gfx950", "gfx942") for d in ("fwd", "dgrad")]
    + [("gfx950", "wgrad")],
)
def test_cpp_geometry_matches_rocke_on_synthetic_problems(
    arch, direction, compiler, work, capsys
):
    name = f"{arch}_conv_{direction}_aot"
    src = _DESCRIPTORS / name
    if not src.is_dir():
        pytest.skip(f"no {name} descriptors")
    bundle = work / arch / direction / name
    bundle.mkdir(parents=True)
    for path in src.glob("*.json"):
        shutil.copy(path, bundle / path.name)
    # Regenerate the catalogs from the label list, as the sweeps do.
    status = kdp_tool.main(
        [
            "--rocke-root",
            str(_ROCKE),
            "--bundle",
            str(bundle),
            "--direction",
            direction,
            "--labels",
            str(_FIXTURES / _LABELS[arch, direction]),
            "--mirror",
            *_tool_args(arch, direction, bundle),
        ]
    )
    assert status == 0
    capsys.readouterr()
    kdps = sorted((bundle / "artifacts").glob("*.kdp.json"))
    assert len(kdps) == _KDPS[direction]
    # One small graph under the same file name in two directories (both keep their
    # records), plus one whose output dims do not match the convolution (dropped).
    graph_dirs = [bundle.parent / "graphs_a", bundle.parent / "graphs_b"]
    for graph_dir in graph_dirs:
        graph_dir.mkdir()
        (graph_dir / "g.json").write_text(json.dumps(_graph(direction)))
    (graph_dirs[0] / "bad.json").write_text(json.dumps(_graph(direction, out_w=15)))
    cases, python_records = (
        work / f"{arch}_{direction}.cases",
        work / f"{arch}_{direction}.py.tsv",
    )
    emit = [sys.executable, _HARNESS, "emit", "--rocke-root", _ROCKE]
    emit += ["--direction", direction, "--synth"]
    for graph_dir in graph_dirs:
        emit += ["--graphs", graph_dir]
    for kdp in kdps:
        emit += ["--kdp", kdp]
    emit += ["--cases", cases, "--records", python_records]
    emitted = _run(*emit)
    assert emitted.returncode == 0, emitted.stderr
    pairs, accepted = (
        int(n)
        for n in re.search(r"pairs (\d+) accepted (\d+)", emitted.stdout).groups()
    )
    assert pairs >= _MIN_PAIRS and accepted > 0  # a vacuous input would prove nothing
    records = python_records.read_text()
    for graph_dir in graph_dirs:
        assert str(graph_dir / "g.json") in records
    assert "bad.json" not in records

    binary = work / f"harness_{arch}_{direction}"
    build = _run(
        *compiler, "-std=c++17", "-O2", f"-I{_SRC}", _CPP[direction], "-o", binary
    )
    assert build.returncode == 0, build.stderr
    cpp_records = work / f"{arch}_{direction}.cpp.tsv"
    with open(cases, "rb") as stdin, open(cpp_records, "wb") as stdout:
        ran = subprocess.run([str(binary)], stdin=stdin, stdout=stdout, check=False)
    assert ran.returncode == 0

    compared = _run(sys.executable, _HARNESS, "compare", python_records, cpp_records)
    assert compared.returncode == 0, compared.stdout
    assert f"pairs {pairs} " in compared.stdout
    assert f"python-accepted {accepted} mismatches 0" in compared.stdout


@pytest.mark.parametrize("direction", ["fwd", "dgrad", "wgrad"])
def test_a_malformed_case_line_is_an_error(direction, compiler, work):
    binary = work / f"harness_malformed_{direction}"
    build = _run(
        *compiler, "-std=c++17", "-O0", f"-I{_SRC}", _CPP[direction], "-o", binary
    )
    assert build.returncode == 0, build.stderr
    ran = subprocess.run(
        [str(binary)], input="g.json\t1 2 3\tlabel\n", capture_output=True, text=True
    )
    assert ran.returncode == 1
    assert "malformed case line" in ran.stderr
    assert ran.stdout == ""
