# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The native-NCHW geometry harness (tools/nchw_native_harness.py + .cpp) as a test.

For each direction the test regenerates the native catalogs from the committed label
list (``fixtures/nchw_native``, with ``--mirror``: the tool's round trip), emits rocKE's
launch plans for synthetic problems around every label (no graph corpus), builds the
C++ half against the engine's geometry headers with the host compiler (no HIP needed)
and asserts that the engines' C++ restatement matches rocKE on every (problem, label)
pair: accept or decline, grid, block, kernargs, byte counts, workspace, staging."""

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
    "fwd": "gfx950_conv_fwd_aot_split_c.udd.json",
    "dgrad": "gfx950_conv_dgrad_aot_nchw_split_c.udd.json",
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


def _tool_args(direction, bundle):
    """The catalog tool's per-direction arguments (as the bundle's catalogs were made)."""
    if direction != "wgrad":
        return ["--split-c-udd", str(bundle / _SPLIT_UDD[direction])]
    args = ["--wgrad-two-stage", "--ordinal-field", "q_tiles"]
    args += ["--single-udd", str(bundle / "gfx950_conv_wgrad_aot_nchw_single.udd.json")]
    for recipe, udd in _WGRAD_UDD.items():
        args += ["--recipe-udd", f"{recipe}={bundle / udd}"]
    return args


_MIN_PAIRS = 1000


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


@pytest.mark.parametrize("direction", ["fwd", "dgrad", "wgrad"])
def test_cpp_geometry_matches_rocke_on_synthetic_problems(
    direction, compiler, work, capsys
):
    name = f"gfx950_conv_{direction}_aot"
    bundle = work / direction / name
    bundle.mkdir(parents=True)
    for path in (_DESCRIPTORS / name).glob("*.json"):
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
            str(_FIXTURES / f"{direction}_labels.txt"),
            "--mirror",
            *_tool_args(direction, bundle),
        ]
    )
    assert status == 0
    capsys.readouterr()
    kdps = sorted((bundle / "artifacts").glob("*.kdp.json"))
    assert len(kdps) == _KDPS[direction]
    no_graphs = work / direction / "no_graphs"  # the harness takes a graph directory
    no_graphs.mkdir()
    cases, python_records = work / f"{direction}.cases", work / f"{direction}.py.tsv"
    emit = [sys.executable, _HARNESS, "emit", "--rocke-root", _ROCKE]
    emit += ["--direction", direction, "--graphs", no_graphs, "--synth"]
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

    binary = work / f"harness_{direction}"
    build = _run(
        *compiler, "-std=c++17", "-O2", f"-I{_SRC}", _CPP[direction], "-o", binary
    )
    assert build.returncode == 0, build.stderr
    cpp_records = work / f"{direction}.cpp.tsv"
    with open(cases, "rb") as stdin, open(cpp_records, "wb") as stdout:
        ran = subprocess.run([str(binary)], stdin=stdin, stdout=stdout, check=False)
    assert ran.returncode == 0

    compared = _run(sys.executable, _HARNESS, "compare", python_records, cpp_records)
    assert compared.returncode == 0, compared.stdout
    assert f"pairs {pairs} " in compared.stdout
    assert f"python-accepted {accepted} mismatches 0" in compared.stdout
