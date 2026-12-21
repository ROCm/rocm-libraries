# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The label, flex and implicit-GEMM label geometry harnesses as a test.

``tools/direct_label_harness``, ``tools/nchw_flex_harness`` and
``tools/implicit_label_harness`` (``.py`` and ``.cpp``) prove the engines' C++
restatements (``packs/ConvDirectLabelGeometry.hpp``, ``packs/ConvFlexGeometry.hpp``,
``packs/Gfx950ConvFwdGeometry.hpp``) equal to rocKE's own launch plans. For each
direction this test emits rocKE's records for synthetic problems around every shipped
label of the bundle's packs, builds the C++ half against the engine's headers with the
host compiler (no HIP needed) and requires the same accept / decline, grid, block,
kernargs and workspace on every pair. The only differences allowed are the engine's
known conservative declines, which the Python records name (``B``: an operand past the
masked-access bound; ``C``: a dgrad tap1d label on a problem of more than one row).

By default a deterministic sample of the pairs runs (every ``_EVERY``-th one);
``HKP_LABEL_HARNESS_FULL=1`` runs them all. Skipped without numpy (the rocKE side), a
host C++ compiler, or the bundle's packs."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="the rocKE plans need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import conv_label_kdp_common as common  # noqa: E402
import direct_label_harness  # noqa: E402
import implicit_label_harness  # noqa: E402
import launch_surface  # noqa: E402
import nchw_flex_harness  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_SRC = _REPO / "dnn-providers" / "hip-kernel-provider" / "src"
_DESCRIPTORS = _SRC / "engines/kernel_ingestor_engine/descriptors/rocKE"
_FULL = os.environ.get("HKP_LABEL_HARNESS_FULL") == "1"
#: The sample stride of the default run (prime, so it walks every label and problem).
_EVERY = {"label": 1 if _FULL else 7, "flex": 1 if _FULL else 13, "implicit": 1}
#: A sample must still exercise the engine: at least this many accepted pairs.
_MIN_ACCEPTED = 200


def _host_compiler():
    for candidate in (os.environ.get("CXX"), "g++", "clang++", "c++"):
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
def binaries(compiler, tmp_path_factory):
    out = tmp_path_factory.mktemp("label_harness_bin")
    built = {}
    for name in ("direct_label_harness", "nchw_flex_harness", "implicit_label_harness"):
        exe = out / name
        result = subprocess.run(
            [
                *compiler,
                "-std=c++17",
                "-O2",
                f"-I{_SRC}",
                str(_TOOLS / f"{name}.cpp"),
                "-o",
                str(exe),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        built[name] = exe
    return built


def _packs(direction, pattern):
    bundle = _DESCRIPTORS / f"gfx950_conv_{direction}_aot"
    found = sorted(
        p
        for folder in (bundle, bundle / common.ARTIFACTS)
        for p in folder.glob(pattern)
    )
    if not found:
        pytest.skip(f"{bundle} ships no {pattern} here")
    return found


def _cpp(exe, cases, out, *argv):
    with open(cases) as stdin, open(out, "w") as stdout:
        result = subprocess.run(
            [str(exe), *argv], stdin=stdin, stdout=stdout, stderr=subprocess.PIPE
        )
    assert result.returncode == 0, result.stderr.decode()[-2000:]


def _summary(text):
    """compare's summary line as a dict of its counts."""
    line = next(x for x in text.splitlines() if x.startswith("pairs "))
    words = line.split()
    return {words[i]: int(words[i + 1]) for i in range(0, len(words) - 1, 2)}


@pytest.mark.parametrize("direction", ["fwd", "dgrad"])
@pytest.mark.parametrize(
    "family,pattern,harness",
    [
        ("label", "*_label*.kdp.json", direct_label_harness),
        ("flex", "*_n*_flex*.kdp.json", nchw_flex_harness),
    ],
)
def test_the_cpp_geometry_matches_rocke(
    family, pattern, harness, direction, binaries, tmp_path, capsys
):
    kdps = _packs(direction, pattern)
    cases, py, cpp = tmp_path / "cases.tsv", tmp_path / "py.tsv", tmp_path / "cpp.tsv"
    argv = ["--direction", direction, "--synth", "--every", str(_EVERY[family])]
    argv += ["--cases", str(cases), "--records", str(py)]
    for kdp in kdps:
        argv += ["--kdp", str(kdp)]
    if harness is direct_label_harness:
        argv = ["emit", *argv]
    assert harness.main(argv) == 0
    exe = binaries[
        "direct_label_harness" if family == "label" else "nchw_flex_harness"
    ]
    _cpp(exe, cases, cpp)
    capsys.readouterr()
    status = direct_label_harness.main(["compare", str(py), str(cpp), "--show", "5"])
    out = capsys.readouterr().out
    assert status == 0, out
    counts = _summary(out)
    assert counts["mismatches"] == 0, out
    assert counts["python-accepted"] >= _MIN_ACCEPTED, out


def test_the_cpp_halves_refuse_cases_of_the_other_direction(binaries, tmp_path):
    cases = tmp_path / "cases.tsv"
    cases.write_text("#direction\tdgrad\n")
    for name in ("direct_label_harness", "nchw_flex_harness"):
        with open(cases) as stdin:
            result = subprocess.run(
                [str(binaries[name]), "fwd"], stdin=stdin, capture_output=True
            )
        assert result.returncode == 2, name
        cases.write_text("synth~0\t1 2 3\tlabel\n")
        with open(cases) as stdin:
            result = subprocess.run(
                [str(binaries[name])], stdin=stdin, capture_output=True
            )
        assert result.returncode == 2, name
        cases.write_text("#direction\tdgrad\n")


def test_the_implicit_label_launches_match_rocke(binaries, tmp_path, capsys):
    kdps = _packs("fwd", "*_ig*.kdp.json")
    cases, py, cpp = tmp_path / "cases.txt", tmp_path / "py.txt", tmp_path / "cpp.txt"
    argv = ["emit", "--synth", "--every", str(_EVERY["implicit"])]
    argv += ["--cases", str(cases), "--records", str(py)]
    for kdp in kdps:
        argv += ["--kdp", str(kdp)]
    assert implicit_label_harness.main(argv) == 0
    _cpp(binaries["implicit_label_harness"], cases, cpp)
    capsys.readouterr()
    status = implicit_label_harness.main(["compare", str(py), str(cpp)])
    out = capsys.readouterr().out
    assert status == 0, out
    counts = _summary(out)
    assert counts["mismatches"] == 0, out
    assert counts["accepted"] >= _MIN_ACCEPTED, out
