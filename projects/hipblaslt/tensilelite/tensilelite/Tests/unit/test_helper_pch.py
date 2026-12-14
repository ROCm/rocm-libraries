# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The cached HIP-header precompiled header of the helper-kernel compile: its key, its cache,
and the fallback to a compile without it."""

import os
import re
import shutil
import stat
import time
from pathlib import Path
from shlex import join

from filelock import FileLock

import pytest

import tensilelite.Toolchain.Component as Component
import tensilelite.Toolchain.HelperKernelPch as HKP
from tensilelite.Common import SemanticVersion
from tensilelite.Toolchain.Source import _compileHelperSource

pytestmark = pytest.mark.unit

# A stand-in for amdclang++: --version prints version.txt, -### prints a compile job whose
# header search path is hip_include.txt, a PCH build copies stdin to stdout, and a compile
# writes its -o file, or fails like clang on a stale PCH when stale_pch exists.
FAKE_DRIVER = r"""#!/bin/sh
dir=$(dirname "$0")
echo "$*" >> "$dir/calls.txt"
for a in "$@"; do
  case "$a" in
    --version) cat "$dir/version.txt"; exit 0;;
    "-###") echo "clang version 22" >&2
            if [ -e "$dir/compile_job.txt" ]; then
              cat "$dir/compile_job.txt" >&2; exit 0
            fi
            inc=$(cat "$dir/hip_include.txt")
            printf ' "/x/clang" "-cc1" "-idirafter" "%s" "-include" "%s" "-x" "hip" "-"\n' \
              "$inc" "__clang_hip_runtime_wrapper.h" >&2
            exit 0;;
    "-E") [ -e "$dir/preprocess_fails" ] && { echo "preprocessor error" >&2; exit 1; }
          if [ -e "$dir/preprocessed_headers.txt" ]; then
            cat "$dir/preprocessed_headers.txt"
          else
            cat
          fi
          exit 0;;
  esac
done
out=""; pch=""; prev=""
for a in "$@"; do
  if [ "$a" = "-emit-pch" ]; then
    [ -e "$dir/pch_build_fails" ] && { echo "pch error" >&2; exit 1; }
    cat; exit 0
  fi
  [ "$prev" = "-o" ] && out="$a"
  [ "$prev" = "-include-pch" ] && pch="$a"
  prev="$a"
done
if [ -n "$pch" ] && [ -e "$dir/stale_pch" ]; then
  echo "fatal error: file 'hip_runtime.h' has been modified since the precompiled header" >&2
  exit 1
fi
[ -e "$dir/compile_fails" ] && { echo "error: bad kernel" >&2; exit 1; }
echo obj > "$out"
"""


@pytest.fixture
def fakeDriver(tmp_path, monkeypatch):
    driverDir = tmp_path / "driver"
    driverDir.mkdir()
    driver = driverDir / "amdclang++"
    driver.write_text(FAKE_DRIVER)
    driver.chmod(driver.stat().st_mode | stat.S_IXUSR)
    (driverDir / "version.txt").write_text(
        "AMD clang version 22.0.0git (roc-7.2.1 26084 f58b06dce1f9)\n"
    )
    hipInclude = tmp_path / "rocm" / "include"
    hipInclude.mkdir(parents=True)
    (driverDir / "hip_include.txt").write_text(str(hipInclude))
    monkeypatch.setattr(Component, "_getVersion", lambda *_a: SemanticVersion(22, 0, 0))
    monkeypatch.delenv("Tensile_CXX_COMPILER_LAUNCHER", raising=False)
    monkeypatch.delenv("TENSILE_DISABLE_HELPER_PCH", raising=False)
    monkeypatch.setenv("TENSILE_HELPER_PCH_DIR", str(tmp_path / "pch_cache"))
    monkeypatch.setattr(HKP, "_rejections", {})
    return driverDir


def _compiler(driverDir, asan=False):
    return Component.Compiler(str(driverDir / "amdclang++"), "sha1", asan_build=asan)


def _calls(driverDir, flag):
    calls = driverDir / "calls.txt"
    return [c for c in calls.read_text().splitlines() if flag in c] if calls.exists() else []


def _cacheEntries(cacheDir):
    # FileLock versions differ in whether they keep the lock file after releasing it.
    return sorted(p.name for p in cacheDir.iterdir() if p.name != HKP._PUBLICATION_LOCK_FILE)


def _key(compiler, targets):
    pchArgs = compiler.pchArgs(targets)
    return HKP._computePchKey(
        pchArgs, targets, HKP._compilerVersion(compiler.path), HKP._headerSearchPaths(pchArgs),
        HKP._preprocessedHeaderHash(compiler.pchArgs(targets, preprocess=True)),
    )


# =========================================================================== #
# Key composition
# =========================================================================== #
BASE = dict(
    pchArgs=["amdclang++", "-O3", "--offload-arch=gfx950", "-"],
    targets=["gfx950"],
    compilerVersion="AMD clang version 22.0.0git (roc-7.2.1 26084 f58b06dce1f9)\n",
    headerSearchPaths=["-idirafter /opt/rocm-7.2.1/include"],
    headerFingerprint="a" * 64,
)


def test_key_is_deterministic():
    assert HKP._computePchKey(**BASE) == HKP._computePchKey(**dict(BASE))


@pytest.mark.parametrize(
    "field, value",
    [
        ("pchArgs", ["amdclang++", "-O3", "-DFOO=1", "--offload-arch=gfx950", "-"]),
        ("pchArgs", ["amdclang++", "-O2", "--offload-arch=gfx950", "-"]),
        ("pchArgs", ["amdclang++", "-O3", "--offload-arch=gfx950", "-fsanitize=address", "-"]),
        ("targets", ["gfx942"]),
        # Same major.minor.patch, another build: clang rejects a PCH across compiler builds.
        ("compilerVersion", "AMD clang version 22.0.0git (roc-7.2.0 25133 0123456789ab)\n"),
        ("headerSearchPaths", ["-idirafter /opt/rocm-7.2.0/include"]),
        ("headerFingerprint", "b" * 64),
    ],
)
def test_every_input_changes_the_key(field, value):
    assert HKP._computePchKey(**{**BASE, field: value}) != HKP._computePchKey(**BASE)


def test_key_covers_the_pch_headers(monkeypatch):
    before = HKP._computePchKey(**BASE)
    monkeypatch.setattr(HKP, "PCH_SOURCE", HKP.PCH_SOURCE + b"#include <hip/hip_bf16.h>\n")
    assert HKP._computePchKey(**BASE) != before


def test_key_uses_the_full_version_output_and_the_resolved_hip_include_path(fakeDriver, tmp_path):
    compiler = _compiler(fakeDriver)
    key = _key(compiler, ["gfx950"])

    (fakeDriver / "version.txt").write_text(
        "AMD clang version 22.0.0git (roc-7.2.1 26085 0123456789ab)\n"
    )
    newBuild = _key(compiler, ["gfx950"])
    assert newBuild != key

    # /opt/rocm -> /opt/rocm-<version> style link: the key follows the link's target.
    otherRocm = tmp_path / "rocm-other" / "include"
    otherRocm.mkdir(parents=True)
    link = tmp_path / "rocm-link"
    link.symlink_to(tmp_path / "rocm-other")
    (fakeDriver / "hip_include.txt").write_text(str(link / "include"))
    assert HKP._headerSearchPaths(compiler.pchArgs(["gfx950"])) == [
        f"-idirafter {otherRocm}",
        "-include __clang_hip_runtime_wrapper.h",
    ]
    assert _key(compiler, ["gfx950"]) != newBuild


def test_key_covers_every_compile_argument(fakeDriver):
    assert _key(_compiler(fakeDriver), ["gfx950"]) != _key(
        _compiler(fakeDriver, asan=True), ["gfx950"]
    )
    assert _key(_compiler(fakeDriver), ["gfx950"]) != _key(_compiler(fakeDriver), ["gfx950:xnack+"])


@pytest.mark.parametrize(
    "option, joined",
    [
        ("-I", True),
        ("-I", False),
        ("-isystem", True),
        ("-isystem", False),
        ("-cxx-isystem", False),
        ("-iquote", True),
        ("-idirafter", True),
        ("-internal-isystem", False),
        ("-internal-externc-isystem", False),
        ("-resource-dir", False),
    ],
)
def test_key_tracks_header_directory_changes(fakeDriver, tmp_path, option, joined):
    compiler = _compiler(fakeDriver)
    keys = []
    for name in ("first include", "second include"):
        directory = str(tmp_path / name)
        args = [option + directory] if joined else [option, directory]
        (fakeDriver / "compile_job.txt").write_text(' "/x/clang" "-cc1" ' + join(args) + "\n")
        keys.append(_key(compiler, ["gfx950"]))
    assert keys[0] != keys[1]


@pytest.mark.parametrize("joined", [True, False])
def test_key_resolves_relative_header_directories(fakeDriver, tmp_path, monkeypatch, joined):
    args = ["-Iinclude"] if joined else ["-cxx-isystem", "include"]
    (fakeDriver / "compile_job.txt").write_text(' "/x/clang" "-cc1" ' + join(args) + "\n")
    compiler = _compiler(fakeDriver)
    keys = []
    for name in ("first", "second"):
        directory = tmp_path / name
        directory.mkdir()
        monkeypatch.chdir(directory)
        keys.append(_key(compiler, ["gfx950"]))
    assert keys[0] != keys[1]


# =========================================================================== #
# Compiler arguments
# =========================================================================== #
def test_pch_is_built_with_the_compile_arguments(fakeDriver, monkeypatch):
    compiler = _compiler(fakeDriver)
    calls = []
    monkeypatch.setattr(Component, "_invoke", lambda args, desc="": calls.append(args))
    compiler("inc", ["gfx950"], "Kernels.cpp", "Kernels.o")
    compiler("inc", ["gfx950"], "Kernels.cpp", "Kernels.o", pch_path="/c/hip.pch")
    plain, withPch = calls

    assert plain == [
        *compiler.default_args,
        "-I",
        "inc",
        "--offload-arch=gfx950",
        "Kernels.cpp",
        "-c",
        "-o",
        "Kernels.o",
    ]
    assert withPch == [
        *compiler.default_args,
        "-I",
        "inc",
        "--offload-arch=gfx950",
        "-include-pch",
        "/c/hip.pch",
        "Kernels.cpp",
        "-c",
        "-o",
        "Kernels.o",
    ]
    assert compiler.pchArgs(["gfx950"]) == [
        *compiler.default_args,
        "--offload-arch=gfx950",
        "-fpch-instantiate-templates",
        "-Xclang",
        "-emit-pch",
        "-fsyntax-only",
        "-",
    ]
    assert compiler.pchArgs(["gfx950"], preprocess=True) == [
        *compiler.default_args, "--offload-arch=gfx950", "-E", "-dD", "-"
    ]


# =========================================================================== #
# Cache
# =========================================================================== #
def test_miss_builds_and_stores_then_hits(fakeDriver, tmp_path):
    compiler = _compiler(fakeDriver)
    pchPath = HKP.HelperKernelPch().get(compiler, ["gfx950"])

    key = _key(compiler, ["gfx950"])
    assert pchPath == tmp_path / "pch_cache" / key / "hip.pch"
    assert pchPath.read_bytes() == HKP.PCH_SOURCE  # the fake driver's "PCH" is its stdin
    assert _cacheEntries(tmp_path / "pch_cache") == [key]

    assert HKP.HelperKernelPch().get(compiler, ["gfx950"]) == pchPath
    pchBuilds = [c for c in _calls(fakeDriver, "-emit-pch") if "-###" not in c]
    assert len(pchBuilds) == 1


def test_refreshes_the_entry_on_a_hit(fakeDriver):
    compiler = _compiler(fakeDriver)
    entry = HKP.HelperKernelPch().get(compiler, ["gfx950"]).parent
    old = time.time() - 10 * 24 * 3600
    os.utime(entry, (old, old))
    HKP.HelperKernelPch().get(compiler, ["gfx950"])
    assert entry.stat().st_mtime > old + 3600


def test_stale_entries_are_evicted(fakeDriver):
    compiler = _compiler(fakeDriver)
    entry = HKP.HelperKernelPch().get(compiler, ["gfx950"]).parent
    old = time.time() - (HKP.HelperKernelPch._MAX_AGE_DAYS + 1) * 24 * 3600
    os.utime(entry, (old, old))
    HKP.HelperKernelPch()
    assert not entry.exists()


def test_abandoned_temporaries_are_evicted(fakeDriver, tmp_path):
    """A killed build or removal leaves its .tmp_ directory; one still in progress is kept."""
    cacheDir = tmp_path / "pch_cache"
    old = time.time() - HKP._ABANDONED_TEMPORARY_AGE_SECS - 3600
    abandoned = [cacheDir / f".tmp_{'a' * 64}_1_x", cacheDir / f".tmp_stale_{'b' * 64}_1_2"]
    for d in abandoned:
        (d / "hip.pch").parent.mkdir(parents=True)
        (d / "hip.pch").write_bytes(b"partial")
        os.utime(d, (old, old))
    inProgress = cacheDir / f".tmp_{'c' * 64}_2_y"
    inProgress.mkdir()

    HKP.HelperKernelPch()

    assert [d.exists() for d in abandoned] == [False, False]
    assert inProgress.is_dir()


def test_interrupted_pch_build_leaves_no_temporary(fakeDriver, tmp_path, monkeypatch):
    compiler = _compiler(fakeDriver)

    def interruptedBuild(targets, source, pchPath, **kwargs):
        Path(pchPath).write_bytes(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(compiler, "buildPch", interruptedBuild)
    with pytest.raises(KeyboardInterrupt):
        HKP.HelperKernelPch().get(compiler, ["gfx950"])
    assert _cacheEntries(tmp_path / "pch_cache") == []


@pytest.mark.parametrize("disable", ["1", "yes", "ON", "true"])
def test_disable_switch(fakeDriver, tmp_path, monkeypatch, disable):
    monkeypatch.setenv("TENSILE_DISABLE_HELPER_PCH", disable)
    assert HKP.HelperKernelPch().get(_compiler(fakeDriver), ["gfx950"]) is None
    assert not (tmp_path / "pch_cache").exists()
    assert _calls(fakeDriver, "") == []


def test_no_pch_for_several_targets(fakeDriver, tmp_path):
    assert HKP.HelperKernelPch().get(_compiler(fakeDriver), ["gfx942", "gfx950"]) is None
    assert _calls(fakeDriver, "") == []


def test_no_pch_under_a_compiler_launcher(fakeDriver, monkeypatch):
    monkeypatch.setenv("Tensile_CXX_COMPILER_LAUNCHER", "ccache")
    assert HKP.HelperKernelPch().get(_compiler(fakeDriver), ["gfx950"]) is None
    assert _calls(fakeDriver, "") == []


def test_no_pch_with_save_temps(fakeDriver):
    """Clang fails a PCH build from stdin under --save-temps, and leaves a stray file."""
    compiler = Component.Compiler(str(fakeDriver / "amdclang++"), "sha1", save_temps=True)
    assert HKP.HelperKernelPch().get(compiler, ["gfx950"]) is None
    assert _calls(fakeDriver, "") == []


def test_failed_pch_build_compiles_without_a_pch(fakeDriver, tmp_path):
    (fakeDriver / "pch_build_fails").touch()
    assert HKP.HelperKernelPch().get(_compiler(fakeDriver), ["gfx950"]) is None
    assert list((tmp_path / "pch_cache").iterdir()) == []  # no entry, no temporary left


def test_failed_compiler_query_compiles_without_a_pch(fakeDriver, tmp_path):
    compiler = _compiler(fakeDriver)
    (fakeDriver / "amdclang++").unlink()
    assert HKP.HelperKernelPch().get(compiler, ["gfx950"]) is None


def test_concurrent_store_keeps_the_first_entry(fakeDriver, tmp_path):
    """A build that loses the race to store its key leaves the stored entry in place."""
    compiler = _compiler(fakeDriver)
    key = _key(compiler, ["gfx950"])
    first = tmp_path / "pch_cache" / key
    first.mkdir(parents=True)
    (first / "hip.pch").write_bytes(b"first")
    assert HKP.HelperKernelPch()._build(compiler, ["gfx950"], key) == first / "hip.pch"
    assert (first / "hip.pch").read_bytes() == b"first"
    assert _cacheEntries(tmp_path / "pch_cache") == [key]


@pytest.mark.parametrize("invalid", ["empty", "directory"])
def test_invalid_entry_is_rebuilt_then_reused(fakeDriver, tmp_path, invalid):
    compiler = _compiler(fakeDriver)
    pch = HKP.HelperKernelPch()
    key = _key(compiler, ["gfx950"])
    path = tmp_path / "pch_cache" / key / "hip.pch"
    path.parent.mkdir(parents=True)
    if invalid == "empty":
        path.touch()
    else:
        path.mkdir()

    assert pch.get(compiler, ["gfx950"]) == path
    assert path.is_file() and path.read_bytes() == HKP.PCH_SOURCE
    assert pch.get(compiler, ["gfx950"]) == path
    assert len(_pchBuilds(fakeDriver)) == 1
    assert not any(p.name.startswith(".tmp_") for p in path.parent.parent.iterdir())


def test_invalid_entry_repair_keeps_a_concurrent_valid_publication(fakeDriver, tmp_path, monkeypatch):
    compiler = _compiler(fakeDriver)
    pch = HKP.HelperKernelPch()
    key = _key(compiler, ["gfx950"])
    path = tmp_path / "pch_cache" / key / "hip.pch"
    path.parent.mkdir(parents=True)
    path.touch()
    buildPch = compiler.buildPch

    def publishWinner(targets, source, temporaryPath):
        buildPch(targets, source, temporaryPath)
        # Another worker publishes a valid entry while this worker is building its PCH.
        path.write_bytes(b"concurrent winner")

    monkeypatch.setattr(compiler, "buildPch", publishWinner)
    assert pch.get(compiler, ["gfx950"]) == path
    assert path.read_bytes() == b"concurrent winner"
    assert not any(p.name.startswith(".tmp_") for p in path.parent.parent.iterdir())


def test_busy_publication_lock_compiles_plain_and_recovers(fakeDriver, tmp_path):
    compiler = _compiler(fakeDriver)
    cache = tmp_path / "pch_cache"
    cache.mkdir()
    with FileLock(str(cache / HKP._PUBLICATION_LOCK_FILE)):
        pchPath, objPath = _compileHelpers(compiler, tmp_path)
        assert pchPath is None
        assert objPath.read_text() == "obj\n"
        assert "-include-pch" not in _calls(fakeDriver, "Kernels.cpp")[0]
        assert {p.name for p in cache.iterdir()} == {HKP._PUBLICATION_LOCK_FILE}
    assert HKP.HelperKernelPch().get(compiler, ["gfx950"]).read_bytes() == HKP.PCH_SOURCE


# =========================================================================== #
# Fallback
# =========================================================================== #
def _compileHelpers(compiler, tmp_path):
    pch = HKP.HelperKernelPch()
    pchPath = pch.get(compiler, ["gfx950"])
    objPath = tmp_path / "Kernels.o"
    _compileHelperSource(compiler, pch, pchPath, "inc", ["gfx950"], "Kernels.cpp", str(objPath))
    return pchPath, objPath


def test_compiles_with_the_pch(fakeDriver, tmp_path):
    pchPath, objPath = _compileHelpers(_compiler(fakeDriver), tmp_path)
    assert objPath.exists()
    compiles = _calls(fakeDriver, "Kernels.cpp")
    assert len(compiles) == 1 and f"-include-pch {pchPath}" in compiles[0]


def test_stale_pch_falls_back_and_is_rebuilt(fakeDriver, tmp_path):
    compiler = _compiler(fakeDriver)
    pchPath = HKP.HelperKernelPch().get(compiler, ["gfx950"])
    (fakeDriver / "stale_pch").touch()

    _, objPath = _compileHelpers(compiler, tmp_path)

    assert objPath.exists()
    compiles = _calls(fakeDriver, "Kernels.cpp")
    assert ["-include-pch" in c for c in compiles] == [True, False]
    assert not pchPath.parent.exists()  # discarded ...
    assert _cacheEntries(tmp_path / "pch_cache") == []
    (fakeDriver / "stale_pch").unlink()
    assert HKP.HelperKernelPch().get(compiler, ["gfx950"]) == pchPath  # ... and built again


def _pchBuilds(driverDir):
    return [c for c in _calls(driverDir, "-emit-pch") if "-###" not in c]


def test_a_pch_rejected_after_its_rebuild_is_not_used_again(fakeDriver, tmp_path, capsys):
    """A compiler that rejects every PCH of a key costs one rebuild, not a PCH build and a
    failed compile per helper compile."""
    compiler = _compiler(fakeDriver)
    (fakeDriver / "stale_pch").touch()

    for _ in range(5):
        _, objPath = _compileHelpers(compiler, tmp_path)
        assert objPath.exists()

    assert len(_pchBuilds(fakeDriver)) == 2
    compiles = _calls(fakeDriver, "Kernels.cpp")
    # Rejected, retried; rebuilt, rejected again, retried; then once each without the PCH.
    assert ["-include-pch" in c for c in compiles] == [
        True,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert capsys.readouterr().out.count("PCH disabled for this run") == 1
    # Only this key: another target still gets its PCH.
    assert HKP.HelperKernelPch().get(compiler, ["gfx942"]) is not None


def test_source_error_is_raised_and_keeps_the_pch(fakeDriver, tmp_path):
    compiler = _compiler(fakeDriver)
    (fakeDriver / "compile_fails").touch()
    with pytest.raises(RuntimeError, match="bad kernel"):
        _compileHelpers(compiler, tmp_path)
    compiles = _calls(fakeDriver, "Kernels.cpp")
    assert ["-include-pch" in c for c in compiles] == [True, False]
    assert HKP.HelperKernelPch().get(compiler, ["gfx950"]).exists()


def test_no_pch_compiles_once(fakeDriver, tmp_path, monkeypatch):
    monkeypatch.setenv("TENSILE_DISABLE_HELPER_PCH", "1")
    _, objPath = _compileHelpers(_compiler(fakeDriver), tmp_path)
    assert objPath.exists()
    compiles = _calls(fakeDriver, "Kernels.cpp")
    assert len(compiles) == 1 and "-include-pch" not in compiles[0]


@pytest.mark.parametrize("error", [PermissionError, FileNotFoundError])
def test_inaccessible_cache_compiles_without_a_pch(fakeDriver, tmp_path, monkeypatch, error):
    """An optional cache must not fail a build when permissions change or eviction races."""
    cacheDir = tmp_path / "pch_cache"
    cacheDir.mkdir()
    iterdir = Path.iterdir

    def cacheIterdir(path):
        if path == cacheDir:
            raise error("cannot read PCH cache")
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", cacheIterdir)
    pchPath, objPath = _compileHelpers(_compiler(fakeDriver), tmp_path)
    assert pchPath is None
    assert objPath.read_text() == "obj\n"
    compiles = _calls(fakeDriver, "Kernels.cpp")
    assert len(compiles) == 1 and "-include-pch" not in compiles[0]
    assert _pchBuilds(fakeDriver) == []


@pytest.mark.parametrize("job", [' "/x/clang" "-cc1" "-I"', "unrecognized driver output"])
def test_unusable_header_search_query_compiles_without_a_pch(fakeDriver, tmp_path, job):
    (fakeDriver / "compile_job.txt").write_text(job + "\n")
    pchPath, objPath = _compileHelpers(_compiler(fakeDriver), tmp_path)
    assert pchPath is None
    assert objPath.read_text() == "obj\n"
    assert len(_calls(fakeDriver, "Kernels.cpp")) == 1
    assert _pchBuilds(fakeDriver) == []


@pytest.mark.parametrize("failure", ["error", "empty"])
def test_failed_header_preprocessing_compiles_without_a_pch(fakeDriver, tmp_path, failure):
    if failure == "error":
        (fakeDriver / "preprocess_fails").touch()
    else:
        (fakeDriver / "preprocessed_headers.txt").write_text("")
    pchPath, objPath = _compileHelpers(_compiler(fakeDriver), tmp_path)
    assert pchPath is None
    assert objPath.read_text() == "obj\n"
    assert len(_calls(fakeDriver, "Kernels.cpp")) == 1
    assert _pchBuilds(fakeDriver) == []


# =========================================================================== #
# The real compiler
# =========================================================================== #
REAL_COMPILER = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "bin" / "amdclang++"


@pytest.mark.skipif(not REAL_COMPILER.exists(), reason="needs a ROCm amdclang++")
@pytest.mark.parametrize("header", ["hip/hip_fp8.h", "hip/amd_detail/amd_hip_fp8.h"])
@pytest.mark.parametrize("search", ["environment", "build"])
def test_real_compiler_detects_new_headers_in_unchanged_search_directory(
    tmp_path, monkeypatch, header, search
):
    """A new direct or transitive header can shadow unchanged files recorded in the old PCH."""
    for name in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH"):
        monkeypatch.delenv(name, raising=False)
    rocm = REAL_COMPILER.resolve().parents[3]
    monkeypatch.setenv("HIP_PATH", str(rocm))
    monkeypatch.setenv("TENSILE_HELPER_PCH_DIR", str(tmp_path / "pch_cache"))
    monkeypatch.delenv("TENSILE_DISABLE_HELPER_PCH", raising=False)
    monkeypatch.delenv("Tensile_CXX_COMPILER_LAUNCHER", raising=False)
    monkeypatch.setattr(HKP, "_rejections", {})
    overlay = tmp_path / "include"
    overlay.mkdir()
    if search == "environment":
        monkeypatch.setenv("CPATH", str(overlay))
    compiler = Component.Compiler(str(REAL_COMPILER), "sha1")
    pch = HKP.HelperKernelPch()
    includeDir = overlay if search == "build" else None
    first = pch.get(compiler, ["gfx950"], includeDir)
    assert first is not None
    assert pch.get(compiler, ["gfx950"], includeDir) == first
    if search == "build":
        otherBuild = tmp_path / "other_build"
        otherBuild.mkdir()
        assert pch.get(compiler, ["gfx950"], otherBuild) == first

    replacement = overlay / header
    replacement.parent.mkdir(parents=True, exist_ok=True)
    stock = (rocm / "include" / header).read_text()
    guard = re.search(r"(?m)^#ifndef (\w+)\n#define \1[ \t]*$", stock)
    assert guard is not None
    # Keep HIP's own guard: a new wrapper guard would let the old PCH reparse this header.
    replacement.write_text(
        stock[:guard.end()] + "\n#define PCH_TEST_VALUE 2\n" + stock[guard.end():]
    )
    # Transitive HIP headers use quoted sibling includes; preserve their original contents.
    for sibling in (rocm / "include" / header).parent.iterdir():
        if sibling.name != replacement.name:
            (replacement.parent / sibling.name).symlink_to(sibling, target_is_directory=sibling.is_dir())
    second = pch.get(compiler, ["gfx950"], includeDir)
    assert second is not None and second != first
    source = tmp_path / "Kernels.cpp"
    source.write_text(
        "#include <hip/hip_fp8.h>\n"
        "#ifndef PCH_TEST_VALUE\n#define PCH_TEST_VALUE 1\n#endif\n"
        "static_assert(PCH_TEST_VALUE == 2);\n"
        "__global__ void k(int* p) { *p = PCH_TEST_VALUE; }\n"
    )
    args = (str(overlay), ["gfx950"], str(source))
    compiler(*args, str(tmp_path / "with_pch.o"), pch_path=str(second))
    compiler(*args, str(tmp_path / "plain.o"))
    assert pch.get(compiler, ["gfx950"], includeDir) == second

    # A macro unused while parsing the PCH still affects later helper source. Keep size/mtime
    # unchanged to prove the key sees macro contents rather than relying on clang's stat check.
    info = replacement.stat()
    replacement.write_text(replacement.read_text().replace("PCH_TEST_VALUE 2", "PCH_TEST_VALUE 3"))
    os.utime(replacement, ns=(info.st_atime_ns, info.st_mtime_ns))
    third = pch.get(compiler, ["gfx950"], includeDir)
    assert third is not None and third != second
    source.write_text(source.read_text().replace("PCH_TEST_VALUE == 2", "PCH_TEST_VALUE == 3"))
    compiler(*args, str(tmp_path / "macro_with_pch.o"), pch_path=str(third))


@pytest.mark.skipif(not REAL_COMPILER.exists(), reason="needs a ROCm amdclang++")
@pytest.mark.parametrize("environment", ["CPATH", "CPLUS_INCLUDE_PATH"])
@pytest.mark.parametrize("relative", [False, True])
def test_real_compiler_uses_new_header_search_paths(tmp_path, monkeypatch, environment, relative):
    """A still-valid PCH from another include path can silently retain the old header value."""
    for name in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TENSILE_HELPER_PCH_DIR", str(tmp_path / "pch_cache"))
    monkeypatch.delenv("TENSILE_DISABLE_HELPER_PCH", raising=False)
    monkeypatch.delenv("Tensile_CXX_COMPILER_LAUNCHER", raising=False)
    monkeypatch.setattr(HKP, "_rejections", {})
    compiler = Component.Compiler(str(REAL_COMPILER), "sha1")
    pch = HKP.HelperKernelPch()
    paths = []
    for name, value in (("first", 1), ("second", 2)):
        directory = tmp_path / name
        headers = directory / "include" / "hip"
        headers.mkdir(parents=True)
        (headers / "hip_fp8.h").write_text(
            "#ifndef PCH_TEST_HEADER\n#define PCH_TEST_HEADER\n"
            "#include_next <hip/hip_fp8.h>\n"
            f"#define PCH_TEST_VALUE {value}\n#endif\n"
        )
        monkeypatch.chdir(directory)
        monkeypatch.setenv(environment, "include" if relative else str(directory / "include"))
        paths.append(pch.get(compiler, ["gfx950"]))
        assert paths[-1] is not None
    assert paths[0] != paths[1]
    source = tmp_path / "Kernels.cpp"
    source.write_text(
        "#include <hip/hip_fp8.h>\nstatic_assert(PCH_TEST_VALUE == 2);\n"
        "__global__ void k(int* p) { *p = PCH_TEST_VALUE; }\n"
    )
    args = (str(tmp_path), ["gfx950"], str(source))
    # Compile directly: a stale value must fail the assertion, not pass via the retry fallback.
    compiler(*args, str(tmp_path / "with_pch.o"), pch_path=str(paths[1]))
    compiler(*args, str(tmp_path / "plain.o"))
    assert pch.get(compiler, ["gfx950"]) == paths[1]


@pytest.mark.skipif(not REAL_COMPILER.exists(), reason="needs a ROCm amdclang++")
def test_real_compiler_keeps_the_pch_across_a_header_touch_and_rekeys_on_an_edit(
    tmp_path, monkeypatch
):
    """The key covers the preprocessed HIP headers, so the PCH survives a change of header
    mtime alone (a reinstall of identical headers, hosts sharing the cache), and an edit to a
    header selects a new PCH built from the edited header."""
    rocm = REAL_COMPILER.resolve().parents[3]  # <rocm>/lib/llvm/bin/clang++
    hip = tmp_path / "hip"
    shutil.copytree(rocm / "include" / "hip", hip / "include" / "hip")
    for entry in (rocm / "include").iterdir():
        if entry.name != "hip":
            (hip / "include" / entry.name).symlink_to(entry)
    shutil.copytree(rocm / "share" / "hip", hip / "share" / "hip")
    monkeypatch.setenv("HIP_PATH", str(hip))
    monkeypatch.setenv("TENSILE_HELPER_PCH_DIR", str(tmp_path / "pch_cache"))
    monkeypatch.setattr(HKP, "_rejections", {})
    monkeypatch.delenv("TENSILE_DISABLE_HELPER_PCH", raising=False)
    monkeypatch.delenv("Tensile_CXX_COMPILER_LAUNCHER", raising=False)
    (tmp_path / "Kernels.cpp").write_text(
        "#include <hip/hip_runtime.h>\n__global__ void k(int* p) { *p = 1; }\n"
    )
    compiler = Component.Compiler(str(REAL_COMPILER), "sha1")
    pch = HKP.HelperKernelPch()
    pchPath = pch.get(compiler, ["gfx950"])
    assert pchPath is not None
    # The driver names the HIP include directory with -idirafter, or with -internal-isystem
    # since llvm/llvm-project#238058 moved it ahead of the system headers.
    hipInclude = hip / "include"
    searchPaths = HKP._headerSearchPaths(compiler.pchArgs(["gfx950"]))
    assert any(
        p in (f"-idirafter {hipInclude}", f"-internal-isystem {hipInclude}")
        for p in searchPaths
    )

    args = (str(tmp_path), ["gfx950"], str(tmp_path / "Kernels.cpp"), str(tmp_path / "k.o"))
    compiler(*args, pch_path=str(pchPath))

    header = hip / "include" / "hip" / "hip_runtime.h"
    mtime = header.stat().st_mtime + 60
    os.utime(header, (mtime, mtime))
    assert HKP.HelperKernelPch().get(compiler, ["gfx950"]) == pchPath
    # Compile directly: a rejected PCH must fail the test, not pass via the retry fallback.
    compiler(*args, pch_path=str(pchPath))

    with header.open("a") as f:
        f.write("\n#define TENSILE_HELPER_PCH_TEST_EDIT 1\n")
    editedPath = HKP.HelperKernelPch().get(compiler, ["gfx950"])
    assert editedPath is not None and editedPath != pchPath
    # hip_runtime.h's include guard comes from the PCH, so the macro can only come from it too.
    (tmp_path / "Kernels.cpp").write_text(
        "#include <hip/hip_runtime.h>\n"
        "static_assert(TENSILE_HELPER_PCH_TEST_EDIT == 1);\n"
        "__global__ void k(int* p) { *p = 1; }\n"
    )
    compiler(*args, pch_path=str(editedPath))
