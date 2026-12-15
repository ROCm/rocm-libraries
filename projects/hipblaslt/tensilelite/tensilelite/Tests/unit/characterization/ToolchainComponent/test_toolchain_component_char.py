################################################################################
# Characterization tests for tensilelite.Toolchain.Component
#
# ADD-ONLY: pins current behavior of the ROCm toolchain wrapper classes
# (Component / Assembler / Compiler / Bundler / Linker) and the module helpers
# (_invoke, _getVersion, get_rocm_version).
#
# Real subprocess work is avoided by stubbing module-level `_invoke` (the single
# subprocess chokepoint for the __call__ methods) and `_getVersion` (the version
# probe run in every __init__). Argument *construction* is what we pin — the
# exact argv each wrapper hands to the toolchain.
################################################################################
import importlib
from pathlib import Path, PureWindowsPath

import pytest

pytestmark = pytest.mark.unit

C = importlib.import_module("tensilelite.Toolchain.Component")
SemanticVersion = importlib.import_module("tensilelite.Common").SemanticVersion


@pytest.fixture
def fixed_version(monkeypatch):
    """Make every Component.__init__ version probe deterministic & subprocess-free."""
    monkeypatch.setattr(C, "_getVersion", lambda *a, **k: SemanticVersion(1, 2, 3))
    return SemanticVersion(1, 2, 3)


@pytest.fixture
def captured_invoke(monkeypatch):
    """Replace _invoke with a recorder; returns the list of arg-lists captured."""
    calls = []

    def _rec(args, desc=""):
        calls.append(list(args))
        return b"stubbed"

    monkeypatch.setattr(C, "_invoke", _rec)
    return calls


# ---------------------------------------------------------------------------
# _invoke
# ---------------------------------------------------------------------------
def test_invoke_success_returns_output():
    out = C._invoke(["echo", "hello"], "echo test")
    assert out.strip() == b"hello"


def test_invoke_failure_raises_runtimeerror():
    with pytest.raises(RuntimeError, match="Error with"):
        C._invoke(["false"], "failing command")


# ---------------------------------------------------------------------------
# _getVersion
# ---------------------------------------------------------------------------
def test_get_version_match(monkeypatch):
    monkeypatch.setattr(C, "validateToolchain", lambda x: x)

    class _R:
        stdout = b"clang version 17.0.5-rc1 extra"

    monkeypatch.setattr(C, "run", lambda *a, **k: _R())
    v = C._getVersion("amdclang++", "--version", r"version\s+([\d.]+)")
    assert v == SemanticVersion(17, 0, 5)


def test_get_version_no_match_raises(monkeypatch):
    monkeypatch.setattr(C, "validateToolchain", lambda x: x)

    class _R:
        stdout = b"no version here"

    monkeypatch.setattr(C, "run", lambda *a, **k: _R())
    with pytest.raises(RuntimeError, match="Failed to get version"):
        C._getVersion("amdclang++", "--version", r"version\s+([\d.]+)")


def test_get_rocm_version_uses_rocm_version_env(monkeypatch, tmp_path):
    """ROCM_VERSION env var takes priority over all other sources."""
    monkeypatch.setenv("ROCM_VERSION", "6.4.0")
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("HIP_PATH", raising=False)
    assert C.get_rocm_version() == SemanticVersion(6, 4, 0)


def test_get_rocm_version_rejects_info_version_only(monkeypatch, tmp_path):
    """get_rocm_version raises when only .info/version exists.

    .info/version contains the ROCm release version (e.g. 6.4.0) which lacks
    the HIP build number needed for feature gating. It is intentionally excluded
    from the discovery chain; callers must set ROCM_VERSION or provide a ROCm
    install that includes share/hip/version or include/hip/hip_version.h.
    """
    info_dir = tmp_path / ".info"
    info_dir.mkdir()
    (info_dir / "version").write_text("6.4.0")
    monkeypatch.delenv("ROCM_VERSION", raising=False)
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    # HIP_PATH is the second root the chain tries; a real one set in the environment
    # would answer before the chain could reach its failure.
    monkeypatch.delenv("HIP_PATH", raising=False)
    import shutil as _shutil
    monkeypatch.setattr(_shutil, "which", lambda name: None)
    monkeypatch.setattr(C, "_DEFAULT_ROCM_ROOT", tmp_path / "nonexistent")
    with pytest.raises(RuntimeError, match="Failed to get ROCm version"):
        C.get_rocm_version()


@pytest.mark.parametrize(
    "exe_depth, version_str, expected_version",
    [
        pytest.param(
            1,
            "#define HIP_VERSION_MAJOR 10\n#define HIP_VERSION_MINOR 1\n#define HIP_VERSION_PATCH 0\n",
            SemanticVersion(10, 1, 0),
            id="dist_bin_layout",
        ),
        pytest.param(
            3,
            "#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 2\n#define HIP_VERSION_PATCH 53211\n",
            SemanticVersion(7, 2, 53211),
            id="dist_lib_llvm_bin_layout",
        ),
    ],
)
def test_get_rocm_version_path_fallback_hip_version_h(
    monkeypatch, tmp_path, exe_depth, version_str, expected_version
):
    """PATH fallback parses hip_version.h when ROCM_PATH/HIP_PATH are absent.

    In TheRock CI builds ROCm tools such as amdclang++ are on PATH but
    ROCM_PATH is not set and /opt/rocm does not exist. get_rocm_version()
    walks up from the found executable's directory (up to 5 levels) looking
    for share/hip/version then include/hip/hip_version.h then .info/version.
    Two typical layouts are exercised: dist/bin/ (1 level up to dist/) and
    dist/lib/llvm/bin/ (3 levels up to dist/).
    """
    # Build a fake executable nested exe_depth directories under tmp_path.
    parts = ["sub"] * exe_depth + ["bin"]
    bin_dir = tmp_path
    for p in parts:
        bin_dir = bin_dir / p
    bin_dir.mkdir(parents=True)
    exe = bin_dir / "amdclang++"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)

    # Place hip_version.h at the root of tmp_path (the "dist" level).
    hip_dir = tmp_path / "include" / "hip"
    hip_dir.mkdir(parents=True)
    (hip_dir / "hip_version.h").write_text(version_str)

    monkeypatch.delenv("ROCM_VERSION", raising=False)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("HIP_PATH", raising=False)
    # Redirect the default /opt/rocm root so the prefix loop falls through
    # to the PATH walk without reading from the real system installation.
    monkeypatch.setattr(C, "_DEFAULT_ROCM_ROOT", tmp_path / "nonexistent")
    import shutil as _shutil
    monkeypatch.setattr(_shutil, "which", lambda name: str(exe) if name == "amdclang++" else None)

    assert C.get_rocm_version() == expected_version


# ---------------------------------------------------------------------------
# get_rocm_version — error and edge-case branches
# ---------------------------------------------------------------------------

def test_parse_hip_version_invalid_raises():
    """_parse_hip_version raises RuntimeError for non-version strings."""
    with pytest.raises(RuntimeError, match="Invalid HIP version"):
        C._parse_hip_version("not-a-version")


def test_read_hip_build_version_malformed_raises(tmp_path):
    """_read_hip_build_version raises RuntimeError when version fields are missing."""
    malformed = tmp_path / "hip_version.h"
    malformed.write_text("HIP_VERSION_MAJOR = 7\n")  # MINOR and PATCH missing
    with pytest.raises(RuntimeError, match="Invalid HIP version file"):
        C._read_hip_build_version(malformed)


def test_get_rocm_version_raises_when_no_exe_found(monkeypatch, tmp_path):
    """get_rocm_version raises RuntimeError when no ROCm exe is on PATH.

    Exercises the continue branch (shutil.which returns None for all exes)
    and the final raise RuntimeError.
    """
    monkeypatch.delenv("ROCM_VERSION", raising=False)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("HIP_PATH", raising=False)
    monkeypatch.setattr(C, "_DEFAULT_ROCM_ROOT", tmp_path / "nonexistent")
    import shutil as _shutil
    monkeypatch.setattr(_shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="Failed to get ROCm version"):
        C.get_rocm_version()


def test_get_rocm_version_raises_when_walk_finds_nothing(monkeypatch, tmp_path):
    """get_rocm_version raises RuntimeError when exe is found but walk finds no version.

    Exercises the inner-loop-exhausted branch (walk completes 5 iterations
    without finding a version) and the final raise RuntimeError.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "amdclang++"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.delenv("ROCM_VERSION", raising=False)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("HIP_PATH", raising=False)
    monkeypatch.setattr(C, "_DEFAULT_ROCM_ROOT", tmp_path / "nonexistent")
    import shutil as _shutil
    monkeypatch.setattr(_shutil, "which", lambda name: str(exe) if name == "amdclang++" else None)
    with pytest.raises(RuntimeError, match="Failed to get ROCm version"):
        C.get_rocm_version()


def test_get_rocm_version_walk_breaks_at_filesystem_root(monkeypatch, tmp_path):
    """get_rocm_version breaks the walk when parent == candidate (filesystem root).

    Exercises the parent == candidate guard by using an exe path whose
    immediate parent is the filesystem root /.
    """
    monkeypatch.delenv("ROCM_VERSION", raising=False)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("HIP_PATH", raising=False)
    monkeypatch.setattr(C, "_DEFAULT_ROCM_ROOT", tmp_path / "nonexistent")
    import shutil as _shutil
    # Return a path at the filesystem root so parent == candidate on the first iteration.
    monkeypatch.setattr(_shutil, "which", lambda name: "/amdclang++" if name == "amdclang++" else None)
    with pytest.raises(RuntimeError, match="Failed to get ROCm version"):
        C.get_rocm_version()


# ---------------------------------------------------------------------------
# Component base
# ---------------------------------------------------------------------------
def test_component_properties_and_str(fixed_version):
    comp = C.Component(Path("/x/amdclang++"))
    assert comp.path == Path("/x/amdclang++")
    assert comp.version == SemanticVersion(1, 2, 3)
    assert comp.rocm_version == C.Component._rocm_version
    s = str(comp)
    assert "Component path: /x/amdclang++" in s
    assert "version: 1.2.3" in s
    assert "ROCm" in s


# ---------------------------------------------------------------------------
# Assembler
# ---------------------------------------------------------------------------
def test_assembler_default_args_and_code_object_version(fixed_version):
    asm = C.Assembler(Path("/x/amdclang++"), co_version="5", debug=True)
    assert asm.code_object_version == "5"
    assert "-mcode-object-version=5" in asm._default_args
    assert "-g" in asm._default_args  # debug=True
    assert "assembler" in asm._default_args


def test_assembler_call_wavefront64_no_true16(fixed_version, captured_invoke):
    asm = C.Assembler(Path("/x/amdclang++"), co_version="5")
    asm("gfx942", 64, "src.s", "out.o")
    args = captured_invoke[0]
    assert "-mcpu=gfx942" in args
    assert "-mwavefrontsize64" in args
    assert "-Xclangas" not in args  # gfx942 not in true16 set
    assert args[-3:] == ["src.s", "-o", "out.o"]


def test_assembler_call_true16_and_no_wavefront64(fixed_version, captured_invoke):
    asm = C.Assembler(Path("/x/amdclang++"), co_version="5")
    asm("gfx1100", 32, "src.s", "out.o")
    args = captured_invoke[0]
    assert "-mcpu=gfx1100" in args
    assert "-mno-wavefrontsize64" in args
    assert "+real-true16" in args


def test_assembler_call_missing_source_does_not_crash(fixed_version, captured_invoke):
    # srcPath need not exist for arg-construction purposes here (stubbed
    # _invoke never touches it). _retargetAssemblySource is opportunistic and
    # must not raise when the source can't be read -- the real assembler
    # invocation is what should surface a genuinely-missing source, not this
    # pre-processing helper.
    asm = C.Assembler(Path("/x/amdclang++"), co_version="5")
    asm("gfx942", 64, "does-not-exist.s", "out.o")
    assert captured_invoke[0][-3:] == ["does-not-exist.s", "-o", "out.o"]


def test_retarget_assembly_source_rewrites_mismatched_target(tmp_path):
    src = tmp_path / "k.s"
    src.write_text(
        '\t.amdgcn_target "amdgcn-amd-amdhsa--gfx900:sramecc+:xnack-"\n'
        "\tamdhsa.target: amdgcn-amd-amdhsa--gfx900:sramecc+:xnack-\n"
        "s_endpgm\n"
    )
    C.Assembler._retargetAssemblySource("gfx942", str(src))
    updated = src.read_text()
    assert '.amdgcn_target "amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-"' in updated
    assert "amdhsa.target: amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-" in updated


def test_retarget_assembly_source_leaves_matching_target_untouched(tmp_path):
    src = tmp_path / "k.s"
    original = '\t.amdgcn_target "amdgcn-amd-amdhsa--gfx942"\ns_endpgm\n'
    src.write_text(original)
    mtime_before = src.stat().st_mtime_ns
    C.Assembler._retargetAssemblySource("gfx942", str(src))
    assert src.read_text() == original
    assert src.stat().st_mtime_ns == mtime_before  # untouched -> no write happened


# ---------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------
def test_compiler_default_args_plain(fixed_version):
    comp = C.Compiler(Path("/x/amdclang++"), build_id_kind="sha1")
    assert "--build-id=sha1" in comp.default_args
    assert "-std=c++20" in comp.default_args
    assert "-fsanitize=address" not in comp.default_args
    assert "--save-temps" not in comp.default_args


def test_compiler_asan_and_save_temps(fixed_version):
    comp = C.Compiler(
        Path("/x/amdclang++"), build_id_kind="sha1", asan_build=True, save_temps=True
    )
    assert "-fsanitize=address" in comp.default_args
    assert "-shared-libasan" in comp.default_args
    assert "--save-temps" in comp.default_args


@pytest.mark.parametrize(
    "relative_bin, has_hip_header, has_bitcode, expected_layout",
    [
        pytest.param("bin", True, False, "conventional", id="conventional-sdk"),
        pytest.param("lib/llvm/bin", True, True, "split", id="staged-split-sdk"),
        pytest.param("lib/llvm/bin", True, False, None, id="headers-only"),
        pytest.param("lib/llvm/bin", False, True, None, id="bitcode-only"),
        pytest.param("Scripts", True, False, None, id="pip-launcher"),
    ],
)
def test_compiler_windows_sdk_paths(
    fixed_version, monkeypatch, tmp_path, relative_bin, has_hip_header, has_bitcode,
    expected_layout,
):
    monkeypatch.setattr(C, "os_name", "nt")
    monkeypatch.setenv("ROCM_PATH", "C:/ambient")
    root = tmp_path / "rocm"
    if has_hip_header:
        header = root / "include/hip/hip_runtime.h"
        header.parent.mkdir(parents=True)
        header.touch()
    bitcode = root / "lib/llvm/amdgcn/bitcode"
    if has_bitcode:
        bitcode.mkdir(parents=True)
        (bitcode / "ocml.bc").touch()
        (bitcode / "ockl.bc").touch()

    comp = C.Compiler(str(root / relative_bin / "clang++.exe"), build_id_kind="sha1")
    assert "-fms-extensions" in comp.default_args
    assert "-fPIC" in comp.default_args
    sdk_flags = ("--rocm-path", "--hip-path", "--hip-device-lib-path")
    paths = [
        (flag, PureWindowsPath(value))
        for flag, _, value in (str(arg).partition("=") for arg in comp.default_args)
        if flag in sdk_flags
    ]
    expected = []
    if expected_layout == "conventional":
        expected = [("--rocm-path", PureWindowsPath(root))]
    elif expected_layout == "split":
        expected = [
            ("--hip-path", PureWindowsPath(root)),
            ("--hip-device-lib-path", PureWindowsPath(bitcode)),
        ]
    assert paths == expected


def test_compiler_call_builds_arch_flags(fixed_version, captured_invoke):
    comp = C.Compiler(Path("/x/amdclang++"), build_id_kind="sha1")
    comp("/inc", ["gfx942", "gfx90a"], "k.cpp", "k.o")
    args = captured_invoke[0]
    assert "--offload-arch=gfx942" in args
    assert "--offload-arch=gfx90a" in args
    assert args[-4:] == ["k.cpp", "-c", "-o", "k.o"]
    assert "/inc" in args


# ---------------------------------------------------------------------------
# Bundler
# ---------------------------------------------------------------------------
def test_bundler_targets(fixed_version, monkeypatch):
    monkeypatch.setattr(C, "_invoke", lambda args, desc="": b"line1\nline2\n")
    b = C.Bundler(Path("/x/clang-offload-bundler"))
    assert b.targets("obj.o") == ["line1", "line2", ""]


def test_bundler_compress(fixed_version, captured_invoke):
    b = C.Bundler(Path("/x/clang-offload-bundler"))
    b.compress("src.co", "dst.co", "gfx942")
    args = captured_invoke[0]
    assert "--compress" in args
    assert any("gfx942" in str(a) for a in args)
    assert f"--output=dst.co" in args


def test_bundler_unbundle_call(fixed_version, captured_invoke):
    b = C.Bundler(Path("/x/clang-offload-bundler"))
    b("the-target", "src.o", "dst.co")
    args = captured_invoke[0]
    assert "--unbundle" in args
    assert "--targets=the-target" in args
    assert "--input=src.o" in args


# ---------------------------------------------------------------------------
# Linker
# ---------------------------------------------------------------------------
def test_linker_default_args(fixed_version):
    lk = C.Linker("/x/amdclang++", build_id_kind="sha1")
    assert "--target=amdgcn-amd-amdhsa" in lk.default_args
    assert "--build-id=sha1" in lk.default_args


def test_linker_use_response_file_posix_short_false(fixed_version):
    lk = C.Linker("/x/amdclang++", build_id_kind="sha1")
    assert lk._use_response_file(["a", "b"]) is False


def test_linker_call_short_no_response_file(fixed_version, captured_invoke):
    lk = C.Linker("/x/amdclang++", build_id_kind="sha1")
    lk(["a.o", "b.o"], "out.co")
    args = captured_invoke[0]
    assert "a.o" in args and "b.o" in args
    assert args[-2:] == ["-o", "out.co"]
    assert "@clang_args.txt" not in args


def test_linker_call_long_uses_response_file(fixed_version, captured_invoke, tmp_path, monkeypatch):
    monkeypatch.setattr(C.Linker, "_use_response_file", lambda self, args: True)
    lk = C.Linker("/x/amdclang++", build_id_kind="sha1")
    dest = tmp_path / "out.co"
    lk(["a.o", "b.o"], str(dest))
    args = captured_invoke[0]
    assert f"@{dest}.linker_args" in args
    assert (tmp_path / "out.co.linker_args").read_text() == "a.o b.o"


def test_linker_response_file_is_named_after_its_code_object(fixed_version, tmp_path):
    """Builds covering architectures that share an ISA link from one working
    directory, so a shared response file name lets one link the other's
    objects."""
    lk = C.Linker("/x/amdclang++", build_id_kind="sha1")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    lk._response_file_args(["plain.o"], str(tmp_path / "a" / "TensileLibrary.co.raw"))
    lk._response_file_args(["strict.o"], str(tmp_path / "b" / "TensileLibrary.co.raw"))

    assert (tmp_path / "a" / "TensileLibrary.co.raw.linker_args").read_text() == "plain.o"
    assert (tmp_path / "b" / "TensileLibrary.co.raw.linker_args").read_text() == "strict.o"


def test_linker_response_file_args_windows(fixed_version, tmp_path, monkeypatch):
    monkeypatch.setattr(C, "os_name", "nt")
    lk = C.Linker("/x/amdclang++", build_id_kind="sha1")
    dest = tmp_path / "out.co"
    out = lk._response_file_args(["a\\b.o", "c.o"], str(dest))
    assert f"@{dest}.linker_args" in out
    # backslashes are doubled on Windows
    assert (tmp_path / "out.co.linker_args").read_text() == "a\\\\b.o c.o"


def test_linker_use_response_file_windows_true(fixed_version, monkeypatch):
    monkeypatch.setattr(C, "os_name", "nt")
    lk = C.Linker("/x/amdclang++", build_id_kind="sha1")
    assert lk._use_response_file(["a"]) is True
