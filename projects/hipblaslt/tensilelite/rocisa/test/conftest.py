# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared fixtures for the rocisa tests.

rocisa keeps one process-wide target (ISA and wavefront size). ``use_isa`` selects it
for a test and puts the previous one back afterwards, so tests do not leak their target
into each other. ``assemble`` runs the ROCm assembler on generated text.
"""

from contextlib import contextmanager
from functools import lru_cache
import importlib.util
import os
import shutil
import subprocess
import sys

import pytest

import rocisa

DEFAULT_ISA = (9, 4, 2)


@lru_cache(maxsize=1)
def _detect_rocm_sdk_root():
    """Return the pip-installed ROCm SDK root if available, else None."""
    cmd = None
    if importlib.util.find_spec("rocm_sdk") is not None:
        cmd = [sys.executable, "-m", "rocm_sdk", "path", "--root"]
    else:
        cli = shutil.which("rocm-sdk")
        if cli is not None:
            cmd = [cli, "path", "--root"]
    if cmd is None:
        return None
    try:
        result = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    root = result.stdout.strip()
    return root if result.returncode == 0 and root else None


def _rocm_roots():
    rocm_path = os.environ.get("ROCM_PATH")
    if rocm_path:
        roots = [p for p in rocm_path.split(os.pathsep) if p]
        if roots:
            return roots
    sdk_root = _detect_rocm_sdk_root()
    if sdk_root:
        return [sdk_root]
    return ["/opt/rocm"]


def _rocm_tool(name):
    # Prefer lib/llvm/bin over bin: in pip-installed ROCm wheels (_rocm_sdk_devel),
    # <root>/bin/amdclang++ is hardlinked without its sibling amdllvm
    # (ROCm/TheRock#7141), whereas <root>/lib/llvm/bin/amdclang++ sits beside
    # amdllvm (and /opt/rocm/bin/amdclang++ symlinks there too).
    search_dirs = [
        os.path.join(prefix, sub)
        for prefix in _rocm_roots()
        for sub in (os.path.join("lib", "llvm", "bin"), "bin")
    ]
    return shutil.which(name, path=os.pathsep.join(search_dirs))


def _select_isa(isa, wave=64):
    ti = rocisa.rocIsa.getInstance()
    ti.init(isa, _rocm_tool("amdclang++") or "amdclang++", False)
    ti.setKernel(isa, wave)
    return ti


def _is_empty_isa_info(info):
    return not (info.asmCaps or info.archCaps or info.regCaps or info.asmBugs)


def _isa_info_snapshot(info):
    return (
        dict(info.asmCaps),
        dict(info.archCaps),
        dict(info.regCaps),
        dict(info.asmBugs),
    )


@contextmanager
def _preserve_rocisa_kernel_state():
    """Restore native rocisa's active kernel, register tracking, options, and cache hygiene.

    Newly inserted empty ``IsaInfo`` entries (cold ``operator[]`` lookups) are
    dropped and pre-existing entries removed or replaced via ``setData`` are
    restored; newly added non-empty entries are retained as compiler-probe cache
    entries so tests do not re-probe the assembler on every item.
    """
    ri = rocisa.rocIsa.getInstance()
    previous_kernel = ri.getKernel()
    previous_vgpr_idx = dict(ri.getVgprIdx())
    previous_vgpr_msb = ri.getVgprMsb()
    previous_force_scaled_wmma = ri.getForceScaledWMMA()
    previous_no_comment = ri.getOutputOptions().outputNoComment
    previous_data = {
        tuple(k): (k, v, _isa_info_snapshot(v)) for k, v in ri.getData().items()
    }
    try:
        yield
    finally:
        opts = ri.getOutputOptions()
        opts.outputNoComment = previous_no_comment
        ri.setOutputOptions(opts)
        ri.setForceScaledWMMA(previous_force_scaled_wmma)
        # Native nanobind represents an unpinned kernel as (0, 0, 0) and
        # setKernel() clears m_vgpridx and m_vgprmsb before we re-populate them.
        ri.setKernel(tuple(previous_kernel.isa), previous_kernel.wavefrontSize)
        for name, idx in previous_vgpr_idx.items():
            ri.setVgprIdx(name, idx)
        ri.setVgprMsb(previous_vgpr_msb)
        current_data = {tuple(k): (k, v) for k, v in ri.getData().items()}
        needs_restore = False
        for isa, (_pk, _pv, prev_snap) in previous_data.items():
            pair = current_data.get(isa)
            if pair is None or _isa_info_snapshot(pair[1]) != prev_snap:
                needs_restore = True
                break
        if not needs_restore:
            for isa, (_ck, cv) in current_data.items():
                if isa not in previous_data and _is_empty_isa_info(cv):
                    needs_restore = True
                    break
        if needs_restore:
            restored = {pk: pv for pk, pv, _snap in previous_data.values()}
            for isa, (ck, cv) in current_data.items():
                if isa not in previous_data and not _is_empty_isa_info(cv):
                    restored[ck] = cv
            ri.setData(restored)


def _drop_empty_rocisa_cache_entries():
    ri = rocisa.rocIsa.getInstance()
    data = ri.getData()
    non_empty = {k: v for k, v in data.items() if not _is_empty_isa_info(v)}
    if len(non_empty) != len(data):
        ri.setData(non_empty)


@pytest.fixture(scope="session", autouse=True)
def _clean_rocisa_collection_cache():
    """Drop empty rocIsa cache entries inserted during collection before tests run."""
    _drop_empty_rocisa_cache_entries()


@pytest.fixture(scope="module", autouse=True)
def _isolate_rocisa_state_module():
    with _preserve_rocisa_kernel_state():
        yield


def _needs_class_rocisa_guard(request):
    if request.cls is not None:
        return True
    item = getattr(request, "_pyfuncitem", None)
    finfo = getattr(item, "_fixtureinfo", None)
    name2defs = getattr(finfo, "name2fixturedefs", None)
    if name2defs is None:
        return True
    return any(
        fd.scope == "class"
        for name in request.fixturenames
        if name != "_isolate_rocisa_state_class"
        for fd in name2defs.get(name, ())
    )


@pytest.fixture(scope="class", autouse=True)
def _isolate_rocisa_state_class(request):
    if not _needs_class_rocisa_guard(request):
        yield
        return
    with _preserve_rocisa_kernel_state():
        yield


@pytest.fixture(autouse=True)
def _isolate_rocisa_state():
    with _preserve_rocisa_kernel_state():
        yield


@pytest.fixture
def use_isa():
    """Start the test on gfx942 (wave64) and return ``use_isa(isa, wave=64)`` to switch.

    Whatever target was active before the test is restored afterwards. A module whose
    tests never switch can still opt in with
    ``pytestmark = pytest.mark.usefixtures("use_isa")``.
    """
    with _preserve_rocisa_kernel_state():
        _select_isa(DEFAULT_ISA)
        yield _select_isa


@pytest.fixture
def assemble(tmp_path):
    """Run the ROCm assembler via ``assemble(text, arch, wave=None)``.

    Trailing ``//`` comments are stripped first. The test is skipped when ROCm's clang is
    not installed. By default the target selects the wave size. The result is the finished
    ``subprocess.CompletedProcess``.
    """
    clang = _rocm_tool("clang")
    if clang is None:
        pytest.skip("ROCm clang not found")

    def run(text, arch, *, wave=None):
        src = tmp_path / "generated.s"
        src.write_text("\n".join(line.split("//")[0].rstrip() for line in text.splitlines()) + "\n")
        wave_args = {None: [], 32: ["-mno-wavefrontsize64"], 64: ["-mwavefrontsize64"]}[wave]
        return subprocess.run(
            [clang, "-x", "assembler", "-target", "amdgcn-amd-amdhsa", f"-mcpu={arch}", "-c",
             *wave_args, str(src), "-o", str(tmp_path / "generated.o")],
            capture_output=True, text=True)

    return run
