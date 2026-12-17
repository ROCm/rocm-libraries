# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Choose, preload and check the libhipblaslt that hipblaslt._core binds to.

The lookup order is HIPBLASLT_PY_LIBRARY, then the rocm-sdk wheels, then the build-time library, then
ROCM_PATH, then ROCM_HOME. The chosen library is preloaded by full path, so _core's NEEDED entry binds to it.

Everything above load() is a pure function of its arguments, so the tests can drive every case on
any platform without a second ROCm.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import ntpath
import os
import posixpath
import stat
import sys
import warnings
import dataclasses
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, NamedTuple, Sequence

__all__ = [
    "LIBRARY_ENV",
    "build_runtime_warning",
    "Candidate",
    "candidate_libraries",
    "check_bound",
    "check_companions",
    "check_hip_runtime_before_load",
    "check_override_can_take_effect",
    "check_file_name_on_windows",
    "check_runtime_matches_core",
    "check_single_hip_runtime",
    "check_single_hipblaslt",
    "check_soname",
    "choose_library",
    "compatible_already_loaded",
    "dependencies_to_preload",
    "elf_dynamic",
    "ElfDynamic",
    "hip_runtime_to_preload",
    "HipblasLtLoadError",
    "HipblasLtLoadWarning",
    "is_build_library",
    "loaded_hip_runtimes",
    "loaded_hipblaslt",
    "LoadInfo",
    "matches_lib_name",
    "not_the_build_warning",
    "override_warning",
    "parse_maps",
    "pe_export_name",
    "pe_imports",
    "unknown_binding_warning",
    "version_mismatch_warning",
    "windows_dirs_to_register",
    "windows_dll_dirs",
]

LIBRARY_ENV = "HIPBLASLT_PY_LIBRARY"

_log = logging.getLogger("hipblaslt")


class HipblasLtLoadError(ImportError):
    """The process can't use the hipBLASLt that was asked for, or uses a mixed set of libraries."""


class HipblasLtLoadWarning(RuntimeWarning):
    """The loaded hipBLASLt works, but probably isn't the one you meant."""


@dataclass(frozen=True)
class Candidate:
    path: str
    source: (
        str  # "HIPBLASLT_PY_LIBRARY", "rocm-sdk", "ROCM_PATH", "ROCM_HOME" or "build"
    )


@dataclass(frozen=True)
class LoadInfo:
    path: str
    source: str
    preloaded: bool
    hip_runtime: str = ""  # the HIP runtime _core is bound to, once it's imported
    build: bool = False  # the chosen file is the build-time library


def library_file_name(platform: str, lib_name: str = "") -> str:
    """The file name _core's dependency uses: the build's SONAME or DLL name, if recorded."""
    return lib_name or (
        "libhipblaslt.dll" if platform == "win32" else "libhipblaslt.so.1"
    )


def companion_stems(platform: str) -> tuple[str, ...]:
    # There's no rocRoller on Windows.
    if platform == "win32":
        return ("libtensilelite-host", "origami")
    return ("libtensilelite-host", "liborigami", "librocroller")


def _root_lib_dir(root: str, platform: str) -> str:
    return os.path.join(root, "bin" if platform == "win32" else "lib")


def candidate_libraries(
    environ: Mapping[str, str],
    platform: str,
    rocm_sdk_libraries: Sequence[str],
    build_lib_dir: str,
    lib_name: str = "",
) -> list[Candidate]:
    """Every place to look, in lookup order. Existence is checked by choose_library."""
    name = library_file_name(platform, lib_name)
    out = []
    override = _absolute(environ.get(LIBRARY_ENV, ""), platform)
    if override:
        out.append(Candidate(override, LIBRARY_ENV))
    out += [Candidate(p, "rocm-sdk") for p in rocm_sdk_libraries]
    if build_lib_dir:
        out.append(Candidate(os.path.join(build_lib_dir, name), "build"))
    for var in ("ROCM_PATH", "ROCM_HOME"):
        root = environ.get(var)
        if root:
            out.append(
                Candidate(os.path.join(_root_lib_dir(root, platform), name), var)
            )
    return out


def _absolute(path: str, platform: str) -> str:
    """`path` made absolute (with ~ expanded), so the file checked is the file loaded: dlopen
    of a bare name would search the library path instead. "" stays ""."""
    if not path:
        return ""
    pm = _pathmod(platform)
    return pm.abspath(pm.expanduser(path))


def choose_library(
    candidates: Sequence[Candidate], exists: Callable[[str], bool]
) -> Candidate:
    """The first candidate that exists. An override that doesn't exist is an error, not a skip."""
    for c in candidates:
        if exists(c.path):
            return c
        if c.source == LIBRARY_ENV:
            raise HipblasLtLoadError(
                f"{LIBRARY_ENV} is set to {c.path!r}, which doesn't exist."
            )
    raise HipblasLtLoadError(
        "Could not find libhipblaslt. Looked in: "
        + ", ".join(f"{c.path} ({c.source})" for c in candidates)
        + f". Install the rocm-sdk wheels, set ROCM_PATH, or set {LIBRARY_ENV}."
    )


def _pathmod(platform: str):
    return ntpath if platform == "win32" else posixpath


def _canon(path: str, platform: str) -> str:
    """Normalized path for comparisons. Symlinks resolve only when `platform` is this host's."""
    pm = _pathmod(platform)
    if (platform == "win32") == (sys.platform == "win32"):
        path = os.path.realpath(path)
    return pm.normcase(pm.normpath(path))


def _base(path: str, platform: str) -> str:
    return _pathmod(platform).basename(path).lower()


def _same_file(a: str, b: str, platform: str) -> bool:
    if (platform == "win32") == (sys.platform == "win32"):
        try:
            return os.path.samefile(a, b)
        except OSError:
            pass
    return _canon(a, platform) == _canon(b, platform)


def _name(path: str, platform: str, soname_of: Callable[[str], str] | None) -> str:
    """What a mapped library is: its SONAME when `soname_of` can read one, since the file can be
    called anything (other-blas.so can be libhipblaslt.so.1), else its file name."""
    soname = soname_of(path) if soname_of else ""
    return soname.lower() if soname else _base(path, platform)


def loaded_hipblaslt(
    loaded: Iterable[str],
    platform: str,
    soname_of: Callable[[str], str] | None = None,
) -> list[str]:
    """The libhipblaslt files among the process's loaded libraries, deduplicated."""
    out: list[str] = []
    for p in loaded:
        b = _name(p, platform, soname_of)
        hit = (
            b == "libhipblaslt.dll"
            if platform == "win32"
            else b.startswith("libhipblaslt.so")
        )
        if hit and not any(_same_file(p, q, platform) for q in out):
            out.append(p)
    return out


def matches_lib_name(path: str, lib_name: str, platform: str) -> bool:
    """True if `path` is the library `lib_name` names (libhipblaslt.so.1.5.0 is libhipblaslt.so.1)."""
    b, want = _base(path, platform), lib_name.lower()
    return b == want or (platform != "win32" and b.startswith(want + "."))


def _has_name(
    path: str, name: str, platform: str, soname_of: Callable[[str], str] | None
) -> bool:
    """True if `path` is the library `name` names: by its SONAME when that can be read, since
    the file name can say otherwise, and by its file name when it can't."""
    soname = soname_of(path) if soname_of else ""
    if soname:
        return soname == name
    return matches_lib_name(path, name, platform)


def compatible_already_loaded(
    loaded: Iterable[str],
    platform: str,
    lib_name: str,
    soname_of: Callable[[str], str] | None = None,
) -> str | None:
    """The libhipblaslt already in the process that _core can bind to, or None if there's none.

    Raises if the one loaded has a different SONAME, such as libhipblaslt.so.0 when _core needs
    libhipblaslt.so.1, whatever its file is called: _core would then load a second hipBLASLt
    beside it. `soname_of` reads a file's SONAME ("" if it can't).
    """
    already = loaded_hipblaslt(loaded, platform, soname_of)
    if not already:
        return None
    name = library_file_name(platform, lib_name)
    for p in already:
        if _has_name(p, name, platform, soname_of):
            return p
    raise HipblasLtLoadError(
        f"This process already uses hipBLASLt from {already[0]}, but these bindings need {name}. "
        "Loading both would put two hipBLASLt libraries in one process; import hipblaslt before "
        "the code that loads the other one, or rebuild the bindings against that hipBLASLt."
    )


def is_build_library(chosen: Candidate, build_library: str, platform: str) -> bool:
    """True if the chosen file is the build-time library, however it was found (the override
    can name it too)."""
    if chosen.source == "build":
        return True
    return bool(build_library) and _same_file(chosen.path, build_library, platform)


def hip_runtime_to_preload(
    chosen: Candidate,
    build_hip_runtime: str,
    loaded: Iterable[str],
    platform: str,
    build_library: str = "",
    soname_of: Callable[[str], str] | None = None,
    wanted: str = "",
) -> str | None:
    """The build-time HIP runtime to load before the build-time libhipblaslt, or None.

    A hipBLASLt installed on its own (invoke build) can sit outside the ROCm whose HIP runtime
    it needs, with nothing on the search path pointing there.
    """
    if platform == "win32" or not build_hip_runtime:
        return None
    if not is_build_library(chosen, build_library, platform):
        return None
    if any(_is_hip_runtime(p, platform, soname_of) for p in loaded):
        return None
    # A recorded path can since name another runtime (a retargeted symlink): only preload the
    # one _core needs, `wanted`.
    if wanted and not _has_name(build_hip_runtime, wanted, platform, soname_of):
        return None
    return build_hip_runtime


def dependencies_to_preload(
    path: str,
    needed_of: Callable[[str], Sequence[str]],
    isfile: Callable[[str], bool],
    loaded: Iterable[str],
    platform: str,
    soname_of: Callable[[str], str] | None = None,
) -> list[str]:
    """The libraries in `path`'s own directory that it needs, dependencies before dependents.

    `needed_of` gives a library's NEEDED names. A dependency the process already has under that
    name, by SONAME when `soname_of` can read it, is left alone: loading a second copy by full
    path would put two in the process.
    """
    pm = _pathmod(platform)
    home = pm.dirname(path)
    loaded = list(loaded)
    order: list[str] = []
    seen = {pm.basename(path)}

    def visit(lib: str) -> None:
        for name in needed_of(lib):
            if name in seen:
                continue
            seen.add(name)
            dep = pm.join(home, name)
            if not isfile(dep) or any(
                _has_name(p, name, platform, soname_of) for p in loaded
            ):
                continue
            visit(dep)
            order.append(dep)

    visit(path)
    return order


def check_file_name_on_windows(path: str, lib_name: str, platform: str) -> None:
    """Raise if a hipBLASLt under another file name is used on Windows, before it's loaded.
    Linux binds _core to a loaded library by its SONAME; Windows binds an import by file name,
    so a renamed copy (libhipblaslt-1a2b3c4d.dll, bundled by another package, or named by the
    override) doesn't satisfy _core's import of libhipblaslt.dll, and a second one would load.
    """
    name = library_file_name(platform, lib_name)
    if platform == "win32" and _base(path, platform) != name.lower():
        raise HipblasLtLoadError(
            f"hipBLASLt at {path} has another file name than the {name} hipblaslt._core "
            "imports, so Windows would load a second hipBLASLt beside it. Import hipblaslt "
            f"before the package that bundles that copy, or point {LIBRARY_ENV} at a {name}."
        )


def check_soname(path: str, soname: str, lib_name: str) -> None:
    """Raise before loading `path` if its SONAME isn't the name _core links against.

    Loading it anyway would map it, then load a second hipBLASLt for _core, and neither can be
    unloaded: retrying in the same process would still fail.
    """
    if soname and lib_name and soname.lower() != lib_name.lower():
        raise HipblasLtLoadError(
            f"{path} is {soname}, but these bindings need {lib_name}. Point {LIBRARY_ENV} at a "
            f"{lib_name}, or rebuild the bindings against that hipBLASLt."
        )


def _is_hip_runtime(
    path: str, platform: str, soname_of: Callable[[str], str] | None = None
) -> bool:
    b = _name(path, platform, soname_of)
    if platform == "win32":
        return b.startswith("amdhip64") and b.endswith(".dll")
    return b.startswith("libamdhip64.so")


def loaded_hip_runtimes(
    loaded: Iterable[str],
    platform: str,
    soname_of: Callable[[str], str] | None = None,
) -> list[str]:
    """The HIP runtime files among the process's loaded libraries, deduplicated."""
    out: list[str] = []
    for p in loaded:
        if _is_hip_runtime(p, platform, soname_of) and not any(
            _same_file(p, q, platform) for q in out
        ):
            out.append(p)
    return out


def check_hip_runtime_before_load(
    needed: Sequence[str],
    loaded: Iterable[str],
    platform: str,
    soname_of: Callable[[str], str] | None = None,
) -> None:
    """Raise, before anything is loaded, if the process already has a HIP runtime other than the
    one the chosen library needs (its NEEDED libamdhip64.so.N): loading it would map a second
    runtime that can't be unloaded."""
    wanted = [n for n in needed if _is_hip_runtime(n, platform)]
    if not wanted:
        return
    # Windows binds an import by file name, so a renamed copy (amdhip64_7-1a2b3c4d.dll) doesn't
    # satisfy one of amdhip64_7.dll, whatever its export name says: another would load.
    others = [
        p
        for p in loaded_hip_runtimes(loaded, platform, soname_of)
        if not _has_name(p, wanted[0], platform, soname_of)
        or (platform == "win32" and _base(p, platform) != wanted[0].lower())
    ]
    if others:
        raise HipblasLtLoadError(
            f"This process already has the HIP runtime {others[0]}, but importing hipblaslt "
            f"needs {wanted[0]}, and the two can't share a process. Import hipblaslt before the code "
            "that loaded it, or make sure one ROCm comes first on the search path."
        )


def check_runtime_matches_core(
    path: str, needed: Sequence[str], core_needed: Sequence[str], platform: str
) -> None:
    """Raise, before anything is loaded, if the chosen library needs another HIP runtime than
    _core does: importing _core would then load a second one."""
    ours = [n for n in core_needed if _is_hip_runtime(n, platform)]
    theirs = [n for n in needed if _is_hip_runtime(n, platform)]
    if ours and theirs and ours[0].lower() != theirs[0].lower():
        raise HipblasLtLoadError(
            f"{path} needs the HIP runtime {theirs[0]}, but these bindings were built against "
            f"{ours[0]}, and the two can't share a process. Point {LIBRARY_ENV} at a hipBLASLt "
            "built for the same ROCm, or rebuild the bindings against that one."
        )


def check_single_hip_runtime(
    loaded: Iterable[str],
    platform: str,
    soname_of: Callable[[str], str] | None = None,
) -> None:
    """Raise if the process has more than one HIP runtime, such as libamdhip64.so.5 and .so.7."""
    runtimes = loaded_hip_runtimes(loaded, platform, soname_of)
    if len(runtimes) > 1:
        raise HipblasLtLoadError(
            f"This process has more than one HIP runtime: {', '.join(runtimes)}. hipBLASLt and "
            "the code that loaded the other one can't share a process; import hipblaslt first, "
            "or make sure one ROCm comes first on the search path."
        )


def build_runtime_warning(
    runtimes: Sequence[str], source: str, build_hip_runtime: str, platform: str
) -> str | None:
    """A warning when the build-time hipBLASLt runs on another HIP runtime than its build's."""
    if source != "build" or not build_hip_runtime or not runtimes:
        return None
    if _same_file(runtimes[0], build_hip_runtime, platform):
        return None
    return (
        f"The HIP runtime in this process is {runtimes[0]}, not {build_hip_runtime}, the one "
        "these bindings and their hipBLASLt were built with."
    )


def check_single_hipblaslt(
    path: str,
    loaded: Iterable[str],
    platform: str,
    soname_of: Callable[[str], str] | None = None,
) -> None:
    """Raise unless the only libhipblaslt in the process is `path`."""
    found = loaded_hipblaslt(loaded, platform, soname_of)
    others = [p for p in found if not _same_file(p, path, platform)]
    if others or not found:
        raise HipblasLtLoadError(
            f"After importing hipblaslt._core, the process has hipBLASLt from "
            f"{', '.join(found) or 'nowhere'}, but the bindings chose {path}."
        )


def check_override_can_take_effect(
    override: str,
    loaded: Iterable[str],
    platform: str,
    soname_of: Callable[[str], str] | None = None,
) -> None:
    """Raise if something already loaded a different libhipblaslt than the override names."""
    others = [
        p
        for p in loaded_hipblaslt(loaded, platform, soname_of)
        if not _same_file(p, override, platform)
    ]
    if others:
        raise HipblasLtLoadError(
            f"{LIBRARY_ENV}={override} can't take effect: this process already uses hipBLASLt "
            f"from {others[0]} (probably loaded by torch or another framework). Import hipblaslt "
            f"before that framework, or unset {LIBRARY_ENV}."
        )


def check_companions(
    hipblaslt_path: str,
    loaded: Iterable[str],
    platform: str,
    soname_of: Callable[[str], str] | None = None,
) -> None:
    """Raise if hipBLASLt's companion libraries didn't load from libhipblaslt's own directory."""
    pm = _pathmod(platform)
    home = pm.dirname(_canon(hipblaslt_path, platform))
    stems = companion_stems(platform)
    mixed = []
    for p in loaded:
        b = _name(p, platform, soname_of)
        if not any(b == s + ".dll" or b.startswith(s + ".so") for s in stems):
            continue
        if pm.dirname(_canon(p, platform)) == home:
            continue
        # The same file under another directory (the rocm-sdk wheels hard-link theirs) is fine.
        own = (soname_of(p) if soname_of else "") or pm.basename(p)
        if not _same_file(p, pm.join(home, own), platform):
            mixed.append(p)
    if mixed:
        raise HipblasLtLoadError(
            f"hipBLASLt from {hipblaslt_path} and its companion libraries come from different "
            f"builds: {', '.join(sorted(set(mixed)))}. Mixing builds can corrupt memory silently. "
            "Make sure one ROCm install comes first on the search path."
        )


def not_the_build_warning(
    chosen: str, source: str, build_library: str, build_exists: bool, platform: str
) -> str | None:
    """A warning when import didn't get the library the bindings were built against, and nobody
    asked for another one with the override."""
    if source == LIBRARY_ENV or not build_library:
        return None
    if build_exists and _same_file(chosen, build_library, platform):
        return None
    why = {
        "already loaded": "it was already loaded, probably by torch or another framework",
        "rocm-sdk": "the rocm-sdk wheels come first, so the process shares one copy with torch",
    }.get(source, f"it was found through {source}")
    built = (
        build_library if build_exists else f"{build_library}, which no longer exists"
    )
    return (
        f"hipBLASLt is loaded from {chosen} because {why}, not from {built}, the library these "
        f"bindings were built against. Set {LIBRARY_ENV} to choose a hipBLASLt explicitly."
    )


def override_warning(override: str, runtimes: Sequence[str] = ()) -> str:
    runtime = runtimes[0] if runtimes else "not loaded yet"
    return (
        f"{LIBRARY_ENV} is set, so hipBLASLt comes from {override}; its HIP runtime is {runtime}. "
        "Importing a framework built against a different ROCm afterward (torch, for example) "
        "will fail to load."
    )


def _version_text(version: int, rev: str) -> str:
    major, rest = divmod(version, 100000)
    minor, patch = divmod(rest, 100)
    return f"{major}.{minor}.{patch} ({rev})"


def version_mismatch_warning(
    built: tuple[int, str], loaded: tuple[int, str] | None, path: str
) -> str | None:
    """A warning when the loaded build isn't the one the bindings were compiled against.

    Both the version and the git revision count: two nightlies can both report 1.5.0.
    """
    if loaded is None or (loaded[0], loaded[1].strip()) == (built[0], built[1].strip()):
        return None
    return (
        f"hipBLASLt {_version_text(*loaded)} is loaded from {path}, but these bindings were built "
        f"against {_version_text(*built)}. Solution indices and behavior can differ between builds."
    )


def windows_dll_dirs(
    library_path: str,
    environ: Mapping[str, str],
    hip_runtime_dirs: Sequence[str],
    build_bin_dir: str,
) -> list[str]:
    """Ordered, de-duplicated directories to register with os.add_dll_directory.

    The library's own directory first, then its HIP runtime's (in the rocm-sdk wheels that's
    _rocm_sdk_core/bin, not next to libhipblaslt.dll), then ROCM_PATH, HIP_PATH and ROCM_HOME, then the
    build-time ROCm. Modeled on rocISA's _candidate_dll_dirs; pure, so it's testable off Windows.
    """
    lib_dir = os.path.dirname(library_path)
    dirs = [lib_dir]
    # The rocm-sdk wheel layout: site-packages/_rocm_sdk_libraries/bin next to _rocm_sdk_core/bin.
    package_dir = os.path.dirname(lib_dir)
    if os.path.basename(package_dir).lower() == "_rocm_sdk_libraries":
        dirs.append(os.path.join(os.path.dirname(package_dir), "_rocm_sdk_core", "bin"))
    dirs += list(hip_runtime_dirs)
    for var in ("ROCM_PATH", "HIP_PATH", "ROCM_HOME"):
        root = environ.get(var)
        if root:
            dirs.append(os.path.join(root, "bin"))
    if build_bin_dir:
        dirs.append(build_bin_dir)
    ordered: list[str] = []
    seen = set()
    for d in dirs:
        key = os.path.normcase(os.path.normpath(d)) if d else ""
        if d and key not in seen:
            seen.add(key)
            ordered.append(d)
    return ordered


def windows_dirs_to_register(
    candidates: Sequence[str], has_hip_runtime: Callable[[str], bool]
) -> list[str]:
    """The library's directory, plus the first candidate that holds a HIP runtime.

    Windows doesn't define the search order among os.add_dll_directory entries, so registering every
    candidate lets a second ROCm's amdhip64 win: an override's libhipblaslt.dll can load next to the
    active environment's HIP runtime.
    """
    if not candidates:
        return []
    runtime = next((d for d in candidates if has_hip_runtime(d)), None)
    if runtime is None:
        return list(candidates)
    return [candidates[0]] if runtime == candidates[0] else [candidates[0], runtime]


def _has_hip_runtime(directory: str, dll_name: str = "") -> bool:
    """True if `directory` holds the HIP runtime DLL the bindings need, or, when that name isn't
    recorded, any amdhip64*.dll."""
    try:
        names = [n.lower() for n in os.listdir(directory)]
    except OSError:
        return False
    if dll_name:
        return dll_name.lower() in names
    return any(n.startswith("amdhip64") and n.endswith(".dll") for n in names)


# ---------------------------------------------------------------------------------------------
# Side effects: what the process has loaded, and the preload itself.
# ---------------------------------------------------------------------------------------------


def parse_maps(lines: Iterable[str]) -> list[str]:
    """The files with an executable mapping in /proc/self/maps lines, in order, once each: the
    loaded libraries (and the program). A device (a GPU's render node is mapped rw-s) or a data
    file isn't executable. A file deleted since it was mapped is listed under its path, without
    the " (deleted)" mark."""
    paths: list[str] = []
    for line in lines:
        parts = line.split(None, 5)
        if len(parts) == 6 and "x" in parts[1] and parts[5].startswith("/"):
            p = parts[5].strip().removesuffix(" (deleted)")
            if p not in paths:
                paths.append(p)
    return paths


def _not_special(path: str) -> bool:
    """False for a path that exists and isn't a regular file (a device, a FIFO): opening one to
    read its SONAME can block. A deleted file stays listed."""
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except OSError:
        return True


_MAPS = "/proc/self/maps"


def loaded_libraries() -> list[str]:
    """Paths of the shared libraries loaded in this process. On Linux they come from
    /proc/self/maps, read as text: absolute, in every dlmopen namespace, and with no lock to
    hold. The dynamic linker's own lists need one: dl_iterate_phdr's Python callback would wait
    for the GIL while holding the loader's lock, and walking the link_map chain without it can
    crash on a concurrent dlclose."""
    if sys.platform == "win32":
        return _windows_modules()
    try:
        with open(_MAPS, encoding="utf-8", errors="replace") as f:
            return [p for p in parse_maps(f) if _not_special(p)]
    except OSError as e:
        warnings.warn(
            f"Can't read {_MAPS} ({e}), so the import can't check which libraries the process "
            "has loaded.",
            HipblasLtLoadWarning,
            stacklevel=2,
        )
        return []


def _windows_modules() -> list[str]:
    from ctypes import wintypes

    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.argtypes = []
    psapi.EnumProcessModules.restype = wintypes.BOOL
    psapi.EnumProcessModules.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.HMODULE),
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.GetModuleFileNameW.restype = wintypes.DWORD
    kernel32.GetModuleFileNameW.argtypes = [
        wintypes.HMODULE,
        wintypes.LPWSTR,
        wintypes.DWORD,
    ]
    proc = kernel32.GetCurrentProcess()
    needed = wintypes.DWORD()
    count = 1024
    while True:
        mods = (wintypes.HMODULE * count)()
        if not psapi.EnumProcessModules(
            proc, mods, ctypes.sizeof(mods), ctypes.byref(needed)
        ):
            warnings.warn(
                f"Can't list the process's modules (error {ctypes.get_last_error()}), so the "
                "import can't check which libraries the process has loaded.",
                HipblasLtLoadWarning,
                stacklevel=3,
            )
            return []
        if needed.value <= ctypes.sizeof(mods):
            break
        count = needed.value // ctypes.sizeof(wintypes.HMODULE) + 16
    out = []
    buf = ctypes.create_unicode_buffer(32768)
    for h in mods[: needed.value // ctypes.sizeof(wintypes.HMODULE)]:
        if h and kernel32.GetModuleFileNameW(h, buf, len(buf)):
            out.append(buf.value)
    return out


_DT_NULL, _DT_NEEDED, _DT_STRTAB, _DT_STRSZ, _DT_SONAME, _DT_RPATH, _DT_RUNPATH = (
    0,
    1,
    5,
    10,
    14,
    15,
    29,
)


class ElfDynamic(NamedTuple):
    needed: list[str]
    rpath_governs: (
        bool  # DT_RPATH, which LD_LIBRARY_PATH can't override, and no DT_RUNPATH
    )
    soname: str


def elf_dynamic(path: str) -> ElfDynamic | None:
    """A 64-bit little-endian ELF's NEEDED names, search-path kind and SONAME. None for anything
    else, or a file that can't be read."""
    import struct

    try:
        # Only a regular file: opening a FIFO or a device can block.
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None
        with open(path, "rb") as f:
            head = f.read(64)
            if len(head) < 64 or head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
                return None
            (phoff,) = struct.unpack_from("<Q", head, 0x20)
            phentsize, phnum = struct.unpack_from("<HH", head, 0x36)
            f.seek(phoff)
            table = f.read(phentsize * phnum)
            segments, dynamic = [], None
            for i in range(phnum):
                p_type, _, offset, vaddr, _, filesz = struct.unpack_from(
                    "<IIQQQQ", table, i * phentsize
                )
                if p_type == 1:  # PT_LOAD
                    segments.append((vaddr, offset, filesz))
                elif p_type == 2:  # PT_DYNAMIC
                    dynamic = (offset, filesz)
            if dynamic is None:
                return None
            f.seek(dynamic[0])
            data = f.read(dynamic[1])
            entries = []
            for o in range(0, len(data) - 15, 16):
                tag, value = struct.unpack_from("<qQ", data, o)
                if tag == _DT_NULL:
                    break
                entries.append((tag, value))
            tags = dict(entries)
            strtab = next(
                (
                    off + tags[_DT_STRTAB] - va
                    for va, off, size in segments
                    if va <= tags.get(_DT_STRTAB, -1) < va + size
                ),
                None,
            )
            if strtab is None:
                return None
            size = tags.get(_DT_STRSZ, 0)

            # Read only the strings needed: some string tables are megabytes.
            def string(at: int) -> str:
                f.seek(strtab + at)
                raw = f.read(min(4096, max(0, size - at)))
                return raw.split(b"\0", 1)[0].decode("utf-8", "replace")

            needed = [string(v) for t, v in entries if t == _DT_NEEDED]
            soname = string(tags[_DT_SONAME]) if _DT_SONAME in tags else ""
    except (OSError, struct.error):
        return None
    return ElfDynamic(needed, _DT_RPATH in tags and _DT_RUNPATH not in tags, soname)


def _rocm_sdk_find(name: str) -> list[str]:
    try:
        import rocm_sdk  # type: ignore[import-not-found]
    except ImportError:
        return []
    try:
        return [str(p) for p in rocm_sdk.find_libraries(name)]
    except (
        Exception
    ):  # noqa: BLE001 - a broken rocm_sdk install just means "not found here"
        return []


def _pe_layout(f):
    """A 64-bit PE file's optional header and an RVA-to-file-offset function, or None."""
    import struct

    dos = f.read(64)
    if len(dos) < 64 or dos[:2] != b"MZ":
        return None
    (pe,) = struct.unpack_from("<I", dos, 0x3C)
    f.seek(pe)
    head = f.read(24)
    if len(head) < 24 or head[:4] != b"PE\0\0":
        return None
    sections, optional_size = struct.unpack_from("<H12xH", head, 6)
    optional = f.read(optional_size)
    if len(optional) < 128 or struct.unpack_from("<H", optional, 0)[0] != 0x20B:
        return None
    table = f.read(40 * sections)

    def offset(rva: int) -> int | None:
        for i in range(sections):
            size, va, raw_size, raw = struct.unpack_from("<4I", table, i * 40 + 8)
            if va <= rva < va + max(size, raw_size):
                return raw + rva - va
        return None

    return optional, offset


def _pe_string(f, at: int | None) -> str:
    if at is None:
        return ""
    f.seek(at)
    return f.read(256).split(b"\0", 1)[0].decode("ascii", "replace")


def pe_imports(path: str) -> list[str] | None:
    """The DLL names a 64-bit PE file imports (its import table, not delay loads). None for
    anything else, or a file that can't be read."""
    import struct

    try:
        with open(path, "rb") as f:
            layout = _pe_layout(f)
            if layout is None:
                return None
            optional, offset = layout
            (imports_rva,) = struct.unpack_from("<I", optional, 120)  # data directory 1
            names: list[str] = []
            at = offset(imports_rva) if imports_rva else None
            while at is not None:
                f.seek(at)
                entry = f.read(20)
                if len(entry) < 20 or not any(entry):
                    break
                name = _pe_string(f, offset(struct.unpack_from("<I", entry, 12)[0]))
                if name:
                    names.append(name)
                at += 20
            return names
    except (OSError, struct.error):
        return None


def pe_export_name(path: str) -> str:
    """The name a DLL's export directory gives it, which survives renaming the file (a bundled
    libhipblaslt-1a2b3c4d.dll is still libhipblaslt.dll), or "" if it has none."""
    import struct

    try:
        with open(path, "rb") as f:
            layout = _pe_layout(f)
            if layout is None:
                return ""
            optional, offset = layout
            (exports_rva,) = struct.unpack_from("<I", optional, 112)  # data directory 0
            at = offset(exports_rva) if exports_rva else None
            if at is None:
                return ""
            f.seek(at + 12)
            (name_rva,) = struct.unpack("<I", f.read(4))
            return _pe_string(f, offset(name_rva))
    except (OSError, struct.error):
        return ""


def _dependencies(path: str, platform: str) -> list[str]:
    """The libraries `path` loads by name: its NEEDED entries, or on Windows its imported DLLs."""
    if platform == "win32":
        return pe_imports(path) or []
    dynamic = elf_dynamic(path)
    return dynamic.needed if dynamic else []


def _core_needed(build_hip_runtime: str) -> list[str]:
    """_core's NEEDED names, read from the extension file without importing it.

    The import machinery finds the file, so an editable install, whose _core lives apart from
    this module, works too. If it can't be read, the HIP runtime recorded at build time stands
    in, so the runtime checks never silently pass for lack of an answer.
    """
    import importlib.util

    try:
        spec = importlib.util.find_spec(__package__ + "._core")
    except (ImportError, ValueError):
        spec = None
    needed = _dependencies(spec.origin, sys.platform) if spec and spec.origin else []
    if needed:
        return needed
    if sys.platform == "win32":
        return [ntpath.basename(build_hip_runtime)] if build_hip_runtime else []
    recorded = elf_dynamic(build_hip_runtime) if build_hip_runtime else None
    return [recorded.soname] if recorded and recorded.soname else []


@functools.lru_cache(maxsize=None)
def _soname_of(path: str) -> str:
    """A loaded library's own name: its ELF SONAME, or on Windows its PE export name."""
    if sys.platform == "win32":
        return pe_export_name(path)
    dynamic = elf_dynamic(path)
    return dynamic.soname if dynamic else ""


def _preload(path: str, environ: Mapping[str, str]) -> None:
    try:
        if sys.platform == "win32":
            ctypes.WinDLL(path)
        else:
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    except OSError as e:
        hint = ""
        if environ.get("LD_LIBRARY_PATH"):
            hint = (
                f" LD_LIBRARY_PATH is set ({environ['LD_LIBRARY_PATH']}), and a library there "
                "may come from a different ROCm; try again without it."
            )
        raise HipblasLtLoadError(f"Couldn't load {path}: {e}.{hint}") from e


def load(
    build_lib_dir: str,
    build_bin_dir: str,
    lib_name: str = "",
    build_hip_runtime: str = "",
) -> LoadInfo:
    """Pick and preload libhipblaslt. Call before importing hipblaslt._core."""
    environ = os.environ
    platform = sys.platform
    override = _absolute(environ.get(LIBRARY_ENV, ""), platform)
    before = loaded_libraries()
    # What _core itself loads by name: the hipBLASLt it binds to, and its HIP runtime. Reading
    # it beats the names recorded at build time, which say the same thing when nothing's moved.
    core_needed = _core_needed(build_hip_runtime)
    lib_name = next(
        (n for n in core_needed if _base(n, platform).startswith("libhipblaslt")),
        lib_name,
    )
    build_library = (
        os.path.join(build_lib_dir, library_file_name(platform, lib_name))
        if build_lib_dir
        else ""
    )

    def warn_if_not_the_build(path: str, source: str) -> None:
        msg = not_the_build_warning(
            path, source, build_library, os.path.isfile(build_library), platform
        )
        if msg:
            warnings.warn(msg, HipblasLtLoadWarning, stacklevel=4)

    if override:
        check_override_can_take_effect(override, before, platform, _soname_of)
    else:
        already = compatible_already_loaded(before, platform, lib_name, _soname_of)
        if already:
            check_file_name_on_windows(already, lib_name, platform)
            check_hip_runtime_before_load(core_needed, before, platform, _soname_of)
            # Torch (or something else) got here first. _core binds to that copy by name, and
            # preloading another one would put two hipBLASLt builds in the process.
            warn_if_not_the_build(already, "already loaded")
            build = is_build_library(
                Candidate(already, "already loaded"), build_library, platform
            )
            return LoadInfo(already, "already loaded", preloaded=False, build=build)

    chosen = choose_library(
        candidate_libraries(
            environ, platform, _rocm_sdk_find("hipblaslt"), build_lib_dir, lib_name
        ),
        os.path.isfile,
    )
    if platform != "win32":
        # glibc takes $ORIGIN from the path loaded, so through a symlink in another directory
        # the companions next to the real file wouldn't be found.
        chosen = dataclasses.replace(chosen, path=os.path.realpath(chosen.path))
    # The HIP runtime _core loads must be the only one, whichever hipBLASLt is used: refuse a
    # mismatch before anything new is mapped.
    needed = _dependencies(chosen.path, platform)
    check_soname(chosen.path, _soname_of(chosen.path), lib_name)
    check_file_name_on_windows(chosen.path, lib_name, platform)
    check_runtime_matches_core(chosen.path, needed, core_needed, platform)
    check_hip_runtime_before_load(core_needed or needed, before, platform, _soname_of)
    # Companions already loaded from another build would make the preload fail with an
    # "undefined symbol" error, or, between ABI-compatible builds, load and mix silently.
    check_companions(chosen.path, before, platform, _soname_of)
    if platform == "win32":
        hip_dirs = [os.path.dirname(p) for p in _rocm_sdk_find("amdhip64")]
        candidates = [
            d
            for d in windows_dll_dirs(chosen.path, environ, hip_dirs, build_bin_dir)
            if os.path.isdir(d)
        ]
        # The runtime _core needs, by name: another ROCm's amdhip64_8.dll won't do for _7.
        runtime_dll = ntpath.basename(build_hip_runtime) if build_hip_runtime else ""
        for d in windows_dirs_to_register(
            candidates, lambda d: _has_hip_runtime(d, runtime_dll)
        ):
            os.add_dll_directory(d)
        _preload(chosen.path, environ)
    else:
        wanted = next((n for n in core_needed if _is_hip_runtime(n, platform)), "")
        runtime = hip_runtime_to_preload(
            chosen,
            build_hip_runtime,
            before,
            platform,
            build_library,
            _soname_of,
            wanted,
        )
        # Resolved, like the chosen library: $ORIGIN is the directory of the path loaded.
        first = (
            [os.path.realpath(runtime)] if runtime and os.path.isfile(runtime) else []
        )
        order: list[str] = []
        for lib in first + [chosen.path]:
            lib_dynamic = elf_dynamic(lib)
            if (
                environ.get("LD_LIBRARY_PATH")
                and lib_dynamic
                and not lib_dynamic.rpath_governs
            ):
                # LD_LIBRARY_PATH is searched before DT_RUNPATH, so another ROCm there would
                # supply this library's dependencies (hipBLASLt's companions, or the HIP
                # runtime's own). Load them from its own directory first.
                order += dependencies_to_preload(
                    lib,
                    lambda p: (elf_dynamic(p) or ElfDynamic([], False, "")).needed,
                    os.path.isfile,
                    before + order,
                    platform,
                    _soname_of,
                )
            order.append(lib)
        for lib in order:
            _preload(lib, environ)

    _log.info("hipBLASLt loaded from %s (%s)", chosen.path, chosen.source)
    if not override:
        warn_if_not_the_build(chosen.path, chosen.source)
    # The warnings that name the HIP runtime wait for check_after_import, which knows the one
    # _core is bound to.
    build = is_build_library(chosen, build_library, platform)
    return LoadInfo(chosen.path, chosen.source, preloaded=True, build=build)


def check_bound(chosen: str, bound: str, platform: str) -> None:
    """Raise if _core's calls are bound to a different hipBLASLt than the import chose. `bound`
    is what the dynamic linker says; "" (unknown) is the caller's to report."""
    if bound and not _same_file(bound, chosen, platform):
        raise HipblasLtLoadError(
            f"hipblaslt._core is bound to hipBLASLt from {bound}, but the import chose {chosen}. "
            "Something put another hipBLASLt ahead of it; import hipblaslt first, or set "
            f"{LIBRARY_ENV} to the one you mean."
        )


def unknown_binding_warning(what: str) -> str:
    return (
        f"Can't tell which {what} hipblaslt._core is bound to, so the import's checks are all "
        "that vouches for it."
    )


def _windows_module_path(name: str) -> str:
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleFileNameW.restype = wintypes.DWORD
    kernel32.GetModuleFileNameW.argtypes = [
        wintypes.HMODULE,
        wintypes.LPWSTR,
        wintypes.DWORD,
    ]
    module = kernel32.GetModuleHandleW(name)
    if not module:
        return ""
    buf = ctypes.create_unicode_buffer(32768)
    return buf.value if kernel32.GetModuleFileNameW(module, buf, len(buf)) else ""


def explain_core_import_error(
    error: ImportError, info: LoadInfo
) -> HipblasLtLoadError | None:
    """A clear error for _core failing to load because the loaded libhipblaslt lacks a function
    it needs, which means that library is older than the one the bindings were built against.
    None for any other import error."""
    text = str(error)
    after = (
        text.split("undefined symbol:", 1)[1].split()
        if "undefined symbol:" in text
        else []
    )
    symbol = after[0] if after else None
    if symbol is not None:
        if "hipblaslt" not in symbol.lower():
            return None  # another library's function: the original error says which
        return HipblasLtLoadError(
            f"hipblaslt._core needs a function that the loaded libhipblaslt ({info.path}, from "
            f"{info.source}) doesn't have, so that library is older than the hipBLASLt these "
            f"bindings were built against. Load that one, or rebuild the bindings against this "
            f"ROCm. ({text})"
        )
    if "procedure could not be found" in text:
        # Windows doesn't name the function, so this can't tell whose it is.
        return HipblasLtLoadError(
            f"hipblaslt._core needs a function that one of the libraries it loads doesn't have. "
            f"The likely one is the loaded libhipblaslt ({info.path}, from {info.source}), older "
            f"than the hipBLASLt these bindings were built against, or else the HIP runtime. "
            f"({text})"
        )
    return None


def check_after_import(
    info: LoadInfo, core, build_hip_runtime: str = "", platform: str | None = None
) -> LoadInfo:
    """The checks that need _core loaded: _core bound to the hipBLASLt the import chose, one
    hipBLASLt and one HIP runtime, with companions from hipBLASLt's build. Returns what's
    actually in use, as the dynamic linker reports it."""
    platform = platform or sys.platform
    bound, runtime = core._bound_libraries()
    if platform == "win32" and not runtime:
        # HIP's functions aren't dllimport, so their address is a thunk in _core. Windows binds
        # an import to the module already loaded under its name, so ask for that one.
        names = [
            n for n in _core_needed(build_hip_runtime) if _is_hip_runtime(n, "win32")
        ]
        runtime = _windows_module_path(names[0]) if names else ""
    check_bound(info.path, bound, platform)
    for what, path in (("hipBLASLt", bound), ("HIP runtime", runtime)):
        if not path:
            warnings.warn(
                unknown_binding_warning(what), HipblasLtLoadWarning, stacklevel=3
            )
    runtimes = [runtime] if runtime else []
    if info.source == LIBRARY_ENV:
        warnings.warn(
            override_warning(info.path, runtimes), HipblasLtLoadWarning, stacklevel=3
        )
    elif info.build:
        msg = build_runtime_warning(runtimes, "build", build_hip_runtime, platform)
        if msg:
            warnings.warn(msg, HipblasLtLoadWarning, stacklevel=3)
    loaded = loaded_libraries()
    check_single_hipblaslt(info.path, loaded, platform, _soname_of)
    check_single_hip_runtime(loaded, platform, _soname_of)
    check_companions(info.path, loaded, platform, _soname_of)
    info = dataclasses.replace(info, path=bound or info.path, hip_runtime=runtime)
    global _library, _built_version
    _library, _built_version = info, core._built_library_version()
    return info


_library: LoadInfo | None = None
_built_version: tuple[int, str] | None = None
_version_checked = False


def check_loaded_version(loaded: tuple[int, str]) -> None:
    """Warn, once per process, if the loaded hipBLASLt isn't the build the bindings expect.

    Called with the version and git revision the first Handle() reads. hipblasLtGetVersion and
    hipblasLtGetGitRevision need a handle, and creating one at import would allocate GPU memory
    in every process that imports the package; hipblasLtCreate also exits the process when that
    allocation fails.
    """
    global _version_checked
    if _version_checked or _library is None or _built_version is None:
        return
    _version_checked = True
    # An override already warned at import, and a different build is what the caller asked for.
    if _library.source == LIBRARY_ENV:
        return
    msg = version_mismatch_warning(_built_version, loaded, _library.path)
    if msg:
        warnings.warn(msg, HipblasLtLoadWarning, stacklevel=2)
