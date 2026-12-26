#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build a rocKE development venv that compiles kernels exactly like CI.

CI compiles rocKE kernels with the COMGR -- and so the LLVM -- of the TheRock
revision pinned as ``therock-ref`` in ``.github/actions/ci-env/action.yml``. A
dev box usually compiles with something else, such as the system ``/opt/rocm``
COMGR, whose LLVM is not CI's.

This script builds a venv whose COMGR is the CI one. Like CI's test
environment, it holds ROCm and rocKE's test dependencies, and no torch:

1. read ``therock-ref`` from this checkout and ask GitHub which llvm-project
   commit that TheRock revision pins (``compiler/amd-llvm``);
2. on the package index CI installs ROCm from (the ``--index-url`` of the
   ``rocm[...]`` installs in ``.github/workflows/component-ci-hipdnn-superbuild.yml``),
   find the newest ROCm nightly whose ``rocm-sdk-core`` wheel was built from
   that same LLVM commit (its ``share/therock/therock_manifest.json`` says so)
   and that has the device wheel for this GPU's arch;
3. install ROCm from that one nightly and that index only
   (``rocm[libraries,device-<arch>]``, plus ``devel`` on Windows) into a
   checkout-independent base venv
   ``<root>/<gfx arch>-<llvm commit[:8]>-<cpXY>/base``; then give this checkout
   its own small venv beside it (``<checkout dir>-<hash>``) that sees the
   base's packages and editable-installs rocKE and its test dependencies, so
   several worktrees share one base without fighting over one editable install;
4. pin rocKE to that ROCm's COMGR and HIP runtime, as TheRock's own
   ``rocm_sdk.find_libraries`` locates them (``ROCKE_COMGR_LIB`` /
   ``ROCKE_HIP_LIB``), for every process that runs the venv's Python,
   activated or not; ``deactivate`` restores the previous values;
5. verify, in the venv, that rocKE loads that COMGR, can read its LLVM
   version, and sees the GPU.

Usage -- stdout carries only the venv path, progress goes to stderr::

    VENV=$(python3 setup_dev_env.py)                 # Linux (bash)
    . "$VENV/bin/activate"

    $venv = py -3.12 setup_dev_env.py                # Windows (PowerShell)
    & "$venv\\Scripts\\Activate.ps1"

Run it on the machine that has the GPU (inside the Slurm job, not on a login
node): the device wheel is per GPU arch. Re-running is cheap: complete venvs
for the same arch and LLVM are verified and reused, never rebuilt, so a new
nightly with the same LLVM does not churn them. A CI pin with a different LLVM
gets new venvs beside the old ones, so jobs still running on the old ones are
untouched. Concurrent runs (job arrays) serialize on a lock file. If no
nightly was built with CI's LLVM the script fails rather than install a near
match.

``--venv-root`` (default ``~/rocke-venvs``) is where venvs live; a base venv
is large, so point it at shared storage with room when the home quota is
small. GITHUB_TOKEN (or GH_TOKEN) lifts the anonymous GitHub API
rate limit; the TheRock -> LLVM answer is cached under ``<root>/.cache``.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import http.client
import importlib.util
import json
import os
import platform
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from email.message import Message
from pathlib import Path

THEROCK_API = "https://api.github.com/repos/ROCm/TheRock"
DEFAULT_VENV_ROOT = Path.home() / "rocke-venvs"
# How far back to look for a nightly built with CI's LLVM. TheRock bumps LLVM
# every few days, so a pin older than this has no nightly worth matching.
MAX_NIGHTLIES = 60
MANIFEST = "_rocm_sdk_core/share/therock/therock_manifest.json"
STAMP = "rocke-setup.json"
PTH = "rocke_setup_env.pth"
BASE_PTH = "rocke_setup_base.pth"
HOOK_BEGIN = "# >>> rocke setup_dev_env >>>"
HOOK_END = "# <<< rocke setup_dev_env <<<"
# 2: the base holds ROCm only (schema 1 bases also held torch).
STAMP_SCHEMA = 2
# The environment variable that pins each runtime library, and the TheRock
# shortname ``rocm_sdk.find_libraries`` locates it by.
RUNTIME_PINS = {"ROCKE_COMGR_LIB": "amd_comgr", "ROCKE_HIP_LIB": "amdhip64"}

SCRIPT = Path(__file__).resolve()
ROCKE = SCRIPT.parents[1]  # tools -> rocke
PLATFORM_PKG = ROCKE / "platform"
LIBRARY_PKG = ROCKE / "library"
IS_WINDOWS = sys.platform == "win32"


class SetupError(RuntimeError):
    """A failure the user can act on; printed without a traceback."""


def log(message: str) -> None:
    print(f"[setup_dev_env] {message}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# CI pin -> LLVM commit
# --------------------------------------------------------------------------


CI_ENV = ".github/actions/ci-env/action.yml"
# The workflow whose ROCm install the rocKE CI tests run on; its pip
# ``--index-url`` for ``rocm[...]`` is the one home of the nightly index.
CI_WORKFLOW = ".github/workflows/component-ci-hipdnn-superbuild.yml"


def read_ci_files(start: Path) -> tuple[Path, str, str]:
    """(checkout root, committed ``CI_ENV`` text, committed ``CI_WORKFLOW`` text)
    of the checkout holding ``start``.

    Read from git HEAD rather than the work tree: sparse checkouts of
    rocm-libraries (e.g. only ``dnn-providers``) do not have ``.github`` on disk.
    """

    def git(directory: Path | str, *arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(directory), *arguments],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    try:
        top = git(start, "rev-parse", "--show-toplevel").strip()
        texts = [git(top, "show", f"HEAD:{path}") for path in (CI_ENV, CI_WORKFLOW)]
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SetupError(
            f"cannot read {CI_ENV} and {CI_WORKFLOW} from the git checkout holding "
            f"{start} ({exc}); run this script from a rocm-libraries checkout"
        ) from exc
    return Path(top), texts[0], texts[1]


_ROCM_INSTALL_INDEX = re.compile(
    r"""--index-url\s+["']?(https://[^"'\s]+?)/?["']?\s+["']?rocm\["""
)


def parse_rocm_index(workflow_yml: str) -> str:
    """The package index (ending in ``/``) CI's workflow installs ``rocm[...]`` from.

    Only that index is used, as in CI: a second one could serve a same-named
    package built with another compiler.
    """
    urls = set(_ROCM_INSTALL_INDEX.findall(workflow_yml))
    if len(urls) != 1:
        raise SetupError(
            f"expected one --index-url for the rocm[...] installs in {CI_WORKFLOW}, "
            f"found {sorted(urls) or 'none'}"
        )
    return urls.pop() + "/"


def parse_therock_ref(action_yml: str) -> str:
    """The 40-hex ``therock-ref`` value from ``ci-env/action.yml`` text: the
    ``value`` line inside the ``therock-ref`` key's block, which ends at the next
    line indented no deeper than the key."""
    lines = action_yml.splitlines()
    for index, line in enumerate(lines):
        key = re.match(r"^(\s*)therock-ref:\s*$", line)
        if not key:
            continue
        for inner in lines[index + 1 :]:
            if not inner.strip():
                continue
            if len(inner) - len(inner.lstrip()) <= len(key.group(1)):
                break
            value = re.match(r"^\s*value:\s*[\"']?([0-9a-f]{40})\b", inner)
            if value:
                return value.group(1)
    raise SetupError("could not find a 40-hex therock-ref value in ci-env/action.yml")


def _fetch(
    url: str,
    headers: dict[str, str] | None = None,
    method: str = "GET",
    expect_status: int | None = None,
) -> tuple[int, Message, bytes]:
    """(status, headers, body), retrying transient network failures.

    HTTP error statuses are not transient and propagate as ``HTTPError``. With
    ``expect_status``, any other status is a ``SetupError`` raised before the
    body is read, so a server that ignores a byte range never streams a whole
    wheel into memory.
    """
    request = urllib.request.Request(url, headers=headers or {}, method=method)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if expect_status is not None and response.status != expect_status:
                    raise SetupError(
                        f"{url}: HTTP {response.status} where {expect_status} was "
                        "required (the server ignored the byte-range request)"
                    )
                return response.status, response.headers, response.read()
        except urllib.error.HTTPError:
            raise
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            ConnectionError,
        ) as exc:
            if attempt == 2:
                raise SetupError(f"cannot reach {url}: {exc}") from exc
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def http_get(url: str, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    """GET with a few retries on transient network failures."""
    status, _, body = _fetch(url, headers)
    return status, body


def therock_llvm_commit(therock_ref: str) -> str:
    """The llvm-project commit TheRock pins at ``therock_ref`` (``compiler/amd-llvm``)."""
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"{THEROCK_API}/contents/compiler/amd-llvm?ref={therock_ref}"
    try:
        _, body = http_get(url, headers)
    except urllib.error.HTTPError as exc:
        hint = (
            " (GitHub API rate limit: set GITHUB_TOKEN or GH_TOKEN and re-run)"
            if exc.code in (403, 429)
            else ""
        )
        raise SetupError(f"GitHub API {exc.code} for {url}{hint}") from exc
    entry = json.loads(body)
    if entry.get("type") != "submodule" or not re.fullmatch(
        r"[0-9a-f]{40}", str(entry.get("sha", ""))
    ):
        raise SetupError(
            f"TheRock {therock_ref[:8]}: compiler/amd-llvm is not a submodule"
        )
    return entry["sha"]


# --------------------------------------------------------------------------
# Nightly wheel index
# --------------------------------------------------------------------------

_WHEEL = re.compile(
    r"^(?P<dist>[A-Za-z0-9_.]+)-(?P<ver>[^-]+)-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl$"
)
_NIGHTLY = re.compile(r"^(\d+)\.(\d+)\.(\d+)a(\d{8})$")


def wheel_platform() -> str:
    if IS_WINDOWS:
        return "win_amd64"
    if sys.platform.startswith("linux") and platform.machine() == "x86_64":
        return "linux_x86_64"
    raise SetupError(f"no ROCm nightly wheels for {sys.platform}/{platform.machine()}")


def python_tag() -> str:
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def index_wheels(index: str, project: str) -> list[re.Match[str]]:
    """Parsed wheel filenames listed on the ``index`` page of ``project``."""
    try:
        _, body = http_get(f"{index}{project}/")
    except urllib.error.HTTPError as exc:
        raise SetupError(f"{index} has no {project!r} ({exc.code})") from exc
    names = (
        urllib.parse.unquote(href.split("#", 1)[0].rsplit("/", 1)[-1])
        for href in re.findall(r'href="([^"]+)"', body.decode("utf-8", "replace"))
    )
    return [m for m in map(_WHEEL.match, names) if m]


def nightly_key(version: str) -> tuple[int, ...] | None:
    """Sort key of a ``10.3.0a20261118``-style nightly version, else None."""
    m = _NIGHTLY.match(version)
    return tuple(map(int, m.groups())) if m else None


def nightly_versions(index: str, project: str, plat: str) -> set[str]:
    """Nightly versions with a ``plat`` wheel on the ``index`` page of ``project``."""
    return {
        m["ver"]
        for m in index_wheels(index, project)
        if m["plat"] == plat and nightly_key(m["ver"])
    }


def _range(url: str, first: int, last: int) -> bytes:
    try:
        _, _, body = _fetch(url, {"Range": f"bytes={first}-{last}"}, expect_status=206)
    except urllib.error.HTTPError as exc:
        raise SetupError(f"{url}: HTTP {exc.code}") from exc
    return body


def _central_directory(url: str) -> Iterator[tuple[str, int, int, int]]:
    """(name, method, compressed size, local header offset) of each file in a
    remote wheel, read via byte ranges rather than downloading the wheel."""
    try:
        _, headers, _ = _fetch(url, method="HEAD")
    except urllib.error.HTTPError as exc:
        raise SetupError(f"{url}: HTTP {exc.code}") from exc
    if not headers.get("Content-Length"):
        raise SetupError(f"{url}: no Content-Length, cannot read it by byte ranges")
    size = int(headers["Content-Length"])
    tail = _range(url, max(0, size - 65536), size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise SetupError(f"{url}: no zip end-of-central-directory record")
    cd_size, cd_offset = struct.unpack("<II", tail[eocd + 12 : eocd + 20])
    locator = tail.rfind(b"PK\x06\x07")
    if locator >= 0:  # zip64: the real offsets live in the zip64 EOCD
        (z64_offset,) = struct.unpack("<Q", tail[locator + 8 : locator + 16])
        z64 = _range(url, z64_offset, z64_offset + 55)
        cd_size, cd_offset = struct.unpack("<QQ", z64[40:56])
    directory = _range(url, cd_offset, cd_offset + cd_size - 1)
    pos = 0
    while directory[pos : pos + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", directory[pos + 10 : pos + 12])[0]
        csize, usize = struct.unpack("<II", directory[pos + 20 : pos + 28])
        name_len, extra_len, comment_len = struct.unpack(
            "<HHH", directory[pos + 28 : pos + 34]
        )
        (offset,) = struct.unpack("<I", directory[pos + 42 : pos + 46])
        name = directory[pos + 46 : pos + 46 + name_len].decode("utf-8", "replace")
        extra = directory[pos + 46 + name_len : pos + 46 + name_len + extra_len]
        csize, offset = _zip64_sizes(extra, csize, usize, offset)
        yield name, method, csize, offset
        pos += 46 + name_len + extra_len + comment_len


def read_wheel_member(url: str, member: str) -> bytes:
    """One file out of a remote wheel, via byte ranges."""
    for name, method, csize, offset in _central_directory(url):
        if name == member:
            local = _range(url, offset, offset + 29)
            skip = 30 + sum(struct.unpack("<HH", local[26:30]))
            data = _range(url, offset + skip, offset + skip + csize - 1)
            return zlib.decompress(data, -15) if method == 8 else data
    raise SetupError(f"{url} has no {member}")


def longest_member(url: str) -> int:
    """Length of the longest file path in a remote wheel."""
    return max(len(name) for name, *_ in _central_directory(url))


def _zip64_sizes(extra: bytes, csize: int, usize: int, offset: int) -> tuple[int, int]:
    """Apply a central-directory zip64 extra field to (compressed size, offset)."""
    pos = 0
    while pos + 4 <= len(extra):
        tag, length = struct.unpack("<HH", extra[pos : pos + 4])
        if tag == 0x0001:
            values = list(
                struct.unpack(f"<{length // 8}Q", extra[pos + 4 : pos + 4 + length])
            )
            if usize == 0xFFFFFFFF:
                values.pop(0)
            if csize == 0xFFFFFFFF:
                csize = values.pop(0)
            if offset == 0xFFFFFFFF:
                offset = values.pop(0)
        pos += 4 + length
    return csize, offset


def nightly_llvm(index: str, version: str, plat: str, cache: dict) -> str:
    """The llvm-project commit the ``version`` nightly was built from."""
    key = f"{plat}/{version}"
    if key not in cache:
        url = f"{index}rocm-sdk-core/rocm_sdk_core-{version}-py3-none-{plat}.whl"
        manifest = json.loads(read_wheel_member(url, MANIFEST))
        llvm = next(
            (
                s.get("pin_sha")
                for s in manifest.get("submodules", [])
                if s.get("submodule_name") == "llvm-project"
            ),
            None,
        )
        if not llvm:
            raise SetupError(f"{url}: {MANIFEST} records no llvm-project commit")
        cache[key] = llvm
    return cache[key]


@dataclass(frozen=True)
class Resolution:
    therock_ref: str
    llvm: str
    index: str
    nightly: str
    arch: str
    platform: str
    python: str


def resolve_nightly(
    therock_ref: str, llvm: str, arch: str, index: str, cache: dict
) -> Resolution:
    """Newest nightly on ``index`` built with ``llvm`` that has the device wheel
    for ``arch``.

    A nightly without that device wheel is skipped before its manifest is read,
    so it costs no download.
    """
    plat = wheel_platform()
    nightlies = sorted(
        nightly_versions(index, "rocm-sdk-core", plat), key=nightly_key, reverse=True
    )[:MAX_NIGHTLIES]
    with_device = nightly_versions(index, f"rocm-sdk-device-{arch}", plat)
    seen: list[str] = []
    for nightly in nightlies:
        if nightly not in with_device:
            seen.append(f"{nightly} (no {arch} device wheel)")
            continue
        built_with = nightly_llvm(index, nightly, plat, cache["nightly_llvm"])
        if built_with == llvm:
            return Resolution(
                therock_ref, llvm, index, nightly, arch, plat, python_tag()
            )
        seen.append(f"{nightly} (LLVM {built_with[:8]})")
    newest = "; ".join(seen[:6]) or "none listed"
    raise SetupError(
        f"no nightly in the newest {len(nightlies)} was built with CI's LLVM "
        f"{llvm[:8]} (TheRock {therock_ref[:8]}) and has the {arch} device wheel "
        f"for {plat}. Newest nightlies: {newest}. Refusing to install a different "
        "compiler."
    )


# --------------------------------------------------------------------------
# GPU arch
# --------------------------------------------------------------------------


def _arch_from_kfd() -> set[str]:
    """gfx targets of the GPUs in the KFD topology (Linux, no ROCm needed)."""
    archs: set[str] = set()
    for props in Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties"):
        try:
            text = props.read_text()
        except OSError:  # another job's GPU, not ours
            continue
        m = re.search(r"^gfx_target_version\s+(\d+)$", text, re.MULTILINE)
        if m and int(m.group(1)):
            v = int(m.group(1))  # major*10000 + minor*100 + stepping
            archs.add(f"gfx{v // 10000}{v // 100 % 100:x}{v % 100:x}")
    return archs


@contextmanager
def stdout_to_stderr() -> Iterator[None]:
    """Send fd 1 to stderr: the Windows driver's HIP prints a banner to stdout,
    which must stay reserved for the venv path."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def _arch_from_hip() -> set[str]:
    """gfx targets reported by the installed HIP runtime (the driver's, on Windows)."""
    # The script runs before rocKE is installed, so it cannot import the
    # package; it loads rocKE's one ctypes layout of hipDeviceProp_t by path
    # rather than keep a second copy of it.
    spec = importlib.util.spec_from_file_location(
        "_rocke_hip_device_properties",
        PLATFORM_PKG / "python" / "rocke" / "runtime" / "_hip_device_properties.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = (
        ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"]
        if IS_WINDOWS
        else ["/opt/rocm/lib/libamdhip64.so", "libamdhip64.so"]
    )
    with stdout_to_stderr():
        return _probe_hip(module, names)


def _probe_hip(module, names: list[str]) -> set[str]:
    for name in names:
        try:
            hip = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        return set()
    count = ctypes.c_int(0)
    if hip.hipGetDeviceCount(ctypes.byref(count)) != 0:
        return set()
    get_props = (
        getattr(hip, "hipGetDevicePropertiesR0600", None) or hip.hipGetDeviceProperties
    )
    archs: set[str] = set()
    for device in range(count.value):
        props = module.HipDevicePropR0600()
        if get_props(ctypes.byref(props), device) == 0:
            archs.add(props.gcnArchName.decode("ascii", "replace").split(":", 1)[0])
    return archs


def detect_arch() -> str:
    archs = (_arch_from_kfd() if not IS_WINDOWS else set()) or _arch_from_hip()
    if not archs:
        raise SetupError(
            "no GPU visible; run this on the machine (or inside the Slurm job) that has the GPU"
        )
    if len(archs) > 1:
        raise SetupError(
            f"GPUs of several archs are visible ({', '.join(sorted(archs))}); "
            "request one arch (e.g. a single GPU)"
        )
    return archs.pop()


# --------------------------------------------------------------------------
# Venv
# --------------------------------------------------------------------------


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")


def run(cmd: list[str | Path]) -> None:
    log("$ " + " ".join(map(str, cmd)))
    rc = subprocess.call([str(c) for c in cmd], stdout=sys.stderr, stderr=sys.stderr)
    if rc:
        raise SetupError(f"command failed (exit {rc}): {cmd[0]} ... {cmd[-1]}")


def venv_query(venv: Path, code: str) -> dict:
    """Run ``code`` in the venv's Python; it must print one JSON object last."""
    proc = subprocess.run(
        [str(venv_python(venv)), "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode:
        raise SetupError(f"venv check failed:\n{proc.stderr.strip()[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


# The runtime files to pin come from TheRock's rocm_sdk, the one home of its
# wheel layout: the files it finds for each shortname of RUNTIME_PINS, in order.
_RUNTIME_LIBS = """
import json, sysconfig
import rocm_sdk
libs = rocm_sdk.find_libraries(*{shortnames!r})
print(json.dumps({{
    "libs": [str(path) for path in libs],
    "site": sysconfig.get_paths()["purelib"],
}}))
"""

_SITE = """
import json, sysconfig
print(json.dumps({"site": sysconfig.get_paths()["purelib"]}))
"""

_VERIFY = """
import json
from rocke.runtime import comgr, hip_module
info = comgr.loaded_compiler_info()
print(json.dumps({
    "comgr": comgr.resolved_lib_path(),
    "llvm": ".".join(map(str, info.llvm_version)) if info and info.llvm_version else None,
    "gpus": [hip_module.get_device_arch(i) for i in range(hip_module.get_device_count())],
}))
"""


def require_path_room(venv: Path, res: Resolution) -> None:
    """Without Windows long paths, every file of the wheels must fit in 259
    characters under this venv's site-packages (the deepest are ~200 long)."""
    if not IS_WINDOWS:
        return
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem"
        ) as key:
            if winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1:
                return
    except OSError:
        pass
    wheels = [
        f"rocm-sdk-{p}/rocm_sdk_{p.replace('-', '_')}-{res.nightly}-py3-none-{res.platform}.whl"
        for p in ("core", "libraries", "devel", f"device-{res.arch}")
    ]
    deepest = max(longest_member(res.index + w) for w in wheels)
    site = venv / "Lib" / "site-packages"
    if len(str(site)) + 1 + deepest <= 259:
        return
    raise SetupError(
        f"Windows long paths are disabled, and the deepest wheel file ({deepest} "
        f"characters) does not fit under {site}. Either enable long paths from an "
        "Administrator PowerShell (projects/hipdnn/scripts/windows/windows_build_setup.ps1, "
        "or only Set-ItemProperty HKLM:\\SYSTEM\\CurrentControlSet\\Control\\FileSystem "
        "LongPathsEnabled 1), or pass a shorter --venv-root such as C:\\rv"
    )


def install_base(venv: Path, res: Resolution) -> None:
    """Checkout-independent venv with ROCm from the one nightly ``res`` names."""
    require_path_room(venv, res)
    run([sys.executable, "-m", "venv", venv])
    py = venv_python(venv)
    run([py, "-m", "pip", "install", "--upgrade", "pip", "setuptools>=61", "wheel"])
    # devel is the ROCM_PATH for the Windows hipDNN superbuild; on Linux the
    # container's /opt/rocm already provides it. --no-cache-dir: these wheels
    # are large once installed, and a second copy in the pip cache does not fit
    # a typical home quota.
    extras = ["libraries", f"device-{res.arch}"] + (["devel"] if IS_WINDOWS else [])
    run(
        [
            py, "-m", "pip", "install", "--no-cache-dir",
            "--index-url", res.index,
            f"rocm[{','.join(extras)}]=={res.nightly}",
        ]
    )  # fmt: skip


def make_overlay(venv: Path, base: Path) -> None:
    """Per-checkout venv that sees ``base``'s packages and editable-installs rocKE.

    The ROCm install is large and checkout-independent; rocKE is an
    editable install of one checkout. Splitting them lets several worktrees share
    one base without re-pointing each other's editable install.
    """
    run([sys.executable, "-m", "venv", venv])
    base_site = venv_query(base, _SITE)["site"]
    site = Path(venv_query(venv, _SITE)["site"])
    # addsitedir (not a bare path line) so the base's own .pth files run too.
    (site / BASE_PTH).write_text(
        f"import site; site.addsitedir({base_site!r})\n", encoding="utf-8"
    )
    py = venv_python(venv)
    editable = ["-m", "pip", "install", "--config-settings", "editable_mode=compat"]
    run([py, *editable, "-e", f"{PLATFORM_PKG}[dev]"])
    run([py, *editable, "--no-deps", "-e", LIBRARY_PKG])
    # hipDNN superbuild / descriptor packaging: ctest category YAML, the
    # descriptor generator's templates, and rocm_kpack's archive format.
    run(
        [
            py,
            "-m",
            "pip",
            "install",
            "PyYAML>=6.0",
            "Jinja2>=3.1",
            "zstandard>=0.20.0",
            "msgpack",
        ]
    )


def pin_runtime(venv: Path, checkout: Path, therock_ref: str) -> dict[str, str]:
    """Point rocKE at the venv's COMGR/HIP for every process and every activation."""
    shortnames = tuple(RUNTIME_PINS.values())
    found = venv_query(venv, _RUNTIME_LIBS.format(shortnames=shortnames))
    if len(found["libs"]) != len(shortnames):
        raise SetupError(
            f"rocm_sdk in {venv} found {found['libs']} for the runtime libraries "
            f"{', '.join(shortnames)}; reinstall the venv's ROCm (remove {venv.parent})"
        )
    env = dict(zip(RUNTIME_PINS, found["libs"]))
    # A .pth line starting with "import" runs at interpreter start, so the pin
    # holds for VS Code, Slurm and subprocesses that never source activate. An
    # explicit value in the environment still wins (verify() catches a stale one).
    sets = "; ".join(f"os.environ.setdefault({k!r}, {v!r})" for k, v in env.items())
    (Path(found["site"]) / PTH).write_text(f"import os; {sets}\n", encoding="utf-8")
    scripts = venv / ("Scripts" if IS_WINDOWS else "bin")
    # bash needs LF (a CRLF activate stops parsing at the hook in Git Bash);
    # writing it as LF also repairs one an earlier run converted.
    _write_hook(
        scripts / "activate", _bash_hook(env, checkout, therock_ref), newline="\n"
    )
    if (scripts / "Activate.ps1").is_file():
        _write_hook(scripts / "Activate.ps1", _ps_hook(env, checkout, therock_ref))
    return env


def _rerun_command() -> str:
    """This exact interpreter and script: a different Python is a different venv."""
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(SCRIPT))}"


def _bash_hook(env: dict[str, str], checkout: Path, therock_ref: str) -> list[str]:
    """Export the pin, restore the previous values on ``deactivate``, and warn
    when the checkout's committed CI pin has moved on."""
    show = f"git -C {shlex.quote(str(checkout))} show HEAD:{CI_ENV}"
    return [
        'if [ -z "${_ROCKE_SAVED-}" ]; then',
        "    _ROCKE_SAVED=1",
        '    _ROCKE_HAD_COMGR="${ROCKE_COMGR_LIB+1}"; _ROCKE_OLD_COMGR="${ROCKE_COMGR_LIB-}"',
        '    _ROCKE_HAD_HIP="${ROCKE_HIP_LIB+1}"; _ROCKE_OLD_HIP="${ROCKE_HIP_LIB-}"',
        "fi",
        *(f"export {k}={shlex.quote(v)}" for k, v in env.items()),
        "eval \"$(declare -f deactivate | sed '1s/^deactivate/_rocke_venv_deactivate/')\"",
        "deactivate () {",
        '    _rocke_venv_deactivate "$@"',
        '    if [ -n "${_ROCKE_SAVED-}" ]; then',
        '        if [ -n "$_ROCKE_HAD_COMGR" ]; then export ROCKE_COMGR_LIB="$_ROCKE_OLD_COMGR"; else unset ROCKE_COMGR_LIB; fi',
        '        if [ -n "$_ROCKE_HAD_HIP" ]; then export ROCKE_HIP_LIB="$_ROCKE_OLD_HIP"; else unset ROCKE_HIP_LIB; fi',
        "        unset _ROCKE_SAVED _ROCKE_HAD_COMGR _ROCKE_OLD_COMGR _ROCKE_HAD_HIP _ROCKE_OLD_HIP",
        "    fi",
        '    if [ "${1-}" != nondestructive ]; then unset -f _rocke_venv_deactivate; fi',
        "}",
        f'if _rocke_pin=$({show} 2>/dev/null) && ! printf %s "$_rocke_pin" | grep -q {therock_ref}; then',
        f'    echo "[rocke] CI pin changed since this venv was built; re-run: {_rerun_command()}" >&2',
        "fi",
        "unset _rocke_pin",
    ]


def _ps_hook(env: dict[str, str], checkout: Path, therock_ref: str) -> list[str]:
    """PowerShell twin of :func:`_bash_hook`."""

    def q(text: str) -> str:
        return "'" + text.replace("'", "''") + "'"

    rerun = f"& {q(sys.executable)} {q(str(SCRIPT))}"
    return [
        "if (-not (Test-Path variable:global:_ROCKE_SAVED)) {",
        "    $global:_ROCKE_SAVED = $true",
        "    $global:_ROCKE_OLD_COMGR = $env:ROCKE_COMGR_LIB",
        "    $global:_ROCKE_OLD_HIP = $env:ROCKE_HIP_LIB",
        "}",
        *(f"$env:{k} = {q(v)}" for k, v in env.items()),
        "${function:global:_rocke_venv_deactivate} = ${function:deactivate}",
        "function global:deactivate([switch] $NonDestructive) {",
        "    _rocke_venv_deactivate -NonDestructive:$NonDestructive",
        "    if (Test-Path variable:global:_ROCKE_SAVED) {",
        "        $env:ROCKE_COMGR_LIB = $global:_ROCKE_OLD_COMGR",
        "        $env:ROCKE_HIP_LIB = $global:_ROCKE_OLD_HIP",
        "        Remove-Variable -Scope Global _ROCKE_SAVED, _ROCKE_OLD_COMGR, _ROCKE_OLD_HIP",
        "    }",
        "    if (-not $NonDestructive) {",
        "        Remove-Item function:_rocke_venv_deactivate -ErrorAction SilentlyContinue",
        "    }",
        "}",
        f"$_rockePin = git -C {q(str(checkout))} show HEAD:{CI_ENV} 2>$null",
        f"if ($LASTEXITCODE -eq 0 -and -not ($_rockePin -match '{therock_ref}')) {{",
        f"    Write-Warning {q('[rocke] CI pin changed since this venv was built; re-run: ' + rerun)}",
        "}",
        "Remove-Variable _rockePin -ErrorAction SilentlyContinue",
    ]


def _write_hook(script: Path, lines: list[str], *, newline: str | None = None) -> None:
    """(Re)place the setup block in an activate script, before any signature block.

    Re-running leaves the script byte-identical to the first run. Lines end in
    ``newline`` when given, else in whatever the script already uses; text-mode
    defaults would turn a bash ``activate`` into CRLF on Windows.
    """
    raw = script.read_bytes()
    if newline is None:
        newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    text = re.sub(
        rf"{re.escape(HOOK_BEGIN)}.*?{re.escape(HOOK_END)}\n",
        "",
        text,
        flags=re.DOTALL,
    )
    block = "\n".join([HOOK_BEGIN, *lines, HOOK_END]) + "\n"
    signature = text.find("# SIG # Begin signature block")
    if signature >= 0:
        text = text[:signature] + block + text[signature:]
    else:
        text = text.rstrip("\n") + "\n" + block
    script.write_text(text, encoding="utf-8", newline=newline)


def verify(venv: Path, env: dict[str, str], arch: str) -> dict:
    """rocKE loads the pinned COMGR, reads its LLVM version and sees the GPU, in
    the venv. Runs with the caller's environment, so a stale explicit
    ``ROCKE_COMGR_LIB`` (which wins over the venv's pin) fails here."""
    found = venv_query(venv, _VERIFY)
    comgr = found["comgr"]
    if not comgr or not os.path.samefile(comgr, env["ROCKE_COMGR_LIB"]):
        raise SetupError(
            f"rocKE resolved COMGR {comgr}, expected {env['ROCKE_COMGR_LIB']}"
        )
    if not found["llvm"]:
        raise SetupError(f"could not read the LLVM version of {comgr}")
    if arch not in found["gpus"]:
        raise SetupError(f"rocKE sees GPUs {found['gpus']}, expected {arch}")
    return found


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Exclusive lock across processes and nodes sharing the venv root."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as fh:
        if IS_WINDOWS:
            import msvcrt

            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    log(f"waiting for {path} ...")
                    time.sleep(5)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.lockf(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                log(f"waiting for {path} (another setup is installing) ...")
                fcntl.lockf(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.lockf(fh, fcntl.LOCK_UN)


def load_cache(path: Path) -> dict:
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    cache.setdefault("therock_llvm", {})
    cache.setdefault("nightly_llvm", {})
    return cache


def save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def setup(venv_root: Path) -> Path:
    """Build or reuse the CI-matched venv of this checkout under ``venv_root``;
    return its path."""
    checkout, ci_env_text, ci_workflow_text = read_ci_files(ROCKE)
    therock_ref = parse_therock_ref(ci_env_text)
    index = parse_rocm_index(ci_workflow_text)
    arch = detect_arch()
    cache_path = venv_root / ".cache" / "resolve.json"
    cache = load_cache(cache_path)
    llvm = cache["therock_llvm"].get(therock_ref)
    if llvm is None:
        llvm = cache["therock_llvm"][therock_ref] = therock_llvm_commit(therock_ref)
        save_cache(cache_path, cache)
    log(f"CI pin: TheRock {therock_ref[:8]} -> LLVM {llvm[:8]}; GPU arch {arch}")

    group = venv_root / venv_group(arch, llvm)
    base = group / "base"
    venv = group / checkout_venv_name(checkout)
    with file_lock(venv_root / f".{group.name}.lock"):
        stamp = claim_venv(base)
        if stamp is not None:
            log(f"reusing {base} (nightly {stamp['nightly']})")
        else:
            res = resolve_nightly(therock_ref, llvm, arch, index, cache)
            save_cache(cache_path, cache)
            log(f"nightly {res.nightly} was built with LLVM {llvm[:8]}")
            install_base(base, res)
            stamp = {**asdict(res), "schema": STAMP_SCHEMA}
            write_stamp(base, stamp)
        if claim_venv(venv) is None:
            make_overlay(venv, base)
        env = pin_runtime(venv, checkout, therock_ref)
        # Stamp before verifying: the install is complete either way, and a
        # verify failure (e.g. no GPU in this job) must not cost a rebuild.
        write_stamp(
            venv, {**stamp, "therock_ref": therock_ref, "checkout": str(checkout)}
        )
        found = verify(venv, env, arch)
    log(
        f"ready: COMGR {found['comgr']} (LLVM {found['llvm']}, commit {llvm[:8]}), "
        f"GPU {', '.join(found['gpus'])}"
    )
    return venv


def venv_group(arch: str, llvm: str) -> str:
    """Directory shared by every venv for one GPU arch, CI LLVM and Python.

    The Python is part of the key: a venv runs one interpreter, and its
    dependencies (numpy among them) are built per Python version, so a run
    under another interpreter gets its own venvs instead of an existing one.
    """
    # Short on purpose: without Windows long paths every wheel file must fit
    # under <root>/<group>/base/Lib/site-packages in 259 characters.
    return f"{arch}-{llvm[:8]}-{python_tag()}"


def checkout_venv_name(checkout: Path) -> str:
    """Per-checkout venv name: readable directory name plus a path hash."""
    path = str(checkout.resolve()).encode()
    tag = hashlib.sha1(path, usedforsecurity=False).hexdigest()[:6]
    return f"{checkout.name}-{tag}"


def claim_venv(venv: Path) -> dict | None:
    """The stamp of a complete ``venv`` to reuse, or None when it must be built.

    Only a venv without a stamp (an install that never finished) is removed. A
    stamped venv that this run cannot use is never deleted: other checkouts and
    running jobs may depend on it.
    """
    try:
        stamp = json.loads((venv / STAMP).read_text(encoding="utf-8"))
    except FileNotFoundError:
        if venv.exists():
            log(f"removing unfinished venv {venv}")
            shutil.rmtree(venv)
        return None
    except (OSError, ValueError) as exc:
        raise SetupError(f"cannot read {venv / STAMP}: {exc}") from exc
    if (
        stamp.get("schema") == STAMP_SCHEMA
        and stamp.get("python") == python_tag()
        and venv_python(venv).is_file()
    ):
        return stamp
    raise SetupError(
        f"{venv} was built by another setup (stamp {stamp.get('schema')}, Python "
        f"{stamp.get('python')}) and is not usable from {sys.executable}; it is left "
        "in place. Remove it yourself if nothing uses it."
    )


def write_stamp(venv: Path, stamp: dict) -> None:
    (venv / STAMP).write_text(
        json.dumps(stamp, indent=1, sort_keys=True), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--venv-root",
        type=Path,
        default=DEFAULT_VENV_ROOT,
        help=f"where the venvs live (default {DEFAULT_VENV_ROOT})",
    )
    args = parser.parse_args()
    try:
        venv = setup(args.venv_root)
    except SetupError as exc:
        log(f"FAILED: {exc}")
        return 1
    print(venv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
