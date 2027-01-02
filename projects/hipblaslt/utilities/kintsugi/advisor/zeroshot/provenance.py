# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What built a zero-shot job, recorded in the job so that it can be checked later.

``base`` is collected once per session before any library-free guard starts (git runs with a
pathspec limited to this package and TensileLite's Python package, so it never stats a logic
tree); ``collect`` adds the per-build facts. Anything that cannot be determined is recorded as
``{"status": "unavailable", "reason": ...}`` and ``missing`` reports it, and the verdict counts
it as not passed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCHEMA = "kintsugi.zero-shot-provenance/1"
PACKAGE = Path(__file__).resolve().parents[2]  # the kintsugi package
# The package's documentation directory. Its Sphinx project holds Python files that no build
# imports, and a docs build writes into it.
DOCS = "docs"
DEVICE_MASKS = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
DEVICE_NODES = ("/dev/kfd", "/dev/dri", "/dev/dxg")
REQUIRED = ("git", "sources", "scorer", "toolchain")
HEX = "0123456789abcdef"


def unavailable(reason):
    return {"status": "unavailable", "reason": str(reason)[:400]}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files_below(root, skipped, own=()):
    """The paths below ``root`` that are not directories, sorted.

    A name in ``skipped`` is left out at any depth, and a directory of that name is not
    entered. A directory of ``root`` itself named in ``own`` is not entered either, so what
    another process writes there cannot disturb the walk.
    """
    root, found = Path(root), []
    for directory, names, files in os.walk(root):
        here = Path(directory)
        left_out = {*skipped, *own} if here == root else set(skipped)
        names[:] = [name for name in names if name not in left_out]
        found += [here / name for name in files if name not in skipped]
    return sorted(found)


def source_files(package=PACKAGE):
    """The package's Python sources and the shipped pattern table, sorted.

    Tests and the operator scripts are left out at any depth, and so is the package's own
    ``docs`` directory. No build imports them.
    """
    files = [
        path
        for path in files_below(package, {"tests", "scripts", "__pycache__"}, (DOCS,))
        if path.name.endswith(".py")
    ]
    files.append(package / "advisor" / "zeroshot" / "shipped_patterns.json")
    return sorted(files)


def sources(package=PACKAGE):
    digest = hashlib.sha256()
    files = source_files(package)
    try:
        for path in files:
            data = path.read_bytes()
            name = path.relative_to(package).as_posix()
            digest.update(f"{name}\0{len(data)}\0".encode())
            digest.update(data)
    except OSError as error:
        return unavailable(error)
    return {"status": "ok", "sha256": digest.hexdigest(), "files": len(files)}


def tensilelite_package():
    """TensileLite's Python package directory, found without importing it (or None)."""
    try:
        spec = importlib.util.find_spec("tensilelite")
    except (ImportError, ValueError):
        return None
    locations = list(getattr(spec, "submodule_search_locations", None) or []) if spec else []
    return Path(locations[0]).resolve() if locations else None


def _git(git, *argv, cwd):
    run = subprocess.run(
        [git, "-C", str(cwd), *argv], capture_output=True, text=True, timeout=60, check=False
    )
    if run.returncode != 0:
        raise RuntimeError(f"git {argv[0]}: {run.stderr.strip()[:300]}")
    return run.stdout


def git_state(package=PACKAGE, extra=None, git=None):
    """``{commit, dirty, changed, pathspec}`` of the checkout holding ``package``.

    ``dirty`` covers tracked files under the pathspec only; ``sources`` hashes the content.
    """
    git = git or shutil.which("git")
    if not git:
        return unavailable("git is not on PATH")
    try:
        top = Path(_git(git, "rev-parse", "--show-toplevel", cwd=package).strip())
        commit = _git(git, "rev-parse", "HEAD", cwd=package).strip()
        paths = [package] + [p for p in [extra] if p is not None and p.is_relative_to(top)]
        pathspec = [p.relative_to(top).as_posix() for p in paths]
        changed = _git(
            git, "status", "--porcelain", "--untracked-files=no", "--", *pathspec, cwd=top
        ).splitlines()
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        return unavailable(error)
    return {
        "status": "ok",
        "commit": commit,
        "dirty": bool(changed),
        "changed": changed[:50],
        "pathspec": pathspec,
    }


def server_mode(library_free, deny_roots=()):
    nodes = {}
    for node in DEVICE_NODES:
        exists = os.path.exists(node)
        nodes[node] = {"exists": exists, "accessible": exists and os.access(node, os.R_OK)}
    return {
        "no_existing_logic": bool(library_free),
        "deny_roots": len([root for root in deny_roots if root]),
        "device_masks": {name: os.environ.get(name) for name in DEVICE_MASKS},
        "device_nodes": nodes,
    }


def base(library_free=True, deny_roots=()):
    """The session's facts; call before a guard starts. ``cwd`` is the directory the session
    started in, which a review of its trace resolves relative paths against."""
    tensilelite = tensilelite_package()
    try:
        cwd = os.getcwd()
    except OSError:
        cwd = None
    return {
        "cwd": cwd,
        "git": git_state(extra=tensilelite),
        "sources": sources(),
        "tensilelite_package": str(tensilelite) if tensilelite else None,
        "python": sys.version.split()[0],
        "server": server_mode(library_free, deny_roots),
    }


def scorer(probe, executable=None):
    """The scorer executable and native module with their sha256, and the arch probe."""
    name = executable or os.environ.get("KINTSUGI_SCORER", "origami-score")
    found = shutil.which(name)
    module = (probe or {}).get("module")
    if not found or not module or not (probe or {}).get("available"):
        return dict(
            unavailable(f"{name}: {(probe or {}).get('detail') or 'not found'}"), probe=probe
        )
    try:
        return {
            "status": "ok",
            "executable": found,
            "executable_sha256": sha256_file(found),
            "module": module,
            "module_sha256": sha256_file(module),
            "probe": probe,
        }
    except OSError as error:
        return dict(unavailable(error), probe=probe)


def toolchain(arch):
    from . import coverage

    try:
        return {
            "status": "ok",
            "sha256": coverage.toolchain_digest(arch),
            "fp8_encodings": sorted(coverage.fp8_encodings(arch)),
        }
    except Exception as error:  # noqa: BLE001 - recorded, the verdict refuses it
        return unavailable(f"{type(error).__name__}: {error}")


def collect(arch, *, session=None, probe=None, settings=None, deny_roots=(), search=None):
    """The job's provenance, made of the session's ``base`` (collected here if not given), the
    scorer, toolchain, fixed limits, the search configuration the workers run with
    (``driver.search_configuration``; the constants if omitted) and the required settings."""
    from . import driver, names

    record = dict(session) if session else base(deny_roots=deny_roots)
    if probe is None:
        from .scoring import probe_native

        probe = probe_native(arch=arch)
    constants = search or driver.search_constants()
    # A settings object or a mapping of one. names.current stores either under today's keys.
    required = settings.as_dict() if hasattr(settings, "as_dict") else settings
    record.update(
        schema=SCHEMA,
        arch=arch,
        scorer=scorer(probe),
        toolchain=toolchain(arch),
        limits=dict(constants["limits"], overridable=False),
        search={k: v for k, v in constants.items() if k != "limits"},
        required_settings=names.current("required_settings", required) or {},
    )
    return record


def _hex(value, length=64):
    return isinstance(value, str) and len(value) == length and not set(value) - set(HEX)


def missing(record):
    """Reasons the provenance is incomplete (empty when complete). Each required item must hold
    its values (commit, hashes, the fixed limits, the search settings), not only a status."""
    from . import driver

    if not isinstance(record, dict):
        return ["provenance: not recorded"]
    reasons = []
    values = {
        "git": lambda item: _hex(item.get("commit"), 40) and type(item.get("dirty")) is bool,
        "sources": lambda item: _hex(item.get("sha256")),
        "scorer": lambda item: _hex(item.get("module_sha256"))
        and _hex(item.get("executable_sha256")),
        "toolchain": lambda item: _hex(item.get("sha256")),
    }
    for key in REQUIRED:
        item = record.get(key)
        if not isinstance(item, dict) or item.get("status") != "ok":
            why = item.get("reason", "not recorded") if isinstance(item, dict) else "not recorded"
            reasons.append(f"provenance {key}: {why}")
        elif not values[key](item):
            reasons.append(f"provenance {key}: recorded without its values")
    limits = record.get("limits") or {}
    fixed = dict(driver.search_constants()["limits"], overridable=False)
    if limits != fixed:
        reasons.append("provenance: limits not recorded as the fixed ones")
    search = record.get("search") or {}
    if sorted(search) != sorted(driver.SEARCH_OPTIONS) or not all(
        type(value) is int for value in search.values()
    ):
        reasons.append("provenance: search settings not recorded")
    return reasons
