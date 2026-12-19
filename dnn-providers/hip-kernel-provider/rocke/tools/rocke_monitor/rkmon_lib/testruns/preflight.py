# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The built-in preflight and the ownership walk. Standard library only and no import of the package, so the job script
runs this file alone on the job's node: `python3 preflight.py check|recheck --input <file> --out <file> [--work
<folder>] [--output <folder>]`, the input a `testruns.check_input` file (`--work` and `--output` name the job's
folders, which the job script makes, in place of the input's), the output a `testruns.preflight` file; it exits 0
when the verdict is ok, else 1.

The ownership walk is this module's, and every caller uses it:
- LEVELS: an owner level -> the words naming who may own a file at it (`administrator`: root; `account`: root or the
  account the job runs as).
- `walk(component, path, level, uid, stop_at=None, whole=True, stat=os.lstat) -> str`: why the tree at PATH fails the
  walk at LEVEL for the job's account UID, else "". Every folder on the tree's real path from `/` down must not be
  writable by group or others ("toolchain: /scratch/ on its path is writable by group"); then the tree's own files
  and folders (all of them when WHOLE, as admission walks; else its top folder and its library folders, LIBRARY_FOLDERS,
  with what they hold, as each job's preflight does) must be owned as LEVEL requires ("toolchain: lib/libx.so is owned
  by uid 1234, not root") and not writable by group or others ("toolchain: lib/ is writable by others"). STOP_AT, a
  storage folder of a backend whose storage sets `allow_writable_parents`: when the tree's real path is inside it, the
  folders above STOP_AT go unchecked, and STOP_AT with every folder between it and the tree must be owned as LEVEL
  requires and not writable by group or others. A symbolic link is checked for its own owner, then followed: its
  target's real path is walked as the tree's is (from `/`, or from STOP_AT when the target is inside it), and the
  target itself must be owned as LEVEL requires and not writable by group or others ("toolchain: lib/libx.so ->
  /tmp/x/libx.so is writable by others"); a link to a folder outside the tree has that folder walked where it goes,
  as the tree is (each real folder once). A link to nothing is passed over. The first offending path is named.
- `recheck(pairs, uid, stat=os.lstat) -> str`: the job-start re-check on a backend with `allow_writable_parents`:
  for each (storage folder, path it uses) pair, every folder from the storage folder down to the path, both included,
  must still be owned by root or UID and not writable by group or others; else "<folder> is no longer owned by the
  job's account".
- `check(doc, uid, stat=os.lstat, which=shutil.which, devices=count_devices) -> dict`: the built-in preflight of DOC
  (a check_input): the OS matches; the work and output folders are new (empty) and writable; every tree is present,
  at its pinned version (`version_file` read against `version`), and passes the walk at its owner level (WHOLE off);
  the programs are on the PATH; the Python modules are found; the named folders exist; the devices are visible. A
  missing capability is `cannot_run_here` of kind `missing_capability`, naming every one (`program:<name>`,
  `python_module:<name>`, `folder:<name>`, `tree:<component>`, `os:<name>`) with the first reason; folders that are not
  new or writable, or too few devices, are `broken`. Its facts: the OS, the Python version, the devices seen.
- `count_devices() -> int`: the accelerators this node shows (its render nodes).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import shutil
import stat as statmod
import sys
from importlib import util as import_util

LEVELS = {"administrator": "root", "account": "root or the job's account"}
LIBRARY_FOLDERS = ("lib", "lib64")


def _owners(level: str, uid: int) -> set:
    if level not in LEVELS:
        raise ValueError(f"{level} is no owner level")
    return {0} if level == "administrator" else {0, uid}


def _writable(st) -> str:
    if statmod.S_ISLNK(st.st_mode):
        return ""
    if st.st_mode & statmod.S_IWOTH:
        return "others"
    if st.st_mode & statmod.S_IWGRP:
        return "group"
    return ""


def _chain(top: str, bottom: str) -> list:
    """The folders from TOP down to BOTTOM, both included (BOTTOM inside TOP, both real paths)."""
    out = [top]
    rest = os.path.relpath(bottom, top)
    if rest != ".":
        for part in rest.split(os.sep):
            out.append(os.path.join(out[-1], part))
    return out


def _inside(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def _entry(component, rel, st, owners, level) -> str:
    if st.st_uid not in owners:
        return f"{component}: {rel} is owned by uid {st.st_uid}, not {LEVELS[level]}"
    who = _writable(st)
    return f"{component}: {rel} is writable by {who}" if who else ""


def _tree_entries(real: str, whole: bool):
    """(relative name, path) of what the walk checks inside the tree at REAL, its top folder first."""
    yield "./", real
    if whole:
        for root, dirs, files in os.walk(real):
            dirs.sort()
            for name in sorted(dirs) + sorted(files):
                p = os.path.join(root, name)
                rel = os.path.relpath(p, real)
                yield (rel + "/" if name in dirs else rel), p
        return
    for lib in LIBRARY_FOLDERS:
        folder = os.path.join(real, lib)
        if not os.path.isdir(folder):
            continue
        yield lib + "/", folder
        for name in sorted(os.listdir(folder)):
            yield f"{lib}/{name}", os.path.join(folder, name)


def _path(component, folder, stop, owners, level, stat) -> str:
    """The folders on FOLDER's real path, FOLDER included: from STOP when FOLDER is inside it, each owned as LEVEL
    requires and not writable by group or others; else from `/`, none writable by group or others.
    """
    if stop and _inside(folder, stop):
        for f in _chain(stop, folder):
            problem = _entry(component, f.rstrip(os.sep) + "/", stat(f), owners, level)
            if problem:
                return problem
        return ""
    for f in _chain(os.sep, folder):
        who = _writable(stat(f))
        if who:
            return f"{component}: {f.rstrip(os.sep)}/ on its path is writable by {who}"
    return ""


def _tree(component, real, top, prefix, whole, stop, owners, level, stat, seen) -> str:
    """The tree at REAL (a real path): its top folder named TOP, its entries PREFIX + their path in it; each link
    followed (see `walk`)."""
    for rel, p in _tree_entries(real, whole):
        name = top if rel == "./" else prefix + rel
        st = stat(p)
        problem = _entry(component, name, st, owners, level)
        if problem:
            return problem
        if not statmod.S_ISLNK(st.st_mode) or not os.path.exists(p):
            continue
        target = os.path.realpath(p)
        shown = f"{name.rstrip('/')} -> {target}"
        problem = _path(
            component, os.path.dirname(target), stop, owners, level, stat
        ) or _entry(component, shown, stat(target), owners, level)
        if problem:
            return problem
        if os.path.isdir(target) and not _inside(target, real) and target not in seen:
            seen.add(target)
            problem = _tree(
                component,
                target,
                shown + "/",
                shown + "/",
                whole,
                stop,
                owners,
                level,
                stat,
                seen,
            )
            if problem:
                return problem
    return ""


def walk(
    component: str,
    path: str,
    level: str,
    uid: int,
    stop_at: str | None = None,
    whole: bool = True,
    stat=os.lstat,
) -> str:
    """Why the tree at PATH fails the walk at LEVEL; "" when it passes."""
    owners = _owners(level, uid)
    real = os.path.realpath(path)
    stop = os.path.realpath(stop_at) if stop_at else None
    if real != os.sep and real != stop:
        problem = _path(component, os.path.dirname(real), stop, owners, level, stat)
        if problem:
            return problem
    top = real.rstrip(os.sep) + "/"
    return _tree(component, real, top, "", whole, stop, owners, level, stat, {real})


def recheck(pairs, uid: int, stat=os.lstat) -> str:
    """The job-start re-check of each (storage folder, path) pair; "" when every folder still passes."""
    for stop, path in pairs:
        top, real = os.path.realpath(stop), os.path.realpath(path)
        chain = _chain(top, real) if _inside(real, top) else [top, real]
        for folder in chain:
            try:
                st = stat(folder)
            except OSError:
                return f"{folder} is no longer owned by the job's account"
            if st.st_uid not in (0, uid) or _writable(st):
                return f"{folder} is no longer owned by the job's account"
    return ""


def count_devices() -> int:
    """The accelerators this node shows: its render nodes."""
    return len(glob.glob("/dev/dri/renderD*"))


def _version(tree: dict) -> str:
    vf = tree.get("version_file")
    if not vf:
        return ""
    p = vf if os.path.isabs(vf) else os.path.join(tree["path"], vf)
    try:
        with open(p, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def check(
    doc: dict, uid: int, stat=os.lstat, which=shutil.which, devices=count_devices
) -> dict:
    """The built-in preflight of DOC (a testruns.check_input)."""
    missing: list = []
    reasons: list = []
    facts = {
        "os": platform.system().lower(),
        "python": platform.python_version(),
    }

    def lack(what: str, why: str) -> None:
        missing.append(what)
        reasons.append(why)

    def broken(why: str) -> dict:
        return {
            "format": "testruns.preflight",
            "edition": 1,
            "verdict": "broken",
            "facts": facts,
            "reason": why,
        }

    want_os = doc.get("os")
    if want_os and want_os != facts["os"]:
        lack(f"os:{want_os}", f"the node runs {facts['os']}, not {want_os}")
    for key in ("work", "output"):
        folder = doc.get(key)
        if not folder:
            continue
        if not os.path.isdir(folder) or os.listdir(folder):
            return broken(f"the {key} folder is not new: {folder}")
        if not os.access(folder, os.W_OK):
            return broken(f"the {key} folder is not writable: {folder}")
    for tree in doc.get("trees") or []:
        name, path = tree["component"], tree["path"]
        if not os.path.isdir(path):
            lack(f"tree:{name}", f"{name}: {path} is not on this node")
            continue
        if tree.get("version") and _version(tree) != str(tree["version"]):
            lack(
                f"tree:{name}",
                f"{name}: version {_version(tree) or 'unknown'}, not {tree['version']}",
            )
            continue
        if tree.get("owner"):
            problem = walk(
                name, path, tree["owner"], uid, tree.get("from"), whole=False, stat=stat
            )
            if problem:
                lack(f"tree:{name}", problem)
    for program in doc.get("programs") or []:
        if not which(program):
            lack(f"program:{program}", f"{program} is not on the PATH")
    for module in doc.get("python_modules") or []:
        try:
            found = import_util.find_spec(module) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            lack(f"python_module:{module}", f"the Python module {module} is not found")
    for name, folder in sorted((doc.get("folders") or {}).items()):
        if not os.path.isdir(folder):
            lack(f"folder:{name}", f"the folder {name} is not on this node")
    want = int(doc.get("devices") or 0)
    if want:
        seen = devices()
        facts["devices_seen"] = seen
        if seen < want:
            return broken(f"sees {seen} accelerators, needs {want}")
    if missing:
        return {
            "format": "testruns.preflight",
            "edition": 1,
            "verdict": "cannot_run_here",
            "facts": facts,
            "cannot_run_here": {
                "kind": "missing_capability",
                "missing": missing,
                "reason": reasons[0],
            },
        }
    return {
        "format": "testruns.preflight",
        "edition": 1,
        "verdict": "ok",
        "facts": facts,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="preflight.py")
    ap.add_argument("action", choices=("check", "recheck"))
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None)
    ap.add_argument("--output", default=None)
    a = ap.parse_args(argv)
    with open(a.input, encoding="utf-8") as f:
        doc = json.load(f)
    for key in ("work", "output"):
        if getattr(a, key):
            doc[key] = getattr(a, key)
    if doc.get("format") != "testruns.check_input" or doc.get("edition") != 1:
        out = {
            "format": "testruns.preflight",
            "edition": 1,
            "verdict": "broken",
            "reason": "an input edition the reader can't read",
        }
    elif a.action == "check":
        out = check(doc, os.getuid())
    else:
        pairs = [(r["stop"], r["path"]) for r in doc.get("recheck") or []]
        problem = recheck(pairs, os.getuid())
        out = {"format": "testruns.preflight", "edition": 1, "verdict": "ok"}
        if problem:
            out = dict(out, verdict="broken", reason=problem)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(tmp, a.out)
    return 0 if out["verdict"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
