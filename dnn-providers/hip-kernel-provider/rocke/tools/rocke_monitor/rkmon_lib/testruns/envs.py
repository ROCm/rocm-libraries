# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Environments: an ordered list of components, one base then layers, each stating what it provides; their
capabilities and coherence, the Python layer's pin, and the pin ledger.

- KINDS: each component kind -> whether it is a base. BASE_BACKENDS: a base kind -> the backend type it runs on.
- TREE_SOURCES: the sources a `tree` takes (`archive`, `git`, `hook`, `installed`); PREPARED: what the monitor prepares
  itself (every tree source but `installed`, and a `python` layer), which `owner: administrator` never fits.
- `capabilities(components) -> dict`: what an environment offers: `os` (its base's), `programs`, `python_modules`
  (lists, in order, without repeats) and `resources` ({name: owner level or None}: a component's level is its
  resources').
- `needs(component) -> [resource]`: the resources a component's own fields name as `{resource:<name>}`: what its
  preparation depends on.
- `problems(name, components, backend_type=None) -> [why]`: why environment NAME is refused: no base first, a second
  base, a kind or owner level this code doesn't know, `owner: administrator` on anything but an `installed` tree or an
  `image` base, an `installed` tree with no `version_file`, a tree with no known source, a base on another backend
  type than BASE_BACKENDS names (when BACKEND_TYPE is given), a component whose preparation needs a resource that only
  itself or a later component provides (or none does), a `develop` path that is not also a `tree:` source of its
  Python layer.
- `python_pin(version, lock_text) -> str`: a Python layer's pin, its interpreter version and the hash of its resolved
  lock: `<version>+<sha256 of the lock, 16 hex digits>`.
- `package_lines(component, tree) -> [line]`: a Python layer's package set before resolution: its package names, and
  the lines of each `tree:<path>` requirements or lock file, read from TREE (the tested tree); `from_plan` adds
  nothing here. ValueError for a `tree:` path outside TREE or not a file.
- `component_paths(components, prepared=None) -> {component: path}`: where each component sits on the node: an
  `installed` tree's own path; a tree or Python layer the backend prepared, its path in PREPARED; a base, none.
- `resource_paths(components, paths) -> {resource: path}`: each resource the components provide -> its component's
  path (PATHS, `component_paths`), for the ones that have one.
- `check_input(job, components, *, paths, pins, storage=(), recheck=False) -> dict`: the built-in preflight's input
  (`testruns.check_input`) for JOB (plans.job) on an environment: the OS, programs and Python modules it asks for;
  `folders`, each resource it asks for -> its component's path (PATHS); every tree of the environment with its path,
  owner level, `version_file` and the version its pin says (PINS: {component: pin}; an installed tree's pin is the
  version it must show); the devices its accelerator asks for. STORAGE: the backend's storage folders whose parents
  may be writable (`allow_writable_parents`): a tree inside one is walked from it (`from`), and with RECHECK each
  component path inside one is a pair (`recheck`: {stop, path}) the job-start re-check walks.
- Ledger(folder): the pin ledger, `pins.json` in FOLDER (state/testruns): per environment and component its `active`
  pin, at most one `candidate`, and the pins still `cited` by kept runs.
  - `pins(env) -> {component: active}`; `entry(env, component) -> dict`; `all() -> dict`.
  - `set_pin(env, component, value)`: VALUE becomes the component's candidate, in place of any before it.
  - `approve(env) -> {component: pin}` / `decline(env) -> {component: pin}`: every candidate of ENV made active, or
    dropped; what was decided. ValueError when ENV has no candidate.
  - `cite(env, pins)` / `release(env, pins)`: a kept run that cites PINS ({component: pin}) begins or ends.
- `ledger_folder(state_dir) -> path`: the test runs' own state folder, `<state>/testruns`.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re

from .. import whole_file

KINDS = {"host": True, "image": True, "tree": False, "python": False}
BASE_BACKENDS = {"host": "local", "image": "slurm"}
TREE_SOURCES = ("archive", "git", "hook", "installed")
OWNERS = ("administrator", "account")
RESOURCE_REF = re.compile(r"\{resource:([^}]+)\}")
LEDGER_FILE = "pins.json"


def _list(value) -> list:
    return list(value) if isinstance(value, (list, tuple)) else []


def _provides(c: dict) -> dict:
    p = c.get("provides")
    return p if isinstance(p, dict) else {}


def _resources(c: dict) -> list:
    out = []
    for r in _list(_provides(c).get("resources")):
        name = r.get("name") if isinstance(r, dict) else r
        if name:
            out.append(str(name))
    return out


def capabilities(components: list) -> dict:
    """What the environment offers."""
    out = {"os": None, "programs": [], "python_modules": [], "resources": {}}
    for c in components:
        p = _provides(c)
        if KINDS.get(c.get("kind")) and p.get("os"):
            out["os"] = str(p["os"])
        for key in ("programs", "python_modules"):
            for item in _list(p.get(key)):
                if item not in out[key]:
                    out[key].append(str(item))
        for name in _resources(c):
            out["resources"][name] = c.get("owner") or None
    return out


def needs(component: dict) -> list:
    """The resources the component's own fields name."""
    text = json.dumps({k: v for k, v in component.items() if k != "provides"})
    return list(dict.fromkeys(RESOURCE_REF.findall(text)))


def _prepared(c: dict) -> bool:
    if c.get("kind") == "python":
        return True
    source = c.get("source")
    return c.get("kind") == "tree" and not (
        isinstance(source, dict) and "installed" in source
    )


def problems(name: str, components: list, backend_type: str | None = None) -> list:
    """Why environment NAME is refused; empty when it stands."""
    out: list = []
    if not components or not KINDS.get(components[0].get("kind")):
        out.append(f"{name}: an environment starts with a base (host or image)")
    seen: dict = {}
    for i, c in enumerate(components):
        cname, kind = c.get("name") or f"#{i + 1}", c.get("kind")
        where = f"{name}: {cname}"
        if kind not in KINDS:
            out.append(f"{where}: kind {kind!r} is not one of {', '.join(KINDS)}")
            continue
        if i and KINDS[kind]:
            out.append(f"{where}: a second base")
        if backend_type and KINDS[kind] and BASE_BACKENDS[kind] != backend_type:
            out.append(
                f"{where}: a {kind} base runs only on the {BASE_BACKENDS[kind]} backend"
            )
        owner = c.get("owner")
        if owner is not None and owner not in OWNERS:
            out.append(f"{where}: owner {owner!r} is not one of {', '.join(OWNERS)}")
        if owner == "administrator" and (_prepared(c) or kind == "host"):
            out.append(
                f"{where}: owner administrator only on an installed tree or an image base"
            )
        if kind == "tree":
            source = c.get("source")
            keys = [k for k in TREE_SOURCES if isinstance(source, dict) and k in source]
            if len(keys) != 1:
                out.append(
                    f"{where}: a tree's source is one of {', '.join(TREE_SOURCES)}"
                )
            elif keys == ["installed"] and not c.get("version_file"):
                out.append(f"{where}: an installed tree has a version_file")
        for r in needs(c):
            if r not in seen:
                later = [d.get("name") for d in components[i:] if r in _resources(d)]
                why = (
                    f"provided by {later[0]}, itself or a later component"
                    if later
                    else "provided by no component"
                )
                out.append(f"{where}: its preparation needs {r}, {why}")
        if kind == "python":
            sources = {
                str(p)[len("tree:") :]
                for p in _list(c.get("packages"))
                if str(p).startswith("tree:")
            }
            for path in _list(c.get("develop")):
                if str(path) not in sources:
                    out.append(
                        f"{where}: develop path {path} is not also a tree: source"
                    )
        for r in _resources(c):
            seen.setdefault(r, cname)
    return out


def python_pin(version: str, lock_text: str) -> str:
    """A Python layer's pin: its version and its lock's hash."""
    return f"{version}+{hashlib.sha256(lock_text.encode()).hexdigest()[:16]}"


def package_lines(component: dict, tree) -> list:
    """A Python layer's package set before resolution."""
    root = pathlib.Path(tree).resolve()
    out: list = []
    for p in _list(component.get("packages")):
        p = str(p)
        if p == "from_plan":
            continue
        if not p.startswith("tree:"):
            out.append(p)
            continue
        f = (root / p[len("tree:") :]).resolve()
        if root not in f.parents or not f.is_file():
            raise ValueError(f"{p}: not a file in the tested tree")
        for line in f.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                out.append(line)
    return out


def component_paths(components: list, prepared: dict | None = None) -> dict:
    """Where each component sits on the node."""
    out = {}
    for c in components:
        name = str(c.get("name") or "")
        source = c.get("source")
        if (
            c.get("kind") == "tree"
            and isinstance(source, dict)
            and "installed" in source
        ):
            out[name] = str(source["installed"])
        elif _prepared(c) and (prepared or {}).get(name):
            out[name] = str(prepared[name])
    return out


def resource_paths(components: list, paths: dict) -> dict:
    """Each resource -> its component's path."""
    return {
        r: paths[str(c.get("name"))]
        for c in components
        for r in _resources(c)
        if paths.get(str(c.get("name")))
    }


def _within(path: str, folder: str) -> bool:
    p, f = pathlib.PurePosixPath(path), pathlib.PurePosixPath(folder)
    return p == f or f in p.parents


def check_input(
    job: dict,
    components: list,
    *,
    paths: dict,
    pins: dict,
    storage=(),
    recheck: bool = False,
) -> dict:
    """The built-in preflight's input for JOB on an environment."""
    req = job.get("requirements") or {}
    where = resource_paths(components, paths)
    folders = {}
    for r in req.get("resources") or []:
        name = r.get("name") if isinstance(r, dict) else r
        if where.get(name):
            folders[str(name)] = where[name]
    trees, pairs = [], []
    for c in components:
        name = str(c.get("name") or "")
        path = paths.get(name)
        if not path:
            continue
        stop = next((s for s in storage if _within(path, str(s))), None)
        if c.get("kind") == "tree":
            tree = {"component": name, "path": path}
            for key in ("owner", "version_file"):
                if c.get(key):
                    tree[key] = c[key]
            source = c.get("source")
            if isinstance(source, dict) and "installed" in source and pins.get(name):
                tree["version"] = str(pins[name])
            if stop:
                tree["from"] = str(stop)
            trees.append(tree)
        if recheck and stop:
            pairs.append({"stop": str(stop), "path": path})
    body = {
        "os": req.get("os"),
        "programs": list(req.get("programs") or []),
        "python_modules": list(req.get("python_modules") or []),
        "folders": folders,
        "trees": trees,
        "devices": int((req.get("accelerator") or {}).get("devices") or 0),
    }
    if req.get("accelerator") and not body["devices"]:
        body["devices"] = 1
    if pairs:
        body["recheck"] = pairs
    return {"format": "testruns.check_input", "edition": 1, **body}


class Ledger:
    """The pin ledger: see the module's docstring."""

    def __init__(self, folder):
        self.path = pathlib.Path(folder) / LEDGER_FILE

    def all(self) -> dict:
        try:
            doc = json.loads(self.path.read_text())
        except FileNotFoundError:
            return {}
        return doc if isinstance(doc, dict) else {}

    def _save(self, doc: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        whole_file.write(
            self.path,
            (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode(),
            0o600,
        )

    def entry(self, env: str, component: str) -> dict:
        e = self.all().get(env, {}).get(component) or {}
        return {
            "active": e.get("active"),
            "candidate": e.get("candidate"),
            "cited": list(e.get("cited") or []),
        }

    def pins(self, env: str) -> dict:
        return {
            c: e.get("active")
            for c, e in self.all().get(env, {}).items()
            if e.get("active") is not None
        }

    def set_pin(self, env: str, component: str, value: str) -> None:
        doc = self.all()
        e = doc.setdefault(env, {}).setdefault(component, {})
        e["candidate"] = str(value)
        self._save(doc)

    def _decide(self, env: str, approve: bool) -> dict:
        doc = self.all()
        decided = {
            c: e["candidate"]
            for c, e in doc.get(env, {}).items()
            if e.get("candidate") is not None
        }
        if not decided:
            raise ValueError(f"{env} has no candidate pin")
        for c, pin in decided.items():
            e = doc[env][c]
            if approve:
                e["active"] = pin
            e["candidate"] = None
        self._save(doc)
        return decided

    def approve(self, env: str) -> dict:
        return self._decide(env, True)

    def decline(self, env: str) -> dict:
        return self._decide(env, False)

    def cite(self, env: str, pins: dict) -> None:
        doc = self.all()
        for c, pin in pins.items():
            cited = doc.setdefault(env, {}).setdefault(c, {}).setdefault("cited", [])
            if pin not in cited:
                cited.append(pin)
        self._save(doc)

    def release(self, env: str, pins: dict) -> None:
        doc = self.all()
        for c, pin in pins.items():
            e = doc.get(env, {}).get(c) or {}
            if pin in (e.get("cited") or []):
                e["cited"].remove(pin)
        self._save(doc)


def ledger_folder(state_dir) -> pathlib.Path:
    """The test runs' own state folder, state/testruns."""
    return pathlib.Path(state_dir) / "testruns"
