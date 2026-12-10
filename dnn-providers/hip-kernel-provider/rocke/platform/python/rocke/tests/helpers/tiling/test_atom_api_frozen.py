# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The atom API is frozen at the WP7 exit (AICK-3607, plan section 5).

The snapshot `atom_api_wp7.json` holds the public names of the atom modules that the atom kernels
(`rocke.kernels.gemm`) use, with their signatures, dataclass fields, methods and properties. WP8 (the
held-out kernel) must not change an existing atom: a new atom or a new parameter is an addition, and
the plan records it as a finding. This test fails on any change, so each one is a deliberate update:

    ROCKE_UPDATE_ATOM_API=1 pytest tests/helpers/tiling/test_atom_api_frozen.py

An addition must be listed in `atom_api_additions.json` (per work package); write the new ones
under work package `<WP>` with `ROCKE_UPDATE_ATOM_API_ADDITIONS=<WP>`. `ROCKE_ATOM_API_ALLOW_ADDITIONS=1`
skips that check.

Version 2 (user decision Q1, 2026-12-07): a change to an existing entry is allowed when
`atom_api_v2_changes.json` lists it (key -> work package and reason). The snapshot stays the WP7 one,
so the change list is the full record of the changes since the freeze.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import os
import pathlib

MODULES = [
    "budget",
    "copy",
    "device",
    "epilogue",
    "fastmath",
    "grid",
    "lds_tile",
    "mma_atom",
    "pipeline",
    "predicate",
    "reduce",
    "softmax",
    "swizzle",
    "sync",
    "tensors",
]
SNAPSHOT = pathlib.Path(__file__).with_name("atom_api_wp7.json")
# Additions after the freeze, by work package (the plan records each one as a finding).
ADDITIONS = pathlib.Path(__file__).with_name("atom_api_additions.json")
# Version 2 changes to entries of the WP7 snapshot: key -> "<WP>: <reason>".
CHANGES = pathlib.Path(__file__).with_name("atom_api_v2_changes.json")


def _sig(obj) -> str:
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return "?"


def _describe_class(cls) -> dict:
    out = {"kind": "class"}
    if dataclasses.is_dataclass(cls):
        out["fields"] = [
            f"{f.name}: {f.type}"
            + (
                f" = {f.default!r}"
                if f.default is not dataclasses.MISSING
                else (
                    " = <factory>"
                    if f.default_factory is not dataclasses.MISSING
                    else ""
                )
            )
            for f in dataclasses.fields(cls)
            if f.init
        ]
    else:
        out["init"] = _sig(cls.__init__)
    members = {}
    for name, value in vars(cls).items():
        if name.startswith("_"):
            continue
        if isinstance(value, property):
            members[name] = "property"
        elif isinstance(value, (staticmethod, classmethod)):
            members[name] = f"{type(value).__name__} {_sig(value.__func__)}"
        elif inspect.isfunction(value):
            members[name] = _sig(value)
    out["members"] = members
    return out


def current_api() -> dict:
    api = {}
    for mod_name in MODULES:
        mod = importlib.import_module(f"rocke.tiling.{mod_name}")
        names = getattr(mod, "__all__", None) or [
            n
            for n, v in vars(mod).items()
            if not n.startswith("_") and getattr(v, "__module__", None) == mod.__name__
        ]
        entry = {}
        for name in sorted(set(names)):
            obj = getattr(mod, name)
            if inspect.isclass(obj):
                entry[name] = _describe_class(obj)
            elif callable(obj):
                entry[name] = {"kind": "function", "signature": _sig(obj)}
            else:
                entry[name] = {"kind": "value", "repr": repr(obj)[:80]}
        api[mod_name] = entry
    return api


def _flatten(api: dict) -> dict:
    flat = {}
    for mod, entry in api.items():
        for name, desc in entry.items():
            flat[f"{mod}.{name}"] = desc.get("signature") or desc.get("init") or ""
            for f in desc.get("fields", []):
                flat[f"{mod}.{name}.<field>{f.split(':')[0]}"] = f
            for m, s in desc.get("members", {}).items():
                flat[f"{mod}.{name}.{m}"] = s
    return flat


def test_the_atom_api_is_frozen():
    api = current_api()
    if os.environ.get("ROCKE_UPDATE_ATOM_API"):
        SNAPSHOT.write_text(json.dumps(api, indent=1, sort_keys=True) + "\n")
    frozen = _flatten(json.loads(SNAPSHOT.read_text()))
    now = _flatten(api)
    removed = sorted(k for k in frozen if k not in now)
    changed = sorted(k for k in frozen if k in now and frozen[k] != now[k])
    added = sorted(k for k in now if k not in frozen)
    listed = json.loads(CHANGES.read_text()) if CHANGES.exists() else {}
    unlisted = [k for k in changed if k not in listed]
    assert not removed and not unlisted, {
        "removed": removed,
        "changed, not listed": unlisted,
    }
    stale = sorted(k for k in listed if k not in changed)
    assert not stale, {"listed as changed, but equal to the snapshot": stale}
    book = json.loads(ADDITIONS.read_text())
    recorded = {k for keys in book.values() for k in keys}
    package = os.environ.get("ROCKE_UPDATE_ATOM_API_ADDITIONS")
    if package:
        new = [k for k in added if k not in recorded]
        book[package] = sorted(set(book.get(package, [])) | set(new))
        ADDITIONS.write_text(json.dumps(book, indent=1) + "\n")
        recorded |= set(new)
    unrecorded = [k for k in added if k not in recorded]
    if not os.environ.get("ROCKE_ATOM_API_ALLOW_ADDITIONS"):
        assert not unrecorded, {"added, not recorded": unrecorded}
