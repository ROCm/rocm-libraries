# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The test results interface: the one way test results reach the views and the merge gate. A test results source
answers, for one head and base ref, each check it serves with a Result; the deploy setting `test_results` chooses
which source serves each check. The monitor's own test runs are one source; another CI can be another. This module
imports no feature: a source is added at the extension point `sources` (rkmon_lib/extensions.py).

- SETTING: the deploy key, `test_results`: `default_source` (the source of every check `sources` doesn't name; unset:
  none) and `sources` (check -> source). With no source set there is no test results row, card or gate.
- PASS, FAIL, PENDING: a check's gate. NOT_RUN: the headline of a check the settings give a source that answered
  nothing for it.
- Result(gate, headline, counts, stack, links): one check's answer: GATE (PASS, FAIL or PENDING), HEADLINE (the
  source's word for its state), COUNTS ({pass, fail, error, skip, ran}; {} when nothing ran), STACK (the failure
  stack, a list of lines) and LINKS (the logs, [{name, url}]).
- Source: a test results source, the entry type of the extension point `sources` (extensions.Source).
- `chosen(cfg) -> (default_source, {check: source})`: the setting as the configuration holds it; (None, {}) unset.
- `enabled(cfg) -> bool`: some source is set.
- `source_of(cfg, check) -> str | None`: the source that serves CHECK: the one `sources` names, else the default.
- `problems(cfg) -> [str]`: each source the setting names that no plug-in adds, and a setting of the wrong shape.
- `answer(cfg, store, head, base_ref) -> {check: Result}`: each check's answer from the source that serves it, a
  source's answers for checks another source serves left out; a check `sources` names whose source gave no answer
  (or is not added) is PENDING, NOT_RUN. {} with no source set.
"""

from __future__ import annotations

from typing import NamedTuple

from . import extensions

SETTING = "test_results"
PASS, FAIL, PENDING = "PASS", "FAIL", "PENDING"
NOT_RUN = "NOT RUN"


class Result(NamedTuple):
    gate: str
    headline: str
    counts: dict
    stack: list
    links: list


Source = extensions.Source


def _map(value) -> dict:
    return value if isinstance(value, dict) else {}


def _raw(cfg):
    return dict.get(cfg, SETTING) if isinstance(cfg, dict) else None


def chosen(cfg) -> tuple:
    """The setting: see the module's docstring."""
    raw = _map(_raw(cfg))
    default = raw.get("default_source")
    by_check = {str(c): str(s) for c, s in _map(raw.get("sources")).items() if s}
    return (str(default) if default else None), by_check


def enabled(cfg) -> bool:
    """Some source is set."""
    default, by_check = chosen(cfg)
    return bool(default or by_check)


def source_of(cfg, check: str) -> str | None:
    """The source that serves CHECK."""
    default, by_check = chosen(cfg)
    return by_check.get(check, default)


def problems(cfg) -> list:
    """The setting's problems: see the module's docstring."""
    raw = _raw(cfg)
    if raw is None:
        return []
    if not isinstance(raw, dict):
        return [f"{SETTING}: should be a map"]
    out = []
    if "sources" in raw and not isinstance(raw["sources"], dict):
        out.append(f"{SETTING}.sources: should be a map of check to source")
    added = extensions.entries("sources")
    default, by_check = chosen(cfg)
    for where, name in [(f"{SETTING}.default_source", default)] + [
        (f"{SETTING}.sources.{c}", s) for c, s in by_check.items()
    ]:
        if name and name not in added:
            out.append(f"{where}: {name} is no test results source this monitor has")
    return out


def answer(cfg, store, head: str, base_ref: str) -> dict:
    """Each check's answer from the source that serves it: see the module's docstring."""
    default, by_check = chosen(cfg)
    added = extensions.entries("sources")
    out: dict = {}
    for name in dict.fromkeys([default, *by_check.values()]):
        if not name or name not in added:
            continue
        for check, result in added[name].results(cfg, store, head, base_ref).items():
            if source_of(cfg, check) == name:
                out[check] = result
    for check in by_check:
        out.setdefault(check, Result(PENDING, NOT_RUN, {}, [], []))
    return out
