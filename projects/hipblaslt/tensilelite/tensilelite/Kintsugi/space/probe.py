# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The default probe set of one kernel, and the request state each probe ends in.

A probe asks the oracle for one other value of one stored parameter, with every other
input held. The set is defined here once, from the catalog. It is every other value of a
small domain and, for a large one, the values in use, the neighbours of the kernel's own
value and the extremes. Domains are those of the kernel's architecture. No probe sets a
bypass flag or an active diagnostic value.
"""

from __future__ import annotations

import contextlib
import io
from types import SimpleNamespace

from ..structure import GEOMETRY, neighbors, registered_values
from .activate import _plain
from .schema import classify, decode_column, slot_states, typed, value_key

PROBE_POLICIES = {"MIWaveTile": "wave_tile", "MIWaveGroup": "wave_group"}


def _same(first: object, second: object) -> bool:
    """Typed equality. True is not 1, and a version equals only a version."""
    return value_key(typed(first)) == value_key(typed(second))


def _others(values: list, current: object) -> list:
    return [value for value in values if not _same(value, current)]


def _large(values: list, current: object, used: list) -> list:
    """Values in use, the neighbours of the current value and the two extremes.

    Numbers are neighbours by size, wherever the registry lists them; other values by
    their place in the registry.
    """
    if all(type(value) is int for value in values):
        values = sorted(values)
    place = next((index for index, value in enumerate(values) if _same(value, current)), None)
    chosen = list(used)
    if place is not None:
        chosen += values[max(place - 1, 0) : place] + values[place + 1 : place + 2]
    chosen += [values[0], values[-1]]
    found: list = []
    for value in chosen:
        registered = any(_same(value, known) for known in values)
        if registered and not any(_same(value, known) for known in (current, *found)):
            found.append(value)
    return found


def values_in_use(catalog: dict, section: dict, decode) -> dict:
    """The values the accepted witnesses of a section bind, per stored key of a large domain.

    ``decode`` turns a typed value back into the generator's own, so a version stays a
    version. These are the values in use that the default star asks beside the
    neighbours of a kernel's own value and the extremes.
    """
    slots = section["slots"]
    accepted = [slot for slot, state in enumerate(slot_states(section)) if state == "accepted"]
    found = {}
    for field in catalog["fields"]:
        if field["namespace"] != "solution" or field["domain"]["kind"] != "large":
            continue
        column = section["columns"].get(field["id"])
        if column is None:
            continue
        effective = decode_column(column["e"], slots)
        used = sorted({effective[slot] for slot in accepted if effective[slot] >= 0})
        found[field["name"]] = [decode(column["values"][index]) for index in used]
    return found


def default_probes(catalog: dict, incumbent, *, in_use: dict | None = None) -> list[tuple]:
    """Every ``(parameter, value)`` of the default star of one kernel, in catalog order.

    ``in_use`` gives, per parameter of a large domain, the values other loaded kernels
    bind. A bypass field is never probed. A diagnostic field is probed only back to the
    generator's neutral default.
    """
    arch = catalog["arch"]
    state = incumbent.base.getAttributes()
    probes = []
    for field in catalog["fields"]:
        name, facets = field["name"], field["facets"]
        if field["namespace"] not in ("solution", "mi") or "bypass" in facets or name not in state:
            continue
        current = _plain(state[name])
        if name in GEOMETRY:
            if incumbent.geometry_reason is None:
                policy = SimpleNamespace(name=name, neighbors=PROBE_POLICIES[name])
                probes += [(name, value) for value in neighbors(policy, current, arch)]
            continue
        values = registered_values(name, arch) if field["namespace"] == "solution" else None
        if values is None or field["domain"]["kind"] not in ("enum", "large"):
            continue
        if "diagnostic" in facets:
            neutral = [
                value
                for value in values
                if "default" in field and value_key(typed(value)) == value_key(field["default"])
            ]
            chosen = _others(neutral, current)
        elif field["domain"]["kind"] == "enum":
            chosen = _others(values, current)
        else:
            chosen = _large(values, current, (in_use or {}).get(name, []))
        probes += [(name, value) for value in chosen]
    return probes


def evaluate(incumbent, edits: dict) -> tuple[str, dict | None, str | None]:
    """One request's final state, its raw verdict and, for a failure, what was raised.

    The final verdict is the released answer where there is one.
    """
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # the generator prints its rejections
            verdict = incumbent.evaluate(edits)
    except (Exception, SystemExit) as error:
        return classify(error=error), None, f"{type(error).__name__}: {error}"
    return classify(verdict), verdict, None
