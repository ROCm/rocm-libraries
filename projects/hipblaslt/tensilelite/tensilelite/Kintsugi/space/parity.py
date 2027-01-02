# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Check that the isolated oracle answers what a full-file reload answers.

The oracle loads one solution alone. Library creation loads the whole file. Here a
sample of answered requests is replayed in full scope. The stored entry is patched in a
copy of the whole parsed file, and every solution of that copy is derived again through
the same loader entry point. A request agrees when

- an accepted move (fixed or released) reloads valid and derives the very witness the
  oracle named, identifier for identifier, from the patch operations the move exports;
- a refused request fails to load, is skipped or is invalid in the full file, or gains
  a type mismatch library creation refuses;
- a normalized request reloads valid and derives the witness the oracle named for it;
- a released move's fixed request is refused in full, as it was alone.

A reload that fails in a way no rule of the generator decided, such as a missing tool,
or that bypasses the generator's checks, decides nothing. The check is indeterminate,
never an agreement and never a refusal.

Requests are stratified by library type, layout and move class (scalar, tuple and MI
geometry, large domain, released) and balanced over accepted, refused and normalized.
Each stratum is asked for ``per_stratum`` checks and each library type for ``per_type``;
what a stratum cannot fill is given to the others of its type, and every shortfall is
reported. One disagreement in a stratum quarantines it. Its isolated answers are
indeterminate and hidden until rerun in full scope. Nothing here is promoted to full
scope by sampling. Only a reload grants it, to the request it reloaded.
"""

from __future__ import annotations

import contextlib
import io
import random
import time
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from ... import LibraryIO
from ..legality import bypass_reason
from ..structure import LOUD, UNSETTLED, Uncertified, explain_refusal, raised, same
from .activate import activation, bindings, bindings_id
from .query import CLASSES, Oracle, move_class, probes
from .rules import raised_by_rule
from .schema import classify, slot_states

STATES = ("accepted", "refused", "normalized")
# Sampling targets in requests per stratum and per library type.
PER_STRATUM = 200
PER_TYPE = 2000


def _raised_alone(library, entry: dict) -> str | None:
    """How the loader fails on this one solution by itself, or None when it loads."""
    mismatches = library.mismatches
    try:
        library.load(deepcopy(entry))
    except (Exception, SystemExit) as error:
        return raised(error)
    finally:
        library.mismatches = mismatches
    return None


class FullFile:
    """One logic file parsed once, reloadable whole with one stored entry replaced.

    It reloads with the assembler and capability map the oracle's own loads use, so
    the two scopes differ only in what is loaded, one solution or the whole file.
    """

    def __init__(self, oracle: Oracle):
        path = oracle.activation.path
        data = LibraryIO.read(str(path), customizedLoader=True)
        if isinstance(data, list):
            data = LibraryIO.parseLibraryLogicList(data, str(path))
        self.data = data
        self.path = str(path)
        self.tools = oracle.incumbent.library.tools
        self.kernel = oracle.incumbent
        baseline = self._load(deepcopy(data))
        self.mismatches = set(getattr(baseline, "typeMismatches", None) or {})

    def _load(self, data):
        with contextlib.redirect_stdout(io.StringIO()):
            return LibraryIO.parseLibraryLogicData(
                data,
                self.path,
                self.tools.assembler,
                splitGSU=self.tools.splitGSU,
                printSolutionRejectionReason=False,
                printIndexAssignmentInfo=False,
                isaInfoMap=self.tools.isaInfoMap,
                lazyLibraryLoading=False,
            )

    def _decided(self, entry: dict, error: BaseException) -> bool:
        """Whether the generator refused on purpose when the whole file failed to load.

        It did when the failure is a rejection that always prints or a ``raise`` of the
        rule inventory; when the entry's own derivation rejects and then fails exactly as
        the reload did; or when the loader fails the same way on the entry alone and the
        derivation rejects it, so the failure belongs to that solution, not to the file or
        the tools. Anything else, such as a missing tool, decided nothing.
        """
        failure = raised(error)
        if LOUD in failure or raised_by_rule(error):
            return True
        kernel = self.kernel
        with contextlib.redirect_stdout(io.StringIO()):
            _, reasons = explain_refusal(
                entry, kernel.defaults, kernel.base, None, failure, crashed=True
            )
            if reasons:
                return True
            if _raised_alone(kernel.library, entry) != failure:
                return False
            _, reasons = explain_refusal(entry, kernel.defaults, kernel.base, None, failure)
        return bool(reasons)

    def reload(self, slot: int, entry: dict) -> dict:
        """Derive the whole file with one entry replaced; describe what became of that slot."""
        data = deepcopy(self.data)
        count = len(data["Solutions"])
        data["Solutions"][slot] = deepcopy(entry)
        try:
            logic = self._load(data)
        except (Exception, SystemExit) as error:
            cause = f"{type(error).__name__}: {error}"
            return {"loaded": False, "decided": self._decided(entry, error), "cause": cause}
        if len(logic.solutions) != count:
            return {"loaded": False, "decided": True, "cause": "the loader skipped a solution"}
        solution = logic.solutions[slot]
        added = set(getattr(logic, "typeMismatches", None) or {}) - self.mismatches
        return {
            "loaded": True,
            "decided": True,
            "valid": bool(solution["Valid"]),
            "bypass": bypass_reason(solution),
            "mismatch": sorted(str(item) for item in added),
            "solution": solution,
        }


def _witness(oracle: Oracle, entry: dict, solution) -> str:
    act = oracle.activation
    return bindings_id(oracle.context, bindings(act.index, act.stored, entry, solution))


def outcome(found: dict) -> str:
    """What library creation made of the slot of a full reload.

    It is ``refused`` where library creation refused on purpose, which means the loader
    skipped or invalidated the slot, a rule refused it, or the loader collected a type
    mismatch. It is ``indeterminate`` where nothing decided, which means an undecided
    failure or a solution that bypasses the checks. Otherwise it is ``accepted``.
    """
    if not found["decided"] or found.get("bypass"):
        return "indeterminate"
    if not found["loaded"] or not found["valid"] or found["mismatch"]:
        return "refused"
    return "accepted"


def _result(state: str, full: str | None, agrees: bool | None, **more) -> dict:
    return {"state": state, "full": full, "agrees": agrees, **more}


def _unsettled(full: FullFile, oracle: Oracle, answer, asked: dict) -> dict:
    """Replay a request refused as unsettled. It derives, but its patch derives another kernel.

    The request and its patch are each reloaded with the whole file. They agree with the
    oracle when the patch is refused or derives another kernel than the request.
    """
    kernel = oracle.incumbent
    changes = answer.requests["fixed"]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            candidate, reasons = kernel._attempt(changes, changes)
    except Uncertified as error:
        return _result("refused", None, None, cause=f"indeterminate alone: {error}")
    if candidate is None or reasons:
        return _result("refused", None, False, cause="unstable")
    patch = oracle._patched(kernel._verdict(candidate, [], changes))
    first, second = full.reload(oracle.slot, asked), full.reload(oracle.slot, patch)
    states = outcome(first), outcome(second)
    if "indeterminate" in states:
        return _result(
            "refused", "indeterminate", None, cause=first.get("cause") or second.get("cause")
        )
    if states[0] == "refused":
        return _result("refused", "request refused", False)
    written = {
        key: patch[key]
        for key in patch
        if key not in oracle.entry or not same(patch[key], oracle.entry[key])
    }
    agrees = states[1] == "refused" or not kernel._same(
        first["solution"], second["solution"], written
    )
    result = _result("refused", "refused" if agrees else "accepted", agrees)
    if not agrees:
        result["cause"] = "the patch reloads to the request's kernel in full"
    return result


def check(full: FullFile, oracle: Oracle, request: dict, record: dict, mode: str = "fixed") -> dict:
    """Replay one answered request of ``oracle`` in full scope; ``mode`` picks the answer.

    ``request`` is the request exactly as it was asked, objects included, and ``record``
    what the oracle answered. The request is asked once more alone, which must give the
    recorded state. An accepted answer is reloaded from the patch operations its move
    exports, exactly as written, and must derive the result witness the record names;
    any other answer reloads the entry it requested. ``agrees`` is True, False, or None
    when the reload decided nothing.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        answer = oracle.incumbent.answer(request)
    state = classify(answer.fixed)
    asked = {**oracle.entry, **deepcopy(answer.requests["fixed"])}
    if state != record["state"]:
        return _result(record["state"], None, False, cause="unstable")
    move = record.get("move")
    if mode == "released":
        released = record.get("released") or {}
        if released.get("state") != "accepted" or not move or move["mode"] != "released":
            return _result("accepted", None, False, cause="no released move to replay")
        # Both answers hold in full. The pinned request is refused and its closure accepted.
        fixed = outcome(full.reload(oracle.slot, asked))
        if fixed == "indeterminate":
            return _result("accepted", "indeterminate", None, cause="the fixed request")
        if fixed != "refused":
            return _result("accepted", "fixed accepted", False)
        entry, expected, state = oracle.apply(move["patch"]), released["result"], "accepted"
    elif state == "accepted":
        if not move or move["mode"] != "fixed":
            return _result(state, None, False, cause="no fixed move to replay")
        entry, expected = oracle.apply(move["patch"]), record["result"]
    elif state == "normalized":
        entry, expected = asked, record["result"]
    else:
        entry, expected = asked, None
    if state == "refused" and record["reasons"][:1] and record["reasons"][0].startswith(UNSETTLED):
        return _unsettled(full, oracle, answer, asked)
    found = full.reload(oracle.slot, entry)
    reached = outcome(found)
    if reached == "indeterminate":
        return _result(
            state, "indeterminate", None, cause=found.get("cause") or found.get("bypass")
        )
    if state == "refused":
        agrees = reached == "refused"
        full_state = reached
    elif reached == "refused":
        full_state, agrees = "refused", False
    else:
        witness = _witness(oracle, entry, found["solution"])
        agrees = witness == expected
        full_state = state if agrees else "different"
    result = _result(state, full_state, agrees)
    if not agrees:
        result["cause"] = found.get("cause") or found.get("mismatch") or "another witness"
    return result


# Sampling ---------------------------------------------------------------------------


def candidates(oracle: Oracle, star: list, library_type: str, layout: str) -> list:
    """Every answered request of a star as ``(stratum, state, request, record, mode)``.

    ``star`` pairs each request as asked with its record.
    """
    found = []
    for request, record in star:
        if record["state"] not in STATES or len(record["request"]) != 1:
            continue
        ((name, _),) = record["request"].items()
        field = oracle.fields[name]
        kind = move_class(field, "fixed")
        found.append(((library_type, layout, kind), record["state"], request, record, "fixed"))
        released = record["released"]
        if released and released["state"] == "accepted":
            stratum = (library_type, layout, "released")
            found.append((stratum, "accepted", request, record, "released"))
    return found


def allocate(pools: dict, per_stratum: int, per_type: int) -> dict:
    """How many checks each stratum of one library type is given.

    Every stratum is given up to ``per_stratum``. What the type still lacks of
    ``per_type`` is then spread, one check at a time and in turn, over the strata that
    hold more candidates. A stratum the files cannot fill hands its share to the others.
    """
    quota = {stratum: min(len(pool), per_stratum) for stratum, pool in pools.items()}
    missing = per_type - sum(quota.values())
    while missing > 0:
        spare = [stratum for stratum in sorted(pools) if len(pools[stratum]) > quota[stratum]]
        if not spare:
            break
        for stratum in spare:
            if missing <= 0:
                break
            quota[stratum] += 1
            missing -= 1
    return quota


def _draw(pool: list, quota: int, generator: random.Random) -> list:
    """``quota`` candidates of one stratum, balanced over the states it holds."""
    buckets = {state: [item for item in pool if item[0] == state] for state in STATES}
    for bucket in buckets.values():
        generator.shuffle(bucket)
    picked = []
    while len(picked) < quota and any(buckets.values()):
        for state in STATES:
            if buckets[state] and len(picked) < quota:
                picked.append(buckets[state].pop())
    return picked


def gate(report: dict, per_stratum: int, per_type: int) -> dict:
    """Whether the measurement is complete, and every shortfall with its reason.

    A stratum meets its target with ``per_stratum`` decisive checks, a library type with
    ``per_type``. A stratum short of its target is ``exhausted`` when every candidate the
    type's kernels hold is checked and every kernel of the type is starred, so the corpus
    holds no more. The gate is complete when every type and every stratum meets its
    target or is exhausted; any disagreement makes it fail.
    """
    shortfalls, complete = [], True
    for key, entry in sorted(report["strata"].items()):
        checked = entry.get("agree", 0) + entry.get("disagree", 0)
        if checked >= per_stratum:
            continue
        library_type = key.split("|")[0]
        totals = report["types"][library_type]
        exhausted = totals["all_starred"] and entry["pool"] <= checked + entry.get(
            "indeterminate", 0
        )
        complete &= exhausted
        shortfalls.append(
            {
                "stratum": key,
                "checked": checked,
                "target": per_stratum,
                "pool": entry["pool"],
                "reason": "exhausted" if exhausted else "sampling stopped before the target",
            }
        )
    for library_type, totals in sorted(report["types"].items()):
        if totals["checked"] >= per_type:
            continue
        exhausted = (
            totals["all_starred"] and totals["pool"] <= totals["checked"] + totals["indeterminate"]
        )
        complete &= exhausted
        shortfalls.append(
            {
                "type": library_type,
                "checked": totals["checked"],
                "target": per_type,
                "pool": totals["pool"],
                "reason": "exhausted" if exhausted else "sampling stopped before the target",
            }
        )
    if not report["types"]:  # nothing was measured
        complete = False
        shortfalls.append(
            {
                "type": "no library type",
                "checked": 0,
                "target": per_type,
                "pool": 0,
                "reason": "no logic file could be loaded",
            }
        )
    disagreements = len(report["disagreements"])
    return {
        "per_stratum": per_stratum,
        "per_type": per_type,
        "complete": complete,
        "passed": complete and not disagreements,
        "disagreements": disagreements,
        "indeterminate": sum(totals["indeterminate"] for totals in report["types"].values()),
        "shortfalls": shortfalls,
    }


def sweep(
    files: list,
    *,
    per_stratum: int = PER_STRATUM,
    per_type: int = PER_TYPE,
    seed: int = 0,
    kernels: int | None = None,
    budget: float | None = None,
    progress=None,
) -> dict:
    """Run the parity check over logic files, grouped by the library type each file declares.

    Kernels are taken in a seeded random order. They are starred until every stratum
    holds enough candidates, every kernel was starred, ``kernels`` kernels were starred
    or half of ``budget`` (seconds per library type) is spent. ``allocate`` then gives
    each stratum its checks, drawn balanced over states, and each is reloaded in full.
    The report says per stratum and per type what was checked, what the pool held and
    whether the gate is complete; ``quarantine`` lists the strata with a disagreement.
    """
    for name, value in (("per_stratum", per_stratum), ("per_type", per_type)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, not {value!r}")
    if kernels is not None and (type(kernels) is not int or kernels <= 0):
        raise ValueError(f"kernels must be a positive integer, not {kernels!r}")
    if budget is not None and not (isinstance(budget, (int, float)) and 0 < budget < float("inf")):
        raise ValueError(f"budget must be a positive number of seconds, not {budget!r}")
    if not files:
        raise ValueError("parity needs at least one logic file")
    generator = random.Random(seed)
    by_type = defaultdict(list)
    skipped = {}
    for path in files:
        # A file the local toolchain cannot load is not evidence either way.
        try:
            act = activation(path)
        except (ValueError, OSError) as error:
            skipped[Path(path).name] = str(error)
            continue
        by_type[act.document["witnesses"][0]["source"]["library_type"]].append(act)
    report = {
        "strata": {},
        "types": {},
        "disagreements": [],
        "indeterminate": [],
        "seed": seed,
        "skipped": skipped,
        "stars": [],
    }
    for library_type, activations in sorted(by_type.items()):
        started = time.monotonic()
        pool = defaultdict(list)
        slots, layouts = [], set()
        paths = [act.path for act in activations]
        for act in activations:
            path = act.path
            section = act.document["witnesses"][0]
            layouts.add(section["source"]["layout"])
            states = slot_states(section)
            slots += [
                (path, slot, act) for slot in range(section["slots"]) if states[slot] == "accepted"
            ]
        generator.shuffle(slots)
        strata = [(library_type, layout, kind) for layout in sorted(layouts) for kind in CLASSES]
        # Enough candidates to balance each stratum over its states, with room to spare.
        wanted = max(per_stratum, -(-per_type // len(strata))) * 2

        def filled(stratum) -> bool:
            states = ("accepted",) if stratum[2] == "released" else STATES
            found = Counter(item[0] for item in pool[stratum])
            return all(found[state] >= wanted // len(states) for state in states)

        starred = 0
        oracles = {}
        for path, slot, act in slots:
            if kernels is not None and starred >= kernels:
                break
            if budget is not None and time.monotonic() - started > budget / 2:
                break
            if all(filled(stratum) for stratum in strata):
                break
            layout = act.document["witnesses"][0]["source"]["layout"]
            try:
                oracle = Oracle(act, slot)
            except ValueError:
                starred += 1
                continue
            begun = time.monotonic()
            star = [({key: value}, oracle.ask({key: value})) for key, value in probes(oracle)]
            starred += 1
            released = sum(
                1
                for _, record in star
                if record["released"] and record["released"]["state"] == "accepted"
            )
            report["stars"].append(
                {
                    "library_type": library_type,
                    "file": Path(path).name,
                    "slot": slot,
                    "requests": len(star),
                    "released": released,
                    "seconds": round(time.monotonic() - begun, 2),
                }
            )
            oracles[(str(path), slot)] = oracle
            for stratum, state, request, record, mode in candidates(
                oracle, star, library_type, layout
            ):
                pool[stratum].append((state, str(path), slot, request, record, mode))
            if progress:
                progress(f"{library_type}: starred {starred} of {len(slots)} kernels")
        quota = allocate(pool, per_stratum, per_type)
        chosen = []
        for stratum in sorted(pool):
            chosen += [(stratum, *item) for item in _draw(pool[stratum], quota[stratum], generator)]
        generator.shuffle(chosen)
        fulls: dict = {}
        tally = defaultdict(Counter)
        done = 0
        for stratum, state, path, slot, request, record, mode in chosen:
            if budget is not None and time.monotonic() - started > budget:
                break
            oracle = oracles[(path, slot)]
            full = fulls.get(path)
            if full is None:
                full = fulls[path] = FullFile(oracle)
            try:
                result = check(full, oracle, request, record, mode)
            except (Exception, SystemExit) as error:  # a failed check decides nothing
                result = _result(
                    state, "indeterminate", None, cause=f"{type(error).__name__}: {error}"
                )
            key = "|".join(stratum)
            entry = {
                "stratum": key,
                "file": Path(path).name,
                "slot": slot,
                "request": record["request"],
                "mode": mode,
                **result,
            }
            if result["agrees"] is None:
                tally[key]["indeterminate"] += 1
                report["indeterminate"].append(entry)
            else:
                # Count per state the checks that decided. A refusal counts once it is compared.
                tally[key][state] += 1
                tally[key]["agree" if result["agrees"] else "disagree"] += 1
                if not result["agrees"]:
                    report["disagreements"].append(entry)
            done += 1
            if progress and done % 250 == 0:
                progress(f"{library_type}: {done} of {len(chosen)} reloads")
        for stratum in strata:
            key = "|".join(stratum)
            entry = dict(tally.get(key, {}))
            entry["pool"] = len(pool.get(stratum, []))
            entry["quota"] = quota.get(stratum, 0)
            report["strata"][key] = entry
        counts = [report["strata"]["|".join(stratum)] for stratum in strata]
        report["types"][library_type] = {
            "files": [path.name for path in paths],
            "kernels": starred,
            "accepted_kernels": len(slots),
            "all_starred": starred >= len(slots),
            "checked": sum(entry.get("agree", 0) + entry.get("disagree", 0) for entry in counts),
            "indeterminate": sum(entry.get("indeterminate", 0) for entry in counts),
            "refused": sum(entry.get("refused", 0) for entry in counts),
            "disagree": sum(entry.get("disagree", 0) for entry in counts),
            "pool": sum(entry["pool"] for entry in counts),
            "seconds": round(time.monotonic() - started, 1),
        }
    report["quarantine"] = sorted({item["stratum"] for item in report["disagreements"]})
    report["gate"] = gate(report, per_stratum, per_type)
    return report


__all__ = [
    "PER_STRATUM",
    "PER_TYPE",
    "FullFile",
    "allocate",
    "candidates",
    "check",
    "gate",
    "outcome",
    "sweep",
]
