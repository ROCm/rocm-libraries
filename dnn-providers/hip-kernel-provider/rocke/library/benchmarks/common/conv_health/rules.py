# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The L1 rules every shipped conv instance is held to, and their budgets file.

A health record (:mod:`.collect`) passes when the instance builds and
compiles and its code object

* keeps its LDS within the arch's capacity;
* spills no VGPR or SGPR and uses no scratch, unless the budgets file allows
  that instance this much on the loaded compiler;
* fits at least one workgroup on a compute unit (the occupancy floor:
  ``waves_per_cu >= waves_per_workgroup`` under the multi-limiter model, at
  least one wave per SIMD under the VGPR-file model the multi-limiter one has
  no data for). The catalogs are tuned down to one wave per SIMD on purpose
  (wide accumulator tiles, large LDS stages), so a higher global floor would
  fail shipped kernels; a drop *between* revisions is what ``diff`` names.

The budgets file (``library/tests/conv_instance_health_budgets.json``) holds
the budgets of the compiler CI pins (the CI-matched environment of
``tools/setup_dev_env.py``), keyed by compiler (``llvm<major>-<12 hex of the commit>``, see
:func:`.collect.compiler_key`), since register allocation differs between
builds of one LLVM major; a ``llvm<major>`` entry (``bless --any-build``)
holds for every build of that major that has no entry of its own. Per compiler it records the measured spill and scratch
allowances, and the instances that compiler cannot build (IR lowered for a
newer LLVM than its own). An unknown compiler gets the strict rule. The file
is written by ``conv_health bless`` only, which prints every entry it adds or
drops and refuses to add one without a reason. Each reason is written once
per compiler and referred to by index, one instance per line.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .collect import COMPILER_CANNOT_BUILD, FAILED, OK, compiler_key

BUDGETS_SCHEMA = "rocke.conv_instance_health_budgets/v2"
#: The committed budgets file, beside the L1 test.
BUDGETS_PATH = (
    Path(__file__).resolve().parents[3] / "tests" / "conv_instance_health_budgets.json"
)
BLESS_COMMAND = "python -m benchmarks.common.conv_health bless --reason '<why>'"
#: Where the compiler the budgets are recorded for comes from (BUILDING.md,
#: "CI-matched environment").
CI_COMPILER_COMMAND = "python tools/setup_dev_env.py"
_ALLOWED = ("vgpr_spill", "sgpr_spill", "scratch_bytes")


@dataclass(frozen=True)
class CompilerBudgets:
    """What one compiler is allowed: per-instance allowances and the
    instances it cannot build."""

    key: str | None
    known: bool
    allowances: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    cannot_build: Mapping[str, str] = field(default_factory=dict)


def load_budgets(path: Path = BUDGETS_PATH) -> dict:
    """The budgets file, each entry's reason resolved to its text."""
    if not Path(path).is_file():
        return {"schema": BUDGETS_SCHEMA, "compilers": {}}
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != BUDGETS_SCHEMA:
        raise ValueError(
            f"{path}: schema {doc.get('schema')!r}, expected {BUDGETS_SCHEMA!r}"
        )
    for entry in doc.get("compilers", {}).values():
        reasons = entry.pop("reasons", [])
        for allowance in entry.get("allowances", {}).values():
            allowance["reason"] = reasons[allowance["reason"]]
        entry["cannot_build"] = {
            i: reasons[r] for i, r in entry.get("cannot_build", {}).items()
        }
    return doc


def major_key(compiler: Mapping | None) -> str | None:
    """``llvm<major>``: the key of budgets that hold for every build of one
    LLVM major (``bless --any-build``); None for an unknown compiler."""
    if not compiler or compiler.get("llvm_major") is None:
        return None
    return f"llvm{compiler['llvm_major']}"


def budgets_for(doc: Mapping, compiler: Mapping | None) -> CompilerBudgets:
    """The budgets of ``compiler``: those of its exact build, else those of
    every build of its LLVM major, else none (the strict rule)."""
    compilers = doc.get("compilers", {})
    key = compiler_key(compiler)
    entry = None
    for k in (key, major_key(compiler)):
        if k is not None and k in compilers:
            key, entry = k, compilers[k]
            break
    if entry is None:
        return CompilerBudgets(key, known=False)
    return CompilerBudgets(
        key,
        known=True,
        allowances=entry.get("allowances", {}),
        cannot_build=entry.get("cannot_build", {}),
    )


def lds_capacity(arch: str) -> int:
    from rocke.core.arch.target import ArchTarget

    return ArchTarget.from_gfx(arch).lds_capacity_bytes


def occupancy_violation(occ: Mapping) -> str | None:
    """Why ``occ`` (a record's ``occupancy``) is under the floor, or None."""
    if occ.get("model") == "multi-limiter":
        per_wg = occ.get("waves_per_workgroup")
        if not per_wg:
            # Defaulting to one wave would turn "a workgroup fits per CU"
            # into "a wave fits per CU" for a kernel nobody sized.
            return (
                "workgroup size unknown (the instance label matches no registered "
                "spec, or the code object has no wavefront size), so the "
                "one-workgroup-per-CU floor cannot be checked"
            )
        if (occ.get("waves_per_cu") or 0) < per_wg:
            return (
                f"occupancy {occ.get('waves_per_cu')} waves/CU is less than one "
                f"workgroup of {per_wg} waves (limiter {occ.get('limited_by')})"
            )
        return None
    if (occ.get("waves_per_simd") or 0) < 1:
        return f"occupancy {occ.get('waves_per_simd')} waves/SIMD, under 1 (VGPR file)"
    return None


@dataclass(frozen=True)
class Verdict:
    """The outcome of the rules for one record: ``violations`` fail it;
    ``known_cannot_build`` is the recorded reason when the loaded compiler
    is known not to build it (a skip, not a pass or a failure)."""

    violations: tuple[str, ...] = ()
    known_cannot_build: str | None = None


def check(inst_id: str, record: Mapping, budgets: CompilerBudgets) -> Verdict:
    """Hold ``record`` to the rules under ``budgets``."""
    status = record["status"]
    if status == FAILED:
        return Verdict(
            (f"does not build: {record.get('stage')}: {record.get('error')}",)
        )
    if status == COMPILER_CANNOT_BUILD:
        known = budgets.cannot_build.get(inst_id)
        if known is not None:
            return Verdict(known_cannot_build=known)
        why = (
            f"the loaded compiler cannot build it (lowered for {record.get('llvm_flavor')}): "
            f"{record.get('error')}"
        )
        return Verdict((why,))
    assert status == OK, status
    res = record["resources"]
    allow = budgets.allowances.get(inst_id, {})
    out = []
    cap = lds_capacity(record["arch"])
    if (res.get("lds_bytes") or 0) > cap:
        out.append(
            f"LDS {res['lds_bytes']} B over the {record['arch']} capacity of {cap} B"
        )
    for name in _ALLOWED:
        value = res.get(name) or 0
        limit = allow.get(name, 0)
        if value > limit:
            what = (
                "scratch bytes"
                if name == "scratch_bytes"
                else name.replace("_", " ") + "s"
            )
            out.append(f"{value} {what}, over its allowance of {limit}")
    occ = occupancy_violation(record["occupancy"])
    if occ:
        out.append(occ)
    return Verdict(tuple(out))


def explain(verdict: Verdict, budgets: CompilerBudgets) -> str:
    text = "; ".join(verdict.violations)
    if not budgets.known:
        text += (
            f". No budgets are recorded for this compiler ({budgets.key}), so the "
            "strict rule applies. The budgets are recorded for the compiler CI "
            f"pins: run under the CI-matched environment (`{CI_COMPILER_COMMAND}` "
            'from rocke/, BUILDING.md "CI-matched environment"). To keep '
            f"budgets for another compiler on purpose, record them with `{BLESS_COMMAND}`"
        )
    return text


# ---------------------------------------------------------------------------
# bless
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlessChange:
    inst_id: str
    kind: str  # "add", "raise", "lower", "drop", "cannot-build", "can-build"
    before: Mapping[str, Any] | str | None
    after: Mapping[str, Any] | str | None

    @property
    def needs_reason(self) -> bool:
        return self.kind in ("add", "raise")

    def describe(self) -> str:
        return f"{self.kind:13s} {self.inst_id}: {self.before or '-'} -> {self.after or '-'}"


def bless_key(report: Mapping, *, any_build: bool = False) -> str:
    """The key ``report``'s budgets are filed under."""
    if report.get("mode") != "full" or not report.get("compiler"):
        raise ValueError("bless needs a full report (compiled), not an IR-only one")
    key = (major_key if any_build else compiler_key)(report["compiler"])
    if key is None:
        raise ValueError("bless needs a report of a known compiler")
    return key


def bless_changes(
    report: Mapping, doc: Mapping, *, any_build: bool = False
) -> tuple[str, list[BlessChange], list[str]]:
    """What blessing ``report`` changes in the budgets ``doc``: the compiler
    key, the changes, and the instances that cannot be blessed (failures)."""
    key = bless_key(report, any_build=any_build)
    entry = doc.get("compilers", {}).get(key, {})
    old_allow = entry.get("allowances", {})
    old_cannot = entry.get("cannot_build", {})
    changes: list[BlessChange] = []
    refused: list[str] = []
    for inst_id, rec in sorted(report["instances"].items()):
        status = rec["status"]
        if status == FAILED:
            refused.append(inst_id)
            continue
        was_cannot = inst_id in old_cannot
        if status == COMPILER_CANNOT_BUILD:
            if not was_cannot:
                why = (
                    f"its IR is lowered for {rec.get('llvm_flavor')}, newer than "
                    f"LLVM {report['compiler'].get('llvm_major')}, and COMGR fails on it"
                )
                changes.append(BlessChange(inst_id, "cannot-build", None, why))
            continue
        if was_cannot:
            changes.append(BlessChange(inst_id, "can-build", "cannot build", None))
        res = rec["resources"]
        measured = {n: res.get(n) or 0 for n in _ALLOWED if res.get(n)}
        old = {n: v for n, v in old_allow.get(inst_id, {}).items() if n in _ALLOWED}
        if measured == old:
            continue
        if not measured:
            changes.append(BlessChange(inst_id, "drop", old, None))
        elif not old:
            changes.append(BlessChange(inst_id, "add", None, measured))
        elif any(measured.get(n, 0) > old.get(n, 0) for n in _ALLOWED):
            changes.append(BlessChange(inst_id, "raise", old, measured))
        else:
            changes.append(BlessChange(inst_id, "lower", old, measured))
    return key, changes, refused


def apply_bless(
    report: Mapping,
    doc: Mapping,
    changes: list[BlessChange],
    reason: str | None,
    *,
    any_build: bool = False,
) -> dict:
    """``doc`` with ``changes`` applied (a new document). ``reason`` is
    written beside every entry added or raised."""
    key = bless_key(report, any_build=any_build)
    out = json.loads(json.dumps(doc))
    out["schema"] = BUDGETS_SCHEMA
    compilers = out.setdefault("compilers", {})
    entry = compilers.setdefault(key, {})
    c = report["compiler"]
    entry["compiler"] = (
        f"every LLVM {c.get('llvm_major')} build (measured on commit {c.get('llvm_commit')})"
        if any_build
        else f"LLVM {c.get('llvm_version')} commit {c.get('llvm_commit')}"
    )
    allow = entry.setdefault("allowances", {})
    cannot = entry.setdefault("cannot_build", {})
    for ch in changes:
        if ch.kind == "cannot-build":
            cannot[ch.inst_id] = ch.after
        elif ch.kind == "can-build":
            cannot.pop(ch.inst_id, None)
        elif ch.kind == "drop":
            allow.pop(ch.inst_id, None)
        elif ch.kind == "lower":
            allow[ch.inst_id] = {
                **dict(ch.after),
                "reason": allow[ch.inst_id].get("reason", reason),
            }
        else:
            allow[ch.inst_id] = {**dict(ch.after), "reason": reason}
    entry["allowances"] = dict(sorted(allow.items()))
    entry["cannot_build"] = dict(sorted(cannot.items()))
    out["compilers"] = dict(sorted(compilers.items()))
    return out


def _leaf(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def _block(items: list[str], indent: str) -> str:
    if not items:
        return "{}"
    return "{\n" + ",\n".join(indent + " " + i for i in items) + "\n" + indent + "}"


def format_budgets(doc: Mapping) -> str:
    """The budgets file's text: each reason written once per compiler and
    referred to by its index, one instance per line, everything sorted."""
    compilers = []
    for key, entry in sorted(doc.get("compilers", {}).items()):
        allow = entry.get("allowances", {})
        cannot = entry.get("cannot_build", {})
        reasons = sorted(
            {a["reason"] for a in allow.values()} | set(cannot.values()), key=str
        )
        index = {r: i for i, r in enumerate(reasons)}
        allow_lines = [
            f"{_leaf(i)}: "
            + _leaf(
                {
                    **{k: v for k, v in a.items() if k != "reason"},
                    "reason": index[a["reason"]],
                }
            )
            for i, a in sorted(allow.items())
        ]
        cannot_lines = [f"{_leaf(i)}: {index[r]}" for i, r in sorted(cannot.items())]
        fields = [
            f'"compiler": {_leaf(entry.get("compiler", ""))}',
            '"reasons": ['
            + ("\n" if reasons else "")
            + ",\n".join("    " + _leaf(r) for r in reasons)
            + ("\n   ]" if reasons else "]"),
            '"allowances": ' + _block(allow_lines, "   "),
            '"cannot_build": ' + _block(cannot_lines, "   "),
        ]
        compilers.append(f"{_leaf(key)}: " + _block(fields, "  "))
    return (
        "{\n"
        f' "schema": {_leaf(BUDGETS_SCHEMA)},\n'
        f' "compilers": {_block(compilers, " ")}\n'
        "}\n"
    )


def write_budgets(doc: Mapping, path: Path = BUDGETS_PATH) -> None:
    Path(path).write_text(format_budgets(doc), encoding="utf-8")
