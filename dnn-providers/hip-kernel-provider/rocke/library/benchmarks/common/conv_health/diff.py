# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Named findings between two health reports of the same instances.

Two reports (:mod:`.collect`) are compared instance by instance; each
difference becomes a named finding, most important first: ``new spill``,
``scratch grew``, ``occupancy down`` and the other regressions, then the
changes (``LDS bytes up``, ``registers down``, ``MFMA count changed``, ...),
then context (``code changed``; ``IR changed, code identical``). Every
quantity compared is a static property of the code object -- register
counts, bytes, instruction counts -- never a timing.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

from .collect import COMPILER_CANNOT_BUILD, FAILED, OK

REGRESSION = "regression"
CHANGE = "change"
CONTEXT = "context"

#: Every finding, in reporting order, with its class.
FINDINGS: tuple[tuple[str, str], ...] = (
    ("build failed", REGRESSION),
    ("compiler cannot build", REGRESSION),
    ("new spill", REGRESSION),
    ("spills grew", REGRESSION),
    ("scratch grew", REGRESSION),
    ("occupancy down", REGRESSION),
    ("instance removed", CHANGE),
    ("instance added", CHANGE),
    ("build fixed", CHANGE),
    ("spills shrank", CHANGE),
    ("scratch shrank", CHANGE),
    ("occupancy up", CHANGE),
    ("LDS bytes up", CHANGE),
    ("LDS bytes down", CHANGE),
    ("registers up", CHANGE),
    ("registers down", CHANGE),
    ("MFMA count changed", CHANGE),
    ("LDS round-trips changed", CHANGE),
    ("barriers/waits changed", CHANGE),
    ("code changed", CONTEXT),
    ("IR changed, code identical", CONTEXT),
    ("IR changed", CONTEXT),
)
_ORDER = {name: i for i, (name, _) in enumerate(FINDINGS)}
_CLASS = dict(FINDINGS)
#: What ``--fail-on regression`` (the default) means.
REGRESSIONS = tuple(name for name, cls in FINDINGS if cls == REGRESSION)

_LDS_TRAFFIC = (
    "ds_read",
    "ds_write",
    "buffer_load_lds",
    "global_load_lds",
    "tensor_load_to_lds",
    "tensor_store_from_lds",
)
_SYNC = ("s_barrier", "s_waitcnt")
_REGISTERS = ("vgpr", "agpr", "sgpr")


@dataclass(frozen=True)
class Finding:
    """One named difference of one instance."""

    id: str
    finding: str
    detail: str = ""

    @property
    def severity(self) -> str:
        return _CLASS[self.finding]


def _arrow(name: str, a, b) -> str:
    return f"{name} {a} -> {b}"


def _changed(base: Mapping, head: Mapping, keys: Iterable[str]) -> list[str]:
    return [
        _arrow(k, base.get(k, 0), head.get(k, 0))
        for k in keys
        if base.get(k, 0) != head.get(k, 0)
    ]


def _matrix_total(rec: Mapping) -> int:
    return sum(rec["code"]["matrix_ops"].values())


def compare_instance(
    inst_id: str, base: Mapping | None, head: Mapping | None
) -> list[Finding]:
    """The findings of one instance (``None``: absent from that report)."""
    if base is None:
        return [Finding(inst_id, "instance added")]
    if head is None:
        return [Finding(inst_id, "instance removed")]
    out: list[Finding] = []
    bs, hs = base["status"], head["status"]
    if bs != hs:
        if hs == FAILED:
            out.append(Finding(inst_id, "build failed", head.get("error", "")))
        elif hs == COMPILER_CANNOT_BUILD:
            out.append(Finding(inst_id, "compiler cannot build", head.get("error", "")))
        elif hs == OK:
            out.append(Finding(inst_id, "build fixed", f"was {bs}"))
    ir_changed = base.get("ir_sha256") != head.get("ir_sha256")
    if bs != OK or hs != OK or "resources" not in base or "resources" not in head:
        if ir_changed and bs == hs:
            out.append(Finding(inst_id, "IR changed"))
        return out

    br, hr = base["resources"], head["resources"]
    spill_detail = ", ".join(_changed(br, hr, ("vgpr_spill", "sgpr_spill")))
    # A kind of spill that was not there before (VGPRs to scratch, SGPRs
    # to VGPR lanes) is new even when the other kind was.
    appeared = any(
        not (br.get(k) or 0) and (hr.get(k) or 0) for k in ("vgpr_spill", "sgpr_spill")
    )
    if appeared:
        out.append(Finding(inst_id, "new spill", spill_detail))
    else:
        # Each kind on its own: a VGPR spill traded for an SGPR one of the
        # same count is not "no change". Any kind up is a growth.
        deltas = [
            (hr.get(k) or 0) - (br.get(k) or 0) for k in ("vgpr_spill", "sgpr_spill")
        ]
        if any(d > 0 for d in deltas):
            out.append(Finding(inst_id, "spills grew", spill_detail))
        elif any(d < 0 for d in deltas):
            out.append(Finding(inst_id, "spills shrank", spill_detail))
    scb, sch = br.get("scratch_bytes") or 0, hr.get("scratch_bytes") or 0
    if sch != scb:
        name = "scratch grew" if sch > scb else "scratch shrank"
        out.append(Finding(inst_id, name, _arrow("scratch bytes", scb, sch)))

    bo, ho = base["occupancy"], head["occupancy"]
    ob, oh = _occupancy_key(bo), _occupancy_key(ho)
    if ob != oh:
        detail = (
            f"waves/SIMD {bo.get('waves_per_simd')} -> {ho.get('waves_per_simd')}, "
            f"waves/CU {bo.get('waves_per_cu')} -> {ho.get('waves_per_cu')}, "
            f"limiter {bo.get('limited_by')} -> {ho.get('limited_by')}"
        )
        out.append(
            Finding(inst_id, "occupancy down" if oh < ob else "occupancy up", detail)
        )

    lb, lh = br.get("lds_bytes") or 0, hr.get("lds_bytes") or 0
    if lb != lh:
        out.append(
            Finding(
                inst_id,
                "LDS bytes up" if lh > lb else "LDS bytes down",
                _arrow("LDS bytes", lb, lh),
            )
        )
    ups = [k for k in _REGISTERS if (hr.get(k) or 0) > (br.get(k) or 0)]
    downs = [k for k in _REGISTERS if (hr.get(k) or 0) < (br.get(k) or 0)]
    if ups:
        out.append(Finding(inst_id, "registers up", ", ".join(_changed(br, hr, ups))))
    if downs:
        out.append(
            Finding(inst_id, "registers down", ", ".join(_changed(br, hr, downs)))
        )

    bm, hm = base["code"]["matrix_ops"], head["code"]["matrix_ops"]
    if bm != hm:
        shapes = sorted(set(bm) | set(hm))
        detail = ", ".join(_changed(bm, hm, shapes))
        out.append(
            Finding(
                inst_id,
                "MFMA count changed",
                f"total {_matrix_total(base)} -> {_matrix_total(head)}: {detail}",
            )
        )
    bi, hi = base["isa"], head["isa"]
    lds = _changed(bi, hi, _LDS_TRAFFIC)
    if lds:
        out.append(Finding(inst_id, "LDS round-trips changed", ", ".join(lds)))
    sync = _changed(bi, hi, _SYNC)
    if sync:
        out.append(Finding(inst_id, "barriers/waits changed", ", ".join(sync)))

    code_changed = base["code"].get("code_sha256") != head["code"].get("code_sha256")
    if code_changed:
        out.append(
            Finding(
                inst_id,
                "code changed",
                _arrow(
                    "instructions",
                    base["code"].get("instructions"),
                    head["code"].get("instructions"),
                )
                + ", "
                + _arrow(
                    "code bytes",
                    base["code"].get("code_bytes"),
                    head["code"].get("code_bytes"),
                ),
            )
        )
    elif ir_changed:
        out.append(Finding(inst_id, "IR changed, code identical"))
    return out


def _occupancy_key(occ: Mapping) -> tuple:
    """Order of occupancy: waves per CU where the model has it, then per SIMD."""
    return (occ.get("waves_per_cu") or 0, occ.get("waves_per_simd") or 0)


def compare(base: Mapping, head: Mapping) -> list[Finding]:
    """Every finding between two reports, most important first, then by id."""
    bi, hi = base["instances"], head["instances"]
    found: list[Finding] = []
    for inst_id in sorted(set(bi) | set(hi)):
        found.extend(compare_instance(inst_id, bi.get(inst_id), hi.get(inst_id)))
    found.sort(key=lambda f: (_ORDER[f.finding], f.id))
    return found


def fail_set(spec: str) -> frozenset[str]:
    """The finding names ``--fail-on`` names: ``regression`` (default),
    ``change`` (regressions and changes), ``any``, ``none``, or a comma list
    of finding names."""
    spec = spec.strip()
    if spec == "none":
        return frozenset()
    if spec == "any":
        return frozenset(_ORDER)
    if spec == REGRESSION:
        return frozenset(REGRESSIONS)
    if spec == CHANGE:
        return frozenset(n for n, c in FINDINGS if c in (REGRESSION, CHANGE))
    names = frozenset(s.strip() for s in spec.split(",") if s.strip())
    unknown = sorted(names - set(_ORDER))
    if unknown:
        raise ValueError(f"unknown finding {unknown[0]!r}; known: {', '.join(_ORDER)}")
    return names


def _compiler_line(report: Mapping) -> str:
    c = report.get("compiler")
    if not c:
        return "IR only (no compile)"
    commit = (c.get("llvm_commit") or "unknown")[:12]
    return f"LLVM {c.get('llvm_version')} ({commit})"


def _summary(findings: Sequence[Finding]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for f in findings:
        counts[f.finding] = counts.get(f.finding, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: _ORDER[kv[0]]))


def to_json(base: Mapping, head: Mapping, findings: Sequence[Finding]) -> str:
    doc = {
        "base": {"compiler": base.get("compiler"), "instances": len(base["instances"])},
        "head": {"compiler": head.get("compiler"), "instances": len(head["instances"])},
        "summary": _summary(findings),
        "findings": [{**asdict(f), "severity": f.severity} for f in findings],
    }
    return json.dumps(doc, indent=1, sort_keys=True) + "\n"


def to_markdown(
    base: Mapping, head: Mapping, findings: Sequence[Finding], *, title: str = ""
) -> str:
    """Markdown for a pull-request description: counts, directions and static
    quantities, nothing timed."""
    bc, hc = _compiler_line(base), _compiler_line(head)
    compiler = bc if bc == hc else f"base {bc}, head {hc}"
    heading = f"### Kernel health{': ' + title if title else ''} ({compiler})"
    lines = [heading, ""]
    lines.append(f"- base: {len(base['instances'])} instances, {_compiler_line(base)}")
    lines.append(f"- head: {len(head['instances'])} instances, {_compiler_line(head)}")
    if (
        base.get("compiler")
        and head.get("compiler")
        and base["compiler"] != head["compiler"]
    ):
        lines.append(
            "- **the two reports come from different compilers**: differences may be the compiler's"
        )
    lines.append("")
    if not findings:
        lines.append("No differences.")
        return "\n".join(lines) + "\n"
    lines += ["| Finding | Class | Instances |", "|---|---|---|"]
    for name, n in _summary(findings).items():
        lines.append(f"| {name} | {_CLASS[name]} | {n} |")
    lines.append("")
    by_id: dict[str, list[Finding]] = {}
    for f in findings:
        by_id.setdefault(f.id, []).append(f)
    order = sorted(by_id, key=lambda i: (min(_ORDER[f.finding] for f in by_id[i]), i))
    lines += ["<details><summary>Per instance</summary>", ""]
    for inst_id in order:
        parts = [
            f.finding + (f" ({f.detail})" if f.detail else "") for f in by_id[inst_id]
        ]
        lines.append(f"- `{inst_id}`: " + "; ".join(parts))
    lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def failing(findings: Sequence[Finding], names: frozenset[str]) -> list[Finding]:
    return [f for f in findings if f.finding in names]
