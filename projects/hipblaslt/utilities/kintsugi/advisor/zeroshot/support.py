# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The support table of a zero-shot job, what it built for each data type and transpose.

There is one row per data type of TensileLite's typed-GEMM table, written
``input->output/compute`` (in ``f8xb8`` A is f8 and B is b8; ``xf32`` is TF32 math), and one
cell per transpose pair (transA transB, NN NT TN TT, and NC CN TC CT CC of a complex type). A
cell is one of ``STATES``, which say whether the job has a library for it and, if not, whether
it could have one. A data type with MX cases (a block scale mode or a swizzled storage order on
A or B) also has one MX cell per transpose that counts the libraries of those cases.

``driver.build_all`` stores the table in the job record as ``support_matrix``; ``lines`` is
its text, which the record carries as ``text``. The table holds no path and no time, so two
builds of one request have the same one. ``matrix`` also gives the table of a record that
holds none, from the record alone and under any names ``names.current`` reads. Such a record
lists the data types of its request and the unsupported ones, so the supported data types
that a narrower request left out are missing from that table.

Usage: ``python -m kintsugi.advisor.zeroshot.support JOB [--json]`` prints the table of a job
directory, of its ``zero-shot-job.json`` or of a saved ``kintsugi_job`` answer.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from . import names

KEY = "support_matrix"  # of the table in a job record
LAYOUTS = ("NN", "NT", "TN", "TT", "NC", "CN", "TC", "CT", "CC")
PLAIN_LAYOUTS = LAYOUTS[:4]
# What a cell says, in the order a reader asks (is there a library, could there be one).
STATES = {
    "passed": "a library was built, TensileLite's loader accepts it, and its selection check "
    "passed",
    "built": "a library was built and TensileLite's loader accepts it; no passed selection "
    "check is recorded for it",
    "failed": "requested and supported, but the job has no built library for it",
    "not_requested": "supported on the architecture; the request left it out",
    "not_supported": "the hipBLASLt API cannot request it, or TensileLite or the architecture "
    "has no kernel for it",
    "not_buildable": "a TensileLite kernel assembles, but Kintsugi cannot build a library from it",
    "undetermined": "no kernel assembled and nothing explains why",
    "check_error": "the support check itself failed",
}
# Printed below the states when a cell names the check.
SELECTION_CHECK = (
    "selection check: on sizes that were not used to choose a library's kernels, the kernel "
    "hipBLASLt would select from it stays within the throughput-loss limits of the best "
    "kernel generated (an Origami model forecast, not a measurement)"
)
BUILT = ("passed", "built")  # the states of a cell with a library
# The states whose cell carries the reason of its problem-type status, which is what a rule or
# the generator says. A check error's reason is a tool's text, which can name a path of the
# host, so the table leaves it to the problem-type rows.
REASONED = ("not_supported", "not_buildable", "undetermined")
# The state of a (data type, transpose) without a library, by its problem-type status.
UNBUILT = {"excluded": "not_supported", "gap": "not_buildable", "error": "check_error"}
# The lists of an MX gate whose cases are neither supported nor not supported, and their state.
MX_UNBUILT = {"gaps": "not_buildable", "inconclusive": "undetermined", "errors": "check_error"}
_PLAIN_MX = "none+none column/column"  # the tail of an MX case id that is the base problem
WIDTH = 100  # columns of a wrapped line of the text


def _library_state(row, rejected):
    """``passed``, ``built`` or ``failed`` of a library row of the job. With ``rejected`` the
    job's coverage check found a problem with the file, so it does not count the library."""
    if row.get("outcome") != "built" or not row.get("logic_file") or rejected:
        return "failed"
    return "passed" if row.get("selection_check_passed") is True else "built"


def _library_cell(row, rejected=False):
    state = _library_state(row, rejected)
    if state not in BUILT:
        return {"state": state}
    return {"state": state, "kernels": row.get("kernels") or 0}


def counted(number, noun, plural=None):
    """A count with its noun in the number that fits (``1 kernel``, ``2 kernels``)."""
    return f"{number} {noun if number == 1 else plural or noun + 's'}"


def library_line(row):
    """What a build says when a library ends, from its row of the job record.

    That is its data type and transA/transB (for an MX library, its case), whether it was
    built, and for a built one the kernel count and what its selection check found. The two
    numbers of that check are read under their row keys (``unseen_worst_loss``,
    ``sizes_above_limit``) or the alternative keys ``heldout_worst_regret`` and
    ``residual_holes``."""
    name = row.get("mx") or f"{row.get('type')} {row.get('layout')}"
    state = _library_state(row, False)
    if state == "failed":
        return f"{name}: failed: {_failure(row)[:300]}"
    loss = row.get("unseen_worst_loss", row.get("heldout_worst_regret"))
    above = row.get("sizes_above_limit", row.get("residual_holes"))
    found = [
        f"worst throughput loss on unseen sizes {loss:.1%}" if _number(loss) else None,
        f"{counted(above, 'size')} above the limit" if _number(above) else None,
    ]
    passed = row.get("selection_check_passed")
    check = {True: "passed", False: "not passed"}.get(passed, "not recorded")
    detail = ", ".join(filter(None, found))
    return (
        f"{name}: built, {counted(row.get('kernels') or 0, 'kernel')}; selection check {check}"
        + (f" ({detail})" if detail else "")
    )


def _failure(row):
    """Why a library row has no built library, in one line. That is its error, else what
    TensileLite's loader said of the file, else an outcome that says more than "failed"."""
    if row.get("error"):
        return str(row["error"]).splitlines()[0]
    if row.get("loader_check") in ("refused", "rejected"):
        return f"TensileLite's loader {row['loader_check']} the logic file"
    outcome = row.get("outcome")
    if outcome in ("built", "failed", None):  # what "failed" already says
        return "no library file"
    return str(outcome).replace("_", " ")


def _number(value):
    return type(value) in (int, float) and value == value  # not NaN


def _probed_state(status, requested):
    """The state of a (data type, transpose) without a library, from its problem-type status
    (``served`` or ``supported``); a status without a state of its own is undetermined."""
    if status in ("supported", "served"):
        return "failed" if requested else "not_requested"
    return UNBUILT.get(status, "undetermined")


def _problems(entries, name):
    """The ``name`` of each entry of a check's uncovered list that states a problem."""
    return {
        tuple(entry[key] for key in name)
        for entry in entries or ()
        if isinstance(entry, dict) and entry.get("problem") and all(key in entry for key in name)
    }


def _strings(value):
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _mx_parts(case):
    """``(data type, transpose, tail)`` of an MX case id, or None for anything else."""
    parts = case.split(" ", 2) if isinstance(case, str) else ()
    return tuple(parts) if len(parts) == 3 else None


def _mx_cells(job, gate, in_scope):
    """``{data type: {transpose: cell}}`` of the job's MX cases.

    A cell holds ``cases``, how many TensileLite supports, and of those how many have a
    library (``built``, of which ``passed`` the selection check, with ``kernels`` in all),
    ``failed`` or were ``not_requested``. Apart from them it holds how many the support check
    left ``not_buildable``, ``undetermined`` or with a ``check_error``."""
    mx = gate.get("mx") if isinstance(gate.get("mx"), dict) else {}
    required = mx.get("required")
    required = set(required) if isinstance(required, list) else None
    # Without the check's own list, take the cases of the scope's types the scope does not exclude.
    scope = job.get("scope") if isinstance(job.get("scope"), dict) else {}
    stated = scope.get("mx_cases") if isinstance(scope.get("mx_cases"), dict) else {}
    excluded = {*_strings(stated.get("excluded")), *_strings(mx.get("excluded_by_scope"))}
    rejected = {name for (name,) in _problems(mx.get("uncovered"), ("case",))}
    cells = {}

    def cell(label, layout):
        return cells.setdefault(label, {}).setdefault(
            layout,
            {
                "cases": 0,
                "passed": 0,
                "built": 0,
                "failed": 0,
                "not_requested": 0,
                **dict.fromkeys(MX_UNBUILT.values(), 0),
                "kernels": 0,
            },
        )

    seen = set()
    for row in job.get("mx_libraries") or ():
        parts = _mx_parts(row.get("mx"))
        if parts is None or row["mx"] in seen:
            continue
        seen.add(row["mx"])
        found = cell(parts[0], parts[1])
        state = _library_state(row, row["mx"] in rejected)
        found["cases"] += 1
        if state in BUILT:
            found["built"] += 1
            found["passed"] += state == "passed"
            found["kernels"] += row.get("kernels") or 0
        else:
            found["failed"] += 1
    for case in mx.get("served") or ():
        parts = _mx_parts(case)
        if parts is None or parts[2] == _PLAIN_MX or case in seen:
            continue
        seen.add(case)
        found = cell(parts[0], parts[1])
        found["cases"] += 1
        if required is not None:
            wanted = case in required
        else:
            wanted = in_scope(parts[0]) and case not in excluded
        found["failed" if wanted else "not_requested"] += 1
    for name, state in MX_UNBUILT.items():
        for entry in mx.get(name) or ():
            parts = _mx_parts(entry.get("case") if isinstance(entry, dict) else None)
            if parts is not None and parts[2] != _PLAIN_MX:
                cell(parts[0], parts[1])[state] += 1
    return cells


def matrix(job, probed=None):
    """The support table of a zero-shot job record.

    ``probed`` is every problem-type row of the architecture (``coverage.matrix``), which a
    build has. Omitted, it is the rows the record holds (``served_types``, which are those of
    its request, and ``not_served``).

    ``rows`` holds every data type of ``probed``, those with a supported transpose first, each
    in TensileLite's table order, then one row per problem-type variant the job built a library
    of (``data type+Key=value``, where only the transposes with a library of its own have a
    cell). A row whose transposes are all not supported carries the ``reason`` once; in any
    other row a cell that is not supported, not buildable or undetermined carries its own
    (``REASONED``). ``libraries`` counts the job's libraries, MX ones included. ``text`` is
    ``lines`` of the table.
    """
    job = names.current("job", job)  # read under the current names
    scope = job.get("scope") if isinstance(job.get("scope"), dict) else {}
    wanted = None if scope.get("all_types") or not scope.get("types") else set(scope["types"])

    def in_scope(label):
        return wanted is None or label in wanted

    gate = job.get("coverage") if isinstance(job.get("coverage"), dict) else {}
    rejected = _problems(gate.get("uncovered"), ("type", "layout"))
    forms = gate.get("forms") if isinstance(gate.get("forms"), dict) else {}
    rejected |= _problems(forms.get("uncovered"), ("type", "layout"))
    libraries = {}
    for row in job.get("libraries") or ():
        libraries.setdefault((row.get("type"), row.get("layout")), row)
    mx_cells = _mx_cells(job, gate, in_scope)
    if probed is None:
        probed = [*(job.get("served_types") or ()), *(job.get("not_served") or ())]
    rows = []
    for found in sorted(probed, key=lambda row: not _supported(row)):  # stable, so in table order
        label, verdicts = found.get("type"), found.get("layouts") or {}
        cells = {}
        for layout in sorted(verdicts, key=_column):
            verdict = verdicts[layout] if isinstance(verdicts[layout], dict) else {}
            library = libraries.pop((label, layout), None)
            if library is not None:
                cells[layout] = _library_cell(library, (label, layout) in rejected)
                continue
            state = _probed_state(verdict.get("status"), in_scope(label))
            cells[layout] = {"state": state}
            if state in REASONED and verdict.get("reason"):
                cells[layout]["reason"] = verdict["reason"]
        row = {"data_type": label, "cells": cells}
        if cells and all(cell["state"] == "not_supported" for cell in cells.values()):
            # One reason for the row, its own, which is that of its first such transpose.
            row["reason"] = found.get("reason") or next(iter(cells.values())).get("reason", "")
            for cell in cells.values():
                cell.pop("reason", None)
        if label in mx_cells:
            row["mx"] = mx_cells.pop(label)
        rows.append(row)
    variants = {}
    for (label, layout), library in libraries.items():  # the variants, of no probed data type
        cells = variants.setdefault(label, {})
        cells[layout] = _library_cell(library, (label, layout) in rejected)
    rows += [
        {
            "data_type": label,
            "cells": dict(sorted(cells.items(), key=lambda item: _column(item[0]))),
        }
        for label, cells in variants.items()
    ]
    rows += [{"data_type": label, "cells": {}, "mx": cells} for label, cells in mx_cells.items()]
    used = {layout for row in rows for layout in row["cells"]}
    mx_used = {layout for row in rows for layout in row.get("mx") or ()}
    table = {
        "arch": job.get("arch"),
        "columns": sorted(used, key=_column),
        "mx_columns": sorted(mx_used, key=_column),
        "states": dict(STATES),
        "rows": rows,
        "libraries": _counts(rows),
    }
    table["text"] = lines(table)
    return table


def _supported(row):
    """Whether a problem-type row has a supported transpose."""
    verdicts = row.get("layouts") or {}
    return any(
        isinstance(verdict, dict) and verdict.get("status") in ("supported", "served")
        for verdict in verdicts.values()
    )


def _column(layout):
    return LAYOUTS.index(layout) if layout in LAYOUTS else len(LAYOUTS)


def _counts(rows):
    """How many libraries the rows hold, as ``requested``, ``built`` (those that passed their
    selection check included), ``passed`` and ``failed``, and the kernels of the built ones."""
    counts = {"requested": 0, "built": 0, "passed": 0, "failed": 0, "kernels": 0}
    for row in rows:
        for cell in row["cells"].values():
            if cell["state"] in BUILT:
                counts["built"] += 1
                counts["passed"] += cell["state"] == "passed"
                counts["kernels"] += cell["kernels"]
            elif cell["state"] == "failed":
                counts["failed"] += 1
        for cell in (row.get("mx") or {}).values():
            for name in ("built", "passed", "failed", "kernels"):
                counts[name] += cell[name]
    counts["requested"] = counts["built"] + counts["failed"]
    return counts


def of(job):
    """The table a job record carries, or ``matrix`` of a record without one."""
    found = job.get(KEY)
    return found if isinstance(found, dict) and isinstance(found.get("rows"), list) else matrix(job)


# --- text --------------------------------------------------------------------------------------


def _cell_text(cell):
    if cell is None:
        return "-"
    words = cell["state"].replace("_", " ")
    return f"{words} {cell['kernels']}" if "kernels" in cell else words


def _mx_words(cell):
    """The states an MX cell's text names. That is ``passed`` when every library built for its
    cases passed its selection check, else ``built`` when one was built, else what its cases
    without a library are, and then the kinds of cases the support check left open."""
    if cell["built"]:
        words = ["passed" if cell["passed"] == cell["built"] else "built"]
    else:
        words = [name for name in ("failed", "not_requested") if cell[name]]
    return words + [name for name in MX_UNBUILT.values() if cell[name]]


def _mx_text(cell):
    """The text of an MX cell. ``built 5/7 (350)`` means 5 of the 7 cases TensileLite supports
    have a library, of 350 kernels in all. Without a library it says how many cases failed and
    how many were not requested. The cases the support check left open follow, each kind with
    its count."""
    if cell is None:
        return "-"
    parts = []
    for name in _mx_words(cell):
        if name in BUILT:
            parts.append(f"{name} {cell['built']}/{cell['cases']} ({cell['kernels']})")
        else:
            parts.append(f"{cell[name]} {name.replace('_', ' ')}")
    return ", ".join(parts)


def _grid(first, columns, rows):
    """Left-aligned columns, two spaces apart, as a header line and then one line per row."""
    table = [[first, *columns], *([label, *texts] for label, texts in rows)]
    widths = [max(len(line[index]) for line in table) for index in range(len(columns) + 1)]
    return [
        "  ".join(text.ljust(width) for text, width in zip(line, widths)).rstrip() for line in table
    ]


def _wrapped(text):
    return textwrap.wrap(text, WIDTH, subsequent_indent="  ", break_on_hyphens=False)


def lines(table):
    """The table as text lines. They are a count line, the grid of every data type with a
    transpose that is not unsupported, the conjugate transposes of the complex ones, the MX
    cells, the data types without a supported transpose as one list, and what each word used
    means."""
    arch, counts, rows = table.get("arch") or "job", table["libraries"], table["rows"]
    out = [
        f"{arch}: {counts['built']} of {counts['requested']} libraries built "
        f"({counts['passed']} passed the selection check), {counts['failed']} failed; "
        f"{counted(counts['kernels'], 'kernel')}"
    ]
    unsupported = [row["data_type"] for row in rows if "reason" in row and "mx" not in row]
    shown = [row for row in rows if row["cells"] and row["data_type"] not in unsupported]
    plain = [layout for layout in table["columns"] if layout in PLAIN_LAYOUTS]
    other = [layout for layout in table["columns"] if layout not in PLAIN_LAYOUTS]

    def grid(columns, chosen):
        return _grid(
            "data type",
            columns,
            [(r["data_type"], [_cell_text(r["cells"].get(c)) for c in columns]) for r in chosen],
        )

    if shown and plain:
        out.append(
            "Libraries by data type (input->output/compute) and transA transB, with kernel counts:"
        )
        out += grid(plain, shown)
    conjugate = [row for row in shown if any(layout in row["cells"] for layout in other)]
    if conjugate:
        out.append("Complex data types, conjugate transposes (C: transposed and conjugated):")
        out += grid(other, conjugate)
    scaled = [row for row in rows if row.get("mx")]
    if scaled:
        columns = table["mx_columns"]
        out += _wrapped(
            "MX libraries (a block scale mode or a swizzled storage order on A or B): libraries "
            "built / cases TensileLite supports, with their kernel count (-: no such case):"
        )
        out += _grid(
            "data type",
            [f"MX {layout}" for layout in columns],
            [(row["data_type"], [_mx_text(row["mx"].get(c)) for c in columns]) for row in scaled],
        )
    if unsupported:
        out += _wrapped(
            f"Not supported on {arch} in any transpose ({len(unsupported)} data types): "
            + ", ".join(unsupported)
        )
    used = {cell["state"] for row in shown for cell in row["cells"].values()}
    for cell in (cell for row in scaled for cell in row["mx"].values()):
        used |= set(_mx_words(cell))
    if unsupported:
        used.add("not_supported")
    for state, meaning in table["states"].items():
        if state in used:
            out += _wrapped(f"{state.replace('_', ' ')}: {meaning}")
    if used & set(BUILT):
        out += _wrapped(SELECTION_CHECK)
    if any(row["cells"].get(layout) is None for row in shown for layout in plain):
        out.append("-: a problem-type variant without a library of its own for this transpose")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m kintsugi.advisor.zeroshot.support",
        description="Print the support table of a zero-shot job: what it built for each data "
        "type and transpose.",
    )
    parser.add_argument(
        "job",
        type=Path,
        help="a job directory, its zero-shot-job.json, or a saved kintsugi_job answer",
    )
    parser.add_argument("--json", action="store_true", help="print the table as JSON")
    args = parser.parse_args(argv)
    path = args.job / "zero-shot-job.json" if args.job.is_dir() else args.job
    try:
        job = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(job, dict) and isinstance(job.get("result"), dict):
            job = job["result"]  # a kintsugi_job answer, as the client saves it
        if not isinstance(job, dict) or job.get("source") != "zero-shot":
            raise ValueError("not a zero-shot job record")
        table = of(job)  # the build's own table if the record has it, as it has every data type
        text = table["text"]
        if not isinstance(text, list) or not all(isinstance(line, str) for line in text):
            raise ValueError(f"{KEY} holds no text lines")
    except (OSError, ValueError, AttributeError, TypeError, KeyError) as error:
        print(f"support: {path}: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps(table, indent=1) if args.json else "\n".join(text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
