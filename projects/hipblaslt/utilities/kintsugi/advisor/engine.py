# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Rank kernels, write a logic file for sizes, or build a covering library."""

import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import corpus, library, models, select
from .spec import ALL_TYPE_INPUTS, REFERENCE_WORDS, TYPE_NAMES

SCHEMA = "kintsugi.advisor/1"
# Why a size has no kernel after derivation, and why a type is built again with the roofline.
NOT_ADMITTED = "no candidate kernel admits this size by its predicates"
SCORED_NONE = "scored no kernel among this data type's candidate kernels"


class NeedsInput(ValueError):
    """The request cannot be acted on until the person answers these questions."""

    def __init__(self, questions, request=None):
        super().__init__("; ".join(questions))
        self.questions = list(questions)
        self.request = request


class Failed(RuntimeError):
    """A stage failed for a reason the agent can report. ``reason`` is a stable code."""

    def __init__(self, reason, message, result=None):
        super().__init__(message)
        self.reason = reason
        self.result = result


@dataclass
class Context:
    """Where a request lands in the logic corpus, and the kernels it may choose from."""

    request: object
    root: Path
    arch: str
    spec: object
    matches: list
    family: list
    kernels: list
    notes: list
    header: dict
    types: object
    device: object

    def describe(self):
        primary = self.family[0].entry
        return {
            "arch": self.arch,
            "problem_type": {key: value for key, value in asdict(self.spec).items()},
            "problem_type_names": {
                role: TYPE_NAMES.get(getattr(self.spec, role), getattr(self.spec, role))
                for role in ("a", "b", "d", "compute")
            },
            "primary_logic": primary.describe(self.root),
            # The candidate kernels are the checked kernels of the problem type's logic files.
            "candidate_logic_files": [
                item.entry.describe(self.root)["logic_file"] for item in self.family
            ],
            "candidate_kernels": len(self.kernels),
            "candidate_stream_k_kernels": sum(1 for kernel in self.kernels if kernel.stream_k),
            "candidate_notes": self.notes,
            "unrequested_features": list(self.family[0].extras),
            "hardware": {
                key: getattr(self.device, key)
                for key in ("name", "compute_units", "clock_ghz", "hbm_gbps", "source")
            },
        }


def context(request, logic_root=None, *, hardware_override=None):
    """Resolve the request against the corpus.

    Raises NeedsInput when a question is open or no logic file has the problem type, and
    Failed (``no_checked_kernels``) when every matching family holds only unchecked kernels.
    """
    questions = [
        question
        for question in request.questions
        if not question.startswith(("Which mode", "Which problem sizes"))
    ]
    if questions:
        raise NeedsInput(questions, request)
    root = corpus.logic_root(logic_root)
    arch = request.arch
    spec = request.spec.resolved(arch)
    matches = corpus.match(spec, arch, root, compute_units=request.compute_units)
    if not matches:
        archs = sorted({entry.arch for entry in corpus.scan(root)})
        raise NeedsInput(
            [f"No logic file targets {arch}. Architectures with logic: {', '.join(archs)}."],
            request,
        )
    families = corpus.problem_families(matches)
    if not families:
        nearest = [item.describe(root) for item in matches[:5]]
        error = NeedsInput(
            [
                "No shipped logic file of "
                f"{arch} has this problem type. The nearest differ in: "
                + "; ".join(
                    f"{item['logic_file']} ({', '.join(item['differences'])})" for item in nearest
                )
                + ". Change the request to one of them, or tune the new problem type with "
                "TensileLite first."
            ],
            request,
        )
        error.nearest = nearest
        raise error
    # The best family whose files hold generator-checked kernels; handwritten ones stay out.
    skipped = []
    for family in families:
        kernels, notes = corpus.pool([item.entry for item in family])
        if kernels:
            break
        skipped.append(
            f"{family[0].entry.describe(root)['logic_file']}: only handwritten or unchecked "
            "kernels"
        )
    else:
        raise Failed(
            "no_checked_kernels",
            "Every shipped logic family of this problem type holds only handwritten or "
            "unchecked kernels, which the advisor cannot check: " + "; ".join(skipped[:5]),
        )
    notes = skipped + notes
    primary = family[0].entry
    header = corpus.header(primary)
    types = models.Types.of(primary.problem_type)
    # A request and a logic file (CUCount) state the count HIP reports. Without one the device
    # is the nominal row, whose count is in Origami's unit.
    units = request.compute_units or primary.compute_units
    device = models.hardware(arch, units, hardware_override)
    return Context(
        request, root, arch, spec, matches, family, kernels, notes, header, types, device
    )


def _stated_units(ctx):
    """The CU count HIP reports that the request or its logic file states, or None."""
    return ctx.request.compute_units or ctx.family[0].entry.compute_units


def _reported_units(ctx):
    """The CU count HIP reports for the context's device.

    None where nothing states it and Origami's ratio cannot convert the nominal count.
    """
    return _stated_units(ctx) or models.reported_units(ctx.arch, ctx.device.compute_units)


def _backend(ctx, backend):
    """The analytical backend. ``auto`` and ``gpu`` take Origami where it models the device, else
    the roofline."""
    name = None if backend == "gpu" else backend
    stated = _stated_units(ctx)
    nominal = None if stated else ctx.device.compute_units
    return models.resolve(name, ctx.arch, stated, nominal=nominal)


def model_matrix(ctx, problems, backend, deadline, progress):
    """The ``select.Matrix`` of the context's kernels on the sizes, under the analytical backend.

    A backend other than the roofline scores a shortlist of kernels per size, and scoring stops
    at ``deadline``.
    """
    name = _backend(ctx, backend)
    progress(f"Modeling {len(ctx.kernels)} kernels on {len(problems)} sizes with {name}")
    return select.evaluate(
        ctx.kernels,
        problems,
        ctx.header["ProblemType"],
        ctx.types,
        ctx.device,
        name,
        header=ctx.header,
        deadline=deadline,
        compute_units=_reported_units(ctx),
    )


_matrix = model_matrix  # deprecated alias


def _deadline(request, default=None):
    budget = request.time_budget_s if request.time_budget_s is not None else default
    return (time.monotonic() + budget) if budget else None


def _kernel(ctx, index):
    return ctx.kernels[index].describe(ctx.root)


def rank(request, *, logic_root=None, top=5, hardware_override=None, progress=print):
    """Top kernels per size under an analytical backend. Writes no logic file."""
    if not request.problems:
        raise NeedsInput(["Which problem sizes (M, N, K and batch)?"], request)
    ctx = context(request, logic_root, hardware_override=hardware_override)
    matrix = model_matrix(ctx, request.problems, request.backend, _deadline(request), progress)
    ranked = select.per_problem(matrix, top)
    for item in ranked:
        for candidate in item["candidates"]:
            candidate.update(_kernel(ctx, candidate.pop("kernel_index")))
    return {
        "schema": SCHEMA,
        "kind": "rank",
        "context": ctx.describe(),
        "backend": matrix.backend,
        "prefilter": matrix.prefilter,
        "evidence": "analytical",
        "ranking": ranked,
        "unscored": matrix.reasons,
        "assumptions": request.assumptions,
    }


def validated(ctx, compose, target, progress, rounds=3):
    """Compose, load the file with the generator in a scratch directory, and publish it.

    ``compose(refused, refused_cells)`` returns the chosen kernel rows and the compose options;
    refused kernels, and (kernel, column) pairs whose size the derived predicates reject, are
    excluded on the next round. The ``sizes`` option, ``(problem, chosen slots)`` pairs, asks the
    loader to check every size against the derived solutions (``library.validate``). The file
    is published at ``target`` only once the loader accepts it, or with status ``unchecked``
    when the loader is not installed, and never over another file.
    Returns ``(chosen, uids), verdict``.
    """
    refused, refused_cells = set(), set()
    scratch = Path(tempfile.mkdtemp(prefix="kintsugi-stage-"))
    try:
        for _ in range(rounds):
            chosen, options = compose(refused, refused_cells)
            if not chosen:
                return ([], []), {
                    "status": "not written",
                    "reason": "no_kernel_left" if refused or refused_cells else "no_selection",
                    "detail": (
                        "no kernel left after the loader's refusals"
                        if refused or refused_cells
                        else options.get("empty_reason", "the selection chose no kernel")
                    ),
                    "refused_kernels": [_kernel(ctx, row)["kernel"] for row in sorted(refused)],
                }
            comment = options.pop("comment")
            options.pop("empty_reason", None)
            columns = options.pop("columns", None)
            sizes = options.pop("sizes", None)
            logic, uids = library.compose(
                ctx.header, [ctx.kernels[row] for row in chosen], **options
            )
            data = library.render(logic, comment).encode("utf-8")
            staged = scratch / target.name
            staged.write_bytes(data)
            progress(f"Loading {target.name} with TensileLite to check every solution")
            pairs = [(problem, slot) for problem, slot, _ in options.get("rows", ())]
            verdict = (
                library.validate(staged, pairs, sizes) if sizes else library.validate(staged, pairs)
            )
            verdict["refused_kernels"] = [_kernel(ctx, row)["kernel"] for row in sorted(refused)]
            if verdict["status"] in ("accepted", "unchecked"):
                verdict["sha256"] = library.publish(target, data)
                return (chosen, uids), verdict
            if verdict.get("invalid_slots"):
                refused |= {chosen[slot] for slot in verdict["invalid_slots"]}
                progress(
                    f"TensileLite refused {len(verdict['invalid_slots'])} kernels; choosing again"
                )
            elif verdict.get("invalid_rows") and columns is not None:
                refused_cells |= {
                    (chosen[item["slot"]], columns[item["row"]]) for item in verdict["invalid_rows"]
                }
                progress(
                    f"{len(verdict['invalid_rows'])} rows break their kernel's size predicates; "
                    "choosing again"
                )
            elif verdict.get("invalid_cells"):
                refused_cells |= {
                    (chosen[slot], column) for slot, column in verdict["invalid_cells"]
                }
                progress(
                    f"{len(verdict['invalid_cells'])} sizes the selection counted on are rejected "
                    "by their kernel's derived predicates; choosing again"
                )
            else:
                break
        verdict["reason"] = "loader_refused"
        return (chosen, uids), verdict
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


_validated = validated


def outcome(verdict, *, complete=True):
    """``built``, ``written_not_loaded``, ``partial`` or ``failed``, from the loader's verdict
    on the written logic file.

    It is ``built`` if TensileLite's loader accepts the file and ``written_not_loaded`` if no
    loader could be imported to check it. Either becomes ``partial`` if the caller says the
    file is short of what was asked (``complete`` false). ``built`` says nothing of a compiled
    hipBLASLt library, since no kernel is assembled or run here."""
    if verdict["status"] == "accepted":
        return "built" if complete else "partial"
    if verdict["status"] == "unchecked":
        return "written_not_loaded" if complete else "partial"
    return "failed"


def _empty_reason(matrix, coverage=None):
    if not matrix.latency:
        reasons = ", ".join(f"{reason} ({count})" for reason, count in matrix.reasons.items())
        return f"no kernel could be modeled on these sizes: {reasons or 'no scores'}"
    if coverage is not None and coverage.stopped:
        return f"the selection stopped ({coverage.stopped}) before choosing a kernel"
    return "the selection chose no kernel"


def analytical(request, out_dir, *, logic_root=None, hardware_override=None, progress=print):
    """Mode ``analytical`` picks the best kernel per size on the CPU and writes an Equality file."""
    if not request.problems:
        raise NeedsInput(["Which problem sizes (M, N, K and batch)?"], request)
    ctx = context(request, logic_root, hardware_override=hardware_override)
    deadline = _deadline(request)
    matrix = model_matrix(ctx, request.problems, request.backend, deadline, progress)
    out_dir = Path(out_dir)
    name = library.file_name(
        ctx.family[0].entry.path.name, ctx.arch, ctx.header.get("ScheduleName")
    )
    target = out_dir / name
    picks = {}

    def compose(refused, refused_cells):
        rows, chosen, slot_of, columns = [], [], {}, []
        picks.clear()
        for column, size in enumerate(request.problems):
            ranked = sorted(
                (value, row)
                for row, value in matrix.column(column)
                if row not in refused and (row, column) not in refused_cells
            )
            if not ranked:
                continue
            value, row = ranked[0]
            if row not in slot_of:
                slot_of[row] = len(chosen)
                chosen.append(row)
            efficiency = matrix.efficiency(row, column, "roofline") or 0.0
            picks[column] = (row, value, efficiency)
            rows.append((size, slot_of[row], 100 * efficiency))
            columns.append(column)
        comment = library.GENERATED.format(
            how=f"analytical, {matrix.backend['name']}",
            evidence="a model's forecast, not a measurement; the exact-row value is the predicted "
            "percent of each size's roofline",
        )
        return chosen, dict(
            library_type="Equality",
            rows=rows,
            comment=comment,
            taken_uids=kernel_uids(ctx),
            columns=columns,
            empty_reason=_empty_reason(matrix),
        )

    selection, verdict = validated(ctx, compose, target, progress)
    sizes = []
    for column, size in enumerate(request.problems):
        if column not in picks:
            sizes.append(
                {
                    "problem": size,
                    "kernel": None,
                    "reason": "no candidate kernel serves this size",
                }
            )
            continue
        row, value, efficiency = picks[column]
        sizes.append(
            {
                "problem": size,
                "predicted_us": round(value, 3),
                "roofline_efficiency": round(efficiency, 4),
                "ideal_us": round(matrix.ideal[column], 3),
                **_kernel(ctx, row),
            }
        )
    chosen, uids = selection
    written = verdict["status"] in ("accepted", "unchecked")
    complete = len(picks) == len(request.problems)
    result = {
        "schema": SCHEMA,
        "kind": "analytical",
        "outcome": outcome(verdict, complete=complete),
        "context": ctx.describe(),
        "backend": matrix.backend,
        "prefilter": matrix.prefilter,
        "evidence": "analytical",
        "sizes": sizes,
        "logic_file": str(target) if written else None,
        "loader_check": verdict,
        "kernels": (
            [dict(_kernel(ctx, row), new_solution_uid=uid) for row, uid in zip(chosen, uids)]
            if written
            else []
        ),
        "assumptions": request.assumptions,
        "unscored": matrix.reasons,
    }
    if written:
        result["install"] = library.install_hint(
            ctx.root, ctx.family[0].entry, "Equality", name, target
        )
        result["next_steps"] = [
            "Rebuild the library with this file and time the sizes with hipblaslt-bench: the "
            "choice is a forecast.",
            "Explore compile-time edits of the chosen kernels once the file is in the logic tree "
            "of a checkout: python3 -m kintsugi structure --logic <path in the tree>",
        ]
    return result


def kernel_uids(ctx):
    """The SolutionUID of every kernel of the context, which new kernels must avoid."""
    return [kernel.solution.get("SolutionUID") for kernel in ctx.kernels]


_uids = kernel_uids  # deprecated alias


def build_library(
    request,
    out_dir,
    *,
    logic_root=None,
    efficiency_reference=None,
    hardware_override=None,
    progress=print,
):
    """Mode ``library`` writes a greedy covering set of kernels as an Origami logic file.

    The selection aims to keep every size the candidate kernels bring to the target, measured
    against ``efficiency_reference`` (by default the request's). The kernel limit and the time
    budget can stop it short. Without requested sizes it covers the sizes of
    ``select.fit_coverage``. The time budget (600 s by default) is split. Modeling runs until
    60% of it, choosing until 80%, and the rest is for writing and loading the file. A build
    the budget cut short is still written and checked, and says what stopped it.
    """
    started = time.monotonic()
    reference = efficiency_reference or request.efficiency_reference or "best_kernel"
    against = REFERENCE_WORDS[reference]  # as a sentence names it; KeyError if unknown
    budget = request.time_budget_s if request.time_budget_s is not None else 600.0
    deadline = started + budget
    model_deadline = started + budget * 0.6
    select_deadline = started + budget * 0.8
    ctx = context(request, logic_root, hardware_override=hardware_override)
    notes, outside = [], []
    if request.problems:
        problems, origin = list(request.problems), "requested sizes"
    else:
        tuned = [row for kernel in ctx.kernels for row in kernel.exact_rows]
        problems, notes = select.fit_coverage(
            len(ctx.kernels), budget, tuned, batch=request.batch or 1
        )
        problems, outside = _admitted_edges(ctx, problems, budget, request.batch or 1)
        origin = (
            f"log grid of M, N and K (batch {request.batch or 1}), a grid of small and irregular "
            "M, N and K, and the sizes the shipped logic was tuned for"
        )
    matrix = model_matrix(ctx, problems, request.backend, model_deadline, progress)
    progress(
        f"Choosing kernels for {len(problems)} sizes at {request.target_efficiency:.0%} of "
        f"{against}"
    )
    out_dir = Path(out_dir)
    source = ctx.family[0].entry
    name = library.file_name(source.path.name, ctx.arch, ctx.header.get("ScheduleName"))
    target = out_dir / name
    coverage_holder = {}
    if outside:
        notes = notes + [
            f"{len(outside)} small or irregular sizes left out: no candidate kernel admits "
            "them by its predicates, so another family of the logic tree must serve them"
        ]

    def compose(refused, refused_cells):
        matrix.drop(refused)
        matrix.drop_cells(refused_cells)
        result = select.cover(
            matrix,
            request.target_efficiency,
            efficiency_reference=reference,
            max_kernels=request.max_kernels,
            deadline=select_deadline,
        )
        coverage_holder["coverage"] = result
        comment = library.GENERATED.format(
            how=f"Origami library, {matrix.backend['name']}",
            evidence=f"a model's forecast over {len(problems)} sizes, not a measurement",
        )
        chosen = list(result.chosen)
        sizes = [
            (size, [slot for slot, row in enumerate(chosen) if (row, column) in matrix.latency])
            for column, size in enumerate(problems)
        ]
        return chosen, dict(
            library_type="Prediction",
            comment=comment,
            taken_uids=kernel_uids(ctx),
            empty_reason=_empty_reason(matrix, result),
            sizes=sizes,
        )

    selection, verdict = validated(ctx, compose, target, progress, rounds=5)
    coverage = coverage_holder["coverage"]
    report = coverage.report()
    report["after_derivation"] = _derived_coverage(ctx, problems, verdict.get("size_check"))
    chosen, uids = selection
    written = verdict["status"] in ("accepted", "unchecked")
    met = report["all_sizes_at_target"] and verdict["status"] == "accepted"
    complete = met and matrix.complete
    if coverage.stopped == "refinement gain below threshold":
        why = (
            f"{len(chosen)} kernels: {coverage.covering} bring every size the candidate "
            f"kernels reach to {request.target_efficiency:.0%} of {against} (greedy cover, not "
            f"a proven minimum); {len(chosen) - (coverage.covering or 0)} more each raised the "
            "mean efficiency by at least 0.2%"
        )
    else:
        why = (
            f"{len(chosen)} kernels, chosen greedily by the sizes each brings to "
            f"{request.target_efficiency:.0%} of {against}"
            + (f"; stopped by the {coverage.stopped}" if coverage.stopped else "")
        )
    result = {
        "schema": SCHEMA,
        "kind": "library",
        "outcome": outcome(verdict, complete=complete),
        "context": ctx.describe(),
        "backend": matrix.backend,
        "prefilter": matrix.prefilter,
        "evidence": "analytical",
        "coverage_sizes": {
            "count": len(problems),
            "origin": origin,
            "notes": notes,
            "small_or_irregular_outside_candidates": outside[:20],
            "small_or_irregular_outside_candidates_count": len(outside),
        },
        "coverage": report,
        "target_met": met,
        "how_many_kernels": why,
        "logic_file": str(target) if written else None,
        "loader_check": verdict,
        "kernels": (
            [
                dict(
                    _kernel(ctx, row),
                    new_solution_uid=uid,
                    sizes_won=sum(1 for _, pick, _, _ in coverage.selection() if pick == row),
                )
                for row, uid in zip(chosen, uids)
            ]
            if written
            else []
        ),
        "assumptions": request.assumptions,
        "unscored": matrix.reasons,
    }
    if written:
        result["install"] = library.install_hint(ctx.root, source, "Prediction", name, target)
        result["next_steps"] = [
            "Build the library with this file in the Origami directory and time a sample of the "
            "coverage sizes on a GPU: the coverage is a forecast.",
            "At run time Origami selects among these kernels with its own model; the coverage "
            "assumes it picks the kernel this backend predicts fastest.",
        ]
    elapsed = time.monotonic() - started
    result["budget"] = {
        "seconds": budget,
        "elapsed_s": round(elapsed, 2),
        "within_budget": elapsed <= budget,
        "model_complete": matrix.complete,
        "deadline_s": round(deadline - started, 2),
    }
    return result


def _admits(ctx, size):
    """Whether some candidate kernel admits ``size`` by its own predicates."""
    problem_type = ctx.header["ProblemType"]
    return any(
        models.not_applicable(
            kernel.solution,
            size,
            ctx.types,
            problem_type,
            stream_k=bool(getattr(kernel, "stream_k", None)),
        )
        is None
        for kernel in ctx.kernels
    )


def _admitted_edges(ctx, problems, budget, batch):
    """Split off the small and irregular coverage sizes no candidate kernel admits.

    The rest stay, so the selection must keep a kernel for every skinny or odd size the
    candidate kernels can serve. Returns ``(problems, outside)``.
    """
    edges = select.edge_problems(budget, batch)
    kept, outside = [], []
    for size in problems:
        key = (size["m"], size["n"], size["k"], size["batch"])
        if key in edges and not _admits(ctx, size):
            outside.append(size)
        else:
            kept.append(size)
    return kept, outside


def _derived_coverage(ctx, problems, check, examples=20):
    """The loader's size check in sizes, and why each unserved size has no kernel.

    A size is unserved after derivation when no derived solution of the file admits it. The
    reason says whether any candidate kernel admits it by its own predicates. If none does,
    the candidate kernels cannot serve it and another family of the logic tree must.
    """
    if not check:
        return {"checked": False, "detail": "the file was not loaded, so no size was checked"}
    unserved = []
    for column in check["unserved_sizes"]:
        size = problems[column]
        admitted = _admits(ctx, size)
        unserved.append(
            {
                "problem": size,
                "reason": (
                    "a candidate kernel admits this size by its predicates, but no solution derived "
                    "from the written file does"
                    if admitted
                    else NOT_ADMITTED
                ),
            }
        )
    return {
        "checked": True,
        "sizes": check["sizes"],
        "served": check["served"],
        "unserved": check["unserved"],
        "unserved_sizes": unserved[:examples],
        "unserved_by_candidates": sum(1 for item in unserved if item["reason"] == NOT_ADMITTED),
        "detail": "Each coverage size, including the small and irregular ones, checked against "
        "the size predicates of every solution TensileLite derived from the written file.",
    }


def _type_label(spec):
    """``fp16`` for one input type, ``fp8 x bf8`` for mixed inputs."""
    a, b = (TYPE_NAMES.get(char, char) for char in (spec.a, spec.b))
    return a if spec.a == spec.b else f"{a} x {b}"


def served_types(request, logic_root=None, *, hardware_override=None):
    """The input types of ``ALL_TYPE_INPUTS`` the architecture's logic serves, and the rest.

    Each type is resolved exactly as a one-type request would be (``context``), so a type is
    served when a library build for it alone would find checked candidate kernels. Returns
    ``(served, not_served)``, lists of ``(request, label)`` and of ``{type, reason}``.
    """
    served, not_served, seen = [], [], set()
    for a, b in ALL_TYPE_INPUTS:
        spec = replace(request.spec, a=a, b=b)
        key = (spec.resolved(request.arch).a, spec.resolved(request.arch).b)
        if key in seen:
            continue
        seen.add(key)
        one = replace(
            request,
            spec=spec,
            all_types=False,
            questions=[],
            assumptions=[
                note for note in request.assumptions if not note.startswith("data types:")
            ],
        )
        label = _type_label(spec.resolved(request.arch))
        try:
            context(one, logic_root, hardware_override=hardware_override)
        except (NeedsInput, Failed) as error:
            reason = getattr(error, "questions", None) or [str(error)]
            not_served.append({"type": label, "reason": reason[0].split(". The nearest")[0]})
            continue
        served.append((one, label))
    return served, not_served


def no_type_question(request, not_served):
    """The question for an all-types request no data type can serve, with each type's reason."""
    reasons = "; ".join(f"{item['type']}: {item['reason']}" for item in not_served[:6])
    return (
        f"No data type has checked candidate kernels on {request.arch} for this request"
        + (f" ({reasons})" if reasons else "")
        + ". Remove the fields that pin every type (for example the output or compute type), "
        "or name one input type."
    )


def _attempt(result):
    """The backend, time and diagnostics one build attempt leaves in a library-set row."""
    return {
        "backend": (result.get("backend") or {}).get("name"),
        "outcome": result.get("outcome"),
        "elapsed_s": (result.get("budget") or {}).get("elapsed_s"),
        "model_complete": (result.get("budget") or {}).get("model_complete"),
        "loader_check": (result.get("loader_check") or {}).get("reason")
        or (result.get("loader_check") or {}).get("status"),
        "detail": result.get("error") or (result.get("loader_check") or {}).get("detail"),
        "unscored": result.get("unscored"),
    }


def _build_one(
    one, directory, label, *, logic_root, efficiency_reference, hardware_override, progress
):
    """``build_library`` for one type; a stage error becomes a ``failed`` result."""
    started = time.monotonic()
    try:
        return build_library(
            one,
            directory,
            logic_root=logic_root,
            efficiency_reference=efficiency_reference,
            hardware_override=hardware_override,
            progress=lambda message: progress(f"{label}: {message}"),
        )
    except (NeedsInput, Failed, ValueError) as error:
        return {
            "schema": SCHEMA,
            "kind": "library",
            "outcome": "failed",
            "error": f"{type(error).__name__}: {error}",
            "budget": {"elapsed_s": round(time.monotonic() - started, 2)},
        }


def build_libraries(
    request,
    out_dir,
    *,
    logic_root=None,
    efficiency_reference=None,
    hardware_override=None,
    progress=print,
):
    """Mode ``library`` for every data type, with one ``build_library`` per served input type.

    Each type has its own subdirectory of ``out_dir`` and the same target and efficiency
    reference. Explicitly requested sizes are shared; generated coverage sizes are determined
    per data type.
    A stated time budget covers the whole job, discovery included. Each type gets an even
    share of what is left when it starts, so time a type leaves unused passes on. Without one,
    each type gets the one-type default. With backend ``auto``, a type whose kernels Origami scored
    completely without serving any size (for example FP32 and FP64 kernels that use no matrix
    instruction) is built again with the roofline in what is left of its share, and its row
    keeps both attempts. A type the budget cut short is not retried. The outcome is
    ``built`` when every type's is, ``failed`` when none wrote a file, else ``partial``.
    """
    started = time.monotonic()
    total = request.time_budget_s
    job_deadline = started + total if total is not None else None
    served, not_served = served_types(request, logic_root, hardware_override=hardware_override)
    if not served:
        raise NeedsInput([no_type_question(request, not_served)], request)
    progress(
        f"Building {len(served)} libraries, one per data type: "
        + ", ".join(label for _, label in served)
    )
    libraries, rows, shares = [], [], []
    for index, (one, label) in enumerate(served, 1):
        type_started = time.monotonic()
        if job_deadline is not None:
            share = max(job_deadline - type_started, 0.0) / (len(served) - index + 1)
        else:
            share = 600.0
        shares.append(round(share, 2))
        type_deadline = type_started + share
        directory = Path(out_dir) / re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        directory.mkdir(parents=True, exist_ok=True)
        progress(f"[{index}/{len(served)}] {label}")
        options = dict(
            logic_root=logic_root,
            efficiency_reference=efficiency_reference,
            hardware_override=hardware_override,
            progress=progress,
        )
        if share <= 0:
            result = {
                "schema": SCHEMA,
                "kind": "library",
                "outcome": "failed",
                "error": "time budget: the job's budget was spent before this type started",
                "budget": {"elapsed_s": 0.0},
            }
        else:
            result = _build_one(replace(one, time_budget_s=share), directory, label, **options)
        attempts = [_attempt(result)]
        fallback, skipped = None, None
        scored_none = (
            request.backend == "auto"
            and result.get("loader_check", {}).get("reason") == "no_selection"
            and (result.get("backend") or {}).get("name") not in (None, "roofline")
            and (result.get("coverage") or {}).get("sizes_served") == 0
        )
        if scored_none:
            remaining = type_deadline - time.monotonic()
            if not (result.get("budget") or {}).get("model_complete", False):
                skipped = (
                    f"{result['backend']['name']} served no size, but the time budget stopped "
                    "its scoring; not retried with the roofline"
                )
            elif remaining <= 0:
                skipped = (
                    f"{result['backend']['name']} {SCORED_NONE}, and the type's share of the "
                    "time budget is spent; not retried with the roofline"
                )
            else:
                fallback = f"{result['backend']['name']} {SCORED_NONE}: " + result[
                    "loader_check"
                ].get("detail", "")
                progress(f"{label}: {fallback}; building with the roofline instead")
                retry = Path(directory) / "roofline"
                retry.mkdir(exist_ok=True)
                result = _build_one(
                    replace(one, backend="roofline", time_budget_s=remaining),
                    retry,
                    label,
                    **options,
                )
                result["backend_fallback"] = fallback
                attempts.append(_attempt(result))
            if skipped:
                progress(f"{label}: {skipped}")
                result["backend_fallback_skipped"] = skipped
        result["attempts"] = attempts
        libraries.append(result)
        coverage = result.get("coverage") or {}
        derived = coverage.get("after_derivation") or {}
        context = result.get("context") or {}
        rows.append(
            {
                "type": label,
                "problem_type": context.get("problem_type"),
                "outcome": result["outcome"],
                "backend": (result.get("backend") or {}).get("name"),
                "backend_fallback": fallback,
                "backend_fallback_skipped": skipped,
                "kernels": len(result.get("kernels", [])),
                "candidate_kernels": context.get("candidate_kernels"),
                "candidate_logic_files": context.get("candidate_logic_files"),
                "efficiency_reference": coverage.get("efficiency_reference"),
                "reference": coverage.get("reference"),
                "target_efficiency": coverage.get("target_efficiency"),
                "sizes_at_target": coverage.get("sizes_at_target"),
                "coverage_sizes": coverage.get("sizes"),
                "sizes_unserved_after_derivation": derived.get("unserved"),
                "mean_roofline_efficiency": coverage.get("mean_roofline_efficiency"),
                "logic_file": result.get("logic_file"),
                "loader_check": (result.get("loader_check") or {}).get("status"),
                "detail": result.get("error") or result.get("how_many_kernels"),
                "elapsed_s": round(time.monotonic() - type_started, 2),
                "attempts": attempts,
            }
        )
    outcomes = {row["outcome"] for row in rows}
    if outcomes == {"built"}:
        overall = "built"
    elif all(row["logic_file"] is None for row in rows):
        overall = "failed"
    else:
        overall = "partial"
    elapsed = time.monotonic() - started
    result = {
        "schema": SCHEMA,
        "kind": "library-set",
        "outcome": overall,
        "arch": request.arch,
        "evidence": "analytical",
        "data_types": rows,
        "not_served": not_served,
        "libraries": libraries,
        "assumptions": request.assumptions,
        "efficiency_note": "Each row's efficiency is a forecast relative to its "
        "efficiency_reference: 'best_kernel' is the best kernel the backend scored for each "
        "size among that row's candidate kernels (with Origami, a roofline shortlist), so a row "
        "with one candidate kernel is at 100% of best_kernel at each size it has a score for. "
        "mean_roofline_efficiency is relative to the model's roofline. Neither is a measurement.",
        "budget": {
            "seconds": total,
            "per_type_s": shares,
            "elapsed_s": round(elapsed, 2),
            "within_budget": total is None or elapsed <= total,
        },
    }
    if overall == "failed":
        result["loader_check"] = {
            "reason": "failed",
            "detail": "no data type's library was written: "
            + "; ".join(f"{row['type']}: {row['outcome']}" for row in rows),
        }
    return result
