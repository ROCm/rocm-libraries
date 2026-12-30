# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GPU evaluation of a frozen zero-shot job, after the build. It makes a plan from a declared
methodology, and the record of the results a GPU run outside the MCP produced. Nothing here
runs a GPU, and nothing here tests a kernel's output, because a configuration TensileLite
accepts is taken as valid.

``plan`` builds no bench flag in. Every command comes from a methodology document
(``methodology``), whose steps and settings each name a ``source`` and a ``status``. Without
one, the plan uses the default Kintsugi ships; a caller can override single settings of it or
replace it, and the plan records the effective document, its source and what was overridden.
A step's template must bind what the step is about (for timing the case, the library and
every setting), so a plan cannot claim a measurement its commands do not select. The plan
holds a timing entry on both sides for every evaluation size of every covered (type, layout).
The two differ only in the library directory of their side. Every rendered command is checked
before the plan is published. The plan also holds a UID capture and the library-load proof,
which is a check of the frozen logic files and what each side's run must record of the
library it loads. A job whose build checks failed yields only a ``diagnostic`` plan, and only
when its verdict reasons are acknowledged verbatim. Acceptance criteria
(``kintsugi.acceptance-criteria/1``) can be attached to the plan, never afterwards.

The plan also times each frozen library under every run-time condition it admits and the
client can state (``conditions``), such as a nonzero beta, a bias, an activation, padded
leading dimensions or a general batch. The arguments of a condition come from the methodology's
``conditions`` entries. The request a rendered command makes the client issue is derived from
that command and must be the condition and nothing else; a base case must issue the library's
base request. A condition the methodology does not state that way makes the plan
``diagnostic`` with the reason. One whose parameters the shipped default keeps at the default
request of the bench it is written for is excluded instead when the library's base cases
issue that request, because they time it (a condition on a batch says so only with a batched
base case). A base case that does not issue that request leaves it planned and named.
The plan records the request assumptions of the size model and, for a registered dataset, how
many of its rows lie outside the planned cases and outside the recorded sampling domain
(counts only).

The plan is published once. ``record`` needs its sha256 (``plan_sha256``), and so does every
result row, so no result can be held against a plan written after it. Each ``record`` call
stores its rows as a result set; the evaluation is always re-derived from the plan, the freeze
and the stored result sets (``review``). The latest result set is the one evaluated, and every
earlier one stays stored and listed. Result rows are JSON objects ``{id, freeze_digest,
plan_sha256, ...}``. A timing row adds ``options``, ``time_us`` and ``solution_uid`` on both
sides (a baseline UID must not be a frozen kernel), and the load proof adds ``loaded_sha256``.
``kernel_match`` replays the runtime's Origami dispatch on the CPU for every timed zero-shot
case, under the request its command states. The kernel a case launched must be the replay's.
The baseline side has its own (``baseline_kernel_match``); Kintsugi has no replay of a
baseline library's dispatch, so it is unavailable until one is supplied. Library paths in
commands are relative to the job directory.

What is stored is held to what was issued (``records``). The plan's receipt is retained beside
it, and a plan that is missing or differs from it is never replaced or read. Whether a
registered dataset was withheld from the build is derived again from the frozen guards. Each
result set names the sha256 of the one before it, every stored row is validated again when it
is read, and the summary carries the sha256 of the result set it evaluates
(``result_set_sha256``). ``plan``, ``record`` and ``review`` take the job's lock, so a call
reports its own result set and no reader sees a summary that is being replaced.

A plan, a summary or a result set written under earlier names is read through ``names``; a
plan issued under them is held to what it makes a GPU run execute (``_operative``).
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import math
import os
import stat
import sys
from pathlib import Path

from ...schema import SchemaError, atomic_write, decode
from . import attest
from . import challenge as challenge_module
from . import freeze as freeze_module
from . import methodology as methodology_module
from . import names, records
from .methodology import EvaluationError

METHODOLOGY = methodology_module.SCHEMA
CRITERIA_SCHEMA = "kintsugi.acceptance-criteria/1"
# A change of a name or a sentence these documents hold takes a new id and a rule in ``names``.
PLAN_SCHEMA = "kintsugi.eval-plan/4"
RESULT_SET_SCHEMA = records.RESULT_SET_SCHEMA
RESULTS_SCHEMA = "kintsugi.eval-results/4"
ACCEPTANCE = "acceptance"  # the label of a plan whose results an acceptance check can count
# The status of a result set and of the summary, which says whether every check of the rows
# passed (``reasons`` names each one that did not).
PASSED, FAILED = "checks_passed", "checks_failed"
SIDES = methodology_module.SIDES
PLANNED = ("timing", "library_load_proof")  # the steps _build renders
# Optional settings for the evaluation sizes per (library, condition) and for how a result
# reports the request the client issued.
CONDITION_SIZES, REQUEST_CAPTURE = "condition_sizes", "request_capture"
CONDITION = "condition"  # the sample of a timing case under a run-time condition
CRITERIA = {
    "min_speedup": "baseline time over zero-shot time of the slowest fresh case",
    "min_geomean_speedup": "geometric mean of that ratio over the fresh cases",
    "max_slower_fraction": "fraction of the fresh cases whose ratio is below 1",
}
DIRECTORY = records.DIRECTORY
RESULT_SETS = records.RESULT_SETS
LOAD_PROOF = "library-load-proof"
MAX_RESULT_FILES = 512
MAX_RESULT_BYTES = 64 << 20
MAX_DATASET_BYTES = 1 << 34
MAX_DISCLOSED_BYTES = 64 << 20  # a dataset larger than this is registered, not read for counts
MAX_REASONS = 2000
MAX_MALFORMED = 200  # malformed rows a result set describes; it counts them all
MAX_TIME_US = 1e15  # about 31 years, longer than any measurement and far inside a float's range
MAX_UID = 1 << 64
_ROW_FIELDS = {
    "id": str,
    "freeze_digest": str,
    "plan_sha256": str,
    "solution_uid": (int, str),
    "options": str,
    "time_us": (int, float),
    "loaded_sha256": list,
    "request": dict,
}


def _sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


_canonical = methodology_module.canonical


def check_methodology(document, help_text=None):
    """``methodology.check``; EvaluationError too if a step is registered that no plan
    renders, because its command would be validated and then never planned."""
    unplanned = sorted(set(methodology_module.STEPS) - set(PLANNED))
    if unplanned:
        raise EvaluationError(
            f"methodology refused: no plan renders the registered step {', '.join(unplanned)}"
        )
    return methodology_module.check(document, help_text)


def check_criteria(document):
    """The criteria of an acceptance-criteria document; EvaluationError unless every one can
    be evaluated."""
    if not isinstance(document, dict) or document.get("schema") != CRITERIA_SCHEMA:
        raise EvaluationError(f"the acceptance criteria must be a {CRITERIA_SCHEMA} document")
    unknown = sorted(set(document) - {"schema", "criteria", "source"})
    criteria = document.get("criteria")
    if unknown or not isinstance(criteria, dict) or not criteria:
        raise EvaluationError(
            "acceptance criteria refused: the document holds schema, criteria (at least one) "
            "and an optional "
            f"source{'; unknown ' + ', '.join(unknown) if unknown else ''}"
        )
    for name, value in criteria.items():
        if name not in CRITERIA:
            raise EvaluationError(
                f"acceptance criteria refused: unknown criterion {name!r}; supported: "
                + "; ".join(f"{k} ({v})" for k, v in CRITERIA.items())
            )
        number = type(value) in (int, float) and math.isfinite(value)
        if not number or value < 0 or (name == "max_slower_fraction" and value > 1):
            raise EvaluationError(
                f"acceptance criteria refused: {name} must be a finite number in range"
            )
        if name != "max_slower_fraction" and value <= 0:
            raise EvaluationError(f"acceptance criteria refused: {name} must be positive")
    return criteria


def register_dataset(path, root, job):
    """The registration record of an external dataset, with its sha256 and whether every
    recorded guard of the job's synthesis refused it. Nothing of it is planned or checked."""
    resolved = Path(path).resolve()
    try:
        info = os.stat(resolved)
        if not stat.S_ISREG(info.st_mode):
            raise EvaluationError("the dataset is not a regular file")
        if info.st_size > MAX_DATASET_BYTES:
            raise EvaluationError(f"the dataset is larger than {MAX_DATASET_BYTES} bytes")
        digest = hashlib.sha256()
        with open(resolved, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError as error:
        raise EvaluationError(f"the dataset cannot be read: {type(error).__name__}") from None
    proven, detail = attest.denied_to_synthesis(resolved, root, job)
    return {
        "path": str(resolved),
        "sha256": digest.hexdigest(),
        "bytes": info.st_size,
        "registered": "after the freeze",
        "withheld_from_build": "proven" if proven else "unproven",
        "detail": detail,
        "use": "registered only: no case of it is planned or part of any result; its rows are "
        "read once for counts",
    }


def _render(template, values):
    # A switch that is off renders as nothing, so keep one space between the options.
    return " ".join(template.format(**values).split())


def _values(label, layout, size, side, **settings):
    return {
        "m": size["m"],
        "n": size["n"],
        "k": size["k"],
        "batch": size.get("batch", 1),
        "type": label,
        "layout": layout,
        "trans_a": layout[:1],
        "trans_b": layout[1:2],
        "side": side,
        "condition": "",
        **settings,
    }


def _command(what, template, values, capture):
    """A step's command rendered with ``values``; EvaluationError if the executable would
    not read it as planned (``methodology.rendered_problems``)."""
    command = _render(template["command"], values)
    if template.get("bench", True):
        problems = methodology_module.rendered_problems(command, capture)
        if problems:
            raise EvaluationError(f"{what} refused: {'; '.join(problems)} ({command})")
    return command


def _one_experiment(commands):
    """Why the two sides' commands of a case are not one experiment, or None.

    The sides differ in the library each loads and in nothing else. hipblaslt-bench is told
    its library by one variable of its environment (``Runner.library``), so the two commands
    differ in the value of that assignment alone. Another variable, the executable or an
    argument that differs is another experiment. Another runner's two commands may differ in
    one word, its library binding.
    """
    from . import conditions as conditions_module

    first, second = (commands[side].split() for side in SIDES)
    if len(first) != len(second):
        return "the two sides' commands differ in more than the library they load"
    differing = [index for index, word in enumerate(first) if second[index] != word]
    runner = next(
        (i for i, word in enumerate(first) if os.path.basename(word) == conditions_module.RUNNER),
        None,
    )
    if runner is None:
        extra = differing[1:]
    else:
        binding = methodology_module.RUNNERS[conditions_module.RUNNER].library + "="
        extra = [
            i
            for i in differing
            if i >= runner or not (first[i].startswith(binding) and second[i].startswith(binding))
        ]
    if extra:
        return (
            "the two sides differ in more than the library they load "
            f"({first[extra[0]]} and {second[extra[0]]})"
        )
    return None


def _challenge_parameters(root):
    manifest = root / challenge_module.DIRECTORY / "manifest.json"
    if not manifest.exists():
        raise EvaluationError("draw the evaluation sizes first")
    try:
        return json.loads(manifest.read_text())["parameters"]
    except (OSError, ValueError, KeyError, TypeError):
        raise EvaluationError("the manifest of the evaluation sizes is unreadable") from None


def _build(root, check, job, layers, *, help_text, acknowledge, acceptance_criteria, dataset):
    """The plan document of a verified freeze; the one derivation ``plan`` and ``check_plan``
    share, so a stored plan can be compared with what its inputs produce. ``layers`` is the
    methodology to resolve (``methodology.select``)."""
    methodology = methodology_module.resolve(layers)
    steps, settings, validation = check_methodology(methodology["document"], help_text)
    rendering = methodology_module.Rendering(methodology["document"], check.get("arch"))
    capture = methodology_module.Capture(help_text)
    if acceptance_criteria is not None:
        # A plan issued under earlier names holds the criteria as they were registered then.
        check_criteria(names.current("criteria", acceptance_criteria))
    verdict = check.get("verdict") or {}
    label = ACCEPTANCE
    if verdict.get("status") != "checks_passed":
        if acknowledge != verdict.get("reasons"):
            raise EvaluationError(
                f"the freeze is {verdict.get('status')}: acknowledge must equal its verdict "
                f"reasons exactly, {verdict.get('reasons')}"
            )
        label = "diagnostic"
    try:
        drawn = challenge_module.draw(root, **_challenge_parameters(root))
    except challenge_module.ChallengeError as error:
        raise EvaluationError(f"evaluation sizes: {error}") from None
    published = {(item["type"], item["layout"]): item for item in check["published"]}
    covered = sorted(tuple(pair) for pair in (job.get("coverage") or {}).get("covered") or [])
    unfrozen = [pair for pair in covered if pair not in published]
    if unfrozen:
        raise EvaluationError(f"covered without a frozen library: {unfrozen}")
    init = settings["initialization"]["value"]
    timing, cases, selected, apart = [], {}, {}, []
    for size in drawn["sizes"]:
        pair = (size["type"], size["layout"])
        if pair not in covered:
            continue
        sample = size.get("sample", challenge_module.FRESH)
        cases[pair] = cases.get(pair, 0) + (sample == challenge_module.FRESH)
        shape = f"{size['m']}x{size['n']}x{size['k']}x{size.get('batch', 1)}"
        case = f"{pair[0]}:{pair[1]}:{shape}"
        common = {"case": case, "type": pair[0], "layout": pair[1], "sample": sample}
        options, commands = None, {}
        for side in SIDES:
            # The sides share the template and every value but those of their own side.
            rendered, per_case = rendering.case(*pair, size, side)
            values = _values(*pair, size, side, **rendered)
            command = _command(f"the timing command of {case}", steps["timing"], values, capture)
            options = options or command
            commands[side] = command
            timing.append(
                {
                    "id": f"timing:{case}:{side}",
                    **common,
                    "side": side,
                    "initialization": init,
                    **per_case,
                    "options": command,
                }
            )
        other = selected.setdefault(options, case)
        if other != case:
            raise EvaluationError(
                f"the timing command does not tell {other} from {case}: it must select each one"
            )
        different = _one_experiment(commands)
        if different and f"base cases: {pair[0]} {pair[1]}: {different}" not in apart:
            apart.append(f"base cases: {pair[0]} {pair[1]}: {different}")
    empty = [f"{pair[0]} {pair[1]}" for pair in covered if not cases.get(pair)]
    if empty:
        raise EvaluationError(f"the evaluation sizes hold no fresh case for covered {empty}")
    exercised = _condition_cases(
        root,
        job,
        published,
        covered,
        drawn,
        steps,
        methodology["document"],
        timing,
        rendering,
        capture,
        requested=_requested(methodology),
    )
    for entry in exercised["timing"]:
        other = selected.setdefault(entry["options"], entry["case"])
        if other != entry["case"]:
            raise EvaluationError(
                f"the timing command does not tell {other} from {entry['case']}: it must select "
                "each one"
            )
    timing += exercised["timing"]
    if dataset is not None and "disclosure" not in dataset:
        dataset = dict(dataset, disclosure=_disclosure(dataset, root, published, timing))
    unmet = apart + exercised["gaps"] + ((dataset or {}).get("disclosure") or {}).get("gaps", [])
    if unmet:
        label = "diagnostic"
    return {
        "schema": PLAN_SCHEMA,
        "label": label,
        "diagnostic_reasons": unmet,
        "freeze_digest": check["digest"],
        "list_digest": check["list_digest"],
        "arch": check.get("arch"),
        "acknowledged": acknowledge if label == "diagnostic" else None,
        "evaluation_sizes_sha256": drawn["manifest"]["sizes_sha256"],
        "methodology": dict(methodology, derived=rendering.derived),
        "bench_help": (
            {"sha256": _sha(help_text), "text": help_text} if help_text is not None else None
        ),
        "flags_validated": validation["validated"],
        "flags_detail": validation["detail"],
        "working_directory": "the job directory: library paths in the commands are relative to it",
        "covered": [list(pair) for pair in covered],
        "uid_capture": settings["uid_capture"]["value"],
        REQUEST_CAPTURE: (settings.get(REQUEST_CAPTURE) or {}).get("value"),
        "conditions": exercised["catalog"],
        "request_assumptions": _assumptions(job),
        "steps": {
            "timing": timing,
            "library_load_proof": {
                "id": LOAD_PROOF,
                "command": _command(
                    "the library-load proof", steps["library_load_proof"], {}, capture
                ),
                "evidence": {
                    "collect": settings["load_evidence"]["value"],
                    "library_dirs": settings["library_dirs"]["value"],
                },
                "libraries": (root / freeze_module.LIST).read_text().splitlines(),
            },
        },
        "dataset": dataset,
        "acceptance_criteria": (
            {"sha256": _canonical(acceptance_criteria), "document": acceptance_criteria}
            if acceptance_criteria is not None
            else None
        ),
    }


# --- run-time conditions ---------------------------------------------------------------------


@functools.lru_cache(maxsize=256)
def _parsed(path):
    import yaml

    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    return yaml.load(Path(path).read_bytes(), Loader=loader)  # nosec B506 - a safe loader


def _library(path):
    """``(header, kernels)`` of a frozen library file, its ProblemType and its stored
    solutions over the file's defaults."""
    library = _parsed(str(path))
    header = library.get("ProblemType") if isinstance(library, dict) else None
    if not isinstance(header, dict):
        raise EvaluationError(f"{Path(path).name}: the frozen library has no ProblemType header")
    default = library.get("DefaultSolution")
    default = default if isinstance(default, dict) else {}
    return header, [
        {**default, **kernel}
        for kernel in library.get("Solutions") or []
        if isinstance(kernel, dict)
    ]


def _assumptions(job):
    """The request assumptions the job recorded, or the model's own if it recorded none, with
    ``recorded_in_job`` saying which."""
    from .. import models

    recorded = job.get("request_assumptions")
    return dict(recorded or models.request_assumptions(), recorded_in_job=recorded is not None)


def _condition_sizes(pool, condition, count):
    """The first ``count`` fresh evaluation sizes of a library that fit the condition, in draw
    order. A condition on a batch fits the sizes whose batch is above 1. The batch count is
    an axis of the evaluation sizes, so no size is made up for it."""
    fits = [size for size in pool if size.get("batch", 1) > 1 or not condition.batched()]
    return fits[:count]


def _requested(methodology):
    """``{condition entry: parameters an override layer gives a value}`` of a resolved
    methodology whose base is the shipped default; None for a replacement. The layers are
    read as given, so a value that is the default's own changes nothing and is still asked for."""
    if methodology["base"]["by"] != "default":
        return None
    found = {}
    for layer in methodology["overrides"]:
        for name, entry in (layer["document"].get("conditions") or {}).items():
            given = entry.get("parameters") if isinstance(entry, dict) else None
            if isinstance(given, dict):
                found.setdefault(name, set()).update(k for k, v in given.items() if v is not None)
    return found


def _condition_cases(
    root, job, published, covered, drawn, steps, methodology, base, rendering, capture, *, requested
):
    """Timing cases under every planned condition of every frozen library, and the check of
    its base timing cases, as ``{catalog, timing, gaps}``.

    Every frozen library is in the catalog; one outside the covered set gets its conditions
    excluded with that reason. The request a rendered command makes the client issue is
    derived from the command (``conditions.check_case``). A base case must issue the
    library's base request, a condition case the condition and nothing else. A condition the
    methodology does not state that way keeps its ``planned`` status, gets no case and is
    named in ``gaps``, which makes the plan diagnostic. ``requested`` (``_requested``) is
    not None for the default Kintsugi ships, with or without overrides. A condition it leaves
    to the base cases (``conditions.left_to_base``) is excluded with that reason and is no
    gap, unless a base case of the library does not issue its base request. A parameter
    that binds (``conditions.binding``) is the value its cases request
    (``conditions.unrequested``).
    """
    from . import conditions as conditions_module

    try:
        return _planned_conditions(
            root,
            job,
            published,
            covered,
            drawn,
            steps,
            methodology,
            base,
            rendering,
            capture,
            requested,
        )
    except (conditions_module.CatalogError, OSError, ValueError) as error:
        catalog = {
            "schema": conditions_module.SCHEMA,
            "status": "unavailable",
            "reason": str(error),
        }
        return {
            "catalog": catalog,
            "timing": [],
            "gaps": [f"conditions: the catalog is unavailable: {error}"],
        }


def _planned_conditions(
    root, job, published, covered, drawn, steps, methodology, base, rendering, capture, requested
):
    """``_condition_cases`` with the catalog's sources at hand; CatalogError without them."""
    from .. import models
    from . import conditions as conditions_module

    rows = {(row.get("type"), row.get("layout")): row for row in job.get("libraries") or []}
    libraries = {}
    try:
        for pair, item in sorted(published.items()):
            row = rows.get(pair) or {}
            reason = (
                None
                if pair in covered
                else "the library is frozen but the problem-type coverage check does not count it "
                f"as covered (outcome {row.get('outcome')}, loader check {row.get('loader_check')})"
            )
            libraries[pair] = (*_library(root / item["file"]), reason)
    except EvaluationError as error:  # a frozen library without a readable header
        raise conditions_module.CatalogError(str(error)) from None
    catalog = conditions_module.catalog([(*pair, *found) for pair, found in libraries.items()])
    entries = methodology.get("conditions") or {}
    settings = methodology.get("settings") or {}
    count = (settings.get(CONDITION_SIZES) or {}).get("value")
    init = settings["initialization"]["value"]
    template = steps["timing"]["command"]
    # The values the shipped default keeps are the default request of the client it is
    # written for. A replacement methodology or runner states a value to time, or a gap.
    shipped, runner = requested is not None, methodology_module.runner_of(template)
    client = runner is not None and runner is methodology_module.RUNNERS.get(
        conditions_module.RUNNER
    )
    timing, gaps = [], []

    def gap(text):
        if text not in gaps:
            gaps.append(text)

    def render(key, entry, pair, size, placed):
        """``{side: (command, per-case values, command without the arguments, arguments)}``
        of one case under a condition. That is the base command of each side with the
        condition's arguments at ``{condition}``, and the two apart for the check of what each
        states."""
        found = {}
        for side in SIDES:
            rendered, per_case = rendering.case(*pair, size, side)
            values = _values(*pair, size, side, **rendered)
            try:
                arguments = _render(entry["arguments"], {**values, **placed})
            except KeyError as error:
                raise EvaluationError(
                    f"condition {key}: placeholder {error} has no value for this condition"
                ) from None
            what = f"the timing command of {pair[0]} {pair[1]} under {key}"
            command = _command(what, steps["timing"], dict(values, condition=arguments), capture)
            bare = _render(template, dict(values, condition=conditions_module.PLACE))
            found[side] = (command, per_case, bare, arguments)
        return found

    def checked(condition, commands, size, pair, header):
        """``(request, problems)`` of one case. Each side's command is checked, and the two
        must make the client issue one request."""
        requests, problems = {}, []
        for side in SIDES:
            _, _, bare, arguments = commands[side]
            requests[side], found = conditions_module.check_case(
                condition, bare, size, pair[1], header, arguments
            )
            problems += [
                problem if side == SIDES[0] else f"{side} side: {problem}"
                for problem in found
                if problem not in problems
            ]
        differing = sorted(
            field
            for field, value in requests[SIDES[0]].items()
            if requests[SIDES[1]][field] != value
        )
        if differing:
            problems.append(f"the two sides state different requests ({', '.join(differing)})")
        different = _one_experiment({side: commands[side][0] for side in SIDES})
        if different and different not in problems:
            problems.append(different)
        return requests[SIDES[0]], problems

    for row in catalog["libraries"]:
        if not row["covered"]:
            continue
        pair = (row["type"], row["layout"])
        header = libraries[pair][0]
        transposed = {f"Transpose{side}": op != "N" for side, op in zip("AB", pair[1])}
        issued = [entry for entry in base if (entry["type"], entry["layout"]) == pair]
        based = bool(issued)  # the library's base cases issue its base request
        for entry in issued:  # both sides, as each runs its own
            _, problems = conditions_module.check_case(
                None, entry["options"], _case_fields(entry)[2], pair[1], header
            )
            based = based and not problems
            for problem in problems:
                gap(f"base cases: {pair[0]} {pair[1]}: {problem}")
        batched = any(_case_fields(entry)[2]["batch"] > 1 for entry in issued)
        known = {condition.name: condition for condition in conditions_module.conditions(header)}
        pool = [
            size
            for size in drawn["sizes"]
            if (size["type"], size["layout"]) == pair
            and size.get("sample", challenge_module.FRESH) == challenge_module.FRESH
        ]
        for item in row["conditions"]:
            if item["status"] != "planned":
                continue
            condition = known[item["condition"]]
            key = condition.setting or condition.name
            left = (
                shipped
                and client
                and conditions_module.left_to_base(
                    condition, entries.get(key), batched or not condition.batched()
                )
            )
            if left and based:
                # The default asks for no case of it, because the base cases issue this request.
                item.update(status="excluded", reason=left[0], evidence=left[1])
                catalog["counts"]["planned"] -= 1
                catalog["counts"]["excluded"] += 1
                continue
            why = conditions_module.methodology_gaps(condition, entries.get(key), template)
            if left:
                why = [
                    f"the base cases of {pair[0]} {pair[1]} do not issue the base request it "
                    "is left to"
                ]
            if not why and not methodology_module._count(count, 1):
                why = [f"no setting {CONDITION_SIZES}"]
            cases = []
            if not why:
                parameters = entries[key].get("parameters") or {}
                given = requested.get(key, ()) if shipped else None
                sizes = _condition_sizes(pool, condition, count)
                if not sizes:
                    why = [f"no evaluation size of {pair[0]} {pair[1]} fits it"]
                for size in sizes:
                    placed = conditions_module.case_values(condition, size, pair[1], parameters)
                    size = dict(size, batch=size.get("batch", 1))
                    commands = render(key, entries[key], pair, size, placed)
                    request, why = checked(condition, commands, size, pair, header)
                    # A parameter the plan records is the value the case requests.
                    why = why or conditions_module.unrequested(
                        condition,
                        entries[key],
                        given,
                        placed,
                        request,
                        commands[SIDES[0]][2],
                        size,
                        pair[1],
                        header,
                    )
                    if why:
                        break
                    cases.append((size, commands, request))
            item["cases"] = 0
            if why:
                item["not_timed_because"] = why
                for reason in why:
                    gap(f"methodology: {condition.name}: {reason}")
                continue
            for size, commands, request in cases:
                name = (
                    f"{pair[0]}:{pair[1]}:{size['m']}x{size['n']}x{size['k']}x{size['batch']}"
                    f"@{condition.name}"
                )
                start = conditions_module.library_base(header, size, pair[1])
                stated = {field: value for field, value in request.items() if value != start[field]}
                outside = models.outside_assumptions(
                    {**size, **conditions_module.replay_fields(request)}, transposed
                )
                timing += [
                    {
                        "id": f"timing:{name}:{side}",
                        "case": name,
                        "type": pair[0],
                        "layout": pair[1],
                        "sample": CONDITION,
                        "side": side,
                        "initialization": init,
                        **commands[side][1],
                        "options": commands[side][0],
                        "condition": condition.name,
                        "request": stated,
                        "outside_assumptions": outside,
                    }
                    for side in SIDES
                ]
                item["cases"] += 1
    return {"catalog": catalog, "timing": timing, "gaps": gaps}


def _case_fields(entry):
    """``(type, layout, size)`` of a timing entry, from its case name."""
    label, layout, shape = entry["case"].split("@")[0].rsplit(":", 2)
    m, n, k, batch = (int(value) for value in shape.split("x"))
    return label, layout, {"m": m, "n": n, "k": k, "batch": batch}


def _request(root, published, entry):
    """The request a timing entry makes the client issue, from its rendered command, as
    ``(size, request)``."""
    from . import conditions as conditions_module

    label, layout, size = _case_fields(entry)
    header = _library(root / published[(label, layout)]["file"])[0]
    return size, conditions_module.request_of(entry["options"], size, layout, header)[0]


# --- dataset disclosure ----------------------------------------------------------------------

DATASET_FIELDS = {
    "m": ("m", "sizem"),
    "n": ("n", "sizen"),
    "k": ("k", "sizek"),
    "batch": ("batch", "batch_count"),
    "layout": ("layout", "transpose"),
    "trans_a": ("transa", "trans_a"),
    "trans_b": ("transb", "trans_b"),
    "type": ("type", "label"),
}
DATASET_TYPES = ("a_type", "b_type", "d_type", "compute_type")  # the client's type options
HEADER_TYPES = ("DataTypeA", "DataTypeB", "DestDataType", "ComputeDataType")
# The reason of a floor whose selection check was not read with its domain, which verifies nothing.
UNREAD = "size domain: the selection check was not read with the domain"
# The reason of a library whose record states no sampling domain, for the rows it may
# serve that another library's floor leaves out, because nothing says that it has no kernel
# for them.
WITHOUT_DOMAIN = (
    "size domain: no sampling domain is recorded for {} {}: a row it may serve is not known "
    "to have no kernel"
)


def _rows(path):
    """``(format, rows)`` of a dataset, a JSON list of objects or delimited text with a header."""
    text = Path(path).read_text()
    if text.lstrip()[:1] in ("[", "{"):
        data = json.loads(text)
        rows = data.get("rows") if isinstance(data, dict) else data
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("the JSON is not a list of row objects")
        return "json", [{str(k).strip().lower(): v for k, v in row.items()} for row in rows]
    lines = text.splitlines()
    tabbed = bool(lines) and "\t" in lines[0]
    reader = csv.DictReader(lines, delimiter="\t" if tabbed else ",")
    rows = [{str(k or "").strip().lower(): v for k, v in row.items()} for row in reader]
    return ("tsv" if tabbed else "csv"), rows


def _client_types(root, published):
    """``{(a, b, d, compute) client type names: labels}`` of the frozen libraries' headers."""
    try:
        from tensilelite.Common.DataType import DataType

        from ...launch import type_names

        found, known, compute = {}, type_names("storage"), type_names("compute")
        for pair, item in published.items():
            header = _library(root / item["file"])[0]
            *storage, computed = (DataType(header[key]).toChar() for key in HEADER_TYPES)
            # the compute type by its own table, where that names it (launch.problem)
            names = (*map(known.get, storage), compute.get(computed, known.get(computed)))
            if all(names):
                found.setdefault(names, set()).add(pair[0])
        return found
    except Exception:  # noqa: BLE001 - without the generator a row's type is not identified
        return {}


class _Recorded(dict):
    """``{pair: domain}`` with what the read that gave each domain says of its floor.
    ``failed`` is ``{pair: reasons}`` of the libraries whose selection check found the floor of
    the size domain not to hold (``challenge.floor_failures``)."""

    def __init__(self):
        super().__init__()
        self.failed = {}


def _domains(root, pairs):
    """``{pair: domain}`` of the sampling domain each frozen library's record states (its
    ``sizes``, as ``shapes.domain`` wrote them), for the libraries whose record holds one.

    Each record is read once. Whether its selection check found the floor of that domain to
    hold is taken from the same read (the mapping's ``failed``). Read apart, a record that
    could not be read the second time would pass for a floor that holds.
    """
    from . import shapes
    from .driver import slug

    domains = _Recorded()
    for label, layout in pairs:
        try:
            text = (root / slug(label) / f"record_{layout}.json").read_text()
            record = names.current("library", json.loads(text))
            domain = record["sizes"]
            shapes.outside_reason(dict.fromkeys(shapes.AXES, 1), domain)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        domains[(label, layout)] = domain
        failed = challenge_module.floor_failures(record)
        if failed:
            domains.failed[(label, layout)] = failed
    return domains


def _disclosure(dataset, root, published, timing):
    """How many rows of a registered dataset lie outside the planned cases and outside the
    sampling domain the library records state, by reason. Counts only, and no row is kept. A
    dataset whose rows cannot be read is refused; one above ``MAX_DISCLOSED_BYTES`` is
    registered without counts, which the plan says; rows without integer sizes are counted as
    ``unparsed``.

    A planned case is a distinct shape (M, N, K and batch) of a planned timing entry. A row
    is outside a domain for the reason ``shapes.outside_reason`` gives, as a packed problem.
    A row whose library records no domain is counted under that and the library is named in
    ``gaps``. A row outside for want of a kernel, by a floor its library's selection check found
    not to hold, is counted under that reason marked ``unverified``, and ``unverified`` names
    the libraries with the reasons of their checks, because the row may have a kernel. A least
    size of M or N above 1 is a floor's doing too, so a row outside such a library only by it
    is marked the same. So is a row a floor leaves out that also matches a library whose
    record states no domain, because it may have a kernel there. ``unverified`` names that
    library, and the row is counted among those of an unknown domain too.
    """
    from . import shapes

    if dataset["bytes"] > MAX_DISCLOSED_BYTES:
        reason = f"the dataset is larger than {MAX_DISCLOSED_BYTES} bytes: its rows are not read"
        return {"status": "undisclosed", "reason": reason, "gaps": [f"dataset: {reason}"]}
    pairs = sorted(published)
    try:
        kind, rows = _rows(dataset["path"])
    except (OSError, ValueError, csv.Error) as error:
        raise EvaluationError(f"dataset: rows unreadable: {type(error).__name__}") from None
    planned = set()
    for entry in timing:
        size = _case_fields(entry)[2]
        planned.add(
            (entry["type"], entry["layout"], size["m"], size["n"], size["k"], size["batch"])
        )
    domains, by_client = _domains(root, pairs), _client_types(root, published)
    # Domains that come without what their read said of the floor leave it unverified.
    failed, doubted, unverified = getattr(domains, "failed", None), {}, 0
    if failed is None:
        failed = {pair: [UNREAD] for pair, domain in domains.items() if shapes.FLOOR in domain}

    def without_floor(domain):
        """``domain`` without what a floor does to one, with no floor and the least sizes of M
        and N at 1."""
        box = domain["box"]
        least = {axis: 1 if axis in shapes.READS else box[axis][0] for axis in shapes.AXES}
        plain = {name: value for name, value in domain.items() if name != shapes.FLOOR}
        return {**plain, "box": {axis: [least[axis], box[axis][1]] for axis in shapes.AXES}}

    # The domain without its floor, of each library whose floor is not verified. A row that
    # fits it is left out by the floor alone, whatever names the reason, a predicate of its
    # kernels or a least size that stayed in the box of sizes whose floor is gone.
    bare = {pair: without_floor(domains[pair]) for pair in failed if pair in domains}
    labels = {label for label, _ in pairs}
    columns = set().union(*(row.keys() for row in rows)) if rows else set()

    def column(name):
        return next((alias for alias in DATASET_FIELDS[name] if alias in columns), None)

    typed = bool(column("type")) or (bool(by_client) and set(DATASET_TYPES) <= columns)
    split = ("trans_a", "trans_b") if column("trans_a") and column("trans_b") else ()
    outside_plan, outside_domain = {}, {}
    counts = {"unparsed": 0, "plan": 0, "domain": 0, "both": 0, "untyped": 0, "unknown": 0}
    for row in rows:
        try:
            case = {axis: int(row[column(axis)]) for axis in "mnk"}
            case["batch"] = int(row[column("batch")]) if column("batch") else 1
        except (KeyError, TypeError, ValueError):
            counts["unparsed"] += 1
            continue
        layout = None
        if column("layout"):
            layout = str(row[column("layout")]).strip().upper()
        elif split:
            layout = "".join(
                str(row.get(column(side)) or "?").strip()[:1].upper() for side in split
            )
        if not typed:
            candidates = labels
            counts["untyped"] += 1
        elif column("type") and row[column("type")] in labels:
            candidates = {row[column("type")]}
        else:
            candidates = by_client.get(tuple(str(row.get(name)) for name in DATASET_TYPES), set())
        served = [pair for pair in pairs if pair[0] in candidates and layout in (None, pair[1])]
        size = (case["m"], case["n"], case["k"], case["batch"])
        if not served:
            reason = "no frozen library for its type and layout"
        elif not any((*pair, *size) in planned for pair in served):
            reason = "size not among the planned cases"
        else:
            reason = None
        if reason:
            counts["plan"] += 1
            outside_plan[reason] = outside_plan.get(reason, 0) + 1
        # against the domains of the libraries that would serve the row; every recorded
        # domain if none would. A row is outside only if it is outside each of them.
        scope = [pair for pair in served or pairs if pair in domains]
        found = [shapes.outside_reason(case, domains[pair]) for pair in scope]
        why = found[0] if found and all(found) else None
        if served and not why and any(pair not in domains for pair in served):
            counts["unknown"] += 1
        if why:
            # Outside each domain that was read. Where one of them says so by its floor, the
            # row is known to have no kernel only if that floor is verified and every
            # library the row matches was read. Otherwise that reason is the row's, marked.
            floors = [
                (pair, text)
                for pair, text in zip(scope, found)
                if text.startswith(shapes.NO_KERNEL)
                or (pair in bare and shapes.outside_reason(case, bare[pair]) is None)
            ]
            weak = [(pair, text) for pair, text in floors if pair in failed]
            unread = [pair for pair in served if pair not in domains] if floors else []
            if weak or unread:
                why = shapes.UNVERIFIED + (weak or floors)[0][1]
                unverified += 1
                doubted.update({pair: failed[pair] for pair, _ in weak})
                doubted.update({pair: [WITHOUT_DOMAIN.format(*pair)] for pair in unread})
            counts["unknown"] += bool(unread)
            counts["domain"] += 1
            outside_domain[why] = outside_domain.get(why, 0) + 1
        counts["both"] += bool(reason and why)
    recorded = {
        json.dumps({"box": d["box"], "memory_budget_bytes": d["memory"]["budget_bytes"]})
        for d in domains.values()
    }
    without = sorted(f"{label} {layout}" for label, layout in set(pairs) - set(domains))
    return {
        "status": "disclosed",
        "format": kind,
        "rows": len(rows),
        "unparsed": counts["unparsed"],
        "matched_on": (["type"] if typed else [])
        + (["layout"] if column("layout") or split else [])
        + ["m", "n", "k", "batch"],
        "type_not_identified": counts["untyped"],
        "planned_shapes": len(planned),
        "outside_plan": {"rows": counts["plan"], "reasons": outside_plan},
        "outside_domain": {
            "rows": counts["domain"],
            "reasons": outside_domain,
            "domains": [json.loads(domain) for domain in sorted(recorded)],
            "domain_unknown": {"rows": counts["unknown"], "libraries": without},
            **(
                {
                    "unverified": {
                        "rows": unverified,
                        "floors": [
                            {"type": label, "layout": layout, "reasons": doubted[label, layout]}
                            for label, layout in sorted(doubted)
                        ],
                    }
                }
                if doubted
                else {}
            ),
        },
        "outside_both": counts["both"],
        "note": "counts only: no row of the dataset is stored in the plan",
        "gaps": [f"dataset: no sampling domain recorded for {name}" for name in without],
    }


def _job(root):
    """The job record of ``root``, under today's names."""
    return names.current("job", json.loads((root / freeze_module.JOB).read_text()))


def _verified(job_dir, freeze_digest=None):
    """``(root, check)`` of a job whose freeze verifies and, with ``freeze_digest``, is the
    freeze issued under that digest; EvaluationError otherwise."""
    root = Path(job_dir).resolve()
    check = freeze_module.verify(root)
    if check["status"] != "verified":
        raise EvaluationError(f"the job's freeze is {check['status']}: {check.get('detail', '')}")
    if freeze_digest not in (None, check["digest"]):
        raise EvaluationError(
            "the job directory holds another freeze, not the one issued under this freeze_digest"
        )
    return root, check


def plan(
    job_dir,
    methodology=None,
    *,
    overrides=None,
    server=None,
    help_text=None,
    dataset=None,
    acknowledge=None,
    acceptance_criteria=None,
    freeze_digest=None,
):
    """Publish ``evaluation/plan.json`` for a frozen job, once, and return it with its
    ``plan_sha256``, which ``record`` and every result row must carry. ``methodology``
    replaces the default; ``overrides`` changes single entries of it; ``server`` holds the
    server's own of either (``methodology.select``). ``freeze_digest`` is the digest the build
    issued, if the caller kept it; nothing is published for another freeze. EvaluationError if
    refused."""
    layers = methodology_module.select(methodology, overrides, server)
    # Criteria written under their earlier schema id are registered under today's.
    acceptance_criteria = names.current("criteria", acceptance_criteria)
    root, check = _verified(job_dir, freeze_digest)
    _unplanned(root)
    job = _job(root)
    document = _build(
        root,
        check,
        job,
        layers,
        help_text=help_text,
        acknowledge=acknowledge,
        acceptance_criteria=acceptance_criteria,
        dataset=register_dataset(dataset, root, job) if dataset else None,
    )
    data = (json.dumps(document, indent=1) + "\n").encode()
    with records.locked(root):
        _verified(root, check["digest"])  # the directory still holds the freeze that was planned
        _unplanned(root)  # again, under the lock, where no other call can publish
        try:
            digest = records.publish(root, check["digest"], data)
        except FileExistsError:
            raise EvaluationError("a plan exists for this freeze; it is never replaced") from None
    return dict(document, plan_sha256=digest)


def _unplanned(root):
    """EvaluationError unless the job has no results, no plan and no receipt of one."""
    out = root / DIRECTORY
    try:
        recorded = any(records.result_set_directory(root).glob("*.json"))
    except ValueError as error:
        raise EvaluationError(f"stored result sets: {error}") from None
    if (out / "results.json").exists() or recorded:
        raise EvaluationError("results exist: no plan or acceptance criteria can be attached now")
    if (out / "plan.json").exists():
        raise EvaluationError("a plan exists for this freeze; it is never replaced")
    if (out / records.RECEIPT).exists():
        raise EvaluationError(
            "a plan was issued for this freeze and is missing; it is never replaced"
        )


def _issued(root):
    """The retained receipt of the job's plan, or None; EvaluationError if it is unreadable."""
    try:
        return records.receipt(root)
    except (OSError, ValueError) as error:
        raise EvaluationError(f"the plan's receipt is unreadable: {error}") from None


def _registered(dataset, root, job):
    """A stored dataset registration with ``withheld_from_build`` derived again from the job's
    frozen guards, so that a verdict edited in the plan differs from it. EvaluationError if it names
    no path to judge."""
    if dataset is None:
        return None
    if not isinstance(dataset, dict) or not isinstance(dataset.get("path"), str):
        raise EvaluationError("the dataset registration names no path")
    if "disclosure" not in dataset:
        # ``plan`` stores the disclosure with the registration, so a stored plan opens no dataset.
        raise EvaluationError("the dataset registration holds no disclosure")
    proven, detail = attest.denied_to_synthesis(Path(dataset["path"]), root, job)
    return dict(dataset, withheld_from_build="proven" if proven else "unproven", detail=detail)


def _operative(plan):
    """What a plan makes a GPU run execute and collect and what the checks count, without the
    sentences an earlier version worded otherwise. That is its keys, the digests it is bound
    to, its label, the covered pairs, every timing entry, the library-load proof, what a run
    must capture, the acceptance criteria, the bench help, the dataset it registers, each
    condition's status and count of cases, and of its methodology the recipe of the effective
    document, whether that document has the digest the plan states, what was derived and
    which entries were overridden. A sentence listed here must stay as it was issued."""
    steps = plan.get("steps") or {}
    dataset, catalog = plan.get("dataset"), plan.get("conditions") or {}
    record = plan.get("methodology") or {}
    bound = (
        "label",
        "freeze_digest",
        "list_digest",
        "arch",
        "acknowledged",
        "evaluation_sizes_sha256",
        "covered",
        "bench_help",
        "flags_validated",
        "working_directory",
        "uid_capture",
        REQUEST_CAPTURE,
        "acceptance_criteria",
    )
    registered = ("path", "sha256", "bytes", "withheld_from_build")
    return {
        "keys": sorted(plan),
        **{key: plan.get(key) for key in bound},
        "timing": steps.get("timing"),
        "library_load_proof": steps.get("library_load_proof"),
        "dataset": dataset and {key: dataset.get(key) for key in registered},
        "conditions": [
            {
                **{key: row.get(key) for key in ("type", "layout", "covered")},
                "conditions": [
                    {key: item.get(key) for key in ("condition", "status", "cases")}
                    for item in row.get("conditions") or []
                ],
            }
            for row in catalog.get("libraries") or []
        ],
        "methodology": {
            "recipe": methodology_module.recipe(record["document"]),
            "digest": record.get("sha256") == _canonical(record["document"]),
            "derived": record.get("derived"),
            "overridden": [
                (change.get("path"), change.get("by")) for change in record.get("overridden") or []
            ],
            "not_applied": record.get("not_applied"),
        },
    }


def check_plan(root, check, plan_sha256=None):
    """``(plan, sha256)`` of the stored plan, only if it is the plan its retained receipt names
    (and the one issued under ``plan_sha256``, if the caller kept it) and exactly what its own
    methodology, acceptance criteria and help capture, the evaluation sizes, the freeze and
    the frozen guards produce. EvaluationError otherwise. A plan edited after it was issued is
    never read, and nothing it names is derived again before its sha256 is the issued one.

    A plan of an earlier schema (``names.written_earlier``) was issued under earlier names and
    holds sentences written with them, which today's derivation cannot repeat. Under today's names
    (``names``) it is held to everything but those sentences (``_operative``), and the plan
    returned is the one derived here; its sha256 is that of the stored plan. A plan of
    today's schema is compared whole, as it is stored."""
    path = root / DIRECTORY / "plan.json"
    if not path.exists():
        if _issued(root) is not None:
            raise EvaluationError("the plan issued for this freeze is missing")
        raise EvaluationError("no evaluation plan (kintsugi_evaluation_plan)")
    try:
        data = path.read_bytes()
    except OSError as error:
        raise EvaluationError(f"the plan is unreadable: {type(error).__name__}") from None
    issued, digest = _issued(root), _sha(data)
    if issued is None:
        raise EvaluationError(
            f"the plan has no retained receipt ({DIRECTORY / records.RECEIPT}): nothing shows "
            "it is the plan that was issued"
        )
    if (issued["freeze_digest"], issued["plan_sha256"]) != (check["digest"], digest):
        raise EvaluationError(
            "the plan is not the one issued for this freeze, which its retained receipt names: "
            "it was changed after it was issued"
        )
    if plan_sha256 not in (None, digest):
        raise EvaluationError("the plan is not the one issued under this plan_sha256")
    try:
        planned = decode(data)
        earlier = names.written_earlier("plan", planned)
        if earlier:
            planned = names.current("plan", planned)
        if planned["freeze_digest"] != check["digest"]:
            raise EvaluationError("the plan belongs to another freeze")
        job = _job(root)
        rebuilt = _build(
            root,
            check,
            job,
            methodology_module.layers_of(planned["methodology"]),
            help_text=(planned.get("bench_help") or {}).get("text"),
            acknowledge=planned.get("acknowledged"),
            acceptance_criteria=(planned.get("acceptance_criteria") or {}).get("document"),
            dataset=_registered(planned.get("dataset"), root, job),
        )
        if earlier:
            derived, issued = _operative(rebuilt), _operative(planned)
            differing = sorted(key for key in derived if derived[key] != issued[key])
            planned = rebuilt
        else:
            differing = sorted(
                key for key in set(rebuilt) | set(planned) if rebuilt.get(key) != planned.get(key)
            )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise EvaluationError(f"the plan is unreadable: {type(error).__name__}") from None
    except EvaluationError as error:
        raise EvaluationError(f"the plan does not hold: {error}") from None
    if differing:
        raise EvaluationError(
            "the plan is not what its methodology, acceptance criteria, evaluation sizes and "
            f"freeze produce (differs in {', '.join(differing)}): it was changed after it was "
            "issued"
        )
    return planned, digest


# --- results ---------------------------------------------------------------------------------


def _row(item):
    """A result row reduced to the fields the checks read, or None and what makes it malformed
    (a field of a wrong type or length, or a number out of range), as ``(row, problem)``."""
    row = {}
    for name, kind in _ROW_FIELDS.items():
        if name not in item:
            continue
        value = item[name]
        if not isinstance(value, kind) or type(value) is bool:  # true is not the number 1
            return None, f"{name} is of a wrong type"
        if isinstance(value, str) and len(value) > 1 << 16:
            return None, f"{name} is too long"
        if name == "loaded_sha256" and not all(isinstance(v, str) and len(v) <= 128 for v in value):
            return None, f"{name} is not a list of digests"
        # An integer of any size is JSON, so it is compared here, never converted.
        if name == "time_us" and not -MAX_TIME_US <= value <= MAX_TIME_US:
            return None, f"{name} is out of range"
        if name == "solution_uid" and type(value) is int and not -MAX_UID < value < MAX_UID:
            return None, f"{name} is out of range"
        row[name] = value
    if "id" not in row:
        return None, "id is missing"
    if not _storable(row):
        return None, "it holds text that is not valid Unicode"
    return row, None


def _storable(value):
    """Whether ``value`` can be written as UTF-8 JSON. A lone surrogate cannot."""
    try:
        json.dumps(value, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError):
        return False
    return True


def _read_results(directory):
    """``(files, rows, malformed)`` of the ``*.json`` files of a results directory, bounded to
    regular files, at most ``MAX_RESULT_FILES`` files and ``MAX_RESULT_BYTES`` bytes.
    ``malformed`` says which row of which file was not read and why, without its values. A
    file that repeats a JSON field or holds a non-finite number is refused."""
    directory = Path(directory)
    try:
        if directory.is_symlink() or not directory.is_dir():
            raise EvaluationError("the results must be a directory, not a link or a file")
        names = sorted(e.name for e in os.scandir(directory) if e.name.endswith(".json"))
    except OSError as error:
        raise EvaluationError(f"unreadable results: {type(error).__name__}") from None
    if not names or len(names) > MAX_RESULT_FILES:
        raise EvaluationError(
            f"the results directory holds {len(names)} .json files; 1 to {MAX_RESULT_FILES} are read"
        )
    files, rows, malformed, total = [], [], [], 0
    for name in names:
        path = directory / name
        try:
            info = os.lstat(path)
            if not stat.S_ISREG(info.st_mode):
                raise EvaluationError(f"results file {name} is not a regular file")
            total += info.st_size
            if total > MAX_RESULT_BYTES:
                raise EvaluationError(f"the results exceed {MAX_RESULT_BYTES} bytes")
            with open(path, "rb") as handle:
                data = handle.read(info.st_size + 1)
            if len(data) != info.st_size:
                raise EvaluationError(f"results file {name} changed while it was read")
            parsed = decode(data)
        except OSError as error:
            raise EvaluationError(
                f"unreadable results file {name}: {type(error).__name__}"
            ) from None
        except SchemaError as error:  # names the field, never a value
            raise EvaluationError(f"results file {name} is refused: {error}") from None
        except (ValueError, RecursionError):
            raise EvaluationError(f"results file {name} is not JSON") from None
        items = parsed if isinstance(parsed, list) else [parsed]
        if not all(isinstance(item, dict) for item in items):
            raise EvaluationError(f"results file {name} is not a JSON object or a list of them")
        for number, item in enumerate(items, 1):
            row, problem = _row(item)
            if row is not None:
                rows.append(row)
                continue
            identifier = item.get("id")
            identifier = identifier[:200] if isinstance(identifier, str) else None
            identifier = identifier if _storable(identifier) else None
            malformed.append({"file": name, "row": number, "id": identifier, "problem": problem})
        files.append({"name": name, "sha256": _sha(data), "rows": len(items)})
    return files, rows, malformed


def _result_sets(root, check, plan_sha256):
    """Every stored result set of the job, in order, each with its ``sha256``; EvaluationError if
    one is unreadable, out of sequence, does not follow the one before it or is of another
    freeze or plan, or if a row of one is not a row ``record`` stores for this freeze and
    plan."""
    try:
        found = records.result_sets(root)
    except (OSError, ValueError) as error:
        raise EvaluationError(f"stored result set {error}") from None
    for document in found:
        name = document["name"]
        if document.get("freeze_digest") != check["digest"]:
            raise EvaluationError(f"stored result set {name} belongs to another freeze")
        if document.get("plan_sha256") != plan_sha256:
            raise EvaluationError(
                f"stored result set {name} was recorded under another plan: the plan changed "
                "after results were recorded"
            )
        for number, item in enumerate(document["rows"], 1):
            problem = _stored_problem(item, check["digest"], plan_sha256)
            if problem:
                raise EvaluationError(
                    f"stored result set {name}: row {number}: {problem}: it is not a row that was "
                    "recorded"
                )
    return found


def _stored_problem(item, freeze_digest, plan_sha256):
    """Why a stored row is not one ``record`` stores for this freeze and plan; None if it is."""
    if not isinstance(item, dict):
        return "not an object"
    row, problem = _row(item)
    if row is None:
        return problem
    if row != item:
        return "it holds a field no result row holds"
    if row.get("freeze_digest") != freeze_digest:
        return "it belongs to another freeze"
    if row.get("plan_sha256") != plan_sha256:
        return "it was produced under another plan"
    return None


def _assess(root, check, job, planned, result_set, *, replay, identity, replayed):
    """``{reasons, by_id, kernel_match, baseline_kernel_match}`` of one stored result set, with
    every gap of ``_evaluate``, the rows that were not read and the kernel match of both sides."""
    found = _evaluate(root, planned, check, result_set["rows"])
    reasons = list(found["reasons"])
    if result_set["malformed"]:
        reasons.append(f"{result_set['malformed']} malformed result rows were not read")
        for item in result_set["malformed_rows"]:
            identifier = f" ({item['id']})" if item["id"] else ""
            reasons.append(
                f"malformed result row {item['row']} of {item['file']}{identifier}: "
                f"{item['problem']}"
            )
    match = kernel_match(
        root,
        check,
        job,
        planned,
        found["by_id"],
        replay=replay,
        identity=identity,
        replayed=replayed,
    )
    if match["status"] != "ok":
        reasons.append(f"kernel match: {match['status']}")
    baseline = baseline_kernel_match(check, job, planned, found["by_id"], replayed=replayed)
    if baseline["status"] != "ok":
        reasons.append(f"baseline kernel match: {baseline['status']}")
    return {
        "reasons": reasons,
        "by_id": found["by_id"],
        "kernel_match": match,
        "baseline_kernel_match": baseline,
    }


def _evaluate(root, planned, check, rows):
    """``{reasons, by_id}`` of one result set against the plan, with every gap in the evidence
    and the record of each planned step that has exactly one. A launched UID is needed on both
    sides. It must be a kernel of the entry's own frozen library on the zero-shot side, and no
    frozen kernel on the baseline side."""
    steps = planned["steps"]
    proof = steps["library_load_proof"]
    expected = [entry["id"] for entry in steps["timing"]] + [proof["id"]]
    grouped = {}
    for row in rows:
        grouped.setdefault(row["id"], []).append(row)
    reasons, by_id = [], {}
    for identifier in sorted(set(grouped) - set(expected)):
        reasons.append(f"unexpected result: {identifier[:200]}")
    for identifier in expected:
        got = grouped.get(identifier) or []
        if not got:
            reasons.append(f"no result for {identifier}")
        elif len(got) > 1:
            reasons.append(f"duplicate result: {identifier} ({len(got)} records)")
        else:
            by_id[identifier] = got[0]
    published = {(i["type"], i["layout"]): i for i in check["published"]}
    frozen = {pair: set(item["solution_uids"]) for pair, item in published.items()}
    every = set().union(*frozen.values()) if frozen else set()
    for entry in steps["timing"]:
        row = by_id.get(entry["id"])
        if row is None:
            continue
        if row.get("options") != entry["options"]:
            reasons.append(f"the command differs from the planned one: {entry['id']}")
        if _time(row) is None:
            reasons.append(f"no time reported: {entry['id']}")
        reasons += _captured(root, published, entry, row, planned.get(REQUEST_CAPTURE))
        uid = row.get("solution_uid")
        if not freeze_module.is_uid(uid):
            reasons.append(f"no SolutionUID reported: {entry['id']}")
        elif entry["side"] != SIDES[0]:
            if uid in every:
                reasons.append(
                    f"the baseline ran a kernel of the built library (SolutionUID {uid}): "
                    f"{entry['id']}"
                )
        elif uid not in frozen.get((entry["type"], entry["layout"]), ()):
            reasons.append(f"SolutionUID {uid} is not a kernel of this library: {entry['id']}")
    row = by_id.get(proof["id"])
    listed = {line.split("  ")[0] for line in proof["libraries"]}
    if row is not None and not listed <= set(row.get("loaded_sha256") or []):
        reasons.append("library-load proof: not every frozen library was loaded")
    return {"reasons": reasons, "by_id": by_id}


def _captured(root, published, entry, row, required):
    """Reasons a timing result's captured request is absent or is not the planned request.

    A row may carry ``request``, fields of the request the client reported. Each given field
    must equal the planned one; with a ``request_capture`` setting it must be given.
    """
    reported = row.get("request")
    if reported is None:
        return [f"no request reported: {entry['id']}"] if required else []
    try:
        planned = _request(root, published, entry)[1]
    except Exception as error:  # noqa: BLE001 - no catalog: the request cannot be compared
        return [f"request not compared: {entry['id']}: {type(error).__name__}"]
    return [
        f"request mismatch: {entry['id']}: {str(field)[:40]} launched {str(value)[:40]}, planned "
        f"{planned.get(field, 'no such field')}"
        for field, value in sorted(reported.items(), key=lambda item: str(item[0]))
        if field not in planned or planned[field] != value
    ]


def _time(row):
    value = (row or {}).get("time_us")
    return value if type(value) in (int, float) and math.isfinite(value) and value > 0 else None


def _speedups(planned, by_id, sample):
    """The planned cases of a sample and baseline/zero-shot time of those measured on both
    sides, as ``(cases, ratios)``."""
    sides = {}
    for entry in planned["steps"]["timing"]:
        if entry["sample"] == sample:
            sides.setdefault(entry["case"], {})[entry["side"]] = _time(by_id.get(entry["id"]))
    ratios = [
        found[SIDES[1]] / found[SIDES[0]]
        for found in sides.values()
        if found.get(SIDES[0]) and found.get(SIDES[1])
    ]
    # two finite times can still divide to zero or infinity, which is no measurement
    return len(sides), [ratio for ratio in ratios if math.isfinite(ratio) and ratio > 0]


def _summary(cases, ratios):
    if not ratios:
        return {"cases": cases, "measured": 0}
    return {
        "cases": cases,
        "measured": len(ratios),
        "min_speedup": min(ratios),
        "min_geomean_speedup": math.exp(sum(math.log(r) for r in ratios) / len(ratios)),
        "max_slower_fraction": sum(r < 1 for r in ratios) / len(ratios),
    }


def _condition_summaries(planned, by_id):
    """``{condition: summary}`` of the cases timed under each run-time condition."""
    sides = {}
    for entry in planned["steps"]["timing"]:
        if entry.get("condition"):
            cases = sides.setdefault(entry["condition"], {})
            cases.setdefault(entry["case"], {})[entry["side"]] = _time(by_id.get(entry["id"]))
    out = {}
    for name, cases in sorted(sides.items()):
        ratios = [
            found[SIDES[1]] / found[SIDES[0]]
            for found in cases.values()
            if found.get(SIDES[0]) and found.get(SIDES[1])
        ]
        out[name] = _summary(len(cases), [r for r in ratios if math.isfinite(r) and r > 0])
    return out


def speedup_by_batch_bucket(planned, by_id, sample=challenge_module.FRESH):
    """``{batch bucket: summary}`` of the cases of a sample, grouped by the bucket of their
    batch count (``shapes.batch_bucket``), with every bucket named. The summaries are those
    of ``speedup``, which holds the same cases as one group. A report reads this beside it,
    and it is no part of the stored summary."""
    from . import shapes

    sides = {name: {} for name in shapes.BATCH_BUCKETS}
    for entry in planned["steps"]["timing"]:
        if entry["sample"] == sample:
            bucket = shapes.batch_bucket(_case_fields(entry)[2]["batch"])
            sides[bucket].setdefault(entry["case"], {})[entry["side"]] = _time(
                by_id.get(entry["id"])
            )
    out = {}
    for name, cases in sides.items():
        ratios = [
            found[SIDES[1]] / found[SIDES[0]]
            for found in cases.values()
            if found.get(SIDES[0]) and found.get(SIDES[1])
        ]
        out[name] = _summary(len(cases), [r for r in ratios if math.isfinite(r) and r > 0])
    return out


def speedup(planned, by_id):
    """Each of the plan's acceptance criteria against the paired measurements of the fresh
    cases, as ``pass``, ``fail``, or ``unavailable`` while a fresh case lacks a measurement on a
    side. The cases of the known failing sizes (``challenge``) and the cases under a run-time
    condition are summarized apart and never enter a criterion."""
    measured = _summary(*_speedups(planned, by_id, challenge_module.FRESH))
    result = {
        "fresh": measured,
        "known_failing_sizes": _summary(*_speedups(planned, by_id, challenge_module.KNOWN_FAILING)),
        "conditions": _condition_summaries(planned, by_id),
        "criteria": None,
        "passes": None,
    }
    if not planned.get("acceptance_criteria"):
        return result
    complete = measured["cases"] > 0 and measured["measured"] == measured["cases"]
    criteria = {}
    criteria_document = planned["acceptance_criteria"]["document"]
    for name, required in criteria_document["criteria"].items():
        if not complete:
            status = "unavailable"
        elif name == "max_slower_fraction":
            status = "pass" if measured[name] <= required else "fail"
        else:
            status = "pass" if measured[name] >= required else "fail"
        criteria[name] = {
            "required": required,
            "measured": measured.get(name),
            "status": status,
            "over": CRITERIA[name],
        }
    result["criteria"] = criteria
    result["passes"] = all(item["status"] == "pass" for item in criteria.values())
    return result


def review(
    job_dir,
    *,
    plan_sha256=None,
    result_set_sha256=None,
    freeze_digest=None,
    replay=None,
    identity=None,
):
    """The evaluation of a frozen job, re-derived from its plan and the stored result sets; what
    ``record`` writes and the acceptance check reads. The latest result set is the one evaluated
    (``result_set``, ``result_set_sha256``); every result set is listed with its sha256, its
    status and its count of gaps. EvaluationError if the freeze, the plan or a result set does
    not hold, ``plan_sha256`` is not the plan's, ``result_set_sha256`` (what ``record``
    returned) is not the sha256 of the latest result set, the one evaluated, or
    ``freeze_digest`` (the digest the build issued) is not the freeze's."""
    root, check = _verified(job_dir, freeze_digest)
    with records.locked(root, shared=True):
        return _derive(root, check, plan_sha256, result_set_sha256, replay, identity)


def _derive(root, check, plan_sha256, result_set_sha256, replay, identity):
    """``review`` of a verified freeze; the caller holds the lock."""
    planned, digest = check_plan(root, check, plan_sha256)
    result_sets = _result_sets(root, check, digest)
    if not result_sets:
        raise EvaluationError("no recorded results (kintsugi_record_evaluation)")
    _latest(result_sets, result_set_sha256)
    job = _job(root)
    replayed = {}  # the replay depends on the plan alone, so one run serves every result set
    evaluated = [
        _assess(
            root,
            check,
            job,
            planned,
            result_set,
            replay=replay,
            identity=identity,
            replayed=replayed,
        )
        for result_set in result_sets
    ]
    latest = evaluated[-1]
    reasons, match = latest["reasons"], latest["kernel_match"]
    baseline = latest["baseline_kernel_match"]
    return {
        "schema": RESULTS_SCHEMA,
        "evaluation_only": True,
        "freeze_digest": check["digest"],
        "plan_sha256": digest,
        "label": planned["label"],
        "methodology": methodology_module.summary(planned["methodology"]),
        "status": PASSED if not reasons else FAILED,
        "reasons": reasons[:MAX_REASONS],
        "reason_count": len(reasons),
        "result_sets": [
            {
                "result_set": index,
                "sha256": result_set["sha256"],
                "rows": len(result_set["rows"]),
                "files": result_set["files"],
                "status": PASSED if not found["reasons"] else FAILED,
                "reasons": len(found["reasons"]),
                "malformed": result_set["malformed"],
                "kernel_match": found["kernel_match"]["status"],
            }
            for index, (result_set, found) in enumerate(zip(result_sets, evaluated), 1)
        ],
        "result_set": len(result_sets),
        "result_set_sha256": result_sets[-1]["sha256"],
        "results": len(result_sets[-1]["rows"]),
        "kernel_match": match,
        "baseline_kernel_match": baseline,
        "speedup": speedup(planned, latest["by_id"]),
    }


def same_summary(root, stored, derived):
    """Whether the stored ``results.json`` of the job in ``root`` is the summary ``derived``
    (``review``), equal and whole. There is one exception. Where the result set it evaluates
    was stored under earlier names, the summary was written with them too and holds sentences
    of that time. A summary of an earlier schema is then compared under today's names
    (``names``), without its reasons and its methodology."""
    if stored == derived:
        return True
    try:
        latest = records.result_sets(root)[-1]
    except (OSError, ValueError, IndexError):
        return False
    if not latest["earlier"] or not names.written_earlier("results", stored):
        return False
    current = names.current("results", stored)
    sentences = ("reasons", "methodology")
    return all(
        current.get(key) == derived.get(key)
        for key in set(current) | set(derived)
        if key not in sentences
    )


def _recorded(result_sets, result_set_sha256):
    """EvaluationError unless ``result_set_sha256`` is None or the sha256 of a stored result set,
    so the history a new result set is appended to still holds the one the caller recorded."""
    if result_set_sha256 is not None and result_set_sha256 not in {
        i["sha256"] for i in result_sets
    }:
        raise EvaluationError(
            "no stored result set has this result_set_sha256: a result set was changed or removed "
            "after it was recorded"
        )


def _latest(result_sets, result_set_sha256):
    """EvaluationError unless ``result_set_sha256`` is None or the sha256 of the latest result
    set. The evaluation is of that result set, so a result set recorded after the caller's is
    another evaluation."""
    _recorded(result_sets, result_set_sha256)
    if result_set_sha256 is not None and result_set_sha256 != result_sets[-1]["sha256"]:
        raise EvaluationError(
            "the latest stored result set is not the one recorded under this result_set_sha256: "
            f"result set {len(result_sets)} was recorded after it"
        )


def record(
    job_dir,
    results_dir,
    *,
    plan_sha256,
    result_set_sha256=None,
    freeze_digest=None,
    replay=None,
    identity=None,
):
    """Store the results of a GPU run as the job's next result set and write
    ``evaluation/results.json`` (``review``), the summary of that result set, whatever other
    call runs at the same time. ``plan_sha256`` is what ``plan`` returned; every row must
    carry it and the freeze digest. ``result_set_sha256`` is what an earlier ``record``
    returned, if the caller kept it, and ``freeze_digest`` is the digest the build issued.
    EvaluationError if refused, and nothing is stored. The summary is of the bytes this call
    stored. If the stored result set is not those bytes, nothing is reported or published."""
    root, check = _verified(job_dir, freeze_digest)
    with records.locked(root):
        return _store(root, check, results_dir, plan_sha256, result_set_sha256, replay, identity)


def _store(root, check, results_dir, plan_sha256, result_set_sha256, replay, identity):
    """``record`` of a verified freeze; the caller holds the lock."""
    _, digest = check_plan(root, check, plan_sha256)
    if plan_sha256 != digest:
        raise EvaluationError("the plan is not the one issued under this plan_sha256")
    earlier = _result_sets(root, check, digest)
    _recorded(earlier, result_set_sha256)
    files, rows, malformed = _read_results(results_dir)
    foreign = sum(row.get("freeze_digest") != check["digest"] for row in rows)
    if foreign:
        raise EvaluationError(f"results for another freeze: {foreign} of {len(rows)} rows")
    unbound = sum(row.get("plan_sha256") != digest for row in rows)
    if unbound:
        raise EvaluationError(
            f"results not produced under this plan: {unbound} of {len(rows)} rows carry no or "
            "another plan_sha256"
        )
    document = {
        "freeze_digest": check["digest"],
        "plan_sha256": digest,
        "files": files,
        "malformed": len(malformed),
        "malformed_rows": malformed[:MAX_MALFORMED],
        "rows": rows,
    }
    try:
        number, stored = records.append(root, document, earlier)
    except FileExistsError:
        raise EvaluationError(
            "another result set was recorded at the same time: record again"
        ) from None
    except ValueError as error:  # a file name that is not valid Unicode
        raise EvaluationError(f"the results cannot be stored: {type(error).__name__}") from None
    # Held to the bytes just written. A file replaced by a writer that ignores the lock is
    # not this call's result set.
    result = _derive(root, check, digest, stored, replay, identity)
    if (result["result_set"], result["result_set_sha256"]) != (number, stored):
        raise EvaluationError("the stored result set is not the one this call recorded")
    atomic_write(
        root / DIRECTORY / "results.json",
        (json.dumps(result, indent=1) + "\n").encode(),
        overwrite=True,
    )
    return result


# --- kernel match ----------------------------------------------------------------------------


def scorer_identity():
    """sha256 of the scorer module a replay in this process ranks with."""
    from . import provenance, scoring

    _, path = scoring.native_module()
    return provenance.sha256_file(path)


# A CPU replay of the baseline library's dispatch, ``(arch, (type, layout), shapes) -> UIDs``.
# It is None because Kintsugi has no model of a baseline's library families and their precedence.
predict_baseline = None


def _reported_units(scorer):
    """The CU count HIP reports for the scorer's device, or None where it is not known.

    A record of device properties states it. Any other record states Origami's count, which
    Origami's own ratio converts (``reported_units`` of TensileLite's ``automatic``).
    """
    device = scorer.profile.device
    if device.get("kind") == "properties":
        return device.get("multiProcessorCount")
    try:
        from tensilelite.Kintsugi.automatic import reported_units
    except ImportError:
        return None
    return reported_units(scorer.arch, scorer.compute_units)


def predict(arch, logic_file, shapes, profile=None):
    """UIDs the runtime's Origami dispatch picks from a frozen library at ``shapes`` (CPU),
    each the first kernel of ``origami::rank_configs``' own order that the selection filter
    admits.

    ``profile`` is the device and launch policy the job recorded (``scoring.Profile.snapshot``);
    without it the scorer resolves them from the current settings.

    A shape that states request fields (``models.REQUEST_FIELDS``) is admitted as stated; the
    ranking reads the sizes only. A shape whose admission the size model cannot decide
    (``models.ReplayUnavailable``) gets ``{"unavailable": reason}`` instead of a UID.
    """
    import numpy
    import yaml

    from .. import models
    from . import launch, oracle, scoring

    library = yaml.load(Path(logic_file).read_bytes(), Loader=yaml.CSafeLoader)
    problem = library["ProblemType"]
    solutions = [oracle.stored_solution(library, i) for i in range(len(library["Solutions"]))]
    scorer = scoring.RuntimeScorer(arch, problem, snapshot=profile)
    sizes = [{axis: shape[axis] for axis in ("m", "n", "k", "batch")} for shape in shapes]
    # An automatic split is resolved at the count HIP reports for the scorer's device.
    units = _reported_units(scorer)
    stated = [dict(shape, compute_units=units) for shape in shapes]
    undecided = {}
    try:
        admitted = scorer.admits(solutions, stated)
    except models.ReplayUnavailable:
        columns = []
        for index, shape in enumerate(stated):
            try:
                columns.append(scorer.admits(solutions, [shape]))
            except models.ReplayUnavailable as error:
                undecided[index] = str(error)
                columns.append(numpy.zeros((len(solutions), 1), dtype=bool))
        admitted = numpy.concatenate(columns, axis=1)
    # What the host selects. Under uniform summation order it passes over a launch it refuses.
    selectable, _ = launch.apply(admitted, solutions, sizes, launch.record(arch, scorer))
    picks = []
    for column, size in enumerate(sizes):
        if column in undecided:
            picks.append({"unavailable": undecided[column]})
            continue
        order = scorer.native_order(solutions, size)
        pick = next((index for index in order if selectable[index, column]), None)
        picks.append(None if pick is None else solutions[pick]["SolutionUID"])
    return picks


def recorded_replay(job):
    """``predict`` on the device and launch policy the job recorded, when it recorded one."""
    recorded = (job.get("options") or {}).get("profile")
    return functools.partial(predict, profile=recorded) if recorded else predict


def kernel_match(root, check, job, planned, by_id, *, replay=None, identity=None, replayed=None):
    """Agreement of the launched UID with the CPU replay over every planned zero-shot timing
    case; fail closed. The replay's pick at a case's size, under the request its command makes
    the client issue, is the planned kernel. A case without a launched UID is not an
    agreement; a replay by another scorer module than the frozen job's, one that returns too
    few predictions or one that cannot decide a case is ``unavailable``. ``replayed`` keeps
    the scorer identity and the predictions between calls on one plan."""
    from . import conditions as conditions_module

    replay, identity = replay or recorded_replay(job), identity or scorer_identity
    replayed = {} if replayed is None else replayed
    published = {(item["type"], item["layout"]): item for item in check["published"]}
    files = {pair: root / item["file"] for pair, item in published.items()}
    cases, total = {}, 0
    try:
        for entry in planned["steps"]["timing"]:
            if entry["side"] != SIDES[0]:
                continue
            total += 1
            size, request = _request(root, published, entry)
            uid = (by_id.get(entry["id"]) or {}).get("solution_uid")
            cases.setdefault((entry["type"], entry["layout"]), []).append(
                (
                    {**size, **conditions_module.replay_fields(request)},
                    uid if freeze_module.is_uid(uid) else None,
                )
            )
    except Exception as error:  # noqa: BLE001 - no catalog, no planned request: not a pass
        return {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"[:400]}
    if not total:
        return {"status": "unavailable", "reason": "no planned zero-shot timing case"}
    agree, unlaunched, mismatches, undecided = 0, 0, [], []
    try:
        if "module" not in replayed:
            replayed["module"] = identity()
        module = replayed["module"]
        frozen = ((job.get("provenance") or {}).get("scorer") or {}).get("module_sha256")
        if module != frozen:
            return {
                "status": "unavailable",
                "reason": "the replay's scorer module is not the one the frozen job recorded",
            }
        for pair, items in sorted(cases.items()):
            if pair not in replayed:
                shapes = [shape for shape, _ in items]
                replayed[pair] = list(replay(job["arch"], files[pair], shapes))
            predicted = replayed[pair]
            if len(predicted) != len(items):
                return {
                    "status": "unavailable",
                    "reason": f"the replay returned {len(predicted)} of {len(items)} predictions",
                }
            for (shape, launched), guess in zip(items, predicted):
                if isinstance(guess, dict):
                    undecided.append(
                        {"pair": list(pair), **shape, "reason": guess.get("unavailable")}
                    )
                elif launched is None:
                    unlaunched += 1
                elif guess == launched:
                    agree += 1
                else:
                    mismatches.append(
                        {"pair": list(pair), **shape, "launched": launched, "predicted": guess}
                    )
    except Exception as error:  # noqa: BLE001 - an unavailable scorer is a failed check
        return {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"[:400]}
    found = {
        "status": "ok" if agree == total else "mismatch",
        "agree": agree,
        "cases": total,
        "unlaunched": unlaunched,
        "mismatches": mismatches[:200],
        "scorer_module_sha256": module,
    }
    if undecided and not mismatches and not unlaunched:
        found["status"] = "unavailable"
    if undecided:
        found.update(
            reason=f"{len(undecided)} cases have no replay: {undecided[0]['reason']}"[:400],
            undecided=undecided[:50],
        )
    return found


def baseline_kernel_match(check, job, planned, by_id, *, replay=None, replayed=None):
    """Agreement of the UID each baseline timing case launched with a replay of the baseline
    library's dispatch; fail closed. ``replay`` is ``(arch, (type, layout), shapes) -> UIDs``
    (default ``predict_baseline``). Kintsugi models no baseline's library families and their
    precedence, so without a replay this is ``unavailable``, which is not a pass. ``replayed``
    keeps the predictions between calls on one plan."""
    replay = replay or predict_baseline
    replayed = {} if replayed is None else replayed
    cases = {}
    for entry in planned["steps"]["timing"]:
        if entry["side"] == SIDES[1]:
            uid = (by_id.get(entry["id"]) or {}).get("solution_uid")
            cases.setdefault((entry["type"], entry["layout"]), []).append(
                (_case_fields(entry)[2], uid if freeze_module.is_uid(uid) else None)
            )
    total = sum(len(items) for items in cases.values())
    if not total:
        return {"status": "unavailable", "reason": "no planned baseline timing case"}
    if replay is None:
        return {
            "status": "unavailable",
            "reason": "no CPU replay of the baseline library's dispatch: its library families "
            "and their precedence are not modelled",
            "cases": total,
        }
    agree, unlaunched, mismatches = 0, 0, []
    try:
        for pair, items in sorted(cases.items()):
            if ("baseline", pair) not in replayed:
                shapes = [shape for shape, _ in items]
                replayed["baseline", pair] = list(replay(job["arch"], pair, shapes))
            predicted = replayed["baseline", pair]
            if len(predicted) != len(items):
                return {
                    "status": "unavailable",
                    "reason": f"the replay returned {len(predicted)} of {len(items)} predictions",
                }
            for (shape, launched), guess in zip(items, predicted):
                if launched is None:
                    unlaunched += 1
                elif guess == launched:
                    agree += 1
                else:
                    mismatches.append(
                        {"pair": list(pair), **shape, "launched": launched, "predicted": guess}
                    )
    except Exception as error:  # noqa: BLE001 - a replay that fails is a failed check
        return {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"[:400]}
    return {
        "status": "ok" if agree == total else "mismatch",
        "agree": agree,
        "cases": total,
        "unlaunched": unlaunched,
        "mismatches": mismatches[:200],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m kintsugi.advisor.zeroshot.evaluation",
        description="Plan the GPU evaluation of a frozen zero-shot job, record results, "
        "or print the methodology a plan would use.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("methodology", help="print the effective methodology and its source")
    make = sub.add_parser("plan")
    make.add_argument("dir")
    for command in (show, make):
        command.add_argument(
            "--methodology", help="a complete methodology (JSON) instead of the default"
        )
        command.add_argument(
            "--overrides", help="entries to change in the default methodology (JSON)"
        )
    make.add_argument("--bench-help", help="a capture of hipblaslt-bench --help")
    make.add_argument("--dataset")
    make.add_argument(
        "--acceptance-criteria", help="acceptance criteria to register with the plan (JSON)"
    )
    make.add_argument("--acknowledge", help="JSON list: the freeze's verdict reasons, verbatim")
    store = sub.add_parser("record")
    store.add_argument("dir")
    store.add_argument("results")
    store.add_argument(
        "--plan-sha256", required=True, help="the plan_sha256 the plan command printed"
    )
    args = parser.parse_args(argv)

    def load(option):
        # A file that is named holds an object, because null would read as "no file was named".
        path = getattr(args, option)
        return methodology_module.read(path, f"--{option}") if path else None

    try:
        if args.command == "methodology":
            layers = methodology_module.select(load("methodology"), load("overrides"))
            found = methodology_module.resolve(layers)
            check_methodology(found["document"])
            print(json.dumps(methodology_module.summary(found), indent=1))
            return 0
        if args.command == "plan":
            document = plan(
                args.dir,
                load("methodology"),
                overrides=load("overrides"),
                help_text=Path(args.bench_help).read_text() if args.bench_help else None,
                dataset=args.dataset,
                acknowledge=json.loads(args.acknowledge) if args.acknowledge else None,
                acceptance_criteria=(
                    json.loads(Path(args.acceptance_criteria).read_text())
                    if args.acceptance_criteria
                    else None
                ),
            )
            print(f"{document['label']} plan: {len(document['steps']['timing'])} timing commands")
            print(f"methodology: {document['methodology']['source']}")
            for reason in document["diagnostic_reasons"]:
                print(f"diagnostic: {reason}")
            print(f"plan_sha256 {document['plan_sha256']}")
            return 0
        document = record(args.dir, args.results, plan_sha256=args.plan_sha256)
    except (EvaluationError, OSError, ValueError) as error:
        print(f"evaluation: {error}", file=sys.stderr)
        return 1
    print(f"{document['status']}: " + "; ".join(document["reasons"][:20]))
    print(f"result set {document['result_set']} result_set_sha256 {document['result_set_sha256']}")
    return 0 if document["status"] == PASSED else 1


if __name__ == "__main__":
    sys.exit(main())
