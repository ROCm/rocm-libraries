# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Records written with earlier names, read under the current ones.

A frozen job is never rewritten, so a key or a value that was renamed stays on disk in its
old form. Whatever parses a job record, a library record, a freeze or an evaluation document
passes it through ``current`` and then uses the current names only, so no other module tests
for an old name. Writers write the current names.

A renaming is one rule, listed with the names of its subject (``SUBJECTS``) under the kind
of document it is found in (``KINDS``).

- ``(where, old key, new key)`` moves a key; it stays where the new key is already there.
- ``(where, key, {old value: new value})`` replaces a string value.

``where`` is a path from the top of the document. ``""`` is the document itself, ``a.b``
nested mappings, ``a[]`` every item of the list ``a`` and ``a{}`` every value of the mapping
``a``; a tuple of paths stands for each of them. Rules apply in order, subject by subject, so
a path uses the names that are current when its rule runs. Rename a section first, then what
is inside it. Free text (reasons, progress lines) is never rewritten.

A record that already has the current names must read as itself, however often it is read. So
at one place no rule may give a name that another rule takes away. Such a chain (``a`` to
``b``, ``b`` to ``c``) is refused, for keys and for the values of one key alike.

``earlier`` applies the rules of a kind backwards, giving what a document under the current
names was before its renamings. A reader that has to hold a stored document to exactly what
its writer published (``challenge.draw``) compares it with that form, so a document that
mixes the two spellings is neither.
"""

from __future__ import annotations

import copy
from pathlib import Path

ROWS = ("libraries[]", "mx_libraries[]")  # the summary rows of a job record

# The kinds of document. They are the record of a zero-shot job (zero-shot-job.json, which is also
# the result its MCP job returns), a library's record_<layout>.json, freeze.json, a file-read
# audit, the evaluation's plan, results, criteria and one stored result set, the evaluation sizes,
# and ``build``, the result of a build from the logic tree (one library, or a set with its
# ``data_types`` rows and ``libraries``). Nothing in the package reads a ``build`` back; the kind
# is for a caller that kept one. ``required_settings`` is no document of its own. It is the
# required settings of a request or of a record, as ``always_on.parse`` takes them.
KINDS = (
    "job",
    "library",
    "freeze",
    "audit",
    "plan",
    "results",
    "criteria",
    "result_set",
    "sizes",
    "build",
    "required_settings",
)

# Verdicts, outcomes and job states.
_STATUS = {"complete": "checks_passed", "incomplete": "checks_failed"}
_OUTCOME = {
    "accepted": "built",
    "unchecked": "written_not_loaded",
    "withdrawn: library-free audit missing or failed": "withdrawn: file-read audit missing or failed",
}
_STOP = {"certificate passes": "round check passed"}
# Where a build from the logic tree states an outcome and the loader's verdict, that is the result,
# each library and each row of a set, and the attempts of each.
_BUILDS = (
    "",
    "attempts[]",
    "libraries[]",
    "libraries[].attempts[]",
    "data_types[]",
    "data_types[].attempts[]",
)
VERDICTS = {
    "job": (
        ("verdict", "status", _STATUS),
        ("", "outcome", {"accepted": "built"}),
        (ROWS, "outcome", _OUTCOME),
        (ROWS, "certificate_passes", "selection_check_passed"),
        (ROWS, "validation", "loader_check"),
        ("per_type{}", "accepted", "built"),
        ("per_type{}", "certified", "selection_checks_passed"),
        ("per_type{}", "mx_accepted", "mx_built"),
        # the outcome of a library, as the coverage check repeats it for what it misses
        (
            ("coverage.uncovered[]", "coverage.forms.uncovered[]", "coverage.mx.uncovered[]"),
            "outcome",
            _OUTCOME,
        ),
    ),
    "library": (
        ("", "outcome", _OUTCOME),
        ("", "certificate", "selection_check"),
        ("", "validation", "loader_check"),
        ("selection_check", "stop", _STOP),
        ("rounds[]", "stop", _STOP),
        ("rounds[]", "certificate_reasons", "selection_check_reasons"),
    ),
    "freeze": (("verdict", "status", _STATUS),),
    "build": (
        (_BUILDS, "outcome", _OUTCOME),
        (_BUILDS, "validation", "loader_check"),  # of a row or an attempt, its status alone
    ),
}

# Where a build from the logic tree states its candidate kernels, its coverage and its
# coverage sizes, that is the result of one library and each library of a set. A row of a set
# (``data_types[]``) repeats some of them; a reply that asks holds the ``request``.
_CONTEXT = ("context", "libraries[].context")
_COVERAGE = ("coverage", "libraries[].coverage")
_DERIVED = ("coverage.after_derivation", "libraries[].coverage.after_derivation")
_COVERAGE_SIZES = ("coverage_sizes", "libraries[].coverage_sizes")
_REFERENCE = (*_COVERAGE, "data_types[]", "request")

# What the MCP server reports of itself and of a request.
# In the records these are how Origami ranks (its device profile, and whether it models the
# kernels of a problem type), the request a job seals, and the file-read audit of a build
# that reads no existing logic (the earlier name is the "library-free" audit; its files keep
# their names).
_MATCHES = {"reported": "matches_runtime"}  # the status of a device profile
_PROBES = ("provenance.scorer.probe", "origami_ranking")  # where a job holds its scorer probe
# The problem-type rows of a job, each row and the verdict of each of its layouts.
_PROBLEM_TYPES = (
    "served_types[]",
    "served_types[].layouts{}",
    "not_served[]",
    "not_served[].layouts{}",
)
# The settings a request requires, where the server seals them once more, in the effective
# request, in its stated constraints and in the scope's copy of those.
_REQUESTS = ("effective_request", "effective_request.constraints", "scope.constraints")
_REQUIRED_SETTINGS = tuple(f"{where}.required_settings" for where in _REQUESTS)
SERVER = {
    "job": (
        ((*ROWS, "per_type{}", *_PROBLEM_TYPES), "origami_scoreable", "ranked_by_origami"),
        ("", "zero_shot_native", "origami_ranking"),
        (_PROBES, "runtime_profile", "device_profile"),
        (tuple(f"{probe}.device_profile" for probe in _PROBES), "status", _MATCHES),
        ("effective_request", "certificate_targets", "limits"),
        (_REQUESTS, "always_on", "required_settings"),
        (_REQUIRED_SETTINGS, "in_process", "kernel_parameters"),
        (_REQUIRED_SETTINGS, "post_selection", "epilogue"),
        ("", "library_free", "file_read_audit"),
        ("file_read_audit", "all_library_free", "all_clean"),
        (ROWS, "library_free", "file_read_audit_clean"),
        ("provenance.server", "library_free", "no_existing_logic"),
        # A job merged from shares says of each what its session audit holds.
        ("shards.parts[].session", "library_free", "clean"),
    ),
    "library": (
        # A library of vector (MAC) kernels says so in a section of its record.
        ("", "origami_unscoreable", "not_ranked_by_origami"),
        ("", "library_free_audit", "file_read_audit"),
        ("file_read_audit", "library_free", "clean"),
        ("file_read_audit.helpers[].audit", "library_free", "clean"),  # what a helper sent
    ),
    # The freeze holds the job's provenance and scope again.
    "freeze": (
        ("provenance.scorer.probe", "runtime_profile", "device_profile"),
        ("provenance.scorer.probe.device_profile", "status", _MATCHES),
        ("scope.constraints", "always_on", "required_settings"),
        ("scope.constraints.required_settings", "in_process", "kernel_parameters"),
        ("scope.constraints.required_settings", "post_selection", "epilogue"),
        ("provenance.server", "library_free", "no_existing_logic"),
    ),
    # The audit a guard writes, of a worker, of a helper or of the session.
    "audit": (
        ("", "library_free", "clean"),
        ("", "schema", {"kintsugi.library-free-audit/1": "kintsugi.file-read-audit/1"}),
    ),
    # The candidate kernels of a build from the logic tree (earlier its pool) and what its
    # efficiencies are measured against (earlier its basis), wherever a result states them.
    "build": (
        ("", "pool_family", "candidate_logic_files"),  # the reply of kintsugi_find_logic
        ((*_CONTEXT, "data_types[]"), "pool_sources", "candidate_logic_files"),
        ((*_CONTEXT, "data_types[]"), "pool_kernels", "candidate_kernels"),
        (_CONTEXT, "pool_stream_k_kernels", "candidate_stream_k_kernels"),
        (_CONTEXT, "pool_notes", "candidate_notes"),
        ("ranking[].candidates[]", "pool_efficiency", "efficiency_vs_best_kernel"),
        (_REFERENCE, "basis", "efficiency_reference"),
        (_REFERENCE, "efficiency_reference", {"pool": "best_kernel"}),
        ((*_COVERAGE, "data_types[]"), "reference", {"whole pool": "all candidate kernels"}),
        (_COVERAGE, "sizes_unreachable_by_pool", "sizes_unreachable_by_candidates"),
        (_DERIVED, "unserved_by_pool", "unserved_by_candidates"),
        (
            _COVERAGE_SIZES,
            "small_or_irregular_outside_pool",
            "small_or_irregular_outside_candidates",
        ),
        (
            _COVERAGE_SIZES,
            "small_or_irregular_outside_pool_count",
            "small_or_irregular_outside_candidates_count",
        ),
    ),
}

# The end summary and the support table.
SUMMARY = {}

# The statistics of a library and the settings of its search.
_CHECK = ("certificate", "selection_check")  # a library's check, under either name of the section
_TYPES = ("served_types[]", "supported_types[]", "not_served[]", "not_supported[]")
_SIZES = tuple(
    f"rounds[].{name}[]"
    for name in ("worst_sizes", "uncovered_sizes", "unscored_sizes", "feedback_sizes")
)
_LIMITS = (
    ("worst", "worst_loss"),
    ("p95", "p95_loss"),
    ("flat", "min_gain"),
    ("hole_rounds", "extra_rounds"),
)
_SAMPLES = (("heldout", "unseen"), ("adversarial", "worst_case"))
_STRATA = {
    "heldout": "unseen",
    "validation": "routing",
    "adversarial": "worst_case",
    "adversarial-refine": "worst_case_local",
}
_ROUND = (
    ("frontier", "shortlist"),
    ("train_regret", "train_loss"),
    ("heldout_regret", "unseen_loss"),
    ("heldout_regimes", "unseen_regimes"),
    ("heldout_regimes_failing", "unseen_regimes_failing"),
    ("heldout_regret_best_member", "unseen_loss_best_member"),
    ("heldout_unserved_by_set", "unseen_unserved_by_set"),
    ("heldout_uncovered", "unseen_uncovered"),
    ("heldout_uncovered_examples", "unseen_uncovered_examples"),
    ("adversarial_unserved_by_set", "worst_case_unserved_by_set"),
    ("adversarial_unique_holes", "worst_case_distinct_sizes_above_limit"),
    ("adversarial_uncovered", "worst_case_uncovered"),
    ("adversarial_searched", "worst_case_searched"),
    ("adversarial_sizes", "worst_case_sizes"),
    ("adversarial_worst_regret", "worst_case_loss"),
    ("holes_above_target", "sizes_above_limit"),
    ("holes", "sizes_above_limit_by_sample"),
    ("worst_holes", "worst_sizes"),
    ("uncovered_holes", "uncovered_sizes"),
    ("unscored_holes", "unscored_sizes"),
    ("new_kernels_from_hole_search", "new_kernels_from_targeted_search"),
)
_CHECKED = (
    ("regret_of", "loss_of"),
    ("regret_reference", "loss_reference"),
    ("worst_target", "worst_loss_limit"),
    ("p95_target", "p95_loss_limit"),
    ("train_worst", "train_worst_loss"),
    ("train_p95", "train_p95_loss"),
    ("heldout_worst", "unseen_worst_loss"),
    ("heldout_p95", "unseen_p95_loss"),
    ("heldout_worst_best_member", "unseen_worst_loss_best_member"),
    ("adversarial_worst", "worst_case_loss"),
    ("residual_holes", "sizes_above_limit"),
    ("holes", "sizes_above_limit_by_sample"),
)


# The keys of what a request requires of every kernel of a build (``always_on``). The copies
# the MCP server writes of a request are read by ``SERVER``.
_REQUIRED = (("in_process", "kernel_parameters"), ("post_selection", "epilogue"))


def _below(paths, name):
    return tuple(f"{path}.{name}" for path in paths)


def _moved(where, pairs):
    return [(where, old, new) for old, new in pairs]


def _family(rows):
    """The kernel family of a problem type's row and of each layout's verdict in it."""
    both = (*rows, *_below(rows, "layouts{}"))
    return [(both, "seeding", "kernel_family"), (_below(both, "kernel_family"), "mode", "family")]


SEARCH = {
    "library": [
        ("", "targets", "limits"),
        *_moved("limits", _LIMITS),
        ("", "seeding", "kernel_family"),
        ("kernel_family", "mode", "family"),
        (("sizes", "sizes.splits"), "heldout", "unseen"),
        (("sizes", "sizes.splits"), "validation", "routing"),
        ("", "genes", "search_space"),
        ("search_space", "genes", "parameters"),
        ("search_space", "mode", "family"),
        (
            "search_space",
            "schema",
            {"kintsugi.zero-shot-genes/1": "kintsugi.zero-shot-search-space/1"},
        ),
        ("search_space.parameters{}", "seeded_at", "starting_values"),
        ("", "seed_legal", "starting_kernels_legal"),
        ("", "seed_refused", "starting_kernels_refused"),
        ("", "feature_seeds", "feature_starting_kernels"),
        ("", "narrow_seeds", "narrow_read_starting_kernels"),
        ("", "train_regret", "train_loss"),
        (("kernels[]", "withdrawn_by_loader[]"), "genome", "searched_parameters"),
        ("refine_trace[]", "fallback_validation", "fallback_at_routing_sizes"),
        ("refine_trace[].fallback_at_routing_sizes", "worst_regret", "worst_loss"),
        *_moved(
            ("refine_trace[].chosen", "refine_trace[].per_band_count[]"),
            (
                ("validation_mean", "routing_mean"),
                ("validation_worst_regret", "routing_worst_loss"),
            ),
        ),
        *_moved("rounds[]", _ROUND),
        *_moved("rounds[].missing_scores_by_split", _SAMPLES),
        (_SIZES, "regret", "loss"),
        ((*_SIZES, "train_loss.unservable_examples[]"), "stratum", _STRATA),
        *_moved(_CHECK, _CHECKED),
        *_moved(
            (*_below(_CHECK, "missing_scores_by_split"), *_below(_CHECK, "uncovered")), _SAMPLES
        ),
        *_moved(_below(_CHECK, "final_test"), (("worst", "worst_loss"), ("p95", "p95_loss"))),
        ("", "always_on", "required_settings"),
        *_moved("required_settings", _REQUIRED),
        ("required_settings", "post", "attachment"),
        ("required_settings", "pins_verified", "kernel_parameters_verified"),
    ],
    "job": [
        (ROWS, "mode", "kernel_family"),
        (ROWS, "genes", "search_space"),
        (ROWS, "heldout_worst_regret", "unseen_worst_loss"),
        (ROWS, "heldout_p95_regret", "unseen_p95_loss"),
        (ROWS, "adversarial_worst_regret", "worst_case_loss"),
        (ROWS, "residual_holes", "sizes_above_limit"),
        (_below(ROWS, "search"), "targets", "limits"),
        *_moved(_below(ROWS, "search.limits"), _LIMITS),
        (("provenance", "effective_request"), "certificate_targets", "limits"),
        ("options", "targets", "limits"),
        *_moved(("provenance.limits", "effective_request.limits", "options.limits"), _LIMITS),
        *_family(_TYPES),
        (("", "options", "provenance", *ROWS), "always_on", "required_settings"),
        *_moved(
            ("required_settings", *_below(("options", "provenance"), "required_settings")),
            _REQUIRED,
        ),
        (_below(ROWS, "required_settings"), "pins_verified", "kernel_parameters_verified"),
    ],
    "freeze": [
        ("provenance", "certificate_targets", "limits"),
        *_moved("provenance.limits", _LIMITS),
        ("provenance", "always_on", "required_settings"),
        *_moved("provenance.required_settings", _REQUIRED),
    ],
    # The evaluation sizes as one document, {"manifest": manifest.json, "sizes": sizes.json}.
    # Manifest schema 3 called the known failing sizes the sample "residual-hole", of stratum
    # "hole"; ``challenge.draw`` holds a set of that schema to the earlier form of its draw.
    "sizes": [
        ("manifest", "schema", {"kintsugi.challenge-manifest/3": "kintsugi.challenge-manifest/4"}),
        ("manifest", "residual_holes", "known_failing_sizes"),
        (("manifest.samples", "manifest.pairs{}"), "residual-hole", "known_failing"),
        (
            "manifest",
            "excluded",
            {
                "every size a search of the job gave its scorer, from each library's record: "
                "the splits, the probes, each round's adversarial sample and feedback, and the "
                "sizes a failed search had scored; a residual hole is never a fresh case": "every "
                "size a search of the job gave its scorer, from each library's record: the "
                "splits, the probes, each round's worst-case search sample and feedback, and "
                "the sizes a failed search had scored; a known failing size is never a fresh case"
            },
        ),
        ("sizes[]", "sample", {"residual-hole": "known_failing"}),
        ("sizes[]", "stratum", {"hole": "known_failing"}),
    ],
    # The sample of a timing case of the known failing sizes.
    "plan": [("steps.timing[]", "sample", {"residual-hole": "known_failing"})],
    # Their summary in results.json, beside the fresh sample's.
    "results": [("bar", "residual_holes", "known_failing_sizes")],
    "required_settings": _moved("", _REQUIRED),
}

# The evaluation's documents. A plan or a summary holds sentences too, which no rule rewrites.
# ``evaluation`` compares one that a rule changed without them (``evaluation.check_plan``).
_CRITERIA = ("schema", {"kintsugi.promotion-bar/1": "kintsugi.acceptance-criteria/1"})
_LABEL = ("label", {"promotion": "acceptance"})
EVALUATION = {
    "criteria": [("", *_CRITERIA)],
    "plan": [
        ("", "schema", {"kintsugi.eval-plan/3": "kintsugi.eval-plan/4"}),
        ("", *_LABEL),
        # The criteria document stays as it was registered, because the plan holds its sha256.
        ("", "gates", "acceptance_criteria"),
        ("", "challenge_sha256", "evaluation_sizes_sha256"),
        ("dataset", "isolation", "withheld_from_build"),
        ("conditions.libraries[].conditions[]", "unstated", "not_timed_because"),
    ],
    "results": [
        ("", "schema", {"kintsugi.eval-results/3": "kintsugi.eval-results/4"}),
        ("", *_LABEL),
        ("", "ingests", "result_sets"),
        (("", "result_sets[]"), "ingest", "result_set"),
        ("", "ingest_sha256", "result_set_sha256"),
        (("", "result_sets[]"), "parity", "kernel_match"),
        ("", "baseline_parity", "baseline_kernel_match"),
        ("", "bar", "speedup"),
        ("speedup", "residual_holes", "known_failing_sizes"),
        (("", "result_sets[]"), "status", _STATUS),
    ],
    "result_set": [
        ("", "schema", {"kintsugi.eval-ingest/2": "kintsugi.eval-result-set/1"}),
        ("", "ingest", "result_set"),
    ],
}

# A directory of a job that took another name, as {current path below the job directory:
# earlier path}. A job that holds the earlier one keeps it (``stored``).
PATHS = {"evaluation/result-sets": "evaluation/ingests"}

SUBJECTS = (VERDICTS, SERVER, SUMMARY, SEARCH, EVALUATION)  # {kind: rules}, applied in this order


def _mappings(node, path):
    """Every mapping at ``path`` below ``node``; none where the document has another shape."""
    if not path:
        if isinstance(node, dict):
            yield node
        return
    head, _, rest = path.partition(".")
    name, each = (head[:-2], head[-2:]) if head[-2:] in ("[]", "{}") else (head, "")
    child = node.get(name) if isinstance(node, dict) else None
    if each == "[]":
        children = child if isinstance(child, list) else ()
    elif each == "{}":
        children = list(child.values()) if isinstance(child, dict) else ()
    else:
        children = (child,)
    for item in children:
        yield from _mappings(item, rest)


def _apply(document, rule):
    where, key, new = rule
    for path in _places(where):
        for mapping in _mappings(document, path):
            if isinstance(new, dict):
                value = mapping.get(key)
                if isinstance(value, str) and value in new:
                    mapping[key] = new[value]
            elif key in mapping and new not in mapping:
                # In place, so that the key keeps its position among the others.
                items = [(new if name == key else name, value) for name, value in mapping.items()]
                mapping.clear()
                mapping.update(items)


_ATOMS = (str, int, float, bool, type(None))


def _copy(document):
    """A copy of a parsed JSON document, made without recursion, so a record nested deeper than
    the interpreter's stack is copied like any other. A container met twice is copied once.
    What JSON does not have is copied by ``copy.deepcopy``."""
    top, copies = [None], {}
    pending = [(document, top, 0)]
    while pending:
        value, holder, at = pending.pop()
        if isinstance(value, _ATOMS):
            holder[at] = value
        elif id(value) in copies:
            holder[at] = copies[id(value)]
        elif isinstance(value, dict):
            holder[at] = copies[id(value)] = found = dict.fromkeys(value)
            pending.extend((item, found, key) for key, item in value.items())
        elif isinstance(value, list):
            holder[at] = copies[id(value)] = found = [None] * len(value)
            pending.extend((item, found, index) for index, item in enumerate(value))
        else:
            holder[at] = copy.deepcopy(value)
    return top[0]


def _places(where):
    return (where,) if isinstance(where, str) else tuple(where)


def check(rules):
    """Raise ValueError for rules that could change a record on a second reading. That is, at
    one place, a key that one rule gives and another takes away, or a value of one key that
    one rule gives and another replaces."""
    taken, given = {}, {}
    for where, key, new in rules:
        for path in _places(where):
            if isinstance(new, dict):
                place, old_names, new_names = (path, key), set(new), set(new.values())
            else:
                place, old_names, new_names = path, {key}, {new}
            taken.setdefault(place, set()).update(old_names)
            given.setdefault(place, set()).update(new_names)
    for place, names_ in taken.items():
        chained = sorted(names_ & given[place])
        if chained:
            at = repr(place) if isinstance(place, str) else f"{place[0]!r}, values of {place[1]!r}"
            raise ValueError(
                f"the rules at {at} both give and take away {', '.join(chained)}: a second "
                "reading of a record would change it"
            )


def translate(document, rules):
    """A copy of ``document``, a mapping, with ``rules`` applied in order; nothing of the
    document is shared with it. Anything that is not a mapping is returned as it is, the
    same object; a part of the document that has another shape than a rule expects is left
    alone. ValueError for rules that ``check`` refuses."""
    check(rules)
    if not isinstance(document, dict):
        return document
    found = _copy(document)
    for rule in rules:
        _apply(found, rule)
    return found


def rules(kind):
    """The rules of ``kind`` (one of ``KINDS``), in the order they apply."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind of record {kind!r}; known: {', '.join(KINDS)}")
    return [rule for subject in SUBJECTS for rule in subject.get(kind, ())]


def current(kind, document):
    """``document``, a parsed record of ``kind`` (one of ``KINDS``), with the current keys and
    values (``translate`` with the rules of the kind). It is a copy that shares nothing with
    the document and is equal to it when it already has the current names."""
    return translate(document, rules(kind))


def _pairs(rule):
    """``(place, earlier name, current name)`` of each renaming a rule makes."""
    where, key, new = rule
    for path in _places(where):
        if isinstance(new, dict):
            yield from (((path, key), old, today) for old, today in new.items())
        else:
            yield path, key, new


def _undo(document, rule):
    where, key, new = rule
    back = {today: old for old, today in new.items()} if isinstance(new, dict) else None
    for path in _places(where):
        for mapping in _mappings(document, path):
            if back is not None:
                value = mapping.get(key)
                if isinstance(value, str) and value in back:
                    mapping[key] = back[value]
            elif new in mapping and key not in mapping:
                items = [(key if name == new else name, value) for name, value in mapping.items()]
                mapping.clear()
                mapping.update(items)


def earlier(kind, document):
    """``document``, a record of ``kind`` under the current names, as it was written before the
    renamings of its kind. It is a copy with every rule applied backwards, the last one first,
    so that ``current`` reads it as ``document`` again. Anything that is not a mapping is
    returned as it is. Raises ValueError if the rules give no one earlier form, that is, at
    one place, two keys, or two values of one key, that have one current name."""
    found = rules(kind)
    check(found)
    one = {}
    for rule in found:
        for place, old, today in _pairs(rule):
            if one.setdefault((place, today), old) != old:
                raise ValueError(
                    f"{today} at {place!r} was both {one[place, today]} and {old}: a record of "
                    f"kind {kind} has no one earlier form"
                )
    if not isinstance(document, dict):
        return document
    before = _copy(document)
    for rule in reversed(found):
        _undo(before, rule)
    return before


def written_earlier(kind, document):
    """Whether ``document`` states a schema id that a rule of ``kind`` replaces, which means it
    was written under earlier names. A reader that holds a record of the current schema to the
    current names translates only a record this is true of."""
    if not isinstance(document, dict):
        return False
    stated = {"schema": document.get("schema")}
    return current(kind, stated) != stated


def stored(root, relative):
    """The path of ``relative`` (a path of ``PATHS`` under its current name) in the job
    directory ``root``. Where the job holds the path of the earlier name and not the current
    one, it is that one. Raises ValueError if it holds both, since one of them would be passed
    over."""
    path = Path(root) / relative
    earlier = Path(root) / PATHS[Path(relative).as_posix()]
    if not earlier.exists():
        return path
    if path.exists():
        raise ValueError(f"the job holds both {PATHS[Path(relative).as_posix()]} and {relative}")
    return earlier
