# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Re-stamp a model's recorded revisions -- an L1 model's `selector_revision`, any model's
`feature_semantics_revision` -- only with proof the change leaves what it measured valid, or,
as a last resort, with `--force --reason` when the model still loads.

The loader refuses any L1 model whose recorded `trained_against.selector_revision` is not the
build's exactly, so every edit to an engine's selector inputs expires its shipped models,
including edits that cannot change a prediction (a code object moved to another TOC key,
a dispatch entry renamed). Retraining for those wastes a collection; accepting them softly
at runtime would hide the edits that do matter. This tool is the middle road, offline and
auditable: it compares the selector document the model was trained under with the one this
build produces and rewrites the recorded revision only when a rule proves every change
irrelevant. Anything else is refused, with each change explained and what to do instead, in
order: retrain, teach this tool a rule, stop hashing the input, or `--force --reason`. The
runtime rule stays exact. The feature semantics axis (restamp_semantics.py) is judged in the
same run, and the model is written once, only when every axis that moved passes.

`--force --reason` re-stamps what is not proven harmless, recording `proof: "forced"`, the
reason and what was not proven, so the model loads again until it is retrained. It never
stamps a model the loader would still refuse: the descriptor provenance must hold and the
features signature must still hash to the model's `features_hash` under the build's
evaluator.

One rule set per kind of selector:

- `generic-untuned-v1`: every engine built from a Universal Engine Descriptor (FlyDSL, rocKE,
  any kernel-ingestor engine). Its document is engineSelectorDocument() (plugin SDK,
  MakeEngine.hpp), which the hip-kernel-provider census writes as
  `<build>/selector_revisions/<engine>.<arch>.selector.json`; the revision is the SHA-256 of
  the document, so this tool recomputes it. Proof `identity-preserving`: a kernel's or a
  launch's TOC key moved while its recorded code identity held (`toc-key-moved`), or a kernel
  kept its pack and its dispatch function while the dispatch entry's id changed
  (`dispatch-renamed`). The document records neither a pack's matchers nor an embedded
  source's bytes, so a kernel moved to another pack and an embedded source pointed at
  another file are refused: nothing in the documents shows the change harmless.
- `hkp-source-digest-v1`: an engine whose revision digests its own source files (ASM SDPA;
  AsmSdpaSelectorRevision.cmake writes `<build>/selector_revisions/ASM_SDPA_ENGINE.selector.json`).
  A changed code object, CSV, kernel source or codegen.py is refused; any other source change
  needs proof `measured-parity`: the engine's own L1 corpora at the two revisions agree per
  graph and no graph is newly served.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

from .features import (
    compute_features_hash,
    evaluator_feature_semantics_revision,
    resolve_feature_evaluator,
)
from .immediate import read_corpus, validate_binding, validate_model
from .provenance import (
    FEATURE_SEMANTICS_REVISION,
    ProvenanceError,
    compare_provenance,
    require_feature_semantics,
    validate_provenance,
)
from .ranking_metrics import is_valid_metric_value, ranking_metric

logger = logging.getLogger(__name__)

REPORT_SCHEMA = "uhd_gen.restamp_report/3"
SELECTOR_MEMBER = "selector_revision"
DEFAULT_THRESHOLDS = {
    "max_median_change": 0.03,
    "outlier_change": 0.10,
    "max_outlier_fraction": 0.05,
    "min_graphs": 30,
}
RECORD_MEMBER = "x-restamps"

GENERIC_KIND = "generic-untuned-v1"
NATIVE_KIND = "hkp-source-digest-v1"

#: How many examples each group of changes shows.
EXAMPLES = 3

#: Where the remedies the refusal suggests live, repository-relative.
TOOL = "projects/hipdnn/tools/uhd_gen/restamp.py"
TOOL_TESTS = "projects/hipdnn/tools/uhd_gen/tests/test_restamp.py"
UHD_PROCEDURE = "projects/hipdnn/tools/ai/skills/hipdnn-uhd"
GENERIC_HASHING = (
    "engineSelectorDocument() in "
    "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/ingestor/MakeEngine.hpp"
)
NATIVE_HASHING = (
    "the engine's input list (ASM SDPA: `_sources` in "
    "dnn-providers/hip-kernel-provider/src/engines/asm_sdpa_engine/"
    "AsmSdpaSelectorRevision.cmake)"
)

#: A native input that is a code object, a table or kernel source decides what the engine
#: runs; parity on a corpus cannot vouch for the shapes the corpus did not cover.
_NATIVE_HARD = (
    (
        re.compile(r"\.co$"),
        "code object changed",
        "the code object is the kernel itself",
    ),
    (
        re.compile(r"\.csv$"),
        "kernel configuration table changed",
        "the table decides which kernel serves which problem",
    ),
    (
        re.compile(r"(^|/)codegen\.py$"),
        "kernel table generator changed",
        "codegen.py turns the tables into the lookup the engine searches",
    ),
    (
        re.compile(r"\.hip$|(^|/)kernels/"),
        "kernel source changed",
        "kernel source is what runs on the GPU",
    ),
)

_WHY_CODE = "the code object is different, so the kernel itself may run faster or slower than measured"
_WHY_SYMBOL = "the symbol selects which function of the code object runs"
_WHY_UNPINNED = (
    "the document records no code identity for it, so whether the same code object runs "
    "cannot be told"
)
_WHY_RANKERS = (
    "an L2 ranker (the model that orders this engine's kernels) changed; the L1 measured "
    "the engine ranking with the old one. A retrained L2 always moves this revision: train "
    "the L1 after it"
)
#: Why a change to each engine-level input of a generic selector can move a measurement.
_ENGINE_SECTIONS = {
    "ued": "the engine's UED id or revision changed; a revision bump declares a change in "
    "what the engine is",
    "kmd": "the kernel metadata descriptor (KMD) changed its id or revision",
    "kmds": "a slot's kernel metadata descriptor (KMD) changed its id or revision, or the "
    "slots' KMDs changed order",
    "umd": "a matcher descriptor (UMD) changed its id or revision: it decides which graphs a "
    "kernel may serve",
    "matchers": "a matcher's native symbol changed: the code that decides which graphs a "
    "kernel serves",
    "graph_match": "the engine's graph_match symbol changed: the code that decides which "
    "graphs the engine serves",
    "knobs": "the knobs the engine tunes over changed",
    "rankers": _WHY_RANKERS,
    "shared_workspace": "the workspace the engine's slots share changed",
}
_SLOT_SECTIONS = {
    "knobs": "the knobs this slot tunes over changed",
    "rankers": _WHY_RANKERS,
}
#: Engine-level members handled kernel by kernel, or by the selector-kind check.
_STRUCTURAL = {"selector", "packs", "dispatches", "slots"}


class RestampError(ValueError):
    """An input that cannot be judged at all (as opposed to a change that is refused)."""


# --------------------------------------------------------------------------------------
# Selector documents
# --------------------------------------------------------------------------------------


@dataclass
class Dump:
    """One build's selector: its document and the revision that document hashes to."""

    path: Path
    #: The engine's registered name when the file records one (a native dump does).
    engine: str | None
    revision: str
    selector: dict
    #: Whether the recorded revision is its own document's hash; None when this tool
    #: computed the revision itself (a bare generic document records none).
    verified: bool | None


def _canonical(document) -> str:
    """The document as nlohmann::json::dump() writes it: sorted keys, no whitespace, UTF-8."""
    return json.dumps(
        document, separators=(",", ":"), sort_keys=True, ensure_ascii=False
    )


def generic_revision(document: dict) -> str:
    """engineSelectorRevision(): the kind and the SHA-256 of the document."""
    digest = hashlib.sha256(_canonical(document).encode("utf-8")).hexdigest()
    return f"{GENERIC_KIND}/{digest}"


def _digest_lines(inputs: dict) -> str:
    # hkp_source_digest sorts the input paths, not the finished lines; the two orders differ
    # when one path is a prefix of another (`a` vs `a.b`).
    return "".join(f"{name}:{inputs[name]}\n" for name in sorted(inputs))


def _consistent(revision: str, selector: dict) -> bool:
    """Whether a recorded revision is what its own document hashes to.

    The C++ and CMake serializers are authoritative, so a mismatch is a warning about the
    dump (stale, hand-edited, or a serializer this tool has drifted from), never a verdict.
    """
    kind = selector.get("selector")
    if kind == GENERIC_KIND:
        return revision == generic_revision(selector)
    if kind == NATIVE_KIND:
        inputs = selector.get("inputs")
        if not isinstance(inputs, dict) or not all(
            isinstance(value, str) for value in inputs.values()
        ):
            return False
        digest = hashlib.sha256(_digest_lines(inputs).encode()).hexdigest()[:16]
        return revision.endswith(f"/{digest}")
    return False


def load_dump(path: Path) -> Dump:
    """A selector document: engineSelectorDocument()'s object as the census writes it, or a
    dump wrapping one (`engine`, `selector_revision`, `selector`) as a native engine's is.
    """
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RestampError(f"cannot read selector document {path}: {error}") from error
    if isinstance(value, dict) and isinstance(value.get("selector"), dict):
        engine, revision = value.get("engine"), value.get("selector_revision")
        if not (isinstance(engine, str) and engine) or not (
            isinstance(revision, str) and revision
        ):
            raise RestampError(
                f"{path} wraps a selector but lacks a string `engine` or `selector_revision`"
            )
        return Dump(
            path,
            engine,
            revision,
            value["selector"],
            _consistent(revision, value["selector"]),
        )
    if isinstance(value, dict) and value.get("selector") == GENERIC_KIND:
        return Dump(path, None, generic_revision(value), value, None)
    raise RestampError(
        f"{path} is not a selector document. Expected either engineSelectorDocument()'s "
        f'object (`"selector": "{GENERIC_KIND}"`), which the hip-kernel-provider census '
        "writes as <build>/selector_revisions/<engine>.<arch>.selector.json, or a dump with "
        "`engine`, `selector_revision` and a `selector` object, as "
        "<build>/selector_revisions/ASM_SDPA_ENGINE.selector.json is"
    )


def _ued_id(selector: dict) -> str | None:
    ued = selector.get("ued")
    return ued.get("id") if isinstance(ued, dict) else None


def _engine_label(dump: Dump) -> str:
    if dump.engine:
        return dump.engine
    ued = _ued_id(dump.selector)
    # The census names the file <engine>.<arch>.selector.json.
    name = dump.path.name.split(".", 1)[0]
    return f"{name} (UED {ued})" if ued else name


# --------------------------------------------------------------------------------------
# What changed, and whether a rule can vouch for it
# --------------------------------------------------------------------------------------


@dataclass
class Change:
    """One difference between the documents, and the verdict on it."""

    scope: str
    #: What changed, worded the same for every instance so instances group.
    what: str
    restampable: bool
    why: str
    #: The rule that vouches for a restampable change.
    rule: str | None = None
    example: str | None = None


def _pointer_token(token) -> str:
    return str(token).replace("~", "~0").replace("/", "~1")


def _unescape(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _diff_paths(before, after, path: str, out: list[str]) -> None:
    """JSON pointers of the smallest differing nodes of two JSON values."""
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(before.keys() | after.keys()):
            child = f"{path}/{_pointer_token(key)}"
            if key in before and key in after:
                _diff_paths(before[key], after[key], child, out)
            else:
                out.append(child)
    elif isinstance(before, list) and isinstance(after, list):
        for index in range(max(len(before), len(after))):
            child = f"{path}/{index}"
            if index < len(before) and index < len(after):
                _diff_paths(before[index], after[index], child, out)
            else:
                out.append(child)
    elif type(before) is not type(after) or before != after:
        out.append(path)


_ABSENT = object()


def _at(value, pointer: str):
    for token in pointer.split("/")[1:]:
        token = _unescape(token)
        if isinstance(value, dict) and token in value:
            value = value[token]
        elif isinstance(value, list) and token.isdigit() and int(token) < len(value):
            value = value[int(token)]
        else:
            return _ABSENT
    return value


def _short(value, limit: int = 72) -> str:
    if value is _ABSENT:
        return "<absent>"
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _was_is(before, after, pointer: str) -> str:
    return f"{_short(_at(before, pointer))} -> {_short(_at(after, pointer))}"


def _section_changes(
    scope: str, before: dict, after: dict, sections: dict, structural: set
) -> list[Change]:
    """Every difference outside the kernels: each is an input no rule covers."""
    changes = []
    for key in sorted((before.keys() | after.keys()) - structural):
        if before.get(key, _ABSENT) == after.get(key, _ABSENT):
            continue
        why = sections.get(
            key,
            f"`{key}` is an input of the revision this tool has no rule for, so it cannot "
            "tell whether the change matters",
        )
        paths: list[str] = []
        _diff_paths(
            {key: before[key]} if key in before else {},
            {key: after[key]} if key in after else {},
            "",
            paths,
        )
        for pointer in paths:
            changes.append(
                Change(
                    scope,
                    f"`{key}` changed",
                    False,
                    why,
                    example=f"{pointer}: {_was_is(before, after, pointer)}",
                )
            )
    return changes


def _kernels(scope: dict, dispatches: dict) -> dict:
    """{kernel id: where it lives, its dispatch function and its entry} of one scope."""
    kernels = {}
    for pack_key, pack in (scope.get("packs") or {}).items():
        dispatch = pack.get("dispatch")
        for kernel_id, entry in (pack.get("kernels") or {}).items():
            key = kernel_id if kernel_id not in kernels else f"{kernel_id}@{pack_key}"
            kernels[key] = {
                "pack": pack_key,
                "dispatch": dispatch,
                "dispatch_symbol": dispatches.get(dispatch),
                "entry": entry,
            }
    return kernels


def _kernel_label(kernel_id: str, entry: dict) -> str:
    name = entry.get("source_file") or entry.get("toc_key") or entry.get("symbol")
    if not name:
        launches = entry.get("sources") or {}
        first = next(iter(sorted(launches)), None)
        if first is not None:
            name = launches[first].get("toc_key") or launches[first].get("symbol")
    short = kernel_id.split("@", 1)[0][:8]
    return f"kernel {short} ({Path(str(name)).name})" if name else f"kernel {short}"


def _code(entry: dict):
    """The code identity the document records for @p entry, or None when it records none: an
    embedded-source kernel, and a multi-launch kernel's own (empty) source, carry
    `"sha256": ""`, which pins nothing."""
    identity, digest = entry.get("identity"), entry.get("sha256")
    return (identity, digest) if identity or digest else None


#: A single-launch kernel's own source; a multi-launch kernel leaves these empty and names
#: each launch's under `sources`.
_SINGLE_SOURCE = {
    "source_kind",
    "entry_point",
    "source_file",
    "toc_key",
    "symbol",
    "identity",
    "sha256",
}


def _launches(entry: dict) -> str:
    launches = entry.get("sources")
    return f"launches {sorted(launches)}" if launches else "one launch"


def _entry_changes(scope: str, label: str, before: dict, after: dict) -> list[Change]:
    paths: list[str] = []
    _diff_paths(before, after, "", paths)
    same_code = _code(before) is not None and _code(before) == _code(after)
    launches_before = before.get("sources") or {}
    launches_after = after.get("sources") or {}
    changes = []
    if bool(launches_before) != bool(launches_after):
        # One change, not one per emptied field: the kernel's own source fields are moot
        # once it launches several code objects, and before it did.
        changes.append(
            Change(
                scope,
                "kernel now launches a different number of code objects",
                False,
                "the kernel launches another sequence of code objects, so the work it does "
                "per graph changed",
                example=f"{label}: {_launches(before)} -> {_launches(after)}",
            )
        )
        paths = [
            pointer
            for pointer in paths
            if pointer != "/sources" and pointer[1:] not in _SINGLE_SOURCE
        ]
    for pointer in paths:
        tokens = [_unescape(token) for token in pointer.split("/")[1:]]
        field = tokens[0]
        example = f"{label}: {pointer[1:]} {_was_is(before, after, pointer)}"

        def hard(what, why, example=example):
            changes.append(Change(scope, what, False, why, example=example))

        def soft(what, why, rule, example=example):
            changes.append(Change(scope, what, True, why, rule=rule, example=example))

        if field == "sources" and len(tokens) == 1:
            hard(
                "kernel now launches a different number of code objects",
                "the kernel launches another sequence of code objects",
            )
        elif field == "sources" and len(tokens) == 2:
            added = tokens[1] in launches_after
            hard(
                f"launch {'added to' if added else 'removed from'} a kernel",
                "the kernel now launches another sequence of code objects, so the work it "
                "does per graph changed",
            )
        elif field == "sources":
            launch, member = tokens[1], tokens[2]
            same_launch = _code(launches_before.get(launch, {})) is not None and _code(
                launches_before.get(launch, {})
            ) == _code(launches_after.get(launch, {}))
            if member == "toc_key" and same_launch:
                soft(
                    "a launch's code object moved to another TOC key",
                    "its code identity is unchanged, so the same code object runs",
                    "toc-key-moved",
                )
            elif member == "toc_key":
                hard(
                    "a launch's TOC key changed without a recorded code identity to hold",
                    _WHY_UNPINNED,
                )
            elif member in ("identity", "sha256"):
                hard("a launch's code object changed", _WHY_CODE)
            elif member == "symbol":
                hard("a launch's symbol changed", _WHY_SYMBOL)
            else:
                hard(
                    f"a launch's `{member}` changed",
                    "this tool has no rule for that member of a launch",
                )
        elif field == "source_file":
            hard(
                "kernel `source_file` changed",
                "only an embedded-source kernel names a source file, and the selector "
                "document records no digest of that source, so whether the code it "
                "compiles changed cannot be told",
            )
        elif field == "toc_key" and same_code:
            soft(
                "kernel's code object moved to another TOC key",
                "its code identity is unchanged, so the same code object runs",
                "toc-key-moved",
            )
        elif field == "toc_key" and _code(before) is None:
            hard(
                "kernel TOC key changed without a recorded code identity to hold",
                _WHY_UNPINNED,
            )
        elif field == "toc_key":
            hard(
                "kernel `toc_key` changed with its code object",
                "the path moved and the code object changed too; " + _WHY_CODE,
            )
        elif field in ("identity", "sha256"):
            hard("kernel code object changed", _WHY_CODE)
        elif field in ("symbol", "entry_point"):
            hard(f"kernel `{field}` changed", _WHY_SYMBOL)
        elif field == "priority":
            hard(
                "kernel priority changed",
                "the engine's native ranking orders kernels by priority, so another kernel "
                "may now run for a graph than the one measured",
            )
        elif field == "metadata":
            name = tokens[1] if len(tokens) > 1 else "metadata"
            hard(
                f"kernel metadata `{name}` changed",
                "matchers read kernel metadata to decide which graphs a kernel serves, and "
                "L2 rankers read it as features",
            )
        elif field == "arch":
            hard(
                "kernel architecture list changed",
                "the kernel is offered on other architectures than measured",
            )
        elif field == "source_kind":
            hard(
                "kernel source kind changed",
                "the kernel is loaded as another kind of code",
            )
        else:
            hard(
                f"kernel `{field}` changed",
                "this tool has no rule for that kernel member",
            )
    return changes


def _scope_kernel_changes(
    scope: str,
    before: dict,
    after: dict,
    dispatches_before: dict,
    dispatches_after: dict,
) -> list[Change]:
    kernels_before = _kernels(before, dispatches_before)
    kernels_after = _kernels(after, dispatches_after)
    changes = []
    for kernel_id in sorted(kernels_before.keys() | kernels_after.keys()):
        was, now = kernels_before.get(kernel_id), kernels_after.get(kernel_id)
        # Named as the model knew it; an added kernel by what it is now.
        label = _kernel_label(kernel_id, (was or now)["entry"])
        if now is None:
            changes.append(
                Change(
                    scope,
                    "kernel removed",
                    False,
                    "the model measured the engine with this kernel; graphs it served now "
                    "run another kernel or none",
                    example=f"{label} from pack {was['pack']}",
                )
            )
            continue
        if was is None:
            changes.append(
                Change(
                    scope,
                    "kernel added",
                    False,
                    "a new kernel may serve, or win, graphs where the model measured another",
                    example=f"{label} in pack {now['pack']}",
                )
            )
            continue
        if was["dispatch_symbol"] != now["dispatch_symbol"]:
            changes.append(
                Change(
                    scope,
                    "kernel launched through another dispatch function",
                    False,
                    "the dispatch function decides how the kernel is launched (grid, "
                    "arguments, workspace)",
                    example=f"{label}: {was['dispatch_symbol']} -> {now['dispatch_symbol']}",
                )
            )
        elif was["pack"] != now["pack"]:
            changes.append(
                Change(
                    scope,
                    "kernel moved to another pack",
                    False,
                    "a pack owns the matchers that decide which graphs its kernels serve, "
                    "and the selector document does not record them, so the move may change "
                    "which graphs the kernel serves",
                    example=f"{label}: pack {was['pack']} -> {now['pack']}",
                )
            )
        elif was["dispatch"] != now["dispatch"]:
            changes.append(
                Change(
                    scope,
                    "kernel's pack renamed its dispatch entry",
                    True,
                    "the kernel keeps its pack (so its matchers) and its dispatch function; "
                    "only the id naming that function changed",
                    rule="dispatch-renamed",
                    example=f"{label}: dispatch {was['dispatch']} -> {now['dispatch']}",
                )
            )
        changes += _entry_changes(scope, label, was["entry"], now["entry"])

    packs_before, packs_after = before.get("packs") or {}, after.get("packs") or {}
    for pack_key in sorted(packs_before.keys() ^ packs_after.keys()):
        changes.append(
            Change(
                scope,
                f"pack {'added' if pack_key in packs_after else 'removed'}",
                True,
                "a pack matters only through its kernels, each judged above: one moved in "
                "or out of it is refused there",
                rule="pack-listing",
                example=pack_key,
            )
        )
    return changes


def _generic_changes(before: dict, after: dict) -> list[Change]:
    dispatches_before = before.get("dispatches") or {}
    dispatches_after = after.get("dispatches") or {}
    changes = _section_changes("engine", before, after, _ENGINE_SECTIONS, _STRUCTURAL)
    changes += _scope_kernel_changes(
        "engine", before, after, dispatches_before, dispatches_after
    )
    for dispatch in sorted(dispatches_before.keys() | dispatches_after.keys()):
        if dispatches_before.get(dispatch) == dispatches_after.get(dispatch):
            continue
        changes.append(
            Change(
                "engine",
                "dispatch table entry added, removed or renamed",
                True,
                "a dispatch entry matters only through the kernels launched with it, and "
                "each kernel's dispatch function is judged on its own",
                rule="dispatch-renamed",
                example=f"{dispatch}: {_short(dispatches_before.get(dispatch, _ABSENT))} -> "
                f"{_short(dispatches_after.get(dispatch, _ABSENT))}",
            )
        )

    slots_before, slots_after = before.get("slots") or [], after.get("slots") or []
    names_before = [slot.get("name") for slot in slots_before]
    names_after = [slot.get("name") for slot in slots_after]
    if names_before != names_after:
        changes.append(
            Change(
                "engine",
                "slots changed",
                False,
                "slots run in launch order; adding, removing, renaming or reordering one "
                "changes what the engine launches",
                example=f"{names_before} -> {names_after}",
            )
        )
        return changes
    for index, (was, now) in enumerate(zip(slots_before, slots_after)):
        scope = f"slot '{was.get('name')}' (slots/{index})"
        changes += _section_changes(scope, was, now, _SLOT_SECTIONS, {"name", "packs"})
        changes += _scope_kernel_changes(
            scope, was, now, dispatches_before, dispatches_after
        )
    return changes


def _native_changes(before: dict, after: dict) -> list[Change]:
    inputs_before, inputs_after = before.get("inputs"), after.get("inputs")
    if not isinstance(inputs_before, dict) or not isinstance(inputs_after, dict):
        return [
            Change(
                "engine",
                "`inputs` is not an object",
                False,
                "a native selector dump lists its inputs as {path: hash}",
            )
        ]
    changes = []
    for name in sorted(inputs_before.keys() | inputs_after.keys()):
        if inputs_before.get(name) == inputs_after.get(name):
            continue
        state = (
            "added"
            if name not in inputs_before
            else "removed" if name not in inputs_after else "changed"
        )
        example = f"{name} ({state})"
        for pattern, what, why in _NATIVE_HARD:
            if pattern.search(name):
                changes.append(Change("engine", what, False, why, example=example))
                break
        else:
            changes.append(
                Change(
                    "engine",
                    "host source changed",
                    True,
                    "host code may change which kernel runs or how it is launched; the "
                    "engine's own labels before and after decide",
                    rule="measured-parity",
                    example=example,
                )
            )
    changes += _section_changes("engine", before, after, {}, {"selector", "inputs"})
    return changes


def classify_changes(before: dict, after: dict) -> tuple[list[Change], str]:
    """Every difference between two selector documents with its verdict, and their kind."""
    kind_before, kind_after = before.get("selector"), after.get("selector")
    if kind_before != kind_after:
        return [
            Change(
                "engine",
                "selector kind changed",
                False,
                "the two documents describe the engine in different terms, so nothing in "
                "them can be compared",
                example=f"{kind_before!r} -> {kind_after!r}",
            )
        ], "unknown"
    if kind_before == GENERIC_KIND:
        return _generic_changes(before, after), GENERIC_KIND
    if kind_before == NATIVE_KIND:
        return _native_changes(before, after), NATIVE_KIND
    return [
        Change(
            "engine",
            "unknown selector kind",
            False,
            f"this tool has rules for {GENERIC_KIND} and {NATIVE_KIND} only",
            example=repr(kind_before),
        )
    ], "unknown"


def group_changes(changes: list[Change]) -> list[dict]:
    """Changes of one kind in one scope as one entry with a count; refused ones first."""
    groups: dict[tuple, dict] = {}
    for change in changes:
        key = (change.scope, change.what, change.restampable, change.rule, change.why)
        group = groups.setdefault(
            key,
            {
                "scope": change.scope,
                "what": change.what,
                "restampable": change.restampable,
                "rule": change.rule,
                "why": change.why,
                "count": 0,
                "examples": [],
            },
        )
        group["count"] += 1
        if change.example and len(group["examples"]) < EXAMPLES:
            group["examples"].append(change.example)
    return sorted(
        groups.values(), key=lambda g: (g["restampable"], g["scope"], g["what"])
    )


# --------------------------------------------------------------------------------------
# Measured parity
# --------------------------------------------------------------------------------------


def _engine_labels(
    frame,
    engine: str,
    arch: str | None,
    revision: str,
    label: str,
    metric: str,
    which: str,
) -> tuple[dict, str]:
    """{(graph, device): label or None} for one engine, and the arch the rows are of.

    None marks a row that is present but carries no usable label (a numerically wrong
    result, or a decline the corpus recorded).
    """
    frame = frame[frame["engine_name"].eq(engine)]
    if frame.empty:
        raise RestampError(f"the {which} corpus has no rows of engine {engine}")
    arches = sorted(frame["arch"].unique())
    if arch is not None:
        frame = frame[frame["arch"].eq(arch)]
        if frame.empty:
            raise RestampError(
                f"the {which} corpus has no rows of {engine} on {arch} (has {arches})"
            )
    elif len(arches) > 1:
        raise RestampError(
            f"the {which} corpus holds {engine} rows of several architectures {arches}; "
            "pass --arch"
        )
    for value in frame["binding"].unique():
        recorded = validate_binding(value)["selector_revision"]
        if recorded != revision:
            raise RestampError(
                f"the {which} corpus was collected at selector revision {recorded}, "
                f"not {revision}; rows at any other revision prove nothing about it"
            )
    labels = {}
    for graph, device, value in zip(frame["benchmark"], frame["device"], frame[label]):
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = math.nan
        usable = math.isfinite(number) and is_valid_metric_value(metric, number)
        labels[(graph, device)] = number if usable else None
    return labels, str(frame["arch"].iloc[0])


def measure_parity(
    before_rows,
    after_rows,
    *,
    engine: str,
    arch: str | None,
    revision_before: str,
    revision_after: str,
    metric_name: str,
    thresholds: dict,
) -> tuple[dict, list[str]]:
    """The parity summary of an engine's labels across two revisions, and what fails it."""
    metric = ranking_metric(metric_name)
    before, arch_before = _engine_labels(
        before_rows, engine, arch, revision_before, metric.label, metric.name, "before"
    )
    after, arch_after = _engine_labels(
        after_rows, engine, arch, revision_after, metric.label, metric.name, "after"
    )
    if arch is None and arch_before != arch_after:
        raise RestampError(
            f"the corpora are of different architectures ({arch_before}, {arch_after})"
        )
    valid_before = {key for key, value in before.items() if value is not None}
    valid_after = {key for key, value in after.items() if value is not None}
    matched = sorted(valid_before & valid_after)
    # Only a graph the old corpus recorded without a label was declined then; one it never
    # measured says nothing either way, so it is reported, not judged.
    newly_served = sorted(valid_after & (before.keys() - valid_before))
    changes = [abs(math.log(after[key] / before[key])) for key in matched]
    median = statistics.median(changes) if changes else None
    outliers = (
        sum(change > thresholds["outlier_change"] for change in changes) / len(changes)
        if changes
        else None
    )
    summary = {
        "graphs": len(matched),
        "median_change": median,
        "outlier_fraction": outliers,
        "newly_declined": len(valid_before & (after.keys() - valid_after)),
        "newly_served": len(newly_served),
        "unmatched": len(after.keys() - before.keys()),
        # What the proof was judged against, so a loosened limit stays visible in the model.
        "thresholds": dict(thresholds),
    }

    problems = []
    if len(matched) < thresholds["min_graphs"]:
        problems.append(
            f"only {len(matched)} graphs have a valid {metric.label} at both revisions; "
            f"parity needs at least {thresholds['min_graphs']}"
        )
    if median is not None and median > thresholds["max_median_change"]:
        problems.append(
            f"median {metric.label} change is {median:.4f} (|ln after/before|), above "
            f"{thresholds['max_median_change']}"
        )
    if outliers is not None and outliers > thresholds["max_outlier_fraction"]:
        problems.append(
            f"{outliers:.1%} of graphs changed by more than {thresholds['outlier_change']} "
            f"(|ln after/before|); at most {thresholds['max_outlier_fraction']:.1%} allowed"
        )
    if newly_served:
        problems.append(
            f"{len(newly_served)} graph(s) are served at the new revision that were not "
            f"served at the old one (e.g. {newly_served[0][0]}); the model never saw "
            "them as this engine's"
        )
    return summary, problems


# --------------------------------------------------------------------------------------
# What to do instead
# --------------------------------------------------------------------------------------


def _retrain(kind: str | None) -> str:
    """How to retrain the model, for an engine of `kind` (None: no selector axis judged)."""
    retrain = (
        "Measure the engine at the new revision and train a new L1 with the UHD pipeline "
        "or locally with `python -m uhd_gen generate ... --role predict_engine` (uhd_gen README, "
        f'"Regenerating a shipped model"); procedure: {UHD_PROCEDURE}. Install it with '
        "`uhd_gen promote` or the model's packet."
    )
    if kind == NATIVE_KIND:
        retrain += (
            " Train with the id the engine compiles in (`--uhd-id`; ASM SDPA: "
            "AsmSdpaEngine::L1_MODEL_IDS)."
        )
    elif kind is not None:
        retrain += " A changed L2 ranker is trained first, then the L1."
    return retrain


def _force_command(report: dict) -> str:
    """The `--force --reason` command line that re-runs this judgment and writes it."""
    selectors = (
        ""
        if report["selector_before"] is None
        else f" --selector-before {report['selector_before']} "
        f"--selector-after {report['selector_after']}"
    )
    return (
        f"python -m uhd_gen restamp {report['model']}{selectors} ... "
        '--force --reason "<why the measurements still hold>" --write'
    )


def advice(report: dict, kind: str, parity_failed: bool) -> list[dict]:
    """The remedies for a refused restamp, in the order to consider them."""
    refused = sorted(
        {
            f"{g['scope']}: {g['what']}"
            for g in report["changes"]
            if not g["restampable"]
        }
    )
    if parity_failed:
        refused.append("measured parity failed")
    native = kind == NATIVE_KIND
    retrain = _retrain(kind)
    rule_site = (
        "_NATIVE_HARD or _native_changes"
        if native
        else ("_entry_changes, _scope_kernel_changes or _section_changes")
    )
    if native:
        hashing = (
            f"Remove it from {NATIVE_HASHING}; its comment lists what is deliberately not "
            "an input, and why. The same change re-stamps every shipped model of the engine."
        )
    else:
        hashing = (
            f"Remove it from {GENERIC_HASHING}. That moves the revision of every engine "
            "built from a UED at once, so the same change re-stamps or retrains every "
            "shipped L1 of every such engine, and says why in RFC 0019."
        )
    return [
        {
            "action": "retrain",
            "when": "Any refused change can make the engine faster or slower than the "
            "model measured, or serve graphs it never measured. This is the default.",
            "how": retrain,
        },
        {
            "action": "edit the restamp tool",
            "when": "A refused change cannot move what the model measured, and the two "
            "selector documents alone show it (as an unchanged code identity shows a code "
            "object moved to another TOC key is harmless).",
            "how": f"Add the rule to {TOOL} ({rule_site}) with a case in {TOOL_TESTS} that "
            "also refuses the unsafe form of the change, then run this command again. "
            "Refused here: " + "; ".join(refused) + ".",
        },
        {
            "action": "edit the revision hashing",
            "when": "A refused input never affects which kernel runs, how it is launched "
            "or how fast, for any engine of this kind: it should not be part of the "
            "revision at all.",
            "how": hashing,
        },
        {
            "action": "force",
            "when": "The judgment rests on something neither document shows (for example, "
            "the changed kernels serve only graphs the model cannot tell apart), and you "
            "will own it in review.",
            "how": f"Run `{_force_command(report)}` (the same arguments as this run). It "
            'records proof "forced", the reason and what was not proven in '
            f"trained_against.{RECORD_MEMBER}, and still refuses a model the loader would "
            "reject. In the pull request, say for each refused change why the measurements "
            f"still hold, and attach both selector documents ({report['selector_before']}, "
            f"{report['selector_after']}) so a reviewer can diff them.",
        },
    ]


def break_advice(report: dict) -> list[dict]:
    """The remedies when `--force` itself is refused: the model cannot be re-stamped."""
    return [
        {
            "action": "retrain",
            "when": "The re-stamped model would not load, or its engine withdrew a knob: "
            "no re-stamp can keep it.",
            "how": _retrain(report["kind"])
            + " Or, if the break is the engine's mistake, fix it there: correct the "
            "descriptor revision or restore the withdrawn knob.",
        },
    ]


# --------------------------------------------------------------------------------------
# The model file
# --------------------------------------------------------------------------------------


def _rewritten(text: str, document: dict) -> str:
    """`document` serialized the way `text` was, so the diff is the restamp and nothing else."""
    indent_match = re.search(r"^( +|\t+)\S", text, re.MULTILINE)
    indent = None
    if indent_match:
        width = indent_match.group(1)
        indent = width if "\t" in width else len(width)
    newline = "\r\n" if "\r\n" in text else "\n"
    body = json.dumps(
        document, indent=indent, ensure_ascii="\\u" in text, allow_nan=False
    )
    return body.replace("\n", newline) + (newline if text.endswith("\n") else "")


def _write_model(path: Path, text: str, document: dict) -> None:
    temporary = path.with_name(path.name + ".restamp.tmp")
    # newline="" because `_rewritten` already chose the file's own line ending.
    with open(temporary, "w", encoding="utf-8", newline="") as stream:
        stream.write(_rewritten(text, document))
    temporary.replace(path)


def _restamped_manifest(
    model_path: Path, text: str, before: dict, model: dict
) -> tuple[Path, str, dict] | None:
    """The training manifest beside `model_path` recording the re-stamped `trained_against`,
    as (path, text, document), or None when there is none or it is not this model's.

    `promote` refuses a model whose manifest records other provenance than the model, so a
    model re-stamped where `train` wrote it takes its manifest along. `uhd_sha256` follows
    when it hashed the model as it was."""
    path = model_path.with_name("train_manifest.json")
    if not path.is_file():
        return None
    manifest_text = path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    if (
        not isinstance(manifest, dict)
        or manifest.get("uhd_id") != model.get("id")
        or "trained_against" not in manifest
        or validate_provenance(manifest["trained_against"])
        != validate_provenance(before)
    ):
        return None
    manifest["trained_against"] = copy.deepcopy(model["trained_against"])
    if manifest.get("uhd_sha256") == hashlib.sha256(text.encode("utf-8")).hexdigest():
        manifest["uhd_sha256"] = hashlib.sha256(
            _rewritten(text, model).encode("utf-8")
        ).hexdigest()
    return path, manifest_text, manifest


# --------------------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------------------


def restamp(
    model_path: Path,
    selector_before: Path | None = None,
    selector_after: Path | None = None,
    *,
    semantics_to: int | None = None,
    rows_before: Path | None = None,
    rows_after: Path | None = None,
    arch: str | None = None,
    thresholds: dict | None = None,
    feature_evaluator: str | Path | None = None,
    force: bool = False,
    reason: str | None = None,
    write: bool,
) -> dict:
    """Judge every revision axis that moved and, if all pass and `write`, re-stamp them in one
    write. Returns the report."""
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    report = {
        "schema": REPORT_SCHEMA,
        "passed": False,
        "already_current": False,
        "written": False,
        "model": str(model_path),
        "selector_before": None if selector_before is None else str(selector_before),
        "selector_after": None if selector_after is None else str(selector_after),
        "engine": None,
        "kind": None,
        "from": None,
        "to": None,
        "changes": [],
        "proof": None,
        "parity": None,
        "verified": {"before": None, "after": None},
        "semantics": None,
        "forced": False,
        "reason": reason if force else None,
        "unproven": [],
        "breaks": [],
        "problems": [],
        "advice": [],
        "manifest": None,
    }
    try:
        _restamp(
            report,
            Path(model_path),
            selector_before,
            selector_after,
            semantics_to,
            rows_before,
            rows_after,
            arch,
            thresholds,
            feature_evaluator,
            force,
            reason,
            write,
        )
    except (RestampError, ValueError, OSError) as error:
        report["problems"].append(str(error))
    report["passed"] = not report["problems"]
    return report


@dataclass
class _Axis:
    """One revision member that moved: its history entry and what it left unproven."""

    member: str
    entry: dict
    unproven: list[str]
    #: The selector documents (selector axis only), for the provenance and knob checks.
    after: Dump | None = None
    before: Dump | None = None


def _restamp(
    report,
    model_path,
    selector_before,
    selector_after,
    semantics_to,
    rows_before,
    rows_after,
    arch,
    thresholds,
    feature_evaluator,
    force,
    reason,
    write,
) -> None:
    if force and not (reason and reason.strip()):
        raise RestampError(
            "--force needs --reason: say why the model is re-stamped without proof"
        )
    if thresholds["min_graphs"] < 1:
        raise RestampError("--min-graphs must be at least 1: a proof needs a graph")
    if (selector_before is None) != (selector_after is None):
        raise RestampError(
            "pass both --selector-before and --selector-after, or neither"
        )
    text = model_path.read_text(encoding="utf-8")
    model = json.loads(text)

    # Judge every axis before writing anything: a model is never half re-stamped.
    axes: list[_Axis] = []
    if selector_before is not None:
        try:
            axis = _judge_selector(
                report,
                model,
                model_path,
                Path(selector_before),
                Path(selector_after),
                rows_before,
                rows_after,
                arch,
                thresholds,
            )
        except (RestampError, ValueError, OSError) as error:
            report["problems"].append(str(error))
        else:
            if axis is not None:
                axes.append(axis)
    if model.get("features_signature"):
        try:
            axis = _judge_semantics(
                report, model, semantics_to, rows_before, rows_after, thresholds
            )
        except (RestampError, ValueError, OSError) as error:
            report["problems"].append(str(error))
        else:
            if axis is not None:
                axes.append(axis)

    report["unproven"] = [item for axis in axes for item in axis.unproven]
    if report["problems"]:
        return
    if not axes:
        report["already_current"] = True
        return
    if report["unproven"] and not force:
        report["problems"] += report["unproven"]
        return

    forced = [axis for axis in axes if axis.unproven]
    if forced:
        report["forced"] = True
        report["breaks"] = _breaks(model, forced, feature_evaluator)
        if report["breaks"]:
            report["problems"] += report["breaks"]
            report["advice"] = break_advice(report)
            return
        report["advice"] = []
        for axis in forced:
            axis.entry["proof"] = "forced"
            axis.entry["reason"] = reason
            axis.entry["unproven"] = list(axis.unproven)
            # Without rows nothing was compared: name what the model reads instead.
            if "compared" in axis.entry and "identity" not in axis.entry:
                axis.entry["reads"] = axis.entry.pop("compared")

    if not write:
        return
    before = copy.deepcopy(model["trained_against"])
    trained = model["trained_against"]
    history = trained.setdefault(RECORD_MEMBER, [])
    if not isinstance(history, list):
        raise RestampError(f"trained_against.{RECORD_MEMBER} is not an array")
    for axis in axes:
        history.append(axis.entry)
        trained[axis.member] = axis.entry["to"]
    # Read before the model is written: an unreadable manifest leaves both as they were.
    manifest = _restamped_manifest(model_path, text, before, model)
    _write_model(model_path, text, model)
    report["written"] = True
    if manifest is not None:
        _write_model(*manifest)
        report["manifest"] = str(manifest[0])


def _judge_selector(
    report,
    model,
    model_path,
    selector_before,
    selector_after,
    rows_before,
    rows_after,
    arch,
    thresholds,
) -> _Axis | None:
    """The selector axis, without writing: None when the model is already at the after
    revision. An input that cannot be judged raises; what is not proven is `unproven`.
    """
    try:
        metric = validate_model(model)
    except ValueError as error:
        raise RestampError(
            f"{model_path} is not an L1 engine estimate this tool can re-stamp: {error}"
        ) from error
    trained = model["trained_against"]
    recorded = trained.get("selector_revision")
    if recorded is None:
        raise RestampError(
            "the model records no trained_against.selector_revision, so it is not bound to "
            "a selector; there is nothing to re-stamp"
        )
    before, after = load_dump(selector_before), load_dump(selector_after)
    report["engine"] = _engine_label(after)
    report["kind"] = after.selector.get("selector")
    report["from"], report["to"] = recorded, after.revision
    report["verified"] = {"before": before.verified, "after": after.verified}
    for name, verified in report["verified"].items():
        if verified is False:
            logger.warning(
                "the %s selector dump's revision is not the hash of its own document (a "
                "stale dump, or a serializer this tool has drifted from)",
                name,
            )

    ued_before, ued_after = _ued_id(before.selector), _ued_id(after.selector)
    if before.engine != after.engine or (
        ued_before and ued_after and ued_before != ued_after
    ):
        raise RestampError(
            f"the documents are of different engines ({_engine_label(before)}, "
            f"{_engine_label(after)}); pass two documents of the engine the model estimates"
        )
    model_ued = (trained.get("ued") or {}).get("id")
    if model_ued and _ued_id(after.selector) and model_ued != _ued_id(after.selector):
        raise RestampError(
            f"the model was trained on the engine of UED {model_ued}, but the documents are "
            f"of UED {_ued_id(after.selector)}; pass that engine's documents"
        )
    if recorded == after.revision:
        return None
    if before.revision != recorded:
        drift = (
            " If that document is from the right build, this tool's serializer "
            "(_canonical) has drifted from nlohmann::json::dump()."
            if before.verified is None
            else ""
        )
        raise RestampError(
            f"the model records {recorded}, but --selector-before is the document of "
            f"{before.revision}, so it does not show what the model was trained against. "
            "Pass the selector document of a build at the model's revision: run the census "
            "(ctest -R 'hkp-census-<arch>-TestShippedEnginePredictors') on the commit that "
            "trained or last re-stamped the model, or on this branch's base if the census "
            "passed there; it writes <build>/selector_revisions/<engine>.<arch>"
            ".selector.json." + drift
        )

    changes, kind = classify_changes(before.selector, after.selector)
    report["changes"] = group_changes(changes)
    refused = [group for group in report["changes"] if not group["restampable"]]
    unproven = []
    if refused:
        unproven.append(
            f"{sum(g['count'] for g in refused)} change(s) in {len(refused)} group(s) are "
            "not covered by a rule of this tool"
        )
        report["advice"] = advice(report, kind, parity_failed=False)
    elif not changes:
        raise RestampError(
            "the two selector documents are identical, yet their revisions differ; one "
            "file does not describe the revision it names"
        )
    elif kind == GENERIC_KIND:
        report["proof"] = "identity-preserving"
    elif rows_before is None or rows_after is None:
        unproven.append(
            f"{len(changes)} host source change(s) need measured parity: pass "
            "--rows-before (the engine's L1 corpus at the old revision) and "
            "--rows-after (at the new one, over the same graphs)"
        )
    else:
        summary, problems = measure_parity(
            read_corpus(Path(rows_before)),
            read_corpus(Path(rows_after)),
            engine=after.engine,
            arch=arch,
            revision_before=before.revision,
            revision_after=after.revision,
            metric_name=metric.name,
            thresholds=thresholds,
        )
        report["parity"] = summary
        if problems:
            unproven += problems
            report["advice"] = advice(report, kind, parity_failed=True)
        else:
            report["proof"] = "measured-parity"

    entry = {
        "member": SELECTOR_MEMBER,
        "from": before.revision,
        "to": after.revision,
        "proof": report["proof"],
        "changes": [
            {key: group[key] for key in ("scope", "what", "rule", "count")}
            for group in report["changes"]
        ],
    }
    if report["parity"] is not None:
        entry["parity"] = report["parity"]
    return _Axis(SELECTOR_MEMBER, entry, unproven, after, before)


def _judge_semantics(
    report, model, semantics_to, rows_before, rows_after, thresholds
) -> _Axis | None:
    """The feature semantics axis, without writing: None when the model is current."""
    from . import restamp_semantics

    sub = restamp_semantics.judge(
        model,
        target=(
            restamp_semantics.LATEST_REVISION if semantics_to is None else semantics_to
        ),
        rows_before=rows_before,
        rows_after=rows_after,
        min_graphs=thresholds["min_graphs"],
    )
    report["semantics"] = sub
    if sub["from"] == sub["to"]:
        return None
    entry = {
        "member": FEATURE_SEMANTICS_REVISION,
        "from": sub["from"],
        "to": sub["to"],
        "proof": sub["proof"],
        "compared": sub["reads"],
    }
    if sub["identity"] is not None:
        entry["identity"] = sub["identity"]
    return _Axis(FEATURE_SEMANTICS_REVISION, entry, list(sub["problems"]))


def _withdrawn_knobs(before: dict, after: dict) -> list[str]:
    """Knobs `before` exposes that `after` does not, engine-wide and per slot (by name).

    A knob removed or renamed withdraws a dial a caller could set: a breaking UED change
    (RFC 0019 §8.1). Selector revisions hash the knobs, so the change is always in the diff;
    this names it so `--force` can refuse it whether or not the UED revision was bumped.
    """
    withdrawn = [
        f"{knob!r} (engine)"
        for knob in before.get("knobs", [])
        if knob not in after.get("knobs", [])
    ]
    after_slots = {slot.get("name"): slot for slot in after.get("slots", [])}
    for slot in before.get("slots", []):
        kept = after_slots.get(slot.get("name"), {}).get("knobs", [])
        withdrawn += [
            f"{knob!r} (slot {slot.get('name')!r})"
            for knob in slot.get("knobs", [])
            if knob not in kept
        ]
    return withdrawn


def _breaks(model: dict, forced: list[_Axis], feature_evaluator) -> list[str]:
    """Why a forced re-stamp would still leave a model the loader refuses, or one whose engine
    withdrew a knob: never forceable."""
    breaks = []
    for axis in forced:
        if axis.before is not None and axis.after is not None:
            withdrawn = _withdrawn_knobs(axis.before.selector, axis.after.selector)
            if withdrawn:
                breaks.append(
                    f"the engine removed or renamed knob(s) {', '.join(withdrawn)}: a "
                    "withdrawn knob is a breaking change, so the model must be retrained"
                )
        if axis.after is None or not isinstance(axis.after.selector.get("ued"), dict):
            continue
        document = axis.after.selector
        actual = {
            key: document[key]
            for key in ("ued", "kmd", "kmds", "umd")
            if key in document
        }
        actual["selector_revision"] = axis.after.revision
        stamped = {**model["trained_against"], "selector_revision": axis.after.revision}
        try:
            compare_provenance(stamped, actual)
        except ProvenanceError as error:
            breaks.append(f"the loader would still disable the model: {error}")
    signature = model.get("features_signature")
    if signature:
        try:
            evaluator = resolve_feature_evaluator(feature_evaluator)
        except ValueError as error:
            raise RestampError(
                "--force must check that the model's features still resolve under this "
                f"build, but no feature evaluator was found; pass --feature-evaluator: {error}"
            ) from error
        for axis in forced:
            if axis.member != FEATURE_SEMANTICS_REVISION:
                continue
            stamped = {**model["trained_against"], axis.member: axis.entry["to"]}
            try:
                require_feature_semantics(
                    stamped, evaluator_feature_semantics_revision(evaluator)
                )
            except (ProvenanceError, ValueError, OSError) as error:
                breaks.append(f"the loader would still disable the model: {error}")
        try:
            computed = compute_features_hash(
                signature, model.get("categorical_encoding"), evaluator
            )
        except (ValueError, OSError) as error:
            breaks.append(
                f"the model's features_signature does not resolve under this build: {error}"
            )
        else:
            if computed != model.get("features_hash"):
                breaks.append(
                    f"the model's features_signature hashes to {computed} under this build, "
                    f"not its recorded features_hash {model.get('features_hash')}; the "
                    "loader would refuse it"
                )
    return breaks


def format_report(report: dict) -> str:
    """The report as a person reads it: what changed, each verdict and why, what to do."""
    lines = []
    if report["passed"] and report["already_current"]:
        return f"{report['model']} already records the current revision; nothing to do."
    if report["passed"] and report["forced"]:
        verb = "RE-STAMPED" if report["written"] else "WOULD BE RE-STAMPED (no --write)"
        lines.append(f"FORCED: {report['model']} {verb} WITHOUT PROOF.")
        lines.append(f"  reason: {report['reason']}")
        lines.append("  not proven:")
        lines += [f"    - {item}" for item in report["unproven"]]
        lines.append(
            "  The model loads, but its estimates may not hold for this build: retrain it."
        )
        lines.append("")
    if report["passed"]:
        verb = "re-stamped" if report["written"] else "would be re-stamped (no --write)"
        proofs = []
        if report["to"] and report["from"] != report["to"]:
            proofs.append(f"selector_revision: {report['proof'] or 'forced'}")
        semantics = report["semantics"]
        if semantics and semantics["from"] != semantics["to"]:
            proofs.append(
                f"feature_semantics_revision: {semantics['proof'] or 'forced'}"
            )
        lines.append(f"{report['model']} {verb} ({'; '.join(proofs)}).")
    else:
        lines.append(f"REFUSED: {report['model']} is not re-stamped.")
    for label, key in (
        ("engine", "engine"),
        ("kind", "kind"),
        ("from", "from"),
        ("to", "to"),
    ):
        if report[key]:
            lines.append(f"  {label:<7}{report[key]}")
    semantics = report["semantics"]
    if semantics and semantics["from"] != semantics["to"]:
        lines.append(
            f"  feature semantics revision {semantics['from']} -> {semantics['to']}; "
            + (
                f"reads changed feature(s) {', '.join(semantics['reads'])}"
                if semantics["reads"]
                else "reads no changed feature"
            )
        )
        if semantics["identity"]:
            identity = semantics["identity"]
            lines.append(
                f"  identity over {identity['graphs']} graphs: {identity['moved']} moved, "
                f"{identity['unmatched']} unmatched"
            )
    if report["changes"]:
        restampable = sum(g["count"] for g in report["changes"] if g["restampable"])
        refused = sum(g["count"] for g in report["changes"] if not g["restampable"])
        lines.append("")
        lines.append(
            f"What changed between the two selector documents ({refused} change(s) no "
            f"rule covers, {restampable} a rule covers):"
        )
        for group in report["changes"]:
            mark = f"[ok: {group['rule']}]" if group["restampable"] else "[REFUSED]"
            lines.append(
                f"  {mark} {group['scope']}: {group['what']} (x{group['count']})"
            )
            lines.append(f"      why: {group['why']}")
            for example in group["examples"]:
                lines.append(f"      e.g. {example}")
            if group["count"] > len(group["examples"]):
                lines.append(
                    f"      ... and {group['count'] - len(group['examples'])} more "
                    "(--report has the counts)"
                )
    if report["parity"]:
        parity = report["parity"]
        median = parity["median_change"]
        outliers = parity["outlier_fraction"]
        lines.append("")
        lines.append(
            f"Parity over {parity['graphs']} graphs: median change "
            f"{'n/a' if median is None else f'{median:.4f}'}, outliers "
            f"{'n/a' if outliers is None else f'{outliers:.1%}'}, "
            f"{parity['newly_declined']} newly declined, {parity['newly_served']} newly "
            f"served, {parity['unmatched']} unmatched"
        )
    if report["problems"]:
        lines.append("")
        lines.append("Why it was refused:")
        lines += [f"  - {problem}" for problem in report["problems"]]
    if report["advice"]:
        lines.append("")
        lines.append("What to do instead, in this order:")
        for number, item in enumerate(report["advice"], 1):
            lines.append(
                f"  {number}. {item['action'].capitalize()}. When: {item['when']}"
            )
            lines.append(f"     How: {item['how']}")
    return "\n".join(lines)


def add_restamp_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("model", help="the model's .uhd.json in the source tree")
    parser.add_argument(
        "--selector-before",
        metavar="DOCUMENT",
        help="selector document of a build at the selector revision the L1 model records "
        "(<build>/selector_revisions/<engine>.<arch>.selector.json, written by the "
        "census); with --selector-after, re-stamps selector_revision",
    )
    parser.add_argument(
        "--selector-after",
        metavar="DOCUMENT",
        help="selector document of the build to bind the model to",
    )
    parser.add_argument(
        "--semantics-to",
        type=int,
        metavar="REVISION",
        help="the feature semantics revision to bind to (default: this uhd_gen's newest)",
    )
    parser.add_argument(
        "--rows-before",
        metavar="CORPUS",
        help="rows at the old revision: the engine's L1 corpus (native selector source "
        "changes) or rows of the model's graphs (changed features it reads)",
    )
    parser.add_argument(
        "--rows-after",
        metavar="CORPUS",
        help="the same graphs' rows at the new revision",
    )
    parser.add_argument(
        "--arch",
        help="the architecture to compare on (default: the only one in the corpora)",
    )
    parser.add_argument(
        "--max-median-change",
        type=float,
        default=DEFAULT_THRESHOLDS["max_median_change"],
        help="Largest median |ln(after/before)| of the label (default 0.03)",
    )
    parser.add_argument(
        "--outlier-change",
        type=float,
        default=DEFAULT_THRESHOLDS["outlier_change"],
        help="A graph whose |ln(after/before)| exceeds this is an outlier (default 0.10)",
    )
    parser.add_argument(
        "--max-outlier-fraction",
        type=float,
        default=DEFAULT_THRESHOLDS["max_outlier_fraction"],
        help="Largest fraction of matched graphs that may be outliers (default 0.05)",
    )
    parser.add_argument(
        "--min-graphs",
        type=int,
        default=DEFAULT_THRESHOLDS["min_graphs"],
        help="Fewest graphs in both corpora that parity or identity may rest on "
        "(default 30)",
    )
    parser.add_argument(
        "--feature-evaluator",
        metavar="PATH",
        help="hipdnn_uhd_features, to check under --force that the model's features "
        "still hash to its features_hash (default: found as train and promote find it)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="last resort before retraining: re-stamp what is not proven harmless, "
        "recording proof 'forced'; never stamps a model the loader would still refuse",
    )
    parser.add_argument(
        "--reason", help="why the re-stamp is forced (required with --force)"
    )
    parser.add_argument("--report", metavar="JSON", help="write the report here")
    parser.add_argument(
        "--write",
        action="store_true",
        help="rewrite the model file; without it, only judge",
    )


def run_restamp(args: argparse.Namespace) -> int:
    report = restamp(
        Path(args.model),
        Path(args.selector_before) if args.selector_before else None,
        Path(args.selector_after) if args.selector_after else None,
        semantics_to=args.semantics_to,
        rows_before=Path(args.rows_before) if args.rows_before else None,
        rows_after=Path(args.rows_after) if args.rows_after else None,
        arch=args.arch,
        thresholds={
            "max_median_change": args.max_median_change,
            "outlier_change": args.outlier_change,
            "max_outlier_fraction": args.max_outlier_fraction,
            "min_graphs": args.min_graphs,
        },
        feature_evaluator=args.feature_evaluator,
        force=args.force,
        reason=args.reason,
        write=args.write,
    )
    if args.report:
        destination = Path(args.report)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(format_report(report))
    return 0 if report["passed"] else 1
