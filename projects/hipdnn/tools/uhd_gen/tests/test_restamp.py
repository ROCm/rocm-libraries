# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A selector revision is re-stamped only on proof the change cannot move a prediction, and a
refusal says what changed, why it matters, and what to do instead."""
from __future__ import annotations

import copy
import hashlib
import json
import math

import pytest

pytest.importorskip("pandas")

from uhd_gen.provenance import validate_provenance
from uhd_gen.restamp import (
    GENERIC_KIND,
    NATIVE_KIND,
    format_report,
    generic_revision,
    restamp,
)

ENGINE = "hip-kernel-provider:asm_sdpa"
ARCH = "gfx942"
UED = "cbb5415b-5d0d-5ee0-997c-f7b13ab7898f"
PACK = 'p1/["gfx950"]'
THRESHOLDS = {
    "max_median_change": 0.03,
    "outlier_change": 0.10,
    "max_outlier_fraction": 0.05,
    "min_graphs": 30,
}
REMEDIES = [
    "retrain",
    "edit the restamp tool",
    "edit the revision hashing",
    "force",
]


def _kernel(name, digest):
    """A KPACK kernel as engineSelectorDocument() describes one: no source file, its code
    object located by a TOC key and pinned by a digest."""
    return {
        "priority": 1,
        "arch": ["gfx950"],
        "source_kind": 0,
        "entry_point": "",
        "source_file": "",
        "toc_key": f"{name}.toc",
        "symbol": f"{name}_kernel",
        "sha256": digest,
        "metadata": {"head_dim": 128},
    }


def _embedded(name):
    """An embedded-source kernel: compiled from `source_file`, whose bytes the document does
    not record (`"sha256": ""`)."""
    return {
        **_kernel(name, ""),
        "source_kind": 2,
        "entry_point": name,
        "source_file": f"kernels/{name}.cpp",
        "toc_key": "",
        "symbol": "",
    }


def _generic():
    """engineSelectorDocument() of an unslotted engine with one pack of two kernels."""
    return {
        "selector": GENERIC_KIND,
        "ued": {"id": UED, "revision": "1.0"},
        "kmd": {"id": "kmd-1", "revision": "1.0"},
        "umd": [{"id": "umd-1", "revision": "1.0"}],
        "graph_match": "engine.graph_match",
        "knobs": [],
        "rankers": {"tflops": {"default": {"id": "l2", "model_hash": "m1"}}},
        "matchers": {"umd-1": "engine.match"},
        "dispatches": {"d1": "engine.dispatch"},
        "packs": {
            PACK: {
                "dispatch": "d1",
                "kernels": {"k1": _kernel("a", "id-a"), "k2": _kernel("b", "id-b")},
            }
        },
    }


def _slotted():
    """A two-slot engine: `prep` holds one pack, `main` another."""
    document = _generic()
    del document["packs"]
    document["kmds"] = [
        {"slot": "prep", "id": "kmd-p", "revision": "1.0"},
        {"slot": "main", "id": "kmd-m", "revision": "1.0"},
    ]
    del document["kmd"]
    document["dispatches"] = {
        "dp": "engine.prep.dispatch",
        "dm": "engine.main.dispatch",
    }
    document["shared_workspace"] = ""
    document["slots"] = [
        {
            "name": name,
            "knobs": [],
            "rankers": {},
            "packs": {
                f'{name}/["gfx950"]': {
                    "dispatch": dispatch,
                    "kernels": {f"{name}-k": _kernel(name, f"id-{name}")},
                }
            },
        }
        for name, dispatch in (("prep", "dp"), ("main", "dm"))
    ]
    return document


def _native_dump(inputs):
    lines = "".join(f"{name}:{inputs[name]}\n" for name in sorted(inputs))
    digest = hashlib.sha256(lines.encode()).hexdigest()[:16]
    return {
        "engine": ENGINE,
        "selector_revision": f"hip-kernel-provider/asm-sdpa/{digest}",
        "selector": {"selector": NATIVE_KIND, "inputs": dict(inputs)},
    }


def _revision(document):
    return document.get("selector_revision") or generic_revision(document)


def _write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return path


def _model(tmp_path, revision, **trained):
    path = tmp_path / "model.uhd.json"
    return _write(
        path,
        {
            "version": "1.0",
            "id": "727e5401-3b99-49ff-a2fc-68fd4eedbb54",
            "name": "l1",
            "adapter": "tree_data",
            "trained_against": {"selector_revision": revision, **trained},
            "objective": "max",
            "score": {"metric": "tflops", "calibrated": True, "transform": "log1p"},
            "features_signature": [],
            "tree_data": {"artifact": "model.bin"},
        },
    )


def _corpus(tmp_path, name, revision, elapsed, *, invalid=()):
    """An immediate corpus of ENGINE: graph `g{i}` takes `elapsed[i]` ms.

    `invalid` graphs carry a numerically wrong verdict: present, but without a label.
    """
    rows = []
    for index, milliseconds in enumerate(elapsed):
        graph = f"g{index}"
        row = {
            "engine_id": 7,
            "engine_name": ENGINE,
            "graph_id": graph,
            "graph_key": graph,
            "device_id": "board",
            "arch": ARCH,
            "binding": {
                "engine": ENGINE,
                "role": "predict_engine",
                "arch": ARCH,
                "metric": "tflops",
                "selector_revision": revision,
                "trained_against": {"selector_revision": revision},
            },
            "features": {"graph.flops": 2e12},
            "avgTimeMs": milliseconds,
            "robustMeanMs": milliseconds,
            "is_valid": True,
            "selection_mode": "immediate",
            "timing_statistic": "robustMeanMs",
        }
        if graph in invalid:
            row["numerically_valid"] = False
            for label in ("avgTimeMs", "robustMeanMs"):
                row.pop(label)
        rows.append(row)
    return _write(tmp_path / f"{name}.json", rows)


def _run(
    tmp_path,
    model,
    before,
    after,
    rows=None,
    write=True,
    force=False,
    reason=None,
    **thresholds,
):
    before_path = _write(tmp_path / "before.selector.json", before)
    after_path = _write(tmp_path / "after.selector.json", after)
    return restamp(
        model,
        before_path,
        after_path,
        rows_before=rows[0] if rows else None,
        rows_after=rows[1] if rows else None,
        thresholds={**THRESHOLDS, **thresholds},
        force=force,
        reason=reason,
        write=write,
    )


def _whats(report, restampable):
    return sorted(
        group["what"]
        for group in report["changes"]
        if group["restampable"] == restampable
    )


# --------------------------------------------------------------------------------------
# Generic (UED) engines
# --------------------------------------------------------------------------------------


def _moved_toc_key(document):
    document["packs"][PACK]["kernels"]["k1"]["toc_key"] = "renamed.toc"


def _dispatch_renamed(document):
    """The pack's dispatch entry gets another id naming the same function."""
    del document["dispatches"]["d1"]
    document["dispatches"]["d2"] = "engine.dispatch"
    document["packs"][PACK]["dispatch"] = "d2"


@pytest.mark.parametrize(
    "edit, rule",
    [
        (_moved_toc_key, "toc-key-moved"),
        (_dispatch_renamed, "dispatch-renamed"),
    ],
    ids=["toc-key", "dispatch-renamed"],
)
def test_a_change_that_keeps_every_kernel_and_its_launch_is_restamped(
    tmp_path, edit, rule
):
    before = _generic()
    after = copy.deepcopy(before)
    edit(after)
    model = _model(tmp_path, generic_revision(before), **{"x-note": 1})

    report = _run(tmp_path, model, before, after)

    assert report["passed"], format_report(report)
    assert report["proof"] == "identity-preserving" and report["written"]
    assert {group["rule"] for group in report["changes"]} == {rule}
    trained = json.loads(model.read_text(encoding="utf-8"))["trained_against"]
    assert trained["selector_revision"] == generic_revision(after)
    [entry] = trained["x-restamps"]
    assert entry["member"] == "selector_revision"
    assert entry["from"] == generic_revision(before)
    assert entry["to"] == generic_revision(after)
    assert entry["proof"] == "identity-preserving"
    assert {change["rule"] for change in entry["changes"]} == {rule}
    assert trained["x-note"] == 1
    # The loader still reads what was written, and the record does not enter comparisons.
    assert validate_provenance(trained) == {
        "selector_revision": generic_revision(after)
    }


def _rebuilt(document):
    document["packs"][PACK]["kernels"]["k1"]["sha256"] = "id-a2"


def _moved_and_rebuilt(document):
    _moved_toc_key(document)
    _rebuilt(document)


def _moved_to_another_pack(document):
    """k2 moves to a new pack launched through the same dispatch function: the new pack's
    matchers, which the document does not record, may serve other graphs."""
    kernel = document["packs"][PACK]["kernels"].pop("k2")
    document["dispatches"]["d2"] = "engine.dispatch"
    document["packs"]['p2/["gfx950"]'] = {"dispatch": "d2", "kernels": {"k2": kernel}}


def _reprioritized(document):
    document["packs"][PACK]["kernels"]["k1"]["priority"] = 7


def _metadata(document):
    document["packs"][PACK]["kernels"]["k1"]["metadata"]["head_dim"] = 64


def _split_with_new_launch(document):
    """The shape of #15769: kernels move into a new pack with its own dispatch function and
    gain a second launch."""
    kernel = document["packs"][PACK]["kernels"].pop("k2")
    kernel["sources"] = {
        "prep": {"toc_key": "b.toc", "symbol": "b_kernel", "identity": "id-b"},
        "reduce": {"toc_key": "r.toc", "symbol": "r_kernel", "identity": "id-r"},
    }
    document["dispatches"]["d2"] = "engine.sink.dispatch"
    document["packs"]['p2/["gfx950"]'] = {"dispatch": "d2", "kernels": {"k2": kernel}}


def _added(document):
    document["packs"][PACK]["kernels"]["k3"] = _kernel("c", "id-c")


def _ranker(document):
    document["rankers"]["tflops"]["default"]["model_hash"] = "m2"


def _unknown_input(document):
    document["future_input"] = 1


@pytest.mark.parametrize(
    "edit, refused",
    [
        (_rebuilt, ["kernel code object changed"]),
        (
            _moved_and_rebuilt,
            [
                "kernel `toc_key` changed with its code object",
                "kernel code object changed",
            ],
        ),
        (_reprioritized, ["kernel priority changed"]),
        (_metadata, ["kernel metadata `head_dim` changed"]),
        (
            _split_with_new_launch,
            [
                "kernel now launches a different number of code objects",
                "kernel launched through another dispatch function",
            ],
        ),
        (_added, ["kernel added"]),
        (_moved_to_another_pack, ["kernel moved to another pack"]),
        (_ranker, ["`rankers` changed"]),
        (_unknown_input, ["`future_input` changed"]),
    ],
    ids=[
        "rebuilt",
        "moved-and-rebuilt",
        "priority",
        "metadata",
        "new-pack-new-dispatch-new-launch",
        "kernel-added",
        "moved-to-another-pack",
        "ranker",
        "unknown-input",
    ],
)
def test_a_change_no_rule_covers_is_refused_with_its_reason(tmp_path, edit, refused):
    before = _generic()
    after = copy.deepcopy(before)
    edit(after)
    model = _model(tmp_path, generic_revision(before))
    original = model.read_bytes()

    report = _run(tmp_path, model, before, after)

    assert not report["passed"] and not report["written"]
    assert _whats(report, False) == sorted(refused)
    assert all(group["why"] and group["examples"] for group in report["changes"])
    assert [item["action"] for item in report["advice"]] == REMEDIES
    assert model.read_bytes() == original


def _with_unpinned_kernels():
    """_generic() plus an embedded-source kernel and a multi-launch kernel whose launch
    records no digest: the shapes whose code the document does not pin."""
    document = _generic()
    kernels = document["packs"][PACK]["kernels"]
    kernels["k3"] = _embedded("e")
    kernels["k4"] = {
        **_kernel("m", ""),
        "toc_key": "",
        "symbol": "",
        "sources": {"main": {"toc_key": "m.toc", "symbol": "m_kernel", "sha256": ""}},
    }
    return document


def _repointed(document):
    document["packs"][PACK]["kernels"]["k3"]["source_file"] = "kernels/other.cpp"


def _unpinned_launch_moved(document):
    document["packs"][PACK]["kernels"]["k4"]["sources"]["main"]["toc_key"] = "x.toc"


@pytest.mark.parametrize(
    "edit, refused",
    [
        (_repointed, "kernel `source_file` changed"),
        (
            _unpinned_launch_moved,
            "a launch's TOC key changed without a recorded code identity to hold",
        ),
    ],
    ids=["embedded-source-repointed", "unpinned-launch-toc-key"],
)
def test_a_path_change_the_document_cannot_pin_is_refused(tmp_path, edit, refused):
    """An embedded source pointed at another file compiles other code, and a TOC key with
    no recorded digest may name another code object: no identity holds, so no rule may
    call the change identity-preserving."""
    before = _with_unpinned_kernels()
    after = copy.deepcopy(before)
    edit(after)
    model = _model(tmp_path, generic_revision(before))

    report = _run(tmp_path, model, before, after)

    assert not report["passed"] and _whats(report, False) == [refused]


def test_the_refusal_names_each_remedy_with_what_it_needs(tmp_path):
    before = _generic()
    after = copy.deepcopy(before)
    _reprioritized(after)
    _moved_toc_key(after)
    model = _model(tmp_path, generic_revision(before))

    report = _run(tmp_path, model, before, after)

    advice = {item["action"]: item["how"] for item in report["advice"]}
    assert "engine: kernel priority changed" in advice["edit the restamp tool"]
    assert "MakeEngine.hpp" in advice["edit the revision hashing"]
    force = advice["force"]
    assert "--force --reason" in force and "--write" in force
    assert report["selector_before"] in force and report["selector_after"] in force
    # A covered change is still listed, so the whole difference is in one place.
    assert _whats(report, True) == ["kernel's code object moved to another TOC key"]

    text = format_report(report)
    assert text.startswith(f"REFUSED: {model} is not re-stamped.")
    assert "[REFUSED] engine: kernel priority changed (x1)" in text
    assert (
        "[ok: toc-key-moved]" in text
        and "e.g. kernel k1 (a.toc): priority 1 -> 7" in text
    )
    order = [
        text.index(f"{n}. {action.capitalize()}.")
        for n, action in enumerate(REMEDIES, 1)
    ]
    assert order == sorted(order)


def test_many_instances_of_one_change_are_one_group_with_a_count(tmp_path):
    before = _generic()
    kernels = before["packs"][PACK]["kernels"]
    for index in range(10):
        kernels[f"x{index}"] = _kernel(f"x{index}", f"id-x{index}")
    after = copy.deepcopy(before)
    for kernel in after["packs"][PACK]["kernels"].values():
        kernel["priority"] = 9
    model = _model(tmp_path, generic_revision(before))

    report = _run(tmp_path, model, before, after)

    [group] = report["changes"]
    assert group["count"] == 12 and len(group["examples"]) == 3
    assert "... and 9 more" in format_report(report)


def test_slots_are_judged_slot_by_slot(tmp_path):
    before = _slotted()
    moved = copy.deepcopy(before)
    moved["slots"][0]["packs"]['prep/["gfx950"]']["kernels"]["prep-k"][
        "toc_key"
    ] = "new/prep.toc"
    model = _model(tmp_path, generic_revision(before))
    report = _run(tmp_path, model, before, moved, write=False)
    assert report["passed"], format_report(report)
    assert report["changes"][0]["scope"] == "slot 'prep' (slots/0)"

    renamed = copy.deepcopy(before)
    renamed["slots"][1]["name"] = "body"
    report = _run(tmp_path, model, before, renamed)
    assert not report["passed"] and _whats(report, False) == ["slots changed"]


def test_restamp_keeps_the_files_formatting(tmp_path):
    before = _generic()
    after = copy.deepcopy(before)
    _moved_toc_key(after)
    model = _model(tmp_path, generic_revision(before))
    original = model.read_text(encoding="utf-8")

    _run(tmp_path, model, before, after)

    written = model.read_text(encoding="utf-8")
    assert written.endswith("}\n") and written.count("\n") > original.count("\n")
    assert written.startswith('{\n  "version"')


def test_dry_run_judges_without_writing(tmp_path):
    before = _generic()
    after = copy.deepcopy(before)
    _moved_toc_key(after)
    model = _model(tmp_path, generic_revision(before))
    original = model.read_bytes()

    report = _run(tmp_path, model, before, after, write=False)

    assert report["passed"] and not report["written"]
    assert "would be re-stamped (no --write)" in format_report(report)
    assert model.read_bytes() == original


def test_a_before_document_at_another_revision_says_how_to_get_the_right_one(tmp_path):
    before = _generic()
    after = copy.deepcopy(before)
    _moved_toc_key(after)
    model = _model(tmp_path, "generic-untuned-v1/" + "0" * 64)
    original = model.read_bytes()

    report = _run(tmp_path, model, before, after)

    assert not report["passed"]
    assert "hkp-census-<arch>-TestShippedEnginePredictors" in report["problems"][0]
    assert not report["advice"]
    assert model.read_bytes() == original


def test_model_already_at_the_after_revision_is_left_alone(tmp_path):
    before = _generic()
    after = copy.deepcopy(before)
    _moved_toc_key(after)
    model = _model(tmp_path, generic_revision(after))
    original = model.read_bytes()

    report = _run(tmp_path, model, before, after)

    assert report["passed"] and report["already_current"]
    assert model.read_bytes() == original


def test_documents_of_another_engine_are_refused(tmp_path):
    before = _generic()
    after = copy.deepcopy(before)
    after["ued"]["id"] = "another"
    model = _model(tmp_path, generic_revision(before))
    assert "different engines" in _run(tmp_path, model, before, after)["problems"][0]

    another = "0f0f0f0f-0000-4000-8000-000000000001"
    other = _model(
        tmp_path,
        generic_revision(before),
        ued={"id": another, "revision": "1.0"},
        kmd={"id": "0f0f0f0f-0000-4000-8000-000000000002", "revision": "1.0"},
        umd=[],
    )
    moved = copy.deepcopy(before)
    _moved_toc_key(moved)
    assert f"trained on the engine of UED {another}" in (
        _run(tmp_path, other, before, moved)["problems"][0]
    )


def test_a_file_that_is_no_selector_document_says_what_one_is(tmp_path):
    model = _model(tmp_path, generic_revision(_generic()))

    report = _run(tmp_path, model, {"selector": "other"}, _generic())

    assert not report["passed"]
    assert "selector_revisions/<engine>.<arch>.selector.json" in report["problems"][0]


# --------------------------------------------------------------------------------------
# --force --reason
# --------------------------------------------------------------------------------------

KMD = {"id": "0f0f0f0f-0000-4000-8000-0000000000a1", "revision": "1.0"}
UMD = {"id": "0f0f0f0f-0000-4000-8000-0000000000a2", "revision": "1.0"}


def _described():
    """_generic() with KMD and UMD ids the loader accepts (UUIDs)."""
    document = _generic()
    document["kmd"] = dict(KMD)
    document["umd"] = [dict(UMD)]
    document["matchers"] = {UMD["id"]: "engine.match"}
    return document


def _described_model(tmp_path, document):
    return _model(
        tmp_path,
        generic_revision(document),
        ued=dict(document["ued"]),
        kmd=dict(KMD),
        umd=[dict(UMD)],
    )


def test_force_restamps_a_change_no_rule_covers_and_records_what_was_not_proven(
    tmp_path,
):
    before = _described()
    after = copy.deepcopy(before)
    _rebuilt(after)
    model = _described_model(tmp_path, before)

    report = _run(
        tmp_path, model, before, after, force=True, reason="kernel rebuilt, same ISA"
    )

    assert report["passed"] and report["forced"] and report["written"]
    assert report["reason"] == "kernel rebuilt, same ISA" and not report["breaks"]
    assert "not covered by a rule" in report["unproven"][0]
    trained = json.loads(model.read_text(encoding="utf-8"))["trained_against"]
    assert trained["selector_revision"] == generic_revision(after)
    [entry] = trained["x-restamps"]
    assert entry["member"] == "selector_revision" and entry["proof"] == "forced"
    assert entry["reason"] == "kernel rebuilt, same ISA"
    assert entry["unproven"] == report["unproven"]
    assert entry["changes"][0]["what"] == "kernel code object changed"
    text = format_report(report)
    assert text.startswith(f"FORCED: {model} RE-STAMPED WITHOUT PROOF.")
    assert "retrain" in text.splitlines()[text.splitlines().index("") - 1]


def test_force_never_stamps_a_model_whose_descriptors_broke(tmp_path):
    before = _described()
    after = copy.deepcopy(before)
    _rebuilt(after)
    after["kmd"]["revision"] = "2.0"  # a breaking KMD revision
    model = _described_model(tmp_path, before)
    original = model.read_bytes()

    report = _run(tmp_path, model, before, after, force=True, reason="try")

    assert not report["passed"] and not report["written"]
    [problem] = report["breaks"]
    assert problem.startswith("the loader would still disable the model:")
    assert "trained_against.kmd" in problem and problem in report["problems"]
    assert model.read_bytes() == original


def test_force_never_stamps_over_a_withdrawn_knob(tmp_path):
    """Removing or renaming a knob is breaking even when no descriptor revision says so."""
    before = _described()
    before["knobs"] = ["block_m", "tile_k"]
    renamed = copy.deepcopy(before)
    renamed["knobs"] = ["block_m", "tile_kk"]
    model = _described_model(tmp_path, before)
    original = model.read_bytes()

    report = _run(tmp_path, model, before, renamed, force=True, reason="try")

    assert not report["passed"] and not report["written"]
    [problem] = report["breaks"]
    assert "removed or renamed knob(s) 'tile_k' (engine)" in problem
    assert model.read_bytes() == original


def _slot_knobs_emptied(document):
    document["slots"][1]["knobs"] = []


def _slot_renamed(document):
    document["slots"][1]["name"] = "core"


def _slot_removed(document):
    del document["slots"][1]


@pytest.mark.parametrize("edit", [_slot_knobs_emptied, _slot_renamed, _slot_removed])
def test_force_never_stamps_over_a_knob_a_slot_withdrew(tmp_path, edit):
    before = _slotted()
    before["slots"][1]["knobs"] = ["split"]
    after = copy.deepcopy(before)
    edit(after)
    model = _model(tmp_path, generic_revision(before))
    original = model.read_bytes()

    report = _run(tmp_path, model, before, after, force=True, reason="try")

    assert not report["passed"] and not report["written"]
    assert any("'split' (slot 'main')" in item for item in report["breaks"])
    assert model.read_bytes() == original
    # Force itself was refused: only retraining (or fixing the engine) is offered.
    assert [item["action"] for item in report["advice"]] == ["retrain"]
    assert "--force" not in report["advice"][0]["how"]
    assert "restore the withdrawn knob" in report["advice"][0]["how"]


def test_a_selector_axis_that_cannot_be_judged_blocks_a_passing_semantics_axis(
    tmp_path,
):
    model = _model(tmp_path, generic_revision(_generic()))
    document = json.loads(model.read_text(encoding="utf-8"))
    # The semantics axis passes (unread): no feature it reads changed, and a time label.
    document["features_signature"] = ["$rmsnorm.rows"]
    document["score"]["metric"] = "time"
    document["objective"] = "min"
    _write(model, document)
    original = model.read_bytes()

    report = _run(tmp_path, model, {"selector": "other"}, _generic())

    assert report["semantics"]["proof"] == "unread"
    assert not report["passed"] and not report["written"]
    assert model.read_bytes() == original


def _with_history(model, history):
    document = json.loads(model.read_text(encoding="utf-8"))
    document["trained_against"]["x-restamps"] = history
    _write(model, document)


def test_a_restamp_appends_to_the_models_history(tmp_path):
    before = _generic()
    after = copy.deepcopy(before)
    _moved_toc_key(after)
    model = _model(tmp_path, generic_revision(before))
    earlier = [
        {"member": "selector_revision", "from": "a", "to": "b", "proof": "forced"},
        {"member": "feature_semantics_revision", "from": 1, "to": 2, "proof": "unread"},
    ]
    _with_history(model, copy.deepcopy(earlier))

    report = _run(tmp_path, model, before, after)

    assert report["passed"] and report["written"], format_report(report)
    history = json.loads(model.read_text(encoding="utf-8"))["trained_against"][
        "x-restamps"
    ]
    assert history[:2] == earlier and len(history) == 3
    assert history[2]["member"] == "selector_revision"
    assert history[2]["to"] == generic_revision(after)


def test_a_history_that_is_not_an_array_is_refused(tmp_path):
    before = _generic()
    after = copy.deepcopy(before)
    _moved_toc_key(after)
    model = _model(tmp_path, generic_revision(before))
    _with_history(model, {"member": "selector_revision"})
    original = model.read_bytes()

    report = _run(tmp_path, model, before, after)

    assert not report["passed"] and not report["written"]
    assert "x-restamps is not an array" in report["problems"][0]
    assert model.read_bytes() == original


def test_force_restamps_an_added_knob(tmp_path):
    before = _described()
    before["knobs"] = ["block_m"]
    after = copy.deepcopy(before)
    after["knobs"] = ["block_m", "tile_k"]
    model = _described_model(tmp_path, before)

    report = _run(tmp_path, model, before, after, force=True, reason="additive knob")

    assert report["passed"] and report["forced"] and report["written"]
    assert not report["breaks"]
    trained = json.loads(model.read_text(encoding="utf-8"))["trained_against"]
    assert trained["selector_revision"] == generic_revision(after)


@pytest.mark.parametrize("reason", [None, "", "  "])
def test_force_without_a_reason_is_refused(tmp_path, reason):
    before = _generic()
    after = copy.deepcopy(before)
    _rebuilt(after)
    model = _model(tmp_path, generic_revision(before))
    original = model.read_bytes()

    report = _run(tmp_path, model, before, after, force=True, reason=reason)

    assert not report["passed"] and not report["written"]
    assert "--force needs --reason" in report["problems"][0]
    assert model.read_bytes() == original


def test_both_axes_are_judged_before_either_is_written(tmp_path):
    before = _generic()
    after = copy.deepcopy(before)
    _moved_toc_key(after)
    model = _model(tmp_path, generic_revision(before))
    document = json.loads(model.read_text(encoding="utf-8"))
    document["features_signature"] = ["$graph.flops"]
    _write(model, document)
    original = model.read_bytes()

    # The selector change is proven; the semantics one is not (no rows), so neither lands.
    report = _run(tmp_path, model, before, after)
    assert not report["passed"] and not report["written"]
    assert report["proof"] == "identity-preserving"
    assert "--rows-before" in report["problems"][0]
    assert model.read_bytes() == original

    rows = [
        {"benchmark": f"g{i}", "features": {"graph.flops": 1e9 * (i + 1)}}
        for i in range(30)
    ]
    corpus = _write(tmp_path / "graphs.json", rows)
    report = _run(tmp_path, model, before, after, rows=(corpus, corpus))
    assert report["passed"] and report["written"], format_report(report)
    trained = json.loads(model.read_text(encoding="utf-8"))["trained_against"]
    assert trained["selector_revision"] == generic_revision(after)
    assert trained["feature_semantics_revision"] == report["semantics"]["to"]
    assert [(e["member"], e["proof"]) for e in trained["x-restamps"]] == [
        ("selector_revision", "identity-preserving"),
        ("feature_semantics_revision", "measured-identity"),
    ]


# --------------------------------------------------------------------------------------
# Native source-digest engines
# --------------------------------------------------------------------------------------


def _native_pair(*, changed=("src/Plan.hpp",)):
    old = {"src/Plan.hpp": "01", "src/Other.hpp": "02", "kernels/a.co": "03"}
    new = {**old, **{name: "ff" for name in changed}}
    return _native_dump(old), _native_dump(new)


GRAPHS = 40


def _same(count=GRAPHS):
    return [2.0 + index * 0.01 for index in range(count)]


def _rows(tmp_path, before, after, now, then=None, **kwargs):
    return (
        _corpus(tmp_path, "rows_before", before["selector_revision"], then or _same()),
        _corpus(tmp_path, "rows_after", after["selector_revision"], now, **kwargs),
    )


def test_native_soft_change_without_rows_is_refused(tmp_path):
    before, after = _native_pair()
    model = _model(tmp_path, before["selector_revision"])
    original = model.read_bytes()

    report = _run(tmp_path, model, before, after)

    assert not report["passed"] and "--rows-before" in report["problems"][0]
    [group] = report["changes"]
    assert group["what"] == "host source changed"
    assert group["examples"] == ["src/Plan.hpp (changed)"]
    assert model.read_bytes() == original


def test_native_soft_change_with_matching_labels_is_restamped(tmp_path):
    before, after = _native_pair()
    model = _model(tmp_path, before["selector_revision"])
    # One graph drifts by 20%: an outlier, well inside the 5% allowance of 40 graphs.
    now = _same()
    now[0] *= 1.2
    rows = _rows(tmp_path, before, after, now)

    report = _run(tmp_path, model, before, after, rows)

    assert report["passed"] and report["proof"] == "measured-parity"
    assert report["parity"]["graphs"] == GRAPHS
    assert report["parity"]["median_change"] == 0.0
    assert report["parity"]["outlier_fraction"] == 1 / GRAPHS
    trained = json.loads(model.read_text(encoding="utf-8"))["trained_against"]
    assert trained["selector_revision"] == after["selector_revision"]
    entry = trained["x-restamps"][0]
    assert entry["proof"] == "measured-parity"
    assert entry["changes"] == [
        {
            "scope": "engine",
            "what": "host source changed",
            "rule": "measured-parity",
            "count": 1,
        }
    ]
    assert entry["parity"] == report["parity"]


def test_native_parity_failure_is_refused_with_the_remedies(tmp_path):
    before, after = _native_pair()
    model = _model(tmp_path, before["selector_revision"])
    original = model.read_bytes()
    # Every graph is 8% slower: under the outlier line, over the median allowance.
    rows = _rows(tmp_path, before, after, [value * math.exp(0.08) for value in _same()])

    report = _run(tmp_path, model, before, after, rows)

    assert not report["passed"] and "median" in report["problems"][0]
    assert [item["action"] for item in report["advice"]] == REMEDIES
    assert "AsmSdpaSelectorRevision.cmake" in report["advice"][2]["how"]
    assert "L1_MODEL_IDS" in report["advice"][0]["how"]
    assert model.read_bytes() == original


def test_too_many_outliers_are_refused(tmp_path):
    before, after = _native_pair()
    model = _model(tmp_path, before["selector_revision"])
    now = _same()
    for index in range(4):  # 10% of 40 graphs, over the 5% allowance
        now[index] *= 1.5

    report = _run(tmp_path, model, before, after, _rows(tmp_path, before, after, now))

    assert not report["passed"] and "changed by more than" in report["problems"][0]


def test_a_loosened_outlier_limit_is_recorded_in_the_model(tmp_path):
    """A limit loosened for noisy hardware is the restamp's evidence too: the model records
    what its parity was judged against."""
    before, after = _native_pair()
    model = _model(tmp_path, before["selector_revision"])
    now = _same()
    for index in range(3):  # 7.5% of 40 graphs: over the default 5%, under 10%
        now[index] *= 1.5

    report = _run(
        tmp_path,
        model,
        before,
        after,
        _rows(tmp_path, before, after, now),
        max_outlier_fraction=0.10,
    )

    assert report["passed"]
    entry = json.loads(model.read_text(encoding="utf-8"))["trained_against"][
        "x-restamps"
    ][0]
    assert entry["parity"]["outlier_fraction"] == 3 / GRAPHS
    assert entry["parity"]["thresholds"] == {**THRESHOLDS, "max_outlier_fraction": 0.10}


def test_parity_on_too_few_graphs_is_refused(tmp_path):
    before, after = _native_pair()
    model = _model(tmp_path, before["selector_revision"])
    rows = _rows(tmp_path, before, after, _same(10), _same(10))

    report = _run(tmp_path, model, before, after, rows)

    assert not report["passed"] and "at least 30" in report["problems"][0]


def test_newly_served_graph_is_refused_but_newly_declined_is_counted(tmp_path):
    before, after = _native_pair()
    model = _model(tmp_path, before["selector_revision"])

    declined = _rows(tmp_path, before, after, _same(), invalid={"g0"})
    report = _run(tmp_path, model, before, after, declined)
    assert report["passed"]
    assert report["parity"]["newly_declined"] == 1
    assert report["parity"]["graphs"] == GRAPHS - 1

    served = (
        _corpus(
            tmp_path,
            "served_before",
            before["selector_revision"],
            _same(),
            invalid={"g0"},
        ),
        _corpus(tmp_path, "served_after", after["selector_revision"], _same()),
    )
    model = _model(tmp_path, before["selector_revision"])
    report = _run(tmp_path, model, before, after, served)
    assert not report["passed"] and "not served at the old one" in report["problems"][0]


def test_a_graph_the_old_corpus_never_measured_is_reported_not_judged(tmp_path):
    before, after = _native_pair()
    model = _model(tmp_path, before["selector_revision"])
    rows = (
        _corpus(tmp_path, "rows_before", before["selector_revision"], _same()),
        _corpus(tmp_path, "rows_after", after["selector_revision"], _same(GRAPHS + 1)),
    )

    report = _run(tmp_path, model, before, after, rows)

    assert report["passed"], report["problems"]
    assert report["parity"]["unmatched"] == 1 and report["parity"]["newly_served"] == 0


def test_rows_collected_at_another_revision_prove_nothing(tmp_path):
    before, after = _native_pair()
    model = _model(tmp_path, before["selector_revision"])
    rows = (
        _corpus(tmp_path, "rows_before", before["selector_revision"], _same()),
        _corpus(tmp_path, "rows_after", before["selector_revision"], _same()),
    )

    report = _run(tmp_path, model, before, after, rows)

    assert (
        not report["passed"]
        and "not " + after["selector_revision"] in report["problems"][0]
    )


@pytest.mark.parametrize(
    "name, what",
    [
        ("kernels/a.co", "code object changed"),
        ("src/tuning.csv", "kernel configuration table changed"),
        ("codegen.py", "kernel table generator changed"),
    ],
)
def test_native_hard_change_is_refused_even_with_perfect_rows(tmp_path, name, what):
    before, after = _native_pair(changed=(name,))
    model = _model(tmp_path, before["selector_revision"])
    original = model.read_bytes()

    report = _run(
        tmp_path, model, before, after, _rows(tmp_path, before, after, _same())
    )

    assert not report["passed"] and _whats(report, False) == [what]
    assert model.read_bytes() == original


def test_changed_selector_kind_is_refused(tmp_path):
    before = {**_native_dump({"a.cpp": "01"})}
    before["selector"] = _generic()
    before["selector_revision"] = generic_revision(before["selector"])
    after = _native_dump({"a.cpp": "01"})
    model = _model(tmp_path, before["selector_revision"])

    report = _run(tmp_path, model, before, after)

    assert not report["passed"] and _whats(report, False) == ["selector kind changed"]


def test_inconsistent_dump_is_flagged_but_does_not_decide(tmp_path):
    """The CMake serializer is authoritative: a dump whose recorded revision is not its own
    hash is reported, and the recorded revision is the one written."""
    before, after = _native_pair()
    after["selector_revision"] = "hip-kernel-provider/asm-sdpa/" + "1" * 16
    model = _model(tmp_path, before["selector_revision"])

    report = _run(
        tmp_path, model, before, after, _rows(tmp_path, before, after, _same())
    )

    assert report["passed"], format_report(report)
    assert report["verified"] == {"before": True, "after": False}


def test_dumps_of_different_engines_are_refused(tmp_path):
    before, after = _native_pair()
    after["engine"] = "other:engine"
    model = _model(tmp_path, before["selector_revision"])

    report = _run(tmp_path, model, before, after)

    assert not report["passed"] and "different engines" in report["problems"][0]


# --------------------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------------------


def test_command_exits_nonzero_on_refusal_and_zero_on_restamp(tmp_path, capsys):
    # The rest of the suite needs only pandas; the CLI module also imports the LightGBM
    # converter, so only this test needs its dependencies.
    pytest.importorskip("lightgbm")
    pytest.importorskip("flatbuffers")
    from uhd_gen.__main__ import main

    before = _generic()
    soft, hard = copy.deepcopy(before), copy.deepcopy(before)
    _moved_toc_key(soft)
    _rebuilt(hard)
    model = _model(tmp_path, generic_revision(before))
    arguments = ["restamp", str(model), "--selector-before"]
    before_path = str(_write(tmp_path / "b.json", before))

    refused = [*arguments, before_path, "--selector-after"]
    assert main([*refused, str(_write(tmp_path / "hard.json", hard)), "--write"]) == 1
    printed = capsys.readouterr().out
    assert "REFUSED" in printed and "What to do instead, in this order:" in printed

    report = tmp_path / "report.json"
    assert (
        main(
            [
                *arguments,
                before_path,
                "--selector-after",
                str(_write(tmp_path / "a.json", soft)),
                "--report",
                str(report),
                "--write",
            ]
        )
        == 0
    )
    written = json.loads(report.read_text(encoding="utf-8"))
    assert written["schema"] == "uhd_gen.restamp_report/3" and written["written"]
    assert written["to"] == generic_revision(soft)
