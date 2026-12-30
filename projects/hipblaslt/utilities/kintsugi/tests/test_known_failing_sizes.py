# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The known failing sizes of a challenge set under the current name, and a set, a plan and a
summary of results that were published under the earlier one; CPU fakes only.

A stored set is held to exactly what the writer of its manifest schema published. The tests
edit a set of each schema, also into the other schema's spelling of one name, and each edit
is refused."""

import copy
import json

import pytest
from kintsugi.advisor.zeroshot import acceptance, challenge, evaluation, names

from . import zeroshot_fakes as fakes
from .test_evaluation_names import (
    _as_recorded_earlier,
    _derived_now,
    _earlier_plan,
    _earlier_summary,
)
from .test_mechanized import (  # noqa: F401 - every test runs as a library-free session does
    BAR,
    HELP,
    LABEL,
    _frozen_job,
    _replay,
    _rows,
    _sha,
    _write,
    methodology,
    session_guard,
)

FRESH, KNOWN_FAILING = challenge.FRESH, challenge.KNOWN_FAILING
DRAW = {"draws": 8, "per_stratum": 1}
FILES = ("manifest.json", "sizes.json")
# What manifest schema 3 called the known failing sizes, and the sentence it stated.
EARLIER_SCHEMA = "kintsugi.challenge-manifest/3"
EARLIER_SAMPLE, EARLIER_STRATUM, EARLIER_COUNTS = "residual-hole", "hole", "residual_holes"
EARLIER_EXCLUDED = (
    "every size a search of the job gave its scorer, from each library's record: the splits, "
    "the probes, each round's adversarial sample and feedback, and the sizes a failed search "
    "had scored; a residual hole is never a fresh case"
)
EDITED = "evaluation/challenge/manifest.json or sizes.json was edited: "
# What each manifest schema calls the known failing sizes. The fields are its id, the sample,
# the stratum, the key of the counts and the sentence on what is excluded.
TODAY = (challenge.SCHEMA, KNOWN_FAILING, KNOWN_FAILING, "known_failing_sizes", challenge.EXCLUDED)
EARLIER = (EARLIER_SCHEMA, EARLIER_SAMPLE, EARLIER_STRATUM, EARLIER_COUNTS, EARLIER_EXCLUDED)
# A stored set by its schema, with its own names and the other schema's.
FORMS = {"schema 4": (TODAY, EARLIER), "schema 3": (EARLIER, TODAY)}


def _counts(found):
    return {EARLIER_SAMPLE if name == KNOWN_FAILING else name: n for name, n in found.items()}


def _earlier(manifest, sizes):
    """``(manifest, sizes)`` as manifest schema 3 published this set, with the known failing
    sizes under their earlier names and the sha256 of the sizes so written."""
    sizes = [
        (
            dict(size, sample=EARLIER_SAMPLE, stratum=EARLIER_STRATUM)
            if size["sample"] == KNOWN_FAILING
            else dict(size)
        )
        for size in sizes
    ]
    manifest = copy.deepcopy(manifest)
    manifest[EARLIER_COUNTS] = manifest.pop("known_failing_sizes")
    manifest.update(
        schema=EARLIER_SCHEMA,
        pairs={pair: _counts(found) for pair, found in manifest["pairs"].items()},
        samples=_counts(manifest["samples"]),
        excluded=EARLIER_EXCLUDED,
        sizes_sha256=challenge._digest(sizes),
    )
    return manifest, sizes


def _store(out, manifest, sizes):
    """Write a set where ``challenge.draw`` publishes one, as it writes it."""
    directory = out / challenge.DIRECTORY
    (directory / "sizes.json").write_text(json.dumps(sizes, indent=0) + "\n")
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


def _bytes(out):
    return [(out / challenge.DIRECTORY / name).read_bytes() for name in FILES]


def _drawn(tmp_path, monkeypatch, **install):
    """``(out, manifest, sizes)`` of a frozen fixture job and the set that ``challenge.draw``
    publishes for it."""
    _, _, out = _frozen_job(tmp_path, monkeypatch, **install)
    drawn = challenge.draw(out, **DRAW)
    assert drawn["status"] == "drawn"
    return out, drawn["manifest"], drawn["sizes"]


def test_a_set_names_the_known_failing_sizes(tmp_path, monkeypatch):
    out, manifest, sizes = _drawn(tmp_path, monkeypatch)
    failing = [size for size in sizes if size["sample"] == KNOWN_FAILING]
    assert KNOWN_FAILING == "known_failing" and failing
    assert {size["sample"] for size in sizes} == {FRESH, KNOWN_FAILING}
    assert {size["stratum"] for size in failing} == {KNOWN_FAILING}
    assert all(size["stratum"] != KNOWN_FAILING for size in sizes if size["sample"] == FRESH)
    assert manifest["schema"] == challenge.SCHEMA == "kintsugi.challenge-manifest/4"
    assert manifest["samples"] == {FRESH: len(sizes) - len(failing), KNOWN_FAILING: len(failing)}
    assert all(set(counts) == {FRESH, KNOWN_FAILING} for counts in manifest["pairs"].values())
    assert {pair: found["kept"] for pair, found in manifest["known_failing_sizes"].items()} == {
        pair: counts[KNOWN_FAILING] for pair, counts in manifest["pairs"].items()
    }
    assert manifest["excluded"] == challenge.EXCLUDED
    # No earlier name is written, as a key, as a value or in the sentence.
    written = b"".join(_bytes(out)).decode()
    for earlier in ("residual", '"hole"', "adversarial"):
        assert earlier not in written
    # The stored set is the one returned, and a second call returns it again.
    assert [json.loads(data) for data in _bytes(out)] == [manifest, sizes]
    again = challenge.draw(out, **DRAW)
    assert again["status"] == "existing"
    assert (again["manifest"], again["sizes"]) == (manifest, sizes)


def test_a_set_published_under_the_earlier_names_verifies_and_reads_as_todays(
    tmp_path, monkeypatch
):
    out, manifest, sizes = _drawn(tmp_path, monkeypatch)
    earlier = _earlier(manifest, sizes)
    renamed = [size for size in earlier[1] if size["sample"] == EARLIER_SAMPLE]
    assert renamed and {size["stratum"] for size in renamed} == {EARLIER_STRATUM}
    # The stored sizes carry the earlier names, so their sha256 is another one.
    assert earlier[0]["sizes_sha256"] != manifest["sizes_sha256"]
    _store(out, *earlier)
    stored = _bytes(out)
    again = challenge.draw(out, **DRAW)
    assert again["status"] == "existing"
    # The current names, and the sha256 of the sizes as they are stored.
    assert again["sizes"] == sizes
    assert again["manifest"] == dict(manifest, sizes_sha256=earlier[0]["sizes_sha256"])
    assert _bytes(out) == stored  # a published set is never rewritten
    # The one place that knows the earlier names gives the same reading, once or twice,
    # and the same earlier form of the current set (whose sha256 the challenge takes again).
    found = names.current("sizes", {"manifest": earlier[0], "sizes": earlier[1]})
    assert found == {"manifest": again["manifest"], "sizes": sizes}
    assert names.current("sizes", found) == found
    before = names.earlier("sizes", {"manifest": manifest, "sizes": sizes})
    assert _exact(before["sizes"]) == _exact(earlier[1])
    assert before["manifest"]["sizes_sha256"] == manifest["sizes_sha256"]
    assert _exact(dict(before["manifest"], sizes_sha256=earlier[0]["sizes_sha256"])) == _exact(
        earlier[0]
    )
    # It is never redrawn with other parameters, like a set of the current schema.
    with pytest.raises(challenge.ChallengeError, match="never redrawn"):
        challenge.draw(out, draws=9, per_stratum=1)
    assert _bytes(out) == stored


def _exact(document):
    return json.dumps(document, sort_keys=True)


def _edit(name, manifest, sizes, own, other):
    """One edit of a stored set that has the names ``own`` (``other`` holds the other schema's).
    All but ``size`` and ``sha256`` leave the sha256 the manifest states that of its sizes."""
    _, sample, stratum, counts, _ = own
    failing = next(size for size in sizes if size["sample"] == sample)
    fresh = next(size for size in sizes if size["sample"] == FRESH)
    pair = f"{failing['type']} {failing['layout']}"
    found = manifest["pairs"][pair]
    if name == "size":  # one size changed under the manifest as it was
        fresh["m"] += 1
        return
    if name == "sha256":
        manifest["sizes_sha256"] = "0" * 64
        return
    if name == "size, signed":
        fresh["m"] += 1
    elif name == "promoted":  # a known failing size relabelled as an independent case
        failing["sample"] = FRESH
        found[FRESH], found[sample] = found[FRESH] + 1, found[sample] - 1
    elif name == "dropped":  # one known failing size left out, and not counted as kept
        sizes.remove(failing)
        found[sample] -= 1
        manifest[counts][pair]["kept"] -= 1
    elif name == "stratum":  # a fresh size under the stratum of the known failing ones
        fresh["stratum"] = stratum
    elif name == "counts":
        manifest[counts][pair]["recorded"] += 1
    elif name == "both keys":  # the counts under the other schema's key as well
        manifest[other[3]] = copy.deepcopy(manifest[counts])
    elif name == "sentence":
        manifest["excluded"] += "."
    elif name == "seed":
        manifest["seed"] += 1
    elif name == "order":
        sizes.reverse()
    # One name in the other schema's spelling, everything else as it was.
    elif name == "other schema":
        manifest["schema"] = other[0]
    elif name == "other sample":  # of one known failing size, its stratum left
        failing["sample"] = other[1]
    elif name == "other stratum":  # of one known failing size, its sample left
        failing["stratum"] = other[2]
    elif name == "other key":
        manifest[other[3]] = manifest.pop(counts)
    elif name == "other count":  # the name of the sample in one pair's counts
        found[other[1]] = found.pop(sample)
    elif name == "other sentence":
        manifest["excluded"] = other[4]
    # A value of another JSON type that Python holds equal to the one published.
    elif name == "float":
        fresh["m"] = float(fresh["m"])
    elif name == "true":
        assert found[sample] == 1 and found[sample] is not True
        found[sample] = True
    else:
        raise AssertionError(name)
    if name in ("promoted", "dropped"):
        totals = manifest["pairs"].values()
        manifest["samples"] = {s: sum(c[s] for c in totals) for s in (FRESH, sample)}
    manifest["sizes"] = len(sizes)
    manifest["sizes_sha256"] = challenge._digest(sizes)


# The edits that leave the sha256 the manifest states other than that of the stored sizes.
UNSEALED = ("size", "sha256")
EDITS = (*UNSEALED, "size, signed", "promoted", "dropped", "stratum", "counts", "both keys")
EDITS += ("sentence", "seed", "order", "other schema", "other sample", "other stratum")
EDITS += ("other key", "other count", "other sentence", "float", "true")


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("edit", EDITS)
def test_an_edited_set_is_refused_whichever_schema_it_declares(tmp_path, monkeypatch, form, edit):
    own, other = FORMS[form]
    out, manifest, sizes = _drawn(tmp_path, monkeypatch)
    published = _earlier(manifest, sizes) if own is EARLIER else (manifest, sizes)
    assert published[0]["schema"] == own[0]
    edited = copy.deepcopy(published)
    _edit(edit, *edited, own, other)
    assert _exact(edited) != _exact(published)
    _store(out, *edited)
    stored = _bytes(out)
    with pytest.raises(challenge.ChallengeError) as refused:
        challenge.draw(out, **DRAW)
    words = "sizes.json does not match" if edit in UNSEALED else "not the set this freeze draws"
    assert str(refused.value) == EDITED + words
    assert _bytes(out) == stored  # neither served nor replaced
    # The set as it was published verifies again, and reads under the current names.
    _store(out, *published)
    again = challenge.draw(out, **DRAW)
    assert again["status"] == "existing" and _exact(again["sizes"]) == _exact(sizes)
    assert _exact(again["manifest"]) == _exact(
        dict(manifest, sizes_sha256=published[0]["sizes_sha256"])
    )


def test_a_set_of_another_schema_is_another_protocol(tmp_path, monkeypatch):
    out, manifest, sizes = _drawn(tmp_path, monkeypatch)
    earlier = _earlier(manifest, sizes)
    for schema in ("kintsugi.challenge-manifest/2", "kintsugi.challenge-manifest/5", None):
        _store(out, dict(earlier[0], schema=schema), earlier[1])
        with pytest.raises(challenge.ChallengeError, match="another sampling protocol, or none"):
            challenge.draw(out, **DRAW)


def _evaluation_fakes(monkeypatch):
    monkeypatch.setattr(evaluation, "scorer_identity", lambda: fakes.SCORER_MODULE)
    monkeypatch.setattr(evaluation, "predict", _replay())
    monkeypatch.setattr(evaluation, "predict_baseline", fakes.baseline_replay)


def _resign(out, document):
    """Store ``document`` as the job's plan, with the receipt that names it; its sha256."""
    path, kept = out / "evaluation/plan.json", out / "evaluation/receipt.json"
    for stored in (path, kept):
        stored.chmod(0o644)
    path.write_text(json.dumps(document, indent=1) + "\n")
    kept.write_text(json.dumps(dict(fakes.load(kept), plan_sha256=_sha(path))) + "\n")
    return _sha(path)


@pytest.mark.generator
def test_a_plan_and_a_summary_under_the_earlier_name_still_hold(tmp_path, monkeypatch):
    """The evaluation of a job whose challenge set, plan and summary of results were
    published under the earlier name of the known failing sizes."""
    _evaluation_fakes(monkeypatch)
    _, _, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    drawn = challenge.draw(out, **DRAW)
    earlier = _earlier(drawn["manifest"], drawn["sizes"])
    _store(out, *earlier)
    issued = evaluation.plan(out, methodology(), help_text=HELP, acceptance_criteria=BAR)
    # The plan names the sizes it was made over by the sha256 of the stored set.
    assert issued["label"] == "acceptance"
    assert issued["evaluation_sizes_sha256"] == earlier[0]["sizes_sha256"]
    # The plan in its earlier form, written out by hand (``_earlier_plan``, which reads no
    # rule of ``names``). It has every earlier name, the criteria under their earlier schema
    # id, its cases of the known failing sizes under the earlier sample name, and the receipt
    # of those bytes. A plan of the current schema that held the earlier sample name would be
    # neither form.
    today = fakes.load(out / "evaluation/plan.json")
    known = [e["id"] for e in today["steps"]["timing"] if e["sample"] == KNOWN_FAILING]
    document = _earlier_plan(today)
    assert names.written_earlier("plan", document) and not names.written_earlier("plan", today)
    assert document["gates"]["document"]["schema"] == "kintsugi.promotion-bar/1"
    assert not [e for e in document["steps"]["timing"] if e["sample"] == KNOWN_FAILING]
    cases = [e for e in document["steps"]["timing"] if e["sample"] == EARLIER_SAMPLE]
    assert cases and [e["id"] for e in cases] == known
    assert len(cases) % 2 == 0  # each case on both sides
    receipt = _resign(out, document)
    assert receipt != issued["plan_sha256"]
    # It is what its inputs produce, read under the current names; its sha256 is of its bytes.
    # The plan a caller gets is the current derivation, with the criteria as they were registered.
    check = evaluation._verified(out)[1]
    expected = _derived_now(today, document)
    planned, digest = evaluation.check_plan(out, check, receipt)
    assert digest == receipt and planned == expected
    assert {entry["sample"] for entry in planned["steps"]["timing"]} >= {FRESH, KNOWN_FAILING}
    # In results recorded under it the known failing sizes are summarized apart, by their name.
    recorded = evaluation.record(out, _write(out, _rows(out, receipt)), plan_sha256=receipt)
    assert recorded["status"] == "checks_passed", recorded["reasons"][:5]
    speedup = recorded["speedup"]
    assert speedup["passes"] is True
    assert speedup["fresh"]["measured"] == speedup["fresh"]["cases"]
    assert speedup["known_failing_sizes"]["cases"] == len(cases) // 2
    assert speedup["known_failing_sizes"]["measured"] == len(cases) // 2
    assert EARLIER_COUNTS not in speedup
    summary = out / "evaluation/results.json"
    assert fakes.load(summary) == recorded
    # The result set as an earlier record stored it (its directory, its names). What it
    # produces is what was recorded, under the sha256 of the file in that form.
    _, stored_sha256 = _as_recorded_earlier(out)
    produced = copy.deepcopy(recorded)
    produced["result_set_sha256"] = produced["result_sets"][0]["sha256"] = stored_sha256
    assert evaluation.review(out, plan_sha256=receipt) == produced
    # A summary in its earlier form (by hand, ``_earlier_summary``) holds the known failing
    # sizes under the earlier key. It is the summary of this plan and these result sets all
    # the same.
    stored = _earlier_summary(produced)
    assert stored["bar"][EARLIER_COUNTS] == speedup["known_failing_sizes"]
    assert "known_failing_sizes" not in stored["bar"] and "speedup" not in stored
    summary.write_text(json.dumps(stored, indent=1) + "\n")
    checks = acceptance.check(out, receipt)["checks"]
    assert checks["plan"]["status"] == "pass", checks["plan"]
    assert checks["results"]["status"] == "pass", checks["results"]
    assert checks["acceptance_criteria"]["status"] == "pass", checks["acceptance_criteria"]
    assert evaluation.review(out, plan_sha256=receipt)["speedup"] == speedup
    # One with another count under that key is not.
    stored["bar"][EARLIER_COUNTS]["cases"] += 1
    summary.write_text(json.dumps(stored, indent=1) + "\n")
    assert acceptance.check(out, receipt)["checks"]["results"] == {
        "status": "fail",
        "detail": "results.json is not what the plan and the stored result sets produce",
    }
    # A case of the known failing sizes relabelled fresh in the plan, receipt to match, is
    # not the plan the stored set produces. (A plan of an earlier schema is held to what it
    # makes a run do, so the refusal names its timing entries.)
    cases[0]["sample"] = FRESH
    promoted = _resign(out, document)
    with pytest.raises(evaluation.EvaluationError, match=r"\(differs in timing\)"):
        evaluation.check_plan(out, check, promoted)
    # The plan as it was issued holds again.
    cases[0]["sample"] = EARLIER_SAMPLE
    assert _resign(out, document) == receipt
    assert evaluation.check_plan(out, check, receipt) == (expected, receipt)


# --- the earlier form of a document (``names.earlier``) ---------------------------------------

BACKWARDS = {
    "job": [
        ("", "section", "part"),
        ("part", "was", "now"),  # by the name the section has when the rule runs
        ("part.rows[]", "state", {"old": "new", "aged": "fresh"}),
        (("part.counts", "part.pairs{}"), "old-name", "new_name"),
    ]
}
BEFORE = {
    "section": {
        "was": 1,
        "rows": [{"state": "old"}, {"state": "aged"}, {"state": "other"}, "text"],
        "counts": {"old-name": 2, "kept": 3},
        "pairs": {"a": {"old-name": 4}, "b": "text"},
    },
    "numbers": [1, 1.0, True, None],
}
AFTER = {
    "part": {
        "now": 1,
        "rows": [{"state": "new"}, {"state": "fresh"}, {"state": "other"}, "text"],
        "counts": {"new_name": 2, "kept": 3},
        "pairs": {"a": {"new_name": 4}, "b": "text"},
    },
    "numbers": [1, 1.0, True, None],
}


def test_the_rules_of_a_kind_applied_backwards_give_the_earlier_form(monkeypatch):
    monkeypatch.setattr(names, "SUBJECTS", (BACKWARDS,))
    today = copy.deepcopy(AFTER)
    assert names.current("job", BEFORE) == AFTER
    found = names.earlier("job", today)
    # Compared as JSON, so no value changes its JSON type on the way.
    assert _exact(found) == _exact(BEFORE) and today == AFTER
    assert found["section"] is not today["part"]  # a copy, nothing is shared
    assert names.current("job", found) == AFTER
    # A key does not move back onto one that is there.
    both = names.earlier("job", {"part": {"now": 1, "was": 2}})
    assert both == {"section": {"now": 1, "was": 2}}
    # What is not a mapping is returned as it is, and a kind without rules as it was.
    for document in (None, [], "old", [{"state": "new"}]):
        assert names.earlier("job", document) is document
    assert names.earlier("library", AFTER) == AFTER
    with pytest.raises(ValueError, match="unknown kind of record 'jobs'"):
        names.earlier("jobs", {})


@pytest.mark.parametrize(
    "rules",
    [
        [("", "a", "c"), ("", "b", "c")],
        [("", "state", {"a": "c", "b": "c"})],
        [(("x", "y"), "a", "c"), ("y", "b", "c")],
    ],
)
def test_rules_with_two_earlier_names_for_one_have_no_earlier_form(monkeypatch, rules):
    monkeypatch.setattr(names, "SUBJECTS", ({"job": rules},))
    assert names.current("job", {"a": 1}) is not None  # reading forwards is unaffected
    with pytest.raises(ValueError, match="c at .* was both a and b: .* no one earlier form"):
        names.earlier("job", {"c": 1})


def test_the_rules_of_the_evaluation_sizes_have_one_earlier_form():
    """``challenge.draw`` holds a stored set to the earlier form of its own draw, so the rules
    of the kind must give one, and only the names of the known failing sizes differ in it."""
    today = {
        "manifest": {
            "schema": challenge.SCHEMA,
            "known_failing_sizes": {"a NN": {"recorded": 1, "kept": 1}},
            "pairs": {"a NN": {FRESH: 2, KNOWN_FAILING: 1}},
            "samples": {FRESH: 2, KNOWN_FAILING: 1},
            "excluded": challenge.EXCLUDED,
            "sizes_sha256": "0" * 64,
        },
        "sizes": [
            {"m": 1, "sample": FRESH, "stratum": "challenge"},
            {"m": 2, "sample": KNOWN_FAILING, "stratum": KNOWN_FAILING},
        ],
    }
    assert names.earlier("sizes", today) == {
        "manifest": {
            "schema": EARLIER_SCHEMA,
            EARLIER_COUNTS: {"a NN": {"recorded": 1, "kept": 1}},
            "pairs": {"a NN": {FRESH: 2, EARLIER_SAMPLE: 1}},
            "samples": {FRESH: 2, EARLIER_SAMPLE: 1},
            "excluded": EARLIER_EXCLUDED,
            "sizes_sha256": "0" * 64,
        },
        "sizes": [
            {"m": 1, "sample": FRESH, "stratum": "challenge"},
            {"m": 2, "sample": EARLIER_SAMPLE, "stratum": EARLIER_STRATUM},
        ],
    }
    assert names.current("sizes", names.earlier("sizes", today)) == today
    assert challenge._schemas() == (challenge.SCHEMA, EARLIER_SCHEMA)
