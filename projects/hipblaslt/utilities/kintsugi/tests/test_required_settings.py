# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Required settings under their earlier names are read as the current ones.

An earlier record calls the required settings ``always_on``, with ``in_process`` and
``post_selection``, and a library record holds the result of the attachment as ``post`` and
the count of checked kernels as ``pins_verified``. A frozen job keeps those names on disk, and
a caller may send them. Each reader gets the current names from ``names`` and answers as it
does for a record written with them.
"""

import copy
import json
from types import MappingProxyType

import pytest
from kintsugi.advisor.zeroshot import always_on, coverage, driver, identity, mx, names, provenance

from .advisor_cases import needs_generator
from .test_coverage import _job, library, row, write_logic
from .test_identity import FIRST, JOB, _edited, _rewrite, built  # noqa: F401 - built: a fixture
from .test_mechanized import _result
from .test_mx import F8, PRE, case, mx_row, write_mx

TODAY = {"kernel_parameters": {"StreamK": 3}, "epilogue": ["Activation", "UseScaleAB"]}
BEFORE = {"in_process": {"StreamK": 3}, "post_selection": ["Activation", "UseScaleAB"]}
EARLIER = {
    "kernel_parameters": "in_process",
    "epilogue": "post_selection",
    "attachment": "post",
    "kernel_parameters_verified": "pins_verified",
}
ATTACHMENT = {"attached": ["UseBias"], "refused": {}, "fields": {"UseBias": 1}}


def _earlier(settings):
    """Required settings (of a request, a record or a row) under their earlier keys."""
    return {EARLIER.get(key, key): value for key, value in settings.items()}


def _rename(holder):
    """Rename, in place, the required settings of ``holder`` (a record, a row or a section of
    one) to the earlier name of the section and of its keys."""
    if isinstance(holder, dict) and "required_settings" in holder:
        holder["always_on"] = _earlier(holder.pop("required_settings"))


def _job_before(job):
    """Rewrite ``job``, in place, to record its required settings under the earlier names."""
    rows = [*(job.get("libraries") or ()), *(job.get("mx_libraries") or ())]
    for holder in (job, job.get("options"), job.get("provenance"), *rows):
        _rename(holder)
    return job


# --- a request -------------------------------------------------------------------------------


def test_settings_under_the_earlier_keys_parse_to_the_same_settings():
    given = copy.deepcopy(BEFORE)
    assert always_on.parse(given) == always_on.parse(TODAY)
    assert given == BEFORE  # the caller's value is not changed
    assert always_on.parse(BEFORE).as_dict() == TODAY  # and is written with the current keys
    parameters, features = TODAY["kernel_parameters"], TODAY["epilogue"]
    # Each key alone, and one of them beside the current name of the other.
    only = always_on.parse({"in_process": parameters})
    assert only == always_on.parse({"kernel_parameters": parameters}) and only.in_process
    only = always_on.parse({"post_selection": features})
    assert only == always_on.parse({"epilogue": features}) and only.post_selection
    for mixed in (
        {"in_process": parameters, "epilogue": features},
        {"kernel_parameters": parameters, "post_selection": features},
    ):
        assert always_on.parse(mixed) == always_on.parse(TODAY)
    shipped = always_on.parse({"post_selection": "shipped"})
    assert shipped.post_selection == tuple(always_on.PATTERNS)
    merged = always_on.merge({"in_process": parameters}, {"epilogue": features})
    assert merged == always_on.parse(TODAY)
    assert always_on.from_cli(["StreamK=3"], features) == always_on.parse(BEFORE)
    with pytest.raises(always_on.AlwaysOnError, match="pinned to both 3 and 4"):
        always_on.merge({"in_process": {"StreamK": 3}}, {"kernel_parameters": {"StreamK": 4}})


@pytest.mark.parametrize(
    "value, match",
    [
        ({"in_process": {"DepthU": 64}}, "kernel_parameters takes only"),
        ({"in_process": {"StreamK": 2}}, "must be one of"),
        ({"in_process": 3}, "kernel_parameters is a mapping of parameter name to value"),
        ({"post_selection": ["Relu"]}, "unknown epilogue features"),
        ({"post_selection": "Activation"}, "epilogue is 'shipped' or a list"),
        ({"post_selection": ["BiasDataTypeList"]}, "feature BiasDataTypeList needs UseBias"),
        ({"post_selection": {"UseBias": False}}, "epilogue is 'shipped' or a list"),
        # A value that is no JSON is refused as any other, under either name of its key.
        ({"post_selection": MappingProxyType({"UseBias": False})}, "'shipped' or a list"),
        ({"epilogue": MappingProxyType({"UseBias": False})}, "'shipped' or a list"),
        ({"in_process": MappingProxyType({"StreamK": 3})}, "kernel_parameters is a mapping of"),
        # One setting under both of its names is refused, not chosen between.
        ({"in_process": {"StreamK": 3}, "kernel_parameters": {"StreamK": 3}}, "settings takes"),
        ({"post_selection": [], "epilogue": ["UseBias"]}, "required_settings takes"),
    ],
)
def test_malformed_settings_under_the_earlier_keys_are_refused_alike(value, match):
    with pytest.raises(always_on.AlwaysOnError, match=match):
        always_on.parse(value)


# --- the records -----------------------------------------------------------------------------


def test_a_library_record_with_the_earlier_names_reads_as_todays():
    today = {
        "type": "a",
        "layout": "NN",
        "outcome": "built",
        "kernel_count": 4,
        "post": "a key of the record itself keeps its name",
        "required_settings": {
            **TODAY,
            "kernel_parameters_verified": 4,
            "attachment": dict(ATTACHMENT, requested=["UseBias"], trials=1),
        },
    }
    before = copy.deepcopy(today)
    _rename(before)
    assert set(before["always_on"]) == {"in_process", "post_selection", "pins_verified", "post"}
    assert "required_settings" not in before
    assert names.current("library", before) == today
    assert names.current("library", today) == today
    # The job's row of the library is the same, and holds what the attachment did.
    found = driver._summary(names.current("library", before))
    assert found == driver._summary(today)
    assert found["required_settings"] == {"kernel_parameters_verified": 4, **ATTACHMENT}


def test_a_job_record_and_its_freeze_with_the_earlier_names_read_as_todays():
    rows = [{"type": "a", "layout": "NN", "required_settings": {"kernel_parameters_verified": 4}}]
    unmet = [{"type": "a", "layout": "TT", "refused": {"UseBias": "shipped ..."}}]
    stated = {"required_settings": dict(TODAY), "d_type": "f16"}  # the request's own copy
    today = {
        "libraries": rows,
        "mx_libraries": copy.deepcopy(rows),
        "options": {"seed": 1, "required_settings": dict(TODAY)},
        "required_settings": {**TODAY, "unmet": unmet},
        "provenance": {"search": {"seed": 1}, "required_settings": dict(TODAY)},
        "scope": {"types": ["a"], "constraints": copy.deepcopy(stated)},
        "effective_request": {"required_settings": dict(TODAY), "constraints": stated},
    }
    before = _job_before(copy.deepcopy(today))
    for section in (before["scope"], before["effective_request"]):
        _rename(section["constraints"])
    _rename(before["effective_request"])
    assert before["effective_request"]["always_on"] == BEFORE
    assert before["scope"]["constraints"] == {"always_on": BEFORE, "d_type": "f16"}
    assert "required_settings" not in json.dumps(before) and "epilogue" not in json.dumps(before)
    assert names.current("job", before) == today
    assert names.current("job", today) == today
    frozen = {name: today[name] for name in ("provenance", "scope")}
    assert names.current("freeze", {n: before[n] for n in frozen}) == frozen
    assert names.current("freeze", frozen) == frozen


def test_the_build_record_holds_a_mapping_of_settings_under_todays_keys(monkeypatch):
    """``provenance.collect`` takes the settings as they write themselves or as a mapping."""
    monkeypatch.setattr(provenance, "scorer", lambda probe: {"status": "ok"})
    monkeypatch.setattr(provenance, "toolchain", lambda arch: {"status": "ok"})
    session = {"git": {"status": "ok"}}
    for given in (BEFORE, TODAY, always_on.parse(BEFORE)):
        kept = copy.deepcopy(given)
        record = provenance.collect("gfxX", session=session, probe=object(), settings=given)
        assert record["required_settings"] == TODAY and given == kept
        assert "always_on" not in record and record["arch"] == "gfxX"
    none = provenance.collect("gfxX", session=session, probe=object())
    assert none["required_settings"] == {} and session == {"git": {"status": "ok"}}


@pytest.mark.parametrize(
    "unmet", [[], [{"type": "a", "layout": "NN", "refused": {"UseBias": "shipped ..."}}]]
)
def test_a_job_with_the_earlier_names_gets_the_same_verdict(unmet):
    passing = driver.verdict(_result())
    assert passing["reasons"] == []
    today = _result(required_settings={**TODAY, "unmet": unmet})
    before = _job_before(copy.deepcopy(today))
    assert before["always_on"] == {**BEFORE, "unmet": unmet} and "required_settings" not in before
    read = names.current("job", before)
    assert read == today and driver.verdict(read) == driver.verdict(today)
    found = driver.verdict(read)
    # An unmet setting is the one reason, and it changes the verdict.
    reason = "required settings: 1 libraries do not meet them"
    assert found["reasons"] == ([reason] if unmet else [])
    assert (found["status"] == passing["status"]) == (not unmet)


@needs_generator
def test_a_job_with_the_earlier_names_gets_the_same_coverage_answer(tmp_path, monkeypatch):
    label = "f8->b8/f32"
    monkeypatch.setattr(coverage, "_MATRIX", {"gfxX": [row(label, "served")]})
    monkeypatch.setattr(coverage, "_MX", {"gfxX": {}})
    monkeypatch.setattr(coverage, "_VARIANTS", {"gfxX": []})
    out = tmp_path.resolve() / "job"
    fields = {"UseScaleAB": "Scalar", "UseScaleCD": True}  # as shipped logic of the types has them
    rows = [
        dict(
            library(label, layout, write_logic(out, "gfxX", label, layout, **fields)),
            required_settings={"attached": sorted(fields), "refused": {}, "fields": fields},
        )
        for layout in coverage.LAYOUTS
    ]
    today = _job(
        out_dir=str(out),
        scope={"all_types": True, "types": [label]},
        libraries=rows,
        required_settings={"kernel_parameters": {}, "epilogue": sorted(fields), "unmet": []},
    )
    before = _job_before(copy.deepcopy(today))
    assert before["always_on"]["post_selection"] == sorted(fields)
    assert all(found["always_on"]["fields"] == fields for found in before["libraries"])
    unrequired = copy.deepcopy(today)
    unrequired["required_settings"]["epilogue"] = []

    def answer(name, job):
        (out / f"{name}.json").write_text(json.dumps(job))
        report = out / f"{name}-report.json"
        command = ["--arch", "gfxX", "--job", str(out / f"{name}.json"), "--output", str(report)]
        return coverage.main(command), json.loads(report.read_text())

    code, report = answer("today", today)
    assert report["uncovered"] == [] and len(report["covered"]) == len(coverage.LAYOUTS)
    assert answer("before", before) == (code, report)
    # The answer rests on the settings, and without them the attached fields are not accepted.
    refused = answer("unrequired", unrequired)[1]["uncovered"]
    assert len(refused) == len(coverage.LAYOUTS)
    assert all("not requested by the job's required settings" in u["problem"] for u in refused)
    # A caller of the gate itself may give the settings with the earlier keys, beside rows
    # under the current names.
    gates = [
        coverage.report("gfxX", libraries=copy.deepcopy(rows), out_dir=out, always_on=settings)
        for settings in ({"epilogue": sorted(fields)}, {"post_selection": sorted(fields)})
    ]
    assert gates[0] == gates[1] and gates[0]["uncovered"] == []
    assert len(gates[0]["covered"]) == len(coverage.LAYOUTS)


@needs_generator
def test_the_mx_gate_reads_a_callers_settings_under_the_earlier_keys(tmp_path, monkeypatch):
    wanted = case(F8, "TN", PRE, PRE)
    root = tmp_path.resolve()
    logic = write_mx(root, "gfx950", wanted, UseScaleAB="Scalar")
    attached = {"UseScaleAB": "Scalar"}
    shipped = {"fields": {"UseScaleAB": attached}, "refused": {}}
    monkeypatch.setattr(always_on, "plan", lambda arch, key, names: shipped)
    found = {F8: ([mx_row(wanted)], {})}
    name = mx.case_id(wanted)
    built_row = dict(type=F8, layout="TN", mx=name, outcome="built", logic_file=logic)
    libraries = [dict(built_row, required_settings={"fields": attached})]

    def gate(settings):
        return mx.section("gfx950", found, copy.deepcopy(libraries), [F8], root, settings)

    today, before = gate({"epilogue": ["UseScaleAB"]}), gate({"post_selection": ["UseScaleAB"]})
    assert today == before and today["covered"] == [name]
    unrequired = gate({"kernel_parameters": {}, "epilogue": []})
    assert unrequired["covered"] == [] and "not requested" in unrequired["uncovered"][0]["problem"]


# --- two builds ------------------------------------------------------------------------------


def _settled(root, job):
    """A job that required settings of its libraries. One failed for them, and each record
    holds them with what the attachment did."""
    failed = f"HelperError: helper 1 (pid 99) died while computing in {root}/b"
    job["required_settings"] = {**TODAY, "unmet": [{"type": "b", "layout": "TT", "failed": failed}]}
    job["options"]["required_settings"] = dict(TODAY)
    job["provenance"]["required_settings"] = dict(TODAY)
    for found in job["libraries"]:
        found["required_settings"] = {"kernel_parameters_verified": 4, **ATTACHMENT}
    section = {**TODAY, "kernel_parameters_verified": 4, "attachment": dict(ATTACHMENT)}
    for path in sorted(root.glob("*/record_*.json")):
        _rewrite(path, lambda record: record.update(required_settings=copy.deepcopy(section)))


def _settled_before(root, job):
    _settled(root, job)
    _job_before(job)
    for path in sorted(root.glob("*/record_*.json")):
        _rewrite(path, _rename)


def test_a_job_with_the_earlier_names_is_the_same_build(
    built, tmp_path  # noqa: F811 - the fixture
):
    today = _edited(built(1), tmp_path / "today" / "job", _settled)
    before = _edited(built(1), tmp_path / "before" / "job", _settled_before)
    # On disk the second job has the earlier names only, in its three kinds of record.
    job, record = (json.loads((before / name).read_text()) for name in (JOB, FIRST))
    frozen = json.loads((before / identity.FROZEN).read_text())
    assert job["always_on"]["in_process"] == TODAY["kernel_parameters"]
    assert job["options"]["always_on"] == job["provenance"]["always_on"] == BEFORE
    assert frozen["provenance"]["always_on"] == BEFORE
    assert all(found["always_on"]["pins_verified"] == 4 for found in job["libraries"])
    assert record["always_on"] == {**BEFORE, "pins_verified": 4, "post": ATTACHMENT}
    for text in (json.dumps(job), json.dumps(record), json.dumps(frozen)):
        assert "required_settings" not in text and "kernel_parameters" not in text
    result = identity.compare(today, before)
    assert result["differences"] == [] and result["identical"] is True
    views = [identity.view(root) for root in (today, before)]
    assert identity.digest(views[0]) == identity.digest(views[1])
    # A view has the current names, and the unmet library's error was read as a diagnostic
    # in both, because each names its own job directory.
    for view in views:
        assert view[JOB]["required_settings"]["kernel_parameters"] == {"StreamK": 3}
        assert view[JOB]["provenance"]["required_settings"] == TODAY
        assert view[identity.FROZEN]["provenance"]["required_settings"] == TODAY
        assert view[FIRST]["required_settings"]["attachment"] == ATTACHMENT
    assert (
        views[0][JOB]["required_settings"]["unmet"] == views[1][JOB]["required_settings"]["unmet"]
    )
    assert str(today) not in json.dumps(views[0][JOB]["required_settings"]["unmet"])
