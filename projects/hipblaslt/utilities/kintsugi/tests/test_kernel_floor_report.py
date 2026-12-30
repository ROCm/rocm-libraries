# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What a job reports of the floor of a library's size domain. The sizes a floor leaves out
are known to have no kernel only while the library's certificate found the floor to hold. A
kernel derived below it, or a published type it was not asked of, fails the certificate; the
library's row then says why, and the gate lists what the floor left out apart, as unverified."""

import copy
import json

import pytest
from kintsugi.advisor.zeroshot import challenge, coverage, driver, evaluation, shapes, synth

from .advisor_cases import needs_generator
from .test_certificate_stats import _synthesize
from .test_coverage import row, write_logic
from .test_kernel_floor import _domain, _floor

ARCH, LABEL = "gfxX", "f16->f16/f32"
# The resolved problem type a floor was asked of, as its evidence records it. A verified
# floor says it, whatever it is.
ASKED = {"TransposeA": False, "TransposeB": True, "UseBias": 1}
# What a floor leaves out, as its domain records it. The report passes the entries on unread.
LEFT_OUT = [
    {"sizes": "N < 2", "rule": "LeadingFree1SizesGreaterOrEqual 2", "why": "the generator's words"},
    {"sizes": "beyond a 32-bit buffer offset", "rule": "BufferLoadOffsetLimitCheck"},
]
BREACH = "a derived kernel has GlobalReadVectorWidthB 1, below the floor's 2"
SHALLOW = (
    "a derived kernel has DepthU 32 with macro tile 16 x 16: no floor kernel asserts as little"
)
DRIFT = (
    "the size domain's floor was asked of Cijk_Bias; the library is published as Cijk, where "
    "TensileLite answers otherwise for BufferLoad: the sizes left out are not those of the "
    "published type"
)
# What the two floor checks of a synthesis can find, as (breaches, drift).
FOUND = {
    "holds": ([], None),
    "breach": ([BREACH], None),
    "drift": ([], DRIFT),
    "both": ([BREACH, SHALLOW], DRIFT),
}
FAILED = {name: found for name, found in FOUND.items() if name != "holds"}


def _failures(breaches=(), drift=None):
    """The certificate reasons of a floor that does not hold, as a synthesis words them."""
    return [f"size domain: {why}" for why in (drift, *breaches) if why]


def _recorded_floor(left_out):
    """A floor as far as a job reads one, what it leaves out and the type it was asked of."""
    return {"no_kernel": left_out, "evidence": {"asked_type": dict(ASKED)}}


def _record(layout, breaches=(), drift=None, left_out=LEFT_OUT, **fields):
    """The record of an accepted library as far as a job reads its floor. It has the
    certificate with what the domain's floor leaves out (None for a domain without a floor)
    and what the two floor checks found."""
    failures = _failures(breaches, drift)
    certificate = {
        "passes": not failures,
        "reasons": failures,
        "floor_breaches": list(breaches),
        "floor_published": None,
        "domain": {} if left_out is None else {shapes.FLOOR: _recorded_floor(left_out)},
    }
    return dict(type=LABEL, layout=layout, outcome="built", selection_check=certificate, **fields)


# --- the library's row ------------------------------------------------------------------------


def test_the_row_of_a_floor_that_holds_says_nothing_of_a_failure():
    summary = driver._summary(_record("NN"))
    assert summary == {
        "type": LABEL,
        "layout": "NN",
        "mx": None,
        "outcome": "built",
        "kernels": 0,
        "kernel_family": None,
        "search_space": {"searched": [], "selected": None},
        "ranked_by_origami": None,
        "selection_check_passed": True,
        "unseen_worst_loss": None,
        "unseen_p95_loss": None,
        "worst_case_loss": None,
        "sizes_above_limit": None,
        "no_kernel": LEFT_OUT,
        "floor_verified": True,
        "logic_file": None,
        "loader_check": None,
        "file_read_audit_clean": None,
        "search": {"limits": None},
        "elapsed_s": None,
        "error": None,
        "refusal": None,
        "required_settings": {
            "kernel_parameters_verified": None,
            "attached": None,
            "refused": None,
            "fields": None,
        },
    }
    # A certificate that fails on something else says nothing against the floor.
    other = _record("NN")
    other["selection_check"].update(passes=False, reasons=["final_test: worst 0.2000 above 0.0500"])
    assert driver._summary(other) == dict(summary, selection_check_passed=False)
    # Without a floor the row states no verdict on one, with every other key as above.
    plain = {name: value for name, value in summary.items() if name != "floor_verified"}
    assert len(plain) == len(summary) - 1
    assert driver._summary(_record("NN", left_out=None)) == dict(plain, no_kernel=None)
    # A library that failed before its certificate has no floor to speak of.
    failed = driver._summary({"type": LABEL, "layout": "NN", "outcome": "failed"})
    assert failed == dict(plain, outcome="failed", selection_check_passed=None, no_kernel=None)


@pytest.mark.parametrize("breaches, drift", FAILED.values(), ids=FAILED)
def test_the_row_of_a_floor_that_does_not_hold_carries_the_certificates_reasons(breaches, drift):
    held = driver._summary(_record("NT"))
    summary = driver._summary(_record("NT", breaches, drift))
    failures = _failures(breaches, drift)
    # Beside what the floor left out, which stays in the row; nothing else differs.
    assert summary == dict(
        held, selection_check_passed=False, floor_verified=False, floor_failures=failures
    )
    assert summary["no_kernel"] == LEFT_OUT and len(failures) == len(breaches) + bool(drift)


def test_every_floor_failure_of_a_certificate_is_carried_once():
    record = _record("NT", [BREACH], DRIFT)
    record["selection_check"]["reasons"].insert(0, "final_test: worst 0.2000 above 0.0500")
    assert driver._summary(record)["floor_failures"] == _failures([BREACH], DRIFT)
    # A breach the certificate lists is a failure with or without a reason of its own.
    record["selection_check"]["reasons"] = []
    assert driver._summary(record)["floor_failures"] == _failures([BREACH])
    # A floor that leaves nothing out can be undercut too.
    nothing = driver._summary(_record("NT", [SHALLOW], left_out=None))
    assert nothing["no_kernel"] is None and nothing["floor_failures"] == _failures([SHALLOW])


def test_a_library_published_as_another_type_than_its_floor_was_asked_of_is_unverified():
    """A certificate that names a published type (``floor_published``, an object) says the
    library is published as another problem type than its floor was asked of. Nothing is
    asked of that type again, so what the floor leaves out is not established for it. The
    row carries a failure whatever the object holds, a list of sizes worded for that type
    and no drift included, and lists what the floor itself recorded, apart."""
    reworded = [dict(entry, why="the published type's words") for entry in LEFT_OUT]
    published = {"asked_of": "Cijk_Bias", "no_kernel": reworded, "differs": [], "drift": None}
    record = _record("NT")
    # Published as the type the floor was asked of, it keeps the floor's own words.
    record["selection_check"]["floor_published"] = None
    assert driver._summary(record) == driver._summary(_record("NT"))
    record["selection_check"]["floor_published"] = published
    summary = driver._summary(record)
    elsewhere = [driver.PUBLISHED_ELSEWHERE]
    assert summary == dict(
        driver._summary(_record("NT")),
        selection_check_passed=False,
        floor_verified=False,
        floor_failures=elsewhere,
    )
    assert summary["no_kernel"] == LEFT_OUT
    assert coverage.no_kernel([summary]) == []
    assert coverage.no_kernel([summary], verified=False) == [
        {"type": LABEL, "layout": "NT", "sizes": LEFT_OUT, "reasons": elsewhere}
    ]
    assert driver.PUBLISHED_ELSEWHERE.startswith("size domain: ")
    assert "floor_published" in driver.PUBLISHED_ELSEWHERE
    # A drift the object records is the reason, once, beside the certificate's own.
    drifted = _record("NT", drift=DRIFT)
    drifted["selection_check"]["floor_published"] = dict(
        published, differs=["BufferLoad"], drift=DRIFT
    )
    summary = driver._summary(drifted)
    assert summary["no_kernel"] == LEFT_OUT and summary["floor_failures"] == _failures(drift=DRIFT)
    assert coverage.no_kernel([summary]) == []
    assert coverage.no_kernel([summary], verified=False) == [
        {"type": LABEL, "layout": "NT", "sizes": LEFT_OUT, "reasons": _failures(drift=DRIFT)}
    ]
    # Whatever the object holds, the row lists what the floor itself recorded. What a domain
    # leaves out is never dropped, and never taken from another place.
    for nothing in ({"asked_of": "Cijk_Bias"}, dict(published, no_kernel=None), {"no_kernel": []}):
        drifted["selection_check"]["floor_published"] = nothing
        assert driver._summary(drifted)["no_kernel"] == LEFT_OUT


# --- the lists of a job -----------------------------------------------------------------------


def test_the_job_names_the_sizes_without_a_kernel():
    """Over a domain as ``shapes.domain`` records a floor (the fixture of the floor's own
    tests), the row's list is the floor's, and a job lists it per accepted library."""
    found = _floor(asked_type=dict(ASKED))
    label = "f8xfp4->f32/f32"
    certificate = {"passes": True, "domain": _domain(found)}
    certificate.update(reasons=[], floor_breaches=[], floor_published=None)  # nothing found
    record = {"type": label, "layout": "NT", "outcome": "built", "selection_check": certificate}
    held = driver._summary(record)
    assert held["no_kernel"] == found["no_kernel"] and "floor_failures" not in held
    plain = driver._summary(dict(record, layout="NN", selection_check={"domain": _domain()}))
    assert plain["no_kernel"] is None and "floor_failures" not in plain
    failed = dict(held, layout="TT", outcome="failed")
    libraries = [held, plain, failed, dict(held, mx="case id")]
    listed = [
        {"type": label, "layout": "NT", "sizes": found["no_kernel"]},
        {"type": label, "layout": "NT", "mx": "case id", "sizes": found["no_kernel"]},
    ]
    assert coverage.no_kernel(libraries) == listed
    assert coverage.no_kernel(libraries, verified=False) == []
    # The list is information only. A job is judged the same with it and without it. With a
    # file the verdict reaches the rows; without one it stops before them.
    assert (
        driver.verdict({"libraries": [held]})["reasons"]
        == driver.verdict({"libraries": [dict(held, no_kernel=None)]})["reasons"]
    )
    written = dict(held, logic_file="library.yaml")
    judged = driver.verdict({"libraries": [written]})
    assert judged["status"] == "checks_failed"
    assert judged == driver.verdict({"libraries": [dict(written, no_kernel=None)]})
    # The same floor with a kernel derived below it lists the same sizes, apart, with the reason.
    certificate = dict(certificate, passes=False, floor_breaches=[BREACH])
    certificate["reasons"] = _failures([BREACH])
    undercut = driver._summary(dict(record, selection_check=certificate))
    assert undercut == dict(
        held, selection_check_passed=False, floor_verified=False, floor_failures=_failures([BREACH])
    )
    libraries += [undercut, dict(undercut, mx="case id"), dict(undercut, outcome="failed")]
    assert coverage.no_kernel(libraries) == listed
    assert coverage.no_kernel(libraries, verified=False) == [
        dict(entry, reasons=_failures([BREACH])) for entry in listed
    ]


def test_what_a_failed_floor_left_out_is_listed_apart_with_its_reasons():
    held = driver._summary(_record("NN"))
    breached = driver._summary(_record("NT", [BREACH]))
    drifted = driver._summary(_record("TN", drift=DRIFT))
    plain = driver._summary(_record("TT", left_out=None))
    libraries = [held, breached, drifted, plain]
    libraries += [dict(held, mx="case id"), dict(drifted, mx="case id")]
    # What is not an accepted library serves nothing, so neither list speaks of it.
    libraries += [
        dict(held, layout="TT", outcome="failed"),
        dict(breached, outcome="written_not_loaded"),
    ]
    assert coverage.no_kernel(libraries) == [
        {"type": LABEL, "layout": "NN", "sizes": LEFT_OUT},
        {"type": LABEL, "layout": "NN", "mx": "case id", "sizes": LEFT_OUT},
    ]
    drift = _failures(drift=DRIFT)
    assert coverage.no_kernel(libraries, verified=False) == [
        {"type": LABEL, "layout": "NT", "sizes": LEFT_OUT, "reasons": _failures([BREACH])},
        {"type": LABEL, "layout": "TN", "sizes": LEFT_OUT, "reasons": drift},
        {"type": LABEL, "layout": "TN", "mx": "case id", "sizes": LEFT_OUT, "reasons": drift},
    ]
    # Without a failure nothing is unverified; a floor that leaves nothing out lists nothing.
    assert coverage.no_kernel([held, plain], verified=False) == []
    for left_out in (None, []):
        nothing = driver._summary(_record("NT", [SHALLOW], left_out=left_out))
        assert nothing["floor_failures"] == _failures([SHALLOW])
        assert coverage.no_kernel([nothing]) == coverage.no_kernel([nothing], verified=False) == []


@needs_generator
def test_the_gate_lists_what_a_failed_floor_left_out_as_unverified(tmp_path):
    out = tmp_path.resolve()
    matrix = [row(LABEL, "served")]

    def job(**floors):
        """The rows of a job with a library of every layout. ``floors`` names the layouts
        whose domain has a floor, each with what its two floor checks found."""
        return [
            driver._summary(
                _record(
                    layout,
                    logic_file=write_logic(out, ARCH, LABEL, layout),
                    loader_check={"status": "accepted"},
                    **floors.get(layout, {"left_out": None}),
                )
            )
            for layout in coverage.LAYOUTS
        ]

    libraries = job(NN={}, NT={"breaches": [BREACH]}, TN={"drift": DRIFT})
    gate = coverage.report(ARCH, matrix, libraries, out_dir=out)
    assert gate["no_kernel"] == [{"type": LABEL, "layout": "NN", "sizes": LEFT_OUT}]
    assert gate["no_kernel_unverified"] == [
        {"type": LABEL, "layout": "NT", "sizes": LEFT_OUT, "reasons": _failures([BREACH])},
        {"type": LABEL, "layout": "TN", "sizes": LEFT_OUT, "reasons": _failures(drift=DRIFT)},
    ]
    # Which pairs have a library is not the certificate's question. The gate judges the job
    # as it judges one whose floors all hold, and differs from it in the two lists alone.
    held = coverage.report(ARCH, matrix, job(NN={}, NT={}, TN={}), out_dir=out)
    assert held["kind"] == "gate" and held["passes"] and held["reasons"] == []
    assert held["counts"]["covered"] == 4 and held["uncovered"] == []
    assert held["no_kernel"] == [
        {"type": LABEL, "layout": layout, "sizes": LEFT_OUT} for layout in ("NN", "NT", "TN")
    ]
    assert "no_kernel_unverified" not in held
    lists = ("no_kernel", "no_kernel_unverified")
    rest = lambda report: {k: v for k, v in report.items() if k not in lists}  # noqa: E731
    assert rest(gate) == rest(held)
    # The certificates that failed fail the job, as every certificate that fails does.
    reasons = driver.verdict({"libraries": libraries, "coverage": gate})["reasons"]
    assert [
        why for why in reasons if why.startswith(("selection check", "problem-type coverage"))
    ] == [
        f"selection check {LABEL} NT: not passed",
        f"selection check {LABEL} TN: not passed",
    ]
    # A job gated again from its record says the same.
    recorded = {
        "schema": driver.SCHEMA,
        "source": "zero-shot",
        "arch": ARCH,
        "out_dir": str(out),
        "scope": {"all_types": True, "types": [LABEL]},
        "libraries": libraries,
    }
    again, scope, out_dir, _ = coverage.load_job(json.loads(json.dumps(recorded)), out)
    assert coverage.report(ARCH, matrix, again, types=scope, out_dir=out_dir) == gate


# --- the verdict a row states -----------------------------------------------------------------


def test_a_row_states_whether_its_floor_is_verified():
    """The row says of its floor what ``driver.floor_failures`` finds. It is true where
    nothing stands against it, false beside the failures, and absent where the record has no
    floor. A floor that is not verified fails the certificate in the row, whatever it says
    itself."""
    held = driver._summary(_record("NN"))
    assert held["floor_verified"] is True and "floor_failures" not in held
    for breaches, drift in FAILED.values():
        failed = driver._summary(_record("NT", breaches, drift))
        assert failed["floor_verified"] is False and failed["floor_failures"]
    # A certificate without a verdict vouches for nothing.
    bare = _record("NT")
    del bare["selection_check"]["passes"]
    assert driver._summary(bare)["floor_verified"] is False
    # Without a floor there is no verdict on one, unless something is recorded against one.
    assert "floor_verified" not in driver._summary(_record("TT", left_out=None))
    unbuilt = driver._summary({"type": LABEL, "layout": "TT", "outcome": "failed"})
    assert "floor_verified" not in unbuilt
    undercut = driver._summary(_record("TT", [SHALLOW], left_out=None))
    assert undercut["floor_verified"] is False and undercut["no_kernel"] is None
    # With a breach on record beside a certificate that says it passes, the row does not pass.
    passing = _record("NT", [BREACH])
    passing["selection_check"].update(passes=True, reasons=[])
    summary = driver._summary(passing)
    assert summary["selection_check_passed"] is False and summary["floor_verified"] is False
    assert summary["floor_failures"] == _failures([BREACH])
    # With a file the job's verdict reaches the rows.
    unpassed, file = f"selection check {LABEL} NT: not passed", {"logic_file": "library.yaml"}
    assert unpassed in driver.verdict({"libraries": [dict(summary, **file)]})["reasons"]
    proved = dict(held, layout="NT", **file)
    assert unpassed not in driver.verdict({"libraries": [proved]})["reasons"]


def test_only_a_row_that_states_its_floor_verified_is_listed_as_verified():
    """The list of sizes without a kernel reads the verdict the row states, in the one form
    a job writes it, and nothing in its place. A row with such sizes that does not state
    it (one written before rows did, or one that holds anything else where the verdict or
    its reasons belong) is listed apart whatever its certificate said, and the reason is
    that it states none."""
    held = driver._summary(_record("NN"))
    listed = {"type": LABEL, "layout": "NN", "sizes": LEFT_OUT}
    assert coverage.no_kernel([held]) == [listed]
    assert coverage.no_kernel([held], verified=False) == []
    unjudged = [dict(listed, reasons=[coverage.UNJUDGED_FLOOR])]
    old = {name: value for name, value in held.items() if name != "floor_verified"}
    assert old["selection_check_passed"] is True and old["no_kernel"] == LEFT_OUT
    rows = {
        "written before rows stated it": old,
        "its certificate without a verdict": dict(old, selection_check_passed=None),
        "its certificate failed": dict(old, selection_check_passed=False),
        "null": dict(held, floor_verified=None),
        "a 1": dict(held, floor_verified=1),
        "a word": dict(held, floor_verified="true"),
        "false without a reason": dict(held, floor_verified=False),
        "false beside an empty list": dict(held, floor_verified=False, floor_failures=[]),
        # True beside anything in the place of the failures that is no list of reasons.
        "true beside a 0": dict(held, floor_failures=0),
        "true beside an empty object": dict(held, floor_failures={}),
        "true beside an empty list": dict(held, floor_failures=[]),
        "true beside null": dict(held, floor_failures=None),
        "true beside a word": dict(held, floor_failures=BREACH),
        "true beside a list of no words": dict(held, floor_failures=[0]),
    }
    for name, summary in rows.items():
        assert coverage.no_kernel([summary]) == [], name
        assert coverage.no_kernel([summary], verified=False) == unjudged, name
    # True beside failures is no verdict. The failures are the reasons.
    both = dict(held, floor_failures=_failures([BREACH]))
    assert coverage.no_kernel([both]) == []
    assert coverage.no_kernel([both], verified=False) == [dict(listed, reasons=_failures([BREACH]))]
    # As for every row, an MX library names its case; what is not accepted, or leaves
    # nothing out, is in neither list.
    assert coverage.no_kernel([dict(old, mx="case id")], verified=False) == [
        dict(listed, mx="case id", reasons=[coverage.UNJUDGED_FLOOR])
    ]
    for nowhere in (
        dict(old, outcome="failed"),
        dict(old, no_kernel=None),
        dict(old, no_kernel=[]),
    ):
        assert coverage.no_kernel([nowhere]) == coverage.no_kernel([nowhere], verified=False) == []
    assert coverage.UNJUDGED_FLOOR.startswith("size domain: ")
    assert "floor_verified" in coverage.UNJUDGED_FLOOR


@needs_generator
def test_the_gate_lists_a_row_without_a_verdict_as_unverified(tmp_path):
    """A job recorded before rows stated the verdict on their floor, gated from its record.
    What such a row leaves out is listed apart, with that for its reason, and the gate
    judges the job as it judges one whose rows state it."""
    out = tmp_path.resolve()
    matrix = [row(LABEL, "served")]
    stated = [
        driver._summary(
            _record(
                layout,
                logic_file=write_logic(out, ARCH, LABEL, layout),
                loader_check={"status": "accepted"},
                **({} if layout in ("NN", "NT") else {"left_out": None}),
            )
        )
        for layout in coverage.LAYOUTS
    ]
    held = coverage.report(ARCH, matrix, stated, out_dir=out)
    assert held["passes"] and "no_kernel_unverified" not in held
    assert held["no_kernel"] == [
        {"type": LABEL, "layout": layout, "sizes": LEFT_OUT} for layout in ("NN", "NT")
    ]
    # NT's row as an earlier job wrote it, with every key but the verdict.
    recorded = {
        "schema": driver.SCHEMA,
        "source": "zero-shot",
        "arch": ARCH,
        "out_dir": str(out),
        "scope": {"all_types": True, "types": [LABEL]},
        "libraries": [
            {
                name: value
                for name, value in summary.items()
                if name != "floor_verified" or summary["layout"] != "NT"
            }
            for summary in stated
        ],
    }
    assert [("floor_verified" in summary) for summary in recorded["libraries"]] == [
        True,
        False,
        False,
        False,
    ]
    again, scope, out_dir, _ = coverage.load_job(json.loads(json.dumps(recorded)), out)
    gate = coverage.report(ARCH, matrix, again, types=scope, out_dir=out_dir)
    assert gate["no_kernel"] == [{"type": LABEL, "layout": "NN", "sizes": LEFT_OUT}]
    assert gate["no_kernel_unverified"] == [
        {"type": LABEL, "layout": "NT", "sizes": LEFT_OUT, "reasons": [coverage.UNJUDGED_FLOOR]}
    ]
    lists = ("no_kernel", "no_kernel_unverified")
    rest = lambda report: {k: v for k, v in report.items() if k not in lists}  # noqa: E731
    assert rest(gate) == rest(held)


# --- the certificate of a synthesis -----------------------------------------------------------


@pytest.mark.parametrize("breaches, drift", FOUND.values(), ids=FOUND)
def test_a_synthesis_fails_its_certificate_on_a_floor_that_does_not_hold(
    monkeypatch, tmp_path, breaches, drift
):
    """A synthesis that passes otherwise (a faked model without generator or scorer), with
    what its two floor checks find given. A breach or a drift fails the certificate with
    reasons of the size domain, and the library's row and the job's verdict follow."""
    # A drift is what the published type answers otherwise (``Synthesis.floor_published``).
    published = {"asked_of": "Cijk", "differs": ["BufferLoad"], "drift": drift} if drift else None
    monkeypatch.setattr(synth.Synthesis, "floor_breaches", lambda self, written=(): list(breaches))
    monkeypatch.setattr(synth.Synthesis, "floor_published", lambda self, oracle: published)
    record, _ = _synthesize(monkeypatch, tmp_path, final_loss=0.0)
    certificate, failures = record["selection_check"], _failures(breaches, drift)
    assert certificate["stop"] == "round check passed"  # the rounds found nothing
    assert certificate["final_test"]["passes"]
    assert certificate["floor_breaches"] == breaches
    assert certificate["floor_published"] == published
    assert sorted(certificate["reasons"]) == sorted(failures)
    assert certificate["passes"] is (not failures)
    # The library is written and loads either way. Its row takes the failure to the job.
    assert record["outcome"] == "built" and record["logic_file"]
    summary = driver._summary(record)
    assert summary["selection_check_passed"] is (not failures)
    assert sorted(summary.get("floor_failures", [])) == sorted(failures)
    assert ("floor_failures" in summary) == bool(failures)
    unpassed = f"selection check {record['type']} {record['layout']}: not passed"
    assert (unpassed in driver.verdict({"libraries": [summary]})["reasons"]) == bool(failures)


# --- a floor that does not say which type it was asked of -------------------------------------


def test_a_floor_without_its_asked_type_is_no_verified_floor(monkeypatch, tmp_path):
    """The complete record of a synthesis that passed, with the floor of a record written
    before a floor said which problem type it was asked of. Its certificate passes, lists
    no breach and names no published type. Nothing holds that floor to the type the library
    is published with, so the job reads it as failed, everywhere it reads a floor."""
    record, _ = _synthesize(monkeypatch, tmp_path, final_loss=0.0)
    found = _floor(asked_of="Cijk_Bias", asked_type=dict(ASKED))
    domain = _domain(found)
    record["selection_check"]["domain"] = domain
    record["sizes"].update(domain)
    pair = (record["type"], record["layout"])
    listed = {"type": pair[0], "layout": pair[1], "sizes": found["no_kernel"]}
    unpassed = f"selection check {pair[0]} {pair[1]}: not passed"
    directory = tmp_path / driver.slug(pair[0])
    directory.mkdir(exist_ok=True)

    def read():
        """What the job, the challenge and the evaluation make of the record as it is."""
        (directory / f"record_{pair[1]}.json").write_text(json.dumps(record, default=str))
        summary = driver._summary(record)
        return summary, evaluation._domains(tmp_path, [pair]).failed

    # Asked of a stated type, the floor holds, as the certificate says.
    held, failed = read()
    assert held["selection_check_passed"] is True and "floor_failures" not in held
    assert coverage.no_kernel([held]) == [listed] and not failed
    assert coverage.no_kernel([held], verified=False) == []
    assert challenge.floor_failures(record) == []
    assert unpassed not in driver.verdict({"libraries": [held]})["reasons"]
    # The same record without the type, or with an empty one.
    certificate = record["selection_check"]
    for legacy in (None, {}):
        evidence = domain[shapes.FLOOR]["evidence"]
        evidence.pop("asked_type")
        if legacy is not None:
            evidence["asked_type"] = legacy
        assert evidence["asked_of"] == "Cijk_Bias"
        assert certificate["passes"] is True and certificate["reasons"] == []
        assert certificate["floor_breaches"] == [] and not certificate.get("floor_published")
        summary, failed = read()
        reasons = [driver.UNASKED_FLOOR]
        assert summary == dict(
            held, selection_check_passed=False, floor_verified=False, floor_failures=reasons
        )
        assert summary["no_kernel"] == found["no_kernel"]
        assert coverage.no_kernel([summary]) == []
        assert coverage.no_kernel([summary], verified=False) == [dict(listed, reasons=reasons)]
        assert unpassed in driver.verdict({"libraries": [summary]})["reasons"]
        assert challenge.floor_failures(record) == reasons and failed == {pair: reasons}
        evidence["asked_type"] = dict(ASKED)
    assert driver.UNASKED_FLOOR.startswith("size domain: ")
    # A library without a floor has none to ask of anything.
    record["selection_check"]["domain"] = _domain()
    record["sizes"].update(_domain())
    del record["sizes"][shapes.FLOOR]
    assert "floor_failures" not in driver._summary(record)


# --- one verdict for every reader of a recorded floor -----------------------------------------


def _complete(monkeypatch, tmp_path):
    """``(record, floor)`` of a (faked) synthesis that passed. The complete record has one
    floor recorded twice, each copy its own, with the sizes it sampled and in the domain of
    its certificate."""
    record, _ = _synthesize(monkeypatch, tmp_path, final_loss=0.0)
    found = _floor(asked_of="Cijk_Bias", asked_type=dict(ASKED))
    domain = _domain(found)
    record["selection_check"]["domain"] = json.loads(json.dumps(domain))
    record["sizes"].update(json.loads(json.dumps(domain)))
    return record, found


def _readings(record, directory):
    """What each reader of a recorded floor makes of ``record``. The readers are the job's
    row, the two lists of the gate, the challenge, and the evaluation, which reads the record
    from the job's directory."""
    pair = (record["type"], record["layout"])
    path = directory / driver.slug(pair[0]) / f"record_{pair[1]}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, default=str))
    summary = driver._summary(record)
    return {
        "row": summary.get("floor_failures", []),
        "passes": summary["selection_check_passed"],
        "verified": coverage.no_kernel([summary]),
        "unverified": coverage.no_kernel([summary], verified=False),
        "challenge": challenge.floor_failures(record),
        "evaluation": dict(evaluation._domains(directory, [pair]).failed),
    }


def _unverified(pair, found, reasons):
    """The readings of a floor that is not verified, for ``reasons``."""
    listed = {"type": pair[0], "layout": pair[1], "sizes": found["no_kernel"], "reasons": reasons}
    return {
        "row": reasons,
        "passes": False,
        "verified": [],
        "unverified": [listed],
        "challenge": reasons,
        "evaluation": {pair: reasons},
    }


def test_a_floor_without_a_certificates_verdict_is_no_verified_floor(monkeypatch, tmp_path):
    """An empty list of floor failures is a verdict only of a certificate that gave one. A
    record whose sizes have a floor and whose certificate is gone, holds only its domain or
    states no verdict, verifies nothing, and every reader says so."""
    record, found = _complete(monkeypatch, tmp_path)
    pair = (record["type"], record["layout"])
    assert _readings(record, tmp_path) == {
        "row": [],
        "passes": True,
        "verified": [{"type": pair[0], "layout": pair[1], "sizes": found["no_kernel"]}],
        "unverified": [],
        "challenge": [],
        "evaluation": {},
    }
    certificate = record["selection_check"]
    for kept in (None, {"domain": certificate["domain"]}, dict(certificate, passes=None)):
        bare = {name: value for name, value in record.items() if name != "selection_check"}
        if kept is not None:
            bare["selection_check"] = kept
        assert driver.floor_failures(bare) == [driver.UNVOUCHED_FLOOR]
        assert _readings(bare, tmp_path) == _unverified(pair, found, [driver.UNVOUCHED_FLOOR])
    assert driver.UNVOUCHED_FLOOR.startswith("size domain: ")
    # The row names what the certificate's floor leaves out, as it states it. An empty list
    # of a recorded floor stays one, with the sampled sizes on record or without them.
    for sizes in ({}, {"sizes": {shapes.FLOOR: _recorded_floor([])}}):
        empty = driver._summary(_record("NN", left_out=[], **sizes))
        assert empty["no_kernel"] == [] and "floor_failures" not in empty
    # Without a floor there is nothing to vouch for, with a certificate or without one.
    assert driver.floor_failures({"type": pair[0], "layout": pair[1], "outcome": "failed"}) == []


def test_a_certificate_vouches_only_for_the_floor_the_sizes_were_sampled_with(
    monkeypatch, tmp_path
):
    """The evaluation reads the floor of the sampled sizes, the row the certificate's. A
    passing certificate says nothing of a sampled floor that is not its own, by its JSON,
    or that does not name the type it was asked of, and every reader says so."""
    record, found = _complete(monkeypatch, tmp_path)
    pair = (record["type"], record["layout"])
    sampled, certified = record["sizes"][shapes.FLOOR], record["selection_check"]["domain"]
    assert sampled == certified[shapes.FLOOR] and sampled is not certified[shapes.FLOOR]
    assert driver.floor_failures(record) == []
    # The asked type gone from the sampled floor alone.
    asked = sampled["evidence"].pop("asked_type")
    reasons = [driver.UNLIKE_FLOORS, driver.UNASKED_FLOOR]
    assert _readings(record, tmp_path) == _unverified(pair, found, reasons)
    sampled["evidence"]["asked_type"] = asked
    assert driver.floor_failures(record) == []
    # A 1 where the certificate's floor has ``true`` is equal to ``==`` and another floor to
    # the predicates, which read ``true`` only.
    sampled["kernels"][0]["BufferLoad"] = 1
    assert sampled == certified[shapes.FLOOR]
    assert _readings(record, tmp_path) == _unverified(pair, found, [driver.UNLIKE_FLOORS])
    sampled["kernels"][0]["BufferLoad"] = True
    # A floor in one of the two only.
    for holder in (record["sizes"], certified):
        kept = holder.pop(shapes.FLOOR)
        assert _readings(record, tmp_path) == _unverified(pair, found, [driver.UNLIKE_FLOORS])
        holder[shapes.FLOOR] = kept
    assert _readings(record, tmp_path)["row"] == [] and driver.UNLIKE_FLOORS.startswith(
        "size domain: "
    )


def test_a_certificate_without_both_floor_checks_gives_no_verdict_on_its_floor(
    monkeypatch, tmp_path
):
    """The verdict on a floor is the result of its two checks, as the synthesis records
    them, the list of kernels derived below it and what the published type answered. A
    certificate with a verdict of its own that lacks one of them, or holds something else
    in its place, says nothing of the floor, and each reader names what is missing."""
    record, found = _complete(monkeypatch, tmp_path)
    pair = (record["type"], record["layout"])
    certificate = record["selection_check"]
    assert certificate["passes"] is True and certificate["floor_breaches"] == []
    assert "floor_published" in certificate and certificate["floor_published"] is None
    assert driver.floor_failures(record) == []

    def without(name):
        return {key: value for key, value in certificate.items() if key != name}

    cases = {
        "no floor_breaches": (without("floor_breaches"), [driver.UNCHECKED_BREACHES]),
        "no floor_published": (without("floor_published"), [driver.UNCHECKED_PUBLISHED]),
        "breaches of a wrong type": (
            dict(certificate, floor_breaches="none"),
            [driver.UNCHECKED_BREACHES],
        ),
        "null for the breaches": (
            dict(certificate, floor_breaches=None),
            [driver.UNCHECKED_BREACHES],
        ),
        "a list for the published type": (
            dict(certificate, floor_published=[]),
            [driver.UNCHECKED_PUBLISHED],
        ),
        "neither": (
            without("floor_breaches") | {"floor_published": False},
            [driver.UNCHECKED_BREACHES, driver.UNCHECKED_PUBLISHED],
        ),
    }
    for name, (kept, reasons) in cases.items():
        assert driver.floor_failures(dict(record, selection_check=kept)) == reasons, name
        found_ = _readings(dict(record, selection_check=kept), tmp_path)
        assert found_ == _unverified(pair, found, reasons), name
    # An object in the place of the published type is a result, and not a clean one. It
    # names another type than the floor was asked of, with a drift in its words or without.
    answered = {"asked_of": "Cijk_Bias", "differs": [], "drift": None}
    named = dict(record, selection_check=dict(certificate, floor_published=answered))
    assert driver.floor_failures(named) == [driver.PUBLISHED_ELSEWHERE]
    assert _readings(named, tmp_path) == _unverified(pair, found, [driver.PUBLISHED_ELSEWHERE])
    for reason in (driver.UNCHECKED_BREACHES, driver.UNCHECKED_PUBLISHED):
        assert reason.startswith("size domain: ")


# --- the proof of a floor, condition by condition ---------------------------------------------


def _drop(*path):
    """An edit of a record that deletes the key at ``path``."""

    def edit(record):
        for name in path[:-1]:
            record = record[name]
        del record[path[-1]]

    return edit


def _put(value, *path):
    """An edit of a record that puts ``value`` at ``path``."""

    def edit(record):
        for name in path[:-1]:
            record = record[name]
        record[path[-1]] = value

    return edit


def _both(edit):
    """An edit of both recorded copies of a floor alike, so their JSON stays one."""

    def edit_both(record):
        edit(record["sizes"][shapes.FLOOR])
        edit(record["selection_check"]["domain"][shapes.FLOOR])

    return edit_both


def _one_for_true(*path):
    """An edit of one recorded floor that puts a 1 where its first kernel has ``true``."""
    return _put(1, *path, shapes.FLOOR, "kernels", 0, "BufferLoad")


FLOORS = (("sizes", shapes.FLOOR), ("selection_check", "domain", shapes.FLOOR))
NAMED = {"asked_of": "Cijk_Bias", "published_as": "Cijk", "differs": ["UseBias"], "drift": DRIFT}
OWN = "size domain: a failure the certificate words itself"
# name: (the one change to a complete record that every reader takes for verified, the
# reasons every reader then gives). There is one block for each condition of
# driver.floor_failures, with a key deleted, a value of another type, an empty one and a
# copy that differs.
BROKEN = {
    # 1. The certificate is an object and states a verdict.
    "no certificate": (_drop("selection_check"), [driver.UNVOUCHED_FLOOR]),
    "certificate: null": (_put(None, "selection_check"), [driver.UNVOUCHED_FLOOR]),
    "certificate: a list": (_put(["passes"], "selection_check"), [driver.UNVOUCHED_FLOOR]),
    "certificate: a word": (_put("passes", "selection_check"), [driver.UNVOUCHED_FLOOR]),
    "no passes": (_drop("selection_check", "passes"), [driver.UNVOUCHED_FLOOR]),
    "passes: null": (_put(None, "selection_check", "passes"), [driver.UNVOUCHED_FLOOR]),
    "passes: a 1": (_put(1, "selection_check", "passes"), [driver.UNVOUCHED_FLOOR]),
    "passes: a word": (_put("true", "selection_check", "passes"), [driver.UNVOUCHED_FLOOR]),
    # 2. It carries its reasons, a list, and none is one of the size domain.
    "no reasons": (_drop("selection_check", "reasons"), [driver.UNLISTED_REASONS]),
    "reasons: null": (_put(None, "selection_check", "reasons"), [driver.UNLISTED_REASONS]),
    "reasons: a word": (_put(OWN, "selection_check", "reasons"), [driver.UNLISTED_REASONS]),
    "reasons: an object": (_put({}, "selection_check", "reasons"), [driver.UNLISTED_REASONS]),
    "reasons: one of the size domain": (_put([OWN], "selection_check", "reasons"), [OWN]),
    "reasons: not words": (
        _put([None], "selection_check", "reasons"),
        [driver.UNREADABLE_FLOOR.format("AttributeError")],
    ),
    # 3. It carries the result of each check of the floor, and both are clean.
    "no floor_breaches": (_drop("selection_check", "floor_breaches"), [driver.UNCHECKED_BREACHES]),
    "floor_breaches: null": (
        _put(None, "selection_check", "floor_breaches"),
        [driver.UNCHECKED_BREACHES],
    ),
    "floor_breaches: a word": (
        _put("none", "selection_check", "floor_breaches"),
        [driver.UNCHECKED_BREACHES],
    ),
    "floor_breaches: an object": (
        _put({}, "selection_check", "floor_breaches"),
        [driver.UNCHECKED_BREACHES],
    ),
    "floor_breaches: a breach no reason states": (
        _put([BREACH], "selection_check", "floor_breaches"),
        _failures([BREACH]),
    ),
    "no floor_published": (
        _drop("selection_check", "floor_published"),
        [driver.UNCHECKED_PUBLISHED],
    ),
    "floor_published: false": (
        _put(False, "selection_check", "floor_published"),
        [driver.UNCHECKED_PUBLISHED],
    ),
    "floor_published: a list": (
        _put([], "selection_check", "floor_published"),
        [driver.UNCHECKED_PUBLISHED],
    ),
    "floor_published: a word": (
        _put("Cijk", "selection_check", "floor_published"),
        [driver.UNCHECKED_PUBLISHED],
    ),
    "floor_published: an empty object": (
        _put({}, "selection_check", "floor_published"),
        [driver.PUBLISHED_ELSEWHERE],
    ),
    "floor_published: a type without a drift": (
        _put(dict(NAMED, differs=[], drift=None), "selection_check", "floor_published"),
        [driver.PUBLISHED_ELSEWHERE],
    ),
    "floor_published: a drift no reason states": (
        _put(dict(NAMED), "selection_check", "floor_published"),
        _failures(drift=DRIFT),
    ),
    # 4. Its domain holds the floor, and the sampled sizes of the record hold the same one.
    "no certificate domain": (_drop("selection_check", "domain"), [driver.UNLIKE_FLOORS]),
    "certificate domain: null": (_put(None, "selection_check", "domain"), [driver.UNLIKE_FLOORS]),
    "certificate domain: a list": (_put([], "selection_check", "domain"), [driver.UNLIKE_FLOORS]),
    "no certified floor": (_drop(*FLOORS[1]), [driver.UNLIKE_FLOORS]),
    "certified floor: null": (
        _put(None, *FLOORS[1]),
        [driver.UNLIKE_FLOORS, driver.UNASKED_FLOOR],
    ),
    "certified floor: an empty object": (
        _put({}, *FLOORS[1]),
        [driver.UNLIKE_FLOORS, driver.UNASKED_FLOOR],
    ),
    "certified floor: a 1 for true": (
        _one_for_true("selection_check", "domain"),
        [driver.UNLIKE_FLOORS],
    ),
    "no sampled floor": (_drop(*FLOORS[0]), [driver.UNLIKE_FLOORS]),
    "sampled floor: null": (
        _put(None, *FLOORS[0]),
        [driver.UNLIKE_FLOORS, driver.UNASKED_FLOOR],
    ),
    "sampled floor: a 1 for true": (_one_for_true("sizes"), [driver.UNLIKE_FLOORS]),
    "sizes: null": (_put(None, "sizes"), [driver.UNLIKE_FLOORS]),
    "sizes: a list": (_put([], "sizes"), [driver.UNLIKE_FLOORS]),
    # 5. Each recorded floor names the problem type it was asked of.
    "no asked_type": (
        _both(lambda floor: floor["evidence"].pop("asked_type")),
        [driver.UNASKED_FLOOR],
    ),
    "asked_type: an empty object": (
        _both(lambda floor: floor["evidence"].update(asked_type={})),
        [driver.UNASKED_FLOOR],
    ),
    "asked_type: true": (
        _both(lambda floor: floor["evidence"].update(asked_type=True)),
        [driver.UNASKED_FLOOR],
    ),
    "asked_type: a list": (
        _both(lambda floor: floor["evidence"].update(asked_type=["TransposeA"])),
        [driver.UNASKED_FLOOR],
    ),
    "asked_type: a word": (
        _both(lambda floor: floor["evidence"].update(asked_type="Cijk_Bias")),
        [driver.UNASKED_FLOOR],
    ),
    "no evidence": (_both(lambda floor: floor.pop("evidence")), [driver.UNASKED_FLOOR]),
    "evidence: null": (
        _both(lambda floor: floor.update(evidence=None)),
        [driver.UNASKED_FLOOR],
    ),
    "asked_type gone from the sampled floor": (
        _drop(*FLOORS[0], "evidence", "asked_type"),
        [driver.UNLIKE_FLOORS, driver.UNASKED_FLOOR],
    ),
}
# The evaluation reads a record's sizes for its domain. Without them it has none to judge
# a row by, and says nothing of the floor.
NO_DOMAIN = ("sizes: null", "sizes: a list")
# With sizes that hold no floor, the domain it reads leaves nothing out for want of a kernel.
# What is left of the floor there is the least size it raised in the box.
NO_SAMPLED_FLOOR = ("no sampled floor", "sampled floor: null")
# What the floor of ``_complete`` (N of 2 or more) says of a row with N = 1.
RULE = "no kernel: LeadingFree1SizesGreaterOrEqual 2"


def _disclosed(record, directory):
    """``(outside_domain, gaps)`` of the evaluation's disclosure of two rows of the type of
    ``record``, which ``_readings`` has written to ``directory``. The rows are
    (64, 1, 64, 1), which the floor of ``_complete`` leaves out, and (64, 64, 64, 1), inside.
    The recorded domains themselves are left out of the result."""
    pair = (record["type"], record["layout"])
    dataset = directory / "rows.tsv"
    dataset.write_text(f"type\tm\tn\tk\tbatch\n{pair[0]}\t64\t1\t64\t1\n{pair[0]}\t64\t64\t64\t1\n")
    entry = {"bytes": dataset.stat().st_size, "path": str(dataset)}
    found = evaluation._disclosure(entry, directory, {pair: {}}, [])
    outside = {name: value for name, value in found["outside_domain"].items() if name != "domains"}
    return outside, found["gaps"]


def test_a_floor_is_verified_only_while_every_condition_of_its_proof_holds(monkeypatch, tmp_path):
    """``driver.floor_failures`` is a proof. From one complete record that every reader takes
    for verified, each single change that breaks a condition of it (a key deleted, a value
    of another type, an empty one, a copy that differs) leaves the floor unverified, with
    the reason, in the row, in the lists the gate takes, in the challenge and in what the
    evaluation's disclosure reads. The disclosure itself is asked too, of a row the floor
    leaves out, which is a fact of the floor for the complete record alone."""
    record, found = _complete(monkeypatch, tmp_path)
    pair = (record["type"], record["layout"])
    listed = {"type": pair[0], "layout": pair[1], "sizes": found["no_kernel"]}
    verified = {
        "row": [],
        "passes": True,
        "verified": [listed],
        "unverified": [],
        "challenge": [],
        "evaluation": {},
    }
    assert _readings(record, tmp_path) == verified
    assert driver._summary(record)["floor_verified"] is True
    # In the disclosure itself the row the floor leaves out has no kernel, for a fact.
    known = {"rows": 0, "libraries": []}
    assert _disclosed(record, tmp_path) == (
        {"rows": 1, "reasons": {RULE: 1}, "domain_unknown": known},
        [],
    )
    library = f"{pair[0]} {pair[1]}"
    certificate = record["selection_check"]
    assert certificate["passes"] is True and certificate["reasons"] == []
    assert certificate["floor_breaches"] == [] and certificate["floor_published"] is None
    for where in FLOORS:
        floor = record
        for name in where:
            floor = floor[name]
        assert (
            floor["evidence"]["asked_type"] == ASKED and floor["kernels"][0]["BufferLoad"] is True
        )
    whole = copy.deepcopy(record)
    for name, (edit, reasons) in BROKEN.items():
        broken = copy.deepcopy(record)
        edit(broken)
        expected = _unverified(pair, found, reasons)
        if name in NO_DOMAIN:
            expected["evaluation"] = {}
        assert driver.floor_failures(broken) == reasons, name
        assert _readings(broken, tmp_path) == expected, name
        assert driver._summary(broken)["floor_verified"] is False, name
        assert reasons and all(why.startswith("size domain: ") for why in reasons), name
        # The disclosure itself never states that row as a fact.
        gaps = []
        if name in NO_DOMAIN:
            # With no domain to judge a row by, both rows are of an unknown domain, and it
            # says so.
            unknown = {"rows": 2, "libraries": [library]}
            disclosed = {"rows": 0, "reasons": {}, "domain_unknown": unknown}
            gaps = [f"dataset: no sampling domain recorded for {library}"]
        else:
            # Outside by the floor's predicate or, where the sizes it reads hold no floor,
            # by the least size the floor left in their box, and marked, with the reasons.
            left = RULE
            if name in NO_SAMPLED_FLOOR:
                left = f"n outside [2, {broken['sizes']['box']['n'][1]}]"
            floors = [{"type": pair[0], "layout": pair[1], "reasons": reasons}]
            disclosed = {
                "rows": 1,
                "reasons": {f"unverified: {left}": 1},
                "domain_unknown": known,
                "unverified": {"rows": 1, "floors": floors},
            }
        assert all(why.startswith(shapes.UNVERIFIED) for why in disclosed["reasons"]), name
        assert _disclosed(broken, tmp_path) == (disclosed, gaps), name
    assert record == whole and _readings(record, tmp_path) == verified
    # What is no condition of the proof. A certificate that fails on something else says
    # nothing against its floor.
    other = copy.deepcopy(record)
    other["selection_check"].update(passes=False, reasons=["final_test: worst 0.2000 above 0.0500"])
    assert _readings(other, tmp_path) == dict(verified, passes=False)
    # A record without its sampled sizes is judged by its certificate alone. No size was
    # sampled with another floor, and the evaluation has no domain to judge a row by.
    alone = {name: value for name, value in record.items() if name != "sizes"}
    assert driver.floor_failures(alone) == [] and _readings(alone, tmp_path) == verified
