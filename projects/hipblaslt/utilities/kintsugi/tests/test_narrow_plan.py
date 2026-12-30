# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A served problem type with a 4- or 6-bit input is built from its MX plan, or not at all.

``driver.build_all`` hands the worker of such a base library the plan of its plain case
(``mx.plan``), which holds the kernel parameters, matrix instruction and size lattice of the
staged verdict the pair is served on. Discovery may have reached that verdict in other
processes or read it from the coverage cache; the build's own process then holds no stages of
the pair and probes it for the plan. The matrix here is discovery's answer, and a stand-in
takes the place of that probe (``mx._probe``); everything between the two is the driver's and
``mx``'s own. CPU fakes only, no generator.
"""

from types import SimpleNamespace

import pytest
from kintsugi.advisor.zeroshot import coverage, driver, mx

from . import zeroshot_fakes as fakes

ARCH = "gfxX"
LAYOUTS = coverage.LAYOUTS
FP32, FP4 = "f32->f32/f32", "fp4->f32/f32"
# The typed keys (A, B, D, compute) of the fixture's types. FP4 has 4-bit inputs.
TABLE = {FP32: {"key": ["S", "S", "S", "S"]}, FP4: {"key": ["F4", "F4", "S", "S"]}}
GAP = "NT"  # the layout FP4 is not served in
SERVED = tuple(layout for layout in LAYOUTS if layout != GAP)
PASSED = {"status": "pass", "reason": ""}
GUARDED = {"status": "guarded", "violations": 0}
# A probe that could not write its scratch file has no verdict on the loader and the gate
# (``mx._probe``). That is an error, which ``mx`` does not keep.
FULL_DISK = {
    "status": "error",
    "reason": "the stage probe failed: [Errno 28] No space left on device",
}
UNWRITTEN = {"loader": FULL_DISK, "publication": FULL_DISK}
# A probe whose scorer build does not answer is a verdict, which ``mx`` keeps (a gap).
UNSCORED = {"scoring": {"status": "blocked", "reason": "origami-score cannot rank: no module"}}
# Both. The scorer refuses the kernel at length, and then the scratch file cannot be written.
# The case is an error at the loader stage; its reasons, joined, begin with the scorer's.
REFUSED = "the scorer binding cannot score the kernel: " + "rank_latency returned nothing; " * 12
UNSCORED_AND_UNWRITTEN = {**UNWRITTEN, "scoring": {"status": "blocked", "reason": REFUSED}}
OTHER_K = 16  # the K step of the lattice of another build's kernel, of no layout's here


def kernel(layout):
    """What the generation stage keeps of the kernel a pair's probe assembled. The K step of
    the size lattice differs by layout here, so that a plan tells which pair it is of."""
    return {
        "instruction": [16, 16, 128, 1],
        "pins": {"UseSubtileImpl": True, "GlobalSplitU": 1},
        "probe": {"wt0": 4},
        "lattice": {"m": 1, "n": 1, "k": 32 * (1 + LAYOUTS.index(layout))},
    }


def stages(layout, **stopped):
    """What ``mx._probe`` returns for a pair whose kernel assembles. Every CPU stage passes
    but those of ``stopped``."""
    found = dict.fromkeys(mx.CPU_STAGES, PASSED)
    found["generation"] = dict(PASSED, kernel=kernel(layout))
    found["scoring"] = dict(PASSED, details={"seeding": {"mode": "mi"}})
    found["launch"] = {"status": "not_run", "reason": "a GPU stage"}
    return {**found, **stopped}


def plan(layout):
    """The plan of FP4's base library in ``layout``, written out from that kernel."""
    return {
        "case": f"{FP4} {layout} none+none column/column",
        "base": True,
        "problem": {},
        "pins": {"UseSubtileImpl": True, "GlobalSplitU": 1},
        "instruction": [16, 16, 128, 1],
        "probe": {"wt0": 4},
        "lattice": {"m": 1, "n": 1, "k": 32 * (1 + LAYOUTS.index(layout))},
    }


def verdict(label, layout):
    """A layout's verdict as ``coverage.probe`` returns one (``mx.base_probe`` for FP4)."""
    found = {"type": label, "layout": layout, "key": TABLE[label]["key"]}
    if (label, layout) == (FP4, GAP):
        return dict(found, status="gap", served=False, reason="scoring: no kernel to rank")
    return dict(found, status="served", served=True, reason="", ranked_by_origami=True)


def passed(result):
    """Whether a job ended with the verdict of a job that succeeded (``driver.VERDICT_STATES``)
    and with no reason against it."""
    found = result["verdict"]
    return driver.VERDICT_STATES[found["status"]] == "succeeded" and found["reasons"] == []


@pytest.fixture
def job(tmp_path, monkeypatch):
    """A build on the CPU fakes of FP32 and FP4, which discovery found served in every layout
    but FP4's ``GAP``. This process probed neither type (they were probed in other processes
    or read from the coverage cache), so it keeps no staged verdict.

    ``probed`` lists the pairs this process probes, ``stopped`` gives the probe of a pair the
    stages that do not pass, and ``dispatched`` lists each library worker with its plan."""
    fakes.install(monkeypatch, labels=(), arch=ARCH)
    fakes.machine(monkeypatch)
    rows = [
        coverage._row(label, {layout: verdict(label, layout) for layout in LAYOUTS})
        for label in TABLE
    ]
    monkeypatch.setattr(coverage, "_MATRIX", {ARCH: rows})
    monkeypatch.setattr(coverage, "candidates", lambda: TABLE)
    monkeypatch.setattr(mx, "_LIBRARY", {})
    state = SimpleNamespace(probed=[], stopped={}, dispatched=[], out=tmp_path / "job")

    def probe(arch, case, api_verdict, fields, wanted):
        assert arch == ARCH and mx.plain(case) and not fields, mx.case_id(case)
        pair = (case.label, case.layout)
        state.probed.append(pair)
        return stages(case.layout, **state.stopped.get(pair, {}))

    write = fakes.worker()

    def worker(arch, label, layout, out_dir, deny, options):
        state.dispatched.append((label, layout, options.get("mx")))
        return write(arch, label, layout, out_dir, deny, options)

    monkeypatch.setattr(mx, "_probe", probe)
    monkeypatch.setattr(fakes.Pool, "worker", worker)
    state.build = lambda **arguments: driver.build_all(
        ARCH, state.out, progress=lambda _m: None, attestation=lambda: GUARDED, **arguments
    )
    return state


def test_the_fixture_is_a_narrow_type_beside_one_that_is_not(job):
    assert mx.narrow(TABLE[FP4]["key"]) and not mx.narrow(TABLE[FP32]["key"])
    served, not_served = driver.served_types(ARCH)
    assert [row["type"] for row in served] == [FP32, FP4] and not_served == []
    statuses = {layout: found["status"] for layout, found in served[1]["layouts"].items()}
    assert statuses == {layout: "gap" if layout == GAP else "served" for layout in LAYOUTS}
    assert job.probed == [] and mx._LIBRARY == {}  # discovery was not this process's
    # The plan written out above is the one ``mx.plan`` makes of the probe's kernel.
    assert mx.plan(ARCH, mx.plain_case(FP4, "TN")) == plan("TN")
    assert plan("TN") != plan("TT") and job.probed == [(FP4, "TN")]


@pytest.mark.parametrize(
    "stopped,said,why",
    [
        pytest.param(
            UNWRITTEN, "is error at the loader stage", "No space left on device", id="probe-failed"
        ),
        pytest.param(
            UNSCORED, "is gap at the scoring stage", "origami-score cannot rank", id="other-verdict"
        ),
        pytest.param(
            UNSCORED_AND_UNWRITTEN,
            "is error at the loader stage",
            "No space left on device",
            id="probe-failed-after-a-refusal",
        ),
    ],
)
def test_a_served_narrow_pair_without_its_plan_is_not_built_by_other_rules(job, stopped, said, why):
    """Discovery found FP4 served in TN; the build's own probe of the pair does not give the
    plan, because the tool failed or its verdict is another one. No worker gets the pair
    without the plan, and the build stops before synthesis with the pair, its case and the
    reason of the stage that stopped it."""
    job.stopped[(FP4, "TN")] = stopped
    refusal = None
    try:
        job.build()
    except coverage.CoverageError as error:
        refusal = str(error)
    unplanned = [
        (label, layout) for label, layout, given in job.dispatched if label == FP4 and not given
    ]
    assert not unplanned, f"synthesized without their MX plan: {unplanned}"
    assert refusal is not None, "the build went on without saying that a plan was missing"
    assert refusal.startswith(f"{FP4} TN ") and plan("TN")["case"] in refusal, refusal
    assert said in refusal and why in refusal, refusal
    # The reason is that of the one probe the build made of the pair.
    assert job.probed.count((FP4, "TN")) == 1
    # The build stops before synthesis. No library was started, and the directory holds none
    # and no record.
    assert job.dispatched == []
    assert not list(job.out.rglob("*.yaml")) and not (job.out / "audit").exists()
    assert not (job.out / "zero-shot-job.json").exists()


@pytest.mark.parametrize("here", [False, True], ids=["types-probed-elsewhere", "types-probed-here"])
def test_each_served_narrow_pair_is_built_from_the_plan_of_its_own_verdict(job, here):
    """What a build hands its workers when every plan is there. Each served FP4 pair gets the
    plan of its own kernel, from one probe of the pair; FP32 gets none. With ``here``
    discovery ran in this process, which kept each verdict, so the build probes nothing
    again."""
    if here:
        for layout in SERVED:  # as ``coverage.probe`` asks while it enumerates the types
            assert mx.base_probe(ARCH, FP4, layout)["served"]
        # Nothing is probed again. A probe from here on would fail.
        job.stopped.update({(FP4, layout): UNWRITTEN for layout in SERVED})
    result = job.build()
    assert sorted(job.probed) == sorted((FP4, layout) for layout in SERVED)  # once each
    given = {(label, layout): found for label, layout, found in job.dispatched}
    assert len(given) == len(job.dispatched) == len(LAYOUTS) + len(SERVED)
    assert {pair: found for pair, found in given.items() if pair[0] == FP4} == {
        (FP4, layout): plan(layout) for layout in SERVED
    }
    assert all(given[(FP32, layout)] is None for layout in LAYOUTS)
    # What ``mx.plan`` gives for each pair, from the stages the process holds.
    for layout in SERVED:
        assert given[(FP4, layout)] == mx.plan(ARCH, mx.plain_case(FP4, layout))
    assert len(job.probed) == len(SERVED)
    # A narrow type's library from its plan is the base library of its pair, not an MX one.
    built = sorted((row["type"], row["layout"], row["mx"]) for row in result["libraries"])
    assert built == sorted((label, layout, None) for label, layout in given)
    assert result["mx_libraries"] == []
    assert passed(result), result["verdict"]


def test_the_plan_is_that_of_the_verdict_the_build_was_given(job, monkeypatch):
    """A server runs several builds in one process, and ``mx`` keeps for a pair the stages of
    whichever probe ended last. Here another build's are kept right after this build asked
    for the verdict (a gap, of another kernel). This build reads the verdict of a pair once,
    and its plan is that verdict's."""
    asked, reads = mx.verdict, []

    def verdict_then_the_other_build(arch, case):
        found = asked(arch, case)
        reads.append((case.label, case.layout))
        (key,) = [key for key in mx._LIBRARY if key[1:3] == (case.label, case.layout)]
        other = stages(case.layout, **UNSCORED)
        other["generation"]["kernel"]["lattice"]["k"] = OTHER_K
        mx._LIBRARY[key] = other
        return found

    monkeypatch.setattr(mx, "verdict", verdict_then_the_other_build)
    result = job.build()
    assert sorted(reads) == sorted((FP4, layout) for layout in SERVED)  # one read of each
    given = {(label, layout): found for label, layout, found in job.dispatched}
    assert {pair: found for pair, found in given.items() if pair[0] == FP4} == {
        (FP4, layout): plan(layout) for layout in SERVED
    }
    assert sorted(job.probed) == sorted((FP4, layout) for layout in SERVED)  # once each
    # What ``mx`` holds at this point is the other build's. Read again, it gives no plan, and
    # the plan of its kernel is another one than the worker was given.
    for layout in SERVED:
        wanted = mx.plain_case(FP4, layout)
        assert mx.plan(ARCH, wanted) is None
        unscored = mx.plan(ARCH, wanted, scored=False)
        assert unscored == dict(plan(layout), lattice={"m": 1, "n": 1, "k": OTHER_K})
        assert unscored != given[(FP4, layout)]
    assert passed(result), result["verdict"]


def test_a_narrow_pair_outside_the_scope_of_the_job_is_not_planned(job):
    """A job of other types builds none of FP4's libraries, so it asks for none of its plans."""
    job.stopped.update({(FP4, layout): UNWRITTEN for layout in SERVED})
    result = job.build(types=[FP32])
    assert job.probed == []
    assert sorted(job.dispatched) == sorted((FP32, layout, None) for layout in LAYOUTS)
    assert passed(result), result["verdict"]
