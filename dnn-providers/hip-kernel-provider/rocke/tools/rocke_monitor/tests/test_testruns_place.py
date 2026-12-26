# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/testruns/place.py: every requirement kind, both owner levels, fan-out by target, CPU jobs off
accelerators, blocking runners first, labels never adding a blocking runner, gaps at plan time, and each
`cannot_run_here` kind (a move, blocked or INCOMPLETE, not moved), with a job planned but not run holding the gate.
"""

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rkmon_lib.testruns import outcome as oc  # noqa: E402
from rkmon_lib.testruns import place, plans  # noqa: E402


def host(programs=(), resources=None, modules=()):
    return [
        {
            "name": "host",
            "kind": "host",
            "provides": {
                "os": "linux",
                "programs": list(programs),
                "python_modules": list(modules),
            },
        },
        *(
            [
                {
                    "name": "kit",
                    "kind": "tree",
                    "source": {"installed": "/opt/kit"},
                    "version_file": "V",
                    "owner": level,
                    "provides": {"resources": [name]},
                }
                for name, level in (resources or {}).items()
            ]
        ),
    ]


def runner(
    name,
    components,
    accelerator=None,
    devices=None,
    backend="far",
    exclusive=False,
    blocking=True,
):
    r = {
        "name": name,
        "backend": backend,
        "accelerator": accelerator,
        "devices": devices if devices is not None else (1 if accelerator else 0),
        "exclusive_machine": exclusive,
    }
    return place.runner_view(r, components, blocking)


RUNNERS = [
    runner("cpu", host(["git", "python3"], modules=["yaml"]), backend="here"),
    runner("build", host(["cmake", "git"], {"kit-root": "account"}), exclusive=True),
    runner(
        "acc-a",
        host(["ctest"], {"kit-root": "administrator"}),
        accelerator="t-a",
        exclusive=True,
    ),
    runner(
        "acc-b",
        host(["ctest"], {"kit-root": "account"}),
        accelerator="t-b",
        blocking=False,
    ),
]
ORDER = ["cpu", "build", "acc-a", "acc-b"]


def job(name, **req):
    extra = req.pop("extra", {})
    return plans.job(
        {"name": name, "kind": "check", "command": ["x"], "requirements": req, **extra}
    )


class TestMatch(unittest.TestCase):
    def test_the_runner_view(self):
        view = RUNNERS[2]
        self.assertEqual(
            view["capabilities"]["resources"],
            [{"name": "kit-root", "owner": "administrator"}],
        )
        self.assertTrue(view["capabilities"]["exclusive_machine"])
        self.assertEqual(
            (view["accelerator"], view["devices"], view["backend"]), ("t-a", 1, "far")
        )

    def test_every_requirement_kind(self):
        cpu, build, acc_a, acc_b = RUNNERS
        self.assertEqual(place.missing(job("j", os="linux", programs=["git"]), cpu), [])
        self.assertEqual(place.missing(job("j", os="windows"), cpu), ["os:windows"])
        self.assertEqual(
            place.missing(job("j", programs=["cmake", "git"]), cpu), ["program:cmake"]
        )
        self.assertEqual(
            place.missing(job("j", python_modules=["yaml", "np"]), cpu),
            ["python_module:np"],
        )
        self.assertEqual(
            place.missing(job("j", resources=[{"name": "kit-root"}]), cpu),
            ["resource:kit-root"],
        )
        self.assertEqual(
            place.missing(job("j", exclusive_machine=True), cpu), ["exclusive_machine"]
        )
        self.assertEqual(place.missing(job("j", exclusive_machine=True), build), [])
        acc = {"targets": ["t-a", "t-b"], "devices": 1}
        self.assertEqual(place.missing(job("j", accelerator=acc), acc_a), [])
        self.assertEqual(
            place.missing(job("j", accelerator=acc), acc_a, target="t-b"),
            ["accelerator:t-b"],
        )
        self.assertEqual(
            place.missing(job("j", accelerator=acc), cpu), ["accelerator:t-a,t-b"]
        )
        self.assertEqual(
            place.missing(
                job("j", accelerator={"targets": ["t-a"], "devices": 2}), acc_a
            ),
            ["devices:2"],
        )
        self.assertEqual(place.missing(job("j"), acc_a), ["cpu"])
        self.assertEqual(
            place.missing(job("j"), cpu, backends=["far"]), ["backend:far"]
        )

    def test_both_owner_levels(self):
        _, build, acc_a, _ = RUNNERS
        account = job("j", resources=[{"name": "kit-root", "owner": "account"}])
        admin = job("j", resources=[{"name": "kit-root", "owner": "administrator"}])
        self.assertEqual(place.missing(account, build), [])
        self.assertEqual(place.missing(account, acc_a, target=None), ["cpu"])
        acc_account = job(
            "j",
            resources=[{"name": "kit-root", "owner": "account"}],
            accelerator={"targets": ["t-a"]},
        )
        acc_admin = job(
            "j",
            resources=[{"name": "kit-root", "owner": "administrator"}],
            accelerator={"targets": ["t-a"]},
        )
        self.assertEqual(
            place.missing(acc_account, acc_a), [], "administrator serves account"
        )
        self.assertEqual(place.missing(acc_admin, acc_a), [])
        self.assertEqual(
            place.missing(admin, build),
            ["resource:kit-root at administrator"],
            "account never serves administrator",
        )


class TestPlace(unittest.TestCase):
    def test_fan_out_by_target_and_cpu_jobs_kept_off_accelerators(self):
        jobs = [
            job("lint", programs=["git"]),
            job("tests", accelerator={"targets": ["t-a", "t-b"]}, programs=["ctest"]),
        ]
        placements, not_placed = place.place(
            jobs, RUNNERS, ORDER, ["cpu", "build", "acc-a"]
        )
        self.assertEqual(
            [(p["run"], p["runner"], p["target"], p["blocking"]) for p in placements],
            [
                ("lint", "cpu", None, True),
                ("tests-t-a", "acc-a", "t-a", True),
                ("tests-t-b", "acc-b", "t-b", False),
            ],
        )
        self.assertEqual(not_placed, [])

    def test_blocking_runners_first_and_a_named_runner(self):
        twins = [runner("x1", host(["git"])), runner("x2", host(["git"]))]
        order = place.candidates(["x1", "x2"], blocking=["x2"])
        self.assertEqual(order, ["x2", "x1"])
        placements, _ = place.place([job("a", programs=["git"])], twins, order, ["x2"])
        self.assertEqual(placements[0]["runner"], "x2")
        placements, _ = place.place([job("a", runner="x1")], twins, order, ["x2"])
        self.assertEqual(placements[0]["runner"], "x1")
        _, not_placed = place.place(
            [job("a", runner="x1", programs=["cmake"])], twins, order, ["x2"]
        )
        self.assertEqual(not_placed[0]["why"], "x1 lacks: program:cmake")

    def test_labels_never_add_a_blocking_runner(self):
        order = place.candidates(["cpu"], blocking=["cpu"], added=["acc-b", "cpu"])
        self.assertEqual(order, ["cpu", "acc-b"])
        placements, _ = place.place(
            [job("t", accelerator={"targets": ["t-b"]})], RUNNERS, order, ["cpu"]
        )
        self.assertEqual(
            (placements[0]["runner"], placements[0]["blocking"]), ("acc-b", False)
        )

    def test_gaps_at_plan_time(self):
        jobs = [
            job(
                "win",
                os="windows",
                extra={"owner": "<owner A>", "check": "integration"},
            ),
            job("lint", programs=["git"]),
        ]
        placements, not_placed = place.place(jobs, RUNNERS, ORDER, ["cpu"])
        self.assertEqual([p["run"] for p in placements], ["lint"])
        self.assertEqual(
            not_placed,
            [
                {
                    "job": "win",
                    "run": "win",
                    "check": "integration",
                    "gate": "blocking",
                    "owner": "<owner A>",
                    "why": "no runner has: os:windows",
                }
            ],
        )

    def test_needs_stay_on_the_backend_of_the_jobs_they_name(self):
        jobs = [
            job("build", programs=["git"], extra={"kind": "build"}),
            job("use", programs=["git"], extra={"needs": ["build"]}),
        ]
        order = ["build", "cpu"]
        placements, _ = place.place(jobs, RUNNERS, order, order)
        self.assertEqual(
            [(p["run"], p["runner"]) for p in placements],
            [("build", "build"), ("use", "build")],
        )
        placements, not_placed = place.place(jobs, RUNNERS, ["cpu"], ["cpu"])
        self.assertEqual([p["runner"] for p in placements], ["cpu", "cpu"])


class TestCannotRunHere(unittest.TestCase):
    def test_a_missing_capability_moves_never_back_and_then_is_not_run(self):
        twins = [runner(n, host(["git"])) for n in ("x1", "x2", "x3")]
        order = ["x1", "x2", "x3"]
        j = job("a", programs=["git"])
        p = place.place([j], twins, order, order)[0][0]
        verdict, _ = oc.cannot_run_here(
            {"kind": "missing_capability", "missing": ["program:git"]}
        )
        self.assertEqual(verdict, oc.CANNOT_RUN_HERE)
        p = place.move(j, p, twins, order, blocking=order)
        self.assertEqual((p["runner"], p["tried"]), ("x2", ["x1", "x2"]))
        p = place.move(j, p, twins, order, blocking=order)
        self.assertEqual(p["runner"], "x3")
        self.assertIsNone(place.move(j, p, twins, order, blocking=order))
        named = job("a", runner="x1")
        self.assertIsNone(place.move(named, dict(p, tried=["x1"]), twins, order))

    def test_planned_but_not_run_holds_the_gate(self):
        entry = {
            "run": "a",
            "runner": "x1",
            "gate": "blocking",
            "check": "test runs",
            "state": "not_run",
            "verdict": None,
        }
        run = {"counted_runners": ["x1"], "jobs": [entry]}
        self.assertEqual(oc.outcome(run)["gate"], oc.PENDING)
        self.assertEqual(oc.outcome(run)["headline"], oc.INCOMPLETE)

    def test_the_other_kinds_are_not_moved(self):
        self.assertEqual(
            oc.cannot_run_here({"kind": "missing_input", "job": "build"}),
            (oc.INCOMPLETE, "input from build missing"),
        )
        self.assertEqual(
            oc.cannot_run_here({"kind": "refused_command", "reason": "shard 5 of 4"}),
            (oc.INCOMPLETE, "refused by the job: shard 5 of 4"),
        )
        self.assertEqual(
            oc.cannot_run_here({"missing": ["x"]})[0],
            oc.INCOMPLETE,
            "no kind counts as refused_command",
        )


if __name__ == "__main__":
    unittest.main()
