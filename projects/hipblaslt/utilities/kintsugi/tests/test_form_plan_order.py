# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A zero-shot job leaves a form to the same library whichever of its libraries finished first.

The job path of ``test_forms`` (the CPU fakes, a pool and a worker that writes each library's
header), with the libraries of a job handed back in a stated order. CPU only.
"""

from concurrent.futures import wait

from kintsugi.advisor.zeroshot import axes, coverage, driver, oracle

from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_forms import ARCH, F16, build, install, scoped

pytestmark = needs_generator

# In the scale class a library scaled in A/B and in C/D also serves each scale alone, so both
# libraries a job plans for these forms admit the C/D scale alone.
ALONE = ("UseScaleAB=Scalar", "UseScaleAB=Vector", "UseScaleCD")
# In the order the test has them planned, which is not the order of their labels.
TOGETHER = ("UseScaleAB=Vector+UseScaleCD", "UseScaleAB=Scalar+UseScaleCD")


def reading(order, read):
    """A stand-in for the driver's ``as_completed``. Once every library it is asked about is
    done, it gives their futures in ``order``, a list of the libraries' (type, layout). ``read``
    gets the (type, layout) of each future it gives, in that order."""

    def pair(future):
        record = future.result()
        return record["type"], record["layout"]

    def as_completed(futures, timeout=None):
        done = list(futures)
        wait(done)
        for future in sorted(done, key=lambda future: order.index(pair(future))):
            read.append(pair(future))
            yield future

    return as_completed


def test_a_form_two_libraries_admit_is_left_to_the_first_in_task_order(tmp_path, monkeypatch):
    # ``install`` sets the fake pool's worker on the class, so give it back after the test.
    monkeypatch.setattr(fakes.Pool, "worker", fakes.Pool.worker)
    # The job builds no MX case, so keep the architecture's MX probes out of the test.
    monkeypatch.setitem(coverage._MX, ARCH, {})
    rows = install(monkeypatch, [scoped(F16, name) for name in ALONE + TOGETHER])
    # Forms of equal reach are planned in the rows' order, the vector library first.
    rows.sort(key=lambda row: row["variant"] != TOGETHER[0])
    scalar, vector, both = (f"{F16}+{name}" for name in ALONE)
    first, second = (f"{F16}+{name}" for name in TOGETHER)
    tasks = [(F16, "NN"), (F16, "TN"), (first, "TN"), (second, "TN")]
    read, jobs = [], []
    for name, order in (("planned", tasks), ("reversed", tasks[::-1])):
        monkeypatch.setattr(driver, "as_completed", reading(order, read))
        jobs.append(build(tmp_path, name, variants=["scale"]))
    # The driver did read the libraries' records in the two orders.
    assert read == tasks + tasks[::-1]
    for result in jobs:
        gate = result["coverage"]
        forms = gate["forms"]
        assert gate["passes"] and forms["required"] == forms["covered"] == 5
        # The plan holds the two scaled libraries, in task order, and no late one.
        assert [(lib["type"], lib["layout"]) for lib in result["libraries"]] == tasks
        served = {entry["type"]: entry["library"] for entry in forms["served_by"]}
        assert served == {scalar: second, vector: first, both: first}
        # The gate reads the libraries in task order too, so the record names one library per form.
        serves = {item["type"]: item["serves"] for item in forms["libraries"]}
        assert all(entry["type"] in serves[entry["library"]] for entry in forms["served_by"])
    assert jobs[0]["coverage"]["forms"] == jobs[1]["coverage"]["forms"]
    # Both scaled libraries do admit the C/D scale alone, as their written headers read.
    headers = coverage.accepted_headers(jobs[1]["libraries"])[(F16, "TN")]
    request = axes.state(oracle.problem_type(both, "TN", False))
    admitting = [label for label, header in headers.items() if axes.admits(header, request)]
    assert admitting == [first, second]
