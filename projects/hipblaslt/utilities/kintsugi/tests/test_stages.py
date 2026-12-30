# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What each stage of a per-stage record (``kintsugi.stages/1``) measures and where it is kept."""

import json
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pytest
from kintsugi.advisor.zeroshot import stages

from .parallel_harness import stage_facts
from .test_certificate_stats import _synthesize

BUSY = "import time\nt = time.process_time() + 0.05\nwhile time.process_time() < t: pass"


def _can_count_launches():
    """Whether this interpreter can count launches, asked of the interpreter and not of
    ``stages``. It can with ``sys.monitoring`` (Python 3.12) when one of the tool slots the
    counter takes is free, or already its own."""
    monitoring = getattr(sys, "monitoring", None)
    return monitoring is not None and any(
        monitoring.get_tool(slot) in (None, "kintsugi.stages") for slot in (4, 3)
    )


COUNTS_LAUNCHES = _can_count_launches()
counts_launches = pytest.mark.skipif(
    not COUNTS_LAUNCHES, reason="launches are counted with sys.monitoring (Python 3.12)"
)


def rounding(count):
    """The most by which the sum of ``count`` stage times can exceed the total they are part
    of. Every figure of a record is rounded to the millisecond, so each is off by at most
    half of one."""
    return 0.0005 * (count + 1) + 1e-9


def _busy(seconds):
    end = time.process_time() + seconds
    while time.process_time() < end:
        pass


def _exit(_):
    os._exit(3)


def _affinity():
    """How many CPUs this process may run on, asked of the platform; None where it cannot say."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def test_laps_measure_time_cpu_and_children():
    counter = {"n": 0}
    recorder = stages.Stages("sleep")
    time.sleep(0.05)
    recorder.lap("busy", workers=3, round=2)
    recorder.counting(lambda: dict(counter))
    _busy(0.05)
    counter["n"] += 5
    recorder.lap("children")
    for _ in range(2):
        subprocess.run([sys.executable, "-c", BUSY], check=True)  # nosec B603: a fixed command
    recorder.note(libraries=4)
    recorder.lap("open")
    found = recorder.record()
    assert found["schema"] == stages.SCHEMA and found["clock"] == "monotonic"
    assert found["cpus"]["machine"] == os.cpu_count()
    assert found["cpus"]["affinity"] == _affinity()
    assert found["cpus"] == stages.cpus()
    sleep, busy, children = found["stages"]
    assert [sleep["stage"], busy["stage"], children["stage"]] == ["sleep", "busy", "children"]
    assert sleep["wall_s"] >= 0.05 and sleep["cpu_s"] < sleep["wall_s"]
    assert busy["workers"] == 3 and busy["round"] == 2 and sleep["workers"] == 1
    assert busy["cpu_s"] >= 0.04 and busy["thread_cpu_s"] >= 0.04
    assert busy["n"] == 5 and children["n"] == 0  # counter changes per stage
    assert children["libraries"] == 4
    # the two subprocesses of the stage where launches can be counted, unknown elsewhere
    assert children["processes_started"] == (2 if COUNTS_LAUNCHES else None)
    assert [sleep["processes_started"], busy["processes_started"]] == (
        [0, 0] if COUNTS_LAUNCHES else [None, None]
    )
    assert children["children_cpu_s"] >= 0.08
    assert children["peak_rss_mb"] > 0 and children["children_peak_rss_mb"] > 0
    covered = sum(stage["wall_s"] for stage in found["stages"])
    assert found["total"]["wall_s"] >= covered - rounding(len(found["stages"]))
    assert json.loads(json.dumps(found)) == found
    recorder.close()
    assert [stage["stage"] for stage in recorder.record()["stages"]][-1] == "open"
    assert recorder.elapsed() >= found["total"]["wall_s"]
    # After the last stage has ended no stage is open, so a late fact is taken by none.
    closed = recorder.record()["stages"]
    recorder.note(libraries=9)
    assert recorder.record()["stages"] == closed and closed[-2]["libraries"] == 4


def test_launches_are_counted_wherever_the_interpreter_can_count_them():
    # The count is unknown only where the interpreter cannot count launches.
    assert (stages.launched() is not None) == COUNTS_LAUNCHES


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="sys.monitoring is of Python 3.12")
def test_a_fresh_interpreter_counts_its_launches():
    # No tool of this test run holds a monitoring slot there, so the counter has to work.
    script = (
        "import json, subprocess, sys\n"
        "from kintsugi.advisor.zeroshot import stages\n"
        "recorder = stages.Stages('two')\n"
        "for _ in range(2):\n"
        "    subprocess.run([sys.executable, '-c', 'pass'], check=True)\n"
        "recorder.lap('none')\n"
        "recorder.close()\n"
        "print(json.dumps([stages.launched(), recorder.record()]))\n"
    )
    done = subprocess.run(  # nosec B603: this interpreter, a fixed script
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    launched, record = json.loads(done.stdout.splitlines()[-1])
    assert launched == 2
    assert [stage["processes_started"] for stage in record["stages"]] == [2, 0]
    assert record["total"]["processes_started"] == 2


@pytest.mark.parametrize(
    "unavailable",
    [
        "sys.monitoring = None",
        "[sys.monitoring.use_tool_id(slot, 'another tool') for slot in (3, 4)]",
    ],
)
def test_where_launches_cannot_be_counted_they_are_unknown_and_the_rest_remains(unavailable):
    if "use_tool_id" in unavailable and not hasattr(sys, "monitoring"):
        pytest.skip("the tool slots are those of sys.monitoring (Python 3.12)")
    script = (
        "import json, subprocess, sys\n"
        f"{unavailable}\n"
        "from kintsugi.advisor.zeroshot import stages\n"
        "recorder = stages.Stages('only')\n"
        "subprocess.run([sys.executable, '-c', 'pass'], check=True)\n"
        "recorder.close()\n"
        "import importlib.util\n"  # asked of that interpreter, not of stages
        "measures = importlib.util.find_spec('resource') is not None\n"
        "print(json.dumps([stages.launched(), recorder.record(), measures]))\n"
    )
    done = subprocess.run(  # nosec B603: this interpreter, a fixed script
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    launched, record, measures = json.loads(done.stdout.splitlines()[-1])
    (stage,) = record["stages"]
    assert launched is None
    assert stage["processes_started"] is None and record["total"]["processes_started"] is None
    assert stage["wall_s"] > 0 and stage["stage"] == "only"
    if measures:
        assert stage["children_cpu_s"] >= 0
    else:
        assert stage["children_cpu_s"] is None


@counts_launches
def test_a_process_is_counted_once_when_it_has_started(tmp_path):
    command = [sys.executable, "-c", "pass"]
    context = multiprocessing.get_context("spawn")
    recorder = stages.Stages("fork_exec")
    subprocess.run(command, check=True)  # nosec B603
    recorder.lap("posix_spawn")  # the path subprocess takes when it need not close descriptors
    subprocess.run(command, check=True, close_fds=False)  # nosec B603
    recorder.lap("missing")
    with pytest.raises(OSError):
        subprocess.run([str(tmp_path / "no-such-program")], check=True)  # nosec B603
    recorder.lap("pool")
    with ProcessPoolExecutor(3, mp_context=context) as pool:
        assert list(pool.map(abs, range(-6, 0))) == [6, 5, 4, 3, 2, 1]
    recorder.lap("dies")  # a worker that started and died without a result still started
    with pytest.raises(BrokenProcessPool), ProcessPoolExecutor(1, mp_context=context) as pool:
        pool.submit(_exit, 0).result()
    recorder.close()
    started = {s["stage"]: s["processes_started"] for s in recorder.record()["stages"]}
    assert started == {"fork_exec": 1, "posix_spawn": 1, "missing": 0, "pool": 3, "dies": 1}
    # what native code starts cannot be seen from the process, so it is unknown, never zero
    assert all(s["native_processes_started"] is None for s in recorder.record()["stages"])


def test_the_available_cpus_follow_the_allocation_not_only_the_affinity(monkeypatch):
    pytest.importorskip("tensilelite.Common.Parallel", reason="requires TensileLite")
    monkeypatch.delenv("KUBE_CPU_REQUEST", raising=False)
    free = stages.cpus()
    assert 1 <= free["available"] <= free["affinity"] <= free["machine"]
    assert stages.Stages().record()["cpus"] == free
    monkeypatch.setenv("KUBE_CPU_REQUEST", "1")
    limited = stages.cpus()
    assert limited["available"] == 1 and limited["affinity"] == free["affinity"]
    assert stages.Stages().record()["cpus"] == limited  # an allocation of one CPU


def test_without_tensilelite_the_record_holds_the_cpus_it_can_read():
    # the machine's CPUs and the affinity are asked of the same interpreter that records
    script = (
        "import json, os, sys\n"
        "sys.modules['tensilelite.Common.Parallel'] = None\n"
        "from kintsugi.advisor.zeroshot import stages\n"
        "try:\n"
        "    affinity = len(os.sched_getaffinity(0))\n"
        "except (AttributeError, OSError):\n"
        "    affinity = None\n"
        "print(json.dumps([stages.Stages().record()['cpus'], os.cpu_count(), affinity]))\n"
    )
    done = subprocess.run(  # nosec B603: this interpreter, a fixed script
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    found, machine, affinity = json.loads(done.stdout.splitlines()[-1])
    assert found == {"machine": machine, "affinity": affinity, "available": None}
    assert machine is None or machine >= 1


def test_a_platform_without_an_affinity_mask_or_a_launcher_keeps_what_it_can_tell():
    # As on a platform that has neither, and no generator. There is no mask to count
    # (TensileLite's own count reads the mask wherever it is not Windows), and one launch path
    # is not there.
    script = (
        "import json, os, subprocess, sys\n"
        "os.__dict__.pop('sched_getaffinity', None)\n"
        "sys.modules['tensilelite.Common.Parallel'] = None\n"
        "sys.modules['multiprocessing.popen_forkserver'] = None\n"
        "from kintsugi.advisor.zeroshot import stages\n"
        "recorder = stages.Stages('two')\n"
        "for _ in range(2):\n"
        "    subprocess.run([sys.executable, '-c', 'pass'], check=True)\n"
        "recorder.close()\n"
        "can_count = getattr(sys, 'monitoring', None) is not None\n"  # asked of that interpreter
        "print(json.dumps([stages.cpus(), os.cpu_count(), recorder.record(), can_count]))\n"
    )
    done = subprocess.run(  # nosec B603: this interpreter, a fixed script
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    cpus, machine, record, can_count = json.loads(done.stdout.splitlines()[-1])
    assert cpus == record["cpus"] == {"machine": machine, "affinity": None, "available": None}
    # The launch paths that are there are still counted.
    assert record["stages"][0]["processes_started"] == (2 if can_count else None)


def test_without_the_resource_module_times_remain_and_the_rest_is_unknown():
    script = (
        "import json, sys\n"
        "sys.modules['resource'] = None\n"
        "from kintsugi.advisor.zeroshot import driver, stages, synth\n"
        "recorder = stages.Stages('only')\n"
        "sum(range(200000))\n"
        "recorder.close()\n"
        "print(json.dumps(recorder.record()))\n"
    )
    done = subprocess.run(  # nosec B603: this interpreter, a fixed script
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    record = json.loads(done.stdout.splitlines()[-1])
    (stage,) = record["stages"]
    assert stage["wall_s"] >= 0 and stage["cpu_s"] >= 0 and stage["thread_cpu_s"] >= 0
    assert stage["children_cpu_s"] is None
    assert stage["peak_rss_mb"] is None and stage["children_peak_rss_mb"] is None
    assert record["total"]["wall_s"] >= stage["wall_s"]


def test_a_producer_records_its_cost_once_for_every_later_run():
    calls = []

    @stages.producer
    def cached(kind, key, compute):
        return compute() if kind == "computed" else "stored"

    def compute():
        calls.append(1)
        time.sleep(0.05)
        return "rows"

    before = stages.Stages()
    assert cached("computed", "arch-a", compute) == "rows"
    assert cached("read", "arch-a", compute) == "stored"
    after = stages.Stages()
    found = stages.produced("arch-a", before)
    assert sorted(found) == ["computed", "read"] and calls == [1]
    assert found["computed"]["computed"] is True and found["computed"]["wall_s"] >= 0.05
    assert found["read"]["computed"] is False
    assert found["computed"]["in_run"] is True
    # a run that started later still learns what the result cost, and that it paid nothing
    later = stages.produced("arch-a", after)["computed"]
    assert later["in_run"] is False and later["wall_s"] == found["computed"]["wall_s"]
    assert stages.produced("arch-b", before) == {}
    with pytest.raises(ZeroDivisionError):
        cached("computed", "arch-c", lambda: 1 / 0)
    assert stages.produced("arch-c") == {}


def test_the_facts_of_a_stage_record_are_all_but_what_it_measures():
    def run(busy=0.0, derived=(3, 4), order=("seeds", "round"), round_=1):
        counter = {"derivations": 0}
        recorder = stages.Stages("setup")
        recorder.counting(lambda: dict(counter))
        recorder.lap(order[0], workers=2)
        _busy(busy)
        counter["derivations"] += derived[0]
        recorder.lap(order[1], round=round_)
        counter["derivations"] += derived[1]
        recorder.note(libraries=4)
        recorder.close()
        return dict(recorder.record(), to_verdict_s=recorder.elapsed(), freeze_check="verified")

    first, slower = run(), run(busy=0.02)
    assert first != slower and stage_facts(first) == stage_facts(slower)
    assert stage_facts(first) == {
        "schema": stages.SCHEMA,
        "clock": "monotonic",
        "freeze_check": "verified",
        "stages": [
            {"stage": "setup", "workers": 1, "native_processes_started": None, "derivations": 0},
            {"stage": "seeds", "workers": 2, "native_processes_started": None, "derivations": 3},
            {
                "stage": "round",
                "workers": 1,
                "round": 1,
                "libraries": 4,
                "native_processes_started": None,
                "derivations": 4,
            },
        ],
        "total": {"native_processes_started": None, "derivations": 7},
    }
    # a counter, a round, the order of the stages or a job fact that differs shows
    for changed in (
        run(derived=(4, 3)),
        run(round_=2),
        run(order=("round", "seeds")),
        dict(first, freeze_check="failed"),
    ):
        assert stage_facts(changed) != stage_facts(first)
    # between worker counts the stage's workers are left out, and nothing else
    assert "workers" not in stage_facts(first, without=("workers",))["stages"][1]
    assert stage_facts(first, without=("workers",))["stages"][1]["derivations"] == 3


def test_a_library_record_times_each_stage_of_synthesis(monkeypatch, tmp_path):
    record, _ = _synthesize(monkeypatch, tmp_path, final_loss=0.0)
    names = [stage["stage"] for stage in record["timing"]["stages"]]
    assert names == [
        "setup",
        "mode",
        "sizes",
        "seeds",
        "search",
        "round",
        "final_test",
        "write",
        "check",
        "publish",
    ]
    rounds = [stage for stage in record["timing"]["stages"] if stage["stage"] == "round"]
    assert [stage["round"] for stage in rounds] == [0]
    assert all("derivations" in stage and "scorer_calls" in stage for stage in rounds)
