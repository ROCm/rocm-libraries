# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Two zero-shot jobs are the same build exactly when their canonical views agree.

The jobs are real ones of ``parallel_harness``. Spawned processes run its stub synthesis, with
no generator, scorer or GPU. A changed job is a copy of one, edited and frozen again by
``freeze.freeze`` (``_edited``), so every job the tool reads has a freeze that verifies and
nothing in the tool is bypassed. ``_forged`` makes the freezes ``freeze.freeze`` would refuse.
No test depends on timing. A build proves how many libraries it ran at one time by holding
each of them until that many have started (``gated``).
"""

import contextlib
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import stat
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml
from kintsugi.advisor.zeroshot import budget, driver, freeze, identity, mx, synth

from . import helper_cases
from . import parallel_harness as harness
from . import zeroshot_fakes as fakes

LABELS = ("b", harness.REFUSE_ALL)  # 8 libraries; every "refused" one fails; none waits
JOB, FROZEN = identity.JOB, identity.FROZEN
FIRST, SECOND = "b/record_NN.json", "b/record_NT.json"
FAILED = f"{harness.REFUSE_ALL}/record_NN.json"
LOGIC = f"b/{harness.ARCH}_Stub_b_NT.yaml"  # the logic file of SECOND
HELPER_KEYS = ("helpers", "helpers_expected", "helpers_failed")
WHOLE = (identity.TAIL,)  # rules that rewrite a whole list
GATE_S = 60.0  # a library that waited this long in vain says so, and its build's test fails
SHIPPED = "/opt/shipped/Logic"  # a root a session denies wherever its job is
MX_CASE = "b TT e8 row"  # a made-up MX case of the last accepted library
FORM_ROWS = [{"type": "b", "form": "plain", "served": True}, {"type": "b", "form": "scaled"}]
_BUILT = {}


def helped_synthesize(*arguments, helpers=None, **options):
    """The harness's stub synthesis for a worker that was given a ``HelperPool``. Its helpers
    start, compute once under the library's guard and leave their audits."""
    if helpers is not None:
        helpers.install("echo", helper_cases.echo, 2)
        assert [value for value, _ in helpers.map("echo", [1, 2, 3])] == [2, 4, 6]
    return harness.synthesize(*arguments, **options)


def _gate(out_dir):
    """The directory ``gate-<width>`` the fixture made one level above the job's own (a job's
    neighbours are denied to its workers once they are guarded), and the width."""
    (directory,) = Path(out_dir).parent.parent.glob("gate-*")
    return directory, int(directory.name.rpartition("-")[2])


def _in_flight(directory, step):
    """Add ``step`` to the number of libraries in flight, under a lock, and keep the most
    there ever were. The gate's ``count`` file holds ``[in flight, most]``."""
    with open(directory / "count", "a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        file.seek(0)
        active, most = json.loads(file.read() or "[0, 0]")
        file.seek(0)
        file.truncate()
        file.write(json.dumps([active + step, max(most, active + step)]))


def gated(out_dir, label, layout):
    """Hold a library until as many libraries as its build was asked to run at once have
    started. Each is counted and writes its marker before it waits, and none goes on before
    that many markers are there, so at that moment that many libraries are in flight. A
    library that waits in vain leaves another marker; nothing is concluded from how long
    anything took."""
    directory, width = _gate(out_dir)
    _in_flight(directory, 1)
    (directory / f"started {label} {layout}").write_text("")
    deadline = time.monotonic() + GATE_S
    while len(list(directory.glob("started *"))) < width:
        if time.monotonic() > deadline:
            (directory / f"alone {label} {layout}").write_text("")
            return
        time.sleep(0.01)


def gated_worker(arch, label, layout, out_dir, deny, options):
    """The harness's worker behind the gate, in the process that runs it. The helper
    processes the stub really started for the library are written beside its marker."""
    stop = harness.HelperStubOracle.stop

    def counting_stop(oracle):
        started = len(oracle.pool._processes) if oracle.pool is not None else 0
        (_gate(out_dir)[0] / f"helpers {label} {layout}").write_text(str(started))
        return stop(oracle)

    harness.HelperStubOracle.stop = counting_stop
    gated(out_dir, label, layout)
    try:
        return harness.worker(arch, label, layout, out_dir, deny, options)
    finally:
        _in_flight(_gate(out_dir)[0], -1)


def helped_worker(arch, label, layout, out_dir, deny, options):
    """``driver._worker`` with ``helped_synthesize`` behind the gate, in the process that
    runs it."""
    gated(out_dir, label, layout)
    synth.synthesize = helped_synthesize
    try:
        return harness.REAL_WORKER(arch, label, layout, out_dir, deny, options)
    finally:
        _in_flight(_gate(out_dir)[0], -1)


@pytest.fixture
def built(tmp_path_factory, monkeypatch):
    """Returns the function ``built(workers, stub_helpers=0, pool=0)``, which gives the job of
    the one request, built once per combination and only read afterwards. ``stub_helpers``
    derive beside the stub synthesis; ``pool`` is the driver's helper count, whose helpers are
    in the library's audit.

    A build is given a CPU slot for every process it starts, before it starts. That is
    ``workers`` libraries, each with its ``pool`` and its ``stub_helpers`` helpers, so
    ``workers * (1 + pool + stub_helpers)`` slots, declared whatever the machine has. It also
    proves its width. Its libraries are held until ``workers`` of them are in flight
    (``gated``), and the most that ever were in flight is counted.
    Where the driver counts a library's helpers among the workers it is asked for
    (``driver.helper_slots``), it is asked for that many more, so that ``workers`` libraries
    run at once there too."""

    def job(workers, stub_helpers=0, pool=0, labels=LABELS):
        key = (workers, stub_helpers, pool, labels)
        if key not in _BUILT:
            harness.install(monkeypatch, labels)
            harness.steer(monkeypatch, stub_helpers)
            monkeypatch.setattr(driver, "_worker", helped_worker if pool else gated_worker)
            needed, detect = workers * (1 + pool + stub_helpers), budget.detect
            asked = workers * getattr(driver, "helper_slots", lambda helpers: 1)(pool)
            monkeypatch.setattr(
                budget,
                "detect",
                lambda *given, **named: {**detect(*given, **named), "cpus": needed},
            )
            capacity = budget.Budget(needed)
            assert capacity.cpus == needed  # declared before anything is started
            place = tmp_path_factory.mktemp("identity")
            gate = place / f"gate-{workers}"
            gate.mkdir()
            (place / "run").mkdir()
            result = driver.build_all(
                harness.ARCH,
                place / "run" / "job",
                workers=asked,
                helpers=pool,
                budget=capacity,
                progress=lambda message: None,
                attestation=lambda: {"status": "guarded", "violations": 0},
            )
            root = _BUILT[key] = Path(result["out_dir"])  # built once, whatever is found next
            assert freeze.verify(root)["status"] == "verified"
            outcomes = [row["outcome"] for row in result["libraries"]]
            refused = [label == harness.REFUSE_ALL for label in labels for _ in range(4)]
            assert outcomes == ["failed" if no else "built" for no in refused]
            # The build was as wide as asked, in its record and in fact. Every library passed
            # the gate, which opens only when ``workers`` libraries are in flight at once,
            # and never more than ``workers`` were.
            recorded = json.loads((root / JOB).read_text())
            assert recorded["workers"] == min(asked, len(outcomes)), recorded["cpu_budget"]
            assert recorded["cpu_budget"]["cpus"] == needed, recorded["cpu_budget"]
            assert len(list(gate.glob("started *"))) == len(outcomes)
            assert not list(gate.glob("alone *"))
            assert json.loads((gate / "count").read_text()) == [0, workers]
            # The stub's helpers ran, and each library's pool started as many processes as asked.
            started = [int(path.read_text()) for path in gate.glob("helpers *")]
            assert started == ([] if pool else [stub_helpers] * len(outcomes))
            for path in root.glob("*/record_*.json"):
                audit = json.loads(path.read_text())["file_read_audit"]
                assert audit.get("helpers_expected", 0) == len(audit.get("helpers", [])) == pool
        return _BUILT[key]

    return job


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rewrite(path, change):
    """Apply ``change`` to the JSON document in ``path``."""
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document, indent=1) + "\n")


def _edited(job, target, edit=None):
    """A copy of the frozen ``job`` at ``target`` as a build there would have left it, changed
    by ``edit(root, job record)`` and frozen again by ``freeze.freeze``.

    The copy's records name the copy, and the hashes a worker and the build state (a logic
    file's and each helper audit's in the library record, every written file's in the job
    record) follow the edit. The tool then reads a freeze that verifies, so no check of it is
    bypassed.
    """
    root = Path(target).resolve()
    shutil.copytree(job, root, symlinks=True)
    for path in [root, *root.rglob("*")]:
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
    for path in root.rglob("*.json"):
        path.write_text(path.read_text().replace(str(job), str(root)))
    for name in (freeze.MARK, freeze.RECORD, freeze.LIST):
        (root / name).unlink()
    record = json.loads((root / JOB).read_text())
    if edit is not None:
        edit(root, record)
    for path in sorted(root.glob("*/record_*.json")):
        library = json.loads(path.read_text())
        if library.get("logic_file"):
            library["loader_check"]["sha256"] = _sha(library["logic_file"])
        for row in library["file_read_audit"].get("helpers") or []:
            row["audit"]["sha256"] = _sha(row["audit"]["file"])
        path.write_text(json.dumps(library, indent=1) + "\n")
    record["written"] = {name: _sha(root / name) for name in record["written"]}
    data = (json.dumps(record, indent=1) + "\n").encode()
    (root / JOB).write_bytes(data)
    freeze.freeze(root, record, hashlib.sha256(data).hexdigest())
    assert freeze.verify(root)["status"] == "verified"
    return root


def _forged(job, target, forge):
    """A copy of the frozen ``job`` whose freeze record ``forge(root, freeze record)`` changed
    by hand, with the hashes that ``freeze.verify`` recomputes brought in step. It is a freeze
    that verifies although ``freeze.freeze`` would never have written it."""
    root = Path(target).resolve()
    shutil.copytree(job, root, symlinks=True)
    for path in [root, *root.rglob("*")]:
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
    document = json.loads((root / FROZEN).read_text())
    forge(root, document)
    document["job_record"]["sha256"] = _sha(root / JOB)
    document["records"] = {name: _sha(root / name) for name in document["records"]}
    (root / FROZEN).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    (root / freeze.MARK).write_text(_sha(root / FROZEN) + "\n")
    assert freeze.verify(root)["status"] == "verified"
    return root


def _logic(root, layout="NT"):
    """The logic file of the accepted type's library of ``layout``."""
    (path,) = root.glob(f"b/*_{layout}.yaml")
    return path


def _joined(function):
    """``[function()]`` from a thread that is joined, because a read that waits for the writer
    of a pipe never returns, and a test must end either way."""
    found = []
    thread = threading.Thread(target=lambda: found.append(function()), daemon=True)
    thread.start()
    thread.join(120)
    return found


def _checked(root):
    """The module's own freeze check of the job in ``root``, on a tree pinned for it."""
    tree = identity._Tree(root)
    try:
        return identity._verified(tree)
    finally:
        tree.close()


def _open_paths():
    """What each open descriptor of this process stands for."""
    found = set()
    for fd in os.listdir("/proc/self/fd"):
        try:
            found.add(os.readlink(f"/proc/self/fd/{fd}"))
        except OSError:  # the descriptor of this very listing
            pass
    return found


def _asking_raises(path):
    """Whether asking this Python if ``path`` is a file raises, as the freeze's search for
    logic files asks. It does where the path cannot be looked up, unless the interpreter
    passes over that."""
    try:
        Path(path).is_file()
    except OSError:
        return True
    return False


def _places(result):
    return [(item["file"], item.get("library"), item["path"]) for item in result["differences"]]


# --- the same build ----------------------------------------------------------------------------


def test_builds_with_other_worker_and_helper_counts_are_identical(built, tmp_path):
    reference = built(1)
    digest = identity.digest(identity.view(reference))
    for other in (built(3), built(3, stub_helpers=2), built(3, pool=2)):
        result = identity.compare(reference, other)
        assert result["differences"] == [] and result["difference_count"] == 0
        assert result["identical"] is True and result["digests"] == [digest, digest]
        assert result["verdicts"] == ["checks_failed", "checks_failed"]  # the all-refused type
        assert result["time_limited"] == [] and result["normalized"] == identity.normalized()
        assert result["guard_policy"] == {"equal": True, "differences": []}
        # No two builds give the same bytes.
        assert (reference / FIRST).read_bytes() != (other / FIRST).read_bytes()
        assert _logic(reference).read_bytes() != _logic(other).read_bytes()
    # The helper rows that were normalized were there, each checked against its sealed audit.
    helped = built(3, pool=2)
    assert (helped / "audit" / "b_NN.helper-2.json").is_file()
    seen = identity.view(helped)[FIRST]["file_read_audit"]
    assert not set(seen) & set(HELPER_KEYS) and seen["clean"] is True

    def reran(root, job):  # which helper a failing call went to before the library ran it itself
        failed = "helper 2 (pid 77) failed: RuntimeError: stub"
        _rewrite(
            root / FIRST, lambda record: record["file_read_audit"].update(helpers_failed=failed)
        )

    again = _edited(helped, tmp_path / "reran", reran)
    assert identity.compare(reference, again)["identical"] is True


def test_a_moved_copied_or_linked_job_is_the_same_build(built, tmp_path):
    job = built(3, pool=2)
    digest = identity.digest(identity.view(job))
    shutil.copytree(job, tmp_path / "copy", symlinks=True)
    (tmp_path / "link").symlink_to(job, target_is_directory=True)
    for other in (tmp_path / "copy", tmp_path / "link", _edited(job, tmp_path / "again")):
        assert identity.digest(identity.view(other)) == digest
        assert identity.compare(job, other)["identical"] is True


def test_a_copied_job_is_read_against_the_root_it_recorded(built, tmp_path):
    reference = built(1)

    def denying(name):
        """A session that denies a root inside the directory of the copy made below."""

        def edit(root, job):
            denied = [SHIPPED, str(tmp_path / "archive" / name / "private")]
            job["file_read_audit"]["session"] = dict(_session(root, 7, "x"), deny_roots=denied)

        return edit

    jobs = [_edited(reference, tmp_path / "runs" / name, denying(name)) for name in "AB"]
    copies = []
    for name, job in zip("AB", jobs):
        copies.append(tmp_path / "archive" / name)
        shutil.copytree(job, copies[-1], symlinks=True)
        # The copy is the build it is a copy of, with the guard policy that build recorded.
        assert identity.digest(identity.view(copies[-1])) == identity.digest(identity.view(job))
        assert identity.guard_policy(copies[-1]) == identity.guard_policy(job)
        denied = identity.guard_policy(job)[JOB]["file_read_audit.session.deny_roots"]
        assert denied == [SHIPPED, str(copies[-1] / "private")]
    for pair in (jobs, copies):
        # One build twice; what its two sessions denied is reported apart, as recorded.
        result = identity.compare(*pair)
        assert result["identical"] is True and result["differences"] == []
        assert result["guard_policy"]["equal"] is False
        (denied,) = [
            item for item in result["guard_policy"]["differences"] if "deny_roots" in item["path"]
        ]
        assert denied == {
            "file": JOB,
            "path": "file_read_audit.session.deny_roots",
            "a": [SHIPPED, str(tmp_path / "archive" / "A" / "private")],
            "b": [SHIPPED, str(tmp_path / "archive" / "B" / "private")],
        }


def test_a_view_keeps_counters_stages_and_provenance_and_orders_the_solution_uids(built):
    job = built(1)
    found = identity.view(job)
    raw, record = json.loads((job / FIRST).read_text()), found[FIRST]
    stages = record["timing"]["stages"]
    assert [stage["stage"] for stage in stages] == [s["stage"] for s in raw["timing"]["stages"]]
    counted = [stage.get("derivations") for stage in stages]
    assert counted == [stage.get("derivations") for stage in raw["timing"]["stages"]]
    total = record["timing"]["total"]["derivations"]
    assert total == raw["timing"]["total"]["derivations"] == raw["generator_derivations"] > 0
    assert all(stage["wall_s"] == identity.RUN for stage in stages)
    assert all(stage["native_processes_started"] is None for stage in stages)
    for name in (
        "starting_kernels_legal",
        "starting_kernels_refused",
        "search",
        "limits",
        "refusals_top",
    ):
        assert record[name] == raw[name]
    job_record = json.loads((job / JOB).read_text())
    provenance = json.loads(json.dumps(job_record["provenance"]))
    provenance["server"].pop("deny_roots", None)  # guard policy is compared apart
    assert found[JOB]["provenance"] == provenance
    assert found[JOB]["options"] == job_record["options"] and found[JOB]["out_dir"] == "<job>"
    budget = found[JOB]["cpu_budget"]
    assert budget["threads_per_worker"] == job_record["cpu_budget"]["threads_per_worker"]
    assert budget["cpus"] == budget["limits"] == identity.RUN
    # Each UID is its order of first appearance, library after library in planned order,
    # in the logic file's text, the record and the freeze alike.
    uids = [kernel["solution_uid"] for kernel in record["kernels"]]
    assert uids == [f"uid {index}" for index in range(4)]
    rows = [
        f"- {{SolutionUID: uid {index}, a: {kernel['searched_parameters']['a']}, "
        f"b: {kernel['searched_parameters']['b']}}}"
        for index, kernel in enumerate(raw["kernels"])
    ]
    logic = found[_logic(job, "NN").relative_to(job).as_posix()]
    assert logic == [f"ArchitectureName: {harness.ARCH}", "Solutions:", *rows, ""]
    assert found[FROZEN]["published"][0]["solution_uids"] == uids
    assert found[SECOND]["kernels"][0]["solution_uid"] == "uid 4"
    assert "kernels" not in found[FAILED] and found[FAILED]["outcome"] == "failed"
    # Nothing of the audits, and no hash of a file that holds UIDs or times.
    assert not [name for name in found if name.startswith("audit/")]
    assert found[JOB]["written"] == found[FROZEN]["records"] == identity.RUN
    assert found[JOB]["file_read_audit"]["worker_audits"] == 8
    assert json.loads(json.dumps(found)) == found


# --- another build -----------------------------------------------------------------------------


def _kernel_parameter(root, job):
    path = _logic(root)
    text = re.sub(r"a: (\d+)", lambda found: f"a: {int(found[1]) + 1}", path.read_text(), count=1)
    path.write_text(text)


def _row(root, job):
    job["libraries"][1]["unseen_worst_loss"] = 0.25


def _derivation_counter(root, job):
    def count(record):
        record["timing"]["total"]["derivations"] += 1

    _rewrite(root / SECOND, count)


def _scorer_calls(root, job):
    def count(record):
        record["timing"]["stages"][-1]["scorer_calls"] = 7

    _rewrite(root / SECOND, count)


def _genome(root, job):
    def change(record):
        record["kernels"][2]["searched_parameters"]["b"] += 1

    _rewrite(root / SECOND, change)


def _source_hash(root, job):
    job["provenance"]["sources"]["sha256"] = "0" * 64


def _thread_policy(root, job):
    job["cpu_budget"]["threads_per_worker"] += 1


def _rejection(root, job):
    def reject(record):
        record["build_check"] = {
            "status": "rejected",
            "tail": ["Reject 1 solutions", "1/1 [00:01<00:00, 2.1it/s]"],
        }

    _rewrite(root / SECOND, reject)


@pytest.mark.parametrize(
    "edit, places",
    [
        (_kernel_parameter, [(LOGIC, "b NT", "line 3")]),
        (_row, [(JOB, "b NT", "libraries[1].unseen_worst_loss")]),
        (_derivation_counter, [(SECOND, "b NT", "timing.total.derivations")]),
        (_scorer_calls, [(SECOND, "b NT", "timing.stages[-1].scorer_calls")]),
        (_genome, [(SECOND, "b NT", "kernels[2].searched_parameters.b")]),
        (
            _source_hash,
            [(FROZEN, None, "provenance.sources.sha256"), (JOB, None, "provenance.sources.sha256")],
        ),
        (_thread_policy, [(JOB, None, "cpu_budget.threads_per_worker")]),
        (_rejection, [(SECOND, "b NT", "build_check")]),
    ],
    ids=[
        "kernel parameter",
        "job row",
        "derivation counter",
        "scorer calls",
        "record field",
        "provenance",
        "thread policy",
        "build check",
    ],
)
def test_a_changed_job_is_different_and_the_difference_names_library_and_path(
    built, tmp_path, edit, places
):
    reference = built(1)
    changed = _edited(reference, tmp_path / "changed", edit)
    result = identity.compare(reference, changed)
    assert result["identical"] is False and result["digests"][0] != result["digests"][1]
    last = len(json.loads((reference / SECOND).read_text())["timing"]["stages"]) - 1
    wanted = [(name, library, path.replace("[-1]", f"[{last}]")) for name, library, path in places]
    assert _places(result) == wanted and result["difference_count"] == len(wanted)
    assert all(item.get("a", item) != item.get("b", item) for item in result["differences"])
    assert identity.compare(changed, reference)["digests"] == result["digests"][::-1]


def test_two_valid_verdicts_are_a_difference(built, tmp_path):
    def complete(root, job):
        job["verdict"] = {"status": "checks_passed", "reasons": []}

    reference = built(1)
    result = identity.compare(reference, _edited(reference, tmp_path / "complete", complete))
    assert result["identical"] is False and result["verdicts"] == ["checks_failed", "checks_passed"]
    places = _places(result)
    assert (JOB, None, "verdict.status") in places and (FROZEN, None, "verdict.status") in places
    # A build of the accepted type alone has the driver's own verdict "checks_passed". Against the
    # build with a refused type it is another build, and its verdict is the one reported.
    accepted = built(1, labels=("b",))
    verdict = json.loads((accepted / JOB).read_text())["verdict"]
    assert verdict["status"] == "checks_passed", verdict["reasons"]
    result = identity.compare(reference, accepted)
    assert result["identical"] is False and result["verdicts"] == ["checks_failed", "checks_passed"]
    assert identity.compare(accepted, built(3, labels=("b",)))["identical"] is True


def test_a_log_line_is_compared_without_its_time_whatever_its_sign(built, tmp_path):
    def logged(*lines):
        def edit(root, job):
            _rewrite(root / SECOND, lambda record: record.update(log=list(lines)))

        return edit

    # The time is the difference of two readings of the wall clock, negative if it was set back.
    stamps = ("    12.5s", "     0.0s", "    -0.2s", "    -0.0s", "  -123.4s")
    jobs = [
        _edited(built(1), tmp_path / f"log {index}", logged(f"{stamp} b NT: seeding", "b NT: done"))
        for index, stamp in enumerate(stamps)
    ]
    for job in jobs:
        assert identity.view(job)[SECOND]["log"] == ["b NT: seeding", "b NT: done"]
        assert identity.compare(jobs[0], job)["identical"] is True
    other = _edited(
        built(1), tmp_path / "another log", logged("    -0.2s b NT: seeded", "b NT: done")
    )
    assert _places(identity.compare(jobs[0], other)) == [(SECOND, "b NT", "log[0]")]


def test_a_logic_file_is_compared_as_text(built, tmp_path):
    reference = built(1)
    held = int(re.search(r"a: (\d+)", _logic(reference).read_text())[1])

    def respelled(root, job):  # the same number to PyYAML, another one to a decimal reader
        path = _logic(root)
        path.write_text(re.sub(r"a: (\d+)", f"a: 0{held:o}", path.read_text(), count=1))

    changed = _edited(reference, tmp_path / "respelled", respelled)
    assert yaml.safe_load(_logic(changed).read_text())["Solutions"][0]["a"] == held
    result = identity.compare(reference, changed)
    assert _places(result) == [(LOGIC, "b NT", "line 3")]
    (item,) = result["differences"]
    assert item["b"] == item["a"].replace(f"a: {held},", f"a: 0{held:o},") != item["a"]

    def commented(root, job):
        path = _logic(root)
        path.write_text(path.read_text() + "# a note\n")

    result = identity.compare(reference, _edited(reference, tmp_path / "commented", commented))
    assert _places(result) == [(LOGIC, "b NT", "line 7"), (LOGIC, "b NT", "line 8")]
    first, second = result["differences"]
    assert (first["a"], first["b"]) == ("", "# a note")
    assert second["b"] == "" and "a" not in second  # a line that one file does not have


def test_solution_uids_are_found_in_block_style_and_without_quotes(built, tmp_path):
    def block(prefix):
        """Each logic file as TensileLite's writer lays one out, with a block mapping per
        solution and unquoted UIDs, here in the ``0u`` form and after another key."""

        def edit(root, job):
            number = 0
            for path in sorted(root.glob("b/*.yaml")):
                document = yaml.safe_load(path.read_text())
                record = next(path.parent.glob(f"record_{path.stem[-2:]}.json"))
                text = record.read_text()
                for index, solution in enumerate(document["Solutions"]):
                    number += 1
                    text = text.replace(solution["SolutionUID"], f"{prefix}K{number}")
                    document["Solutions"][index] = {
                        "SolutionIndex": index,
                        "SolutionUID": f"{prefix}K{number}",
                        "a": solution["a"],
                        "b": solution["b"],
                    }
                record.write_text(text)
                dumped = yaml.safe_dump(document, default_flow_style=False, sort_keys=False)
                assert f"  SolutionUID: {prefix}K{number}\n" in dumped
                path.write_text("# a comment before the document\n" + dumped)

        return edit

    one = _edited(built(1), tmp_path / "one", block("0u"))
    other = _edited(built(1), tmp_path / "other", block("0U"))
    assert identity.compare(one, other)["identical"] is True
    lines = identity.view(one)[LOGIC]
    assert lines[:5] == [
        "# a comment before the document",
        f"ArchitectureName: {harness.ARCH}",
        "Solutions:",
        "- SolutionIndex: 0",
        "  SolutionUID: uid 4",
    ]
    assert [line for line in lines if "UID" in line] == [
        f"  SolutionUID: uid {number}" for number in range(4, 8)
    ]
    assert identity.compare(built(1), one)["identical"] is False  # another layout is another text


def test_swapped_solution_uids_differ_and_consistently_renamed_ones_do_not(built, tmp_path):
    reference = built(1)

    def swap(root, job):
        path = _logic(root, "NN")
        first, second = freeze._solution_uids(path)[:2]
        text = path.read_text().replace(first, "\0").replace(second, first).replace("\0", second)
        path.write_text(text)

    swapped = _edited(reference, tmp_path / "swapped", swap)
    result = identity.compare(reference, swapped)
    # The file's rows read the same; the record's kernels name other rows of it.
    assert result["identical"] is False and sorted(_places(result)) == [
        (FIRST, "b NN", "kernels[0].solution_uid"),
        (FIRST, "b NN", "kernels[1].solution_uid"),
        (FROZEN, "b NN", "published[0].solution_uids[0]"),
        (FROZEN, "b NN", "published[0].solution_uids[1]"),
    ]
    limited = identity.compare(reference, swapped, limit=1)
    assert limited["difference_count"] == 4 and len(limited["differences"]) == 1
    assert identity.compare(reference, swapped, limit=0)["differences"] == []

    def renamed(spell):
        def rename(root, job):
            files = sorted(root.glob("b/*.yaml"))
            uids = [uid for path in files for uid in freeze._solution_uids(path)]
            assert len(set(uids)) == 16
            for path in [*files, *root.glob("b/record_*.json")]:
                text = path.read_text()
                for index, uid in enumerate(uids):
                    text = text.replace(uid, spell(len(uids) - index))
                path.write_text(text)

        return rename

    plain = _edited(reference, tmp_path / "plain", renamed(lambda number: f"renamed-{number:03d}"))
    assert freeze._solution_uids(_logic(plain, "NN"))[0] == "renamed-016"
    result = identity.compare(reference, plain)
    assert result["identical"] is True and result["differences"] == []
    # TensileLite reads "0u..." and "0U..." as one UID, so one spelling or the other is one build,
    lower = _edited(reference, tmp_path / "lower", renamed(lambda number: f"0uK{number}"))
    upper = _edited(reference, tmp_path / "upper", renamed(lambda number: f"0UK{number}"))
    assert identity.uid_key("0uK16") == identity.uid_key("0UK16") != identity.uid_key("0uK15")
    assert identity.compare(lower, upper)["identical"] is True
    assert identity.compare(reference, upper)["identical"] is True

    # and both spellings in one library are one UID twice, which no library may hold.
    def twice(root, job):
        renamed(lambda number: f"0uK{number}")(root, job)
        for path in (_logic(root, "NN"), root / FIRST):
            path.write_text(path.read_text().replace("0uK15", "0UK16"))

    with pytest.raises(ValueError, match="its solutions are not the kernels of b/record_NN.json"):
        identity.view(_edited(reference, tmp_path / "twice", twice))


def test_a_time_limited_minimum_cover_is_compared_and_reported(built, tmp_path):
    reference = built(1)

    def limited(gap, status="time limit (Time limit reached)"):
        def edit(root, job):
            cover = {
                "floor": 0.95,
                "sizes": 800,
                "integer_kernels": 9,
                "integer_status": status,
                "integer_bound": 9.0 - gap,
                "integer_gap": gap,
            }
            _rewrite(root / SECOND, lambda record: record.update(minimum_cover=cover))
            optimal = dict(cover, integer_status="optimal", integer_bound=9.0, integer_gap=0.0)
            _rewrite(root / FIRST, lambda record: record.update(minimum_cover=optimal))

        return edit

    report = {
        "library": "b NT",
        "file": SECOND,
        "integer_status": "time limit (Time limit reached)",
    }
    one = _edited(reference, tmp_path / "one", limited(1.0))
    same = _edited(reference, tmp_path / "same", limited(1.0))
    other = _edited(reference, tmp_path / "other", limited(2.5))
    assert identity.time_limited(identity.view(one)) == [report]
    result = identity.compare(one, same)
    assert result["identical"] is True
    assert result["time_limited"] == [dict(report, job="a"), dict(report, job="b")]
    result = identity.compare(reference, other)
    assert result["time_limited"] == [dict(report, job="b")]
    result = identity.compare(one, other)  # the solver's statistics are not masked
    assert result["identical"] is False and _places(result) == [
        (SECOND, "b NT", "minimum_cover.integer_bound"),
        (SECOND, "b NT", "minimum_cover.integer_gap"),
    ]
    assert len(result["time_limited"]) == 2
    # A solve that reached the limit without any solution says so in other words.
    unsolved = "no solution (Time limit reached)"
    none = _edited(reference, tmp_path / "none", limited(1.0, unsolved))
    assert identity.time_limited(identity.view(none)) == [dict(report, integer_status=unsolved)]


# --- MX libraries and form rows ----------------------------------------------------------------


def _with_mx_and_forms(root, job, rows=FORM_ROWS):
    """Give a job what the stub harness does not build. Its last accepted library becomes an MX
    library as the driver records one, with a row of ``mx_libraries``, the case in its record,
    and the case's tag in the names of its record and audits. Its gate gets form rows as
    ``build_all`` writes them, in the file, with the file's name and sha256 in the gate."""
    tag = mx.tag("TT", MX_CASE)
    (row,) = [row for row in job["libraries"] if (row["type"], row["layout"]) == ("b", "TT")]
    job["libraries"].remove(row)
    job["mx_libraries"] = [dict(row, mx=MX_CASE)]
    for path in sorted((root / "audit").glob("b_TT.*")):  # the worker's and its helpers'
        renamed = path.with_name(path.name.replace("b_TT.", f"b_{tag}.", 1))
        path.rename(renamed)
        job["written"][f"audit/{renamed.name}"] = job["written"].pop(f"audit/{path.name}")
    record = root / "b" / f"record_{tag}.json"
    (root / "b" / "record_TT.json").rename(record)
    job["written"][f"b/{record.name}"] = job["written"].pop("b/record_TT.json")
    record.write_text(record.read_text().replace("/audit/b_TT.", f"/audit/b_{tag}."))
    _rewrite(record, lambda library: library.update(mx={"case": MX_CASE}, mx_library=True))
    text = json.dumps(rows, indent=1) + "\n"
    (root / identity.FORMS).write_text(text)
    gate = job["coverage"].setdefault("variants", {})
    gate.update(rows_file=identity.FORMS, rows_sha256=hashlib.sha256(text.encode()).hexdigest())


def test_an_mx_library_and_the_form_rows_of_the_gate_are_compared(built, tmp_path):
    reference = built(1)
    one = _edited(reference, tmp_path / "one", _with_mx_and_forms)
    same = _edited(reference, tmp_path / "same", _with_mx_and_forms)
    assert identity.compare(one, same)["identical"] is True
    assert identity.compare(reference, one)["identical"] is False
    found = identity.view(one)
    tag = mx.tag("TT", MX_CASE)
    assert f"b/record_{tag}.json" in found and "b/record_TT.json" not in found
    # The MX library is the last of the planned order, after the base libraries of every type.
    (entry,) = found[FROZEN]["mx_published"]
    assert entry["mx"] == MX_CASE and entry["solution_uids"] == [f"uid {n}" for n in range(12, 16)]
    assert entry["sha256"] == entry["record_sha256"] == entry["audit_sha256"] == identity.RUN
    (row,) = found[JOB]["mx_libraries"]
    assert row["mx"] == MX_CASE and row["elapsed_s"] == identity.RUN and row["kernels"] == 4
    assert len(found[FROZEN]["published"]) == 3 and found[identity.FORMS] == FORM_ROWS

    def other_kernel(root, job):
        _with_mx_and_forms(root, job)
        path = _logic(root, "TT")
        path.write_text(
            re.sub(r"b: (\d+)", lambda held: f"b: {int(held[1]) + 1}", path.read_text(), count=1)
        )

    result = identity.compare(one, _edited(reference, tmp_path / "kernel", other_kernel))
    assert _places(result) == [(f"b/{harness.ARCH}_Stub_b_TT.yaml", MX_CASE, "line 3")]

    def other_case(root, job):
        _with_mx_and_forms(root, job)
        job["mx_libraries"][0]["selection_check_passed"] = False

    result = identity.compare(one, _edited(reference, tmp_path / "case", other_case))
    assert _places(result) == [(JOB, MX_CASE, "mx_libraries[0].selection_check_passed")]

    def other_form(root, job):
        _with_mx_and_forms(root, job, [FORM_ROWS[0], dict(FORM_ROWS[1], served=False)])

    result = identity.compare(one, _edited(reference, tmp_path / "form", other_form))
    assert _places(result) == [
        (identity.FORMS, None, "[1].served"),
        (JOB, None, "coverage.variants.rows_sha256"),
    ]

    def other_gate(root, document):  # form rows that are not the ones the gate recorded
        _rewrite(root / JOB, lambda job: job["coverage"]["variants"].update(rows_sha256="0" * 64))

    forged = _forged(one, tmp_path / "gate", other_gate)
    with pytest.raises(
        ValueError, match="coverage-forms.json is not the form rows the gate recorded"
    ):
        identity.view(forged)


# --- what a run leaves beside the result -------------------------------------------------------


def _session(root, pid, beside):
    return {
        "status": "guarded",
        "violations": 0,
        "pid": pid,
        "tracer": {"status": "ok", "traced": True, "pid": pid - 1, "comm": "strace"},
        "audit_file": str(root / "library-free-audit.json"),
        "deny_roots": sorted([SHIPPED, str(root.parent / beside)]),
        # A table that sorts after the job's path in "one" and before it in "two".
        "allowed_roots": sorted([str(root), str(root.parent.parent / "p" / "table.json")]),
    }


def _scattered(root, job):
    """What a multi-host build, its session and an evaluation leave in and beside a job."""
    job["shards"] = {
        "hosts": [{"token": "host-1", "cpus": 64}],
        "tasks": [{"task": 0, "attempts": [{"host": "host-1", "outcome": "accepted"}]}],
    }
    # What the freeze of a job with a ``shards`` section leaves out, where the freeze says so.
    ignored = getattr(freeze, "unfrozen", lambda sharded: freeze.UNFROZEN)(True)
    for name in {*ignored, "shards"}:
        (root / name / "work").mkdir(parents=True)
        (root / name / "report.json").write_text('{"host": "host-1"}\n')
        if name in ignored:  # what the freeze leaves out may hold copies of a library
            shutil.copy(_logic(root), root / name / "work")
            shutil.copy(root / FIRST, root / name / "work")
    job["file_read_audit"]["session"] = _session(root, 4242, "an-earlier-job")
    job["provenance"]["cwd"] = str(root.parent / "started-here")
    # A server lists what it produced for the architecture so far, also for earlier requests.
    earlier = {"wall_s": 9.5, "computed": True, "in_run": False}
    job["timing"]["discovery"] = {"matrix": dict(earlier, in_run=True), "variants": earlier}


def test_hosts_sessions_and_neighbours_of_a_job_are_not_compared(built, tmp_path):
    reference = built(1)

    def plain(root, job):
        job["file_read_audit"]["session"] = _session(root, 77, "another-job")
        job["provenance"]["cwd"] = "/"

    one = _edited(reference, tmp_path / "one" / "job", _scattered)
    two = _edited(reference, tmp_path / "two" / "job", plain)
    result = identity.compare(one, two)
    assert result["identical"] is True
    # Of a session a view holds its status, the process ids masked, and no guard policy.
    assert identity.view(one)[JOB]["file_read_audit"]["session"] == {
        "status": "guarded",
        "violations": 0,
        "pid": identity.RUN,
        "tracer": {"status": "ok", "traced": True, "pid": identity.RUN, "comm": "strace"},
    }
    assert "shards" not in identity.view(one)[JOB]
    # Each session allowed its own job, kept its audit in it and denied what stood beside it.
    # The two policies differ, and the report shows the entries as they are recorded.
    policy = result["guard_policy"]
    assert policy["equal"] is False
    assert [(item["file"], item["path"].rsplit(".", 1)[1]) for item in policy["differences"]] == [
        (JOB, "allowed_roots"),
        (JOB, "audit_file"),
        (JOB, "deny_roots"),
    ]
    allowed, audit, denied = policy["differences"]
    table = str(tmp_path / "p" / "table.json")
    assert (allowed["a"], allowed["b"]) == (sorted([str(one), table]), sorted([str(two), table]))
    assert audit["a"] == str(one / "library-free-audit.json")
    assert denied["a"] == sorted([SHIPPED, str(tmp_path / "one" / "an-earlier-job")])
    assert denied["b"] == sorted([SHIPPED, str(tmp_path / "two" / "another-job")])

    def undenied(root, job):
        plain(root, job)
        job["file_read_audit"]["session"]["deny_roots"].remove(SHIPPED)

    three = _edited(reference, tmp_path / "three" / "job", undenied)
    result = identity.compare(one, three)
    assert result["identical"] is True  # a guard policy is no part of a build
    (denied,) = [
        item for item in result["guard_policy"]["differences"] if "deny_roots" in item["path"]
    ]
    assert SHIPPED in denied["a"] and SHIPPED not in denied["b"]
    # A job read through a link is the job, with the policy it recorded.
    (tmp_path / "links").mkdir()
    (tmp_path / "links" / "job").symlink_to(three, target_is_directory=True)
    assert identity.view(tmp_path / "links" / "job") == identity.view(three)
    assert identity.guard_policy(tmp_path / "links" / "job") == identity.guard_policy(three)


def test_the_guard_policy_of_a_session_is_reported_apart_as_it_is_recorded(built, tmp_path, capsys):
    reference = built(1)
    work = tmp_path / "w"

    def served(denied, count=None):
        """The session of a server with the work directory ``work``. It keeps its audit
        there, may read it and denies ``denied``."""

        def edit(root, job):
            job["file_read_audit"]["session"] = {
                "status": "guarded",
                "violations": 0,
                "pid": 5,
                "audit_file": str(work / "library-free-audit.json"),
                "deny_roots": list(denied),
                "allowed_roots": [str(work)],
            }
            job["provenance"]["server"]["deny_roots"] = len(denied) if count is None else count

        return edit

    # One session denies a directory inside its first output. Both of its outputs
    # record that one policy, wherever they stand in the work directory.
    private = str(work / "n" / "A" / "private")
    first = _edited(reference, work / "n" / "A", served([SHIPPED, private]))
    second = _edited(reference, work / "m" / "B", served([SHIPPED, private]))
    result = identity.compare(first, second)
    assert result["identical"] is True and result["digests"][0] == result["digests"][1]
    assert result["guard_policy"] == {"equal": True, "differences": []}
    recorded = identity.guard_policy(second)
    assert recorded[JOB]["file_read_audit.session.deny_roots"] == [SHIPPED, private]
    assert recorded[JOB]["file_read_audit.session.allowed_roots"] == [str(work)]
    assert recorded[FROZEN] == {"provenance.server.deny_roots": 2}
    digest = result["digests"][0]

    # Two sessions, each denying a directory inside its own output, are two policies.
    inside = [str(work / "p" / name / "private") for name in "AB"]
    jobs = [
        _edited(reference, work / "p" / name, served([SHIPPED, root]))
        for name, root in zip("AB", inside)
    ]
    result = identity.compare(*jobs)
    assert result["identical"] is True and result["digests"] == [digest, digest]
    assert result["guard_policy"] == {
        "equal": False,
        "differences": [
            {
                "file": JOB,
                "path": "file_read_audit.session.deny_roots",
                "a": [SHIPPED, inside[0]],
                "b": [SHIPPED, inside[1]],
            }
        ],
    }

    # A session started with one more denied root, and one without it. The entry is shown,
    # the count with it, and the build is the same build with the same digest.
    explicit = str(work / "private")
    with_it = _edited(reference, work / "q" / "A", served([SHIPPED, explicit]))
    without = _edited(reference, work / "q" / "B", served([SHIPPED]))
    result = identity.compare(with_it, without)
    assert result["identical"] is True and result["digests"] == [digest, digest]
    assert result["guard_policy"] == {
        "equal": False,
        "differences": [
            {"file": FROZEN, "path": "provenance.server.deny_roots", "a": 2, "b": 1},
            {
                "file": JOB,
                "path": "file_read_audit.session.deny_roots",
                "a": [SHIPPED, explicit],
                "b": [SHIPPED],
            },
            {"file": JOB, "path": "provenance.server.deny_roots", "a": 2, "b": 1},
        ],
    }
    assert identity.main([str(with_it), str(without)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"identical: {digest}",
        "guard policy: differs",
        f"  {FROZEN}: provenance.server.deny_roots: 2 | 1",
        f"  {JOB}: file_read_audit.session.deny_roots: {[SHIPPED, explicit]!r} | {[SHIPPED]!r}",
        f"  {JOB}: provenance.server.deny_roots: 2 | 1",
    ]
    assert identity.main([str(with_it), str(without), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["guard_policy"] == result["guard_policy"]
    # Lists that share entries and differ in repeats or order are shown whole, as recorded.
    # A root named twice (once among the roots given, once in the environment) is no loss.
    repeated = _edited(reference, work / "r" / "A", served([SHIPPED, SHIPPED, explicit], count=1))
    once = _edited(reference, work / "r" / "B", served([SHIPPED], count=1))
    turned = _edited(reference, work / "r" / "C", served([explicit, SHIPPED, SHIPPED], count=1))
    for other, theirs in ((once, [SHIPPED]), (turned, [explicit, SHIPPED, SHIPPED])):
        result = identity.compare(repeated, other)
        assert result["identical"] is True and result["digests"] == [digest, digest]
        assert result["guard_policy"] == {
            "equal": False,
            "differences": [
                {
                    "file": JOB,
                    "path": "file_read_audit.session.deny_roots",
                    "a": [SHIPPED, SHIPPED, explicit],
                    "b": theirs,
                }
            ],
        }
    # A job without a session has no policy to show on its side.
    apart = identity.compare(reference, with_it)["guard_policy"]["differences"]
    assert {"file": JOB, "path": "file_read_audit.session.allowed_roots", "b": [str(work)]} in apart


def test_only_generated_paths_and_diagnostics_are_rewritten(built, tmp_path):
    asked = "ask helper 2 (pid 5) about .staging-abcdefgh"
    scorer = f"{tmp_path}/one/../origami-score"  # outside both jobs, spelled through the first

    def noted(root, job):
        """A job with its own path in a note, in the request and in an external path spelled
        through its directory, and with an error and a log line that name its files."""
        notes = [f"{root}/b/x.yaml", f"{root},score", f"wrote {root}/b/x.yaml"]
        error = (
            f"HelperError: helper 2 (pid 4321) failed: {root}/b/.staging-k3_9zq0a/x.yaml "
            f"is not /elsewhere/b/.staging-k3_9zq0a/x.yaml nor .staging-longer_name/x.yaml, "
            f"not {root}-2/x.yaml nor /mnt{root}/x.yaml nor {root}.old nor {root}+data/x.yaml "
            f"nor {root}/../x.yaml nor {root}/b/../../x.yaml nor {root}//x.yaml in {root}/b/"
        )
        log = [f"   12.5s b NT: wrote {root}/b/x.yaml"]
        _rewrite(root / SECOND, lambda record: record.update(notes=notes, error=error, log=log))
        job["effective_request"] = {"description": asked, "output": f"{root}/b/x.yaml"}
        job["provenance"]["scorer"]["executable"] = scorer

    one = _edited(built(1), tmp_path / "one", noted)
    other = _edited(built(1), tmp_path / "elsewhere" / "deeper", noted)
    found = identity.view(one)
    seen = found[SECOND]
    # A note, a request and an executable's path stay as they are recorded, also where they
    # are, or begin like, a path of the job.
    assert seen["notes"] == [f"{one}/b/x.yaml", f"{one},score", f"wrote {one}/b/x.yaml"]
    assert found[JOB]["effective_request"] == {"description": asked, "output": f"{one}/b/x.yaml"}
    assert found[JOB]["provenance"]["scorer"]["executable"] == scorer
    assert found[FROZEN]["provenance"]["scorer"]["executable"] == scorer
    # The paths a build writes of its own files are read from the job,
    assert seen["logic_file"] == f"<job>/{LOGIC}" and found[JOB]["out_dir"] == "<job>"
    assert seen["file_read_audit"]["file"] == "<job>/audit/b_NT.json"
    # and an error and a log line lose the job's path wherever it stands between path
    # boundaries and leads into the job; an error also the random name of a staging directory
    # of the job and a helper's identity.
    assert seen["error"] == (
        "HelperError: a helper failed: <job>/b/.staging-*/x.yaml "
        "is not /elsewhere/b/.staging-k3_9zq0a/x.yaml nor .staging-longer_name/x.yaml, "
        f"not {one}-2/x.yaml nor /mnt{one}/x.yaml nor {one}.old nor {one}+data/x.yaml "
        f"nor {one}/../x.yaml nor {one}/b/../../x.yaml nor {one}//x.yaml in <job>/b/"
    )
    assert seen["log"] == ["b NT: wrote <job>/b/x.yaml"]
    result = identity.compare(one, other)  # what is not rewritten differs between two places
    assert _places(result) == [
        (SECOND, "b NT", "error"),
        (SECOND, "b NT", "notes[0]"),
        (SECOND, "b NT", "notes[1]"),
        (SECOND, "b NT", "notes[2]"),
        (JOB, None, "effective_request.output"),
    ]

    def placeholder(root, job):
        _rewrite(root / SECOND, lambda record: record.update(error="see <job>/b/x.yaml"))

    with pytest.raises(ValueError, match=f"{SECOND}: a text holds the placeholder '<job>'"):
        identity.view(_edited(built(1), tmp_path / "placeholder", placeholder))


def _kept(stdout, stderr=""):
    """The lines ``oracle.logic_check`` keeps of a build check's output. They are the last six
    of its two streams joined and read in text mode (a carriage return ends a line)."""
    text = "".join(each.replace("\r\n", "\n").replace("\r", "\n") for each in (stdout, stderr))
    return text.strip().splitlines()[-6:]


def test_of_the_output_of_a_build_check_only_its_counts_are_compared(built, tmp_path):
    summary = "Total  4 solutions\nKeep   3 solutions\nReject 1 solutions\n"
    cleared = "\r" + " " * 50 + "\r"  # the checker clears its own progress line first
    done = "\r100%|##########| 1/1 [{}]"
    drawn = "\r  0%|          | 0/1 [00:00<?, ?it/s]" + done.format("00:00<00:00, 32.76it/s")
    # Without tqdm, TensileLite draws its own bar on the standard output, before the summary.
    fallback = "\r[#####     ]  50%\r[##########] 100% (0.3 secs elapsed)\n\b*\n"
    # A bar without columns is its statistics alone; a warning is one more line of output.
    bare = "\r  0% 0/1 [00:00<?, ?it/s]\r100% 1/1 [00:{}<00:00,  {}it/s]\n"
    warning = "Warning: a tool to query the device was not found\n"
    streams = {
        "bar": (cleared + summary, drawn + "\n"),
        "redrawn": (cleared + summary, drawn + done.format("00:01<00:00,  3.08it/s") + "\n"),
        "no bar": (cleared + summary, ""),
        "fallback first": (fallback + cleared + summary, ""),
        "fallback alone": (fallback + summary, ""),
        "slow": ("\rValidating library logic... 5s elapsed    " + cleared + summary, ""),
        "blank": (cleared + summary + "\n", "\n" + drawn + "\n"),
        "bare bar": (cleared + summary, bare.format("00", "3.08")),
        "bare bar, slower": (cleared + summary, bare.format("01", "0.98")),
        "warning": (warning + cleared + summary, ""),
        "warning displaced": (warning + cleared + summary, drawn + "\n"),
    }
    tails = {name: _kept(*pair) for name, pair in streams.items()}
    # The six lines kept differ. A bar drawn again pushes the total out of them, progress on
    # the other stream pushes a warning out, and a bar without columns shows another rate.
    assert tails["redrawn"][0] == "Keep   3 solutions" and len(tails["no bar"]) == 3
    assert tails["blank"][0] == "Reject 1 solutions" and tails["fallback first"][0] == "\b*"
    assert tails["fallback alone"][1] == "[##########] 100% (0.3 secs elapsed)"
    assert tails["bare bar"][-1] == "100% 1/1 [00:00<00:00,  3.08it/s]"
    assert tails["bare bar, slower"][-1] == "100% 1/1 [00:01<00:00,  0.98it/s]"
    assert tails["warning"][0] == warning.strip() and len(tails["warning"]) == 6
    assert warning.strip() not in tails["warning displaced"]

    def checked(tail, **fields):
        def edit(root, job):
            check = {"status": "rejected", "exit": 1, "keep": 3, "reject": 1, "tail": tail}
            check.update(chip_id_failures=0, command="python -m tensilelite logic FILE")
            _rewrite(root / SECOND, lambda record: record.update(build_check={**check, **fields}))

        return edit

    jobs = {}
    for name, tail in tails.items():
        jobs[name] = _edited(built(1), tmp_path / name, checked(tail))
        seen = identity.view(jobs[name])[SECOND]["build_check"]
        assert seen["tail"] == {"Total": 4, "Keep": 3, "Reject": 1}
        assert identity.compare(jobs["bar"], jobs[name])["identical"] is True
    # A line that is no count is not compared, whatever it says.
    said = _kept(cleared + summary + "Chip-ID failures  1 files\n", "Error: one file failed\n")
    assert said[3:] == ["Chip-ID failures  1 files", "Error: one file failed"]
    told = _edited(built(1), tmp_path / "told", checked(said))
    assert identity.compare(jobs["bar"], told)["identical"] is True
    # Another count is a difference, in the count the check recorded and in the kept lines.
    other = _kept(cleared + summary.replace("3", "2").replace("1 s", "2 s"), drawn + "\n")
    assert other[1:3] == ["Keep   2 solutions", "Reject 2 solutions"]
    fewer = _edited(built(1), tmp_path / "fewer", checked(other, keep=2, reject=2))
    paths = [item["path"] for item in identity.compare(jobs["bar"], fewer)["differences"]]
    assert paths == [
        "build_check.keep",
        "build_check.reject",
        "build_check.tail.Keep",
        "build_check.tail.Reject",
    ]
    # A check that ended without a summary has no counts.
    died = ["Traceback (most recent call last):", "RuntimeError: no checker"]
    ended = _edited(built(1), tmp_path / "died", checked(died, keep=None, reject=None))
    seen = identity.view(ended)[SECOND]["build_check"]
    assert seen["tail"] == {"Total": None, "Keep": None, "Reject": None}
    # A count on a kept line is compared by itself, whatever the check recorded; and where
    # the kept lines do not hold the line, the recorded count that stands in for it is.
    line = [text.replace("Keep   3", "Keep   9") for text in tails["bar"]]
    result = identity.compare(jobs["bar"], _edited(built(1), tmp_path / "line", checked(line)))
    assert [item["path"] for item in result["differences"]] == ["build_check.tail.Keep"]
    stood_in = _edited(built(1), tmp_path / "stood in", checked(tails["blank"], keep=9))
    result = identity.compare(jobs["blank"], stood_in)
    assert [item["path"] for item in result["differences"]] == [
        "build_check.keep",
        "build_check.tail.Keep",
        "build_check.tail.Total",
    ]
    # Every other field of a check is compared by itself.
    for field, value in (
        ("exit", 0),
        ("keep", 4),
        ("reject", 0),
        ("chip_id_failures", 2),
        ("status", "accepted"),
        ("command", "another command"),
    ):
        edit = checked(tails["bar"], **{field: value})
        changed = _edited(built(1), tmp_path / f"field {field}", edit)
        result = identity.compare(jobs["bar"], changed)
        assert (SECOND, "b NT", f"build_check.{field}") in _places(result), field


def test_two_long_values_never_read_the_same(built, tmp_path, capsys):
    def noted(tail):
        def edit(root, job):
            _rewrite(root / SECOND, lambda record: record.update(notes="x" * 400 + tail))

        return edit

    one = _edited(built(1), tmp_path / "one", noted("a"))
    other = _edited(built(1), tmp_path / "other", noted("b"))
    (item,) = identity.compare(one, other)["differences"]
    assert (item["file"], item["path"]) == (SECOND, "notes")
    assert item["a"] != item["b"] and len(item["a"]) < 250
    assert item["a"].startswith('"xxx') and "403 characters of JSON" in item["a"]

    def zero(sign):
        def edit(root, job):
            _rewrite(
                root / SECOND, lambda record: record.update(loss=sign * 0.0, worst=float("nan"))
            )

        return edit

    one = _edited(built(1), tmp_path / "plus", zero(1.0))
    other = _edited(built(1), tmp_path / "minus", zero(-1.0))
    # A number that JSON cannot hold is written so that a view is valid JSON.
    assert identity.view(one)[SECOND]["worst"] == {identity.NONFINITE: "nan"}
    assert "NaN" not in json.dumps(identity.view(one), allow_nan=False)
    for argv in ([str(one), "--view"], [str(one), str(other), "--json"]):
        assert identity.main(argv) in (0, 1)
        json.loads(capsys.readouterr().out, parse_constant=pytest.fail)  # no NaN, no Infinity
    assert identity.compare(one, _edited(built(1), tmp_path / "again", zero(1.0)))["identical"]
    result = identity.compare(one, other)  # the digest and the walk agree on -0.0
    assert _places(result) == [(SECOND, "b NT", "loss")]


# --- jobs that are refused ---------------------------------------------------------------------


def test_a_job_whose_freeze_does_not_verify_is_refused(built, tmp_path, capsys):
    job = built(1)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="empty has no zero-shot-job.json"):
        identity.view(tmp_path / "empty")
    edited = tmp_path / "edited"
    shutil.copytree(job, edited, symlinks=True)
    record = edited / FIRST
    record.chmod(0o644)
    record.write_text(
        record.read_text().replace('"starting_kernels_legal": ', '"starting_kernels_legal": 1')
    )
    with pytest.raises(ValueError, match=f"does not verify: {FIRST}: content changed"):
        identity.view(edited)
    with pytest.raises(ValueError, match="does not verify"):
        identity.compare(job, edited)
    unfrozen = tmp_path / "unfrozen"
    shutil.copytree(job, unfrozen, symlinks=True)
    (unfrozen / freeze.MARK).chmod(0o644)
    (unfrozen / freeze.MARK).unlink()
    with pytest.raises(ValueError, match="does not verify: no FROZEN"):
        identity.view(unfrozen)
    rescoped = tmp_path / "rescoped"  # the one file of a view that the freeze does not seal
    shutil.copytree(job, rescoped, symlinks=True)
    _rewrite(rescoped / identity.SCOPE, lambda scope: scope["types"].append("c"))
    assert freeze.verify(rescoped)["status"] == "verified"
    with pytest.raises(ValueError, match="scope.json is not the scope the job and its freeze"):
        identity.view(rescoped)
    refused = (
        [str(job), str(edited)],
        [str(unfrozen)],
        [str(rescoped), str(job), "--json"],
        [str(tmp_path / "empty"), str(job)],
        [str(job / JOB)],
    )
    for argv in refused:
        assert identity.main(argv) == 2
        printed = capsys.readouterr()
        assert printed.out == "" and printed.err.startswith("identity: ")


def test_a_job_with_a_pipe_or_a_link_in_place_of_a_file_is_refused_at_once(built, tmp_path, capsys):
    def replaced(name, make):
        """A copy of a job in which ``make(path)`` puts something else in place of a file."""
        copy = tmp_path / name.replace("/", "-")
        shutil.copytree(built(1), copy, symlinks=True)
        (copy / name).parent.chmod(0o755)
        (copy / name).unlink()
        make(copy / name)
        return copy

    for name in (freeze.LIST, freeze.MARK, FROZEN, "audit/b_NN.json", FIRST, LOGIC, JOB):
        copy = replaced(name, os.mkfifo)
        assert _joined(lambda: identity.main([str(copy)])) == [2], f"{name}: a pipe was opened"
        assert "is not a regular file" in capsys.readouterr().err or name == JOB
    kept = tmp_path / "scope-kept.json"
    kept.write_text((built(1) / identity.SCOPE).read_text())
    linked = replaced(identity.SCOPE, lambda path: path.symlink_to(kept))
    with pytest.raises(ValueError, match="scope.json: a symbolic link, not a file or directory"):
        identity.view(linked)
    # A freeze that names another file as its job record would have that one read.
    forged = tmp_path / "another-record"
    shutil.copytree(built(1), forged, symlinks=True)
    for name in (FROZEN, freeze.MARK):
        (forged / name).chmod(0o644)
    document = json.loads((forged / FROZEN).read_text())
    document["job_record"] = {"file": identity.SCOPE, "sha256": _sha(forged / identity.SCOPE)}
    (forged / FROZEN).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    (forged / freeze.MARK).write_text(_sha(forged / FROZEN) + "\n")
    with pytest.raises(ValueError, match="does not seal zero-shot-job.json as its job record"):
        identity.view(forged)
    # A link that leads to itself, as the job or in place of a record, is refused like any other.
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    with pytest.raises(ValueError, match="loop"):
        identity.view(loop)
    assert identity.main([str(loop)]) == 2
    looped = tmp_path / "looped"
    shutil.copytree(built(1), looped, symlinks=True)
    (looped / "b").chmod(0o755)
    (looped / FIRST).unlink()
    (looped / FIRST).symlink_to(looped / FIRST)
    with pytest.raises(ValueError, match=f"{FIRST}: a symbolic link, not a file a worker wrote"):
        identity.view(looped)


def test_a_link_led_elsewhere_or_a_file_exchanged_during_a_view_is_never_waited_for(
    built, tmp_path, monkeypatch
):
    job = built(1)
    digest = identity.digest(identity.view(job))
    # Another job, with a pipe in place of its list. Whoever opens it the usual way waits.
    trap = tmp_path / "trap"
    shutil.copytree(job, trap, symlinks=True)
    trap.chmod(0o755)
    (trap / freeze.LIST).unlink()
    os.mkfifo(trap / freeze.LIST)
    latest = tmp_path / "latest"
    latest.symlink_to(job, target_is_directory=True)
    read, opened, roots = identity._read, [], set()

    def leading_elsewhere(tree, name):
        """The link leads to the other job from the first read on."""
        if not opened:
            latest.unlink()
            latest.symlink_to(trap, target_is_directory=True)
        opened.append(name)
        pinned = os.fstat(tree.directory(()))
        roots.add((pinned.st_dev, pinned.st_ino))
        return read(tree, name)

    monkeypatch.setattr(identity, "_read", leading_elsewhere)
    # The job's directory was pinned once, so every file is read below the directory the link
    # led to then, the list among them.
    assert _joined(lambda: identity.digest(identity.view(latest))) == [digest]
    assert latest.resolve() == trap.resolve() and len(opened) > 20
    assert freeze.LIST in opened and len(set(opened)) == len(opened)  # each file once
    assert roots == {(job.stat().st_dev, job.stat().st_ino)}  # and each below the first job
    assert (trap.stat().st_dev, trap.stat().st_ino) not in roots

    # A file that becomes a pipe between two reads is refused, not waited for.
    copy = tmp_path / "exchanged"
    shutil.copytree(job, copy, symlinks=True)
    copy.chmod(0o755)

    def exchanging(tree, name):
        if name == FROZEN:  # the list is read next
            (copy / freeze.LIST).unlink()
            os.mkfifo(copy / freeze.LIST)
        return read(tree, name)

    monkeypatch.setattr(identity, "_read", exchanging)
    assert _joined(lambda: identity.main([str(copy)])) == [2]
    assert stat.S_ISFIFO((copy / freeze.LIST).stat().st_mode)

    # A directory exchanged for a link to another job's clean one. Its names were listed, so
    # the directory that was pinned is read on, and the copy's own spoiled audit is found.
    def spoiled(name):
        copy = tmp_path / name
        shutil.copytree(job, copy, symlinks=True)
        for path in (copy, copy / "audit", copy / "audit" / "b_NN.json"):
            path.chmod(0o755)
        (copy / "audit" / "b_NN.json").write_bytes(
            (job / "audit" / "b_NN.json").read_bytes() + b" "
        )
        assert freeze.verify(copy)["detail"] == "audit/b_NN.json: content changed"
        return copy

    def exchanging_the_directory(copy, at):
        def exchange(tree, name):
            if name == at and not (copy / "audit").is_symlink():
                (copy / "audit").rename(copy / "audit-moved")
                (copy / "audit").symlink_to(job / "audit", target_is_directory=True)
            return read(tree, name)

        return exchange

    copy = spoiled("exchanged-after-the-listing")
    monkeypatch.setattr(identity, "_read", exchanging_the_directory(copy, "audit/b_NN.json"))
    with pytest.raises(ValueError, match="does not verify: audit/b_NN.json: content changed"):
        identity.view(copy)
    assert (copy / "audit").is_symlink()
    # Exchanged right after it was listed, for a real directory with the clean audits and a
    # logic file that nobody sealed. Neither directory is one of a sound job. A directory is
    # opened once, so the one that was listed is the one that is read. The spoiled audit is
    # found, and the other directory is neither listed nor read.
    monkeypatch.setattr(identity, "_read", read)
    copy = spoiled("exchanged-once-listed")
    other = tmp_path / "another-audit"
    shutil.copytree(job / "audit", other)
    other.chmod(0o755)
    (other / "unsealed.yaml").write_text("- nobody sealed this\n")
    entries, listings = identity._Tree.entries, []

    def exchanging_once_listed(tree, parts=()):
        found = entries(tree, parts)
        if tuple(parts) == ("audit",):
            listings.append(sorted(found))
            if len(listings) == 1:
                (copy / "audit").rename(copy / "audit-moved")
                other.rename(copy / "audit")
        return found

    monkeypatch.setattr(identity._Tree, "entries", exchanging_once_listed)
    with pytest.raises(ValueError, match="does not verify: audit/b_NN.json: content changed"):
        identity.view(copy)
    monkeypatch.setattr(identity._Tree, "entries", entries)
    assert len(listings) == 1 and "unsealed.yaml" not in listings[0]
    assert freeze.verify(copy)["detail"] == "audit/unsealed.yaml: not in the frozen list"
    # The job's name is walked once, by the one open of it. No other call walks a path, so a
    # name that Python would resolve otherwise than the kernel leads nowhere else. Here the
    # name goes through a link and back up, and by its text it is a directory that is not there.
    monkeypatch.setattr(identity, "_read", read)
    (tmp_path / "A" / "child").mkdir(parents=True)
    shutil.copytree(job, tmp_path / "A" / "job", symlinks=True)
    (tmp_path / "X").symlink_to(tmp_path / "A" / "child", target_is_directory=True)
    named = f"{tmp_path}/X/../job"
    assert not (tmp_path / "job").exists() and os.path.samefile(named, tmp_path / "A" / "job")
    walked = []

    def recorded(real, what):
        def call(path, *given, **options):
            if not isinstance(path, int) and "dir_fd" not in options:
                walked.append((what, os.fspath(path)))
            return real(path, *given, **options)

        return call

    with monkeypatch.context() as patched:
        for module, name in (
            (os, "stat"),
            (os, "lstat"),
            (os, "readlink"),
            (os, "open"),
            (os, "scandir"),
            (os, "listdir"),
            (os.path, "realpath"),
            (os.path, "abspath"),
        ):
            patched.setattr(module, name, recorded(getattr(module, name), name))
        resolve = Path.resolve
        patched.setattr(
            Path, "resolve", lambda self, strict=False: walked.append(("resolve", str(self)))
        )
        found = identity.digest(identity.view(named))
        patched.setattr(Path, "resolve", resolve)
    assert found == digest
    assert walked[0] == ("open", named) and len(walked) == 2, walked
    assert walked[1][0] == "readlink", walked
    assert re.fullmatch(r"/proc/thread-self/fd/\d+", walked[1][1]), walked  # this thread's table

    # A link at the top of a job is refused from its directory entry alone. Nothing is asked
    # about what it leads to, be that nothing, or a pipe that would never answer.
    monkeypatch.setattr(identity, "_read", read)
    stat_, asked = os.stat, []

    def recording(path, *given, **named):
        asked.append((os.fspath(path) if not isinstance(path, int) else path, named))
        return stat_(path, *given, **named)

    for name, target in (("nothing", tmp_path / "nowhere"), ("a pipe", trap / freeze.LIST)):
        copy = tmp_path / f"a link to {name}"
        shutil.copytree(job, copy, symlinks=True)
        copy.chmod(0o755)
        (copy / "extra").symlink_to(target)
        monkeypatch.setattr(os, "stat", recording)
        try:
            with pytest.raises(ValueError, match="extra: a symbolic link, not a file or directory"):
                identity.view(copy)
        finally:
            monkeypatch.setattr(os, "stat", stat_)
        assert not [path for path, _ in asked if str(path).endswith("extra")], asked
        # What the reader does ask (what a record's name stands for) it asks of a directory's
        # descriptor, without following; it asks nothing by path.
        assert asked and all(
            "dir_fd" in named and named["follow_symlinks"] is False for _, named in asked
        ), asked
        asked.clear()
    # Exchanged before it was listed, the link is not followed. It is no directory of the job.
    copy = spoiled("exchanged-before-the-listing")
    monkeypatch.setattr(identity, "_read", exchanging_the_directory(copy, JOB))
    with pytest.raises(ValueError, match="does not verify: .*audit"):
        identity.view(copy)
    assert (copy / "audit").is_symlink()


def test_the_freeze_check_made_here_agrees_with_the_freezes_own(built, tmp_path, monkeypatch):
    job = built(3, pool=2)
    check, files, logic, sealed = _checked(job)
    theirs, their_files = freeze.verified(job)
    assert check["status"] == theirs["status"] == "verified" and files == their_files
    assert (check["digest"], check["verdict"]) == (theirs["digest"], theirs["verdict"])
    assert check["published"] == theirs["published"] and sealed == (job / FROZEN).read_bytes()
    assert {name: _sha(job / name) for name in logic} == {
        item["file"]: item["sha256"] for item in theirs["published"]
    }

    def edited(name):
        return lambda copy: (copy / name).write_bytes((copy / name).read_bytes() + b" ")

    def removed(name):
        return lambda copy: (copy / name).unlink()

    def added(name, source):
        return lambda copy: shutil.copy(copy / source, copy / name)

    def linked(copy):
        (copy / FIRST).rename(copy / "kept.json")
        (copy / FIRST).symlink_to(copy / "kept.json")

    cases = {
        "record edited": edited(FIRST),
        "record removed": removed(FIRST),
        "record added": added("b/record_XX.json", FIRST),
        "record linked": linked,
        "audit edited": edited("audit/b_NN.json"),
        "audit added": added("audit/b_XX.json", "audit/b_NN.json"),
        "logic edited": edited(LOGIC),
        "logic removed": removed(LOGIC),
        "logic added": added("b/extra.yaml", LOGIC),
        "list edited": edited(freeze.LIST),
        "list removed": removed(freeze.LIST),
        "freeze edited": edited(FROZEN),
        "mark removed": removed(freeze.MARK),
        "job edited": edited(JOB),
        "form rows added": lambda copy: (copy / identity.FORMS).write_text("[]\n"),
    }
    # An unsealed file with the form rows' own name is a record too many, for both readers.
    worded = {"form rows added": f"{identity.FORMS}: not in the frozen records"}
    for name, change in cases.items():
        copy = (tmp_path / name).resolve()
        shutil.copytree(job, copy, symlinks=True)
        for path in [copy, *copy.rglob("*")]:
            path.chmod(path.stat().st_mode | stat.S_IWUSR)
        change(copy)
        theirs, mine = freeze.verify(copy), _checked(copy)[0]
        assert mine["status"] == theirs["status"] != "verified", name
        # A file that is not there is an error of the system, worded by the call that met it.
        assert mine["detail"] == theirs["detail"] or name == "list removed", name
        with pytest.raises(ValueError, match="does not verify"):
            identity.view(copy)
        if name in worded:  # both readers in these words, and the refusal with them
            assert mine["detail"] == theirs["detail"] == worded[name], name
            with pytest.raises(ValueError, match="does not verify: " + re.escape(worded[name])):
                identity.view(copy)
    # The tool has one reader and does not call the freeze's own check. With that check
    # replaced by one that would refuse everything, a sound job is still viewed.
    digest = identity.digest(identity.view(job))
    with monkeypatch.context() as patched:
        patched.setattr(freeze, "verify", lambda root: pytest.fail("the tool called freeze.verify"))
        patched.setattr(freeze, "verified", lambda root: pytest.fail("the tool called it"))
        assert identity.digest(identity.view(job)) == digest

    # The freeze's check finds the names it writes out in a pattern (the form rows, the
    # audit directory) by a lookup under one interpreter and among the listed spellings
    # under another. Where names are case-sensitive, as in the temporary directory of these
    # tests, the two are one question and that check is the oracle as it stands, for both
    # spellings. An unsealed "Coverage-forms.json" is a file of no concern to either check,
    # and a job whose audit directory is spelled "Audit" has lost its audits for both.
    cased = tmp_path / "cased"
    shutil.copytree(job, cased, symlinks=True)
    cased.chmod(0o755)
    assert not (tmp_path / "CASED").exists()  # the condition the tool states holds here
    (cased / "Coverage-forms.json").write_text("[]\n")
    assert freeze.verify(cased)["status"] == _checked(cased)[0]["status"] == "verified"
    assert identity.digest(identity.view(cased)) == digest
    renamed = tmp_path / "renamed"
    shutil.copytree(job, renamed, symlinks=True)
    renamed.chmod(0o755)
    (renamed / "audit").rename(renamed / "Audit")
    theirs, mine = freeze.verify(renamed), _checked(renamed)[0]
    assert (mine["status"], mine["detail"]) == (theirs["status"], theirs["detail"])
    assert mine["status"] == "mismatch" and re.fullmatch(r"audit/\S+: missing", mine["detail"])
    with pytest.raises(ValueError, match="does not verify: audit/"):
        identity.view(renamed)
    # Entries that really are spelled the other way do not make a directory one that ignores
    # case. A job that holds "frozen", "Frozen", "FREEZE.JSON" and "Freeze.json" beside its
    # mark and its freeze record is viewed; one that holds two of them in their place is not
    # frozen, for the freeze and for the tool.
    spelled = tmp_path / "spelled"
    shutil.copytree(job, spelled, symlinks=True)
    spelled.chmod(0o755)
    for name in ("frozen", "FREEZE.JSON", "Freeze.json"):
        (spelled / name).write_text("")
    (spelled / "Frozen").mkdir()
    assert freeze.verify(spelled)["status"] == "verified"
    assert identity.digest(identity.view(spelled)) == digest
    respelled = tmp_path / "respelled"
    shutil.copytree(job, respelled, symlinks=True)
    respelled.chmod(0o755)
    (respelled / freeze.MARK).rename(respelled / "frozen")
    (respelled / FROZEN).rename(respelled / "FREEZE.JSON")
    assert freeze.verify(respelled)["status"] == "not frozen"
    with pytest.raises(ValueError, match=f"does not verify: no {freeze.MARK} in"):
        identity.view(respelled)
    # A directory that answers to a name it does not list has case-insensitive lookups, and
    # there the freeze's own check has no one answer. The tool refuses such a job and says
    # so. That holds for a sound one, one with its audit directory or an unsealed file spelled
    # the other way, and one whose mark and freeze record are spelled the other way (of two
    # other spellings of a name such a directory lists one at most). The answers are simulated.
    # A lookup below a directory's descriptor that fails is repeated with the listed spelling.
    # No comparison with the freeze's own check is made there.
    stat_, open_ = os.stat, os.open

    def whatever_its_case(real, only=None):
        """``real`` with a lookup below a directory's descriptor that ignores case, as a
        directory with case-insensitive names answers it, for every name or for ``only``."""

        def call(path, *given, **named):
            try:
                return real(path, *given, **named)
            except FileNotFoundError:
                folded = isinstance(path, str) and "dir_fd" in named
                if folded and (only is None or path.lower() in only):
                    for listed in os.listdir(named["dir_fd"]):
                        if listed.lower() == path.lower():
                            return real(listed, *given, **named)
                raise

        return call

    refusal = re.escape(
        "its directory answers to names it does not list (case-insensitive lookups); the "
        "freeze's own check differs between interpreters there, so this job is not compared"
    )
    with monkeypatch.context() as patched:
        patched.setattr(os, "stat", whatever_its_case(stat_))
        patched.setattr(os, "open", whatever_its_case(open_))
        for path in (job, renamed, cased, respelled):
            with pytest.raises(ValueError, match=refusal):
                identity.view(path)
            with pytest.raises(ValueError, match=refusal):
                identity.guard_policy(path)
            assert identity.main([str(path)]) == 2
        with pytest.raises(ValueError, match=refusal):
            identity.compare(job, job)
        assert identity.main([str(job), str(job)]) == 2
    # A directory in which only some names are found whatever their case is refused where
    # that matters, which is where a name the freeze's check writes out in a pattern answers
    # without being listed. The sound job, whose names are the listed ones, is viewed there.
    with monkeypatch.context() as patched:
        only = ("audit", identity.FORMS)
        patched.setattr(os, "stat", whatever_its_case(stat_, only))
        patched.setattr(os, "open", whatever_its_case(open_, only))
        assert identity.digest(identity.view(job)) == digest
        for path in (renamed, cased):
            with pytest.raises(ValueError, match=refusal):
                identity.view(path)

    # A refusal says which name answered and what is required, lookups that agree exactly
    # with the listed spellings. How the directory comes to answer is not known to the tool.
    # The case the requirement guards against follows as an example. Each refusal is required
    # whole, from the view and from the command line.
    def refused(path, name):
        """The view of ``path`` and the command line refuse it because ``name`` answers."""
        whole = (
            f"{path}: {name!r} answers without being listed, so the job is refused: lookups "
            "must agree exactly with the listed spellings. How this directory comes to answer "
            "otherwise is not known to the tool; case folding and compatibility normalization "
            "are two ways. The requirement guards against this case: a job spells 'audit' or "
            "'coverage-forms.json', which the freeze's check writes out in a pattern and finds "
            "by a lookup under one interpreter and only in the listing under another, another "
            "way; its directory answers to names it does not list (case-insensitive lookups); "
            "the freeze's own check differs between interpreters there, so this job is not "
            "compared"
        )
        assert re.search(refusal, whole)  # the refusal matched above is part of it
        with pytest.raises(ValueError) as error:
            identity.view(path)
        assert str(error.value) == whole
        written = io.StringIO()
        with contextlib.redirect_stderr(written):
            assert identity.main([str(path)]) == 2
        assert written.getvalue() == f"identity: {whole}\n"

    @contextlib.contextmanager
    def folding(*only):
        """Lookups below a directory's descriptor that ignore case, for the names ``only`` or
        for every name."""
        with monkeypatch.context() as patched:
            patched.setattr(os, "stat", whatever_its_case(stat_, only or None))
            patched.setattr(os, "open", whatever_its_case(open_, only or None))
            yield

    # Every fixed name of a job's directory is asked as it is written. Where only the list,
    # only the job record or only the scope is found whatever its case, a job that spells
    # that name another way is refused and the sound job is viewed. In the case-sensitive
    # directory of the tests such a job has lost that file. Without its list or its job
    # record the freeze verifies for neither check; the scope is not sealed, so both checks
    # verify and the view alone misses it.
    lost = ((freeze.LIST, "mismatch"), (JOB, "mismatch"), (identity.SCOPE, "verified"))
    for fixed, status in lost:
        aliased = tmp_path / f"aliased {fixed}"
        shutil.copytree(job, aliased, symlinks=True)
        aliased.chmod(0o755)
        (aliased / fixed).rename(aliased / fixed.capitalize())
        assert freeze.verify(aliased)["status"] == _checked(aliased)[0]["status"] == status, fixed
        assert identity.main([str(aliased)]) == 2, fixed
        with folding(fixed):
            assert identity.digest(identity.view(job)) == digest, fixed
            refused(aliased, fixed)
    # The mark and the freeze record, each alone. Where only that name is found whatever its
    # case, another spelling of it answers without being listed, the first that is asked and
    # not listed, and the job is refused. Each of the four other spellings is tried in one case.
    with folding(freeze.MARK.lower()):
        refused(job, "frozen")
        refused(respelled, "Frozen")
    with folding(FROZEN.lower()):
        refused(job, "FREEZE.JSON")
        refused(respelled, "Freeze.json")
    # A pattern name alone, as it is written; and every name found whatever its case.
    with folding("audit"):
        refused(renamed, "audit")
    with folding(identity.FORMS):
        refused(cased, identity.FORMS)
    with folding():
        refused(job, "frozen")
        refused(respelled, "Frozen")
        refused(renamed, "audit")
        refused(cased, identity.FORMS)

    # An alias need not be one of case. A directory can find a name by a compatibility form
    # of it, full-width letters for the plain ones. This is simulated with plain names on disk,
    # where two names are one name if they are the same once "wide-" is taken off the front. A
    # job is refused for each of its fixed names that is listed in the other form and so
    # answers as it is written without being listed. The sound job is viewed.
    def plain(name):
        return name[len("wide-") :] if name.startswith("wide-") else name

    def whatever_its_form(real):
        """``real`` with a lookup below a directory's descriptor that finds a name by its
        plain form."""

        def call(path, *given, **named):
            try:
                return real(path, *given, **named)
            except FileNotFoundError:
                if isinstance(path, str) and "dir_fd" in named:
                    for listed in os.listdir(named["dir_fd"]):
                        if plain(listed) == plain(path):
                            return real(listed, *given, **named)
                raise

        return call

    # The seven names are written out here. The loop takes them from the module, which must
    # name exactly these, so that none of them can be exchanged for another unnoticed.
    seven = (
        "audit",
        "coverage-forms.json",
        "FROZEN",
        "freeze.json",
        "libraries.sha256",
        "zero-shot-job.json",
        "scope.json",
    )
    assert sorted(identity._FIXED) == sorted(seven)
    assert len(identity._FIXED) == len(set(identity._FIXED)) == 7
    for fixed in identity._FIXED:
        other = tmp_path / f"another form of {fixed}"
        shutil.copytree(job, other, symlinks=True)
        other.chmod(0o755)
        if fixed == identity.FORMS:  # the job has no form rows, so an unsealed file of that name
            (other / f"wide-{fixed}").write_text("[]\n")
        else:
            (other / fixed).rename(other / f"wide-{fixed}")
        with monkeypatch.context() as patched:
            patched.setattr(os, "stat", whatever_its_form(stat_))
            patched.setattr(os, "open", whatever_its_form(open_))
            assert identity.digest(identity.view(job)) == digest, fixed
            refused(other, fixed)

    # The mark is read as the freeze reads it, in the encoding its Python reads text in. Two
    # bytes after the digest are a space in one encoding, no text in another and a letter in
    # a third. In each the tool says of that mark, and of a clean one, what the freeze says.
    marked = tmp_path / "marked"
    shutil.copytree(job, marked, symlinks=True)
    marked.chmod(0o755)
    (marked / freeze.MARK).chmod(0o644)
    (marked / freeze.MARK).write_bytes((job / freeze.MARK).read_bytes().rstrip() + b"\xc2\xa0\n")
    answers = {}
    for forced in ("ascii", "utf-8", "latin-1"):
        with monkeypatch.context() as patched:
            patched.setattr(io, "text_encoding", lambda given, stacklevel=2: given or forced)
            for path in (job, marked):
                theirs, mine = freeze.verify(path), _checked(path)[0]
                assert mine["status"] == theirs["status"], (forced, path)
                assert mine.get("detail") == theirs.get("detail"), (forced, path)
                answers[forced, path == marked] = mine["status"]
    assert set(answers.values()) == {"verified", "mismatch"}
    assert [answers[forced, True] for forced in ("ascii", "utf-8", "latin-1")] == [
        "mismatch",
        "verified",
        "mismatch",
    ]
    assert all(answers[forced, False] == "verified" for forced in ("ascii", "utf-8", "latin-1"))

    def denied(path):
        """Whether this process is refused when it asks what ``path`` is."""
        try:
            os.stat(path, follow_symlinks=False)
        except PermissionError:
            return True
        return False

    # A candidate for a logic file that cannot be examined, a pipe with such a name in a
    # directory that may be listed and not searched. The tool refuses the job wherever the
    # question is really refused, and the freeze's own check does wherever asking raises.
    closed = tmp_path / "closed"
    shutil.copytree(job, closed, symlinks=True)
    closed.chmod(0o755)
    (closed / "extra").mkdir()
    os.mkfifo(closed / "extra" / "unused.yaml")
    (closed / "extra").chmod(0o400)
    try:
        candidate = closed / "extra" / "unused.yaml"
        if denied(candidate):
            assert _checked(closed)[0]["status"] == "mismatch"
            with pytest.raises(ValueError, match="extra/unused.yaml: it cannot be examined"):
                identity.view(closed)
            assert identity.main([str(closed)]) == 2
            if _asking_raises(candidate):
                assert freeze.verify(closed)["status"] == "mismatch"
        else:  # a process that may search any directory, for which the pipe is no logic file
            assert identity.digest(identity.view(closed)) == digest
            assert freeze.verify(closed)["status"] == "verified"
    finally:
        (closed / "extra").chmod(0o755)

    # A job at a root so long that the freeze check cannot spell a path it needs. Read below
    # a pinned root every name is short, and the job is refused all the same, with the name.
    # The three cases are a root where the list does not fit (the freeze record still does),
    # one where everything sealed fits and an empty directory with the name of a logic file
    # does not (the freeze check asks about it), and one where such a directory has any other
    # name (the freeze check lists every directory by its path).
    limit = os.pathconf(tmp_path, "PC_PATH_MAX")
    unspelled, unlisted = "y" * 95 + ".yaml", "z" * 100
    for index, (length, extra) in enumerate(
        ((limit - 15, None), (limit - 96, unspelled), (limit - 96, unlisted))
    ):
        name = extra or freeze.LIST
        deep = (tmp_path / f"long {index}").resolve()
        deep.mkdir()
        while len(os.fsencode(str(deep))) < length:
            room = length - len(os.fsencode(str(deep))) - 1
            deep = deep / ("d" * (room if room <= 200 else min(200, room - 2)))
            deep.mkdir()
        assert len(os.fsencode(str(deep))) == length
        monkeypatch.chdir(deep)
        try:
            shutil.copytree(job, ".", symlinks=True, dirs_exist_ok=True)
            if extra:  # without it the job is sound at this root, for both checks
                assert freeze.verify(".")["status"] == "verified"
                assert identity.digest(identity.view(".")) == digest
                Path(".").chmod(0o755)
                Path(extra).mkdir()
            mine = _checked(Path(".").resolve())[0]
            assert mine["status"] == "mismatch", name
            assert f"{name}: with the job's directory its path is longer" in mine["detail"]
            with pytest.raises(ValueError, match="longer than a path may be"):
                identity.view(".")
            assert identity.main(["."]) == 2
            # The freeze's own check, as an oracle, refuses the job too and names what it
            # could not reach. It always does for a file it must read, for a name it only asks
            # about where asking raises, and for a directory it only lists where listing raises.
            theirs = freeze.verify(".")
            if extra == unlisted:
                try:
                    listed = sorted(Path(".").resolve().rglob("*"))
                except OSError:
                    listed = None
                assert (theirs["status"] == "mismatch") == (listed is None), name
            elif extra is None or _asking_raises(Path(".").resolve() / extra):
                assert theirs["status"] == "mismatch", name
                assert "File name too long" in theirs["detail"] and name in theirs["detail"]
            else:
                assert theirs["status"] == "verified", name
        finally:
            for path in [Path("."), *Path(".").rglob("*")]:  # so that the tree can be removed
                if path.is_dir() and not path.is_symlink():
                    path.chmod(0o755)
            monkeypatch.chdir(tmp_path)


def test_a_pinned_job_holds_few_descriptors_and_closes_every_one(built, tmp_path, monkeypatch):
    job = built(1)
    wide = tmp_path / "wide"
    shutil.copytree(job, wide, symlinks=True)
    wide.chmod(0o755)
    for index in range(40):  # directories that hold nothing sealed
        (wide / f"empty {index}" / "below").mkdir(parents=True)
    read, held, open_, while_listing = identity._read, [], [], {}
    read_bytes, scan, open_directory = os.read, os.scandir, os.open
    scanned, open_then, directories = [], {}, []

    def counting(tree, name):
        held.append(len(tree.fds))
        return read(tree, name)

    def reading(fd, size):  # a file of the job is open
        open_.append(len(os.listdir("/proc/self/fd")))
        return read_bytes(fd, size)

    def scanning(*target):  # a directory of the job is being listed
        listing = scan(*target)
        if target and isinstance(target[0], int):
            open_.append(len(os.listdir("/proc/self/fd")))
            scanned.append(os.readlink(f"/proc/self/fd/{target[0]}"))
            while_listing[scanned[-1]] = open_[-1]
            if scanned[-1].endswith("/leaf"):
                open_then[scanned[-1]] = _open_paths()
        return listing

    def opening_a_directory(path, flags, **named):  # below a directory of the job
        fd = open_directory(path, flags, **named)
        if "dir_fd" in named and flags & os.O_DIRECTORY:
            directories.append(os.readlink(f"/proc/self/fd/{fd}"))
        return fd

    monkeypatch.setattr(identity, "_read", counting)
    monkeypatch.setattr(os, "read", reading)
    monkeypatch.setattr(os, "scandir", scanning)
    before = len(os.listdir("/proc/self/fd"))
    assert identity.digest(identity.view(wide)) == identity.digest(identity.view(job))
    assert len(os.listdir("/proc/self/fd")) == before  # nothing is left open
    # The job, and the directories that hold its records, its audits and its logic files.
    written = json.loads((job / JOB).read_text())["written"]
    sealed = {name.split("/")[0] for name in written}
    sealed_logic = [name for name in written if name.endswith((".yaml", ".yml"))]
    assert max(held) <= 1 + len(sealed) < 10
    # Sampled while each directory is listed and each file is open. The open descriptors are
    # the job, its top directories of sealed files (those of its logic files among them), the
    # directory on the way down to the one being listed, and the listing or the file itself.
    monkeypatch.setattr(os, "read", read_bytes)
    monkeypatch.setattr(os, "scandir", scan)
    assert len(open_) > 80 and max(open_) - before <= 1 + len(sealed) + 2 + 1
    # A directory with a record's name is refused at once. Its parent is not kept for it,
    # however many there are, and nothing is left open.
    fake = tmp_path / "fake"
    shutil.copytree(job, fake, symlinks=True)
    fake.chmod(0o755)
    for index in range(40):
        (fake / f"extra {index}" / "record_fake.json").mkdir(parents=True)
    open_.clear()
    monkeypatch.setattr(os, "read", reading)
    monkeypatch.setattr(os, "scandir", scanning)
    with pytest.raises(ValueError, match="extra 0/record_fake.json is not a regular file"):
        identity.view(fake)
    monkeypatch.setattr(os, "read", read_bytes)
    monkeypatch.setattr(os, "scandir", scan)
    assert open_ and max(open_) - before <= 1 + len(sealed) + 2 + 1
    assert len(os.listdir("/proc/self/fd")) == before
    # Of two refusals in one job the first in sorted order is given, a directory with an
    # audit's name before one with a record's.
    both = tmp_path / "both"
    shutil.copytree(job, both, symlinks=True)
    for path in (both, both / "audit", both / "b"):
        path.chmod(0o755)
    (both / "audit" / "a.json").mkdir()
    (both / "b" / "record_X.json").mkdir()
    with pytest.raises(ValueError, match="audit/a.json is not a regular file"):
        identity.view(both)
    assert len(os.listdir("/proc/self/fd")) == before
    # A top directory without a record is not kept for what stands below it. While the last
    # directory of "az/only/leaf" is listed, the job, its audit directory (kept from its
    # listing on, because its audits are read from it later), the directory of its logic files,
    # that directory and the listing are open, and neither "az" nor "az/only". Names are
    # examined in sorted order, a directory when its name is met, also two levels down, so
    # "order/n/a/x.yaml" comes before "order/n/b.yaml". The length of a directory's path is
    # checked before the directory is opened, and every directory is opened once and listed once.
    deep = tmp_path / "deep"
    shutil.copytree(job, deep, symlinks=True)
    deep.chmod(0o755)
    (deep / "az" / "only" / "leaf").mkdir(parents=True)
    for below in ("order", "order/n"):  # directories with such names are no logic files
        (deep / below / "a" / "x.yaml").mkdir(parents=True)
        (deep / below / "b.yaml").mkdir()
    kind, examined, events = identity._Tree.kind, [], []
    spelled, directory = identity._Tree.spelled, identity._Tree.directory

    def examining(tree, parts, name):
        examined.append("/".join((*parts, name)))
        return kind(tree, parts, name)

    def measuring(tree, name):
        events.append(("length", name))
        return spelled(tree, name)

    def entering(tree, parts):
        if tuple(parts) not in tree.fds:
            events.append(("open", "/".join(parts)))
        return directory(tree, parts)

    open_.clear()
    while_listing.clear()
    scanned.clear()
    monkeypatch.setattr(identity._Tree, "kind", examining)
    monkeypatch.setattr(identity._Tree, "spelled", measuring)
    monkeypatch.setattr(identity._Tree, "directory", entering)
    monkeypatch.setattr(os, "read", reading)
    monkeypatch.setattr(os, "scandir", scanning)
    monkeypatch.setattr(os, "open", opening_a_directory)
    try:
        assert identity.digest(identity.view(deep)) == identity.digest(identity.view(job))
    finally:
        monkeypatch.setattr(identity._Tree, "kind", kind)
        monkeypatch.setattr(identity._Tree, "spelled", spelled)
        monkeypatch.setattr(identity._Tree, "directory", directory)
        monkeypatch.setattr(os, "read", read_bytes)
        monkeypatch.setattr(os, "scandir", scan)
        monkeypatch.setattr(os, "open", open_directory)
    logic_directories = {name.split("/")[0] for name in sealed_logic}
    leaf = str(deep / "az" / "only" / "leaf")
    assert while_listing[leaf] - before == 1 + 1 + len(logic_directories) + 2
    assert str(deep / "audit") in open_then[leaf]
    assert not {str(deep / "az"), str(deep / "az" / "only")} & open_then[leaf]
    assert [name for name in examined if name.startswith("order/")] == [
        "order/a/x.yaml",
        "order/b.yaml",
        "order/n/a/x.yaml",
        "order/n/b.yaml",
    ]
    for name in ("az", "az/only", "az/only/leaf", "order", "order/a", "order/n", "order/n/a"):
        assert events.index(("length", name)) < events.index(("open", name)), name
    assert len(directories) == len(set(directories)) and len(scanned) == len(set(scanned))
    assert {str(deep / "audit"), leaf, str(deep / "order" / "n" / "a")} <= set(directories)
    assert {str(deep), str(job), *directories} == set(scanned)
    assert len(os.listdir("/proc/self/fd")) == before
    # A directory opened on the way to another is the tree's from its open on. When the next
    # open fails, here with an error that is not the system's, it is not lost. It is listed
    # later through the same descriptor, and closing the tree closes it.
    assert identity._plain("az/only") and not identity._plain("az/only\0")
    tree, opened = identity._Tree(deep), []

    def opening(path, flags, **named):
        opened.append(open_directory(path, flags, **named))
        return opened[-1]

    with monkeypatch.context() as patched:
        patched.setattr(os, "open", opening)
        with pytest.raises(ValueError, match="embedded null"):
            tree.directory(("az", "only\0"))
        assert len(opened) == 1 and tree.fds[("az",)] == opened[0] and len(tree.fds) == 2
        assert tree.directory(("az", "only", "leaf")) == opened[-1] and len(opened) == 3
        assert sorted(tree.entries(("az",))) == ["only"] and len(opened) == 3  # not opened again
        assert set(tree.fds) == {(), ("az",), ("az", "only"), ("az", "only", "leaf")}
    tree.close()
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)
    assert len(os.listdir("/proc/self/fd")) == before

    # A sealed logic file two directories down (a freeze made by hand, since no build writes
    # one). The directories above it are opened once, on the way to it, and listed later through
    # those descriptors; for the freeze's own check and for the tool's it is a sound freeze.
    def moved_down(root, document):
        old, new = LOGIC, f"moved/down/{Path(LOGIC).name}"
        (root / new).parent.mkdir(parents=True)
        (root / old).rename(root / new)
        listing = (root / freeze.LIST).read_text()
        assert listing.count(f"  {old}\n") == 1
        (root / freeze.LIST).write_text(listing.replace(f"  {old}\n", f"  {new}\n"))
        document["list_digest"] = _sha(root / freeze.LIST)
        for item in document["published"]:
            item["file"] = new if item["file"] == old else item["file"]

    down = _forged(job, tmp_path / "down", moved_down)
    directories.clear()
    with monkeypatch.context() as patched:
        patched.setattr(os, "open", opening_a_directory)
        assert _checked(down)[0]["status"] == "verified"
    assert {str(down / "moved"), str(down / "moved" / "down")} <= set(directories)
    assert len(directories) == len(set(directories))
    assert len(os.listdir("/proc/self/fd")) == before
    # With a chain of 1,100 directories in a directory the freeze leaves out, the job is
    # viewed without recursion and without a descriptor for every level of the chain.
    nested = tmp_path / "nested"
    shutil.copytree(job, nested, symlinks=True)
    nested.chmod(0o755)
    chain = [nested / "evaluation" / Path(*["d"] * depth) for depth in range(1, 1101)]
    (nested / "evaluation").mkdir()
    for directory in chain:
        directory.mkdir()
    open_.clear()
    monkeypatch.setattr(os, "read", reading)
    monkeypatch.setattr(os, "scandir", scanning)
    try:
        assert identity.digest(identity.view(nested)) == identity.digest(identity.view(job))
    finally:
        monkeypatch.setattr(os, "read", read_bytes)
        monkeypatch.setattr(os, "scandir", scan)
    assert len(open_) > 1100 and max(open_) - before <= 1 + len(sealed) + 2 + 1
    assert len(os.listdir("/proc/self/fd")) == before
    try:  # the freeze's own check, where its Python lists such a chain
        assert freeze.verify(nested)["status"] == "verified"
    except RecursionError:
        pass
    for directory in reversed(chain):  # removed here, not every tool removes such a chain
        directory.rmdir()
    # What a record's or an audit's name stands for is asked of its directory, not taken
    # from the listing, so a regular file that the listing calls something else is read.
    entries = identity._Tree.entries

    def mislabelling(tree, parts=()):
        found = entries(tree, parts)
        return {
            name: "other" if parts and name.endswith(".json") else kind
            for name, kind in found.items()
        }

    monkeypatch.setattr(identity._Tree, "entries", mislabelling)
    assert identity.digest(identity.view(job)) == identity.digest(identity.view(wide))
    monkeypatch.setattr(identity._Tree, "entries", entries)

    # A name whose kind the listing cannot tell is a refusal that names it.
    class Unexamined:
        name = "unknown"

        def is_symlink(self):
            raise PermissionError(13, "Permission denied")

    class Listing(list):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    with monkeypatch.context() as patched:
        patched.setattr(os, "scandir", lambda *target: Listing([*scan(*target), Unexamined()]))
        with pytest.raises(ValueError, match="unknown: it cannot be examined"):
            identity.view(job)
    assert len(os.listdir("/proc/self/fd")) == before
    # A descriptor that cannot be closed does not keep the others open and is not passed
    # over, also where the caller is handling an error of its own.
    try:
        raise RuntimeError("the caller's own")
    except RuntimeError:
        assert identity.view(wide) == identity.view(job)
        tree = identity._Tree(job)
        fds = [tree.directory(parts) for parts in ((), ("audit",), ("b",))]
        os.close(fds[1])
        with pytest.raises(OSError):
            tree.close()
        for fd in (fds[0], fds[2]):
            with pytest.raises(OSError):
                os.fstat(fd)
    # A view that failed keeps the error it failed with.
    tree = identity._Tree(job)
    os.close(tree.directory(("audit",)))
    tree.close(failed=True)
    assert tree.fds == {}


def test_only_a_difference_exits_with_one(built, monkeypatch, capsys):
    one, other = built(1), built(3)

    def broken(job):
        raise RuntimeError("an error the tool does not expect")

    monkeypatch.setattr(identity, "_viewed", broken)
    assert identity.main([str(one), str(other)]) == 2
    printed = capsys.readouterr()
    assert printed.out == "" and printed.err.startswith("identity: RuntimeError: an error")


def test_a_job_whose_audits_or_records_do_not_account_for_it_is_refused(built, tmp_path):
    refused = harness.REFUSE_ALL

    def unclean(root, job):
        _rewrite(root / "audit" / f"{refused}_NN.json", lambda audit: audit.update(clean=False))

    def another_process(root, job):
        _rewrite(
            root / "audit" / f"{refused}_NN.json", lambda audit: audit.update(pid=audit["pid"] + 1)
        )

    for name, edit in (("unclean", unclean), ("process", another_process)):
        changed = _edited(built(1), tmp_path / name, edit)
        with pytest.raises(ValueError, match=f"{FAILED}: its file-read audit is not sealed, clean"):
            identity.view(changed)

    def unclean_helper(root, job):
        audit = root / "audit" / f"{refused}_NN.helper-1.json"
        _rewrite(audit, lambda document: document.update(violations=[{"path": "/x"}]))

    def another_helper(root, job):
        audit = root / "audit" / f"{refused}_NN.helper-2.json"
        _rewrite(audit, lambda document: document.update(pid=document["pid"] + 1))

    def unclean_summary(root, job):  # what the helper told its library, against its own audit
        def change(record):
            record["file_read_audit"]["helpers"][0]["audit"]["clean"] = False

        _rewrite(root / FAILED, change)

    for name, edit, why in (
        ("helper", unclean_helper, "helper 1 has no sealed, clean audit"),
        ("helper-pid", another_helper, "helper 2 has the audit of another process"),
        ("helper-summary", unclean_summary, "helper 1 reported an audit that is not clean"),
    ):
        changed = _edited(built(3, pool=2), tmp_path / name, edit)
        with pytest.raises(ValueError, match=f"{FAILED}: {why}"):
            identity.view(changed)

    def orphan(root, job):  # an audit that the build reports and no record lists
        shutil.copy(root / "audit" / "b_NN.json", root / "audit" / "b_extra.json")
        job["written"]["audit/b_extra.json"] = None

    changed = _edited(built(1), tmp_path / "orphan", orphan)
    with pytest.raises(ValueError, match="audit/b_extra.json: an audit of no worker or helper"):
        identity.view(changed)

    def unlisted(root, job):
        del job["libraries"][-1]

    changed = _edited(built(1), tmp_path / "unlisted", unlisted)
    with pytest.raises(ValueError, match="record_TT.json: a record of no row of the job"):
        identity.view(changed)

    def twice(root, job):
        job["libraries"].append(dict(job["libraries"][-1]))

    changed = _edited(built(1), tmp_path / "twice", twice)
    with pytest.raises(ValueError, match=f"no record, or two rows, of {refused} TT"):
        identity.view(changed)

    def no_verdict(root, job):
        job["verdict"] = {"status": "failed", "reasons": []}

    changed = _edited(built(1), tmp_path / "verdict", no_verdict)
    with pytest.raises(ValueError, match="does not hold the verdict the freeze sealed"):
        identity.view(changed)

    def another_detail(root, job):  # the job's own summary of its rows' errors
        job["detail"] = job["detail"].replace("refused", "accepted", 1)

    changed = _edited(built(1), tmp_path / "detail", another_detail)
    with pytest.raises(ValueError, match="its detail is not the errors of its rows"):
        identity.view(changed)

    def unpublished(root, job):  # a failed library that claims a validated file
        _rewrite(root / FAILED, lambda record: record.update(loader_check={"sha256": "0" * 64}))

    changed = _edited(built(1), tmp_path / "unpublished", unpublished)
    with pytest.raises(ValueError, match=f"{FAILED}: it names a logic file that the job does not"):
        identity.view(changed)


def test_a_freeze_that_verifies_but_does_not_account_for_its_libraries_is_refused(built, tmp_path):
    job = built(1)

    def one_record_twice(root, document):  # the first library's file under the second's record
        document["published"][0]["record"] = document["published"][1]["record"]

    def no_uids(root, document):
        del document["published"][2]["solution_uids"]

    def another_library(root, document):
        document["published"][0]["layout"] = "TT"

    def another_hash(root, document):
        document["published"][0]["record_sha256"] = "0" * 64

    def another_audit(root, document):
        document["published"][0]["audit"] = document["published"][1]["audit"]

    def another_verdict(root, document):
        document["verdict"] = {"status": "checks_passed", "reasons": []}

    def no_manifest(root, document):  # the files the workers reported writing
        _rewrite(root / JOB, lambda record: record.update(written={}))

    def another_count(root, document):
        _rewrite(root / JOB, lambda record: record["libraries"][0].update(kernels=5))

    def another_path(root, document):
        _rewrite(root / JOB, lambda record: record["libraries"][0].update(logic_file="/x.yaml"))

    disagree = f"{FIRST}: the freeze entry, the row and the record disagree"
    cases = (
        (one_record_twice, "its published libraries are not its rows with a logic file"),
        (no_uids, "b/record_TN.json: the freeze does not list its SolutionUIDs"),
        (another_library, disagree),
        (another_hash, disagree),
        (another_audit, disagree),
        (another_count, disagree),
        (another_path, disagree),
        (another_verdict, "does not hold the verdict the freeze sealed"),
        (no_manifest, "the files its workers wrote are not the files it seals"),
    )
    for forge, why in cases:
        forged = _forged(job, tmp_path / forge.__name__, forge)
        with pytest.raises(ValueError, match=why):
            identity.view(forged)

    def no_forms(root, document):  # the gate names form rows; the file is gone
        (root / identity.FORMS).unlink()
        del document["records"][identity.FORMS]

    def no_hash(root, document):
        _rewrite(root / JOB, lambda record: record["coverage"]["variants"].pop("rows_sha256"))

    def empty_hash(root, document):
        no_forms(root, document)
        _rewrite(root / JOB, lambda record: record["coverage"]["variants"].update(rows_sha256=""))

    with_forms = _edited(job, tmp_path / "forms", _with_mx_and_forms)
    for forge in (no_forms, no_hash, empty_hash):
        forged = _forged(with_forms, tmp_path / forge.__name__, forge)
        with pytest.raises(ValueError, match="is not the form rows the gate recorded"):
            identity.view(forged)


def test_a_logic_file_that_does_not_hold_each_uid_once_and_plainly_is_refused(built, tmp_path):
    def laid_out(change):
        """A job whose logic files are block mappings with unquoted ``0u`` UIDs, one of them
        changed by ``change(text)`` so that PyYAML still reads the same UIDs from it."""

        def edit(root, job):
            number = 0
            for path in sorted(root.glob("b/*.yaml")):
                document = yaml.safe_load(path.read_text())
                record = next(path.parent.glob(f"record_{path.stem[-2:]}.json"))
                text = record.read_text()
                for index, solution in enumerate(document["Solutions"]):
                    number += 1
                    text = text.replace(solution["SolutionUID"], f"0uK{number}")
                    document["Solutions"][index] = {
                        "SolutionUID": f"0uK{number}",
                        "a": solution["a"],
                    }
                record.write_text(text)
                dumped = yaml.safe_dump(document, default_flow_style=False, sort_keys=False)
                if path.name.endswith("_NN.yaml"):
                    assert "- SolutionUID: 0uK1\n  a: " in dumped
                    original, dumped = dumped, change(dumped)
                    assert dumped != original
                    assert freeze._solutions_in(dumped.encode())[0] == "0uK1"
                path.write_text(dumped)

        return edit

    first, second = "- SolutionUID: 0uK1\n", "- SolutionUID: 0uK2\n"
    cases = {
        "block": lambda text: text.replace(first, "- SolutionUID: |- # a note\n    0uK1\n"),
        "anchor": lambda text: text.replace(first, "- SolutionUID: &uid 0uK1\n"),
        "tag": lambda text: text.replace(first, "- SolutionUID: !!str 0uK1\n"),
        "alias": lambda text: text.replace(first, "- name: &uid 0uK1\n  SolutionUID: *uid\n"),
        "twice": lambda text: text.replace(first, "- SolutionUID: 0uK99\n  SolutionUID: 0uK1\n"),
        "merge": lambda text: text.replace(first, "- <<: {SolutionUID: 0uK1}\n"),
        "padded": lambda text: text.replace(first, "- SolutionUID: '0uK1'  # the first\n"),
        "row alias": lambda text: text.replace(
            "Solutions:\n", "Row: &row {SolutionUID: 0uK1}\nSolutions:\n"
        ).replace(first + text.split(first)[1].split("- SolutionUID")[0], "- *row\n"),
        "list alias": lambda text: text.replace("Solutions:\n", "Kept: &list\n")
        + "Solutions: *list\n",
        "nested alias": lambda text: text.replace(
            first, first + "  other: &row {SolutionUID: 0uK2}\n"
        ).replace(second + text.split(second)[1].split("- SolutionUID")[0], "- *row\n"),
    }
    for name, change in cases.items():
        changed = _edited(built(1), tmp_path / name, laid_out(change))
        if name == "padded":  # a quoted UID and a comment after it are the UID alone
            lines = identity.view(changed)[f"b/{harness.ARCH}_Stub_b_NN.yaml"]
            assert lines[2] == "- SolutionUID: uid 0  # the first"
            continue
        with pytest.raises(ValueError, match=f"b/{harness.ARCH}_Stub_b_NN.yaml: "):
            identity.view(changed)


def test_solution_uids_need_the_decoder_and_follow_the_planned_order(built, tmp_path, monkeypatch):
    def reordered(root, job):  # the plan lists the second library first
        job["libraries"][0], job["libraries"][1] = job["libraries"][1], job["libraries"][0]

    changed = _edited(built(1), tmp_path / "reordered", reordered)
    found = identity.view(changed)
    assert found[SECOND]["kernels"][0]["solution_uid"] == "uid 0"
    assert found[FIRST]["kernels"][0]["solution_uid"] == "uid 4"
    assert found[LOGIC][2].startswith("- {SolutionUID: uid 0, ")
    assert identity.compare(built(1), changed)["identical"] is False
    monkeypatch.setitem(sys.modules, "tensilelite.SolutionIdGen", None)  # it cannot be imported
    with pytest.raises(ValueError, match="TensileLite's SolutionUID decoder cannot be imported"):
        identity.view(built(1))


# --- the table ---------------------------------------------------------------------------------


def _everything(root, job):
    """A job in which every rule of ``RUN_DEPENDENT`` has something to normalize, at every
    key a rule names."""
    _with_mx_and_forms(root, job)
    _scattered(root, job)
    session = job["file_read_audit"]["session"]
    session["audit_file"] = str(root.parent / "library-free-audit.json")
    session["allowed_roots"] = [str(root), str(root.parent)]
    job["timing"]["discovery"] = {"matrix": {"wall_s": 1.5, "computed": True, "in_run": True}}
    failed = "HelperError: helper 1 (pid 99) died while computing"
    for row in (job["libraries"][-1], job["mx_libraries"][0]):
        row["error"] = failed
    rows = [*job["libraries"], *job["mx_libraries"]]
    errors = [f"{row['mx'] or row['type'] + ' ' + row['layout']}: {row['error']}" for row in rows]
    job["detail"] = "; ".join(error for error, row in zip(errors, rows) if row["error"])[:2000]
    unmet = {"type": harness.REFUSE_ALL, "layout": "TT", "failed": failed}
    job["required_settings"]["unmet"] = [unmet]

    def check(record):
        output = ["Keep   4 solutions", "Reject 0 solutions", ""]
        bars = ["  0%|          | 0/1 [00:00<?, ?it/s]", "100%|####| 1/1 [00:00<00:00, 32it/s]"]
        check = {"status": "accepted", "keep": 4, "reject": 0, "tail": [*output, *bars]}
        record["build_check"] = check
        record["log"] = ["     2.5s b NN: 24 seeds", "   12.25s b NN: written"]
        record["error"] = failed
        record["loader_check"]["detail"] = f"checked in {root}/b/.staging-k3_9zq0a/x.yaml"

    _rewrite(root / FIRST, check)


def _explaining(kind, path):
    """The rule of the table that covers ``path`` in a document of ``kind``, matched here and
    not by the tool; None if the table has none."""
    found = []
    for rule in identity.RUN_DEPENDENT:
        if kind not in rule.where:
            continue
        if rule.how == identity.UNHELPED:
            covers = path[:-1] == rule.path and path[-1] in HELPER_KEYS
        else:
            covers = len(path) == len(rule.path) and all(
                want == identity.ANY or (have in want if isinstance(want, tuple) else have == want)
                for have, want in zip(path, rule.path)
            )
        if covers:
            found.append(rule)
    assert len(found) <= 1, (kind, path)
    return found[0] if found else None


def _changes(raw, seen, kind, path=()):
    """What a view (``seen``) changed in the document it was made from, as the key path of each
    value that differs or is gone."""
    rule = _explaining(kind, path) if path else None
    if rule is not None and rule.how in WHOLE:
        if raw != seen:
            yield path
    elif isinstance(raw, dict) and isinstance(seen, dict):
        assert set(seen) <= set(raw), (path, set(seen) - set(raw))  # a view adds nothing
        for key, value in raw.items():
            if key in seen:
                yield from _changes(value, seen[key], kind, (*path, key))
            else:
                yield (*path, key)
    elif isinstance(raw, list) and isinstance(seen, list) and len(raw) == len(seen):
        for index, (value, other) in enumerate(zip(raw, seen)):
            yield from _changes(value, other, kind, (*path, index))
    elif raw != seen or type(raw) is not type(seen):
        yield path


def test_the_table_is_exactly_what_a_view_normalizes(built, tmp_path):
    hows = {
        value
        for name, value in vars(identity).items()
        if name.isupper() and isinstance(value, str) and value in identity._HOW
    }
    for rule in identity.RUN_DEPENDENT:
        assert rule.how in hows and rule.where and len(rule.reason.strip()) > 8, rule
        assert identity.LOGIC not in rule.where or rule.how == identity.ORDINAL  # else it is text
    assert hows == {rule.how for rule in identity.RUN_DEPENDENT}
    places = [(rule.where, rule.path, rule.how) for rule in identity.RUN_DEPENDENT]
    assert len(set(places)) == len(places)
    rows = identity.normalized()
    assert [row["reason"] for row in rows] == [rule.reason for rule in identity.RUN_DEPENDENT]
    assert json.loads(json.dumps(rows)) == rows
    job = _edited(built(3, pool=2), tmp_path / "all" / "job", _everything)
    found = identity.view(job)
    # The view holds the job record, the freeze record, the scope, every library record and
    # every published logic file, and nothing else.
    records = {path.relative_to(job).as_posix() for path in job.glob("*/record_*.json")}
    logic = {path.relative_to(job).as_posix() for path in job.glob("b/*.yaml")}
    assert len(records) == 8 and len(logic) == 4
    assert set(found) == {JOB, FROZEN, identity.SCOPE, identity.FORMS} | records | logic
    assert all(rule.path for rule in identity.RUN_DEPENDENT)  # no rule for any text
    used = set()
    reached = {}  # the keys a rule that names several was used at, by rule and position
    (ordinal,) = [rule for rule in identity.RUN_DEPENDENT if identity.LOGIC in rule.where]
    number = 0
    for name in sorted(found, key=lambda name: (name not in logic, name)):
        text = (job / name).read_text()
        if name in logic:
            # Exactly the SolutionUID of each solution is replaced, in file order.
            for uid in freeze._solution_uids(job / name):
                assert text.count(f"SolutionUID: '{uid}'") == 1
                text = text.replace(f"SolutionUID: '{uid}'", f"SolutionUID: uid {number}")
                number += 1
            assert found[name] == text.split("\n")
            used.add(ordinal)
            continue
        kind = identity.LIBRARY if name in records else name
        for change in _changes(json.loads(text), found[name], kind):
            rule = _explaining(kind, change)
            assert rule is not None, f"{name}: {change} is normalized without a rule and a reason"
            assert kind in rule.where
            used.add(rule)
            for position, want in enumerate(rule.path):
                if isinstance(want, tuple):
                    reached.setdefault((rule, position), set()).add(change[position])
    # Every rule normalized something here, at every key it names. A new rule, or a new key
    # of one, needs a job that shows what it is for.
    assert used == set(identity.RUN_DEPENDENT)
    several = {
        (rule, position): set(want)
        for rule in identity.RUN_DEPENDENT
        for position, want in enumerate(rule.path)
        if isinstance(want, tuple)
    }
    assert reached == several


def test_the_module_names_no_architecture_and_writes_nothing(built, tmp_path):
    source = Path(identity.__file__).read_text(encoding="utf-8")
    assert not re.search(r"gfx\d", source)
    # A view and a comparison leave a job as they found it, byte for byte and mode for mode.
    job = _edited(built(3, pool=2), tmp_path / "job")

    def state():
        paths = sorted(job.rglob("*"))
        return [
            (str(path), path.stat().st_mode, path.stat().st_mtime_ns)
            + ((_sha(path),) if path.is_file() else ())
            for path in [job, *paths]
        ]

    before = state()
    assert identity.compare(job, built(1))["identical"] is True
    assert identity.main([str(job), "--view"]) == 0
    assert state() == before


# --- the command line --------------------------------------------------------------------------


def test_the_command_line_compares_two_jobs_or_prints_the_digest_of_one(built, tmp_path, capsys):
    one, other = built(1), built(3)
    digest = identity.digest(identity.view(one))
    assert identity.main([str(one), str(other)]) == 0
    assert capsys.readouterr().out == f"identical: {digest}\nguard policy: equal\n"
    assert identity.main([str(one)]) == 0
    assert capsys.readouterr().out == f"{digest}\n"
    assert identity.main([str(one), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"digest": digest, "time_limited": []}
    assert identity.main([str(one), "--view"]) == 0
    assert json.loads(capsys.readouterr().out) == identity.view(one)
    changed = _edited(one, tmp_path / "changed", _kernel_parameter)
    assert identity.main([str(one), str(changed)]) == 1
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith(f"different: {digest} ") and len(printed) == 3
    assert printed[2] == "guard policy: equal"
    line = r"'- \{SolutionUID: uid 4, a: \d+, b: \d+\}'"
    assert re.fullmatch(rf"  {re.escape(LOGIC)} \(b NT\): line 3: {line} \| {line}", printed[1])
    assert identity.main([str(one), str(changed), "--json"]) == 1
    assert json.loads(capsys.readouterr().out) == identity.compare(one, changed)
    with pytest.raises(SystemExit) as stopped:  # a usage error, as argparse reports one
        identity.main([str(one), str(changed), "--view"])
    assert stopped.value.code == 2 and "--view takes one job" in capsys.readouterr().err


# --- jobs written with earlier names -----------------------------------------------------------


def _stating(name, settings):
    """An edit of a job whose request stated what every kernel has to have, under ``name``.
    The MCP server seals it in the scope, which ``scope.json`` and the freeze hold too, and
    in the effective request."""

    def edit(root, job):
        stated = {"arch": harness.ARCH, name: settings}
        job["scope"]["constraints"] = stated
        job["effective_request"] = {"constraints": stated, name: settings}
        _rewrite(root / identity.SCOPE, lambda scope: scope.update(constraints=stated))

    return edit


def test_a_job_that_sealed_its_request_under_the_earlier_names_is_the_same_build(built, tmp_path):
    today = {"kernel_parameters": {"StreamK": 3}, "epilogue": ["bias"]}
    earlier = {"in_process": {"StreamK": 3}, "post_selection": ["bias"]}
    new = _edited(built(1), tmp_path / "new" / "job", _stating("required_settings", today))
    old = _edited(built(1), tmp_path / "old" / "job", _stating("always_on", earlier))
    # As written, each of its three copies of the scope holds the earlier names.
    written = {"arch": harness.ARCH, "always_on": earlier}
    assert json.loads((old / identity.SCOPE).read_text())["constraints"] == written
    for name in (JOB, FROZEN):
        assert json.loads((old / name).read_text())["scope"]["constraints"] == written
    result = identity.compare(new, old)
    assert result["identical"] is True and result["differences"] == []
    found = identity.view(old)
    stated = {"arch": harness.ARCH, "required_settings": today}
    assert found[identity.SCOPE]["constraints"] == stated
    assert found[JOB]["scope"]["constraints"] == found[FROZEN]["scope"]["constraints"] == stated
    assert found[JOB]["effective_request"] == {"constraints": stated, "required_settings": today}
    # Other settings are another build, under either name.
    other = _stating("always_on", dict(earlier, post_selection=[]))
    changed = identity.compare(new, _edited(built(1), tmp_path / "other" / "job", other))
    assert changed["identical"] is False
    assert {(item["file"], item["path"]) for item in changed["differences"]} == {
        (name, f"{place}.required_settings.epilogue[0]")
        for name, place in (
            (identity.SCOPE, "constraints"),
            (FROZEN, "scope.constraints"),
            (JOB, "scope.constraints"),
            (JOB, "effective_request"),
            (JOB, "effective_request.constraints"),
        )
    }


def test_a_job_written_with_the_earlier_names_is_the_same_build(built, tmp_path):
    """Every sealed document of a job written under the earlier names of the file-read audit
    (``fakes.freeze_earlier_names``). Its view is that of the job under today's names."""
    job = built(3, pool=2)
    old = tmp_path / "earlier" / "job"
    shutil.copytree(job, old, symlinks=True)
    fakes.freeze_earlier_names(old)
    assert freeze.verify(old)["status"] == "verified"
    # The job record, a library record, every audit and the freeze record, as written.
    record = json.loads((old / JOB).read_text())
    assert record["library_free"]["all_library_free"] is True and "file_read_audit" not in record
    assert {row["library_free"] for row in record["libraries"]} == {True}
    assert record["provenance"]["server"]["library_free"] is True
    library = json.loads((old / FIRST).read_text())
    section = library["library_free_audit"]
    assert section["library_free"] is True and "file_read_audit" not in library
    assert [row["audit"]["library_free"] for row in section["helpers"]] == [True, True]
    audits = [json.loads(path.read_text()) for path in sorted((old / "audit").glob("*.json"))]
    assert len(audits) == 8 * 3 and all(audit["library_free"] is True for audit in audits)
    assert {audit["schema"] for audit in audits} == {"kintsugi.library-free-audit/1"}
    assert not [audit for audit in audits if "clean" in audit]
    assert json.loads((old / FROZEN).read_text())["provenance"]["server"]["library_free"] is True

    result = identity.compare(job, old)
    assert result["identical"] is True and result["differences"] == []
    assert result["guard_policy"] == {"equal": True, "differences": []}
    seen = identity.view(old)
    assert seen == identity.view(job)
    assert seen[FIRST]["file_read_audit"]["clean"] is True
    assert seen[JOB]["file_read_audit"]["all_clean"] is True
    assert identity.guard_policy(old) == identity.guard_policy(job)

    # An earlier audit that is not clean is refused as today's is, both a worker's own audit
    # and what a helper told its library.
    def unclean(root, job):
        name = f"{harness.REFUSE_ALL}_NN.json"
        _rewrite(root / "audit" / name, lambda audit: audit.update(clean=False))

    def unclean_summary(root, job):
        def change(record):
            record["file_read_audit"]["helpers"][0]["audit"]["clean"] = False

        _rewrite(root / FAILED, change)

    for name, edit, why in (
        ("unclean", unclean, "its file-read audit is not sealed, clean and its own"),
        ("summary", unclean_summary, "helper 1 reported an audit that is not clean"),
    ):
        changed = _edited(job, tmp_path / name, edit)
        fakes.freeze_earlier_names(changed)
        assert freeze.verify(changed)["status"] == "verified"
        assert "file_read_audit" not in json.loads((changed / FAILED).read_text())
        with pytest.raises(ValueError, match=f"{FAILED}: {why}"):
            identity.view(changed)
