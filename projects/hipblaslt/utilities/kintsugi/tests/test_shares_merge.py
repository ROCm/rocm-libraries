# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A job built as shares and merged (``shares.py``) is the job one host builds.

Each share is built by ``driver.build_all`` in this process, with the stub generator and real
library processes (``parallel_harness``) or the CPU fakes, as a build on its own host would
build it; the merge then makes the job.
"""

import ast
import contextlib
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import sys
import types
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import (
    always_on,
    attest,
    budget,
    coverage,
    driver,
    freeze,
    guard,
    helpers,
    provenance,
    scoring,
    shares,
)

from . import parallel_harness as harness
from . import test_forms as forms
from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_zeroshot import needs_scorer

LABELS = ("a", harness.REFUSE_ALL, "b")  # 12 libraries; every "refused" one fails
HOST = {
    "toolchain": {"status": "ok", "sha256": "1" * 64, "fp8_encodings": ["ocp"]},
    "compiler": {"name": "the-compiler", "sha256": "2" * 64},
    "hip": "7.0.0",
    "generator": "3" * 64,
    "resources": "8" * 64,
    "sources": "4" * 64,
    "package": "5" * 64,
    "scorer": "6" * 64,
    "scorer_executable": "9" * 64,
    "profile": "7" * 64,
    "python": "3.12.0",
    "numpy": "2.0.0",
    "scipy": "1.14.0",
    "yaml": {"version": "6.0", "libyaml": True},
    "cpu": "stub cpu",
    "settings": {},
    "guard": {"deny_paths": [], "logic_root": None},
}
GUARDED = {"status": "guarded", "violations": 0}


@contextlib.contextmanager
def _within(seconds):
    """Fail, instead of waiting for ever, if what runs inside has not ended in time. A
    reader that waits for a pipe would hold the test up."""

    def late(signum, frame):
        raise TimeoutError(f"not done within {seconds} s")

    before = signal.signal(signal.SIGALRM, late)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


def _host(monkeypatch, **parts):
    """Make this process the host ``HOST`` with ``parts`` changed."""
    found = json.loads(json.dumps(dict(HOST, **parts)))
    monkeypatch.setattr(shares, "fingerprint", lambda arch, job=None: dict(found))


@pytest.fixture(autouse=True)
def no_coverage_cache(monkeypatch):
    """No test here starts with a coverage cache, whatever the environment or an earlier
    test of this process set, because a share and a merge refuse one."""
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", True)


def _worker(arch, label, layout, out_dir, deny, options):
    """``harness.worker`` whose library states the pins and attachments it was given, as a
    library of the real generator does (the stub takes them and leaves them out)."""

    def synthesize(*arguments, **given):
        made = harness.synthesize(*arguments, **given)
        made["required_settings"] = always_on.parse(given.get("always_on")).as_dict()
        return made

    harness.synth.synthesize = synthesize
    return harness.REAL_WORKER(arch, label, layout, out_dir, deny, options)


@pytest.fixture
def stub(monkeypatch):
    """The stub generator over LABELS, in real library processes, on the host ``HOST``."""
    harness.install(monkeypatch, LABELS)
    monkeypatch.setattr(driver, "_worker", _worker)
    _host(monkeypatch)


def _session(part, violations=0):
    """Leave in the share's directory the audit the guard of its command writes there
    (``driver.main``) after it refused ``violations`` reads, and return what the command
    then says of it."""
    rules = driver._guard(part.job, [], None, stage=part.root)
    rules.violations = [
        {"event": "open", "path": f"/another-job/{number}.yaml", "reason": "denied"}
        for number in range(violations)
    ]
    return {
        "sha256": rules.write(part.root / shares.AUDIT),
        "violations": violations,
        "clean": not violations,
    }


def _share(job, share, of, arch=harness.ARCH, violations=0, guarded=True, **request):
    """Build one share of ``job`` as its own build does; its attempt and what it says.
    With ``guarded`` its command ran under a session guard, which refused ``violations``
    reads and left its audit in the share's directory; else it is a build under no guard."""
    part = shares.Share(job, share, of)
    part.reserve()
    driver.build_all(arch, job, workers=2, progress=lambda _: None, shares=part, **request)
    return part, part.finish(_session(part, violations) if guarded else None)


def _merge(job, of, arch=harness.ARCH, mixed_cpus=False, **request):
    merge = shares.Merge(job, of, mixed_cpus=mixed_cpus)
    return driver.build_all(
        arch,
        job,
        workers=2,
        progress=lambda _: None,
        attestation=lambda: dict(GUARDED),
        shares=merge,
        **request,
    )


def _comparable(result):
    """``harness.comparable`` of a job without what only a merged one has, the ``shards``
    section of its record."""
    found = harness.comparable(result, across_workers=True)
    found["result"].pop("shards", None)
    found["zero-shot-job.json"].pop("shards", None)
    return found


def _outcome(part):
    return json.loads((part.root / shares.OUTCOME).read_text())


def _in(part, name):
    """The name, in the share's directory, of the file ``name`` of the job."""
    return f"{shares.TREE}/{part.job.name}/{name}"


def _record(part, library):
    """The record of a library of a share's outcome, as its worker returned it."""
    return coverage._decode(json.loads((part.root / library["record"]).read_text()))


def _special(path, arch=harness.ARCH):
    """The names on the way up from ``path`` that the generator's logic check reads. They are
    an ``Experimental`` component, and the first one that is the architecture's or a chip
    id's directory (``tensilelite/logic/run.py``, ``valid_chip_id.py``)."""
    parts = Path(path).parts[:-1]
    chip = re.compile(rf"{re.escape(arch)}(_(id)?[0-9a-fA-F]+)?")
    return "Experimental" in parts, next((p for p in reversed(parts) if chip.fullmatch(p)), None)


def _staged(fake, edit=None):
    """A fake worker as one that honours its stage, the way ``driver._worker`` does. It
    writes under the stage and names the job's paths. Its record states the settings it was
    given, and its audit the roots of its guard, as those of a real library do. ``edit``
    changes the record before it is written."""

    def run(arch, label, layout, out_dir, deny, options):
        stage = options.get("stage")
        if not stage:
            return fake(arch, label, layout, out_dir, deny, options)
        plain = {name: value for name, value in options.items() if name != "stage"}
        record = fake(arch, label, layout, stage, deny, plain)
        written = record.pop("written")
        record = driver._renamed(record, str(Path(stage)), str(out_dir))
        record.update(
            arch=arch, required_settings=always_on.parse(options.get("always_on")).as_dict()
        )
        form, plan = options.get("form"), options.get("mx")
        if form:
            names = (("name", "name"), ("class", "cls"), ("fields", "fields"), ("pins", "pins"))
            record["form"] = {theirs: form[mine] for theirs, mine in names}
        if plan:
            record["mx"] = {key: plan.get(key) for key in ("case", "problem", "pins", "lattice")}
        if "profile" in options:
            profile = json.dumps(options["profile"], sort_keys=True).encode()
            record["scorer_profile_sha256"] = hashlib.sha256(profile).hexdigest()
        if edit:
            edit(record)
        stem = f"{driver.slug(label)}_{driver._tag(layout, plan)}"
        audit = json.loads(Path(stage, "audit", f"{stem}.json").read_text())
        # As the guard of a library of a share writes it, having denied the job and named
        # the tree it allowed as the job.
        audit["schema"] = shares.GUARD_AUDIT
        audit["denied_roots"] = sorted({*audit["denied_roots"], str(out_dir)})
        audit["allowed_roots"] = [str(out_dir)]
        files = {
            f"audit/{stem}.json": json.dumps(audit).encode(),
            f"{driver.slug(label)}/record_{driver._tag(layout, plan)}.json": (
                json.dumps(record, indent=1, default=str) + "\n"
            ).encode(),
        }
        for name, data in files.items():
            Path(stage, name).write_bytes(data)
            written[name] = hashlib.sha256(data).hexdigest()
        return dict(record, written=written)

    return run


# --- the job of one host ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "count, name", [(1, "job"), (2, "Experimental"), (3, f"{harness.ARCH}_id1a2b")]
)
def test_shares_and_their_merge_make_the_job_of_one_host(tmp_path, stub, count, name):
    single = harness.build(tmp_path / "single" / name, 12)
    job = tmp_path / "merged" / name
    parts = [_share(job, share, count) for share in range(1, count + 1)]
    # Each share holds every count-th library of the plan, and wrote into its own directory
    # only, so the job is not there before the merge makes it.
    for share, (part, said) in enumerate(parts, 1):
        outcome = _outcome(part)
        tasks = [library["task"] for library in outcome["libraries"]]
        assert tasks == list(range(share - 1, 12, count)) and said["libraries"] == len(tasks)
        assert part.root.parent == tmp_path / "merged" / f"{name}.shares" / f"{share}-of-{count}"
        # The outcome lists every file the share's directory held when it was written (the
        # marks the stub leaves and the session audit too) and marks the libraries' own.
        there = {p.relative_to(part.root).as_posix() for p in part.root.rglob("*") if p.is_file()}
        assert set(outcome["files"]) == there - {shares.OUTCOME}
        assert {n for n, entry in outcome["files"].items() if entry["published"]} == {
            _in(part, written)
            for library in outcome["libraries"]
            for written in _record(part, library)["written"]
        }
        # The outcome holds no record. Each is a file of the share, listed like the rest.
        assert [library["record"] for library in outcome["libraries"]] == [
            f"{shares.RECORDS}/{task}.json" for task in tasks
        ]
        assert {shares.AUDIT, *(library["record"] for library in outcome["libraries"])} < {
            n for n, entry in outcome["files"].items() if not entry["published"]
        }
        # A library is staged under the job's own name, so what the generator's logic check
        # reads of the names above a file is what it reads in a build on one host.
        for staged in part.tree.rglob("*.yaml"):
            final = job / staged.relative_to(part.tree)
            assert _special(staged) == _special(final) == _special(single["out_dir"] + "/a/x.yaml")
    assert [path.name for path in (tmp_path / "merged").iterdir()] == [f"{name}.shares"]
    result = _merge(job, count)
    assert _comparable(result) == _comparable(single)
    assert result["verdict"] == single["verdict"]
    assert freeze.verify(job)["status"] == "verified"
    # The job says which attempt of each share it was made from, and of its host and its
    # session what their own files hold, the digest of the host's name and the audit's count.
    said = result["shards"]
    assert (said["schema"], said["shares"], said["mixed_cpus"]) == (shares.SCHEMA, count, False)
    assert len(said["fingerprint_sha256"]) == 64 and "fingerprint" not in said
    host = platform.node()
    for (part, done), listed in zip(parts, said["parts"]):
        assert (listed["nonce"], listed["outcome_sha256"]) == (part.nonce, done["outcome_sha256"])
        assert _outcome(part)["host"] == (host or None)
        assert listed["host_sha256"] == (
            hashlib.sha256(host.encode()).hexdigest() if host else None
        )
        audit = hashlib.sha256((part.root / shares.AUDIT).read_bytes()).hexdigest()
        assert listed["session"] == {"sha256": audit, "violations": 0, "clean": True}
        assert (listed["complete"], listed["passed_over"]) == (1, [])
        assert listed["cpu_sha256"] == hashlib.sha256(HOST["cpu"].encode()).hexdigest()
    assert sum(listed["libraries"] for listed in said["parts"]) == 12
    # What the freeze seals of the shares names no host, no directory and no CPU, only digests.
    sealed = json.dumps(json.loads((job / "zero-shot-job.json").read_text())["shards"])
    assert str(tmp_path) not in sealed and "host" not in set(said["parts"][0]) - {"host_sha256"}
    assert (not host or host not in sealed) and HOST["cpu"] not in sealed
    # The audits of the merged job read as those of the job of one host. They name the
    # job's own paths, and no path of a share's attempt.
    opened = []
    for audit in sorted((job / "audit").glob("*.json")):
        text = audit.read_text()
        document = json.loads(text)
        other = json.loads((Path(single["out_dir"]) / "audit" / audit.name).read_text())
        assert set(document) == set(other)
        assert document["allowed_roots"] == sorted(
            root.replace(single["out_dir"], str(job)) for root in other["allowed_roots"]
        )
        assert not any(str(part.root) in text for part, _ in parts)
        assert not any(path.startswith(str(shares.home(job))) for path in document["paths"])
        opened += [path for path in document["paths"] if path.startswith(str(job) + os.sep)]
    assert opened  # what a library opened of its own files, as the job has them
    # Nothing of the shares is in the job, and the shares are as they were.
    assert not (job / "shards").exists() and not list(job.glob("*.shares"))
    assert all((part.root / shares.OUTCOME).is_file() for part, _ in parts)


@needs_generator
def test_the_merge_builds_the_late_forms_as_one_host_does(tmp_path, monkeypatch):
    """Synthesis drops the epilogue two forms were left to, so a build on one host plans them
    again after its first libraries and builds each a library of its own. The shares build
    the first libraries, and the merge builds the late ones."""
    names = ("Activation", "UseBias=1", "OutputAmaxD")
    rows = [forms.scoped(forms.F16, name) for name in names]
    monkeypatch.setattr(fakes.Pool, "worker", fakes.Pool.worker)  # put back as it was, after
    forms.install(monkeypatch, rows, epilogue=False)
    _host(monkeypatch)
    single = forms.build(tmp_path, "single", variants=["epilogue", "amax"])
    monkeypatch.setattr(fakes.Pool, "worker", _staged(fakes.Pool.worker))
    job = tmp_path / "job"
    request = {"variants": ["epilogue", "amax"]}
    for share in (1, 2):
        _share(job, share, 2, arch=forms.ARCH, **request)
    result = _merge(job, 2, arch=forms.ARCH, **request)

    def view(found):
        root = Path(found["out_dir"])
        return {
            "libraries": [
                (lib["type"], lib["layout"], lib["outcome"]) for lib in found["libraries"]
            ],
            "forms": found["coverage"]["forms"],
            "verdict": found["verdict"],
            "written": sorted(found["written"]),
            "files": sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()),
        }

    assert view(result) == view(single)
    late = [lib["type"] for lib in result["libraries"] if lib["layout"] == "TN"][2:]
    assert sorted(late) == [f"{forms.F16}+Activation", f"{forms.F16}+UseBias=1"]
    assert sum(listed["libraries"] for listed in result["shards"]["parts"]) == 3  # the first pass
    assert (
        freeze.verify(job)["status"] == freeze.verify(tmp_path / "single")["status"] == "verified"
    )


# --- what is refused, and what a share that died costs ---------------------------------------


def test_a_job_is_merged_only_from_whole_shares_of_its_own_plan(tmp_path, stub, monkeypatch):
    job = tmp_path / "merged" / "job"
    first, _ = _share(job, 1, 2)

    def refused(why, **settings):
        with pytest.raises(shares.ShareError, match=why):
            _merge(job, 2, **settings)
        assert not job.exists()  # nothing was created

    # A share that was never built, and one whose build died. A directory without an outcome
    # is never read.
    refused(r"build again share 2 \(no complete attempt\) of 2")
    died = shares.Share(job, 2, 2)
    died.reserve()
    died.tree.mkdir(parents=True)
    (died.tree / "left-by-a-killed-build.yaml").write_text("Solutions: []\n")
    refused(r"build again share 2 \(no complete attempt\) of 2")
    # A share of another plan, and one built by a host that differs.
    other, _ = _share(job, 2, 2, options={"seed": 7})
    refused(f"share 2 \\({other.nonce}: its outcome is of another plan, job or share\\)")
    # The same share with this plan's digest written into its outcome. Its records still
    # say how they were built, and that is not what this plan gives its workers.
    relabelled = _outcome(other)
    relabelled["plan"] = _outcome(first)["plan"]
    (other.root / shares.OUTCOME).write_text(json.dumps(relabelled))
    refused("its record states other search settings than the plan gave its worker")
    _host(monkeypatch, cpu="another cpu", numpy="1.26.0")
    elsewhere, _ = _share(job, 2, 2)
    _host(monkeypatch)
    refused("it was built by a host that differs in cpu, numpy")
    refused("it was built by a host that differs in numpy", mixed_cpus=True)
    # A share built under no session guard is merged, and the verdict says what is missing;
    # one whose file changed after its outcome was written is not.
    good, _ = _share(job, 2, 2, guarded=False)
    logic = next(first.tree.rglob("*.yaml"))
    kept = logic.read_bytes()
    logic.write_bytes(kept + b"# changed\n")
    name = _in(first, logic.relative_to(first.tree).as_posix())
    refused(f"share 1 \\({first.nonce}: {name} is not the bytes its outcome states\\)")
    logic.write_bytes(kept)
    # Nor is one that holds a file its outcome does not list, of any kind and anywhere in
    # it, or lacks one it lists, because the share is what it was when its outcome was written.
    for more in ("tree/more.yaml", _in(first, f"{logic.parent.name}/record_more.json"), "more.txt"):
        (first.root / more).write_text("a: 1\n")
        refused(f"share 1 \\({first.nonce}: {more} is in the share, and its outcome does not")
        (first.root / more).unlink()
    logic.rename(tmp_path / "away")
    refused(f"{name} is listed in its outcome and is not in the share")
    (tmp_path / "away").rename(logic)
    # Nor one a file of which has a second name, in another attempt or anywhere, because it
    # is not that share's alone. A second name of the outcome itself inside the share, which
    # its writer leaves if it is killed before it removes the name it wrote under, is the
    # outcome.
    for held in (logic, first.root / shares.OUTCOME):
        os.link(held, tmp_path / "another-name")
        refused(f"share 1 \\({first.nonce}: .*(has another name|has a name outside the share)")
        (tmp_path / "another-name").unlink()
    os.link(first.root / shares.OUTCOME, first.root / "tmp-of-the-outcome")
    # What lies beside the attempts without the name of one (a copy made by hand) is no
    # attempt. It is not read and not counted, and its name is not sealed.
    shutil.copytree(good.root, good.root.parent / "a-copy-by-hand")
    notes = []
    result = driver.build_all(
        harness.ARCH,
        job,
        workers=2,
        progress=notes.append,
        attestation=lambda: dict(GUARDED),
        shares=shares.Merge(job, 2),
    )
    assert freeze.verify(job)["status"] == "verified"
    listed = result["shards"]["parts"][1]
    assert listed["nonce"] == good.nonce and listed["complete"] == 3
    before = sorted(part.nonce for part in (other, elsewhere) if part.nonce < good.nonce)
    assert listed["passed_over"] == [{"nonce": nonce} for nonce in before]
    # Why an attempt was passed over is told while the job is merged, and is not sealed.
    told = [note for note in notes if "is not taken" in note]
    assert len(told) == len(before) and all(
        f"attempt {nonce}" in " ".join(told) for nonce in before
    )
    assert any("share 2: 'a-copy-by-hand' is no attempt of a share" in note for note in notes)
    # A progress note starts with what it is about, not with the name of the kind of build.
    assert all(note.startswith("share 2: ") for note in told)
    assert not any(note.startswith("zero-shot") for note in notes)
    assert "a-copy-by-hand" not in json.dumps(result["shards"])
    assert "file-read audit: share 2 states no session audit" in result["verdict"]["reasons"]
    assert not any("share 1" in reason for reason in result["verdict"]["reasons"])
    # A job is made once, so neither a merge nor a share is taken for a job that exists.
    sealed = {path: path.read_bytes() for path in job.rglob("*") if path.is_file()}
    with pytest.raises(shares.ShareError, match="exists: a job is made once"):
        shares.Merge(job, 2)
    with pytest.raises(shares.ShareError, match="exists"):
        shares.Share(job, 1, 2).reserve()
    assert {path: path.read_bytes() for path in job.rglob("*") if path.is_file()} == sealed


def test_an_outcome_is_held_to_the_files_such_a_library_writes(tmp_path, stub):
    """One complete share, and its outcome rewritten to state one thing no share of this
    plan states. Each time the merge names the share with the reason and creates nothing."""
    job = tmp_path / "job"
    part, _ = _share(job, 1, 1)
    path = part.root / shares.OUTCOME
    kept = json.loads(path.read_bytes())
    logic = next(
        n for n, row in enumerate(kept["libraries"]) if _record(part, row).get("logic_file")
    )
    copy = part.root / kept["libraries"][logic]["record"]  # the record of that library
    original = copy.read_bytes()
    name = next(n for n in _record(part, kept["libraries"][logic])["written"] if "/record_" in n)

    stored = part.tree / name  # the record file that library wrote
    audit = next(n for n in _record(part, kept["libraries"][logic])["written"] if "audit/" in n)
    files = {file: file.read_bytes() for file in (stored, part.tree / audit)}

    def refused(why, change=None, text=None, raw=None, along=False):
        """Change the outcome and that library's record (``change(outcome, record)``, in
        place, or a record it returns in place of it), or write ``text`` as the outcome or
        ``raw`` as the record's file; every digest the outcome lists agrees again. With
        ``along`` the record file the library wrote is rewritten too, and every digest of
        it, so the record is whole, and says something else."""
        outcome = json.loads(json.dumps(kept))
        record = coverage._decode(json.loads(original))
        other = change(outcome, record) if change else None
        final = record if other is None else other
        if along:
            body = {key: value for key, value in final.items() if key != "written"}
            file = (json.dumps(body, indent=1, default=str) + "\n").encode()
            stored.write_bytes(file)
            final["written"][name] = hashlib.sha256(file).hexdigest()
            outcome["files"][_in(part, name)]["sha256"] = final["written"][name]
        data = raw or json.dumps(coverage._encode(final)).encode()
        copy.write_bytes(data)
        listed = outcome.get("files", {}).get(kept["libraries"][logic]["record"])
        if isinstance(listed, dict):
            listed["sha256"] = hashlib.sha256(data).hexdigest()
        path.write_text(json.dumps(outcome) if text is None else text)
        with pytest.raises(shares.ShareError, match=f"build again share 1 .*{why}"):
            _merge(job, 1)
        assert not job.exists()
        copy.write_bytes(original)
        for file, content in files.items():
            file.write_bytes(content)

    def audited(why, edit):
        """Rewrite the audit of that library (``edit(document)``), and bring along the
        record, the record file and every digest of the three."""

        def change(outcome, record):
            document = json.loads(files[part.tree / audit])
            edit(document)
            data = json.dumps(document).encode()
            (part.tree / audit).write_bytes(data)
            record["written"][audit] = hashlib.sha256(data).hexdigest()
            outcome["files"][_in(part, audit)]["sha256"] = record["written"][audit]

        refused(why, change, along=True)

    refused("its outcome is not one JSON object", text="[1, 2")
    refused("a key is given twice", text='{"share": 1, "share": 1}')
    refused("of another plan, job or share", text="[]")
    refused("of another plan, job or share", lambda o, r: o.update(share=2))
    refused("of another plan, job or share", lambda o, r: o.update(plan="0" * 64))
    refused(
        f"it was built for the job '{tmp_path}/other': every host must resolve the job to one "
        f"path, and this one resolves it to {job}",
        lambda o, r: o.update(job=str(tmp_path / "other")),
    )
    refused("built by a host that differs in compiler", lambda o, r: o.update(fingerprint=None))
    refused("exactly the libraries of its share", lambda o, r: o["libraries"].pop() and None)
    refused("exactly the libraries of its share", lambda o, r: o.update(libraries={"task": 0}))
    refused(
        "exactly the libraries of its share",
        lambda o, r: o["libraries"][logic].update(record=f"{shares.RECORDS}/another.json"),
    )
    refused("is of another library", lambda o, r: r.update(type="another"))
    refused("is of another library", lambda o, r: [r])
    # The plan says which libraries are MX libraries. A record does not say it of itself.
    refused("is of another library", lambda o, r: r.update(mx_library=True))
    refused("is of another library", lambda o, r: r.update(mx={"case": "a b"}, mx_library=False))
    refused("the record of its library [0-9]+ cannot be read", raw=b"{no json")
    refused("the record of its library [0-9]+ cannot be read", raw=b'{"type": 1, "type": 1}')
    refused(
        "does not name the audit of its library in the job",
        lambda o, r: r["file_read_audit"].update(file=str(tmp_path / "audit.json")),
    )
    refused(
        "which is no logic file of its library",
        lambda o, r: r.update(logic_file=str(job / "elsewhere" / Path(r["logic_file"]).name)),
    )
    refused(
        "does not name exactly the files of its library",
        lambda o, r: r["written"].update({"more/more.yaml": "0" * 64}),
    )
    refused("states no sha256 for a file it names", lambda o, r: r["written"].update({name: "0"}))
    refused("its record is not the record file it wrote", lambda o, r: r.update(more="said"))
    # A record that is whole (the record file and every digest say the same) is held to
    # the plan. Every setting the plan gave its worker is stated by it, and is the plan's.
    left_out = "its record leaves out its"
    refused(f"{left_out} architecture", lambda o, r: r.pop("arch") and None, along=True)
    refused(f"{left_out} search settings", lambda o, r: r.pop("search") and None, along=True)
    refused(
        f"{left_out} pins and attachments",
        lambda o, r: r.pop("required_settings") and None,
        along=True,
    )
    other = "than the plan gave its worker"
    refused(f"states another architecture {other}", lambda o, r: r.update(arch="x"), along=True)
    refused(
        f"states other search settings {other}",
        lambda o, r: r["search"].pop("offspring") and None,
        along=True,
    )
    refused(
        f"states other pins or attachments {other}",
        lambda o, r: r["required_settings"].update(kernel_parameters={"StreamK": 3}),
        along=True,
    )
    refused(
        "states a form, and the plan gave its worker none",
        lambda o, r: r.update(form={"name": "more"}),
        along=True,
    )
    # What the build reads of a record is read, as the kind it reads it as, before anything
    # is made. The cases are a text where it reads an object, and an object where it reads
    # a list of them.
    unread = "is not one the build can read"
    refused(unread, lambda o, r: r.update(search_space="none"), along=True)
    refused(unread, lambda o, r: r.update(selection_check="passed"), along=True)
    refused(unread, lambda o, r: r.update(kernels={"solution_uid": "one"}), along=True)
    refused(
        unread, lambda o, r: r.update(search_space={"parameters": {"a": "searched"}}), along=True
    )
    # What a record says of its audit is what the audit holds, and the audit is the audit
    # of a guard of this share's libraries, of its schema and with those roots.
    mine = "its audit is not the one its record is of"
    refused(mine, lambda o, r: r["file_read_audit"].update(violations=7), along=True)
    refused(mine, lambda o, r: r["file_read_audit"].update(distinct_paths=-1), along=True)
    refused(mine, lambda o, r: r["file_read_audit"].update(pid=True), along=True)
    audited(mine, lambda d: d.update(pid=d["pid"] + 1))
    audited(mine, lambda d: d.update(violations=[{"path": "/x"}], clean=False))
    no_audit = "is no audit of a guard"
    audited(no_audit, lambda d: d.pop("schema"))
    audited(no_audit, lambda d: d.update(violations=[{"path": "/x"}]))
    audited(no_audit, lambda d: d.update(child_processes=[{"pid": 1, "violations": 2}]))
    audited(no_audit, lambda d: d.update(allowed_roots=str(part.tree)))
    no_guard = "is of no guard of this share's libraries"
    audited(no_guard, lambda d: d.update(allowed_roots=[str(tmp_path)]))
    audited(no_guard, lambda d: d["denied_roots"].remove(str(job)))
    # A row without the files a worker reports is taken only as the row a build writes for
    # a library whose worker died. It is not taken as one that names a file to read, or as
    # one whose library was written all the same.
    died = {"type": None, "layout": None, "outcome": "failed", "error": "worker: Dead: gone"}

    def row(o, r, **more):
        return dict(died, type=r["type"], layout=r["layout"], **more)

    worker = "names no files and is not the row of a library whose worker died"
    refused(worker, lambda o, r: r.pop("written") and None)
    refused(worker, lambda o, r: row(o, r, logic_file=str(tmp_path / "a-pipe"), outcome="built"))
    refused(worker, lambda o, r: row(o, r, file_read_audit={"clean": True}))
    refused(worker, lambda o, r: row(o, r, error="it says"))
    refused("does not mark exactly the files its records name", row)
    # What a share says of its session is held to its session audit, never taken for it.
    session = "its outcome's word of its session is not what its session audit holds"
    refused(session, lambda o, r: o.update(session={"sha256": None}))
    refused(session, lambda o, r: o["session"].update(sha256="0" * 64))
    refused(session, lambda o, r: o["session"].update(violations=3, clean=False))
    # The earlier key of a share's session is read as the current one, never beside it.
    refused(session, lambda o, r: o["session"].update(library_free=o["session"]["clean"]))
    refused("does not list the files of the share", lambda o, r: o.pop("files") and None)
    refused("does not list the files of the share", lambda o, r: o["files"].update(more="0" * 64))
    refused(
        f"{re.escape(_in(part, name))} is not in the share as its record names it",
        lambda o, r: o["files"][_in(part, name)].update(published=False),
    )
    refused(
        "does not mark exactly the files its records name",
        lambda o, r: o["files"][shares.AUDIT].update(published=True),
    )
    # A file that is a link, or under a link, is not a file of the share.
    path.write_text(json.dumps(kept))
    file = part.tree / name
    (tmp_path / "kept").write_bytes(file.read_bytes())
    file.unlink()
    file.symlink_to(tmp_path / "kept")
    with pytest.raises(shares.ShareError, match=f"{name} cannot be read"):
        _merge(job, 1)
    file.unlink()
    file.write_bytes((tmp_path / "kept").read_bytes())
    file.parent.rename(tmp_path / "moved")
    file.parent.symlink_to(tmp_path / "moved")
    with pytest.raises(shares.ShareError, match="is in the share, and its outcome does not list"):
        _merge(job, 1)
    file.parent.unlink()
    (tmp_path / "moved").rename(file.parent)
    # A pipe in place of a file keeps no merge waiting, and an attempt is its own directory.
    file.unlink()
    os.mkfifo(file)
    with _within(120), pytest.raises(shares.ShareError, match=f"{name} is not a file"):
        _merge(job, 1)
    file.unlink()
    file.write_bytes((tmp_path / "kept").read_bytes())
    part.root.rename(tmp_path / "attempt")
    part.root.symlink_to(tmp_path / "attempt")
    with pytest.raises(shares.ShareError, match=r"build again share 1 \(no complete attempt"):
        _merge(job, 1)  # a link is no attempt, so nothing is read through it
    part.root.unlink()
    (tmp_path / "attempt").rename(part.root)
    # Nor is the place of a share's attempts, or of a job's shares, a link to elsewhere.
    # Nothing is read through one, and no share is made through one.
    for place in (part.root.parent, shares.home(job)):
        place.rename(tmp_path / "elsewhere")
        place.symlink_to(tmp_path / "elsewhere")
        with pytest.raises(shares.ShareError, match=r"build again share 1 \(no complete attempt"):
            _merge(job, 1)
        with pytest.raises(shares.ShareError, match="no directory of the share can be made"):
            shares.Share(job, 1, 1).reserve()
        place.unlink()
        (tmp_path / "elsewhere").rename(place)
    # As it was, the share is taken; what it says of its host is kept only if it is a name.
    kept["host"] = ["no", "name"]
    path.write_text(json.dumps(kept))
    assert not job.exists()
    result = _merge(job, 1)
    assert result["shards"]["parts"][0]["host_sha256"] is None
    assert freeze.verify(job)["status"] == "verified"


def test_an_audit_is_the_audit_of_the_library_its_record_names(tmp_path, stub):
    """The audits of two libraries change places, and the outcome is rewritten to list
    them so. Every digest agrees, and each audit is of another process than its record
    names. And a share whose session refused a read cannot be said to be clean."""
    job = tmp_path / "job"
    part, _ = _share(job, 1, 1, violations=1)
    kept = (part.root / shares.OUTCOME).read_bytes()
    outcome = json.loads(kept)
    rows = outcome["libraries"][:2]
    records = [_record(part, row) for row in rows]
    names = [next(n for n in record["written"] if n.startswith("audit/")) for record in records]
    files = [part.tree / name for name in names] + [part.root / row["record"] for row in rows]
    data = [file.read_bytes() for file in files]

    def digest(content):
        return hashlib.sha256(content).hexdigest()

    for file, row, record, name, other in zip(files, rows, records, names, data[1::-1]):
        file.write_bytes(other)
        record["written"][name] = outcome["files"][_in(part, name)]["sha256"] = digest(other)
        copy = json.dumps(coverage._encode(record)).encode()
        (part.root / row["record"]).write_bytes(copy)
        outcome["files"][row["record"]]["sha256"] = digest(copy)
    (part.root / shares.OUTCOME).write_text(json.dumps(outcome))
    with pytest.raises(shares.ShareError, match="its audit is not the one its record is of"):
        _merge(job, 1)
    for file, mine in zip(files, data):
        file.write_bytes(mine)
    said = json.loads(kept)
    said["session"].update(violations=0, clean=True)
    (part.root / shares.OUTCOME).write_text(json.dumps(said))
    with pytest.raises(shares.ShareError, match="its outcome's word of its session is not"):
        _merge(job, 1)
    assert not job.exists()
    (part.root / shares.OUTCOME).write_bytes(kept)
    reasons = _merge(job, 1)["verdict"]["reasons"]
    assert "file-read audit: the session audit of share 1 recorded 1 violations" in reasons


def test_a_share_that_changes_under_the_merge_ends_it(tmp_path, stub, monkeypatch):
    """Checked whole, then changed before it is copied. Nothing enters the job with bytes
    its record does not state. The merge ends and says what to do; what it made is no job."""
    job = tmp_path / "job"
    part, _ = _share(job, 1, 1)
    logic = next(part.tree.rglob("*.yaml"))
    kept, make = logic.read_bytes(), shares.Merge.make

    def changed(self, how):
        make(self)
        how()

    for how in (lambda: logic.write_bytes(kept + b"# later\n"), logic.unlink):
        monkeypatch.setattr(shares.Merge, "make", lambda self, how=how: changed(self, how))
        name = logic.relative_to(part.tree).as_posix()
        said = f"{re.escape(name)} of share 1 changed while the job was merged: remove"
        with pytest.raises(shares.ShareError, match=said):
            _merge(job, 1)
        # What it made is taken for a job by nothing. It has no job record and is not
        # frozen, and neither a merge nor a share goes on in it.
        assert job.is_dir() and not (job / "zero-shot-job.json").exists()
        assert not (job / name).exists() and freeze.verify(job)["status"] == "not frozen"
        with pytest.raises(shares.ShareError, match="exists"):
            shares.Share(job, 1, 1).reserve()
        monkeypatch.setattr(shares.Merge, "make", make)
        logic.write_bytes(kept)
        with pytest.raises(shares.ShareError, match="exists: a job is made once"):
            _merge(job, 1)
        shutil.rmtree(job)
    assert freeze.verify(Path(_merge(job, 1)["out_dir"]))["status"] == "verified"


def test_a_file_no_library_reported_is_in_the_job_as_on_one_host(tmp_path, monkeypatch):
    """A library that fails after it wrote a logic file leaves the file, in no record. On
    one host it is in the job, and the freeze refuses the job for it. A share lists it like
    any other file, the merge puts it into the job, and the freeze gives the same answer."""
    fakes.install(monkeypatch, labels=("a", "b"))
    _host(monkeypatch)
    layout = list(coverage._MATRIX[harness.ARCH][0]["layouts"])[0]
    failed = fakes.worker(overrides={("b", layout): {"outcome": "failed", "logic_file": None}})

    def leaving(arch, label, layout, out_dir, deny, options):
        record = failed(arch, label, layout, out_dir, deny, options)
        if record["outcome"] == "failed":
            Path(out_dir, driver.slug(label), "left.yaml").write_text("Solutions: []\n")
        return record

    monkeypatch.setattr(fakes.Pool, "worker", leaving)
    single = driver.build_all(
        harness.ARCH, tmp_path / "single", progress=lambda _: None, attestation=lambda: GUARDED
    )
    assert single["freeze"]["status"] == "refused" and "b/left.yaml" in single["freeze"]["reason"]
    monkeypatch.setattr(fakes.Pool, "worker", _staged(leaving))
    job = tmp_path / "job"
    for share in (1, 2):
        _share(job, share, 2)
    result = _merge(job, 2)
    assert (job / "b" / "left.yaml").read_text() == "Solutions: []\n"
    assert result["freeze"] == single["freeze"] and result["verdict"] == single["verdict"]

    def held(root):
        return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*") if p.is_file())

    assert held(job) == held(tmp_path / "single")


def test_what_a_share_s_tree_may_hold_beside_its_libraries(tmp_path, monkeypatch):
    """A file no record names is one a library left, at the top of the tree, in the
    directory of one of the share's own libraries, or an audit of one. Anything else, and
    any name the build itself writes in the job, is refused before anything is made; so are
    two shares that would put a file, or a file and a directory, under one name."""
    fakes.install(monkeypatch, labels=("a", "b"))
    monkeypatch.setattr(fakes.Pool, "worker", _staged(fakes.Pool.worker))
    _host(monkeypatch)
    job = tmp_path / "job"
    parts = [_share(job, share, 2)[0] for share in (1, 2)]
    kept = [(part.root / shares.OUTCOME).read_bytes() for part in parts]

    def left(part, name, said=None):
        """Put the file ``name`` into the tree of ``part`` as its outcome lists it."""
        file = part.tree / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("left\n")
        outcome = _outcome(part)
        digest = hashlib.sha256(b"left\n").hexdigest()
        outcome["files"][_in(part, name)] = {"sha256": digest, "published": False}
        (part.root / shares.OUTCOME).write_text(json.dumps(outcome))
        if said is not None:
            with pytest.raises(shares.ShareError, match=said):
                _merge(job, 2)
            assert not job.exists()

    def as_it_was():
        for part, outcome in zip(parts, kept):
            (part.root / shares.OUTCOME).write_bytes(outcome)
            listed = json.loads(outcome)["files"]
            for file in sorted(part.tree.rglob("*"), reverse=True):
                if (
                    file.is_file()
                    and _in(part, file.relative_to(part.tree).as_posix()) not in listed
                ):
                    file.unlink()
                elif file.is_dir() and not any(file.iterdir()):
                    file.rmdir()

    first, second = parts
    mine = driver.slug(_record(first, _outcome(first)["libraries"][0])["type"])
    stem = Path(next(n for n in _outcome(first)["files"] if "/audit/" in n)).stem
    own = "has the name of what the build itself writes in the job"
    for name in (
        "scope.json",
        "zero-shot-job.json",
        "coverage-forms.json",
        "libraries.sha256",
        "freeze.json",
        "FROZEN",
        shares.AUDIT,
        f"{shares.AUDIT}/more.json",  # a directory where the merge writes its session audit
        "withdrawn-audit/kept.yaml",
        "evaluation/more.json",
    ):
        left(first, name, f"share 1 .*{re.escape(name)} {own}")
        as_it_was()
    nowhere = "is where no library of this share leaves a file"
    for name in (
        "more.yaml",  # a logic file at the top of the job
        "audit/more.json",
        f"audit/{stem}.helper-x.json",
        "audit/deeper/more.json",
        ".staging-more/more.yaml",
        "another-type/more.yaml",
    ):
        left(first, name, f"share 1 .*{re.escape(name)} {nowhere}")
        as_it_was()
    # With one name in two shares, or a file in one that is a directory in the other, the
    # share that comes later is the one to build again.
    left(first, f"{mine}/more")
    left(second, f"{mine}/more", f"share 2 .*{mine}/more is also in share 1")
    as_it_was()
    left(first, f"{mine}/more")
    left(
        second,
        f"{mine}/more/deeper",
        f"share 2 .*{mine}/more/deeper lies in {mine}/more, .* share 1",
    )
    as_it_was()
    left(first, f"{mine}/more/deeper")
    left(second, f"{mine}/more", f"share 2 .*{mine}/more is a file, and a directory in share 1")
    as_it_was()
    # What a library may leave is in the job as the share had it.
    for name in ("left-at-the-top", f"{mine}/.staging-x/more.txt", f"audit/{stem}.helper-9.json"):
        left(first, name)
    _merge(job, 2)
    assert (job / mine / ".staging-x" / "more.txt").read_text() == "left\n"
    assert (job / "left-at-the-top").is_file() and (
        job / "audit" / f"{stem}.helper-9.json"
    ).is_file()


def test_a_build_does_not_enter_a_directory_that_is_a_merge_s(tmp_path, stub, monkeypatch):
    """A job with shares beside it is their merge's to make. A build of that directory is
    refused where the directory is there (a merge has just made it, or was stopped there),
    and where it is not there the build makes it by one step that only one can take."""
    job = tmp_path / "job"
    _share(job, 1, 1)
    job.mkdir()  # as a merge has just made it
    with pytest.raises(shares.ShareError, match="has shares beside it"):
        harness.build(job, 2)
    assert list(job.iterdir()) == []
    job.rmdir()
    # Not there when the build looks, there when it makes it, so it is another build's.
    real = os.path.lexists
    monkeypatch.setattr(os.path, "lexists", lambda path: Path(path) != job and real(path))
    job.mkdir()
    with pytest.raises(FileExistsError):
        harness.build(job, 2)
    monkeypatch.setattr(os.path, "lexists", real)
    assert list(job.iterdir()) == []
    job.rmdir()
    # The merge makes it, and after it no build goes on in it either.
    _merge(job, 1)
    kept = {path: path.stat().st_mtime_ns for path in job.rglob("*") if path.is_file()}
    with pytest.raises(shares.ShareError, match="has shares beside it"):
        harness.build(job, 2)
    assert {path: path.stat().st_mtime_ns for path in job.rglob("*") if path.is_file()} == kept


def test_the_session_of_every_share_counts_in_the_verdict(tmp_path, stub):
    job = tmp_path / "job"
    _share(job, 1, 3)
    _share(job, 2, 3, violations=2)
    _share(job, 3, 3, guarded=False)  # a build under no session guard
    result = _merge(job, 3)
    reasons = result["verdict"]["reasons"]
    assert "file-read audit: the session audit of share 2 recorded 2 violations" in reasons
    assert "file-read audit: share 3 states no session audit" in reasons
    assert not any("share 1" in reason for reason in reasons)
    assert [
        listed["session"] and listed["session"]["violations"]
        for listed in result["shards"]["parts"]
    ] == [0, 2, None]
    # With an audit that is not the one the outcome lists, or is no audit, the share is not taken.
    other = tmp_path / "other"
    part, _ = _share(other, 1, 1)
    kept = (part.root / shares.AUDIT).read_bytes()
    (part.root / shares.AUDIT).write_text("{}\n")
    with pytest.raises(shares.ShareError, match=f"{shares.AUDIT} is not the bytes its outcome"):
        _merge(other, 1)
    outcome = _outcome(part)
    outcome["files"][shares.AUDIT]["sha256"] = hashlib.sha256(b"{}\n").hexdigest()
    (part.root / shares.OUTCOME).write_text(json.dumps(outcome))
    with pytest.raises(shares.ShareError, match=f"{shares.AUDIT} is no audit of a guard"):
        _merge(other, 1)
    # Nor is the audit of a library, put in its place with its digest and no word of the
    # session. It is the audit of a guard, and not of the guard of this share's session.
    library = next((part.tree / "audit").glob("*.json")).read_bytes()
    (part.root / shares.AUDIT).write_bytes(library)
    outcome["files"][shares.AUDIT]["sha256"] = hashlib.sha256(library).hexdigest()
    (part.root / shares.OUTCOME).write_text(json.dumps(dict(outcome, session=None)))
    with pytest.raises(shares.ShareError, match="is not the audit of the guard of this share's"):
        _merge(other, 1)
    # A word of a session without the audit it is of is not taken either.
    (part.root / shares.AUDIT).unlink()
    del outcome["files"][shares.AUDIT]
    (part.root / shares.OUTCOME).write_text(json.dumps(outcome))
    with pytest.raises(shares.ShareError, match="its outcome's word of its session is not"):
        _merge(other, 1)
    assert not other.exists() and kept
    # Whether a file was denied to the synthesis of a merged job cannot be shown from it.
    proven, why = attest.denied_to_synthesis(tmp_path / "data.csv", job, result)
    assert proven is False and "merged from shares" in why


def test_a_share_shares_no_cache_and_writes_no_outcome_a_merge_could_not_take(
    tmp_path, stub, monkeypatch
):
    job = tmp_path / "job"
    makers = (lambda: shares.Share(job, 1, 2), lambda: shares.Merge(job, 2))
    # The hosts of a job share nothing. A coverage cache inside the job or its shares is
    # refused; and no job lies inside the package every host reads to say what it is.
    for cache in (job / "cache", shares.home(job), shares.home(job) / "1-of-2" / "cache"):
        monkeypatch.setattr(coverage, "CACHE_DIR", cache)
        for make in makers:
            with pytest.raises(shares.ShareError, match="the coverage cache .* lies inside"):
                make()
    with monkeypatch.context() as patch:
        patch.setattr(provenance, "PACKAGE", tmp_path)
        for make in makers:
            with pytest.raises(shares.ShareError, match=r"lies inside .* \(the installed package"):
                make()
    # Any other cache is left as it is by making a share or a merge. Nothing of the process
    # changes before the build starts.
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
    monkeypatch.setenv(coverage.CACHE_ENV, str(tmp_path / "cache"))
    configured = (tmp_path / "cache", str(tmp_path / "cache"))
    for make in makers:
        assert make().uncached is None
        assert (coverage._cache_dir(), os.environ[coverage.CACHE_ENV]) == configured
    # The shares given to a build are the shares of the directory it is given.
    with pytest.raises(ValueError, match="shares is of"):
        driver.build_all(harness.ARCH, tmp_path / "other", shares=shares.Merge(job, 1))
    assert not (tmp_path / "other").exists() and not job.exists()
    assert (coverage._cache_dir(), os.environ[coverage.CACHE_ENV]) == configured
    # The share probes the types itself, as a process does that has not yet. With a cache
    # the rows would be kept there. While it is built neither this process has a cache nor
    # the environment of the ones it starts, and then the setting is as it was.
    rows = coverage._MATRIX[harness.ARCH]
    monkeypatch.setattr(coverage, "_MATRIX", {})
    monkeypatch.setattr(coverage, "_compute_matrix", lambda arch, progress, workers=1: rows)
    monkeypatch.setattr(coverage, "_cache_key", lambda arch: {"arch": arch, "generator": "stub"})
    part, seen = shares.Share(job, 1, 1), []
    part.reserve()

    def progress(note):
        seen.append((note, coverage._cache_dir(), os.environ.get(coverage.CACHE_ENV)))

    driver.build_all(harness.ARCH, job, workers=2, progress=progress, shares=part)
    said = [note for note, _, _ in seen if "do not use the coverage cache" in note]
    assert len(said) == 1 and f"{coverage.CACHE_ENV} is ignored" in said[0]
    assert said[0].startswith("a share and a merge do not use the coverage cache: ")
    assert [note for note, _, _ in seen if re.fullmatch(r"share 1/1 builds [1-9]\d* of them", note)]
    assert not any(note.startswith("zero-shot") for note, _, _ in seen)
    assert {(cache, variable) for _, cache, variable in seen} == {(None, None)}
    assert part.uncached == str(tmp_path / "cache") and not part.building
    assert (coverage._cache_dir(), os.environ[coverage.CACHE_ENV]) == configured
    assert not (tmp_path / "cache").exists()
    monkeypatch.setattr(coverage, "_MATRIX", {})
    coverage.matrix(harness.ARCH)  # the same probe outside a share keeps its rows there
    assert [path for path in (tmp_path / "cache").rglob("*") if path.is_file()]
    # With a cache that is switched on while a share is built, nothing of the build is taken.
    late = shares.Share(tmp_path / "late", 1, 1)
    late.reserve()
    with pytest.raises(shares.ShareError, match="a coverage cache was switched on"):
        driver.build_all(
            harness.ARCH,
            tmp_path / "late",
            workers=2,
            progress=lambda _: coverage.set_cache_dir(tmp_path / "another"),
            shares=late,
        )
    assert (coverage._cache_dir(), os.environ[coverage.CACHE_ENV]) == configured

    def again(why):
        """Finish the attempt as if it had not been tried, without the records it wrote
        and without its memory of the directory it made for them."""
        shutil.rmtree(part.root / shares.RECORDS, ignore_errors=True)
        part._reached = shares._Reached(part.job.parent)
        with pytest.raises(shares.ShareError, match=why):
            part.finish()

    part.records[0][1]["left"] = {1, 2}
    again("a record of the share cannot be written")
    del part.records[0][1]["left"]
    # An attempt is finished once. Its records are new files in a new directory, and are
    # written neither over what is there nor through a link.
    with pytest.raises(shares.ShareError, match="holds records already: an attempt is finished"):
        part.finish()
    shutil.rmtree(part.root / shares.RECORDS)
    (tmp_path / "elsewhere").mkdir()
    (part.root / shares.RECORDS).symlink_to(tmp_path / "elsewhere")
    with pytest.raises(shares.ShareError, match="holds records already: an attempt is finished"):
        part.finish()
    assert list((tmp_path / "elsewhere").iterdir()) == []
    (part.root / shares.RECORDS).unlink()
    # Nor is an outcome written over a library's file that is not what its worker reported,
    # or over anything in the share that is no file.
    logic = next(part.tree.rglob("*.yaml"))
    kept = logic.read_bytes()
    logic.write_bytes(kept + b"# later\n")
    again("is not the file its library reported writing")
    logic.write_bytes(kept)
    (part.root / "link").symlink_to(logic)
    again("link cannot be read")
    (part.root / "link").unlink()
    os.mkfifo(part.root / "pipe")
    with _within(120):
        again("pipe is not a file")
    (part.root / "pipe").unlink()
    os.link(logic, tmp_path / "another-name")
    again("has another name: it is not this share's alone")
    (tmp_path / "another-name").unlink()
    assert not (part.root / shares.OUTCOME).exists() and not job.exists()
    with pytest.raises(shares.ShareError, match=r"build again share 1 \(no complete attempt\)"):
        _merge(job, 1)


def test_what_no_share_and_no_merge_is_built_with(tmp_path, monkeypatch):
    """Before anything is made, a share and a merge refuse a compiler launcher (a program of
    the host that no fingerprint states), the generator's debug output (written into the
    working directory), a job inside a directory every host reads whole, and a path below
    which a library could not write where one host could."""
    job = tmp_path / "job"
    makers = (lambda: shares.Share(job, 1, 2), lambda: shares.Merge(job, 2))
    for name in shares.LAUNCHERS:
        monkeypatch.setenv(name, "a-launcher --fast")
        for make in makers:
            with pytest.raises(shares.ShareError, match=f"{name} is set: .* compiler launcher"):
                make()
        monkeypatch.setenv(name, " ")  # no launcher, as the generator reads it
        assert makers[0]().share == 1
        monkeypatch.delenv(name)
    for name in shares.DEBUG_OUTPUT:
        monkeypatch.setenv(name, "")  # set is enough for the generator
        for make in makers:
            with pytest.raises(shares.ShareError, match=f"{name} is set: .* debug output"):
                make()
        monkeypatch.delenv(name)
    # Set after the share was made, it is refused when its build starts.
    fakes.install(monkeypatch, labels=("a",))
    _host(monkeypatch)
    part = shares.Share(job, 1, 1)
    part.reserve()
    monkeypatch.setenv(shares.LAUNCHERS[0], "a-launcher")
    with pytest.raises(shares.ShareError, match="compiler launcher"):
        driver.build_all(harness.ARCH, job, progress=lambda _: None, shares=part)
    monkeypatch.delenv(shares.LAUNCHERS[0])
    assert list(part.root.iterdir()) == []
    with monkeypatch.context() as patch:
        patch.setattr(shares, "_scanned", lambda: [tmp_path / "generator"])
        for make in (shares.Share, shares.Merge):
            with pytest.raises(shares.ShareError, match="lies inside .*generator .*build the job"):
                make(tmp_path / "generator" / "jobs" / "job", 1, 1)
    # The tree of a share lies deeper than the job, so a library must have room below it.
    deep = tmp_path.joinpath(*["d" * 200] * 15) / "job"
    assert len(str(deep)) < shares._longest() - 600  # one host builds below this path
    with pytest.raises(shares.ShareError, match="a path has less than"):
        shares.Share(deep, 1, 1).reserve()
    assert not (tmp_path / ("d" * 200)).exists()


@needs_generator
@needs_scorer
def test_the_profile_a_record_is_held_to_is_the_one_a_worker_builds(monkeypatch):
    """With the scorer, the sha256 a merge expects for the plan's profile is that of the
    profile a library's worker builds from the same snapshot."""
    from .test_budget_synthesis import ARCH

    monkeypatch.setattr(shares, "_PROFILES", {})
    report = scoring.probe_native(arch=ARCH)["device_profile"]
    if not report.get("device"):
        pytest.skip("this scorer reports no device record: no worker is given a profile")
    snapshot = {
        "device": report["device"],
        "policy": {field: report["policy"][field] for field in scoring.POLICY_FIELDS},
    }
    worker = scoring.RuntimeScorer(ARCH, None, snapshot=snapshot)
    assert shares._profile(ARCH, snapshot) == worker.profile.digest()
    assert len(shares._PROFILES) == 1  # built once for all the records of a merge


@needs_generator
def test_a_host_reads_its_package_its_generator_and_rocisa_whole():
    """The directories no job lies in, with nothing replaced."""
    from tensilelite.Kintsugi.space import catalog

    roots = shares._scanned()
    assert roots[:2] == [provenance.PACKAGE.resolve(), Path(catalog.GENERATOR).resolve()]
    assert len(roots) == 3 and all(root.is_dir() for root in roots)
    for root in roots:
        with pytest.raises(shares.ShareError, match="lies inside"):
            shares.Share(root / "jobs" / "job", 1, 1)


# Variables the generator's sources read that no fingerprint states. They say where a host
# finds its programs, how many workers a process gets and how many threads the numeric
# libraries of a build worker use. The compiler a host resolves is stated by its sha256.
HOST_ONLY = {
    "PATH",
    "PATHEXT",
    "KUBE_CPU_REQUEST",
    "PYTEST_XDIST_WORKER",
    "PYTEST_XDIST_WORKER_COUNT",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
}
# Functions that read the variable they are given. One is ``os.getenv`` and the other is
# the generator's own helper.
READERS = ("getenv", "envVariableIsSet")
# Reads whose variable the scan cannot name, by file and key. This one is the body of
# ``envVariableIsSet``. The scan reads what each of its callers passes.
UNRESOLVED = {("Utilities/Decorators/Shared.py", "varName")}


def _environment(node):
    """Whether ``node`` is the process environment, written as ``environ`` of the ``os``
    module under any name or as a variable called ``environ``."""
    return (isinstance(node, ast.Attribute) and node.attr == "environ") or (
        isinstance(node, ast.Name) and node.id == "environ"
    )


def _strings(node, several=False):
    """The string of a string literal, or with ``several`` the strings of a tuple, list or
    set of them. None for anything else."""
    if several:
        items = node.elts if isinstance(node, (ast.Tuple, ast.List, ast.Set)) else [None]
        found = [_strings(item) for item in items]
        return None if None in found else [name for item in found for name in item]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    return None


def _bound(tree):
    """``{name: strings}`` of the names a module binds to string literals and to nothing
    else. Such a name is assigned one, or loops over a tuple, list or set of them. A
    parameter is bound by its callers, so it is no such name."""
    literal, targets = {}, set()

    def bind(target, strings):
        if isinstance(target, ast.Name) and strings is not None:
            targets.add(id(target))
            literal.setdefault(target.id, set()).update(strings)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                bind(target, _strings(node.value))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            bind(node.target, _strings(node.value))
        elif isinstance(node, (ast.For, ast.comprehension)):
            bind(node.target, _strings(node.iter, several=True))
    other = {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)}
    for node in ast.walk(tree):
        stored = isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        if stored and id(node) not in targets:
            other.add(node.id)
    return {name: strings for name, strings in literal.items() if name not in other}


def environment_reads(source):
    """``(names, unresolved)`` of the environment variables a Python source reads by key.

    A read is ``get``, ``pop`` or ``setdefault`` of the environment, a subscript that loads
    from it, a membership test of it, or a call of one of ``READERS``. ``names`` holds the
    keys that are string literals or names bound to them (``_bound``). ``unresolved`` holds
    the text of every other key. A store, a deletion and a comment are no reads. A copy of
    the environment, or the environment under another name, is not followed.
    """
    tree = ast.parse(source)
    bound, keys = _bound(tree), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            function = node.func
            name = getattr(function, "attr", getattr(function, "id", None))
            keyed = isinstance(function, ast.Attribute) and _environment(function.value)
            if (keyed and name in ("get", "pop", "setdefault")) or name in READERS:
                keys.append(node.args[0] if node.args else node)
        elif isinstance(node, ast.Subscript) and _environment(node.value):
            if isinstance(node.ctx, ast.Load):
                keys.append(node.slice)
        elif isinstance(node, ast.Compare):
            left = node.left
            for operator, right in zip(node.ops, node.comparators):
                if isinstance(operator, (ast.In, ast.NotIn)) and _environment(right):
                    keys.append(left)
                left = right
    names, unresolved = set(), set()
    for key in keys:
        strings = _strings(key) or (bound.get(key.id) if isinstance(key, ast.Name) else None)
        if strings is None:
            unresolved.add(ast.unparse(key))
        else:
            names.update(strings)
    return names, unresolved


def test_the_scan_tells_a_read_of_the_environment_from_what_is_none():
    source = """
import os
import os as _os
from os import environ, getenv

SWITCH_ENV = "BY_CONSTANT"
ANNOTATED: str = "BY_ANNOTATED_CONSTANT"
ORDINARY_ENV = "NO_READ_OF_A_CONSTANT"


def reads(name, other=None):
    os.environ.get("BY_GET")
    os.environ.get("BY_GET_WITH_A_DEFAULT", "1")
    _os.environ["BY_SUBSCRIPT"]
    environ.get("BY_THE_IMPORTED_NAME")
    os.getenv("BY_GETENV")
    getenv("BY_THE_IMPORTED_GETENV")
    envVariableIsSet("BY_THE_HELPER")
    if "BY_MEMBERSHIP" in os.environ or "BY_ABSENCE" not in os.environ:
        pass
    os.environ.get(SWITCH_ENV)
    envVariableIsSet(ANNOTATED)
    key = "BY_A_LOCAL_NAME"
    os.getenv(key)
    {each: os.environ.get(each, "1") for each in ("BY_A_LOOP", "BY_THE_SAME_LOOP")}
    os.environ.pop("BY_POP", None)
    os.environ.setdefault("BY_SETDEFAULT", "1")
    # os.getenv("NO_READ_IN_A_COMMENT")
    os.environ["NO_READ_OF_A_STORE"] = "1"
    del os.environ["NO_READ_OF_A_DELETION"]
    dict(os.environ, NO_READ_OF_A_COPY="1")
    os.environ.get(name)
    os.environ.get(f"PREFIX_{name}")
    other = "REBOUND"
    os.getenv(other)
    os.getenv()
"""
    names, unresolved = environment_reads(source)
    assert names == {
        "BY_GET",
        "BY_GET_WITH_A_DEFAULT",
        "BY_SUBSCRIPT",
        "BY_THE_IMPORTED_NAME",
        "BY_GETENV",
        "BY_THE_IMPORTED_GETENV",
        "BY_THE_HELPER",
        "BY_MEMBERSHIP",
        "BY_ABSENCE",
        "BY_CONSTANT",
        "BY_ANNOTATED_CONSTANT",
        "BY_A_LOCAL_NAME",
        "BY_A_LOOP",
        "BY_THE_SAME_LOOP",
        "BY_POP",
        "BY_SETDEFAULT",
    }
    assert unresolved == {"name", "f'PREFIX_{name}'", "other", "os.getenv()"}


@pytest.fixture
def stand_in_parts(monkeypatch):
    """A host whose parts are stand-ins but for the environment, so ``shares.fingerprint``
    needs no toolchain, generator or scorer and reads no package."""
    monkeypatch.setattr(coverage, "toolchain_digest", lambda arch: "a" * 64)
    monkeypatch.setattr(coverage, "fp8_encodings", lambda arch: {"ocp"})
    monkeypatch.setattr(coverage, "generator_digest", lambda: "b" * 64)
    monkeypatch.setattr(coverage, "scorer_digest", lambda arch: "c" * 64)
    monkeypatch.setattr(coverage, "profile_digest", lambda arch: "d" * 64)
    monkeypatch.setattr(coverage, "source_digest", lambda: "4" * 64)
    monkeypatch.setattr(scoring, "probe_native", lambda arch=None: {"available": True})
    monkeypatch.setattr(shares, "_compiler", lambda: {"name": "the-compiler", "sha256": "e" * 64})
    monkeypatch.setattr(shares, "_hip", lambda arch: "7.0.0")
    monkeypatch.setattr(shares, "_resources", lambda: "f" * 64)
    monkeypatch.setattr(shares, "_package_digest", lambda: "5" * 64)


@needs_generator
def test_a_fingerprint_states_what_the_generator_reads_of_the_environment(
    monkeypatch, stand_in_parts
):
    """Every environment variable the generator's Python sources read by key is one a
    fingerprint hashes, one no share is built with, or one of the host alone. Every name
    the fingerprint lists is one the sources read. ``environment_reads`` says what the scan
    sees, and ``UNRESOLVED`` holds the reads it cannot name."""
    from tensilelite.Kintsugi.space import catalog

    root, read, unresolved = Path(catalog.GENERATOR), set(), set()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if relative.parts[0] in ("Kintsugi", "Tests"):
            continue
        names, keys = environment_reads(path.read_text(encoding="utf-8"))
        read |= names
        unresolved |= {(relative.as_posix(), key) for key in keys}
    assert unresolved == UNRESOLVED
    # What the fingerprint itself hashes of them. A variable of the host alone keeps the
    # value it has, since a process reads those all the time.
    with monkeypatch.context() as patch:
        for name in read - HOST_ONLY - set(os.environ):
            patch.setenv(name, "set")
        hashed = read & set(shares.fingerprint("gfxX")["settings"])
    refused = set(shares.LAUNCHERS) | set(shares.DEBUG_OUTPUT)
    assert read - hashed - refused == HOST_ONLY
    assert set(shares.GENERATOR_ENV) <= read and refused <= read


@pytest.mark.parametrize("name", shares.GENERATOR_ENV)
def test_the_fingerprint_hashes_each_variable_the_generator_reads_by_name(
    name, monkeypatch, stand_in_parts
):
    """A variable of ``GENERATOR_ENV`` is a setting under its own name, and the one part in
    which two hosts that differ in it alone differ."""
    monkeypatch.delenv(name, raising=False)
    without = shares.fingerprint("gfxX")
    assert name not in without["settings"]
    stated = {}
    for value in ("one", "another"):
        monkeypatch.setenv(name, value)
        stated[value] = shares.fingerprint("gfxX")
        assert stated[value]["settings"][name] == hashlib.sha256(value.encode()).hexdigest()
    pairs = ((without, stated["one"]), (stated["one"], without), (stated["one"], stated["another"]))
    for mine, theirs in pairs:
        assert shares.differences(mine, theirs) == [f"settings: {name}"]


def _audited(directory, name, refused=0):
    """The audit a guard writes after it refused ``refused`` reads, and what its process
    reports of it, as ``(document, summary)``."""
    rules = guard.LibraryFree(denied_roots=[directory / "denied"], allowed_roots=[directory])
    rules.violations = [
        {"event": "open", "path": f"/elsewhere/{number}", "reason": "denied"}
        for number in range(refused)
    ]
    path = directory / "audit" / name
    summary = {
        "file": str(path),
        "sha256": rules.write(path),
        "violations": refused,
        "distinct_paths": len(rules.accessed),
        "clean": not refused,
    }
    return json.loads(path.read_text()), summary


def _with_helpers(
    directory, own=0, refused=(0, 0), exits=(0, 0), expected=2, lost=(), incomplete=False
):
    """What a library with two helpers says of its audits, as ``driver._worker`` and
    ``helpers.fold`` make it from a helper pool's report, with its own audit's document
    and its helpers' documents by their numbers. With ``incomplete`` a helper was not given
    all that was installed, which the pool knows and no audit shows."""
    document, mine = _audited(directory, "a_NN.json", own)
    said = {key: mine[key] for key in ("file", "violations", "distinct_paths", "clean")}
    said["pid"] = document["pid"]
    rows, documents = [], {}
    for index, (count, code) in enumerate(zip(refused, exits), 1):
        documents[index], summary = _audited(directory, f"a_NN.helper-{index}.json", count)
        audit = None if index in lost else summary
        rows.append({"helper": index, "pid": documents[index]["pid"], "exit": code, "audit": audit})
    clean = (
        not incomplete
        and len(rows) == expected
        and all(row["exit"] == 0 and helpers._clean(row["audit"]) for row in rows)
    )
    report = {"expected": expected, "helpers": rows, "failed": None, "clean": clean}
    return helpers.fold(said, report), document, documents


def test_what_a_record_says_of_its_audits_is_what_the_build_derives_from_them(tmp_path):
    """For a library with helpers, what the merge derives from the audits of its guard and of
    its helpers' guards is what the build's own code folds into the record, whatever the
    helpers did; and a record that says anything else of them is not that record."""
    for number, case in enumerate(
        (
            {},
            {"own": 2},
            {"refused": (0, 3)},
            {"exits": (0, 1)},
            {"expected": 3},  # a helper that never started
            {"lost": (2,)},  # a helper that left no audit
            {"incomplete": True},  # only the pool knows this, so the record's word on it is taken
        )
    ):
        said, own, documents = _with_helpers(tmp_path / str(number), **case)
        assert shares._accounted(said, own, documents) is None, case
        if not said["clean"]:  # and no such record can be made to say it is clean
            said["clean"] = True
            assert shares._accounted(said, own, documents) == (
                None
                if case == {"incomplete": True}
                else "its audit is not the one its record is of"
            ), case
    said, own, documents = _with_helpers(tmp_path / "clean")
    for change in (
        lambda: said.update(violations=said["violations"] + 1),
        lambda: said.update(clean=1),
        lambda: said.update(distinct_paths=-1),
        lambda: said.update(pid=said["pid"] + 1),
        lambda: said["helpers"][0].update(pid=said["helpers"][0]["pid"] + 1),
        lambda: said["helpers"][1]["audit"].update(violations=5),
        lambda: said["helpers"][1]["audit"].update(clean=False),
        lambda: said.update(helpers_expected="2"),
    ):
        kept = json.loads(json.dumps(said))
        change()
        assert shares._accounted(said, own, documents), kept
        said.clear()
        said.update(kept)
    assert shares._accounted(said, own, documents) is None


def test_two_values_are_one_by_type_and_by_value():
    assert shares._same((1, [2, (3,)]), [1, (2, [3])]) and shares._same({"a": (1,)}, {"a": [1]})
    for first, second in (
        (True, 1),
        (1, 1.0),
        ({"a": 1}, [["a", 1]]),
        ({1: "a"}, {True: "a"}),
        ({"a": 1}, {"a": 1, "b": None}),
        ([1, 2], [1]),
        (None, 0),
    ):
        assert not shares._same(first, second) and not shares._same(second, first)


def test_a_record_states_the_scorer_profile_the_plan_gives(tmp_path, monkeypatch):
    """Where the build's scorer probe reports a device, every worker ranks on that profile
    and its record states the profile's sha256. A record that leaves it out, or states
    another, was not built as this plan builds."""
    fakes.install(monkeypatch, labels=("a",))
    _host(monkeypatch)
    monkeypatch.setattr(shares, "_PROFILES", {})
    monkeypatch.setattr(scoring, "native_module", lambda executable=None: 1 / 0)  # no scorer here
    profile = {"device": {"name": "a device"}, "policy": dict.fromkeys(scoring.POLICY_FIELDS, 1)}

    def collect(arch, search=None, **_):
        found = fakes.complete_provenance(arch, search)
        found["scorer"]["probe"] = {"device_profile": profile}
        return found

    monkeypatch.setattr(provenance, "collect", collect)
    job, plain = tmp_path / "job", fakes.Pool.worker
    digest = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    for edit, said in (
        (lambda record: record.pop("scorer_profile_sha256"), "leaves out its scorer profile"),
        (lambda record: record.update(scorer_profile_sha256="0" * 64), "another scorer profile"),
    ):
        monkeypatch.setattr(fakes.Pool, "worker", _staged(plain, edit))
        part, _ = _share(job, 1, 1)
        with pytest.raises(shares.ShareError, match=f"build again share 1 .*its record .*{said}"):
            _merge(job, 1)
        assert not job.exists()
        shutil.rmtree(part.root)
    monkeypatch.setattr(fakes.Pool, "worker", _staged(plain))
    part, _ = _share(job, 1, 1)
    stated = {_record(part, row)["scorer_profile_sha256"] for row in _outcome(part)["libraries"]}
    assert stated == {digest}
    _merge(job, 1)
    assert freeze.verify(job)["status"] == "verified"


def test_the_roots_a_build_denies_are_read_once_and_planned_as_a_guard_takes_them(
    tmp_path, monkeypatch
):
    """What a caller gives as the roots to deny is read once. Every library's guard gets
    all of them, from an iterator too, and the plan states them as a guard takes them (an
    empty one is none, a relative one is the directory it names)."""
    fakes.install(monkeypatch, labels=("a",))
    _host(monkeypatch)
    staged, given = _staged(fakes.Pool.worker), []

    def recording(arch, label, layout, out_dir, deny, options):
        given.append(list(deny))
        return staged(arch, label, layout, out_dir, deny, options)

    monkeypatch.setattr(fakes.Pool, "worker", recording)
    job, root, plans = tmp_path / "job", str(tmp_path / "logic"), {}
    for name, deny in (
        ("list", [root]),
        ("iterator", iter([root])),
        ("none", [""]),
        ("here", ["."]),
    ):
        del given[:]
        part = shares.Share(job, 1, 1)
        part.reserve()
        driver.build_all(harness.ARCH, job, deny=deny, progress=lambda _: None, shares=part)
        plans[name] = part.digest
        if name in ("list", "iterator"):
            assert given == [[root]] * len(part.records)
    assert plans["list"] == plans["iterator"]
    assert len({plans["list"], plans["none"], plans["here"]}) == 3


def test_a_share_and_a_merge_probe_within_the_cpu_budget(tmp_path, monkeypatch):
    """A share and a merge use no cached row, so they always probe, with no more processes
    than the CPU budget has slots, also where the default of a plain build is a third of
    the host's CPUs."""
    fakes.install(monkeypatch, labels=("a",))
    monkeypatch.setattr(fakes.Pool, "worker", _staged(fakes.Pool.worker))
    _host(monkeypatch)
    fakes.machine(monkeypatch)
    monkeypatch.setattr(os, "cpu_count", lambda: 96)
    monkeypatch.setenv(budget.LIMIT_VARIABLE, "2")
    asked = []

    def counted(name):
        real = getattr(coverage, name)

        def probe(arch, progress=None, *workers):  # the count a caller gives, if it gives one
            asked.extend((name, count) for count in workers)
            return real(arch, progress, *workers)

        monkeypatch.setattr(coverage, name, probe)

    for name in ("matrix", "variant_rows", "mx_matrix"):
        counted(name)
    job = tmp_path / "job"
    part = shares.Share(job, 1, 1)
    part.reserve()
    quiet = {"progress": lambda _: None, "discovery_workers": 64}
    driver.build_all(harness.ARCH, job, shares=part, **quiet)
    part.finish(_session(part))
    merge = shares.Merge(job, 1)
    driver.build_all(harness.ARCH, job, attestation=lambda: dict(GUARDED), shares=merge, **quiet)
    assert {name for name, _ in asked} == {"matrix", "variant_rows", "mx_matrix"}
    assert all(type(count) is int and 1 <= count <= 2 for _, count in asked), asked
    del asked[:]
    driver.build_all(
        harness.ARCH, tmp_path / "plain", progress=lambda _: None, attestation=lambda: GUARDED
    )
    # The forms of a build that made its own budget take that budget's CPUs.
    assert ("variant_rows", 2) in asked and ("mx_matrix", None) in asked
    del asked[:]
    driver.build_all(
        harness.ARCH,
        tmp_path / "given",
        progress=lambda _: None,
        attestation=lambda: GUARDED,
        budget=budget.Budget(),
    )
    assert ("variant_rows", 32) in asked and ("mx_matrix", None) in asked  # a third of the CPUs


def test_a_share_writes_no_file_through_what_is_in_its_place(tmp_path, stub):
    """What someone puts into a share's directory while it is built (a link where a record
    or an audit is to be written) is not written through. That library ends as one whose
    worker died, the file the link names is as it was, and the share is not finished."""
    job = tmp_path / "job"
    part = shares.Share(job, 1, 1)
    part.reserve()
    victim = tmp_path / "victim"
    victim.write_text("as it was\n")
    layouts = list(coverage._MATRIX[harness.ARCH][0]["layouts"])
    (part.tree / "a").mkdir(parents=True)
    (part.tree / "audit").mkdir()
    (part.tree / "a" / f"record_{layouts[0]}.json").symlink_to(victim)
    (part.tree / "audit" / f"a_{layouts[1]}.json").symlink_to(victim)
    driver.build_all(harness.ARCH, job, workers=2, progress=lambda _: None, shares=part)
    died = [
        (record["type"], record["layout"])
        for _, record in part.records
        if str(record.get("error")).startswith("worker: ")
    ]
    assert sorted(died) == sorted(("a", layout) for layout in layouts[:2])
    assert victim.read_text() == "as it was\n"
    with pytest.raises(shares.ShareError, match="cannot be read"):
        part.finish(_session(part))
    assert not (part.root / shares.OUTCOME).exists()
    # The session's audit is a new file too, so it is not written over what is there.
    with pytest.raises(FileExistsError):
        _session(part)
    # What a guard of a share is, by the roots it allows and denies.
    tree = str(part.tree)
    assert shares.staged([tree, "/a/table"], [str(job)]) == (str(job), tree)
    assert shares.staged([str(part.root)], ["/elsewhere", str(job)]) == (str(job), None)
    for allowed, denied in (
        ([tree], []),  # the job is not denied
        ([str(job)], [str(job)]),
        ([str(part.root.parent)], [str(job)]),
        ([str(part.root / "tree")], [str(job)]),
        ([str(part.root / "tree" / "another")], [str(job)]),
    ):
        assert shares.staged(allowed, denied) is None


def test_a_share_is_named_k_of_n(tmp_path):
    assert shares.parse("2/3") == (2, 3) and shares.parse("1/1") == (1, 1)
    for wrong in ("0/2", "3/2", "2", "a/b", "1/0", "-1/2", "1/2/3", ""):
        with pytest.raises(ValueError, match="a share is K/N"):
            shares.parse(wrong)
    assert shares.home(tmp_path / "job") == tmp_path / "job.shares"
    (tmp_path / "other.shares").write_text("no directory\n")
    with pytest.raises(shares.ShareError, match="no directory of the share can be made"):
        shares.Share(tmp_path / "other", 1, 2).reserve()
    part = shares.Share(tmp_path / "job", 2, 3)
    assert part.reserve() == tmp_path / "job.shares" / "2-of-3" / part.nonce
    assert part.tree == part.root / "tree" / "job" and not part.tree.exists()
    with pytest.raises(ValueError):
        shares.Share(tmp_path / "job", 3, 2)
    with pytest.raises(ValueError):
        shares.Merge(tmp_path / "job", 0)


# --- what a host is ----------------------------------------------------------------------------


def test_the_fingerprint_states_every_part_and_none_may_be_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(coverage, "toolchain_digest", lambda arch: "a" * 64)
    monkeypatch.setattr(coverage, "fp8_encodings", lambda arch: {"ocp"})
    monkeypatch.setattr(coverage, "generator_digest", lambda: "b" * 64)
    monkeypatch.setattr(coverage, "scorer_digest", lambda arch: "c" * 64)
    monkeypatch.setattr(coverage, "profile_digest", lambda arch: "d" * 64)
    monkeypatch.setattr(scoring, "probe_native", lambda arch=None: {"available": True})
    resolved, compiler = shares._compiler, {"name": "the-compiler", "sha256": "e" * 64}
    monkeypatch.setattr(shares, "_compiler", lambda: compiler)
    monkeypatch.setattr(shares, "_hip", lambda arch: "7.0.0")
    monkeypatch.setattr(shares, "_resources", lambda: "f" * 64)
    executable = tmp_path / "origami-score"
    executable.write_bytes(b"a scorer")
    executable.chmod(0o755)
    for name in list(os.environ):
        if name.startswith(("KINTSUGI_", "Tensile_", "TENSILE_")) or name in shares.GENERATOR_ENV:
            monkeypatch.delenv(name)
    monkeypatch.setenv("KINTSUGI_OPERAND_BUDGET_BYTES", "5")
    monkeypatch.setenv("KINTSUGI_SCORER", str(executable))
    # What the generator reads of the environment changes its kernels with one compiler.
    monkeypatch.setenv("ROCM_VERSION", "7.0.0")
    monkeypatch.setenv("TENSILE_ROCM_PATH", "/opt/rocm")
    monkeypatch.setenv("TENSILELITE_LOGICALIR_TRIAL", "1")  # outside the TENSILE_ prefix
    monkeypatch.setenv("MAX_FREQ", "1")
    monkeypatch.setenv("PATH_OF_NO_CONCERN", "elsewhere")
    for name in shares.host_settings():  # what one host may use changes no library
        monkeypatch.setenv(name, str(tmp_path / "cache") if name == coverage.CACHE_ENV else "9")
    assert set(shares.host_settings()) >= {
        budget.LIMIT_VARIABLE,
        budget.WORKER_MEMORY_VARIABLE,
        coverage.CACHE_ENV,
    }
    found = shares.fingerprint("gfxX")

    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()

    assert found == {
        "toolchain": {"status": "ok", "sha256": "a" * 64, "fp8_encodings": ["ocp"]},
        "compiler": compiler,
        "hip": "7.0.0",
        "generator": "b" * 64,
        "resources": "f" * 64,
        "sources": provenance.sources()["sha256"],
        "package": found["package"],
        "scorer": "c" * 64,
        "scorer_executable": hashlib.sha256(b"a scorer").hexdigest(),
        "profile": "d" * 64,
        "python": platform.python_version(),
        "numpy": found["numpy"],
        "scipy": found["scipy"],
        "yaml": found["yaml"],
        "cpu": shares.cpu_model(),
        # The digest of each value, so that an outcome shows no path or setting of the operator.
        "settings": {
            "KINTSUGI_OPERAND_BUDGET_BYTES": digest("5"),
            "KINTSUGI_SCORER": digest(str(executable)),
            "MAX_FREQ": digest("1"),
            "ROCM_VERSION": digest("7.0.0"),
            "TENSILELITE_LOGICALIR_TRIAL": digest("1"),
            "TENSILE_ROCM_PATH": digest("/opt/rocm"),
        },
        "guard": {"deny_paths": [], "logic_root": None},
    }
    assert len(found["package"]) == 64 and found["numpy"] and found["scipy"] and found["cpu"]
    assert set(found["yaml"]) == {"version", "libyaml"} and found["yaml"]["version"]
    assert shares.differences(found, found) == []
    other = dict(found, cpu="another", scipy="0", settings={"KINTSUGI_SCORER": "elsewhere"})
    assert shares.differences(found, other) == [
        "cpu",
        "scipy",
        "settings: KINTSUGI_OPERAND_BUDGET_BYTES",
        "settings: KINTSUGI_SCORER",
        "settings: MAX_FREQ",
        "settings: ROCM_VERSION",
        "settings: TENSILELITE_LOGICALIR_TRIAL",
        "settings: TENSILE_ROCM_PATH",
    ]
    assert "cpu" not in shares.differences(found, other, mixed_cpus=True)
    # Two models may differ where the merge allows it; a host that names none is no match.
    for unnamed in (None, ""):
        assert "cpu" in shares.differences(found, dict(found, cpu=unnamed), mixed_cpus=True)
        assert "cpu" in shares.differences(dict(found, cpu=unnamed), found, mixed_cpus=True)
    # What a guard denies is compared as the host resolves it, here one text and two directories.
    monkeypatch.setenv("KINTSUGI_DENY_PATHS", os.pathsep.join(["logic", "/elsewhere/logic"]))
    monkeypatch.setenv("KINTSUGI_LOGIC_ROOT", "trees/logic")
    (tmp_path / "here").mkdir()
    (tmp_path / "there").mkdir()
    monkeypatch.chdir(tmp_path / "here")
    here = shares.fingerprint("gfxX")
    assert here["guard"] == {
        "deny_paths": sorted(
            [digest("/elsewhere/logic"), digest(str(tmp_path / "here" / "logic"))]
        ),
        "logic_root": digest(str(tmp_path / "here" / "trees" / "logic")),
    }
    assert str(tmp_path) not in json.dumps(here)  # no path of the operator, only digests
    monkeypatch.chdir(tmp_path / "there")
    assert shares.differences(here, shares.fingerprint("gfxX")) == [
        "guard: deny_paths",
        "guard: logic_root",
    ]
    monkeypatch.delenv("KINTSUGI_DENY_PATHS")
    monkeypatch.delenv("KINTSUGI_LOGIC_ROOT")
    # The compiler is the file the generator's loader resolves, through its links.
    real = tmp_path / "bin" / "clang-99"
    real.parent.mkdir()
    real.write_bytes(b"a compiler")
    (tmp_path / "the-driver").symlink_to(real)
    loader = types.ModuleType("tensilelite.Kintsugi.logic_loader")
    loader.ToolchainDefaults = types.SimpleNamespace(CXX_COMPILER="the-driver")
    loader.validateToolchain = lambda name: str(tmp_path / name)
    generator = types.ModuleType("tensilelite.Kintsugi")
    generator.logic_loader = loader
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "tensilelite", types.ModuleType("tensilelite"))
        patch.setitem(sys.modules, "tensilelite.Kintsugi", generator)
        patch.setitem(sys.modules, "tensilelite.Kintsugi.logic_loader", loader)
        assert resolved() == {
            "name": "clang-99",
            "sha256": hashlib.sha256(b"a compiler").hexdigest(),
        }
    # With a part that cannot be read, or a scorer that is not there or does not answer for
    # the architecture, no host could be compared with this one, and it builds nothing.
    assert shares.fingerprint("gfxX")["scorer"] == "c" * 64
    monkeypatch.setattr(scoring, "probe_native", lambda arch=None: {"available": False})
    assert shares.fingerprint("gfxX")["scorer"] is None
    monkeypatch.setattr(scoring, "probe_native", lambda arch=None: {"available": True})
    monkeypatch.setattr(coverage, "generator_digest", lambda: None)
    monkeypatch.setattr(coverage, "scorer_digest", lambda arch: "unavailable")
    monkeypatch.setattr(coverage, "profile_digest", lambda arch: 1 / 0)
    for part in (shares.Share(tmp_path / "job", 1, 1), shares.Merge(tmp_path / "job", 1)):
        with pytest.raises(shares.ShareError, match="cannot state its generator, profile, scorer:"):
            part.plan("gfxX", {"types": []}, [])
    assert not (tmp_path / "job").exists() and not shares.home(tmp_path / "job").exists()
    # The package digest covers data files as well as the Python sources; what the generator
    # bundles beside its sources (its known-bugs list) is digested too, its sources apart.
    package = tmp_path / "package"
    (package / "logic").mkdir(parents=True)
    (package / "tests").mkdir()
    (package / "module.py").write_text("x = 1\n")
    (package / "logic" / "known_bugs.yaml").write_text("[]")
    monkeypatch.setattr(provenance, "PACKAGE", package)

    def resources():
        return shares._files_digest(package, lambda path: path.suffix in shares.RESOURCES)

    whole, beside = shares._package_digest(), resources()
    (package / "tests" / "data.yaml").write_text("{}")
    (package / "module.py").write_text("x = 2\n")
    assert shares._package_digest() != whole and resources() == beside
    whole = shares._package_digest()
    (package / "logic" / "known_bugs.yaml").write_text("[1]")
    assert shares._package_digest() != whole and resources() != beside


def test_a_host_leaves_out_the_docs_directory_of_its_package_and_no_other(tmp_path, monkeypatch):
    """The package digest and the source identity do not enter the package's own ``docs``
    directory, which a docs build writes into. A directory of that name deeper in the
    package, or anywhere in what the generator bundles, is stated like any other."""
    package = tmp_path / "package"
    for name in ("module.py", "advisor/zeroshot/shipped_patterns.json"):
        (package / name).parent.mkdir(parents=True, exist_ok=True)
        (package / name).write_text("{}")
    monkeypatch.setattr(provenance, "PACKAGE", package)

    def stated():
        return shares._package_digest(), provenance.sources(package)

    whole, sources = stated()
    assert len(whole) == 64 and sources["status"] == "ok" and sources["files"] == 2
    built = ("reference/conf.py", "reference/generated/api/module.rst", "index.md", "pages.yaml")
    for name in built:
        (package / "docs" / name).parent.mkdir(parents=True, exist_ok=True)
        (package / "docs" / name).write_text("x = 1\n")
    with guard.LibraryFree() as seen:
        assert stated() == (whole, sources)
    assert str(package) in seen.accessed
    assert not [path for path in seen.accessed if Path(path).is_relative_to(package / "docs")]
    # A source and a data file in a directory of that name below the package's own.
    (package / "advisor" / "docs").mkdir()
    (package / "advisor" / "docs" / "module.py").write_text("x = 1\n")
    nested, with_source = stated()
    assert nested != whole and with_source["sha256"] != sources["sha256"]
    assert with_source["files"] == 3
    (package / "advisor" / "docs" / "table.json").write_text("{}")
    assert stated()[0] != nested and stated()[1] == with_source
    # What the generator bundles beside its sources, as the function itself reads it.
    generator = tmp_path / "generator"
    (generator / "logic").mkdir(parents=True)
    (generator / "logic" / "known_bugs.yaml").write_text("[]")
    catalog = types.ModuleType("tensilelite.Kintsugi.space.catalog")
    catalog.GENERATOR = generator
    space = types.ModuleType("tensilelite.Kintsugi.space")
    space.catalog = catalog
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "tensilelite", types.ModuleType("tensilelite"))
        patch.setitem(sys.modules, "tensilelite.Kintsugi", types.ModuleType("tensilelite.Kintsugi"))
        patch.setitem(sys.modules, "tensilelite.Kintsugi.space", space)
        patch.setitem(sys.modules, "tensilelite.Kintsugi.space.catalog", catalog)
        beside = shares._resources()
        for name in ("docs/known_bugs.yaml", "logic/docs/known_bugs.yaml"):
            (generator / name).parent.mkdir(parents=True, exist_ok=True)
            (generator / name).write_text("[]")
            assert shares._resources() != beside
            beside = shares._resources()
        (generator / "docs" / "module.py").write_text("x = 1\n")  # a source, no resource
        (generator / "Tests").mkdir()
        (generator / "Tests" / "data.yaml").write_text("[]")
        assert shares._resources() == beside


@needs_generator
@needs_scorer
def test_a_host_with_the_generator_and_the_scorer_states_every_part_of_itself():
    """The function itself, with nothing replaced, as a share and a merge ask it of a host."""
    from .test_budget_synthesis import ARCH

    found = shares.fingerprint(ARCH)
    assert sorted(name for name, value in found.items() if value is None) == []
    assert found == shares.fingerprint(ARCH)
    assert found["toolchain"]["status"] == "ok" and len(found["compiler"]["sha256"]) == 64


def test_an_outcome_stays_small_whatever_its_records_hold(tmp_path, monkeypatch):
    """Records of a few megabytes each, as the libraries of a real architecture have. The
    outcome names them and holds none, the merge reads each from its own file with the types
    its worker returned, and the job is the job of one host."""
    rounds = [(size, size + 1, size + 2, 1) for size in range(60000)]  # tuples, as in a record
    fakes.install(monkeypatch, labels=("a", "b"))
    _host(monkeypatch)
    layouts = list(coverage._MATRIX[harness.ARCH][0]["layouts"])
    large = {(label, layout): {"rounds": rounds} for label in "ab" for layout in layouts}
    monkeypatch.setattr(fakes.Pool, "worker", fakes.worker(overrides=large))
    single = driver.build_all(
        harness.ARCH, tmp_path / "single", progress=lambda _: None, attestation=lambda: GUARDED
    )
    monkeypatch.setattr(fakes.Pool, "worker", _staged(fakes.worker(overrides=large)))
    job = tmp_path / "job"
    parts = [_share(job, share, 2)[0] for share in (1, 2)]
    for part in parts:
        outcome = (part.root / shares.OUTCOME).read_bytes()
        copies = [part.root / library["record"] for library in json.loads(outcome)["libraries"]]
        assert len(outcome) < 20000 < 1000000 < max(copy.stat().st_size for copy in copies)
        assert b"__tuple__" not in outcome
        kept = [_record(part, library) for library in json.loads(outcome)["libraries"]]
        assert any(record.get("rounds") == rounds for record in kept)  # tuples, not lists
    result = _merge(job, 2)
    assert [(row["type"], row["layout"], row["outcome"]) for row in result["libraries"]] == [
        (row["type"], row["layout"], row["outcome"]) for row in single["libraries"]
    ]
    assert result["verdict"] == single["verdict"]
    assert (
        freeze.verify(job)["status"] == freeze.verify(tmp_path / "single")["status"] == "verified"
    )
    stored = json.loads((job / "a" / f"record_{layouts[0]}.json").read_text())
    assert len(stored["rounds"]) == 60000 and stored["rounds"][7] == [7, 8, 9, 1]
    # An outcome that would be larger than a merge reads is not written.
    late = shares.Share(tmp_path / "late", 1, 1)
    late.reserve()
    driver.build_all(harness.ARCH, tmp_path / "late", progress=lambda _: None, shares=late)
    monkeypatch.setattr(shares, "MOST_OUTCOME", 1000)
    with pytest.raises(shares.ShareError, match="more than the 1000 a merge reads: build the job"):
        late.finish()
    assert not (late.root / shares.OUTCOME).exists()


# --- the command line --------------------------------------------------------------------------


def test_the_driver_cli_builds_shares_and_merges_them(tmp_path, monkeypatch, capsys):
    fakes.install(monkeypatch, labels=("a", "b"))
    monkeypatch.setattr(fakes.Pool, "worker", _staged(fakes.Pool.worker))
    monkeypatch.setattr(
        provenance, "base", lambda **_: {"server": provenance.server_mode(True, [])}
    )
    _host(monkeypatch)
    out = tmp_path / "jobs" / "job"
    common = ["--arch", harness.ARCH, "--out", str(out)]
    for wrong, said in (
        ([*common, "--share", "3/2"], "a share is K/N"),
        ([*common, "--share", "1/2", "--merge-shares", "2"], "give one"),
        ([*common, "--merge-shares", "0"], "1 or more"),
        ([*common, "--mixed-cpus"], "needs --merge-shares"),
        ([*common, "--merge-shares", "2"], r"build again share 1 \(no complete attempt\), 2"),
    ):
        with pytest.raises(SystemExit) as stopped:
            driver.main(wrong)
        assert stopped.value.code == 2 and said.replace("\\", "") in capsys.readouterr().err, wrong
    assert not (tmp_path / "jobs").exists()  # a refused command created nothing
    assert driver.main([*common, "--share", "1/2"]) == 0
    assert "SHARE 1/2: 4 libraries in " in capsys.readouterr().out
    assert driver.main([*common, "--share", "2/2", "--workers", "1"]) == 0
    assert [path.name for path in (tmp_path / "jobs").iterdir()] == ["job.shares"]
    for share in (1, 2):
        (root,) = (tmp_path / "jobs" / "job.shares" / f"{share}-of-2").iterdir()
        outcome = json.loads((root / shares.OUTCOME).read_text())
        # Its session audit is its own, in its own directory, and the outcome seals it.
        audit = (root / shares.AUDIT).read_bytes()
        assert outcome["session"] == {
            "sha256": hashlib.sha256(audit).hexdigest(),
            "violations": 0,
            "clean": True,
        }
        assert sorted(path.name for path in root.iterdir()) == [
            shares.AUDIT,
            shares.OUTCOME,
            shares.RECORDS,
            shares.TREE,
        ]
    # The merge is run from inside an earlier job beside this one, which its session guard
    # denies. What it opens of the shares is checked by its real path, not by a name taken
    # against the working directory, so it is refused nothing and its session stays clean.
    (tmp_path / "jobs" / "earlier" / "audit").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "jobs" / "earlier")
    assert driver.main([*common, "--merge-shares", "2"]) == 0
    ended = f"\nCHECKS PASSED: 8 of 8 libraries built for {harness.ARCH} in "
    assert ended in capsys.readouterr().out
    assert (
        freeze.verify(out)["status"] == "verified" and (out / "library-free-audit.json").is_file()
    )
    record = json.loads((out / "zero-shot-job.json").read_text())
    assert [part["share"] for part in record["shards"]["parts"]] == [1, 2]
    assert record["file_read_audit"]["session"]["violations"] == 0
    # The job exists, so no share and no merge is taken for it.
    for again in (["--share", "1/2"], ["--merge-shares", "2"]):
        with pytest.raises(SystemExit) as stopped:
            driver.main([*common, *again])
        assert stopped.value.code == 2 and "a job is made once" in capsys.readouterr().err
    assert freeze.verify(out)["status"] == "verified"
    # A coverage cache inside the job is refused before anything is made; one elsewhere is
    # ignored by a share and by a merge, which say so and write nothing there.
    cached = tmp_path / "cached" / "job"
    for where, said in ((cached / "cache", "lies inside"), (tmp_path / "cache", None)):
        for again in (["--share", "1/1"], ["--merge-shares", "1"]):
            monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
            monkeypatch.setenv(coverage.CACHE_ENV, str(where))
            if said:
                with pytest.raises(SystemExit) as stopped:
                    driver.main(["--arch", harness.ARCH, "--out", str(cached), *again])
                assert stopped.value.code == 2 and said in capsys.readouterr().err
                assert not (tmp_path / "cached").exists()
            else:
                assert driver.main(["--arch", harness.ARCH, "--out", str(cached), *again]) == 0
                assert f"{coverage.CACHE_ENV} is ignored" in capsys.readouterr().out
    assert freeze.verify(cached)["status"] == "verified" and not (tmp_path / "cache").exists()
    # What the guard of the merging process denies is not read around the guard. Nothing
    # of that share is listed or opened, and the merge is refused.
    kept = tmp_path / "kept" / "job"
    assert driver.main(["--arch", harness.ARCH, "--out", str(kept), "--share", "1/1"]) == 0
    capsys.readouterr()
    monkeypatch.setenv("KINTSUGI_DENY_PATHS", str(shares.home(kept) / "1-of-1"))
    with pytest.raises(SystemExit) as stopped:
        driver.main(["--arch", harness.ARCH, "--out", str(kept), "--merge-shares", "1"])
    assert stopped.value.code == 2 and "build again share 1" in capsys.readouterr().err
    assert not kept.exists()


def test_a_plain_build_makes_its_directory_itself_or_not_at_all(tmp_path, monkeypatch, capsys):
    """The command of a plain build finds no directory, and by the time it makes one
    another build (a merge of shares) has made it, so the command does not enter it. An
    empty directory that was there before is taken."""
    fakes.install(monkeypatch, labels=("a",))
    said = {"server": provenance.server_mode(True, [])}
    late, empty = tmp_path / "jobs" / "late", tmp_path / "jobs" / "empty"
    monkeypatch.setattr(provenance, "base", lambda **_: (late.mkdir(parents=True), said)[1])
    with pytest.raises(SystemExit) as stopped:
        driver.main(["--arch", harness.ARCH, "--out", str(late)])
    assert stopped.value.code == 2
    assert "was made by another build meanwhile" in capsys.readouterr().err
    assert list(late.iterdir()) == []
    monkeypatch.setattr(provenance, "base", lambda **_: said)
    empty.mkdir()
    assert driver.main(["--arch", harness.ARCH, "--out", str(empty)]) == 0
    assert freeze.verify(empty)["status"] == "verified"
    # An empty directory with shares beside it is their merge's, so the command does not enter.
    taken = tmp_path / "jobs" / "taken"
    taken.mkdir()
    shares.home(taken).mkdir()
    with pytest.raises(SystemExit) as stopped:
        driver.main(["--arch", harness.ARCH, "--out", str(taken)])
    assert stopped.value.code == 2 and "has shares beside it" in capsys.readouterr().err
    assert list(taken.iterdir()) == []
    # What the command made is its own only for its build. The same path, taken later by a
    # merge of shares, is not entered by another build of this process.
    fresh = tmp_path / "jobs" / "fresh"
    assert driver.main(["--arch", harness.ARCH, "--out", str(fresh)]) == 0
    assert driver._MADE == set()
    fresh.rename(tmp_path / "archived")
    fresh.mkdir()  # as a merge has just made it
    shares.home(fresh).mkdir()
    with pytest.raises(shares.ShareError, match="has shares beside it"):
        driver.build_all(harness.ARCH, fresh, progress=lambda _: None, attestation=lambda: said)
    assert list(fresh.iterdir()) == []
    # A link that leads nowhere is not there, so the command makes what it names, itself.
    (tmp_path / "jobs" / "link").symlink_to(tmp_path / "jobs" / "named")
    assert driver.main(["--arch", harness.ARCH, "--out", str(tmp_path / "jobs" / "link")]) == 0
    assert freeze.verify(tmp_path / "jobs" / "named")["status"] == "verified"


def test_a_call_leaves_a_named_directory_to_its_build(tmp_path, monkeypatch):
    """The MCP call makes no directory it was given a name for. Its build does, by the one
    step only one build takes. A build that is refused leaves nothing where the job is to
    be, and the merge of the shares beside it can still make the job."""
    fakes.install(monkeypatch, labels=("a",))
    monkeypatch.setattr(fakes.Pool, "worker", _staged(fakes.Pool.worker))
    _host(monkeypatch)
    work = tmp_path / "work"
    job = work / "job"
    _share(job, 1, 1)
    arguments = {
        "description": f"an Origami library of every data type for {harness.ARCH}",
        "output_dir": "job",
        "wait_seconds": 60,
    }

    def refused(*_, **__):
        raise shares.ShareError("this build is refused")

    with monkeypatch.context() as patch:
        patch.setattr(driver, "build_all", refused)
        with fakes.session(work):
            found = fakes.server(work).handlers.call("kintsugi_build_library", dict(arguments))
    assert found["state"] == "failed" and not job.exists()
    _merge(job, 1)
    assert freeze.verify(job)["status"] == "verified"
