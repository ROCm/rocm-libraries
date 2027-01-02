# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Processes for the tests of a zero-shot build made in shares and merged (``test_shares``).

A share, a merge and a build on one host are each the driver's own command, run with the
stub generator of ``parallel_harness`` in a process that leads a session of its own, so that
a test can kill it and bounds its wait. ``STEER`` in the environment of such a process says
what it does besides. Its library processes note their starts and can be held until the
test releases them; the process itself can be held before it makes a directory, can open a
file its session guard denies, and notes what it opens under directories it is told to
watch. Nothing here waits for a time to pass. A test waits on those notes and on files.
"""

import contextlib
import errno
import faulthandler
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import always_on, coverage, driver, guard, provenance

from . import parallel_harness as harness

# JSON: {"notes": directory, "labels": [label], "hold": [library], "release": file,
# "refuse": file, "pause": [directory, release] or [directory, release, "made"],
# "closed": directory,
# "watch": [directory], "forms": {"names": [form], "epilogue": bool},
# "fingerprint": {part: value}, "leftover": [library], "package": directory,
# "cache": bool, "large": megabytes, "modelled": [library], "opens": {library: file}}
STEER = "SHARE_CASES"
MODULE = "kintsugi.tests.share_cases"
ARCH = harness.ARCH
LABELS = ("a", harness.REFUSE_ALL, "b")  # 12 libraries; every "refused" one fails
LAYOUTS = ("NN", "NT", "TN", "TT")
NAMES = [f"{label} {layout}" for label in LABELS for layout in LAYOUTS]
SHARE, MERGE = "--share", "--merge-shares"  # of the driver's command
OUTCOME = "outcome.json"  # what a share writes last
TREE = "tree"  # where an attempt holds its libraries' files, named as in the job
AUDIT = "library-free-audit.json"  # the audit of a command's own session
REFUSED = 2  # the command's status for what it refuses
# What a host states of itself, where the stub has no toolchain to state. Every command of
# a test is such a host, but for the parts its ``STEER`` gives another value.
FINGERPRINT = {
    "toolchain": "1" * 64,
    "compiler": {"name": "compiler", "sha256": "2" * 64},
    "generator": "3" * 64,
    "sources": "4" * 64,
    "package": "5" * 64,
    "scorer": "6" * 64,
    "profile": "7" * 64,
    "python": "3.12.0",
    "numpy": "2.0.0",
    "scipy": "1.14.0",
    "cpu": "a processor",
    "settings": {},
    "guard": {"deny_paths": [], "logic_root": None},
}
HOLD_S = 600.0  # a held process that no one releases goes on after this long


_REPLACE = os.replace  # this module's own, whatever a command's process keeps track of
# In a command's process, every directory it made and every file it removed, renamed or
# linked, as [operation, path, ...] in order, and the guards made for its session.
_CHANGES, _GUARDS = [], []


def steering():
    return json.loads(os.environ.get(STEER) or "{}")


def _note(steer, name, document):
    """Write the note ``name``, whole, into the notes directory of the test."""
    if steer.get("notes"):
        path = Path(steer["notes"], name)
        partial = path.with_name(f".{path.name}.{os.getpid()}")
        partial.write_text(json.dumps(document))
        _REPLACE(partial, path)


def _notes(directory, kind):
    found = []
    for path in sorted(Path(directory).glob(f"{kind}-*")):
        with contextlib.suppress(OSError, ValueError):
            found.append(json.loads(path.read_text()))
    return [note for note in found if isinstance(note, dict)]


def _waited(release, parent=None):
    """Wait until the file ``release`` exists (or this process lost ``parent``), and return
    why it went on."""
    deadline = time.monotonic() + HOLD_S
    while time.monotonic() < deadline:
        if os.path.exists(release):
            return "released"
        if parent is not None and os.getppid() != parent:
            return "orphaned"
        time.sleep(0.02)
    return "forgotten"


# --- the library processes -------------------------------------------------------------------


def worker(arch, label, layout, out_dir, deny, options):
    """``harness.worker`` in a library process, whose record also states the always-on
    settings it was given, as a real library's does. The ``STEER`` of its command steers it.
    Each start leaves a note (``starts``). A library of ``hold`` waits, before it
    synthesizes, until the test releases it (the file ``release``, or that name with
    ``-label-layout``) or its command is gone (``held``, ``unheld``). A library of
    ``leftover`` leaves, beside its files, a logic file its record does not report. With
    ``large`` every library's record holds that many megabytes of lines, the same for the
    same library. A library of ``opens`` opens that file while it synthesizes."""
    steer, name = steering(), f"{label} {layout}"
    mine = {"library": name, "pid": os.getpid(), "group": os.getpgid(0), "session": os.getsid(0)}
    mark = f"{label}-{layout}.{os.getpid()}.{os.urandom(3).hex()}"  # of this call alone
    _note(steer, f"start-{mark}", mine)
    if name in steer.get("hold", ()):
        # Its command is its parent and leads its session. It is read before the note below,
        # after which a test may kill that command.
        command = os.getsid(0)
        _note(steer, f"held-{mark}", mine)
        files = [steer["release"], f"{steer['release']}-{label}-{layout}"]
        deadline, why = time.monotonic() + HOLD_S, "forgotten"
        while time.monotonic() < deadline:
            if any(os.path.exists(file) for file in files):
                why = "released"
                break
            if os.getppid() != command:
                why = "orphaned"
                break
            time.sleep(0.02)
        _note(steer, f"unheld-{mark}", dict(mine, why=why))
    root = Path(options.get("stage") or out_dir)  # where this library's files go

    def synthesize(*arguments, **given):
        if name in steer.get("opens", {}):
            # Under the guard of this library's worker, which refuses what it denies.
            with contextlib.suppress(OSError):
                open(steer["opens"][name]).close()
        made = harness.synthesize(*arguments, **given)
        # The settings it was built with, as a library of the real generator states them.
        made["required_settings"] = always_on.parse(given.get("always_on")).as_dict()
        if steer.get("large"):
            made["notes"] = [
                hashlib.sha256(f"{name}/{line}".encode()).hexdigest()
                for line in range(steer["large"] << 14)  # 64 characters each
            ]
        return made

    harness.synth.synthesize = synthesize
    record = harness.REAL_WORKER(arch, label, layout, out_dir, deny, options)
    if name in steer.get("leftover", ()):
        # A logic file no record reports, as a library leaves that failed after it wrote one.
        left = root / driver.slug(label) / f"{arch}_left_{layout}.yaml"
        left.parent.mkdir(parents=True, exist_ok=True)
        left.write_text("left: by a library that failed\n")
    _note(steer, f"ended-{mark}", mine)
    return record


def starts(directory):
    """A note per library process that started, with its library, its pid, its process group
    and its session, which is its command's (a command started here leads one)."""
    return _notes(directory, "start")


def held(directory, session=None):
    """The notes of the libraries held so far, of the command ``session`` if given."""
    return [note for note in _notes(directory, "held") if session in (None, note["session"])]


def ended(directory):
    """The notes of the library processes that returned their record."""
    return _notes(directory, "ended")


def ran(directory, session=None):
    """``{library: library processes started}``, by the command ``session`` if given."""
    found = {}
    for note in starts(directory):
        if session in (None, note["session"]):
            found[note["library"]] = found.get(note["library"], 0) + 1
    return found


def paused(directory):
    """The pids of the commands that wait before they make a directory (``pause``)."""
    return [note["pid"] for note in _notes(directory, "paused")]


def did(directory, pid):
    """What the command ``pid`` did, as it said when it ended. ``opened`` is the paths its
    session guard lists, with those of the probes it absorbed (None if it ran under no
    guard). ``changed`` is ``[operation, path, ...]`` of every directory its process made
    and every file it removed, renamed or linked, in order, which no guard lists."""
    return next(note for note in _notes(directory, "did") if note["pid"] == pid)


def refusals(directory):
    """A note per file a command opened against its session guard (``refuse``). ``denied``
    is the error it got, None if the file was opened."""
    return _notes(directory, "refused")


def watched(directory):
    """The paths a command opened or listed under the directories it watches (``watch``)."""
    return sorted({note["path"] for note in _notes(directory, "watched")})


# --- the command, in a process of its own ----------------------------------------------------


def _place(path, dir_fd=None):
    """The absolute path a call names by a path, by the descriptor of a directory, or by a
    name in the directory of such a descriptor. None if that cannot be told."""
    try:
        if isinstance(path, int):
            return os.readlink(f"/proc/self/fd/{path}")
        name = os.fsdecode(path)
        if dir_fd is not None and not os.path.isabs(name):
            return os.path.normpath(os.path.join(os.readlink(f"/proc/self/fd/{dir_fd}"), name))
        return os.path.abspath(name)
    except (OSError, TypeError, ValueError):
        return None


def _kept(patch):
    """Keep track of what this process makes, removes, renames and links (``_CHANGES``),
    and of the guards made for its session (``_GUARDS``). ``did`` reads both."""

    def track(name, pairs):
        plain = getattr(os, name)

        def tracked(*arguments, **options):
            places = [
                _place(arguments[index], options.get(key))
                for index, key in pairs
                if index < len(arguments)
            ]
            _CHANGES.append([name, *places])
            return plain(*arguments, **options)

        patch.setattr(os, name, tracked)

    for name in ("mkdir", "remove", "unlink", "rmdir"):
        track(name, [(0, "dir_fd")])
    for name in ("rename", "replace", "link"):
        track(name, [(0, "src_dir_fd"), (1, "dst_dir_fd")])
    made = driver._guard

    def guarded(*arguments, **options):
        _GUARDS.append(made(*arguments, **options))
        return _GUARDS[-1]

    patch.setattr(driver, "_guard", guarded)


def _inject(patch, steer):
    """Apply what ``steer`` asks of this process. With ``pause``, ``[directory, release]``,
    the process makes the directory of that name only once the file ``release`` exists; with
    a third item it makes the directory and goes on from there only once that file exists.
    ``closed`` is a directory in which the process can make none, whoever runs it. With
    ``refuse`` the process opens this file once its session guard is on, which the guard
    denies. ``watch`` is directories; every file the process opens under one of them, and
    every listing of one of them or of a directory under them, leaves a note, whether
    the call names a path, a descriptor, or a name in the directory of a descriptor."""
    if steer.get("pause") or steer.get("closed"):
        target, release, *made = steer.get("pause") or (None, None)
        closed, plain_mkdir = steer.get("closed"), os.mkdir

        def mkdir(path, mode=0o777, *, dir_fd=None):
            place = _place(path, dir_fd)
            if closed and place and place.startswith(closed + os.sep):
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), os.fspath(path))
            if target is None or place != target:
                return plain_mkdir(path, mode, dir_fd=dir_fd)
            if made:
                plain_mkdir(path, mode, dir_fd=dir_fd)
            _note(steer, f"paused-{os.getpid()}", {"pid": os.getpid(), "directory": target})
            _waited(release)
            return None if made else plain_mkdir(path, mode, dir_fd=dir_fd)

        patch.setattr(os, "mkdir", mkdir)
    if steer.get("refuse"):

        def refused():
            deadline = time.monotonic() + HOLD_S
            while guard.active() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            denied = None
            try:
                open(steer["refuse"]).close()
            except OSError as error:
                denied = type(error).__name__
            _note(steer, f"refused-{os.getpid()}", {"pid": os.getpid(), "denied": denied})

        threading.Thread(target=refused, daemon=True).start()
    if steer.get("watch"):
        roots = [os.path.abspath(root) for root in steer["watch"]]
        seen = set()

        def noted(found):
            if not found or found in seen:
                return
            if not any(found == root or found.startswith(root + os.sep) for root in roots):
                return
            seen.add(found)
            name = hashlib.sha256(found.encode()).hexdigest()[:16]
            _note(steer, f"watched-{os.getpid()}-{name}", {"pid": os.getpid(), "path": found})

        def hook(event, arguments):
            if event in ("open", "os.listdir", "os.scandir") and arguments:
                if isinstance(arguments[0], (str, bytes, int, os.PathLike)):
                    noted(_place(arguments[0]))

        sys.addaudithook(hook)
        # For an open by a name in the directory of a descriptor, the event does not say which
        # directory, the call does.
        plain_open = os.open

        def opened(path, flags, mode=None, *, dir_fd=None):
            if dir_fd is not None:
                noted(_place(path, dir_fd))
            if mode is None:  # the mode ``os.open`` itself gives
                return plain_open(path, flags, dir_fd=dir_fd)
            return plain_open(path, flags, mode, dir_fd=dir_fd)

        patch.setattr(os, "open", opened)


def _host(patch, steer):
    """What every command of a test is, a session without a server and a host with the
    fingerprint of this module, but for the parts ``steer`` changes. With ``cache`` it
    probes the types (the fakes' rows) and keeps them where its environment says, which
    no command does else. With ``package`` the process states its session itself, as a
    command does, and takes that directory for the package whose sources it states, so
    that no test puts a file into the real one."""
    if steer.get("package"):
        package = Path(steer["package"])
        patch.setattr(provenance, "PACKAGE", package)
        for function in (provenance.source_files, provenance.sources, provenance.git_state):
            patch.setattr(function, "__defaults__", (package, *function.__defaults__[1:]))
    else:
        patch.setattr(provenance, "base", lambda **_: {"server": provenance.server_mode(True, [])})
    if steer.get("cache"):
        # The types as a host has them that did not probe them yet, which are the rows of the
        # fakes, by way of the cache directory its environment names.
        rows = coverage._MATRIX[ARCH]
        patch.setattr(coverage, "_MATRIX", {})
        patch.setattr(coverage, "_compute_matrix", lambda arch, progress, workers=1: rows)
        patch.setattr(coverage, "_cache_key", lambda arch: {"arch": arch, "generator": "stub"})
    else:
        patch.delenv(coverage.CACHE_ENV, raising=False)
    with contextlib.suppress(ImportError):  # a tree without shares builds on one host
        from kintsugi.advisor.zeroshot import shares as module

        stated = dict(FINGERPRINT, **steer.get("fingerprint", {}))
        patch.setattr(module, "fingerprint", lambda arch, job=None: json.loads(json.dumps(stated)))


def install(patch, labels=LABELS, steer=None):
    """The stub in place of the generator, for the command in this process. These are the job
    fakes of ``harness.install`` with this module's worker."""
    harness.install(patch, labels)
    patch.setattr(driver, "_worker", worker)
    _host(patch, steer or {})
    if "modelled" in (steer or {}):
        # The libraries the build expects to take longest are those the scorer models.
        for row in coverage._MATRIX[ARCH]:
            for layout, verdict in row["layouts"].items():
                verdict["ranked_by_origami"] = f"{row['type']} {layout}" in steer["modelled"]


def install_forms(patch, names, epilogue, steer=None):
    """The job fakes of ``test_forms`` for the command in this process, one type with the
    forms ``names``. Without ``epilogue`` its base libraries lack the default epilogue, so
    the forms planned for them are built as libraries of their own once those are
    built. The libraries are made in this process."""
    from . import test_forms as forms
    from . import zeroshot_fakes as fakes

    forms.install(patch, [forms.scoped(forms.F16, name) for name in names], epilogue=epilogue)
    patch.setattr(fakes.Pool, "worker", _staged(fakes.Pool.worker))
    _host(patch, steer or {})


def _staged(fake):
    """The fake worker ``fake`` as a library's worker of the driver is. Its record states
    the architecture, the always-on settings and the form it was given; its audit is
    written by the guard such a worker runs under; and given a stage it writes every file
    under the stage, while its record, and the record file it stores, name the paths of
    the job."""

    def staged(arch, label, layout, out_dir, deny, options):
        stage = options.get("stage")
        place = Path(stage or out_dir)
        rest = {name: value for name, value in options.items() if name != "stage"}
        made = fake(arch, label, layout, str(place), deny, rest)
        written = made.pop("written")
        tag = driver._tag(layout, options.get("mx"))
        audit = place / "audit" / f"{driver.slug(label)}_{tag}.json"
        audit.unlink()  # the fake's own, since the guard's writer makes the file
        written[f"audit/{audit.name}"] = driver._guard(out_dir, deny, None, stage).write(audit)
        stated = json.loads(audit.read_text())
        made["file_read_audit"] = {
            "file": str(audit),
            "violations": len(stated["violations"]),
            "distinct_paths": stated["distinct_paths"],
            "clean": stated["clean"],
            "pid": stated["pid"],
        }
        made.update(
            arch=arch, required_settings=always_on.parse(options.get("always_on")).as_dict()
        )
        if options.get("form"):
            form = options["form"]
            names = (("name", "name"), ("class", "cls"), ("fields", "fields"), ("pins", "pins"))
            made["form"] = {stated: form[given] for stated, given in names}
        named = driver._renamed(made, str(place), str(out_dir)) if stage else made
        stored = f"{driver.slug(label)}/record_{tag}.json"
        data = (json.dumps(named, indent=1, default=str) + "\n").encode()
        (place / stored).write_bytes(data)
        return dict(named, written={**written, stored: hashlib.sha256(data).hexdigest()})

    return staged


CALL = "--call"  # in place of the command's arguments, for a build as a Python caller makes it


def _called(asked):
    """``driver.build_all`` as a Python caller makes it, with the stub. ``asked`` holds
    ``job``, what to build there (``share`` as ``[K, N]``, ``merge`` as N, or neither for a
    build on one host), ``out`` (the directory given to ``build_all`` if not the job) and the
    caller's ``deny``, ``request`` and ``types``; with ``mcp`` the build is the MCP call's
    (``_served``). Returns the command's status for the same end, which is REFUSED for what
    ``build_all`` refuses before it writes (a ShareError, a ValueError, a directory that
    exists)."""
    from kintsugi.advisor.zeroshot import shares

    job = asked["job"]
    if asked.get("mcp"):
        return _served(job)
    given = {
        "workers": 2,
        "progress": lambda message: print(message, file=sys.stderr, flush=True),
        "attestation": lambda: {"status": "guarded", "violations": 0},
        **{name: asked[name] for name in ("deny", "request", "types") if name in asked},
    }
    try:
        if "share" in asked:
            part = shares.Share(job, *asked["share"])
            part.reserve()
            driver.build_all(ARCH, asked.get("out", job), shares=part, **given)
            part.finish()
            return 0
        part = shares.Merge(job, asked["merge"]) if "merge" in asked else None
        found = driver.build_all(ARCH, asked.get("out", job), shares=part, **given)
        return 0 if found["verdict"]["status"] == "checks_passed" else 1
    except (shares.ShareError, ValueError, FileExistsError) as error:
        print(f"refused: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return REFUSED


def _served(job):
    """The MCP call that builds a library of every type, in a session without a logic tree
    whose work directory holds ``job``, into that directory. REFUSED if the call refused
    its arguments or its job failed; else the command's status for the job's verdict."""
    from kintsugi.mcp.server import Server

    job = Path(job)
    arguments = {
        "description": f"an Origami library of every data type for {ARCH}",
        "output_dir": job.name,
        "wait_seconds": 600,
    }
    try:
        found = Server(job.parent, library_free=True).handlers.call(
            "kintsugi_build_library", arguments
        )
    except ValueError as error:
        print(f"refused: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return REFUSED
    said = json.dumps(found, default=str)[:4000]
    if found.get("state") == "failed":
        print(f"refused: {said}", file=sys.stderr, flush=True)
        return REFUSED
    if found.get("state") not in ("succeeded", "checks_failed"):
        raise RuntimeError(f"the call built nothing: {said}")
    return 0 if found["state"] == "succeeded" else 1


def main(argv=None):
    """Run as ``RESULT ARGUMENT...``, the driver's command with those arguments and the stub,
    or with ``CALL JSON`` a call of ``driver.build_all`` (``_called``). ``{"exit": status}``
    goes to the file RESULT. Steered by ``STEER``."""
    from kintsugi.tests import share_cases as mine  # by its name, as the libraries import it

    argv = list(sys.argv[1:] if argv is None else argv)
    result, arguments = argv[0], argv[1:]
    steer = mine.steering()
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # ``finish`` asks where it waits
    with pytest.MonkeyPatch.context() as patch:
        if steer.get("forms"):
            mine.install_forms(patch, steer=steer, **steer["forms"])
        else:
            mine.install(patch, steer.get("labels", LABELS), steer)
        mine._kept(patch)
        mine._inject(patch, steer)
        try:
            if arguments[:1] == [CALL]:
                status = mine._called(json.loads(arguments[1]))
            else:
                status = driver.main(arguments)
        except SystemExit as stop:
            status = stop.code
        opened = sorted({path for kept in mine._GUARDS for path in kept.accessed})
        said = {"pid": os.getpid(), "opened": opened if mine._GUARDS else None}
        mine._note(steer, f"did-{os.getpid()}", dict(said, changed=list(mine._CHANGES)))
        Path(result).write_text(json.dumps({"exit": status}))
    return 0


class _Kept(subprocess.Popen):
    """A process whose end is read without taking it out of the process table, so that
    until ``kill`` has ended its session, its number cannot become another session's."""

    _ended = _swept = None

    def poll(self):
        if self._ended is None:
            with contextlib.suppress(ChildProcessError):
                found = os.waitid(os.P_PID, self.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                if found is not None:
                    killed = found.si_code in (os.CLD_KILLED, os.CLD_DUMPED)
                    self._ended = -found.si_status if killed else found.si_status
        return self._ended

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() > deadline:
                raise subprocess.TimeoutExpired(self.args, timeout)
            time.sleep(0.02)
        return self._ended

    @property
    def returncode(self):
        return self._ended

    @returncode.setter
    def returncode(self, value):
        """Set by ``subprocess``, which this class does not ask how the process ended."""

    def reap(self):
        """Take the process, which ended, out of the process table."""
        with contextlib.suppress(ChildProcessError):
            os.waitpid(self.pid, 0)
        self._swept = True


def _environment(cpus, steer, extra):
    """The environment of a command, with this interpreter's path, ``cpus`` as its CPU budget,
    no scheduler variable (the node's allocation is not the command's) and ``steer``."""
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("SLURM_")
    }
    environment["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
    environment["KINTSUGI_CPU_BUDGET"] = str(cpus)
    environment["KINTSUGI_WORKER_MEMORY_MB"] = "64"  # the slots asked for, whatever the memory
    environment[STEER] = json.dumps(steer or {})
    environment.update(extra or {})
    return environment


def start(arguments, result, log=None, steer=None, cpus=2, environment=None):
    """The driver's command with ``arguments`` in a session of its own; its status goes to
    the file ``result`` (``finish`` reads it), what it prints to ``log``."""
    with open(log or os.devnull, "ab") as output:
        return _Kept(
            [sys.executable, "-m", MODULE, str(result), *arguments],
            env=_environment(cpus, steer, environment),
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def _stat(pid):
    """``(state, parent, process group, session)`` of a process, None if it is gone."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
        return fields[0].decode(), int(fields[1]), int(fields[2]), int(fields[3])
    except (OSError, IndexError, ValueError):
        return None


def members(session):
    """The live processes of the session ``session``."""
    found = []
    for name in os.listdir("/proc"):
        status = _stat(int(name)) if name.isdigit() else None
        if status and status[0] != "Z" and status[3] == session:
            found.append(int(name))
    return sorted(found)


def alive(pid):
    """Whether the process ``pid`` still runs (one that ended and waits to be taken out of
    the process table does not)."""
    status = _stat(pid)
    return bool(status) and status[0] != "Z"


def _descriptor(pid):
    """A descriptor of the process ``pid``, or None where this Python has no ``pidfd_open``."""
    opener = getattr(os, "pidfd_open", None)
    return opener(pid) if opener else None


def _killed(pid, session):
    """Kill the process ``pid`` if it is of ``session``. The signal goes through a descriptor
    of that process, so that it cannot reach another one that got its number meanwhile, or
    by its number where this host gives no such descriptor."""
    try:
        descriptor = _descriptor(pid)
    except ProcessLookupError:
        return  # gone
    except OSError:
        descriptor = None
    try:
        if (_stat(pid) or [None] * 4)[3] != session:
            return
        if descriptor is None:
            os.kill(pid, signal.SIGKILL)
        else:
            signal.pidfd_send_signal(descriptor, signal.SIGKILL)
    except ProcessLookupError:
        pass  # gone meanwhile
    finally:
        if descriptor is not None:
            os.close(descriptor)


def kill(process, alone=False):
    """End a command started here with everything of its session, as a host that dies
    does; with ``alone`` the command's own process only, whose libraries then live on
    until this is called again. The command leaves the process table last, because while it
    is there its number names no other session."""
    if process._swept:
        return
    if alone:
        _killed(process.pid, process.pid)
        until(lambda: process.poll() is not None, f"process {process.pid} to end", 60)
        return

    def swept():
        found = members(process.pid)
        for pid in found:
            _killed(pid, process.pid)
        return not found and process.poll() is not None

    try:
        until(swept, f"the session of process {process.pid} to end", 60)
    finally:
        # Whatever became of the others, the command is this process's own child until
        # it is taken out of the process table, so its number is its own.
        with contextlib.suppress(OSError):
            os.kill(process.pid, signal.SIGKILL)
        process.reap()


def until(condition, what, timeout=120.0):
    """Wait until ``condition()`` is true; fail the test after ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail(f"timed out waiting for {what}")
        time.sleep(0.05)


def _asked(process, log):
    """Have a command that does not end print where every thread of it is (``main``
    registered the signal), and wait, a few seconds at most, until it has."""
    if not log:
        return
    size = os.path.getsize(log)
    with contextlib.suppress(OSError):
        descriptor = _descriptor(process.pid)
        if descriptor is None:
            os.kill(process.pid, signal.SIGUSR1)
        else:
            try:
                signal.pidfd_send_signal(descriptor, signal.SIGUSR1)
            finally:
                os.close(descriptor)
    deadline = time.monotonic() + 5
    while os.path.getsize(log) == size and time.monotonic() < deadline:
        time.sleep(0.05)


def finish(process, result, log=None, timeout=240.0):
    """The status of the command ``process`` (``start``). One that does not end in
    ``timeout`` seconds, or ends without having said how, fails the test; the first says
    in its log where it waited."""
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _asked(process, log)
        kill(process)
        pytest.fail(f"the command did not end in {timeout:g} s:\n{said(log)}")
    if process.returncode != 0 or not Path(result).is_file():
        pytest.fail(f"the command's process ended with {process.returncode}:\n{said(log)}")
    return json.loads(Path(result).read_text())["exit"]


def said(log, most=4000):
    """The end of what a command printed."""
    with contextlib.suppress(OSError):
        return Path(log).read_text(errors="replace")[-most:]
    return ""


# --- the files of a job and of its shares ----------------------------------------------------


def shares(job):
    """Where the shares of the job ``job`` are built."""
    return Path(f"{job}.shares")


def attempts(job, share, of):
    """The directories of the attempts of share ``share`` of ``of``, in the order of their
    names; ``complete`` are those that hold an outcome."""
    directory = shares(job) / f"{share}-of-{of}"
    return (
        sorted(path for path in directory.glob("*") if path.is_dir()) if directory.is_dir() else []
    )


def complete(job, share, of):
    return [path for path in attempts(job, share, of) if (path / OUTCOME).is_file()]


def listing(directory):
    """``{name: (size, time of the last write, sha256)}`` of the files under ``directory``,
    and of a file that cannot be read its size and time alone."""
    found = {}
    for path in sorted(Path(directory).rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        status = path.lstat()
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            digest = None
        found[path.relative_to(directory).as_posix()] = (status.st_size, status.st_mtime_ns, digest)
    return found


def record(job):
    """The job record of ``job``."""
    return json.loads((Path(job) / "zero-shot-job.json").read_text())


def _compared(root, result):
    """As ``harness.comparable`` between worker counts, for a job of the fakes. It leaves out
    the check that every solution UID is in one library (theirs repeat), and takes a logic
    file as its text (their UIDs are fixed)."""
    patterns = harness.VOLATILE + harness.WORKER_COUNT
    found = {"result": harness._masked(result, str(root), ("result",), patterns)}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if path.is_dir() or name.startswith("audit/"):
            continue
        if path.suffix == ".json":
            document = json.loads(path.read_text())
            found[name] = harness._masked(document, str(root), (name,), patterns)
        elif name not in ("FROZEN", "libraries.sha256"):
            found[name] = path.read_text().replace(str(root), "<out>")
    found["audits"] = sorted(path.name for path in (root / "audit").glob("*.json"))
    return found


def comparable(job, stub=True):
    """The job ``job`` as it must agree with another build of the same request, by the
    rules of ``harness.comparable`` between builds of different worker counts. It holds its
    record, every library record, every logic file, its freeze and the names of its files.
    Left out are the ``shards`` section of the record, which only a merged job has; the
    audit of the command's own session, which holds its process and the directories beside
    the job; and of what the record says of that session all but its status and its count.
    With ``stub`` the job is the stub generator's, else the fakes' (``_compared``)."""
    result = dict(record(job), out_dir=str(job))
    if stub:
        found = harness.comparable(result, across_workers=True)
    else:
        found = _compared(Path(job), result)
    for name in ("result", "zero-shot-job.json"):
        found[name].pop("shards", None)
        session = (found[name].get("file_read_audit") or {}).get("session")
        if isinstance(session, dict):
            kept = {key: session.get(key) for key in ("status", "violations")}
            found[name]["file_read_audit"]["session"] = kept
    found.pop(AUDIT, None)
    return found


def outcome(attempt):
    """The outcome of a complete attempt of a share."""
    return json.loads((Path(attempt) / OUTCOME).read_text())


def built(attempt):
    """``{library: its number in the plan}`` of a complete attempt, as its outcome says;
    AssertionError unless the attempt holds a record file of exactly those libraries (the
    stub's lie as ``<label>/record_<layout>.json``)."""
    rows = outcome(attempt)["libraries"]
    stated = {f"{row['type']} {row['layout']}": row["task"] for row in rows}
    files = sorted(
        f"{path.parent.name} {path.stem.split('_', 1)[1]}"
        for path in (Path(attempt) / TREE).rglob("record_*.json")
    )
    assert files == sorted(stated), (files, stated)
    return stated


# --- one library of the real generator, on one host and in shares ------------------------------


def one_real_library(tmp_path, monkeypatch, name, arch=None):
    """One library of the real generator in a job directory named ``name``, built on one
    host and built as a share of two and merged. Returns ``(merged, on one host)``, of each
    its libraries' type, layout, outcome and whether it has a logic file. ``arch`` names
    another architecture than that of ``test_budget_synthesis``."""
    from concurrent.futures import ProcessPoolExecutor

    from kintsugi.advisor.zeroshot import shares

    from . import zeroshot_fakes as fakes
    from .test_budget_synthesis import ARCH, LABEL, LAYOUTS

    ARCH = arch or ARCH
    fakes.install(monkeypatch, labels=(LABEL,), arch=ARCH)
    for layout, verdict in coverage._MATRIX[ARCH][0]["layouts"].items():
        verdict["ranked_by_origami"] = True
        if layout != LAYOUTS[0]:
            verdict["status"] = "excluded"
    monkeypatch.setattr(driver, "ProcessPoolExecutor", ProcessPoolExecutor)
    monkeypatch.setattr(shares, "fingerprint", lambda arch, job=None: dict(FINGERPRINT))
    build = {
        "workers": 1,
        "options": {"generations": 1, "offspring": 8},
        "progress": lambda _message: None,
        "attestation": lambda: {"status": "guarded", "violations": 0},
    }
    alone, job = tmp_path / "alone" / name, tmp_path / "shared" / name
    single = driver.build_all(ARCH, alone, **build)
    for number in (1, 2):
        share = shares.Share(job, number, 2)
        share.reserve()
        driver.build_all(ARCH, job, shares=share, **build)
        share.finish()
    merged = driver.build_all(ARCH, job, shares=shares.Merge(job, 2), **build)

    def rows(found):
        return [
            (r["type"], r["layout"], r["outcome"], bool(r["logic_file"]))
            for r in found["libraries"]
        ]

    return rows(merged), rows(single)


if __name__ == "__main__":
    sys.exit(main())
