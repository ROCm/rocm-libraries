# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``audit_trace`` resolves relative paths per process and fails closed when it cannot; at
the end, what the guard itself refuses and logs inside a process."""

import glob
import os
import shutil

import pytest
from kintsugi.advisor.zeroshot import guard

DENIED = "/data/earlier"


def _audit(lines, initial_cwd=None, watch=()):
    rules = guard.LibraryFree(denied_roots=[DENIED])
    return guard.audit_trace(lines, rules, initial_cwd, watch=watch)


def test_relative_open_after_chdir_into_denied_root_is_a_violation():
    result = _audit(
        [
            'chdir("/data") = 0\n',
            'chdir("earlier") = 0\n',
            'openat(AT_FDCWD, "lib.yaml", O_RDONLY) = 3\n',
        ],
        initial_cwd="/work",
    )
    assert [v["path"] for v in result["violations"]] == ["/data/earlier/lib.yaml"]
    assert result["status"] == "violations"


def test_child_inherits_cwd_from_clone():
    result = _audit(
        [
            '100 chdir("/data/earlier") = 0\n',
            "100 clone(child_stack=NULL, flags=SIGCHLD) = 101\n",
            '100 chdir("/work") = 0\n',
            '101 openat(AT_FDCWD, "x.yaml", O_RDONLY) = 3\n',
        ],
        initial_cwd="/work",
    )
    assert [(v["path"], v["call"]) for v in result["violations"]] == [
        ("/data/earlier/x.yaml", "openat")
    ]


def test_split_clone_lines_and_child_seen_before_parent_resumes():
    result = _audit(
        [
            'chdir("/data/earlier") = 0\n',
            "[pid 200] clone3({flags=CLONE_VM, exit_signal=SIGCHLD}, 88 <unfinished ...>\n",
            '[pid 201] open("a.dat", O_RDONLY) = 4\n',
            "[pid 200] <... clone3 resumed>) = 201\n",
        ],
        initial_cwd="/work",
    )
    assert [v["path"] for v in result["violations"]] == ["/data/earlier/a.dat"]
    assert result["unresolved"] == []


def test_split_chdir_takes_effect_when_it_resumes():
    result = _audit(
        [
            '[pid 7] chdir("/data/earlier" <unfinished ...>\n',
            "[pid 7] <... chdir resumed>) = 0\n",
            '[pid 7] stat("b", {st_mode=S_IFREG}) = 0\n',
        ],
        initial_cwd="/work",
    )
    assert [m["path"] for m in result["metadata"]] == ["/data/earlier", "/data/earlier/b"]


def test_untracked_dirfd_is_unresolved():
    result = _audit(['openat(5, "x", O_RDONLY) = 6\n'], initial_cwd="/work")
    assert result["status"] == "inconclusive"
    assert result["unresolved"][0]["path"] == "x"
    assert "dirfd 5" in result["unresolved"][0]["why"]


def test_tracked_and_annotated_dirfds_resolve():
    result = _audit(
        [
            'openat(AT_FDCWD, "/data/earlier", O_RDONLY|O_DIRECTORY) = 5\n',
            'openat(5, "x", O_RDONLY) = 6\n',
            'openat(9</data/earlier/sub>, "y", O_RDONLY) = 7\n',
        ],
        initial_cwd="/work",
    )
    assert [v["path"] for v in result["violations"]] == [
        "/data/earlier",
        "/data/earlier/x",
        "/data/earlier/sub/y",
    ]
    assert result["unresolved"] == []


def test_fchdir_to_tracked_fd_moves_cwd_and_unknown_fd_loses_it():
    lines = [
        'openat(AT_FDCWD, "/data/earlier", O_RDONLY|O_DIRECTORY) = 5\n',
        "fchdir(5) = 0\n",
        'open("x", O_RDONLY) = 6\n',
        "fchdir(42) = 0\n",
        'open("y", O_RDONLY) = 7\n',
    ]
    result = _audit(lines, initial_cwd="/work")
    assert "/data/earlier/x" in [v["path"] for v in result["violations"]]
    assert [u["path"] for u in result["unresolved"]] == ["y"]


def test_relative_path_without_initial_cwd_is_unresolved():
    result = _audit(['openat(AT_FDCWD, "lib.yaml", O_RDONLY) = 3\n'])
    assert result["status"] == "inconclusive"
    assert result["unresolved"][0]["pid"] is None


def test_unknown_second_root_pid_is_unresolved():
    lines = ['10 open("a", O_RDONLY) = 3\n', '11 open("b", O_RDONLY) = 3\n']
    result = _audit(lines, initial_cwd="/work")
    assert [u["pid"] for u in result["unresolved"]] == [11]


def test_clean_trace_with_initial_cwd():
    result = _audit(
        [
            'openat(AT_FDCWD, "out/kernel.s", O_WRONLY|O_CREAT, 0644) = 3\n',
            'execve("/usr/bin/clang", ["clang"], 0x0 /* 3 vars */) = 0\n',
            "+++ exited with 0 +++\n",
        ],
        initial_cwd="/work",
    )
    assert result["status"] == "clean"
    assert result["violations"] == result["metadata"] == result["unresolved"] == []
    assert result["lines"] == 3


def test_failed_chdir_keeps_cwd():
    result = _audit(
        [
            'chdir("/data/earlier") = -1 ENOENT (No such file or directory)\n',
            'open("x", O_RDONLY) = 3\n',
        ],
        initial_cwd="/work",
    )
    assert result["violations"] == []
    assert result["status"] == "clean"
    # nor does a failed fchdir lose it, as one to an unknown descriptor that succeeded would
    refused = ["fchdir(42) = -1 EBADF (Bad file descriptor)\n", 'open("x", O_RDONLY) = 3\n']
    result = _audit(refused, initial_cwd="/work")
    assert result["status"] == "clean" and result["unresolved"] == []


def test_absolute_paths_checked_without_initial_cwd():
    result = _audit(['open("/data/earlier/z", O_RDONLY) = 3\n'])
    assert result["status"] == "violations"
    assert result["unresolved"] == []


# --- what cannot be read is never clean -------------------------------------------------------


def test_an_empty_trace_and_garbage_are_inconclusive():
    empty = _audit([], initial_cwd="/work")
    assert empty["status"] == "inconclusive" and empty["events"] == 0 and empty["unparsed"] == []
    garbage = _audit(["not a trace\n", "\n", "<html>\n"], initial_cwd="/work")
    assert garbage["status"] == "inconclusive" and garbage["events"] == 0
    assert [entry["line"] for entry in garbage["unparsed"]] == ["not a trace", "<html>"]
    mixed = _audit(['open("/work/a", O_RDONLY) = 3\n', "garbage\n"])
    assert mixed["status"] == "inconclusive" and mixed["events"] == 1 and mixed["lines"] == 2


def test_a_resumed_call_without_its_start_is_unparsed():
    result = _audit(
        [
            '7 open("/work/a", O_RDONLY) = 3\n',
            '7 <... openat resumed>, "lib.yaml", O_RDONLY) = 4\n',
        ],
        initial_cwd="/work",
    )
    assert result["status"] == "inconclusive" and result["events"] == 1
    assert "start is not in the trace" in result["unparsed"][0]["why"]
    # A resumed call of another name does not consume the pending one.
    other = _audit(
        [
            '7 chdir("/data/earlier" <unfinished ...>\n',
            "7 <... openat resumed>) = 4\n",
            "7 <... chdir resumed>) = 0\n",
            '7 open("x", O_RDONLY) = 3\n',
        ],
        initial_cwd="/work",
    )
    assert len(other["unparsed"]) == 1
    assert [v["path"] for v in other["violations"]] == ["/data/earlier/x"]


def test_a_call_without_a_result_is_unparsed():
    cut = _audit(['open("/work/a", O_RDONL\n'], initial_cwd="/work")
    assert cut["status"] == "inconclusive" and cut["events"] == 0
    assert "without a result" in cut["unparsed"][0]["why"]
    # A path whose quote never closes hides where the call ends, whatever follows it.
    open_quote = _audit(['open("/work/a, O_RDONLY) = 3\n'], initial_cwd="/work")
    assert open_quote["status"] == "inconclusive" and open_quote["events"] == 0
    assert [entry["why"] for entry in open_quote["unparsed"]] == [cut["unparsed"][0]["why"]]


def test_a_path_call_that_never_resumed_is_unparsed_and_still_checked():
    result = _audit(
        [
            '5 open("/work/a", O_RDONLY) = 3\n',
            '5 openat(AT_FDCWD, "/data/earlier/a.yaml", O_RDONLY <unfinished ...>\n',
        ]
    )
    assert [v["path"] for v in result["violations"]] == ["/data/earlier/a.yaml"]
    assert "never resumed" in result["unparsed"][0]["why"] and result["events"] == 1
    allowed = _audit(
        ['5 open("/work/a", O_RDONLY) = 3\n', '5 stat("/work/b", <unfinished ...>\n'],
    )
    assert allowed["status"] == "inconclusive" and allowed["violations"] == []
    # A wait or a read left unfinished at the end of a trace is ordinary.
    waiting = _audit(['5 open("/work/a", O_RDONLY) = 3\n', "5 wait4(-1,  <unfinished ...>\n"])
    assert waiting["status"] == "clean" and waiting["unparsed"] == []
    # A call the process left unfinished before its next one never resumed either.
    superseded = _audit(
        [
            '5 openat(AT_FDCWD, "/data/earlier/a.yaml", O_RDONLY <unfinished ...>\n',
            '5 stat("/work/b", <unfinished ...>\n',
            "5 <... stat resumed>{st_mode=S_IFREG}) = 0\n",
        ]
    )
    assert [v["path"] for v in superseded["violations"]] == ["/data/earlier/a.yaml"]
    assert [entry["why"] for entry in superseded["unparsed"]] == [
        "openat never resumed: its result is unknown"
    ]
    assert superseded["events"] == 1


@pytest.mark.parametrize(
    "quoted, path",
    [
        (r"/data/\145arlier/lib.yaml", "/data/earlier/lib.yaml"),
        ("".join(f"\\x{byte:02x}" for byte in b"/data/earlier/lib.yaml"), "/data/earlier/lib.yaml"),
        (r"/data/earlier/\1x", "/data/earlier/\x01x"),
        (r"/data/earlier/a\"b\\c\n", '/data/earlier/a"b\\c\n'),
        (r"/work/\56./data/earlier/z", "/data/earlier/z"),
    ],
)
def test_escaped_paths_are_decoded_before_the_rules(quoted, path):
    result = _audit([f'openat(AT_FDCWD, "{quoted}", O_RDONLY) = 3\n'])
    assert [v["path"] for v in result["violations"]] == [path]
    assert result["status"] == "violations" and result["unparsed"] == []


def test_an_unknown_escape_or_a_cut_path_is_unparsed():
    escape = _audit([r'open("/work/\q", O_RDONLY) = 3' + "\n"])
    assert escape["status"] == "inconclusive" and "escape" in escape["unparsed"][0]["why"]
    cut = _audit(['open("/data/ear"..., O_RDONLY) = 3\n'])
    assert cut["status"] == "inconclusive" and "cut the path short" in cut["unparsed"][0]["why"]
    assert cut["violations"] == []


def test_a_path_that_is_not_a_string_is_unparsed_unless_the_call_failed():
    raw = _audit(["openat(0xffffff9c, 0x7ffd1000, 0x80000, 0) = 3\n"], initial_cwd="/work")
    assert raw["status"] == "inconclusive" and "not a string" in raw["unparsed"][0]["why"]
    failed = _audit(["open(NULL, O_RDONLY) = -1 EFAULT (Bad address)\n"], initial_cwd="/work")
    assert failed["status"] == "clean" and failed["events"] == 1


def test_the_opened_fd_path_is_checked():
    result = _audit(
        [
            'openat(AT_FDCWD, "/safe/a", O_RDONLY) = 3</data/earlier/forbidden.txt>\n',
            "fchdir(3) = 0\n",
        ]
    )
    assert result["status"] == "violations"
    found = result["violations"][0]
    assert found["path"] == "/data/earlier/forbidden.txt" and found["via"] == "/safe/a"
    # A denied argument path is reported once, as itself.
    once = _audit(['openat(AT_FDCWD, "/data/earlier/a", O_RDONLY) = 3</data/earlier/b>\n'])
    assert [v["path"] for v in once["violations"]] == ["/data/earlier/a"]
    # A failed open has no fd, and other fd kinds are not paths.
    quiet = _audit(
        [
            'openat(AT_FDCWD, "/safe/a", O_RDONLY) = -1 ENOENT (No such file or directory)\n',
            'openat(AT_FDCWD, "/safe/b", O_RDONLY) = 4<pipe:[77]>\n',
            'openat(AT_FDCWD, "/safe/c", O_RDONLY) = 5</safe/c (deleted)>\n',
        ]
    )
    assert quiet["status"] == "clean"


def test_fd_paths_resolve_what_the_cwd_cannot():
    result = _audit(
        [
            '9 openat(AT_FDCWD, "x", O_RDONLY) = 3</work/x>\n',
            '9 openat(AT_FDCWD</data/earlier>, "y", O_RDONLY) = -1 ENOENT (No such file)\n',
            '9 stat("z", {st_mode=S_IFREG}) = 0\n',
        ]
    )
    assert result["unresolved"] == []
    assert [v["path"] for v in result["violations"]] == ["/data/earlier/y"]
    assert [m["path"] for m in result["metadata"]] == ["/data/earlier/z"]


def test_strace_notes_and_timestamps_are_read():
    result = _audit(
        [
            '5 13:38:11.150260 openat(AT_FDCWD</work>, "a", O_RDONLY) = 3</work/a> <0.000164>\n',
            "5 13:38:11.150300 --- SIGCHLD {si_signo=SIGCHLD, si_code=CLD_EXITED} ---\n",
            "strace: Process 6 attached\n",
            " > /usr/lib/libc.so.6(__open64+0x4f) [0x114e5f]\n",
            "5 umask(0)                         = 022\n",
            "5 brk(NULL)                        = 0x55d5c7e5d000\n",
            "5      0.000474 exit_group(0)              = ?\n",
            "5 +++ exited with 0 +++\n",
            "\n",
        ]
    )
    assert result["status"] == "clean" and result["unparsed"] == []
    assert result["events"] == 4 and result["lines"] == 9
    assert result["processes"] == {5: {"parent": None, "exited": True}}


# --- processes and watched paths --------------------------------------------------------------


def test_processes_record_parents_and_exits():
    result = _audit(
        [
            '100 execve("/usr/bin/python3", ["python3"], 0x7ffd /* 3 vars */) = 0\n',
            "100 clone3({flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_THREAD}, 88) = 101\n",
            "101 vfork( <unfinished ...>\n",
            '102 execve("/usr/bin/python3", ["python3"], 0x7ffd /* 3 vars */ <unfinished ...>\n',
            "101 <... vfork resumed>)             = 102\n",
            "102 <... execve resumed>)            = 0\n",
            "102 exit_group(0)                    = ?\n",
            "102 +++ exited with 0 +++\n",
            "103 +++ killed by SIGKILL +++\n",
            "101 exit(0)                          = ?\n",
            "100 --- SIGCHLD {si_signo=SIGCHLD, si_pid=102} ---\n",
            "100 clone(child_stack=NULL, flags=SIGCHLD) = -1 EAGAIN (Resource unavailable)\n",
        ],
        initial_cwd="/work",
    )
    assert result["processes"] == {
        100: {"parent": None, "exited": False},
        # 101 counts as exited by its own exit call, since strace -qq hides the exit line.
        101: {"parent": 100, "exited": True},
        102: {"parent": 101, "exited": True},
        103: {"parent": None, "exited": True},
    }
    assert result["status"] == "clean"
    # An exit call the trace ends in, never resumed, is the process's exit all the same.
    cut = _audit(['9 open("/work/a", O_RDONLY) = 3\n', "9 exit_group(0 <unfinished ...>\n"])
    assert cut["processes"] == {9: {"parent": None, "exited": True}}
    assert cut["status"] == "clean" and cut["unparsed"] == []


def test_an_unprefixed_process_is_listed_under_its_later_pid():
    result = _audit(
        [
            'openat(AT_FDCWD, "a", O_WRONLY|O_CREAT, 0644) = 3\n',
            "clone(child_stack=NULL, flags=CLONE_CHILD_SETTID|SIGCHLD, child_tidptr=0x1) = 201\n",
            '[pid 200] openat(AT_FDCWD, "b", O_RDWR) = 4\n',
            '[pid 201] openat(AT_FDCWD, "c", O_RDONLY) = 3\n',
            "[pid 201] +++ exited with 0 +++\n",
            "--- SIGCHLD {si_signo=SIGCHLD, si_pid=201} ---\n",
            "+++ exited with 0 +++\n",
        ],
        initial_cwd="/work",
        watch=["/work/a", "/work/b", "/work/c"],
    )
    assert result["processes"] == {
        200: {"parent": None, "exited": True},
        201: {"parent": 200, "exited": True},
    }
    assert result["watched"] == {"/work/a": [200], "/work/b": [200]}
    assert result["unresolved"] == []
    alone = _audit(['open("/work/a", O_RDONLY) = 3\n', "+++ exited with 0 +++\n"])
    assert alone["processes"] == {None: {"parent": None, "exited": True}}


def test_watch_lists_the_pids_that_opened_a_path_for_writing():
    result = _audit(
        [
            '10 chdir("/job") = 0\n',
            '10 openat(AT_FDCWD, "record.json", O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC, 0666) = 3\n',
            "10 clone(child_stack=NULL, flags=SIGCHLD) = 11\n",
            '11 openat(AT_FDCWD, "record.json", O_RDONLY|O_CLOEXEC) = 3\n',
            '11 openat(AT_FDCWD, "./sub/../record.json", O_RDWR) = 4\n',
            '11 openat(AT_FDCWD, "audit.json", O_WRONLY|O_CREAT, 0666) = -1 EACCES (Denied)\n',
            '11 creat("/job/other.json", 0644) = 5\n',
            '11 openat(AT_FDCWD, "/tmp/x", O_RDWR) = 6</job/linked.json>\n',
            '11 openat2(AT_FDCWD, "two.json", {flags=O_WRONLY|O_CREAT, mode=0600}, 24) = 7\n',
        ],
        initial_cwd="/work",
        watch=[
            "/job/record.json",
            "/job/audit.json",
            "/job/other.json",
            "/job/linked.json",
            "/job/two.json",
            "/job/never.json",
        ],
    )
    assert result["watched"] == {
        "/job/record.json": [10, 11],
        "/job/other.json": [11],
        "/job/linked.json": [11],
        "/job/two.json": [11],
    }
    assert _audit(['open("/work/a", O_RDONLY) = 3\n'])["watched"] == {}


JOB_SCRIPT = """
import json, multiprocessing, os, sys, threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def work(path):
    Path(path).write_text("{}")
    return os.getpid()


def job(out, pids):
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=context) as pool:
        pids += [pool.submit(work, str(out / f"record_{i}.json")).result() for i in range(2)]
    (out / "job.json").write_text(json.dumps({"server": os.getpid(), "workers": pids}))


if __name__ == "__main__":
    found = []
    thread = threading.Thread(target=job, args=(Path(sys.argv[1]), found))
    thread.start()
    thread.join()
"""


def _real_trace(tmp_path, name, *options):
    """Trace a process shaped like the server, a job thread that runs a spawn pool."""
    import json
    import subprocess
    import sys

    out, script, trace = tmp_path / name, tmp_path / "job.py", tmp_path / f"{name}.strace"
    out.mkdir()
    script.write_text(JOB_SCRIPT)
    strace = ["strace", "-f", *options, "-o"]
    # Whether strace may trace here is asked of an empty program. Past that, a job that does
    # not end well is a failure of this test, not a missing tracer.
    probe = [*strace, os.devnull, sys.executable, "-c", ""]
    if subprocess.run(probe, capture_output=True, timeout=300, check=False).returncode != 0:
        pytest.skip("strace cannot trace a process here")
    command = [*strace, str(trace), sys.executable, str(script), str(out)]
    run = subprocess.run(command, capture_output=True, timeout=300, check=False)
    assert run.returncode == 0 and (out / "job.json").exists(), run.stderr[-2000:]
    recorded = json.loads((out / "job.json").read_text())
    records = [str(out / f"record_{index}.json") for index in range(2)]
    review = guard.audit_trace(
        trace.read_text(errors="replace").splitlines(True),
        guard.LibraryFree(denied_roots=[str(tmp_path / "denied")]),
        initial_cwd=str(tmp_path),
        watch=[str(out / "job.json"), *records],
    )
    return out, recorded, records, review


@pytest.mark.skipif(__import__("shutil").which("strace") is None, reason="needs strace")
def test_a_real_trace_ties_each_worker_to_the_server_and_a_file_only_trace_does_not(tmp_path):
    def ancestors(review, pid):
        found = []
        while pid is not None and pid not in found:
            found.append(pid)
            pid = review["processes"][pid]["parent"]
        return found

    filtered = ("-y", "-e", "trace=%file,%process,chdir,fchdir")
    out, recorded, records, review = _real_trace(tmp_path, "full", *filtered)
    assert review["unparsed"] == [] and review["status"] == "clean", review["unparsed"][:3]
    assert review["watched"][str(out / "job.json")]
    for pid, record in zip(recorded["workers"], records):
        assert review["watched"][record] == [pid] and review["processes"][pid]["exited"]
        # The worker was spawned by the job thread, which the server's main thread created.
        assert recorded["server"] in ancestors(review, pid)
    # Without the process events no worker can be tied to the server.
    out, recorded, _, review = _real_trace(tmp_path, "files", "-qq", "-e", "trace=%file")
    for pid in recorded["workers"]:
        assert ancestors(review, pid) == [pid] and not review["processes"][pid]["exited"]


# --- the guard inside a process --------------------------------------------------------------


@pytest.mark.parametrize(
    "event, access, refused",
    [
        ("os.scandir", lambda earlier, mine: os.scandir(earlier), "earlier"),
        ("os.walk", lambda earlier, mine: next(os.walk(earlier)), "earlier"),
        ("glob.glob", lambda earlier, mine: glob.glob(f"{earlier}/*.yaml"), "earlier/*.yaml"),
        (
            "shutil.copyfile",
            lambda earlier, mine: shutil.copyfile(earlier / "lib.yaml", mine / "copy.yaml"),
            "earlier/lib.yaml",
        ),
        (
            "shutil.copytree",
            lambda earlier, mine: shutil.copytree(earlier, mine / "copy"),
            "earlier",
        ),
        (
            "os.rename",  # the job's own file moved into the denied root, where the target counts
            lambda earlier, mine: os.rename(mine / "mine.yaml", earlier / "moved.yaml"),
            "earlier/moved.yaml",
        ),
    ],
)
def test_the_guard_refuses_to_list_copy_or_move_a_denied_path(
    tmp_path, monkeypatch, event, access, refused
):
    monkeypatch.delenv("KINTSUGI_DENY_PATHS", raising=False)
    earlier, mine = tmp_path / "earlier", tmp_path / "out"
    for directory in (earlier, mine):
        directory.mkdir()
    (earlier / "lib.yaml").write_text("x: 1\n")
    (mine / "mine.yaml").write_text("x: 1\n")
    with guard.LibraryFree(denied_roots=[earlier], allowed_roots=[mine]) as active:
        with pytest.raises(PermissionError, match="may not read"):
            access(earlier, mine)
    path = str(tmp_path / refused)
    reason = f"inside the denied library root {earlier}"
    assert active.violations == [{"event": event, "path": path, "reason": reason}]
    assert active.accessed[path] == 1 and active.report()["clean"] is False
    assert sorted(p.name for p in earlier.iterdir()) == ["lib.yaml"]
    assert sorted(p.name for p in mine.iterdir()) == ["mine.yaml"]


def test_the_access_log_counts_each_path_and_no_descriptor(tmp_path, monkeypatch):
    monkeypatch.delenv("KINTSUGI_DENY_PATHS", raising=False)
    plain, logic = tmp_path / "plain.txt", tmp_path / "mine.yaml"
    plain.write_text("ok")
    logic.write_text("x: 1\n")
    with guard.LibraryFree(allowed_roots=[tmp_path]) as active:
        descriptor = os.open(plain, os.O_RDONLY)
        checked = active.events
        with open(descriptor) as handle:  # no path, since it was checked when it was opened
            assert handle.read() == "ok"
        assert active.events == checked
        with open(os.fsencode(plain)) as handle:  # a byte path is the same file
            assert handle.read() == "ok"
        assert logic.read_text() == "x: 1\n"
    assert active.accessed[str(plain)] == 2 and active.accessed[str(logic)] == 1
    report = active.report()
    assert report["yaml_files_opened"] == [str(logic)] and report["clean"] is True
    assert report["events_checked"] == sum(active.accessed.values())
    assert report["distinct_paths"] == len(active.accessed)
