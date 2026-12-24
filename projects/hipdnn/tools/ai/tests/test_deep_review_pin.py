# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for the hipdnn-deep-review pin.py helper, using a local bare repo as origin."""

import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "skills"
    / "hipdnn-deep-review"
    / "scripts"
    / "pin.py"
)


needs_posix_bash = pytest.mark.skipif(
    sys.platform == "win32",
    reason="a bare `bash` on Windows is WSL's, which cannot read C:\\ paths; env.sh is POSIX-shell only",
)


def _load_threads_tests():
    path = Path(__file__).with_name("test_deep_review_threads.py")
    spec = importlib.util.spec_from_file_location("deep_review_threads_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


threads_stub = _load_threads_tests()


@pytest.fixture
def pin():
    spec = importlib.util.spec_from_file_location("hipdnn_deep_review_pin", SCRIPT)
    assert spec and spec.loader, f"could not load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(*cmd, cwd=None, stdin=None):
    r = subprocess.run(cmd, cwd=cwd, input=stdin, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@pytest.fixture
def origin(tmp_path):
    """Bare origin with develop and feature (edits under hipdnn, tools, docs)."""
    work, bare = tmp_path / "work", tmp_path / "origin.git"
    run("git", "init", "-q", "-b", "develop", str(work))
    run("git", "init", "-q", "--bare", str(bare))
    g = ["git", "-C", str(work), "-c", "user.name=t", "-c", "user.email=t@t"]

    def put(rel, text):
        p = work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    put("README.md", "root\n")
    put("projects/hipdnn/src/a.cpp", "a\n")
    put("projects/hipdnn/tools/x.sh", "x\n")
    put("dnn-providers/p/b.cpp", "b\n")
    put("docs/guide.md", "g\n")
    run(*g, "add", "-A")
    run(*g, "commit", "-qm", "base")
    base = run(*g, "rev-parse", "HEAD")
    run(*g, "checkout", "-qb", "feat/one")
    put("projects/hipdnn/src/a.cpp", "a\nb\n")
    put("projects/hipdnn/tools/x.sh", "x\ny\n")
    put("docs/guide.md", "g\nh\n")
    put("README.md", "root2\n")
    run(*g, "add", "-A")
    run(*g, "commit", "-qm", "change")
    head = run(*g, "rev-parse", "HEAD")
    run(*g, "push", "-q", str(bare), "develop", "feat/one", f"{head}:refs/pull/7/head")
    return {"url": str(bare), "base": base, "head": head, "tmp": tmp_path}


def init_args(origin, *target, n=1):
    t = origin["tmp"]
    return [
        "init",
        "--evidence",
        str(t / "ev"),
        "--scratch",
        str(t / "scratch"),
        "--round",
        str(n),
        "--owner-repo",
        "o/r",
        "--remote-url",
        origin["url"],
        *target,
    ]


@pytest.mark.parametrize(
    "text,key",
    [
        ("develop..users/me/feat", "develop-users-me-feat"),
        ("feat/one", "feat-one"),
        ("v1.2", "v1.2"),
        (".hidden", "hidden"),
        ("x.lock", "x"),
        ("a b?c", "a-b-c"),
    ],
)
def test_key_derivation(pin, capsys, text, key):
    pin.main(["key", text])
    assert capsys.readouterr().out.strip() == key


def test_key_rejects_unusable(pin):
    with pytest.raises(SystemExit) as e:
        pin.main(["key", "."])
    assert "unusable review key" in str(e.value)


def test_init_branch(pin, origin):
    pin.main(init_args(origin, "--branch", "feat/one"))
    t = origin["tmp"]
    r1 = t / "ev" / "r1"
    pin_md = (r1 / "PIN.md").read_text()
    assert f"HEAD: {origin['head']}\n" in pin_md
    assert f"BASE: {origin['base']}\n" in pin_md
    assert "KEY: feat-one\n" in pin_md and "TARGET: develop\n" in pin_md
    assert sorted((r1 / "files.txt").read_text().split()) == [
        "README.md",
        "docs/guide.md",
        "projects/hipdnn/src/a.cpp",
        "projects/hipdnn/tools/x.sh",
    ]
    assert (r1 / "sparse.txt").read_text().split() == [
        "docs",
        "projects/hipdnn",
        "tools",
    ]
    assert "1\t0\tprojects/hipdnn/src/a.cpp" in (r1 / "numstat.txt").read_text()
    assert (r1 / "commits.txt").read_text().strip() == f"{origin['head']} change"
    head_wt, base_wt = t / "scratch/r1/head", t / "scratch/r1/base"
    assert (head_wt / "projects/hipdnn/src/a.cpp").read_text() == "a\nb\n"
    assert (base_wt / "projects/hipdnn/src/a.cpp").read_text() == "a\n"
    assert not (head_wt / "dnn-providers").exists()


def test_init_range_with_sha_side(pin, origin):
    pin.main(init_args(origin, "--range", f"{origin['base']}..feat/one"))
    pin_md = (origin["tmp"] / "ev/r1/PIN.md").read_text()
    assert (
        f"BASE: {origin['base']}\n" in pin_md and f"HEAD: {origin['head']}\n" in pin_md
    )
    assert f"TARGET: {origin['base']}\n" in pin_md
    assert "KEY: " + pin.derive_key(f"{origin['base']}..feat/one") + "\n" in pin_md


def test_init_range_branches(pin, origin):
    pin.main(init_args(origin, "--range", "develop..feat/one"))
    pin_md = (origin["tmp"] / "ev/r1/PIN.md").read_text()
    assert "KEY: develop-feat-one\n" in pin_md
    assert f"BASE: {origin['base']}\n" in pin_md


@needs_posix_bash
def test_env_sh_fresh_and_persistent_shell(pin, origin):
    pin.main(init_args(origin, "--branch", "feat/one"))
    env = origin["tmp"] / "ev/r1/env.sh"
    out = run("bash", "-c", f'. "{env}"; echo "$KEY $HEAD_SHORT $BASE"; pwd')
    key, short, base, cwd = out.split()
    assert (key, short, base) == ("feat-one", origin["head"][:12], origin["base"])
    assert cwd == str(env.parent.resolve())
    # A persistent shell sources it twice from different directories; quotes in values survive.
    pin_md = env.parent / "PIN.md"
    pin_md.write_text(pin_md.read_text() + "KNOWLEDGE: /tmp/it's here\n")
    script = (
        f'cd /\n. "{env}"\necho "$KNOWLEDGE"\ncd /tmp\n. "{env}"\necho "$KEY"\npwd\n'
    )
    out = run("bash", stdin=script).splitlines()
    assert out == ["/tmp/it's here", "feat-one", str(env.parent.resolve())]


@needs_posix_bash
def test_env_sh_stops_when_unset(pin, origin, tmp_path):
    pin.main(init_args(origin, "--branch", "feat/one"))
    env = origin["tmp"] / "ev/r1/env.sh"
    pin_md = env.parent / "PIN.md"
    pin_md.write_text(
        "".join(
            l for l in pin_md.read_text().splitlines(True) if not l.startswith("KEY:")
        )
    )
    r = subprocess.run(
        ["bash", "-c", f'. "{env}"; echo reached'], capture_output=True, text=True
    )
    assert r.returncode != 0 and "reached" not in r.stdout


def test_cleanup_removes_worktrees_and_refs(pin, origin):
    pin.main(init_args(origin, "--branch", "feat/one"))
    t = origin["tmp"]
    clone = t / "scratch/clone"
    assert run("git", "-C", str(clone), "for-each-ref", "refs/review/feat-one/")
    run(
        "git",
        "-C",
        str(clone),
        "update-ref",
        "refs/review/other/target",
        origin["base"],
    )
    merge = t / "scratch/DRIFT/merge"
    (merge / ".git").mkdir(parents=True)
    pin.main(["cleanup", "--evidence", str(t / "ev"), "--round", "1"])
    assert not (t / "scratch/r1/head").exists() and not (t / "scratch/r1/base").exists()
    assert not merge.exists()
    assert run("git", "-C", str(clone), "for-each-ref", "refs/review/feat-one/") == ""
    assert run("git", "-C", str(clone), "for-each-ref", "refs/review/other/")
    assert clone.is_dir()
    wts = run("git", "-C", str(clone), "worktree", "list", "--porcelain")
    assert wts.count("worktree ") == 1


class FakeGh:
    """Stub for pin.gh serving a PR whose file list and head are configurable."""

    def __init__(self, head, files, head_oid=None, base="develop", threads=()):
        self.head, self.files = head, files
        self.head_oid = head_oid or head
        self.base = base
        self.graphql = threads_stub.FakeGh(threads)

    def __call__(self, *args):
        if args[:2] == ("api", "user"):
            return "reviewer\n"
        if args[:2] == ("api", "graphql"):
            return self.graphql(*args)
        if "baseRefName" in args and "--jq" in args:
            return self.base + "\n"
        if args[:2] == ("pr", "view"):
            return json.dumps(
                {"title": "t", "body": "desc", "headRefOid": self.head_oid}
            )
        if args[0] == "api" and args[-1].endswith("/files"):
            half = len(self.files) // 2
            return "".join(
                json.dumps([{"filename": f} if isinstance(f, str) else f for f in part])
                for part in (self.files[:half], self.files[half:])
            )
        if args[0] == "api" and "--jq" in args:
            return "ci\tsuccess\thttp://x\n"
        return "[]"


PR_FILES = [
    "README.md",
    "docs/guide.md",
    "projects/hipdnn/src/a.cpp",
    "projects/hipdnn/tools/x.sh",
]


def test_pr_saves_artifacts(pin, origin, monkeypatch):
    monkeypatch.setattr(pin, "gh", FakeGh(origin["head"], PR_FILES))
    pin.main(init_args(origin, "--pr", "7"))
    r1 = origin["tmp"] / "ev/r1"
    assert "KEY: pr7\n" in (r1 / "PIN.md").read_text()
    assert (r1 / "pr/body.md").read_text() == "desc"
    assert [
        f["filename"] for f in json.loads((r1 / "pr/files.json").read_text())
    ] == PR_FILES
    assert (r1 / "pr/checks.tsv").read_text() == "ci\tsuccess\thttp://x\n"
    assert "Files: 4 (GitHub 4)\n" in (r1 / "PIN.md").read_text()
    pin_md = (r1 / "PIN.md").read_text()
    assert "Reviewer: reviewer\n" in pin_md and re.search(
        r"^Pinned: \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", pin_md, re.M
    )
    assert json.loads((r1 / "pr/threads.json").read_text())["threads"] == []


def test_pr_head_moved(pin, origin, monkeypatch):
    monkeypatch.setattr(pin, "gh", FakeGh(origin["head"], PR_FILES, head_oid="0" * 40))
    with pytest.raises(SystemExit) as e:
        pin.main(init_args(origin, "--pr", "7"))
    assert "head moved" in str(e.value)


def test_pr_file_count_mismatch(pin, origin, monkeypatch):
    monkeypatch.setattr(pin, "gh", FakeGh(origin["head"], PR_FILES[:3]))
    with pytest.raises(SystemExit) as e:
        pin.main(init_args(origin, "--pr", "7"))
    assert "file lists differ" in str(e.value)


def test_pr_file_sets_differ_with_equal_counts(pin, origin, monkeypatch):
    other = PR_FILES[:3] + ["docs/other.md"]
    monkeypatch.setattr(pin, "gh", FakeGh(origin["head"], other))
    with pytest.raises(SystemExit) as e:
        pin.main(init_args(origin, "--pr", "7"))
    assert "only git: ['projects/hipdnn/tools/x.sh']" in str(e.value)


def test_pr_rename_made_with_git_mv_passes_the_file_gate(pin, origin, monkeypatch):
    t = origin["tmp"]
    work = t / "renamer"
    run("git", "clone", "-q", "-b", "feat/one", origin["url"], str(work))
    g = ["git", "-C", str(work), "-c", "user.name=t", "-c", "user.email=t@t"]
    run(*g, "mv", "docs/guide.md", "docs/manual.md")
    run(*g, "commit", "-qm", "rename")
    renamed = run(*g, "rev-parse", "HEAD")
    run(*g, "push", "-q", origin["url"], "HEAD:refs/pull/8/head")
    files = [
        "README.md",
        "docs/manual.md",
        "projects/hipdnn/src/a.cpp",
        "projects/hipdnn/tools/x.sh",
    ]
    pr_files = [
        (
            {"filename": f, "previous_filename": "docs/guide.md"}
            if f.endswith("manual.md")
            else f
        )
        for f in files
    ]
    monkeypatch.setattr(pin, "gh", FakeGh(renamed, pr_files))
    pin.main(init_args(origin, "--pr", "8"))
    r1 = t / "ev/r1"
    assert "Files: 4 (GitHub 4)\n" in (r1 / "PIN.md").read_text()
    numstat = (r1 / "numstat.txt").read_text()
    assert "docs/guide.md" in numstat and "docs/manual.md" in numstat


def test_init_empty_diff_writes_an_empty_numstat(pin, origin):
    pin.main(init_args(origin, "--range", "develop..develop"))
    assert (origin["tmp"] / "ev/r1/numstat.txt").read_text() == ""


def test_init_clone_inside_another_repo_is_a_fresh_clone(pin, origin):
    t = origin["tmp"]
    outer = t / "outer"
    run("git", "init", "-q", str(outer))
    clone = outer / "clone"
    clone.mkdir()
    pin.main(init_args(origin, "--branch", "feat/one") + ["--clone", str(clone)])
    top = run("git", "-C", str(clone), "rev-parse", "--show-toplevel")
    assert Path(top).resolve() == clone.resolve()


def test_init_occupied_non_repo_clone_path_fails(pin, origin):
    clone = origin["tmp"] / "scratch" / "clone"
    clone.mkdir(parents=True)
    (clone / "stray.txt").write_text("x")
    with pytest.raises(SystemExit) as e:
        pin.main(init_args(origin, "--branch", "feat/one"))
    assert "is not a git clone" in str(e.value)


def test_cleanup_without_a_clone_is_a_no_op(pin, tmp_path, capsys):
    rd = tmp_path / "ev" / "r1"
    rd.mkdir(parents=True)
    (rd / "PIN.md").write_text(
        f"CLONE: {tmp_path / 'missing'}\nSCRATCH: {tmp_path / 's'}\nKEY: k\n"
    )
    pin.main(["cleanup", "--evidence", str(tmp_path / "ev"), "--round", "1"])
    assert "removed 0 worktrees, 0 refs" in capsys.readouterr().out


@needs_posix_bash
def test_env_sh_exports_gnu_grep(pin, origin):
    pin.main(init_args(origin, "--branch", "feat/one"))
    env = origin["tmp"] / "ev/r1/env.sh"
    assert run("bash", "-c", f'. "{env}"; "$GREP" --version | head -n1').startswith(
        "grep"
    )


@needs_posix_bash
def test_fullclone_checks_out_a_full_tree_and_cleanup_removes_it(pin, origin):
    pin.main(init_args(origin, "--branch", "feat/one"))
    t = origin["tmp"]
    env = t / "ev/r1/env.sh"
    head = t / "scratch/RUN/head"
    script = f'. "{env}"; mkdir -p "$SCRATCH/RUN"; fullclone "$SCRATCH/RUN/head" "$HEAD" && fullclone "$SCRATCH/RUN/head" "$BASE" && git -C "$SCRATCH/RUN/head" rev-parse HEAD'
    assert run("bash", "-c", script).splitlines()[-1] == origin["base"]
    assert (head / "projects/hipdnn/src/a.cpp").read_text() == "a\n"
    clone = t / "scratch/clone"
    assert (
        run("git", "-C", str(clone), "worktree", "list", "--porcelain").count(
            "worktree "
        )
        == 3
    )
    pin.main(["cleanup", "--evidence", str(t / "ev"), "--round", "1"])
    assert not head.exists()


def target_commit(origin, rel, text):
    """Add a commit to the origin's develop (the target) after the feature branched."""
    g = [
        "git",
        "-C",
        str(origin["tmp"] / "work"),
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
    ]
    run(*g, "checkout", "-q", "develop")
    path = origin["tmp"] / "work" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    run(*g, "add", "-A")
    run(*g, "commit", "-qm", f"target {rel}")
    run(*g, "push", "-q", origin["url"], "develop")
    return run(*g, "rev-parse", "HEAD")


def drift_lines(origin):
    text = (origin["tmp"] / "ev/r1/drift.txt").read_text()
    return text, dict(l.split(": ", 1) for l in text.splitlines() if ": " in l)


def test_drift_conflicting_target_triggers_and_names_paths(pin, origin):
    tip = target_commit(origin, "projects/hipdnn/src/a.cpp", "a\nc\n")
    pin.main(init_args(origin, "--branch", "feat/one"))
    text, fields = drift_lines(origin)
    assert fields["Target tip"] == tip
    assert fields["Merge"] == "conflicts"
    assert fields["Conflicts"] == "projects/hipdnn/src/a.cpp"
    assert fields["Trigger"] == "yes"
    assert "Touching commits: " + tip in text
    assert f"TARGET_TIP: {tip}\n" in (origin["tmp"] / "ev/r1/PIN.md").read_text()


def test_drift_target_commit_beside_a_changed_file_triggers_without_conflict(
    pin, origin
):
    target_commit(origin, "projects/hipdnn/src/b.cpp", "b\n")
    pin.main(init_args(origin, "--branch", "feat/one"))
    _, fields = drift_lines(origin)
    assert (fields["Merge"], fields["Conflicts"], fields["Trigger"]) == (
        "clean",
        "",
        "yes",
    )


def test_drift_unrelated_target_commit_does_not_trigger(pin, origin):
    target_commit(origin, "dnn-providers/q/other.cpp", "o\n")
    pin.main(init_args(origin, "--branch", "feat/one"))
    text, fields = drift_lines(origin)
    assert fields["Merge"] == "clean" and fields["Trigger"].startswith("no")
    assert "Touching commits" not in text


def test_drift_range_review_never_triggers(pin, origin):
    target_commit(origin, "projects/hipdnn/src/a.cpp", "a\nc\n")
    pin.main(init_args(origin, "--range", "develop..feat/one"))
    assert drift_lines(origin)[1]["Trigger"] == "no (range review)"


def test_drift_range_review_skips_merge_tree(pin, origin, monkeypatch):
    real = pin.rl.git

    def no_merge_tree(clone, *args, **kw):
        assert args[0] != "merge-tree"
        return real(clone, *args, **kw)

    monkeypatch.setattr(pin.rl, "git", no_merge_tree)
    pin.main(init_args(origin, "--range", "develop..feat/one"))
    assert drift_lines(origin)[1]["Trigger"] == "no (range review)"


def reopened_ledger(origin):
    """Evidence holding round 1 (pinned 2026-02-01) and a ledger whose findings link threads
    1 to 3."""
    ev = origin["tmp"] / "ev"
    (ev / "r1").mkdir(parents=True)
    (ev / "r1" / "PIN.md").write_text("Pinned: 2026-02-01T00:00:00Z\n")
    rl, ledger = threads_stub._load("reviewlib"), threads_stub._load("ledger")
    threads_stub.make_ledger(ev, rl, ledger)
    posted = ev / "posted.tsv"
    posted.write_text(
        "".join(
            f"{threads_stub.URL.format(n)}\t{fid}\n"
            for n, fid in ((1, "CORR-1"), (2, "CORR-2"), (3, "DOCS-1"))
        )
    )
    assert ledger.main(["link", str(ev), "1", "--from", str(posted)]) == 0
    return ev


def round_two_threads():
    t = threads_stub.thread
    return [
        t(1, replies=[("reviewer", "2026-02-02T00:00:00Z")]),
        t(2, replies=[("other", "2026-01-31T23:00:00Z")]),
        t(3, replies=[("author", "2026-02-03T00:00:00Z")]),
    ]


def test_round_two_init_lists_findings_with_replies_since_the_previous_pinned(
    pin, origin, monkeypatch
):
    ev = reopened_ledger(origin)
    monkeypatch.setattr(
        pin, "gh", FakeGh(origin["head"], PR_FILES, threads=round_two_threads())
    )
    pin.main(init_args(origin, "--pr", "7", "--reviewer", "author", n=2))
    r2 = ev / "r2"
    # Replies by the given reviewer ("author") never count; the stub's `gh api user`
    # login ("reviewer") is not used when --reviewer is given.
    assert (r2 / "reply-affected.txt").read_text() == "CORR-1\n"
    assert "Reviewer: author\n" in (r2 / "PIN.md").read_text()
    assert json.loads((r2 / "pr/threads.json").read_text())["reviewer"] == "author"


def test_round_two_init_since_overrides_the_previous_pinned(pin, origin, monkeypatch):
    ev = reopened_ledger(origin)
    monkeypatch.setattr(
        pin, "gh", FakeGh(origin["head"], PR_FILES, threads=round_two_threads())
    )
    pin.main(
        init_args(
            origin,
            "--pr",
            "7",
            "--reviewer",
            "author",
            "--since",
            "2026-01-31T00:00:00Z",
            n=2,
        )
    )
    assert (ev / "r2" / "reply-affected.txt").read_text() == "CORR-1\nCORR-2\n"


def _find_posix_bash():
    """Return a POSIX bash able to read host paths (Git Bash on Windows, bash on POSIX)."""
    if sys.platform != "win32":
        return shutil.which("bash")
    candidates = []
    git_exe = shutil.which("git")
    if git_exe:
        git_root = Path(git_exe).resolve().parent.parent
        candidates.extend(
            [
                git_root / "bin/bash.exe",
                git_root / "usr/bin/bash.exe",
                git_root.parent / "bin/bash.exe",
                git_root.parent / "usr/bin/bash.exe",
            ]
        )
    candidates.extend(
        [
            Path("C:/Program Files/Git/bin/bash.exe"),
            Path("C:/Program Files/Git/usr/bin/bash.exe"),
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _extract_leaks_shell_blocks():
    leaks_md = SCRIPT.parent.parent / "lanes" / "leaks.md"
    text = leaks_md.read_text(encoding="utf-8")
    m_lib = re.search(r'cat > "\$L/lib\.sh" <<\'EOF\'\n(.*?)\nEOF', text, re.S)
    m_search = re.search(r'cat >> "\$L/lib\.sh" <<\'EOF\'\n(.*?)\nEOF', text, re.S)
    m_load = re.search(
        r"(load_output\(\) \{.*?STOP: sweep loaded 0 bytes\" >&2; exit 1; \})",
        text,
        re.S,
    )
    assert m_lib and m_search and m_load
    return m_lib.group(1), m_search.group(1), m_load.group(1)


def test_env_sh_normalizes_windows_backslashes_for_path_vars(pin, tmp_path):
    """env.sh converts Windows backslash paths to POSIX slashes so awk/bash never see \\r/\\t/\\n."""
    bash_exe = _find_posix_bash()
    if not bash_exe:
        pytest.skip("no host-path POSIX bash available")
    r1 = tmp_path / "reviews" / "r1"
    r1.mkdir(parents=True)
    (r1 / "PIN.md").write_text(
        "SKILL: C:\\work\\reviews\\skill\n"
        "EVIDENCE: C:\\work\\reviews\\tmp\\new\\ev\n"
        "SCRATCH: C:\\work\\reviews\\tmp\\new\\scratch\n"
        "CLONE: C:\\work\\reviews\\clone\n"
        "KEY: pr123\n"
        "REPO: C:\\work\\reviews\\head\n"
        "REPO_BASE: C:\\work\\reviews\\base\n"
        "KNOWLEDGE: C:\\work\\reviews\\knowledge\n",
        encoding="utf-8",
        newline="\n",
    )
    (r1 / "env.sh").write_text(pin.ENV_SH, encoding="utf-8", newline="\n")
    env_posix = (r1 / "env.sh").as_posix()
    out = run(
        bash_exe,
        "-c",
        f'. "{env_posix}"; printf "%s\\n" "$SKILL" "$EVIDENCE" "$SCRATCH" "$CLONE" "$REPO" "$REPO_BASE" "$KNOWLEDGE" "$KEY"',
    ).splitlines()
    assert out == [
        "C:/work/reviews/skill",
        "C:/work/reviews/tmp/new/ev",
        "C:/work/reviews/tmp/new/scratch",
        "C:/work/reviews/clone",
        "C:/work/reviews/head",
        "C:/work/reviews/base",
        "C:/work/reviews/knowledge",
        "pr123",
    ]


def test_leaks_md_awk_handles_backslash_paths_without_silent_drop(tmp_path):
    """leaks.md uses ENVIRON[...] rather than awk -v so \\r/\\t/\\n segments never corrupt redirects."""
    bash_exe = _find_posix_bash()
    if not bash_exe:
        pytest.skip("no host-path POSIX bash available")
    lib_src, search_src, _ = _extract_leaks_shell_blocks()
    assert "awk -v A=" not in lib_src
    assert "awk -v ANCH=" not in search_src

    # Exercise meta(), records() (diff + history), and search() under a directory
    # containing \reviews\tmp\new segments.
    leak_dir = tmp_path / "reviews" / "tmp" / "new" / "LEAK"
    leak_dir.mkdir(parents=True)
    lib_sh = leak_dir / "lib.sh"
    lib_sh.write_text(
        lib_src + "\n" + search_src + "\n", encoding="utf-8", newline="\n"
    )
    terms = leak_dir / "terms.txt"
    terms.write_text(
        "secret_marker\ndiff_secret\nhist_secret\ncommit_secret\n",
        encoding="utf-8",
        newline="\n",
    )
    sample = tmp_path / "sample.md"
    sample.write_text(
        "clean line\nfound secret_marker here\n", encoding="utf-8", newline="\n"
    )
    diff_stream = tmp_path / "diff.patch"
    diff_stream.write_text(
        "diff --git a/src/a.cpp b/src/a.cpp\n"
        "--- a/src/a.cpp\n"
        "+++ b/src/a.cpp\n"
        "@@ -1,0 +2,1 @@\n"
        "+// diff_secret line\n",
        encoding="utf-8",
        newline="\n",
    )
    hist_stream = tmp_path / "hist.patch"
    hist_stream.write_text(
        "\x01deadbeef12345678\n"
        "author <a@example.com>\n"
        "commit_secret message\n"
        "diff --git a/src/b.cpp b/src/b.cpp\n"
        "--- /dev/null\n"
        "+++ b/src/b.cpp\n"
        "@@ -0,0 +1,1 @@\n"
        "+// hist_secret line\n",
        encoding="utf-8",
        newline="\n",
    )
    # Pass raw OS path (with backslashes on Windows) into L to prove ENVIRON handles it directly.
    l_var = str(leak_dir)
    script = (
        f'L="{l_var.replace(chr(92), chr(92) * 2)}"\n'
        f'GREP="$(command -v grep)"\n'
        f'. "{lib_sh.as_posix()}"\n'
        f': > "$L/pub.anchor"; : > "$L/pub.content"\n'
        f'meta "r1/REPORT.md" < "{sample.as_posix()}"\n'
        f'records < "{diff_stream.as_posix()}"\n'
        f'records < "{hist_stream.as_posix()}"\n'
        f'search -F "{terms.as_posix()}"\n'
    )
    out = run(bash_exe, "-c", script).splitlines()
    assert "r1/REPORT.md:2\t-\tsecret_marker" in out
    assert "src/a.cpp:2\tsrc/a.cpp\tdiff_secret" in out
    assert "commit deadbeef\t-\tcommit_secret" in out
    assert "deadbeef:src/b.cpp:1\t-\thist_secret" in out


def test_leaks_md_load_output_guards_missing_failed_and_empty_inputs(tmp_path):
    """load_output() loads review artifacts (skipping *-evidence/), fails on missing inputs,
    propagates meta() errors via `|| return 1`, and fails on 0-byte sweeps."""
    bash_exe = _find_posix_bash()
    if not bash_exe:
        pytest.skip("no host-path POSIX bash available")
    lib_src, search_src, load_src = _extract_leaks_shell_blocks()

    ev = tmp_path / "ev"
    r1 = ev / "r1"
    (r1 / "orient").mkdir(parents=True)
    (r1 / "verify" / "CORR-1-evidence").mkdir(parents=True)
    knowledge = tmp_path / "knowledge"
    pub = knowledge / "pr123-r1"
    pub.mkdir(parents=True)
    leak_dir = tmp_path / "scratch" / "LEAK"
    leak_dir.mkdir(parents=True)
    lib_sh = leak_dir / "lib.sh"
    lib_sh.write_text(
        lib_src + "\n" + search_src + "\n", encoding="utf-8", newline="\n"
    )

    def write_all(content):
        for p in (
            r1 / "REPORT.md",
            r1 / "COMMENTS.md",
            r1 / "CONTEXT.md",
            ev / "LEDGER.md",
            r1 / "orient" / "core.md",
            r1 / "verify" / "CORR-1.md",
            pub / "CONTEXT.md",
        ):
            p.write_text(content, encoding="utf-8", newline="\n")
        (r1 / "verify" / "CORR-1-evidence" / "local.md").write_text(
            "local_only_secret\n", encoding="utf-8", newline="\n"
        )

    def run_load(extra_setup=""):
        script = (
            f'EVIDENCE="{ev.as_posix()}"\n'
            f'KNOWLEDGE="{knowledge.as_posix()}"\n'
            f'KEY="pr123"\n'
            f'L="{leak_dir.as_posix()}"\n'
            f'cd "{r1.as_posix()}"\n'
            f'. "{lib_sh.as_posix()}"\n'
            f"{extra_setup}\n"
            f"{load_src}\n"
        )
        return subprocess.run([bash_exe, "-c", script], capture_output=True, text=True)

    # 1. Valid sweep loads all shared artifacts and skips *-evidence/.
    write_all("hello\n")
    res = run_load()
    assert res.returncode == 0, res.stderr
    anchors = (leak_dir / "pub.anchor").read_text(encoding="utf-8")
    content = (leak_dir / "pub.content").read_text(encoding="utf-8")
    assert "r1/REPORT.md:1" in anchors
    assert "r1/orient/core.md:1" in anchors
    assert "r1/verify/CORR-1.md:1" in anchors
    assert "knowledge/pr123-r1/CONTEXT.md:1" in anchors
    assert "CORR-1-evidence" not in anchors
    assert "local_only_secret" not in content

    # 2. `meta ... || return 1` stops immediately when meta fails.
    res = run_load("meta() { return 1; }")
    assert res.returncode != 0
    assert "STOP: sweep input missing, not clean" in res.stderr

    # 3. Non-empty guard catches all-0-byte inputs even when every file exists.
    write_all("")
    res = run_load()
    assert res.returncode != 0
    assert "STOP: sweep loaded 0 bytes" in res.stderr

    # 4. Missing required file fails load_output.
    write_all("hello\n")
    (r1 / "REPORT.md").unlink()
    res = run_load()
    assert res.returncode != 0
    assert "STOP: sweep input missing, not clean" in res.stderr


@pytest.mark.parametrize(
    "raw,expected",
    [
        (r"C:\work\scratch\r1\head", r"\\?\C:\work\scratch\r1\head"),
        (r"C:/work/a/../b", r"\\?\C:\work\b"),
        (r"\\?\C:\work\scratch\r1\head", r"\\?\C:\work\scratch\r1\head"),
        (r"\\server\share\scratch\r1\head", r"\\?\UNC\server\share\scratch\r1\head"),
        (
            r"\\?\UNC\server\share\scratch\r1\head",
            r"\\?\UNC\server\share\scratch\r1\head",
        ),
    ],
)
def test_win_long_path(pin, raw, expected):
    """_win_long_path adds \\\\?\\ or \\\\?\\UNC\\ prefixes idempotently."""
    assert pin._win_long_path(raw) == expected


def test_remove_tree_deletes_readonly_files(pin, tmp_path, monkeypatch):
    """remove_tree deletes nested trees with read-only files and read-only parent dirs."""
    tree = tmp_path / "nested" / "sub"
    tree.mkdir(parents=True)
    ro = tree / "obj"
    ro.write_text("readonly\n", encoding="utf-8")
    ro.chmod(stat.S_IREAD)
    if sys.platform != "win32":
        # On POSIX, unlinking depends on parent directory write permission, so
        # making `sub` read-only forces shutil.rmtree to invoke `onerror=writable`.
        tree.chmod(stat.S_IRUSR | stat.S_IXUSR)

    chmod_calls = []
    real_chmod = pin.os.chmod

    def spy_chmod(p, mode, *args, **kwargs):
        chmod_calls.append(str(p))
        return real_chmod(p, mode, *args, **kwargs)

    monkeypatch.setattr(pin.os, "chmod", spy_chmod)
    pin.remove_tree(tmp_path / "nested")
    assert not (tmp_path / "nested").exists()
    if sys.platform != "win32" and os.geteuid() != 0:
        assert chmod_calls, "expected onerror=writable to chmod read-only parent/file"


def test_remove_tree_win32_cmd_safety_and_long_path_fallback(pin, monkeypatch):
    """On win32, remove_tree uses cmd /d /s /v:off with an env-var target and falls back
    to shutil.rmtree with _win_long_path."""
    monkeypatch.setattr(pin.sys, "platform", "win32")
    raw_target = r"C:\R&D\pct_%TEMP%\scratch\r1\head"
    expected_long = r"\\?\C:\R&D\pct_%TEMP%\scratch\r1\head"

    # Case 1: rmdir leaves read-only files behind -> falls back to shutil.rmtree(_win_long_path).
    subproc_calls = []
    rmtree_calls = []
    monkeypatch.setattr(pin.os.path, "lexists", lambda _p: True)

    def fake_run(cmd, **kwargs):
        subproc_calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0)

    def fake_rmtree(target, onerror=None):
        rmtree_calls.append((target, onerror))

    monkeypatch.setattr(pin.subprocess, "run", fake_run)
    monkeypatch.setattr(pin.shutil, "rmtree", fake_rmtree)
    pin.remove_tree(raw_target)

    assert len(subproc_calls) == 1
    cmd, kwargs = subproc_calls[0]
    assert isinstance(cmd, str)
    assert "/d" in cmd and "/s" in cmd and "/v:off" in cmd and "/c" in cmd
    assert '"%_HIPDNN_RMDIR_TARGET%"' in cmd
    assert raw_target not in cmd and expected_long not in cmd
    assert kwargs["env"]["_HIPDNN_RMDIR_TARGET"] == expected_long
    assert len(rmtree_calls) == 1
    assert rmtree_calls[0][0] == expected_long
    assert callable(rmtree_calls[0][1])

    # Case 2: rmdir removes the tree -> shutil.rmtree is skipped.
    subproc_calls.clear()
    rmtree_calls.clear()
    state = {"exists": True}
    monkeypatch.setattr(pin.os.path, "lexists", lambda _p: state["exists"])

    def fake_run_deletes(cmd, **kwargs):
        subproc_calls.append((cmd, kwargs))
        state["exists"] = False
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(pin.subprocess, "run", fake_run_deletes)
    pin.remove_tree(raw_target)
    assert len(subproc_calls) == 1
    assert rmtree_calls == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows NTFS/cmd.exe behavior")
def test_remove_tree_win32_real_metacharacters_and_long_path_fallback(
    pin, tmp_path, monkeypatch
):
    """Real Windows remove_tree handles &, %VAR%, and >260-char read-only fallback safely."""
    sentinel = tmp_path / "R"
    sentinel.mkdir()
    (sentinel / "keep.txt").write_text("must survive", encoding="utf-8")
    decoy = tmp_path / "aWRONGb"
    decoy.mkdir()
    (decoy / "keep.txt").write_text("decoy must survive", encoding="utf-8")
    monkeypatch.setenv("FOO", "WRONG")

    for name in ("R&D", "R&mkdir pwned", "a%FOO%b"):
        d = tmp_path / name / "sub"
        d.mkdir(parents=True)
        (d / "f.txt").write_text("x", encoding="utf-8")
        pin.remove_tree(tmp_path / name)
        assert not (tmp_path / name).exists()

    assert (sentinel / "keep.txt").exists()
    assert (decoy / "keep.txt").exists()
    assert not (tmp_path / "pwned").exists()

    # Force fallback to shutil.rmtree on a >260-char tree containing a read-only file.
    long_root = tmp_path / "long_fallback"
    deep = long_root
    for i in range(15):
        deep = deep / f"segment_{i:02d}_abcdefghijklmnop"
    deep_lp = Path(pin._win_long_path(deep))
    deep_lp.mkdir(parents=True)
    ro = deep_lp / "readonly.obj"
    ro.write_text("ro", encoding="utf-8")
    os.chmod(str(ro), stat.S_IREAD)
    assert len(str(ro)) > 260

    monkeypatch.setattr(
        pin.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1),
    )
    pin.remove_tree(long_root)
    assert not os.path.lexists(pin._win_long_path(long_root))


def test_cleanup_win32_uses_remove_tree_and_worktree_prune(pin, origin, monkeypatch):
    """On win32, cmd_cleanup removes scratch dirs and git worktrees via remove_tree,
    then prunes git worktree metadata instead of calling `git worktree remove`."""
    pin.main(init_args(origin, "--branch", "feat/one"))
    t = origin["tmp"]
    clone = t / "scratch/clone"
    merge = t / "scratch/DRIFT/merge"
    (merge / ".git").mkdir(parents=True)

    monkeypatch.setattr(pin.sys, "platform", "win32")
    removed = []

    def tracking_remove_tree(p):
        removed.append(pin.same_path(p))
        shutil.rmtree(p)

    git_calls = []
    real_git = pin.git

    def tracking_git(c, *args, **kwargs):
        git_calls.append(args)
        return real_git(c, *args, **kwargs)

    monkeypatch.setattr(pin, "remove_tree", tracking_remove_tree)
    monkeypatch.setattr(pin, "git", tracking_git)

    pin.main(["cleanup", "--evidence", str(t / "ev"), "--round", "1"])

    expected_dirs = {
        pin.same_path(merge),
        pin.same_path(t / "scratch/r1/head"),
        pin.same_path(t / "scratch/r1/base"),
    }
    assert set(removed) == expected_dirs
    assert ("worktree", "prune") in git_calls
    assert not any(args[:2] == ("worktree", "remove") for args in git_calls)
    assert not (t / "scratch/r1/head").exists() and not (t / "scratch/r1/base").exists()
    assert not merge.exists()
    assert run("git", "-C", str(clone), "for-each-ref", "refs/review/feat-one/") == ""
    assert (
        run("git", "-C", str(clone), "worktree", "list", "--porcelain").count(
            "worktree "
        )
        == 1
    )
