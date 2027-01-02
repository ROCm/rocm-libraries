#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cmake/build_id.cmake outside a git checkout (a source archive):

- two copies of the same sources get the same "src-<12 hex>" id, and an edit to a hashed file changes it;
- an edit outside the hashed files (docs) leaves it;
- -DBUILD_ID wins;
- a directory with no jitkc sources fails, naming -DJITKC_BUILD_ID;
- in this checkout (when git is present) the id is a commit, never "src-" or "unknown"; when this checkout is
  itself a shallow clone (CI's depth-1 checkout), it is the source hash.

  check_build_id.py [cmake]
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
SCRIPT = os.path.join(B, "cmake", "build_id.cmake")
FAILS = []


def check(cond, what):
    print("%s %s" % ("PASS" if cond else "FAIL", what))
    if not cond:
        FAILS.append(what)


def build_id(cmake, src, *extra):
    r = subprocess.run(
        [cmake, "-DSRC=" + src, "-DPRINT_ONLY=ON", *extra, "-P", SCRIPT],
        capture_output=True,
        text=True,
    )
    m = re.search(r"jitkc build id: (\S+)", r.stdout + r.stderr)
    return r.returncode, (m.group(1) if m else None), r.stdout + r.stderr


def copy_sources(dst):
    """The jitkc tree as a source archive has it (no .git anywhere above dst)."""
    for d in ("src", "std", "include", "cmake", "docs"):
        shutil.copytree(os.path.join(B, d), os.path.join(dst, d))
    shutil.copy(os.path.join(B, "CMakeLists.txt"), dst)
    os.makedirs(os.path.join(dst, "tools"))
    for f in os.listdir(os.path.join(B, "tools")):
        if f.endswith(".cpp"):
            shutil.copy(os.path.join(B, "tools", f), os.path.join(dst, "tools"))


def check_shallow_clone(cmake, git, tmp, archive_id):
    """A depth-1 clone has no history to find the last commit that touched jitkc in: `git log -- .` names the
    shallow tip, which moves with every unrelated commit. The id must be the source hash instead, equal to a
    source archive's of the same tree and unchanged by an unrelated commit."""
    repo = os.path.join(tmp, "repo")
    os.makedirs(repo)

    # core.autocrlf=false: Git for Windows sets core.autocrlf=true system-wide, which would check the clone's LF
    # sources out as CRLF, so the clone would hash other bytes than the archive copy of the same tree.
    def g(*args, cwd=repo):
        subprocess.run(
            [
                git,
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.autocrlf=false",
                *args,
            ],
            cwd=cwd,
            check=True,
            capture_output=True,
        )

    g("init", "-q")
    copy_sources(os.path.join(repo, "jitkc"))
    g("add", "-A")
    g("commit", "-q", "-m", "jitkc")

    def shallow_id(name):
        g("commit", "-q", "--allow-empty", "-m", "unrelated " + name)
        clone = os.path.join(tmp, name)
        g("clone", "-q", "--depth", "1", "file://" + repo, clone, cwd=tmp)
        return build_id(cmake, os.path.join(clone, "jitkc"))[1]

    first = shallow_id("shallow1")
    second = shallow_id("shallow2")
    check(first == archive_id, "a shallow clone gets the source hash (%s)" % first)
    check(
        first == second, "an unrelated commit leaves a shallow clone's id (%s)" % second
    )


def main():
    cmake = sys.argv[1] if len(sys.argv) > 1 else shutil.which("cmake")
    tmp = tempfile.mkdtemp(prefix="jitkc-build-id-")
    try:
        a, b, e = (os.path.join(tmp, n) for n in ("a", "b", "empty"))
        copy_sources(a)
        copy_sources(b)
        os.makedirs(e)
        rc, ida, _ = build_id(cmake, a)
        _, idb, _ = build_id(cmake, b)
        check(
            rc == 0 and ida is not None and re.fullmatch(r"src-[0-9a-f]{12}", ida),
            "a source archive gets src-<hash> (%s)" % ida,
        )
        check(ida == idb, "two copies of one tree get one id")
        with open(os.path.join(b, "docs", "building.md"), "a", newline="\n") as f:
            f.write("\nan edit outside the hashed sources\n")
        check(build_id(cmake, b)[1] == ida, "an edit to docs/ leaves the id")
        with open(os.path.join(b, "std", "VERSION"), "a", newline="\n") as f:
            f.write("\n")
        idc = build_id(cmake, b)[1]
        check(idc not in (None, ida), "an edit to std/ changes the id (%s)" % idc)
        check(
            build_id(cmake, a, "-DBUILD_ID=rel-1.2")[1] == "rel-1.2", "-DBUILD_ID wins"
        )
        rc, ide, out = build_id(cmake, e)
        check(
            rc != 0 and "-DJITKC_BUILD_ID" in out,
            "a tree without jitkc sources fails, naming -DJITKC_BUILD_ID",
        )
        git = shutil.which("git")
        if git:
            check_shallow_clone(cmake, git, tmp, ida)
        else:
            print("SKIP a shallow clone hashes its sources (no git)")
        inside = (
            git
            and subprocess.run(
                [git, "-C", B, "rev-parse", "--is-inside-work-tree"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            == "true"
        )
        shallow = (
            inside
            and subprocess.run(
                [git, "-C", B, "rev-parse", "--is-shallow-repository"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            == "true"
        )
        if shallow:
            # CI checks out at depth 1: this checkout is a shallow clone, which hashes its sources, as an
            # archive of this tree does.
            idg = build_id(cmake, B)[1]
            check(idg == ida, "this shallow checkout gets the source hash (%s)" % idg)
        elif inside:
            idg = build_id(cmake, B)[1]
            check(
                idg is not None and re.fullmatch(r"[0-9a-f]{12}(-dirty)?", idg),
                "a git checkout gets its commit (%s)" % idg,
            )
        else:
            print(
                "SKIP a git checkout gets its commit (this tree is not a git checkout)"
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("%d failures" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
