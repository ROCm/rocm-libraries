# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""git plumbing for the merge plan: two PRs' merges with develop merged on develop, blob ids read from
trees, blob texts in one batch, and an object git cannot read is no clean merge. And the blobs a blobless clone lacks:
each reader that knows what it reads (cat_blobs, grep_lines, abi's reads, the first pass's sources) fetches them in one
request, where a read of one blob at a time asks the remote once for each; counted from git's own trace of the fetches
it starts (GIT_TRACE2_EVENT). A local origin, no network."""

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rkmon_lib import abi, first_pass, gitops  # noqa: E402


class TestMergeTree(unittest.TestCase):
    def test_merge_tree_on_develop_blob_ids_and_batch_reads(self):
        with tempfile.TemporaryDirectory() as d:

            def g(*a):
                return subprocess.run(
                    ["git", "-C", d, *a], check=True, capture_output=True, text=True
                ).stdout.strip()

            def commit(files: dict, msg: str) -> str:
                for path, text in files.items():
                    p = pathlib.Path(d, path)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(text)
                g("add", "-A")
                g("commit", "-qm", msg)
                return g("rev-parse", "HEAD")

            def branch(name: str, at: str, files: dict) -> str:
                g("checkout", "-q", "-b", name, at)
                sha = commit(files, name)
                g("checkout", "-q", "develop")
                return sha

            g("init", "-q", "-b", "develop")
            g("config", "user.email", "t@t")
            g("config", "user.name", "t")
            base = commit({"rk/a.py": "1\n2\n3\n", "rk/b.py": "b\n"}, "base")
            a = branch("a", base, {"rk/a.py": "1a\n2\n3\n"})
            b = branch("b", base, {"rk/a.py": "1b\n2\n3\n"})
            c = branch("c", base, {"rk/b.py": "c\n"})
            dev = commit({"rk/d.py": "d\n"}, "develop moves")
            ta, conf = gitops.merge_tree(d, dev, a)
            self.assertEqual(conf, [])
            tb, _ = gitops.merge_tree(d, dev, b)
            tc, _ = gitops.merge_tree(d, dev, c)
            self.assertEqual(
                gitops.merge_tree(d, ta, tb, base=dev)[1], ["rk/a.py"]
            )  # two trees, merged on develop
            self.assertEqual(gitops.merge_tree(d, ta, tc, base=dev)[1], [])
            self.assertEqual(
                gitops.merge_conflicts(d, a, b), ["rk/a.py"]
            )  # the head-to-head check, same answer
            self.assertEqual(gitops.merge_tree(d, dev, "f" * 40), (None, None))
            # git exits 1, the conflict code, with no output for an object it cannot read: that is no clean merge
            # (`merge_conflicts` must not give []).
            self.assertIsNone(gitops.merge_conflicts(d, dev, "nosuchref"))
            blobs = gitops.tree_blobs(d, dev, ["rk/a.py", "rk/none.py"])
            self.assertEqual(blobs, {"rk/a.py": g("rev-parse", f"{dev}:rk/a.py")})
            texts = gitops.cat_blobs(
                d, [f"{ta}:rk/a.py", f"{dev}:rk/none.py", f"{dev}:rk/b.py"]
            )
            self.assertEqual(
                texts,
                {
                    f"{ta}:rk/a.py": "1a\n2\n3\n",
                    f"{dev}:rk/none.py": None,
                    f"{dev}:rk/b.py": "b\n",
                },
            )


FILES = 10  # the files each origin has under rk/


def run(*args, cwd=None) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
        },
    ).stdout.strip()


class TestBlobBatches(unittest.TestCase):
    """A blobless clone of an origin whose develop has FILES files under rk/ (and abi.h, abi.py and FILES layout
    canaries under the rocKE folder rk2/) and whose branch pr is a commit on it: the clone holds
    no blob.
    """

    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.d = pathlib.Path(self.t.name)
        src = self.d / "src"
        run("init", "-q", "-b", "develop", str(src))
        files = {f"rk/f{i}.txt": f"line a {i}\nline b\n" for i in range(FILES)}
        files[f"rk2/{abi.ABI_H}"] = (
            "/* Binary ABI.\n * 2: two.\n * 3: three. */\n#define ROCKE_ABI_VERSION 3\n"
            "/* Wire ABI.\n * 2: two. */\n#define ROCKE_RECIPE_ABI 2\n"
        )
        files[f"rk2/{abi.ABI_PY}"] = "RECIPE_ABI = 2\n\nBINARY_ABI = 3\n"
        for i in range(FILES):
            files[f"rk2/platform/tests/t{i}.cpp"] = (
                f'static_assert(sizeof(x_t) == 4 && ROCKE_ABI_VERSION >= {i % 3 + 1}, "x");\n'
            )
        for path, text in files.items():
            (src / path).parent.mkdir(parents=True, exist_ok=True)
            (src / path).write_text(text)
        run("add", "-A", cwd=src)
        run("commit", "-qm", "develop", cwd=src)
        run("checkout", "-q", "-b", "pr", cwd=src)
        for i in range(3):
            (src / f"rk/f{i}.txt").write_text(f"line a {i}\nline b\nline c\n")
        (src / "rk/new.txt").write_text("new\n")
        run("add", "-A", cwd=src)
        run("commit", "-qm", "pr", cwd=src)
        self.head = run("rev-parse", "HEAD", cwd=src)
        run("config", "uploadpack.allowFilter", "true", cwd=src)
        run("config", "uploadpack.allowAnySHA1InWant", "true", cwd=src)
        self.repo = str(self.d / "clone")
        run(
            "clone",
            "-q",
            "--filter=blob:none",
            "--no-checkout",
            src.as_uri(),
            self.repo,
        )
        self.dev = run("rev-parse", "origin/develop", cwd=self.repo)
        self.n = 0
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("GIT_NO_LAZY_FETCH", None)

    def fetched(self, fn, *a, **k):
        """FN(*A, **K), and the fetches git started for it: (what FN gave, how many)."""
        self.n += 1
        trace = self.d / f"trace{self.n}.json"
        with mock.patch.dict(os.environ, {"GIT_TRACE2_EVENT": str(trace)}):
            out = fn(*a, **k)
        lines = trace.read_text().splitlines() if trace.exists() else []
        events = [json.loads(x) for x in lines]
        return out, sum(
            1
            for e in events
            if e.get("event") == "start" and "fetch" in e.get("argv", [])
        )

    def test_cat_blobs_fetches_what_the_clone_lacks_in_one_request(self):
        specs = [f"{self.dev}:rk/f{i}.txt" for i in range(FILES)] + [
            f"{self.dev}:rk/none.txt"
        ]
        texts, n = self.fetched(gitops.cat_blobs, self.repo, specs)
        self.assertEqual(n, 1)  # a read of one blob at a time: one fetch for each file
        self.assertEqual(texts[f"{self.dev}:rk/f4.txt"], "line a 4\nline b\n")
        self.assertIsNone(texts[f"{self.dev}:rk/none.txt"])
        again, n = self.fetched(gitops.cat_blobs, self.repo, specs)
        self.assertEqual((again, n), (texts, 0))

    def test_where_lazy_fetches_are_off_nothing_is_fetched(self):
        os.environ["GIT_NO_LAZY_FETCH"] = "1"
        specs = [f"{self.dev}:rk/f{i}.txt" for i in range(FILES)]
        texts, n = self.fetched(gitops.cat_blobs, self.repo, specs)
        self.assertEqual(n, 0)
        self.assertEqual(set(texts.values()), {None})
        self.assertEqual(
            self.fetched(gitops.prefetch, self.repo, self.dev, ["rk"])[1], 0
        )
        self.assertEqual(
            len(
                gitops.fetch_blobs(
                    self.repo, gitops.blobs_under(self.repo, self.dev, ["rk"])
                )
            ),
            FILES,
        )

    def test_a_grep_of_a_tree_fetches_its_blobs_in_one_request(self):
        hits, n = self.fetched(
            gitops.grep_lines, self.repo, self.dev, ["line b"], ["rk"]
        )
        self.assertEqual(n, 1)  # git grep alone: one fetch for each file
        self.assertEqual(sorted(hits), sorted(f"rk/f{i}.txt" for i in range(FILES)))
        self.assertEqual(hits["rk/f2.txt"], {2: "line b"})

    def test_the_fetches_go_fetch_chunk_ids_to_a_request(self):
        ids = gitops.blobs_under(self.repo, self.dev, ["rk"])
        with mock.patch.object(gitops, "FETCH_CHUNK", 4):
            left, n = self.fetched(gitops.fetch_blobs, self.repo, ids)
        self.assertEqual((left, n), ([], 3))  # 10 blobs, 4 to a request
        self.assertEqual(gitops.missing_blobs(self.repo, ids), [])

    def test_a_fetch_that_fails_leaves_the_read_to_itself(self):
        run("remote", "set-url", "origin", (self.d / "gone").as_uri(), cwd=self.repo)
        self.assertEqual(gitops.prefetch(self.repo, self.dev, ["rk"]), 0)
        texts = gitops.cat_blobs(self.repo, [f"{self.dev}:rk/f1.txt"])
        self.assertEqual(texts, {f"{self.dev}:rk/f1.txt": None})

    def no_show(self):
        """gitops.git, failing a `git show`: a read of one blob at a time."""
        real = gitops.git

        def git(repo, *args, **k):
            if args[:1] == ("show",):
                raise AssertionError(f"git show {args[1:]}: one blob at a time")
            return real(repo, *args, **k)

        return mock.patch.object(gitops, "git", git)

    def test_abi_s_homes_read_their_files_and_the_tree_in_two_requests(self):
        with self.no_show():
            homes, n = self.fetched(abi.homes, self.repo, "rk2", self.dev)
        self.assertEqual(
            n, 2
        )  # abi.h and abi.py; then the tree the canaries are looked for in
        self.assertEqual(homes["binary"]["define"], 3)
        self.assertEqual(homes["binary"]["canary"][0], 3)
        self.assertEqual(homes["recipe"]["mirror"], 2)
        under = gitops.blobs_under(self.repo, self.dev, ["rk2"])
        self.assertEqual(gitops.missing_blobs(self.repo, under), [])

    def test_the_first_pass_reads_the_pr_s_files_in_one_batch(self):
        sys.path.insert(0, str(ROOT / "worker"))
        import quality_lane

        with self.no_show(), mock.patch.object(
            quality_lane, "member_text", lambda cfg: "rules"
        ):
            shown, sources = first_pass.quality_inputs(
                {}, 7, self.head, self.dev, self.repo
            )
        self.assertEqual(shown[0], ("the code quality rules", "rules"))
        self.assertEqual(
            sorted(sources), ["rk/f0.txt", "rk/f1.txt", "rk/f2.txt", "rk/new.txt"]
        )
        self.assertEqual(sources["rk/new.txt"], ["new", ""])


if __name__ == "__main__":
    unittest.main()
