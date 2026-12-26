# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/pr_checks.py: checks on a PR as a whole, each a rule for a class of bug. Every case below is invented: a
PR the rule must flag (or lead on), and one beside it that it must leave alone. The home repository's values
(peer_checks.evidence_rules, evidence_lead_rules and split_owners in its repository defaults) are run on invented files
in its folders.
"""

import json
import pathlib
import sys
import tempfile
import types
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rkmon_lib import gitops, peer_checks as pc, pr_checks  # noqa: E402
import home_repository  # noqa: E402
from test_peer_checks import HOME, K, g, pr_repo  # noqa: E402


def meta(title: str, description: str | None = None) -> str:
    """A staged meta.md (worker/fetch_pr.py's): its title line, and its description when there is one."""
    text = f"# PR #12: {title}\n- Author: @author-a\n"
    return text + (
        f"\n## Description\n{description}\n" if description is not None else ""
    )


def run_pr(check: str, base: dict, head: dict, values: dict, **given) -> dict:
    """pc.run(CHECK) on a PR repo built by pr_repo, with VALUES; GIVEN: meta (a meta.md's text) or the like."""
    with tempfile.TemporaryDirectory() as d:
        sha = pr_repo(d, base, head)
        if "meta" in given:
            path = pathlib.Path(d) / ".meta.md"
            path.write_text(given["meta"])
            given["meta"] = str(path)
        return pc.run(
            check,
            types.SimpleNamespace(
                repo=d, head=sha, base="develop", rocke_path=K, values=values, **given
            ),
        )


def found(res: dict) -> list[tuple[str, str]]:
    """The items of a run, (where, what), in order."""
    assert res["error"] is None, res["error"]
    return [(x["at"], x["what"]) for x in res["items"]]


CALIBRATION = {
    "what": "a calibration table",
    "changed": r"(?:^|/)devices/([^/]+)/calibration\.csv$",
    "tree_needs": {
        "measurements of its device": r"(?:^|/)measurements/@1/.+\.json$",
        "measuring scripts of its device": r"(?:^|/)measurements/@1/.+\.py$",
    },
    "body_refuses": {
        "that the error budget is exceeded": r"(?i)\bbudget\b[^.\n]*\bexceeded\b"
    },
}
CALIBRATED = meta("feat(devices): calibrate two devices", "Both devices measured.")


class TestEvidence(unittest.TestCase):
    TREE = {
        f"{K}/devices/alpha/calibration.csv": "gain,1\n",
        f"{K}/devices/beta/calibration.csv": "gain,2\n",
        f"{K}/measurements/alpha/sweep.json": "{}\n",
        f"{K}/measurements/beta/sweep.json": "{}\n",
        f"{K}/measurements/beta/measure.py": "print('measure')\n",
    }

    def test_a_calibration_table_without_the_files_its_device_s_measuring_needs(
        self,
    ):
        res = run_pr(
            "evidence",
            {},
            self.TREE,
            {"evidence_rules": [CALIBRATION]},
            meta=CALIBRATED,
        )
        self.assertEqual(
            found(res),
            [
                (
                    "devices/alpha/calibration.csv",
                    "a calibration table: the head has no measuring scripts of its device",
                )
            ],
        )
        # The files may be the head's without the PR adding them.
        res = run_pr(
            "evidence",
            {f"{K}/measurements/alpha/scripts/measure.py": "print('measure')\n"},
            self.TREE,
            {"evidence_rules": [CALIBRATION]},
            meta=CALIBRATED,
        )
        self.assertEqual(found(res), [])

    def test_a_description_that_says_the_change_exceeds_its_budget(self):
        res = run_pr(
            "evidence",
            {f"{K}/measurements/alpha/measure.py": "print('measure')\n"},
            self.TREE,
            {"evidence_rules": [CALIBRATION]},
            meta=meta(
                "feat(devices): calibrate two devices",
                "Measured on the bench.\nThe error budget is exceeded on two ranges, a follow-up measures them again.",
            ),
        )
        self.assertEqual(
            found(res),
            [
                (
                    "devices/alpha/calibration.csv",
                    "a calibration table: the description says that the error budget is exceeded "
                    "(`budget is exceeded`)",
                ),
                (
                    "devices/beta/calibration.csv",
                    "a calibration table: the description says that the error budget is exceeded "
                    "(`budget is exceeded`)",
                ),
            ],
        )

    def test_figures_in_the_description_without_the_statement_they_need(self):
        rule = {
            "what": "relative performance figures",
            "body": r"(?i)\b\d+(?:\.\d+)?x (?:faster|slower)\b",
            "body_needs": {
                "that every compared arm passed a numeric gate in the same run": r"(?i)\bnumeric gate\b"
            },
        }
        for description, items in (
            (
                "Tiles of 64 make it 1.4x faster on the sweep.",
                [
                    (
                        "PR description",
                        "relative performance figures: the description does not state that every compared arm "
                        "passed a numeric gate in the same run",
                    )
                ],
            ),
            (
                "Tiles of 64 make it 1.4x faster; both arms passed the numeric gate in this run.",
                [],
            ),
            ("Tiles of 64, for the sweep.", []),
        ):
            with self.subTest(description=description):
                res = run_pr(
                    "evidence",
                    {},
                    {f"{K}/a.py": "x = 1\n"},
                    {"evidence_rules": [rule]},
                    meta=meta("feat: tiles", description),
                )
                self.assertEqual(found(res), items)

    def test_a_kind_of_pr_by_its_title_and_the_paths_it_changes(self):
        rule = {
            "what": "a performance change to kernels",
            "title": r"^perf\b",
            "changed": r"^kernels/",
            "body_needs": {
                "register and scratch figures": r"(?i)\bvgprs?\b.*\bscratch\b"
            },
            "pr_needs": {
                "optimization doc (docs/optimization/)": r"^docs/optimization/"
            },
        }
        head = {f"{K}/kernels/k.py": "TILE = 64\n", f"{K}/tests/test_k.py": "x = 1\n"}
        res = run_pr(
            "evidence",
            {},
            head,
            {"evidence_rules": [rule]},
            meta=meta("perf(kernels): wider tiles", "Wider tiles."),
        )
        self.assertEqual(
            found(res),
            [
                (
                    "kernels/k.py",
                    "a performance change to kernels: the description does not state register and scratch "
                    "figures; the PR changes no optimization doc (docs/optimization/)",
                )
            ],
        )
        for title, description, more in (
            ("fix(kernels): wider tiles", "Wider tiles.", {}),
            (
                "perf(kernels): wider tiles",
                "VGPRs 96 to 104, scratch 0 before and after.",
                {f"{K}/docs/optimization/tiles.md": "# Wider tiles\n"},
            ),
        ):
            with self.subTest(title=title):
                res = run_pr(
                    "evidence",
                    {},
                    {**head, **more},
                    {"evidence_rules": [rule]},
                    meta=meta(title, description),
                )
                self.assertEqual(found(res), [])

    def test_a_rule_that_asks_nothing_or_does_not_compile_is_named(self):
        for rule in (
            {"what": "x", "changed": "^a"},
            {"what": "x", "changed": "(", "pr_needs": {"y": "b"}},
            {"what": "x", "tree_needs": {"y": "x/@1("}},
            {"what": "x", "body_needs": ["a list"]},
        ):
            with self.subTest(rule=rule):
                res = run_pr(
                    "evidence",
                    {},
                    {f"{K}/a.py": "x = 1\n"},
                    {"evidence_rules": [rule]},
                    meta=meta("feat: x", "y"),
                )
                verdict = pc.verdict(res)
                self.assertEqual(verdict[0], "skip")
                self.assertIn("not an evidence rule", verdict[1])

    def test_the_lead_runs_the_rules_whose_evidence_takes_judgement(self):
        values = {"evidence_rules": [], "evidence_lead_rules": [CALIBRATION]}
        given = {"meta": CALIBRATED}
        res = run_pr("evidenceleads", {}, self.TREE, values, **given)
        self.assertEqual(
            pc.render(res),
            [
                "LEAD devices/alpha/calibration.csv: a calibration table: the head has no measuring scripts of its "
                "device",
                "EVIDENCELEADS fail 1 change that may lack its evidence: devices/alpha/calibration.csv",
            ],
        )
        self.assertEqual(
            pc.verdict(run_pr("evidence", {}, self.TREE, values, **given)),
            (
                "pass",
                "nothing to check: this repository sets no peer_checks.evidence_rules",
            ),
        )

    def test_it_reads_the_staged_metadata(self):
        res = run_pr(
            "evidence", {}, {f"{K}/a.py": "x = 1\n"}, {"evidence_rules": [CALIBRATION]}
        )
        self.assertEqual(
            pc.verdict(res), ("skip", "NOT RUN: no PR metadata given (--meta)")
        )
        self.assertEqual(pc.NEEDS["evidence"], ("meta",))
        self.assertEqual(pc.NEEDS["evidenceleads"], ("meta",))


class TestPrSize(unittest.TestCase):
    OWNERS = "\n".join(
        [
            "# Owners, the last match wins.",
            "*                     @acme/all",
            "/a/                   @acme/team-a  # the a team",
            "/b/                   @acme/team-b @acme/docs",
            "/b/keep.txt",
            "/c/**/*.md            @acme/docs",
            "",
        ]
    )

    def test_github_s_reading_of_a_pattern(self):
        for pattern, yes, no in (
            ("*", ["x", "a/b/x.py"], []),
            ("*.md", ["x.md", "a/b/x.md"], ["x.mdx", "a/x.py"]),
            ("/x.txt", ["x.txt"], ["a/x.txt"]),
            (
                "/build/logs/",
                ["build/logs/a", "build/logs/a/b"],
                ["a/build/logs/a", "build/logs"],
            ),
            ("apps/", ["apps/a", "x/apps/a/b"], ["apps"]),
            ("docs/*", ["docs/a.md"], ["docs/a/b.md", "x/docs/a.md"]),
            ("**/logs", ["logs/a", "x/y/logs", "x/logs/a"], ["x/logsy"]),
            ("/a/**/*.rst", ["a/x.rst", "a/b/c/x.rst"], ["b/a/x.rst", "a/x.rsts"]),
            ("lib", ["lib", "lib/x", "a/lib/x"], ["libx", "a/libx"]),
            ("/a/b?.py", ["a/b1.py"], ["a/b12.py", "a/b/.py"]),
        ):
            p = pr_checks.owner_pattern(pattern)
            for path in yes:
                self.assertTrue(p.match(path), (pattern, path))
            for path in no:
                self.assertFalse(p.match(path), (pattern, path))

    def test_the_last_matching_rule_owns_a_file(self):
        rules = pr_checks.owner_rules(self.OWNERS)
        for path, owners in (
            ("z.py", ("@acme/all",)),
            ("a/x.py", ("@acme/team-a",)),
            ("b/x.py", ("@acme/team-b", "@acme/docs")),
            ("b/keep.txt", ()),
            ("c/d/e.md", ("@acme/docs",)),
            ("c/d/e.py", ("@acme/all",)),
        ):
            self.assertEqual(pr_checks.owners_of(path, rules), owners, path)

    def test_a_pr_whose_files_have_more_owners_than_one_review_asks(self):
        base = {".github/CODEOWNERS": self.OWNERS, "a/x.py": "x = 1\n", "old.py": "o\n"}
        head = {
            "a/x.py": "x = 2\n",
            "a/y.py": "y = 1\n",
            "z.py": "z = 1\n",
            "b/keep.txt": "k\n",
            "b/x.py": "b = 1\n",
            # A deleted file is a changed file too.
            "old.py": None,
        }
        res = run_pr("prsize", base, head, {"split_owners": 3})
        self.assertEqual(
            found(res),
            [
                (
                    "PR",
                    "6 changed files of 4 owners (more than 3): @acme/team-a, @acme/all, "
                    "@acme/team-b, @acme/docs: ask for a split in the first round",
                )
            ],
        )
        self.assertEqual(found(run_pr("prsize", base, head, {"split_owners": 4})), [])
        # The CODEOWNERS file at the head is the one that counts.
        head[".github/CODEOWNERS"] = "* @acme/all\n"
        self.assertEqual(found(run_pr("prsize", base, head, {"split_owners": 1})), [])

    def test_the_codeowners_file_github_reads(self):
        """.github/CODEOWNERS, then CODEOWNERS at the root, then docs/CODEOWNERS; with none, no file has an owner."""
        for files, text in (
            ({"CODEOWNERS": "* @x\n", "docs/CODEOWNERS": "* @y\n"}, "* @x\n"),
            ({".github/CODEOWNERS": "* @z\n", "CODEOWNERS": "* @x\n"}, "* @z\n"),
            ({"docs/CODEOWNERS": "* @y\n"}, "* @y\n"),
            ({"a.py": "x = 1\n"}, None),
        ):
            with self.subTest(files=sorted(files)), tempfile.TemporaryDirectory() as d:
                self.assertEqual(gitops.codeowners(d, pr_repo(d, {}, files)), text)
        self.assertEqual(pr_checks.owner_rules(None), [])


def history(d: str, base: dict, *commits: dict) -> list[str]:
    """A git repo at D whose develop holds BASE and whose pr branch makes COMMITS, one after another, each a set of
    files to write; the commits' SHAs."""
    r = pathlib.Path(d)
    for path, text in base.items():
        (r / path).parent.mkdir(parents=True, exist_ok=True)
        (r / path).write_text(text)
    g(r, "init", "-q", "-b", "develop")
    g(r, "add", "-A")
    g(r, "commit", "-qm", "base", "--allow-empty")
    g(r, "checkout", "-qb", "pr")
    out = []
    for i, files in enumerate(commits):
        for path, text in files.items():
            (r / path).parent.mkdir(parents=True, exist_ok=True)
            (r / path).write_text(text)
        g(r, "add", "-A")
        g(r, "commit", "-qm", f"step {i}")
        out.append(g(r, "rev-parse", "HEAD"))
    return out


def thread(
    path: str,
    *replies: str,
    resolved: bool = True,
    first: str = "Please check the bound.",
    said: str = "2020-01-02T11:00:00Z",
) -> dict:
    """A review thread on PATH (followups.read's shape): a reviewer's comment, then REPLIES made at SAID (before the
    tests' commits unless it says otherwise)."""
    nodes = [
        {
            "author": {"login": "reviewer1"},
            "createdAt": "2020-01-02T10:00:00Z",
            "body": first,
        }
    ]
    nodes += [
        {"author": {"login": "author1"}, "createdAt": said, "body": b} for b in replies
    ]
    return {
        "isResolved": resolved,
        "isOutdated": False,
        "path": path,
        "line": 4,
        "originalLine": 4,
        "comments": {"nodes": nodes},
    }


SIZE = "def size(n):\n    return n\n"
CHECKED = "def size(n):\n    if n < 0:\n        raise ValueError('a size is never negative')\n    return n\n"
OTHER = "".join(
    f"def other{i}():\n    return 'a function that stays as it is: {i}'\n"
    for i in range(3)
)


class TestUndoneFixes(unittest.TestCase):
    F = f"{K}/lib/bounds.py"
    START = SIZE + "\n\n" + OTHER
    FIX = CHECKED + "\n\n" + OTHER

    UNDONE = CHECKED.replace("n < 0", "n < -1") + "\n\n" + OTHER

    def run_at(self, d: str, head: str, *threads: dict) -> dict:
        path = pathlib.Path(d) / ".threads.json"
        path.write_text(json.dumps({"threads": list(threads)}))
        return pc.run(
            "undonefixes",
            types.SimpleNamespace(
                repo=d,
                head=head,
                base="develop",
                rocke_path=K,
                values={},
                threads_json=str(path),
            ),
        )

    def run_threads(self, later: dict, *threads_of) -> dict:
        """The lead on a PR that writes START, then FIX, then LATER, with a thread of each of THREADS_OF (a function
        of the commits' SHAs)."""
        with tempfile.TemporaryDirectory() as d:
            shas = history(d, {}, {self.F: self.START}, {self.F: self.FIX}, later)
            res = self.run_at(d, shas[-1], *(t(shas) for t in threads_of))
            res["shas"] = shas
            return res

    def lead(self, fix: str, by: str, at: str = "lib/bounds.py:4") -> tuple:
        return (
            at,
            f"reviewer1's resolved thread names {fix[:10]} as its fix; commits made after that reply changed 1 of "
            f"the lines it added (lib/bounds.py: 1 by {by[:10]})",
        )

    def test_a_later_commit_that_changes_the_agreed_fix(self):
        res = self.run_threads(
            {self.F: self.UNDONE},
            lambda s: thread(self.F, f"Fixed in {s[1][:7]}, thanks."),
        )
        fix, later = res["shas"][1], res["shas"][2]
        self.assertEqual(found(res), [self.lead(fix, later)])
        self.assertEqual(pc.CHECKS["undonefixes"][3], True)

    def test_the_fix_may_land_in_another_file_than_the_thread_s(self):
        res = self.run_threads(
            {self.F: self.UNDONE},
            lambda s: thread(f"{K}/lib/registry.py", f"Fixed in {s[1][:7]}."),
        )
        fix, later = res["shas"][1], res["shas"][2]
        self.assertEqual(found(res), [self.lead(fix, later, at="lib/registry.py:4")])

    def test_a_develop_merge_is_followed_and_its_own_changes_are_not_the_pr_s(self):
        with tempfile.TemporaryDirectory() as d:
            r = pathlib.Path(d)
            (fix,) = history(d, {self.F: self.START}, {self.F: self.FIX})
            g(r, "checkout", "-q", "develop")
            (r / self.F).write_text("# Sizes.\n" + self.START)
            g(r, "commit", "-qam", "develop")
            g(r, "checkout", "-q", "pr")
            g(r, "merge", "-q", "--no-commit", "develop")
            # The merge moves the fix down a line and drops its message; then a commit changes the line after the
            # fix, and one a line of the fix.
            steps = [
                "# Sizes.\n" + self.FIX.replace("('a size is never negative')", "")
            ]
            steps.append(steps[-1].replace("return n", "return int(n)"))
            steps.append(steps[-1].replace("n < 0", "n < -1"))
            heads = []
            for text in steps:
                (r / self.F).write_text(text)
                g(r, "commit", "-qam", "step")
                heads.append(g(r, "rev-parse", "HEAD"))
            told = thread(self.F, f"Fixed in {fix[:7]}.")
            self.assertEqual(found(self.run_at(d, heads[1], told)), [])
            self.assertEqual(
                found(self.run_at(d, heads[2], told)), [self.lead(fix, heads[2])]
            )

    def test_a_fix_that_stands(self):
        kept = {
            # Another line of the file changes, the fix's lines are indented anew, the function that holds them
            # moves below the larger block after it or to another file, or a long line of the fix is renamed.
            "another line": {
                self.F: CHECKED.replace("return n", "return int(n)") + "\n\n" + OTHER
            },
            "indented anew": {
                self.F: CHECKED.replace(
                    "    if n < 0:\n        raise",
                    "    if True:\n        if n < 0:\n" "            raise",
                )
                + "\n\n"
                + OTHER
            },
            "moved": {self.F: OTHER + "\n\n" + CHECKED},
            "moved to another file": {self.F: OTHER, f"{K}/lib/checks.py": CHECKED},
            "renamed": {
                self.F: CHECKED.replace("ValueError", "SizeError") + "\n\n" + OTHER
            },
        }
        for name, files in kept.items():
            with self.subTest(name=name):
                res = self.run_threads(
                    files, lambda s: thread(self.F, f"Done in {s[1]}.")
                )
                self.assertEqual(found(res), [])

    def test_threads_that_name_no_fix_of_the_pr_and_changes_before_the_reply(self):
        undone = self.START
        res = self.run_threads(
            {self.F: undone},
            # Not resolved; the commit named in the reviewer's own comment only; a commit of no PR; no commit.
            lambda s: thread(self.F, f"Fixed in {s[1][:7]}.", resolved=False),
            lambda s: thread(self.F, "Thanks.", first=f"{s[1][:7]} looks wrong."),
            lambda s: thread(self.F, "Fixed in 0123abc."),
            lambda s: thread(self.F, "Fixed."),
        )
        self.assertEqual(found(res), [])
        # The reply came after the change: it agreed to the fix as the change left it.
        res = self.run_threads(
            {self.F: undone},
            lambda s: thread(
                self.F, f"Fixed in {s[1][:7]}.", said="2999-01-01T00:00:00Z"
            ),
        )
        self.assertEqual(found(res), [])

    def test_it_reads_the_threads(self):
        with tempfile.TemporaryDirectory() as d:
            shas = history(d, {}, {self.F: self.START})
            res = pc.run(
                "undonefixes",
                types.SimpleNamespace(
                    repo=d, head=shas[-1], base="develop", rocke_path=K, values={}
                ),
            )
        self.assertEqual(pc.verdict(res)[0], "skip")
        self.assertEqual(pc.NEEDS["undonefixes"], ("slug", "pr"))


class TestHomeRepository(unittest.TestCase):
    P = home_repository.FOLDER.rsplit("/", 1)[0]
    BINDING = (
        f"{P}/src/engines/e/descriptors/lib/alpha/heuristics/u1/main/gfx0/model.bin.dvc"
    )
    TRAINED = {
        BINDING: "md5: 1\n",
        f"{P}/descriptor-packaging/training/alpha/data/corpus.dvc": "md5: 2\n",
    }

    def test_a_model_binding_whose_description_says_it_misses_its_bar(self):
        """In any wording, the bar before or after the words that say it is missed; a bar that is met, a selection
        threshold the model applies and words of another sentence are not."""
        for description, flagged in (
            ("The model's bar is not met on two shapes yet.", True),
            ("The model does not meet the bar on two shapes.", True),
            ("It falls short of the acceptance bar on two shapes.", True),
            ("Accuracy is below the bar on two shapes.", True),
            ("The bar is met on the first device, not on the second.", True),
            ("The acceptance criteria are unmet for two shapes.", True),
            ("Two graphs run slower than the engine's own pick.", True),
            ("The model meets its bar on every shape.", False),
            ("Every shape clears the bar.", False),
            ("Tests do not pass yet; the bar is met.", False),
            ("The bar is met. The old table is not reached by any graph.", False),
            ("When the selection criteria are not met, the model is skipped.", False),
        ):
            with self.subTest(description=description):
                res = run_pr(
                    "evidence",
                    {},
                    self.TRAINED,
                    HOME,
                    meta=meta("feat(engines): bind a model", description),
                )
                self.assertEqual(
                    [x[0] for x in found(res)], [self.BINDING] if flagged else []
                )

    def test_leads_on_training_files_figures_and_kernel_performance(self):
        res = run_pr(
            "evidenceleads",
            {},
            self.TRAINED,
            HOME,
            meta=meta("feat(engines): bind a model", "Trained on the corpus."),
        )
        self.assertEqual(
            found(res),
            [
                (
                    self.BINDING,
                    "a heuristic model binding: the head has no training or judging scripts of its engine "
                    "(descriptor-packaging/training/<engine>/)",
                )
            ],
        )
        kernel = {f"{K}/library/kernels/k.py": "TILE = 64\n"}
        given = {
            "meta": meta(
                "perf(kernels): wider tiles",
                "Wider tiles make it 1.3x faster on the sweep.",
            )
        }
        res = run_pr("evidenceleads", {}, kernel, HOME, **given)
        self.assertEqual(
            [x[0] for x in found(res)], ["PR description", "library/kernels/k.py"]
        )
        self.assertIn("numeric gate", found(res)[0][1])
        self.assertIn("register and scratch figures", found(res)[1][1])
        self.assertIn("platform/dsl_docs/optimization/", found(res)[1][1])
        self.assertEqual(found(run_pr("evidence", {}, kernel, HOME, **given)), [])
        told = (
            "Wider tiles make it 1.3x faster on the sweep; both arms passed the numeric gate in that run. "
            "VGPRs 96 to 104, no scratch."
        )
        for description, items in (
            (told, []),
            (
                told.replace("both arms passed", "neither arm passed"),
                ["PR description"],
            ),
        ):
            with self.subTest(description=description):
                res = run_pr(
                    "evidenceleads",
                    {},
                    {
                        **kernel,
                        f"{K}/platform/dsl_docs/optimization/tiles.md": "# Tiles\n",
                    },
                    HOME,
                    meta=meta("perf(kernels): wider tiles", description),
                )
                self.assertEqual([x[0] for x in found(res)], items)

    def test_a_pr_of_more_than_three_owners(self):
        base = {".github/CODEOWNERS": "".join(f"/{d}/ @acme/{d}\n" for d in "abcd")}
        head = {f"{d}/x.py": "x = 1\n" for d in "abcd"}
        self.assertEqual(
            [x[0] for x in found(run_pr("prsize", base, head, HOME))], ["PR"]
        )
        del head["d/x.py"]
        self.assertEqual(found(run_pr("prsize", base, head, HOME)), [])


if __name__ == "__main__":
    unittest.main()
