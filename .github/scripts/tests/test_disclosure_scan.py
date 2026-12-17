# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import disclosure_scan as sut

WORD = "zebracorn"


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", repo, *args], check=True, capture_output=True, text=True
    ).stdout.strip()


class LoadWordsTest(unittest.TestCase):
    def test_skips_blanks_and_comments_and_keeps_list_line_numbers(self):
        words = sut.load_words("# header\n\n  Alpha  \nbeta\n")
        self.assertEqual(words, [(3, "alpha"), (4, "beta")])

    def test_matching_is_case_insensitive_substring(self):
        words = sut.load_words("alpha\nbeta")
        self.assertEqual(sut.match_entries("xxALPHAxx and Beta", words), [1, 2])
        self.assertEqual(sut.match_entries("gamma", words), [])


class AddedLinesTest(unittest.TestCase):
    def test_tracks_new_file_line_numbers_across_hunks(self):
        diff = "\n".join(
            [
                "diff --git a/f.txt b/f.txt",
                "--- a/f.txt",
                "+++ b/f.txt",
                "@@ -2,0 +3,2 @@",
                "+third",
                "+fourth",
                "@@ -10 +12 @@",
                "-old",
                "+twelfth",
            ]
        )
        self.assertEqual(
            list(sut.added_lines(diff)),
            [("f.txt", 3, "third"), ("f.txt", 4, "fourth"), ("f.txt", 12, "twelfth")],
        )

    def test_added_line_starting_with_plus_plus_is_content_not_a_header(self):
        diff = "\n".join(
            [
                "--- a/f.txt",
                "+++ b/f.txt",
                "@@ -0,0 +1,2 @@",
                "+++ not a header",
                "+last",
            ]
        )
        self.assertEqual(
            list(sut.added_lines(diff)),
            [("f.txt", 1, "++ not a header"), ("f.txt", 2, "last")],
        )

    def test_deleted_file_adds_nothing(self):
        diff = "\n".join(["--- a/gone.txt", "+++ /dev/null", "@@ -1 +0,0 @@", "-x"])
        self.assertEqual(list(sut.added_lines(diff)), [])


class ScanTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = self._tmp.name
        _git(self.repo, "init", "-q", "-b", "develop")
        _git(self.repo, "config", "user.email", "test@example.com")
        _git(self.repo, "config", "user.name", "Test")
        self.write("README.md", "hello\nworld\n")
        self.base = self.commit("base")

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, path, text):
        file = Path(self.repo, path)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def commit(self, message):
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", message)
        return _git(self.repo, "rev-parse", "HEAD")

    def scan(self, title="", body=""):
        head = _git(self.repo, "rev-parse", "HEAD")
        return sut.scan(self.repo, self.base, head, sut.load_words(WORD), title, body)

    def test_added_line_is_reported_with_its_path_and_line(self):
        self.write("README.md", "hello\nworld\nA ZebraCorn here\n")
        self.commit("update readme")
        self.assertEqual(self.scan(), [sut.Finding("README.md:3", 1, "README.md", 3)])

    def test_removed_line_is_not_reported(self):
        self.write("README.md", f"hello\n{WORD}\n")
        self.base = self.commit("base with the word")
        self.write("README.md", "hello\n")
        self.commit("remove it")
        self.assertEqual(self.scan(), [])

    def test_new_and_renamed_file_paths_are_reported(self):
        self.write(f"docs/{WORD}-notes.md", "clean\n")
        _git(self.repo, "mv", "README.md", f"{WORD}.md")
        self.commit("add and rename")
        wheres = sorted(f.where for f in self.scan())
        self.assertEqual(
            wheres, [f"file path docs/{WORD}-notes.md", f"file path {WORD}.md"]
        )

    def test_commit_message_is_reported(self):
        self.write("README.md", "hello\nworld\nmore\n")
        sha = self.commit(f"Add more\n\nfor the {WORD.upper()} effort")
        self.assertEqual(
            self.scan(), [sut.Finding(f"commit {sha[:12]} message line 3", 1)]
        )

    def test_pull_request_title_and_description_are_reported(self):
        self.write("README.md", "hello\nworld\nmore\n")
        self.commit("Add more")
        wheres = [f.where for f in self.scan(title=f"{WORD} work", body=f"x\n{WORD}")]
        self.assertEqual(
            wheres, ["pull request title", "pull request description line 2"]
        )

    def test_clean_pull_request_has_no_findings(self):
        self.write("README.md", "hello\nworld\nmore\n")
        self.commit("Add more")
        self.assertEqual(self.scan(title="Add more", body="Nothing to see."), [])

    def run_main(self, words, base=None):
        head = _git(self.repo, "rev-parse", "HEAD")
        out = io.StringIO()
        env = {sut.WORDS_ENV: words, "PR_TITLE": "", "PR_BODY": ""}
        with patch.dict(os.environ, env), contextlib.redirect_stdout(out):
            code = sut.main(
                ["--repo", self.repo, "--base", base or self.base, "--head", head]
            )
        return code, out.getvalue()

    def test_findings_fail_without_showing_the_matched_text(self):
        self.write("README.md", f"hello\nworld\n{WORD.upper()}\n")
        self.commit("update readme")
        code, out = self.run_main(f"# list header\n{WORD}\n")
        self.assertEqual(code, 1)
        self.assertNotIn(WORD, out.lower())
        self.assertIn("::error file=README.md,line=3,title=Disclosure scan::", out)
        self.assertIn("entry 2 of the disclosure word list", out)

    def test_clean_scan_passes(self):
        self.write("README.md", "hello\nworld\nmore\n")
        self.commit("Add more")
        code, out = self.run_main(WORD)
        self.assertEqual(code, 0)
        self.assertIn("No matches", out)

    def test_without_a_word_list_nothing_is_scanned(self):
        code, out = self.run_main("")
        self.assertEqual(code, 0)
        self.assertIn("nothing was scanned", out)

    def test_git_failure_exits_2(self):
        code, out = self.run_main(WORD, base="0" * 40)
        self.assertEqual(code, 2)
        self.assertIn("::error title=Disclosure scan::git diff failed", out)


class AnnotationTest(unittest.TestCase):
    def test_escapes_path_properties(self):
        finding = sut.Finding("a,b:c.txt:7", 3, "a,b:c.txt", 7)
        self.assertEqual(
            sut.annotation(finding),
            "::error file=a%2Cb%3Ac.txt,line=7,title=Disclosure scan::"
            "a,b:c.txt:7 matches entry 3 of the disclosure word list.",
        )


if __name__ == "__main__":
    unittest.main()
