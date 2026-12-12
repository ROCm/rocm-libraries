#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fail a pull request that adds text matching the disclosure word list.

math-ci's gating ``static-analysis`` job is a disclosure scan: it fails a change
that mentions any word on a list kept outside the repository. This is the
pull request equivalent. It scans the lines a pull request adds, the paths of
the files it adds, renames or copies, its commit messages, and its title and
description, which become the commit message when the pull request is
squash-merged.

The list is read from the DISCLOSURE_SCAN_WORDS environment variable, one entry
per line; blank lines and lines starting with ``#`` are ignored. Matching is
case-insensitive and finds an entry anywhere in a line. The workflow logs are
public, so a finding never shows the matched text: it names the location and
the line number of the entry in the list.

Usage, from a checkout that has both commits:

    python disclosure_scan.py --base BASE_SHA --head HEAD_SHA [--repo PATH]

The pull request title and description are read from PR_TITLE and PR_BODY.

Exit status: 0 with no findings or no list configured, 1 with findings, 2 if
git fails.
"""

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass

WORDS_ENV = "DISCLOSURE_SCAN_WORDS"

_HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass(frozen=True)
class Finding:
    """One match: where it is and which list entry it matched."""

    where: str
    entry: int
    path: str | None = None
    line: int | None = None


def load_words(text):
    """Return (line number, lowercased entry) pairs from the list text."""
    words = []
    for number, raw in enumerate(text.splitlines(), start=1):
        entry = raw.strip()
        if entry and not entry.startswith("#"):
            words.append((number, entry.lower()))
    return words


def match_entries(text, words):
    """Return the list line numbers of the entries found in text."""
    lowered = text.lower()
    return [number for number, entry in words if entry in lowered]


def added_lines(diff):
    """Yield (path, line number, text) for each line a unified diff adds.

    Hunk line counts decide where a hunk ends, so an added line that itself
    starts with "++" is never mistaken for a file header.
    """
    path = None
    line = 0
    old_left = new_left = 0
    for raw in diff.splitlines():
        if old_left > 0 or new_left > 0:
            if raw.startswith("+"):
                if path is not None:
                    yield path, line, raw[1:]
                line += 1
                new_left -= 1
            elif raw.startswith("-"):
                old_left -= 1
            elif raw.startswith(" "):
                line += 1
                old_left -= 1
                new_left -= 1
            continue
        if raw.startswith("+++ "):
            target = raw[4:]
            if target == "/dev/null":
                path = None
            else:
                path = target[2:] if target.startswith("b/") else target
        elif raw.startswith("@@"):
            match = _HUNK_RE.match(raw)
            if match:
                old_left = int(match.group(1)) if match.group(1) is not None else 1
                line = int(match.group(2))
                new_left = int(match.group(3)) if match.group(3) is not None else 1


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", repo, "-c", "core.quotepath=false", *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    ).stdout


def new_paths(repo, base, head):
    """Return the paths the pull request adds, or renames or copies to."""
    out = _git(repo, "diff", "--name-status", "-z", "-M", "-C", f"{base}...{head}")
    fields = out.split("\0")
    paths = []
    i = 0
    while i < len(fields) and fields[i]:
        status = fields[i]
        if status[0] in "RC":
            paths.append(fields[i + 2])
            i += 3
        else:
            if status[0] == "A":
                paths.append(fields[i + 1])
            i += 2
    return paths


def commit_messages(repo, base, head):
    """Return (sha, message) for each commit on head that is not on base."""
    out = _git(repo, "log", "--format=%H%x00%B%x1e", f"{base}..{head}")
    messages = []
    for record in out.split("\x1e"):
        record = record.strip("\n")
        if record:
            sha, _, message = record.partition("\0")
            messages.append((sha, message))
    return messages


def scan(repo, base, head, words, title="", body=""):
    """Return the findings for the pull request base...head."""
    findings = []
    diff = _git(
        repo, "diff", "--no-color", "--no-ext-diff", "--unified=0", f"{base}...{head}"
    )
    for path, line, text in added_lines(diff):
        for entry in match_entries(text, words):
            findings.append(Finding(f"{path}:{line}", entry, path, line))
    for path in new_paths(repo, base, head):
        for entry in match_entries(path, words):
            findings.append(Finding(f"file path {path}", entry, path))
    for sha, message in commit_messages(repo, base, head):
        for number, text in enumerate(message.splitlines(), start=1):
            for entry in match_entries(text, words):
                findings.append(
                    Finding(f"commit {sha[:12]} message line {number}", entry)
                )
    for entry in match_entries(title, words):
        findings.append(Finding("pull request title", entry))
    for number, text in enumerate(body.splitlines(), start=1):
        for entry in match_entries(text, words):
            findings.append(Finding(f"pull request description line {number}", entry))
    return findings


def _escape_data(value):
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_property(value):
    return _escape_data(value).replace(":", "%3A").replace(",", "%2C")


def annotation(finding):
    """Format a finding as a GitHub error annotation, without the matched text."""
    message = (
        f"{finding.where} matches entry {finding.entry} of the disclosure word list."
    )
    properties = []
    if finding.path is not None:
        properties.append(f"file={_escape_property(finding.path)}")
        if finding.line is not None:
            properties.append(f"line={finding.line}")
    properties.append("title=Disclosure scan")
    return f"::error {','.join(properties)}::{_escape_data(message)}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="pull request base commit")
    parser.add_argument("--head", required=True, help="pull request head commit")
    parser.add_argument("--repo", default=".", help="repository checkout (default: .)")
    args = parser.parse_args(argv)

    words = load_words(os.environ.get(WORDS_ENV, ""))
    if not words:
        print(
            f"::notice title=Disclosure scan::{WORDS_ENV} is not set, so nothing was scanned."
        )
        return 0
    try:
        findings = scan(
            args.repo,
            args.base,
            args.head,
            words,
            title=os.environ.get("PR_TITLE", ""),
            body=os.environ.get("PR_BODY", ""),
        )
    except subprocess.CalledProcessError as error:
        print(
            f"::error title=Disclosure scan::git {error.cmd[5]} failed: {error.stderr.strip()}"
        )
        return 2
    for finding in findings:
        print(annotation(finding))
    if findings:
        print(
            f"Found {len(findings)} match(es) for the disclosure word list. Ask a maintainer "
            "with access to the list which entry each one is."
        )
        return 1
    print("No matches for the disclosure word list.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
