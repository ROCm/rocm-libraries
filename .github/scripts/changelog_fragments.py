# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Validate changelog fragments or fold them into a project's active release."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
# Directory names under projects/ that opt into validation and bot PRs.
OPTED_IN_PROJECTS = ("miopen",)
SECTIONS = {
    "added": "Added",
    "changed": "Changed",
    "deprecated": "Deprecated",
    "removed": "Removed",
    "resolved": "Resolved Issues",
    "optimized": "Optimized",
    "known": "Known Issues",
}
NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\.([a-z]+)\.md")
PR_SUBJECT = re.compile(r"^(.*?)\s*\(#([0-9]+)\)\s*$")


def validate_files(paths, project):
    directories = (
        [project.absolute() / "changelog.d"]
        if project is not None
        else [ROOT / "projects" / name / "changelog.d" for name in OPTED_IN_PROJECTS]
    )
    for path in paths:
        path = path.absolute()
        for directory in directories:
            if path.is_relative_to(directory):
                if directory.is_symlink():
                    raise ValueError(f"{directory}: expected a real directory")
                read_fragment(directory, path)
                break
        else:
            if project is not None:
                raise ValueError(f"{path}: expected a fragment under {directories[0]}")


def fragment_order(path):
    number = re.match(r"[0-9]+(?=[.-])", path.name)
    return (number is None, int(number[0]) if number else 0, path.name)


def read_fragment(directory, path):
    if (
        path.parent == directory
        and path.name == "README.md"
        and not path.is_symlink()
        and path.is_file()
    ):
        return None
    match = NAME.fullmatch(path.name)
    if path.parent != directory or not match or match[1] not in SECTIONS:
        raise ValueError(
            f"{path}: expected <unique-name>.<category>.md directly in changelog.d"
        )
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path}: expected a regular file")
    lines = path.read_text(encoding="utf-8").rstrip().split("\n")
    if not re.fullmatch(r"\* \S.*", lines[0]) or any(
        line.strip() and not line.startswith("  ") for line in lines[1:]
    ):
        raise ValueError(
            f"{path}: expected one '* ' bullet with indented continuation lines"
        )
    return SECTIONS[match[1]], "\n".join(lines)


def assemble(changelog, entries):
    lines = changelog.splitlines(keepends=True)
    releases = [index for index, line in enumerate(lines) if line.startswith("## ")]
    if not releases or not lines[releases[0]].startswith("## (Unreleased) "):
        raise ValueError(
            "CHANGELOG.md: newest release heading must start with '## (Unreleased) '"
        )
    missing = []
    start = releases[0]
    end = releases[1] if len(releases) > 1 else len(lines)
    headings = [
        index for index in range(start + 1, end) if lines[index].startswith("### ")
    ]
    insertions = {}
    for section, bullets in entries.items():
        matches = [
            index
            for index in headings
            if lines[index].strip().casefold() == f"### {section}".casefold()
        ]
        if len(matches) > 1:
            raise ValueError(f"CHANGELOG.md: duplicate active section '{section}'")
        text = "\n".join(bullets) + "\n"
        if matches:
            boundary = next((index for index in headings if index > matches[0]), end)
            while boundary > matches[0] + 1 and not lines[boundary - 1].strip():
                boundary -= 1
            separator = (
                "\n" if boundary < len(lines) and lines[boundary].strip() else ""
            )
            insertions[boundary] = text + separator
        else:
            missing.append(f"### {section}\n{text}")
    if missing:
        boundary = end
        while boundary > start + 1 and not lines[boundary - 1].strip():
            boundary -= 1
        previous = insertions.get(boundary, "")
        separator = "\n" if boundary < len(lines) and lines[boundary].strip() else ""
        insertions[boundary] = (
            (previous.rstrip("\n") + "\n" if previous else "")
            + "\n"
            + "\n".join(missing)
            + separator
        )
    for index, text in sorted(insertions.items(), reverse=True):
        if index and not lines[index - 1].endswith("\n"):
            lines[index - 1] += "\n"
        lines.insert(index, text)
    return "".join(lines)


def lookup_fragment_pr(rel_path, repo, token, ref="develop"):
    if not repo:
        return None, None
    query = urllib.parse.urlencode({"sha": ref, "path": rel_path, "per_page": 1})
    url = f"https://api.github.com/repos/{repo}/commits?{query}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "rocm-libraries-changelog-fragments",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            commits = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return None, None
    if not isinstance(commits, list) or not commits or not isinstance(commits[0], dict):
        return None, None
    commit = commits[0].get("commit")
    message = commit.get("message") if isinstance(commit, dict) else None
    if not isinstance(message, str):
        return None, None
    subject = message.partition("\n")[0].strip()
    match = PR_SUBJECT.fullmatch(subject)
    if match:
        return int(match[2]), match[1].strip()
    return None, subject or None


def render_pr_body(project_name, items, repo=None, token=None):
    header = (
        f"Moves merged `{project_name}` fragments into the unreleased changelog "
        "and removes the consumed files."
    )
    footer = (
        "Before merging, check that the target heading is still the newest unreleased heading on `develop`\n"
        "and that the consumed fragments still exist there unchanged. If either changed, refresh this PR first.\n"
        "Do not push to this branch; use **Changelog fragments → Run workflow** to refresh it."
    )
    if not items:
        return f"{header}\n\n{footer}\n"

    section_order = {name: index for index, name in enumerate(SECTIONS.values())}
    grouped = {}
    for path, rel_path, section, text in items:
        pr_num, summary = lookup_fragment_pr(rel_path, repo, token)
        if pr_num is None:
            number = re.match(r"([0-9]+)(?=[.-])", path.name)
            if number:
                pr_num = int(number[1])
        if not summary:
            first_line = text.splitlines()[0]
            summary = (
                first_line[2:].strip()
                if first_line.startswith("* ")
                else first_line.strip()
            )
        key = (0, pr_num, "") if pr_num is not None else (1, 0, path.name)
        entry = grouped.setdefault(
            key, {"pr": pr_num, "sections": set(), "summary": summary}
        )
        entry["sections"].add(section)

    rows = []
    for _, entry in sorted(grouped.items()):
        pr_cell = f"#{entry['pr']}" if entry["pr"] is not None else "—"
        sections_cell = ", ".join(
            sorted(entry["sections"], key=lambda s: section_order.get(s, 99))
        )
        summary_cell = entry["summary"].replace("|", "\\|")
        rows.append(f"| {pr_cell} | {sections_cell} | {summary_cell} |")

    frag_word = "fragment" if len(items) == 1 else "fragments"
    pr_word = "PR" if len(rows) == 1 else "PRs"
    table = "\n".join(
        [
            f"## Included PRs ({len(items)} {frag_word} from {len(rows)} {pr_word})",
            "",
            "| PR | Section(s) | Summary |",
            "|---|---|---|",
            *rows,
        ]
    )
    return f"{header}\n\n{table}\n\n{footer}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project",
        type=Path,
        help="project directory (required for --fold and --check-empty)",
    )
    parser.add_argument(
        "--pr-body",
        type=Path,
        help="write the fold pull request body Markdown to this path (requires --fold)",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--list-projects",
        action="store_true",
        help="print the project registry as JSON",
    )
    mode.add_argument(
        "--validate",
        nargs="+",
        type=Path,
        metavar="FILE",
        help="validate the given fragment files",
    )
    mode.add_argument(
        "--fold",
        action="store_true",
        help="update CHANGELOG.md and remove consumed fragments",
    )
    mode.add_argument(
        "--check-empty",
        action="store_true",
        help="fail if release notes are still pending",
    )
    args = parser.parse_args()
    if not (args.list_projects or args.validate) and args.project is None:
        parser.error("--project is required for --fold and --check-empty")
    if args.pr_body is not None and not args.fold:
        parser.error("--pr-body requires --fold")
    try:
        if args.list_projects:
            print(json.dumps(OPTED_IN_PROJECTS))
            return 0
        if args.validate:
            validate_files(args.validate, args.project)
            return 0
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    project = args.project.absolute()
    directory = project / "changelog.d"
    changelog = project / "CHANGELOG.md"
    try:
        if directory.is_symlink():
            raise ValueError(f"{directory}: expected a real directory")
        paths = sorted(directory.iterdir(), key=fragment_order)
        entries = {section: [] for section in SECTIONS.values()}
        consumed = []
        consumed_items = []
        for path in paths:
            fragment = read_fragment(directory, path)
            if fragment:
                section, text = fragment
                entries[section].append(text)
                consumed.append(path)
                rel_path = (
                    path.relative_to(ROOT).as_posix()
                    if path.is_relative_to(ROOT)
                    else path.name
                )
                consumed_items.append((path, rel_path, section, text))
        if args.check_empty and consumed:
            raise ValueError(
                "pending changelog fragments: "
                + ", ".join(path.name for path in consumed)
            )
        if args.fold and consumed:
            if changelog.is_symlink() or not changelog.is_file():
                raise ValueError(f"{changelog}: expected a regular file")
            result = assemble(
                changelog.read_text(encoding="utf-8"),
                {key: value for key, value in entries.items() if value},
            )
            changelog.write_text(result, encoding="utf-8")
            for path in consumed:
                path.unlink()
        if args.fold and args.pr_body is not None:
            body = render_pr_body(
                project.name,
                consumed_items,
                repo=os.environ.get("GITHUB_REPOSITORY"),
                token=os.environ.get("GH_TOKEN"),
            )
            args.pr_body.write_text(body, encoding="utf-8")
        if args.fold or args.check_empty:
            print(
                f"Folded {len(consumed)} changelog fragment(s)."
                if consumed
                else "No pending changelog fragments."
            )
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
