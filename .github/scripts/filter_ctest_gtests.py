#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Narrow the installed CTest entries of a component to chosen bundle ops and a tier.

TheRock's ``test_runner.py`` runs ``ctest -L '^<tier>$'`` in a component's install
directory, and every CTest entry there carries its own fixed ``--gtest_filter``. That is
why a gtest filter cannot be passed in from a workflow. This script runs *before*
``test_runner.py`` and rewrites ``CTestTestfile.cmake`` in place, so the usual runner,
its environment, labels, timeouts and test properties stay in charge:

* ``--ops`` keeps only the cross-provider bundle entries (``hipdnn_integration_tests
  --test-engine ...`` and ``hipdnn_golden_data_tests``) that carry the tier label, and
  narrows each to the suites ``<tier>_<Op>_*`` for the tier and the tiers below it
  (``--tier-only`` drops the lower ones). The entry's own exclusions, such as
  ``-*DISABLED*``, still apply.
* ``--gtest-filter`` does the same, but uses the given filter instead of the suites.
* Every other entry is removed. Entries with ``--benchmark-reference`` are always
  removed: their pass/fail regexes need their own filter.

The script exits non-zero when nothing is left, because a green job that ran no test is
the failure this tool exists to prevent.

Only top-level ``add_test`` and ``set_tests_properties`` commands are understood, which
is all the generated files contain. A file is rewritten from the kept entries alone, so
loops and conditionals in it (for example the hip-kernel-provider census shards) are
dropped on purpose.
"""

from __future__ import annotations

import argparse
import functools
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

TIERS = ("quick", "standard", "comprehensive", "full")

# Binaries that run the bundle suites without a --test-engine argument.
BUNDLE_BINARIES = frozenset({"hipdnn_golden_data_tests"})

BLOCK_OPEN = frozenset({"foreach", "if", "while", "function", "macro", "block"})
BLOCK_CLOSE = frozenset(
    {"endforeach", "endif", "endwhile", "endfunction", "endmacro", "endblock"}
)

FILTER_FLAG = "--gtest_filter="
DEFAULT_NEGATIVE = "*DISABLED*"
FILTER_VALUE_RE = re.compile(r"^[A-Za-z0-9_.*?:/+-]+$")
OP_PATTERN_RE = re.compile(r"^[A-Za-z0-9_*?]+$")


class FilterError(Exception):
    """A usage or input problem that the caller should report as one line."""


# --------------------------------------------------------------------------------------
# gtest filter helpers
# --------------------------------------------------------------------------------------


def split_filter(value: str) -> tuple[list[str], list[str]]:
    """Split a gtest filter into positive and negative patterns, as gtest does."""
    positive, dash, negative = value.partition("-")
    pos = [p for p in positive.split(":") if p]
    neg = [n for n in negative.split(":") if n] if dash else []
    return (pos or ["*"]), neg


def join_filter(positive: list[str], negative: list[str]) -> str:
    text = ":".join(positive)
    if negative:
        text += "-" + ":".join(negative)
    return text


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """gtest wildcards: ``*`` is any string, ``?`` is any one character."""
    parts = []
    for char in pattern:
        if char == "*":
            parts.append(".*")
        elif char == "?":
            parts.append(".")
        else:
            parts.append(re.escape(char))
    return re.compile("".join(parts), re.DOTALL)


def glob_matches(pattern: str, text: str) -> bool:
    return glob_to_regex(pattern).fullmatch(text) is not None


def globs_intersect(a: str, b: str) -> bool:
    """True when some string matches both gtest patterns."""

    @functools.lru_cache(maxsize=None)
    def reach(i: int, j: int) -> bool:
        if i == len(a) and j == len(b):
            return True
        a_star = i < len(a) and a[i] == "*"
        b_star = j < len(b) and b[j] == "*"
        if a_star and b_star:
            return reach(i + 1, j) or reach(i, j + 1)
        if a_star:
            return reach(i + 1, j) or (j < len(b) and reach(i, j + 1))
        if b_star:
            return reach(i, j + 1) or (i < len(a) and reach(i + 1, j))
        if i < len(a) and j < len(b):
            if a[i] == "?" or b[j] == "?" or a[i] == b[j]:
                return reach(i + 1, j + 1)
        return False

    return reach(0, 0)


def narrow_positive(orig_positive: list[str], wanted: list[str]) -> list[str]:
    """Positive patterns for an entry whose own positive patterns are ``orig_positive``.

    Each wanted pattern is kept when some original pattern can match the same name. An
    original pattern that the wanted one fully covers (``quick_RMSNorm_Variant2.*`` under
    ``quick_RMSNorm_*``) is used instead, so a narrow entry stays narrow.
    """
    result: list[str] = []
    for want in wanted:
        overlapping = [p for p in orig_positive if globs_intersect(p, want)]
        for pattern in overlapping:
            covered = glob_matches(want, pattern)
            chosen = pattern if covered else want
            if chosen not in result:
                result.append(chosen)
    return result


# --------------------------------------------------------------------------------------
# A small CMake command parser, enough for generated CTestTestfile.cmake files
# --------------------------------------------------------------------------------------


@dataclass
class Arg:
    raw: str
    value: str


@dataclass
class Command:
    name: str
    args: list[Arg]
    start: int
    end: int
    top_level: bool
    text: str = ""

    @property
    def lower(self) -> str:
        return self.name.lower()


def _bracket_close(text: str, pos: int) -> tuple[int, str] | None:
    """If ``text[pos:]`` opens a bracket argument, return (end, inner)."""
    match = re.compile(r"\[(=*)\[").match(text, pos)
    if not match:
        return None
    closer = "]" + match.group(1) + "]"
    end = text.find(closer, match.end())
    if end < 0:
        raise FilterError("unterminated CMake bracket argument")
    return end + len(closer), text[match.end() : end]


def parse_commands(text: str) -> list[Command]:
    """Parse CMake command invocations. Comments between them are ignored."""
    commands: list[Command] = []
    depth = 0
    pos = 0
    name_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    while pos < len(text):
        char = text[pos]
        if char.isspace():
            pos += 1
            continue
        if char == "#":
            bracket = _bracket_close(text, pos + 1)
            if bracket:
                pos = bracket[0]
            else:
                newline = text.find("\n", pos)
                pos = len(text) if newline < 0 else newline + 1
            continue
        match = name_re.match(text, pos)
        if not match:
            raise FilterError(
                f"unexpected CMake text at offset {pos}: {text[pos:pos+40]!r}"
            )
        name = match.group(0)
        cursor = match.end()
        while cursor < len(text) and text[cursor] in " \t":
            cursor += 1
        if cursor >= len(text) or text[cursor] != "(":
            raise FilterError(f"expected '(' after {name!r} at offset {cursor}")
        args, end = _parse_args(text, cursor + 1)
        command = Command(
            name=name,
            args=args,
            start=pos,
            end=end,
            top_level=depth == 0,
            text=text[pos:end],
        )
        lowered = name.lower()
        if lowered in BLOCK_CLOSE:
            depth = max(0, depth - 1)
            command.top_level = False
        elif lowered in BLOCK_OPEN:
            depth += 1
        commands.append(command)
        pos = end
    return commands


def _parse_args(text: str, pos: int) -> tuple[list[Arg], int]:
    args: list[Arg] = []
    parens = 0
    while pos < len(text):
        char = text[pos]
        if char.isspace():
            pos += 1
        elif char == "#":
            bracket = _bracket_close(text, pos + 1)
            if bracket:
                pos = bracket[0]
            else:
                newline = text.find("\n", pos)
                pos = len(text) if newline < 0 else newline + 1
        elif char == ")" and parens == 0:
            return args, pos + 1
        elif char == "(":
            parens += 1
            args.append(Arg("(", "("))
            pos += 1
        elif char == ")":
            parens -= 1
            args.append(Arg(")", ")"))
            pos += 1
        elif char == '"':
            end = pos + 1
            while end < len(text) and text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            if end >= len(text):
                raise FilterError("unterminated quoted CMake argument")
            args.append(Arg(text[pos : end + 1], text[pos + 1 : end]))
            pos = end + 1
        elif char == "[" and _bracket_close(text, pos):
            end, inner = _bracket_close(text, pos)  # type: ignore[misc]
            args.append(Arg(text[pos:end], inner))
            pos = end
        else:
            end = pos
            while (
                end < len(text) and not text[end].isspace() and text[end] not in '()#"'
            ):
                end += 1
            args.append(Arg(text[pos:end], text[pos:end]))
            pos = end
    raise FilterError("unterminated CMake command")


# --------------------------------------------------------------------------------------
# CTest entries
# --------------------------------------------------------------------------------------


@dataclass
class Entry:
    name: str
    add: Command
    command_args: list[Arg]
    labels: set[str] = field(default_factory=set)
    properties: list[Command] = field(default_factory=list)

    @property
    def filter_arg(self) -> Arg | None:
        for arg in self.command_args:
            if arg.value.startswith(FILTER_FLAG):
                return arg
        return None

    @property
    def executable(self) -> str:
        for arg in self.command_args:
            if not arg.value.startswith("-"):
                return arg.value.rsplit("/", 1)[-1]
        return ""

    def signature(self) -> tuple[str, ...]:
        """The command without its gtest filter, to find entries that repeat each other."""
        return tuple(
            a.value for a in self.command_args if not a.value.startswith(FILTER_FLAG)
        )


def _entries(commands: list[Command]) -> dict[str, Entry]:
    entries: dict[str, Entry] = {}
    for command in commands:
        if not command.top_level or command.lower != "add_test" or not command.args:
            continue
        args = command.args
        if args[0].value.upper() == "NAME":
            if len(args) < 2:
                continue
            name = args[1].value
            rest = args[2:]
            if rest and rest[0].value.upper() == "COMMAND":
                rest = rest[1:]
            # Stop at the next keyword of the NAME signature.
            cut = next(
                (
                    i
                    for i, a in enumerate(rest)
                    if a.value
                    in ("WORKING_DIRECTORY", "CONFIGURATIONS", "COMMAND_EXPAND_LISTS")
                ),
                len(rest),
            )
            rest = rest[:cut]
        else:
            name = args[0].value
            rest = args[1:]
        entries[name] = Entry(name=name, add=command, command_args=rest)
    for command in commands:
        if not command.top_level or command.lower != "set_tests_properties":
            continue
        values = [a.value for a in command.args]
        if "PROPERTIES" not in values:
            continue
        split = values.index("PROPERTIES")
        names = values[:split]
        props = values[split + 1 :]
        for name in names:
            entry = entries.get(name)
            if entry is None:
                continue
            entry.properties.append(command)
            for key, value in zip(props[0::2], props[1::2]):
                if key == "LABELS":
                    entry.labels = {label for label in value.split(";") if label}
    return entries


def is_bundle_entry(entry: Entry) -> bool:
    values = [a.value for a in entry.command_args]
    if "--benchmark-reference" in values or entry.filter_arg is None:
        return False
    return "--test-engine" in values or entry.executable in BUNDLE_BINARIES


@dataclass
class Plan:
    tier: str
    wanted_patterns: list[str] | None  # suites derived from --ops
    raw_filter: str | None


def new_filter_for(entry: Entry, plan: Plan) -> str | None:
    """The replacement gtest filter value for a bundle entry, or None to drop it."""
    arg = entry.filter_arg
    assert arg is not None
    orig_positive, orig_negative = split_filter(arg.value[len(FILTER_FLAG) :])
    if plan.raw_filter is not None:
        positive, negative = split_filter(plan.raw_filter)
        if "-" in plan.raw_filter:
            return join_filter(positive, negative)
        return join_filter(positive, [DEFAULT_NEGATIVE])
    assert plan.wanted_patterns is not None
    positive = narrow_positive(orig_positive, plan.wanted_patterns)
    if not positive:
        return None
    return join_filter(positive, orig_negative)


def _rewrite_properties(command: Command, kept: set[str]) -> str | None:
    values = [a.value for a in command.args]
    split = values.index("PROPERTIES")
    names = [a for a in command.args[:split] if a.value in kept]
    if not names:
        return None
    properties_start = command.args[split].raw
    tail = command.text[command.text.index(properties_start, command.text.index("(")) :]
    tail = tail.rstrip()
    if tail.endswith(")"):
        tail = tail[:-1].rstrip()
    return f"{command.name}({' '.join(a.raw for a in names)} {tail})"


def _leading_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if line.startswith("#"):
            lines.append(line)
        else:
            break
    return "\n".join(lines)


def process_text(text: str, plan: Plan) -> tuple[str, list[str]]:
    """Return the rewritten file and one report line per kept entry."""
    commands = parse_commands(text)
    entries = _entries(commands)
    kept: dict[str, str] = {}
    seen_signatures: set[tuple[str, ...]] = set()
    for entry in entries.values():
        if plan.tier not in entry.labels or not is_bundle_entry(entry):
            continue
        new_value = new_filter_for(entry, plan)
        if new_value is None:
            continue
        if plan.raw_filter is not None:
            signature = entry.signature()
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
        kept[entry.name] = new_value

    out = [
        _leading_comments(text),
        "# Narrowed by filter_ctest_gtests.py (workflow-selected tests).",
    ]
    report = []
    for name, value in kept.items():
        entry = entries[name]
        arg = entry.filter_arg
        assert arg is not None
        replaced = entry.add.text.replace(arg.raw, f"[[{FILTER_FLAG}{value}]]", 1)
        out.append(replaced)
        for properties in entry.properties:
            rewritten = _rewrite_properties(properties, set(kept))
            if rewritten:
                out.append(rewritten)
        report.append(f"{name}: --gtest_filter={value}")
    return "\n\n".join(part for part in out if part) + "\n", report


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


def tiers_up_to(tier: str, tier_only: bool) -> list[str]:
    if tier not in TIERS:
        raise FilterError(f"unknown tier {tier!r}; expected one of {', '.join(TIERS)}")
    return [tier] if tier_only else list(TIERS[: TIERS.index(tier) + 1])


def wanted_suite_patterns(ops: list[str], tier: str, tier_only: bool) -> list[str]:
    """``<tier>_<Op>_*`` for each tier and op. Ops may use ``*`` and ``?``."""
    for op in ops:
        if not OP_PATTERN_RE.match(op):
            raise FilterError(
                f"invalid op {op!r}: use letters, digits, '_', '*' and '?'"
            )
    return [f"{t}_{op}_*" for t in tiers_up_to(tier, tier_only) for op in ops]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--test-dir", required=True, type=Path, help="component ctest directory"
    )
    parser.add_argument("--tier", required=True, choices=TIERS)
    parser.add_argument(
        "--ops", default="", help="comma-separated bundle ops, globs allowed"
    )
    parser.add_argument(
        "--gtest-filter", default="", help="gtest filter used instead of --ops"
    )
    parser.add_argument("--tier-only", action="store_true", help="skip the lower tiers")
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    args = parser.parse_args(argv)
    if bool(args.ops.strip()) == bool(args.gtest_filter.strip()):
        parser.error("give exactly one of --ops and --gtest-filter")
    return args


def build_plan(args: argparse.Namespace) -> Plan:
    if args.gtest_filter.strip():
        value = args.gtest_filter.strip()
        if not FILTER_VALUE_RE.match(value):
            raise FilterError(f"invalid gtest filter {value!r}")
        return Plan(tier=args.tier, wanted_patterns=None, raw_filter=value)
    ops = [op.strip() for op in args.ops.split(",") if op.strip()]
    return Plan(
        tier=args.tier,
        wanted_patterns=wanted_suite_patterns(ops, args.tier, args.tier_only),
        raw_filter=None,
    )


def run(args: argparse.Namespace) -> int:
    plan = build_plan(args)
    files = sorted(args.test_dir.rglob("CTestTestfile.cmake"))
    if not files:
        raise FilterError(f"no CTestTestfile.cmake under {args.test_dir}")
    total = 0
    for path in files:
        new_text, report = process_text(path.read_text(encoding="utf-8"), plan)
        print(
            f"{path}: kept {len(report)} test entr{'y' if len(report) == 1 else 'ies'}"
        )
        for line in report:
            print(f"  {line}")
        total += len(report)
        if not args.dry_run:
            path.write_text(new_text, encoding="utf-8")
    if total == 0:
        raise FilterError(
            f"no '{args.tier}' bundle test entry in {args.test_dir} matches "
            f"{args.ops or args.gtest_filter!r}; nothing would run"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return run(parse_args(sys.argv[1:] if argv is None else argv))
    except FilterError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
