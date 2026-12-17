# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The ``trained_codegen`` records of the shipped trained rankers: list them, and mark
the ones whose kernels' code moved ``stale``.

``report`` lists every bound ranker's record. With ``--fail-on-stale`` it exits 1 when
any of them is ``stale``: a release ships none (the ``hipdnn_ranker_release_check`` CTest
entry runs it).

``mark-stale`` recomputes the codegen fingerprint (``codegen_fingerprint.py``) of every
bound ranker whose KDPs this checkout has, and marks each record whose value moved
``basis: stale`` with ``stale_since``, the commit the change is on top of. It keeps
``sha256``, edits every file that holds the record (the bundle's two configs, and
``general_bwd_trained_rankers.yaml`` for the backward main slot) in place, and adds a
note to the model's ``TRAINING.md``. ``--engine``/``--arch`` (and ``--slot``) mark one
record stale without a moved fingerprint, with ``--reason`` saying why.

Exit 0, 1 for ``report --fail-on-stale`` with a stale record, 2 on unusable input
(including ``mark-stale`` when no record's KDPs are pulled, so nothing was checked).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[1]
_REPO = _ROOT.parents[3]
_CONFIGS = _ROOT / "configs"
_PROVIDER = _REPO / "dnn-providers/hip-kernel-provider"
_DESCRIPTORS = _PROVIDER / "src/engines/kernel_ingestor_engine/descriptors"
#: Files other than ``configs/*.yaml`` that hold a ``trained_codegen`` record.
_SOURCE_RECORDS = (
    _PROVIDER / "descriptor-packaging/tools/general_bwd_trained_rankers.yaml",
)

for _path in (_ROOT, _ROOT / "tools"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from codegen.config_loader import ConfigError, load_config  # noqa: E402


@dataclass(frozen=True)
class Record:
    """One bound ranker's ``trained_codegen`` entry."""

    config: Path
    engine: str
    #: ``None`` for the engine's own ranker, else the slot's name.
    slot: str | None
    arch: str
    entry: dict
    kdps: tuple[Path, ...]
    bundle: Path

    @property
    def owner(self) -> str:
        return "engine" if self.slot is None else f"slots[{self.slot}]"

    @property
    def stale(self) -> bool:
        return self.entry["basis"] == "stale"


def engine_kdps(config, bundle: Path) -> list[Path]:
    """The shipped KDP of each of the engine's packs."""
    return [
        bundle / "artifacts" / f"{config.kdp_stem(p)}.kdp.json" for p in config.packs
    ]


def slot_kdps(config, bundle: Path, slot, arch: str) -> list[Path]:
    """The shipped KDPs of ``slot`` on ``arch``: its packs built for every arch or for
    ``arch``."""
    return [
        bundle / "artifacts" / f"{config.kdp_stem(p)}.kdp.json"
        for p in config.packs
        if p.slot == slot.name and (not p.arch or arch in p.arch)
    ]


def _binds_a_ranker(raw: dict) -> bool:
    """Whether the engine or any slot binds a trained ``sort_kernel_catalog`` model."""
    owners = [raw.get("engine") or {}, *(raw.get("slots") or [])]
    return any((o.get("heuristics") or {}).get("sort_kernel_catalog") for o in owners)


def selection_configs(configs: Path = _CONFIGS) -> list[Path]:
    """The selection configs (not the ``.engine.yaml`` halves) that bind a ranker."""
    return [
        p
        for p in sorted(configs.glob("*.yaml"))
        if not p.name.endswith(".engine.yaml")
        and _binds_a_ranker(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    ]


def records(configs: Path = _CONFIGS, descriptors: Path = _DESCRIPTORS) -> list[Record]:
    """Every bound ranker's ``trained_codegen`` record under @p configs."""
    out = []
    for path in selection_configs(configs):
        config = load_config(path)
        bundle = descriptors / config.authored_subpath
        if config.engine.heuristics.get("sort_kernel_catalog"):
            kdps = tuple(engine_kdps(config, bundle))
            for arch, entry in config.engine.trained_codegen.items():
                out.append(
                    Record(path, config.engine.name, None, arch, entry, kdps, bundle)
                )
        for slot in config.slots:
            if not slot.heuristics.get("sort_kernel_catalog"):
                continue
            for arch, entry in slot.trained_codegen.items():
                kdps = tuple(slot_kdps(config, bundle, slot, arch))
                out.append(
                    Record(
                        path, config.engine.name, slot.name, arch, entry, kdps, bundle
                    )
                )
    return out


def shipped_fingerprint(record: Record) -> str | None:
    """The codegen fingerprint of the record's shipped KDPs, or ``None`` when this
    checkout lacks any of them (dvc pull)."""
    if not all(k.is_file() for k in record.kdps):
        return None
    import codegen_fingerprint

    return codegen_fingerprint.codegen_fingerprints(
        [json.loads(k.read_text(encoding="utf-8")) for k in record.kdps],
        record.arch,
        record.entry["llvm_flavor"],
    )


# ---------------------------------------------------------------------------
# editing a record in place
# ---------------------------------------------------------------------------


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def mark_entry_stale(text: str, arch: str, sha256: str, since: str) -> tuple[str, int]:
    """@p text with every ``trained_codegen.<arch>`` entry whose ``sha256`` is @p sha256
    marked ``basis: stale`` with ``stale_since: <since>``, and how many were marked. Only
    the ``basis`` line changes and one line is added, so the rest of the file is kept as
    written. An entry already stale is left alone."""
    lines = text.splitlines(keepends=True)
    digest = re.compile(rf"\s*sha256:\s*{re.escape(sha256)}\s*$")
    marked = 0
    i = 0
    while i < len(lines):
        if not digest.fullmatch(lines[i].rstrip("\n")):
            i += 1
            continue
        field_indent = _indent(lines[i])
        head = _entry_head(lines, i, field_indent, arch)
        if head is None:
            i += 1
            continue
        end = head + 1
        while end < len(lines) and (
            not lines[end].strip() or _indent(lines[end]) >= field_indent
        ):
            end += 1
        block = range(head + 1, end)
        if any(lines[j].lstrip().startswith("stale_since:") for j in block):
            i = end
            continue
        basis = [j for j in block if lines[j].lstrip().startswith("basis:")]
        if len(basis) != 1:
            raise ValueError(
                f"trained_codegen.{arch} with sha256 {sha256}: no basis line"
            )
        j = basis[0]
        pad = " " * _indent(lines[j])
        newline = "\n" if lines[j].endswith("\n") else ""
        lines[j] = f"{pad}basis: stale\n"
        lines.insert(j + 1, f"{pad}stale_since: {since}{newline}")
        marked += 1
        i = end + 1
    return "".join(lines), marked


def _entry_head(lines: list[str], i: int, field_indent: int, arch: str) -> int | None:
    """The line of the ``<arch>:`` key above the field on line @p i, when that key sits
    directly under a ``trained_codegen:`` key; else ``None``."""
    head = i - 1
    while head >= 0 and (
        not lines[head].strip() or _indent(lines[head]) >= field_indent
    ):
        head -= 1
    if head < 0 or lines[head].strip() != f"{arch}:":
        return None
    parent = head - 1
    arch_indent = _indent(lines[head])
    while parent >= 0 and (
        not lines[parent].strip() or _indent(lines[parent]) >= arch_indent
    ):
        parent -= 1
    if parent < 0 or lines[parent].strip().lstrip("- ") != "trained_codegen:":
        return None
    return head


def record_files(configs: Path = _CONFIGS) -> list[Path]:
    """Every file that may hold a ``trained_codegen`` record."""
    return sorted(configs.glob("*.yaml")) + [p for p in _SOURCE_RECORDS if p.is_file()]


def training_notes(record: Record) -> list[Path]:
    """The ``TRAINING.md`` files of the record's models."""
    parts = ("*", record.slot) if record.slot else ("*",)
    base = record.bundle / "heuristics"
    pattern = "/".join(
        (*parts, "sort_kernel_catalog", record.arch, "**", "TRAINING.md")
    )
    return sorted(base.glob(pattern))


def stale_note(record: Record, since: str, reason: str, shipped: str | None) -> str:
    now = f"; the shipped code's is `{shipped[:8]}…`" if shipped else ""
    body = (
        f"{reason.rstrip('.')}. The record keeps the codegen fingerprint "
        f"`{record.entry['sha256'][:8]}…`{now}. A release ships no stale model: retrain "
        f'or revalidate it first (IngestorGenerator README, "Trained rankers and '
        f'catalog changes").'
    )
    return f"\n## Stale since `{since}`\n\n" + textwrap.fill(body, width=98) + "\n"


def mark_stale(
    record: Record,
    since: str,
    reason: str,
    shipped: str | None = None,
    configs: Path = _CONFIGS,
    files: list[Path] | None = None,
) -> list[Path]:
    """Mark @p record stale in every file that holds it and note it in its
    ``TRAINING.md``. Returns the files changed. Raises `ValueError` when the record's own
    selection config does not hold it, or when the configs no longer load as stale."""
    changed = []
    for path in files if files is not None else record_files(configs):
        text, marked = mark_entry_stale(
            path.read_text(encoding="utf-8"), record.arch, record.entry["sha256"], since
        )
        if marked:
            path.write_text(text, encoding="utf-8")
            changed.append(path)
    if record.config not in changed:
        raise ValueError(
            f"{record.config.name}: no {record.owner}.trained_codegen.{record.arch} entry "
            f"with sha256 {record.entry['sha256']} to mark"
        )
    reloaded = load_config(record.config)
    owner = (
        reloaded.engine
        if record.slot is None
        else next(s for s in reloaded.slots if s.name == record.slot)
    )
    entry = owner.trained_codegen[record.arch]
    if entry.get("basis") != "stale" or entry.get("stale_since") != since:
        raise ValueError(
            f"{record.config.name}: the edit did not load as stale: {entry}"
        )
    for note in training_notes(record):
        with note.open("a", encoding="utf-8") as out:
            out.write(stale_note(record, since, reason, shipped))
        changed.append(note)
    return changed


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------


def _since(args) -> str:
    if args.since:
        return args.since
    out = subprocess.run(
        ["git", "-C", str(_ROOT), "merge-base", "HEAD", args.base],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()[:12]


def _report(args) -> int:
    found = records()
    for r in found:
        since = f" since {r.entry['stale_since']}" if r.stale else ""
        print(f"{r.engine} {r.owner} {r.arch}: {r.entry['basis']}{since}")
    stale = [r for r in found if r.stale]
    if stale and args.fail_on_stale:
        print(
            f"{len(stale)} stale ranker record(s): retrain or revalidate each before a "
            f'release (IngestorGenerator README, "Trained rankers and catalog changes").',
            file=sys.stderr,
        )
        return 1
    return 0


def _mark(args) -> int:
    found = records()
    forced = args.engine is not None
    if forced != (args.arch is not None) or (args.slot and not forced):
        print("--engine and --arch go together (with --slot optional)", file=sys.stderr)
        return 2
    if forced and not args.reason:
        print("marking a record stale by hand needs --reason", file=sys.stderr)
        return 2
    since = _since(args)
    todo = []
    if forced:
        todo = [
            (r, None)
            for r in found
            if r.engine == args.engine and r.arch == args.arch and r.slot == args.slot
        ]
        if not todo:
            print(
                f"no record for {args.engine} {args.slot or 'engine'} {args.arch}",
                file=sys.stderr,
            )
            return 2
        if todo[0][0].stale:
            print(f"{args.engine} {args.arch}: already stale")
            return 0
    else:
        checked = unchecked = 0
        for r in found:
            if r.stale:
                continue
            shipped = shipped_fingerprint(r)
            if shipped is None:
                unchecked += 1
                print(f"{r.engine} {r.owner} {r.arch}: KDPs not pulled, not checked")
                continue
            checked += 1
            if shipped != r.entry["sha256"]:
                todo.append((r, shipped))
        if unchecked and not checked:
            print(
                f"{unchecked} record(s) not checked and none checked: dvc pull the KDPs first",
                file=sys.stderr,
            )
            return 2
    reason = args.reason or "The kernels' code changed"
    for r, shipped in todo:
        if args.dry_run:
            print(f"{r.engine} {r.owner} {r.arch}: would mark stale since {since}")
            continue
        changed = mark_stale(r, since, reason, shipped)
        print(f"{r.engine} {r.owner} {r.arch}: stale since {since}")
        for path in changed:
            print(f"  {path.relative_to(_REPO)}")
    if not todo:
        print("no moved codegen fingerprint")
        if not forced and unchecked:
            print(
                f"{unchecked} record(s) not checked: dvc pull their KDPs to check them"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report", help="list the trained_codegen records")
    report.add_argument("--fail-on-stale", action="store_true")
    mark = sub.add_parser("mark-stale", help="mark moved records stale")
    mark.add_argument(
        "--base",
        default="origin/develop",
        help="stale_since is HEAD's merge-base with this ref",
    )
    mark.add_argument("--since", help="the stale_since commit, instead of --base")
    mark.add_argument("--engine", help="mark this engine's record without a move")
    mark.add_argument("--slot", help="with --engine: the slot's record")
    mark.add_argument("--arch", help="with --engine: the arch")
    mark.add_argument("--reason", help="the note's first sentence")
    mark.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        return _report(args) if args.command == "report" else _mark(args)
    except (ConfigError, ValueError, subprocess.CalledProcessError) as err:
        print(f"ranker_records: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
