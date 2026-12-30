# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Print as JSON the parameter space of a logic file or tuning config, or the oracle's
answers about one stored kernel."""

import argparse
import sys
from contextlib import redirect_stdout
from pathlib import Path

from ..schema import canonical_json
from .schema import light, region


def config_arguments(command: argparse.ArgumentParser, *, required: bool = False) -> None:
    """Add the options that choose one size group of a tuning config."""
    command.add_argument(
        "--config", type=Path, required=required, help="TensileLite tuning config to read"
    )
    command.add_argument("--arch", help="architecture the config is read for, such as gfx942")
    command.add_argument(
        "--problem", type=int, metavar="N", help="index into BenchmarkProblems (default 0)"
    )
    command.add_argument(
        "--group", type=int, metavar="N", help="size group of that problem (default 0)"
    )


def config_document(args, permutations: list[int]) -> dict:
    from .config import activate_config

    return activate_config(
        args.config,
        arch=args.arch,
        problem=0 if args.problem is None else args.problem,
        group=0 if args.group is None else args.group,
        permutations=permutations,
    )


def same_file(first: Path, second: Path) -> bool:
    """Whether ``first`` and ``second`` name one existing file, through a symbolic or a hard
    link too."""
    try:
        return first.samefile(second)
    except OSError:  # one of them does not exist
        return False


def check_source(parser: argparse.ArgumentParser, args) -> None:
    """Require exactly one of ``--logic`` and ``--config``, with the options each needs.

    Also refuse an ``--output`` that would overwrite the input (``same_file``).
    """
    logic, config = getattr(args, "logic", None), getattr(args, "config", None)
    if (logic is None) == (config is None):
        parser.error("give either --logic or --config")
    if config is not None and not args.arch:
        parser.error("--config needs --arch: a tuning config is read for one architecture")
    if config is not None and getattr(args, "slot", None) is not None:
        parser.error("--slot selects a stored kernel; a config selects --permutation")
    if logic is not None:
        # A selector is present when given at all, so 0 counts.
        for name in ("permutation", "arch", "problem", "group"):
            if getattr(args, name, None) not in (None, []):
                parser.error(f"--{name} reads a --config, not a --logic file")
    for name in ("logic", "config"):
        source = getattr(args, name, None)
        if args.output and source and same_file(args.output, source):
            parser.error(f"cannot overwrite --{name} input {source}")


# Exit codes of ``parity`` beyond success and an invalid invocation (2).
DISAGREES, INCOMPLETE = 1, 3


def _names(text: str) -> list[str]:
    names = [name.strip() for name in text.split(",") if name.strip()]
    if not names:
        raise argparse.ArgumentTypeError("expected one or more comma-separated fields")
    if len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"a field is named twice in {text!r}")
    return names


def positive(text: str) -> int:
    """A positive whole number, for counts and limits."""
    try:
        number = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, not {text!r}") from None
    if number <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, not {text!r}")
    return number


def seconds(text: str) -> float:
    """A positive, finite number of seconds."""
    try:
        number = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number of seconds, not {text!r}") from None
    if not 0 < number < float("inf"):
        raise argparse.ArgumentTypeError(f"expected a positive, finite time, not {text!r}")
    return number


def parity_code(report: dict) -> int:
    """The exit code of ``parity``, 0 if complete and agreeing, else DISAGREES or INCOMPLETE."""
    if report["gate"]["disagreements"]:
        return DISAGREES
    return 0 if report["gate"]["complete"] else INCOMPLETE


def _saved(path: Path) -> list[dict]:
    """The records of one saved evidence file, which holds a list or ``{"evidence": [...]}``."""
    import json

    try:
        loaded = json.loads(path.read_bytes())
    except ValueError as error:
        raise ValueError(f"--evidence {path} is not JSON: {error}") from error
    if isinstance(loaded, dict):
        loaded = loaded.get("evidence")
        if not isinstance(loaded, list):
            raise ValueError(f"--evidence {path} has no evidence list")
    if not isinstance(loaded, list):
        raise ValueError(f"--evidence {path} is neither a list of records nor a document")
    for place, item in enumerate(loaded):
        if not isinstance(item, dict):
            raise ValueError(f"--evidence {path}: record {place} is not a mapping")
    return loaded


def _evidence(document: dict, args, saved: list[dict]) -> dict:
    """The document with the requested evidence attached; its other sections are untouched."""
    from .evidence import attach

    found = []
    if args.reads:
        from .copies import consumed_records

        found += consumed_records(document, args.logic)
    found += saved
    return attach(document, found) if found else document


def _publish(path: Path, payload: bytes) -> None:
    """Write the whole output or nothing, through a temporary file beside it and one rename."""
    import os
    import tempfile

    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.resolve().parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tensilelite.Kintsugi space", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    catalog = commands.add_parser(
        "catalog", help="the fields, domains, lanes and rules of one architecture"
    )
    catalog.add_argument("--arch", required=True, help="architecture name, for example gfx942")
    witnesses = commands.add_parser(
        "witnesses", help="the catalog and every witness of a logic file or a tuning config"
    )
    lit = commands.add_parser(
        "light", help="every value one stored kernel or one config permutation binds"
    )
    area = commands.add_parser(
        "region", help="the values an unexpanded tuning config requests, with counts"
    )
    moves = commands.add_parser("moves", help="the star of one kernel: moves and request states")
    cut = commands.add_parser("slice", help="an exact table over one to three fields")
    why = commands.add_parser("why", help="the state of one request, its message and rules")
    parity = commands.add_parser("parity", help="replay sampled answers by reloading whole files")
    for command in (witnesses, lit):
        command.add_argument("--logic", type=Path, help="logic YAML to load")
        config_arguments(command)
    config_arguments(area, required=True)
    lit.add_argument("--slot", type=int, metavar="N", help="solution slot in the logic file")
    lit.add_argument("--row", type=int, metavar="R", help="exact row ordinal that selects the slot")
    lit.add_argument(
        "--permutation", type=int, action="append", metavar="N", help="permutation of the config"
    )
    witnesses.add_argument(
        "--permutation",
        type=int,
        action="append",
        default=[],
        metavar="N",
        help="permutation of the config to derive as a witness (repeatable)",
    )
    for command in (moves, cut, why):
        command.add_argument("--logic", type=Path, required=True, help="logic YAML to load")
        command.add_argument(
            "--slot", type=int, required=True, metavar="N", help="solution slot in the file"
        )
    witnesses.add_argument(
        "--reads",
        action="store_true",
        help="attach what each kernel's returned state copy read, as evidence",
    )
    witnesses.add_argument(
        "--evidence",
        type=Path,
        action="append",
        default=[],
        help="attach evidence records from this JSON list (repeatable)",
    )
    moves.add_argument("--field", metavar="P", help="ask only this field")
    moves.add_argument(
        "--complete",
        action="store_true",
        help="ask every other registered value of enumerated fields, not the default probe set; "
        "without --field, skip bypass fields and non-neutral diagnostic values",
    )
    cut.add_argument(
        "--fields", type=_names, required=True, metavar="P,Q", help="one to three axes"
    )
    cut.add_argument(
        "--values",
        action="append",
        default=[],
        metavar="P=V1,V2",
        help="an axis's values, as JSON (default: its registered domain)",
    )
    for command in (cut, why):
        command.add_argument(
            "--set",
            action="append",
            default=[],
            metavar="P=VALUE",
            help="pin a value, as JSON; repeatable",
        )
    parity.add_argument(
        "--logic", type=Path, action="append", required=True, help="logic YAML (repeatable)"
    )
    parity.add_argument("--per-stratum", type=positive, default=200, metavar="N")
    parity.add_argument("--per-type", type=positive, default=2000, metavar="N")
    parity.add_argument("--kernels", type=positive, metavar="N", help="at most N kernels per type")
    parity.add_argument("--budget", type=seconds, metavar="S", help="seconds per library type")
    parity.add_argument("--seed", type=int, default=0)
    for command in (moves, cut, why):
        command.add_argument(
            "--parity-report",
            type=Path,
            metavar="REPORT",
            help="a parity report: hide the answers of every stratum it found a disagreement in",
        )
    for command in (catalog, witnesses, lit, area, moves, cut, why, parity):
        command.add_argument("-o", "--output", type=Path)
    args = parser.parse_args(argv)
    if args.command in ("witnesses", "light", "region"):
        check_source(parser, args)
    if args.command == "light":
        if args.logic is not None and args.slot is None:
            parser.error("light --logic needs --slot")
        if args.config is not None and len(args.permutation or []) != 1:
            parser.error("light --config needs exactly one --permutation")
        if args.config is not None and args.row is not None:
            parser.error("a config permutation has no exact rows")
    if args.command == "witnesses" and args.config is not None and (args.reads or args.evidence):
        parser.error("--reads and --evidence attach to the kernels of a --logic file")
    logic = getattr(args, "logic", None)
    inputs = [("logic", path) for path in (logic if isinstance(logic, list) else [logic])]
    inputs += [("evidence", path) for path in getattr(args, "evidence", [])]
    for name, path in inputs:
        if args.output and path and same_file(args.output, path):
            parser.error(f"cannot overwrite --{name} input {path}")
    try:
        saved = [item for path in getattr(args, "evidence", []) for item in _saved(path)]
        with redirect_stdout(sys.stderr):
            if args.command == "catalog":
                from .catalog import build_catalog

                document = build_catalog(args.arch)
            elif args.command in ("moves", "slice", "why"):
                from .query import run

                document = run(
                    args.command,
                    args.logic,
                    args.slot,
                    field=getattr(args, "field", None),
                    complete=getattr(args, "complete", False),
                    fields=getattr(args, "fields", None),
                    values=getattr(args, "values", None),
                    assignments=getattr(args, "set", None),
                    parity_report=args.parity_report,
                )
            elif args.command == "parity":
                from .parity import sweep

                document = sweep(
                    args.logic,
                    per_stratum=args.per_stratum,
                    per_type=args.per_type,
                    seed=args.seed,
                    kernels=args.kernels,
                    budget=args.budget,
                    progress=lambda text: print(text, file=sys.stderr, flush=True),
                )
            elif args.command == "region":
                document = region(config_document(args, []))
            elif args.config is not None:
                document = config_document(args, args.permutation)
                if args.command == "light":
                    document = light(document, 0)
            else:
                from .activate import activate

                document = activate(args.logic)
                if args.command == "witnesses":
                    document = _evidence(document, args, saved)
                if args.command == "light":
                    document = light(document, args.slot, args.row)
        payload = canonical_json(document).encode("utf-8")
        if args.output:
            _publish(args.output, payload)
        else:
            sys.stdout.buffer.write(payload)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.command == "parity":
        code = parity_code(document)
        if code:
            gate = document["gate"]
            print(
                f"parity: {gate['disagreements']} disagreements, "
                f"{len(gate['shortfalls'])} shortfalls, complete: {gate['complete']}",
                file=sys.stderr,
            )
        sys.exit(code)


if __name__ == "__main__":
    main()
