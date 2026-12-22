# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Dispatch installed commands without importing the ROCm generator up front."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from functools import partial
import sys

_COMMAND_HELP = {
    "benchmark-cluster": "run the distributed benchmark workflow",
    "create-library": "generate device libraries from library logic",
    "generate-summations": "generate summation models for library logic",
    "logic": "validate library logic",
    "logic-to-yaml": "convert library logic to a TensileLite configuration",
    "merge-library": "merge tuned library logic without regressions",
    "retune-library": "retune an existing library logic file",
    "run": "run the benchmark and tuning workflow",
    "update-library": "update library logic files",
    "verify-stinky-elf-text": "compare the Stinky instruction byte count with an ELF .text section",
}


def _invoke_sys_argv_main(
    entry_point: Callable[[], int | None], command: str, argv: Sequence[str] | None
) -> int | None:
    """Forward dispatcher arguments to an entry point that reads ``sys.argv``."""
    previous_argv = sys.argv
    try:
        sys.argv = [f"tensilelite {command}", *(argv or [])]
        return entry_point()
    finally:
        sys.argv = previous_argv


def _handler(command: str) -> Callable[[Sequence[str] | None], int | None]:
    if command == "benchmark-cluster":
        from tensilelite.benchmark_cluster import main

        return partial(_invoke_sys_argv_main, main, command)
    if command == "create-library":
        from tensilelite.create_library.run import main

        return main
    if command == "generate-summations":
        from tensilelite.GenerateSummations import main

        return main
    if command == "logic":
        from tensilelite.logic.run import main

        return main
    if command == "logic-to-yaml":
        from tensilelite.lib_logic_to_yaml import main

        return partial(_invoke_sys_argv_main, main, command)
    if command == "merge-library":
        from tensilelite.merge_library import main

        return partial(_invoke_sys_argv_main, main, command)
    if command == "retune-library":
        from tensilelite.retune_library import main

        return partial(_invoke_sys_argv_main, main, command)
    if command == "run":
        from tensilelite.run import main

        return main
    if command == "update-library":
        from tensilelite.update_library import main

        return partial(_invoke_sys_argv_main, main, command)
    if command == "verify-stinky-elf-text":
        from tensilelite_verify_stinky_elf_text import main

        return partial(main, prog=f"tensilelite {command}")
    raise AssertionError(f"unhandled command: {command}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tensilelite",
        description="TensileLite generator, validation, and tuning tools.",
    )
    parser.add_argument("--version", action="store_true", help="show the TensileLite version")
    parser.add_argument("command", nargs="?", choices=tuple(_COMMAND_HELP), help="command to run")
    return parser


def _print_help(parser: argparse.ArgumentParser) -> None:
    parser.print_help()
    print("\ncommands:")
    width = max(map(len, _COMMAND_HELP))
    for name, description in _COMMAND_HELP.items():
        print(f"  {name:<{width}}  {description}")


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    if not args or args[0] in {"-h", "--help"}:
        _print_help(parser)
        return 0
    if args[0] == "--version":
        if len(args) != 1:
            parser.error("--version does not accept additional arguments")
        from tensilelite import __version__

        print(__version__)
        return 0
    command = args.pop(0)
    if command not in _COMMAND_HELP:
        parser.error(f"invalid command: {command!r}")
    result = _handler(command)(args)
    return 0 if result is None else int(result)
