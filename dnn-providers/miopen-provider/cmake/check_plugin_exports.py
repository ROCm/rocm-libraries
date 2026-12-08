#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Checks the dynamic symbol table of the MIOpen hipDNN plugin.

The plugin must export only its hipdnn* entry points, as text (`T`) symbols,
and must export every entry point hipDNN requires of an engine plugin.
An exported C++ standard library instantiation (`W`, `V`) or unique inline
static (`u`) lets libMIOpen and its dependencies bind into the plugin, which
then stays mapped after hipDNN unloads it under HIPDNN_PLUGIN_UNLOAD_EAGER.

Reads `<nm> -D --defined-only <plugin>`, or the same text from a file given
with --nm-output, and prints one of three results:

- `plugin exports check: PASS`, exit 0: the symbol table satisfies the policy.
- `plugin exports check: REJECT`, exit 1: the symbol table was read and
  violates the policy (a symbol that is not a `T` hipdnn* symbol, or a
  missing required entry point).
- `plugin exports check: ERROR`, exit 2: the symbol table could not be read
  (nm cannot be run or exits non-zero, the --nm-output file cannot be read,
  or the output has unparsable lines or no symbols at all). An error is not
  a rejection: a stripped plugin or a failed nm run neither passes nor
  rejects.

Command-line usage errors also exit 2, through argparse.
"""

import argparse
import subprocess
import sys
from pathlib import Path

PASS = "plugin exports check: PASS"
REJECT = "plugin exports check: REJECT"
ERROR = "plugin exports check: ERROR"
EXIT_PASS = 0
EXIT_REJECT = 1
EXIT_ERROR = 2
EXPORT_PREFIX = "hipdnn"

# The entry points hipDNN's backend loads with SharedLibrary::getSymbol, which throws when
# the symbol is absent: PluginBase::resolveSymbols in
# projects/hipdnn/backend/src/plugin/PluginCore.cpp and EnginePlugin::resolveSymbols in
# projects/hipdnn/backend/src/plugin/EnginePlugin.cpp. The symbols those functions load with
# tryAssignSymbol are optional and not listed.
REQUIRED_SYMBOLS = (
    "hipdnnPluginGetName",
    "hipdnnPluginGetVersion",
    "hipdnnPluginGetType",
    "hipdnnPluginGetLastErrorString",
    "hipdnnEnginePluginGetAllEngineIds",
    "hipdnnEnginePluginCreate",
    "hipdnnEnginePluginDestroy",
    "hipdnnEnginePluginSetStream",
    "hipdnnEnginePluginGetApplicableEngineIds",
    "hipdnnEnginePluginGetEngineDetails",
    "hipdnnEnginePluginDestroyEngineDetails",
    "hipdnnEnginePluginGetWorkspaceSize",
    "hipdnnEnginePluginCreateExecutionContext",
    "hipdnnEnginePluginDestroyExecutionContext",
    "hipdnnEnginePluginGetWorkspaceSizeFromExecutionContext",
    "hipdnnEnginePluginExecuteOpGraph",
)


def parse_nm(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Returns the (type, name) pairs of `nm` output and the lines it could not parse.

    A line is `<address> <type> <name>`, or `<type> <name>` for a symbol with no
    address. A versioned name (`name@@VERSION`, `name@VERSION`) is reduced to `name`.
    """
    symbols = []
    unparsed = []
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) == 3:
            symbol_type, name = fields[1], fields[2]
        elif len(fields) == 2:
            symbol_type, name = fields
        else:
            unparsed.append(line)
            continue
        symbols.append((symbol_type, name.split("@", 1)[0]))
    return symbols, unparsed


def run_nm(nm: str, plugin: str) -> tuple[str, str]:
    """Returns nm's output for the plugin, or an error message when nm fails."""
    try:
        result = subprocess.run(
            [nm, "-D", "--defined-only", plugin],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except (OSError, UnicodeDecodeError) as error:
        return "", f"cannot run {nm}: {error}"
    if result.returncode != 0:
        return "", f"{nm} exited {result.returncode}: {result.stderr.strip()}"
    return result.stdout, ""


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("plugin", help="the plugin shared library")
    parser.add_argument("--nm", default="nm", help="the nm executable (default: nm)")
    parser.add_argument(
        "--nm-output",
        type=Path,
        help="a file holding `nm -D --defined-only` output, read instead of running nm",
    )
    args = parser.parse_args(argv)

    if args.nm_output is not None:
        try:
            text = args.nm_output.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            print(f"{ERROR}: cannot read {args.nm_output}: {error}")
            return EXIT_ERROR
    else:
        text, error = run_nm(args.nm, args.plugin)
        if error:
            print(f"{ERROR}: {error}")
            return EXIT_ERROR

    symbols, unparsed = parse_nm(text)
    if unparsed:
        print(f"{ERROR}: {len(unparsed)} unparsable nm lines for {args.plugin}:")
        for line in unparsed:
            print(f"  {line}")
        return EXIT_ERROR
    if not symbols:
        print(f"{ERROR}: {args.plugin} lists no defined dynamic symbols")
        return EXIT_ERROR

    unexpected = [
        (symbol_type, name)
        for symbol_type, name in symbols
        if symbol_type != "T" or not name.startswith(EXPORT_PREFIX)
    ]
    exported = {name for symbol_type, name in symbols if symbol_type == "T"}
    missing = [name for name in REQUIRED_SYMBOLS if name not in exported]
    if unexpected:
        print(
            f"{REJECT}: {args.plugin} exports {len(unexpected)} symbols other than "
            f"{EXPORT_PREFIX}* text symbols:"
        )
        for symbol_type, name in unexpected:
            print(f"  {symbol_type} {name}")
    if missing:
        print(
            f"{REJECT}: {args.plugin} does not export {len(missing)} required "
            "entry points as text symbols:"
        )
        for name in missing:
            print(f"  {name}")
    if unexpected or missing:
        return EXIT_REJECT

    print(f"{PASS} ({len(symbols)} symbols)")
    return EXIT_PASS


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
