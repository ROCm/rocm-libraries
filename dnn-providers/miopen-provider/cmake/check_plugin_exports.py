#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Checks the dynamic symbol table of the MIOpen hipDNN plugin.

The plugin must export only its hipdnn* entry points, as text (`T`) symbols.
An exported C++ standard library instantiation (`W`, `V`) or unique inline
static (`u`) lets libMIOpen and its dependencies bind into the plugin, which
then stays mapped after hipDNN unloads it under HIPDNN_PLUGIN_UNLOAD_EAGER.

Reads `<nm> -D --defined-only <plugin>`, or the same text from a file given
with --nm-output, and prints one `plugin exports check: PASS` or
`plugin exports check: FAIL` line; exits 0 only on PASS. An empty symbol list
fails, so a stripped plugin or a failed nm run cannot pass.
"""

import argparse
import subprocess
import sys
from pathlib import Path

PASS = "plugin exports check: PASS"
FAIL = "plugin exports check: FAIL"
REQUIRED_SYMBOL = "hipdnnPluginGetName"
EXPORT_PREFIX = "hipdnn"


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
            check=False,
        )
    except OSError as error:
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
        except OSError as error:
            print(f"{FAIL}: cannot read {args.nm_output}: {error}")
            return 1
    else:
        text, error = run_nm(args.nm, args.plugin)
        if error:
            print(f"{FAIL}: {error}")
            return 1

    symbols, unparsed = parse_nm(text)
    if unparsed:
        print(f"{FAIL}: {len(unparsed)} unparsable nm lines for {args.plugin}:")
        for line in unparsed:
            print(f"  {line}")
        return 1
    if not symbols:
        print(f"{FAIL}: {args.plugin} lists no defined dynamic symbols")
        return 1

    unexpected = [
        (symbol_type, name)
        for symbol_type, name in symbols
        if symbol_type != "T" or not name.startswith(EXPORT_PREFIX)
    ]
    if unexpected:
        print(
            f"{FAIL}: {args.plugin} exports {len(unexpected)} symbols other than "
            f"{EXPORT_PREFIX}* text symbols:"
        )
        for symbol_type, name in unexpected:
            print(f"  {symbol_type} {name}")
        return 1
    if REQUIRED_SYMBOL not in {name for _, name in symbols}:
        print(f"{FAIL}: {args.plugin} does not export {REQUIRED_SYMBOL}")
        return 1

    print(f"{PASS} ({len(symbols)} symbols)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
