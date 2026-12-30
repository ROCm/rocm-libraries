# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Plan launch overrides for each exact row of a TensileLite logic file.

``python -m tensilelite.Kintsugi space ...`` prints the parameter space instead. That is
the catalog of an architecture, the witnesses of a logic file or what one kernel lights.
"""

import argparse
import sys
from contextlib import redirect_stdout
from pathlib import Path

from . import canonical_json, plan_candidates


def _targets(values: list[str]) -> dict[str, int]:
    targets = {}
    for value in values:
        name, _, text = value.partition("=")
        if not name or not text:
            raise ValueError("--target expects NAME=VALUE")
        if name in targets:
            raise ValueError(f"Only one --target is allowed for {name}")
        try:
            targets[name] = int(text)
        except ValueError:
            raise ValueError(f"--target {name} expects an integer") from None
    return targets


def main() -> None:
    if sys.argv[1:2] == ["space"]:
        from .space.__main__ import main as space

        return space(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logic_file", type=Path)
    parser.add_argument("--compute-units", type=int, metavar="N", help="Used if CUCount is absent")
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override a default target",
    )
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    if args.output:
        from .space.__main__ import same_file

        if same_file(args.output, args.logic_file):
            parser.error(f"cannot overwrite the input logic file {args.logic_file}")
    try:
        with redirect_stdout(sys.stderr):
            plan = plan_candidates(
                args.logic_file, compute_units=args.compute_units, targets=_targets(args.target)
            )
        payload = canonical_json(plan).encode("utf-8")
        if args.output:
            args.output.write_bytes(payload)
        else:
            sys.stdout.buffer.write(payload)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
