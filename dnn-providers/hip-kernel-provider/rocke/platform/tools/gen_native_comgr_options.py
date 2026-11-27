#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Generate the native runtime's -mllvm allowlist from the Python runtime's measured table."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rocke.runtime.compiler_options import measured_answers


def main(output):
    rows = ["#pragma once", "#include <string_view>", "namespace rocke::detail {",
            "inline bool option_accepted(std::string_view option, unsigned major) {", "    return false"]
    for option, column in sorted(measured_answers().items()):
        for major, answer in sorted(column.items()):
            if answer.accepted:
                rows.append(f"        || (option == {json.dumps(option)} && major == {major}u)")
    rows += ["        ;", "}", "} // namespace rocke::detail", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(rows), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
