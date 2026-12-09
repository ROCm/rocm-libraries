#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Writes <name>.jitkcd.json for each std self-test kernel <name>.jitkc (the shared param convention of
# tests/test_std.cpp). usage: python3 mkdesc.py name[:workgroup-expr[:constraint]] ...
import json, sys

for spec in sys.argv[1:]:
    parts = spec.split(":")
    name = parts[0]
    wg = parts[1] if len(parts) > 1 and parts[1] else "target.wave_size"
    cons = [parts[2]] if len(parts) > 2 and parts[2] else []
    d = {
        "schema": "jitkc.descriptor/v0",
        "name": "std_test_" + name,
        "std": "1",
        "kernel": name + ".jitkc",
        "doc": "jitkc-std self-test (tests/test_std.cpp): got/want per slot and thread",
        "module_paths": ["."],
        "params": [
            {"name": "got", "type": "ptr<i32,global>"},
            {"name": "want", "type": "ptr<i32,global>"},
            {"name": "x", "type": "ptr<i32,global>", "readonly": True},
            {"name": "scratch", "type": "ptr<i32,global>"},
            {"name": "n", "type": "i32"},
            {
                "name": "tol",
                "type": "ptr<i32,global>",
                "doc": "ulps per slot/thread (0 = exact)",
            },
        ],
        "constraints": cons,
        "launch": {"workgroup": [wg], "grid": ["1"]},
    }
    json.dump(d, open(name + ".jitkcd.json", "w", newline="\n"), indent=1)
    open(name + ".jitkcd.json", "a", newline="\n").write("\n")
