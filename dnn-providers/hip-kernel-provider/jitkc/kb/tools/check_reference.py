#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Checks kb/language/reference.md against the front end (src/front/jkl_front.cpp).

Every `jitkc.*` function, value method and `target.*` fact registered in jkl_front.cpp must appear in
reference.md (as `jitkc.<name>`, `:<name>(` / `v:<name>` or a target fact name). Exit 1 and list the
missing names otherwise. Run after any change to the `jitkc` builder API:

  python3 kb/tools/check_reference.py            # from the jitkc root
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def registered(src):
    """Returns (functions, methods, target_facts) registered by registerAll / jklGenerator."""

    def table(var):
        m = re.search(
            r"const auto %s = std::to_array<jklL_Reg>\(\s*\{(.*?)\}\);" % var, src, re.S
        )
        return (
            re.findall(r'\{\.name = "(\w+)",\s*\.func = \w+\}', m.group(1)) if m else []
        )

    funcs = table("fns")
    methods = table("methods") + table("vm")
    # The target-fact loop in jklGenerator (it starts with "name"; other `for(const char* f : {...})`
    # loops, e.g. the sandbox's removed string functions, are not facts).
    m = re.search(r'for\(const char\* f : \{("name",[^}]*)\}\)', src)
    facts = re.findall(r'"(\w+)"', m.group(1)) if m else []
    return funcs, methods, facts


def main():
    src = open(os.path.join(ROOT, "src/front/jkl_front.cpp")).read()
    ref = open(os.path.join(ROOT, "kb/language/reference.md")).read()
    funcs, methods, facts = registered(src)
    if not funcs or not methods or not facts:
        print(
            "check_reference: could not find the registration tables in jkl_front.cpp (did they move?)"
        )
        return 1
    missing = []
    for f in funcs:
        # jitkc.sqrt etc. may be listed in a group like `jitkc.sqrt rsqrt exp`; accept the bare word inside such a row.
        if not re.search(r"jitkc\.%s\b" % re.escape(f), ref) and not re.search(
            r"`jitkc\.[\w ]*\b%s\b" % re.escape(f), ref
        ):
            missing.append("jitkc." + f)
    for m in methods:
        if not re.search(r":%s\(" % re.escape(m), ref):
            missing.append(":" + m)
    for t in facts:
        if not re.search(r"`%s`" % re.escape(t), ref):
            missing.append("target." + t)
    if missing:
        print("reference.md is missing: " + ", ".join(missing))
        return 1
    print(
        "reference.md covers %d functions, %d methods, %d target facts"
        % (len(funcs), len(methods), len(facts))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
