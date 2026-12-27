# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Canonical emitted sources for the develop-anchored stock source snapshots."""
import re
from hashlib import sha256
from pathlib import Path

import yaml

import codegen_harness as H

STORE_DATA = Path(__file__).parent / "data/test_data/_logic/bespoke_store_batching"


def logic_variant(recipe, destination, *, problem=None, solution=None):
    document = yaml.safe_load(Path(recipe).read_text())
    document["ProblemType"].update(problem or {})
    document["Solutions"][0].update(solution or {})
    destination.write_text(yaml.safe_dump(document, sort_keys=False))
    return destination


def canonical_source(source):
    # The existing characterization convention ignores prose and random labels,
    # but retains instructions, operands, directives, labels and ABI metadata.
    source = H.canonicalize_asm(source)
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    return "\n".join(text for line in source.splitlines()
                     if (text := line.split("//", 1)[0].strip()))


def source_snapshot(source):
    return {"sha256": sha256(canonical_source(source).encode("utf-8")).hexdigest()}
