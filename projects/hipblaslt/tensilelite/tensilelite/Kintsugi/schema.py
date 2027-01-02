# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Stable serialization and identity for Kintsugi candidates."""

import hashlib
import json

# An edit names what it changes as one exact row of a logic file or as one stored solution.
ROW_SCHEME = "logic-row-v1"
SOLUTION_SCHEME = "logic-solution-v1"
STRUCTURE_SCHEMA = "kintsugi.structure/1"


def canonical_json(document: object) -> str:
    """Return sorted, two-space JSON with a final newline, ready for UTF-8 encoding."""
    return (
        json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def digest(document: object) -> str:
    return hashlib.sha256(canonical_json(document).encode("utf-8")).hexdigest()


def edit_id(logic_sha256: str, edit: dict) -> str:
    """Identify an edit of one exact row independently of its supporting evidence."""
    fields = ("exact_index", "solution_index", "param", "from", "to")
    return digest({"logic_sha256": logic_sha256, **{key: edit[key] for key in fields}})
