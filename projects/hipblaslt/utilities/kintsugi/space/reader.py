# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A reader for ``kintsugi.space/1`` that needs only the standard library.

The contract itself (typed values, support, strokes, request states) and the evidence
validator are defined once, beside the generator, in modules that import nothing from it;
the benchmarks installation ships both, so evidence is always checked. This reader checks a
document against that contract and re-exports the contract's queries (support, strokes,
regions, rows) that the page uses.
"""

from tensilelite.Kintsugi.space.evidence import validate_evidence
from tensilelite.Kintsugi.space.schema import (
    SCHEMA,
    SpaceError,
    light,
    region,
    row_index,
    row_key,
    section_fields,
    strokes,
    support,
    validate,
    validate_query,
    witness_rows,
)

from ..schema import SchemaError, decode

# What a malformed structure raises before an invariant can be checked.
_MALFORMED = (SpaceError, KeyError, TypeError, AttributeError, IndexError, ValueError)


def load(data: bytes) -> dict:
    """Decode and check one document, its evidence included.

    Duplicate fields, broken invariants and malformed structures are ``SchemaError``.
    """
    document = decode(data)
    try:
        validate(document)
        validate_evidence(document)
    except SchemaError:
        raise
    except _MALFORMED as error:
        raise SchemaError(str(error)) from error
    return document


def load_query(data: bytes) -> dict:
    """Decode and check one query record, which is moves, a slice or why a request is absent.

    A contradictory or malformed record is ``SchemaError``.
    """
    record = decode(data)
    try:
        validate_query(record)
    except SchemaError:
        raise
    except _MALFORMED as error:
        raise SchemaError(str(error)) from error
    return record


def rows(document: dict, section: int = 0) -> list:
    """Every slot of one witness section as a complete row, capability facts included."""
    part = document["witnesses"][section]
    return witness_rows(part, section_fields(document, part))


__all__ = [
    "SCHEMA",
    "light",
    "load",
    "load_query",
    "region",
    "row_index",
    "row_key",
    "rows",
    "section_fields",
    "strokes",
    "support",
    "validate",
    "validate_evidence",
]
