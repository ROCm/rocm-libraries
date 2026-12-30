# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Read ``kintsugi.space/1`` documents without the generator, and attach evidence to them.

``imports`` turns saved reports, structure plans and receipts into evidence; ``origami``
forecasts comparisons; ``collect`` attaches both. They load on first use.
"""

from .reader import (
    light,
    load,
    load_query,
    region,
    row_index,
    row_key,
    rows,
    section_fields,
    strokes,
    support,
    validate,
)

__all__ = [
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
]
