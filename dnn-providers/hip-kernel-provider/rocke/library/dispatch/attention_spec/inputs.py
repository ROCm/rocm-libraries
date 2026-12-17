# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""One input step for Form A (:class:`AttentionSpec`) and Form B (:class:`RequestDoc`)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Union

from .request_input import RequestDoc, is_request_document, load_request
from .spec import (
    SPEC_LIST_SCHEMA,
    AttentionSpec,
    SpecError,
    _deep_merge,
    _json_value,
    _object,
    _read,
    _Under,
    load_spec,
)

__all__ = ["SpecOrRequest", "load_input", "load_inputs"]

SpecOrRequest = Union[AttentionSpec, RequestDoc]
_SPEC_LIST_KEYS = ("schema", "meta", "defaults", "specs")


def load_input(source: str | Path | Mapping[str, Any]) -> SpecOrRequest:
    """Load one Form A spec or Form B request document from a path, JSON string or dict."""
    obj = _read(source)
    if not isinstance(obj, Mapping):
        raise SpecError(
            "", f"the top level must be a JSON object, got {type(obj).__name__}"
        )
    if is_request_document(obj):
        return load_request(obj)
    return load_spec(obj)


def load_inputs(
    source: str | Path | Mapping[str, Any],
) -> list[tuple[str, SpecOrRequest]]:
    """``(name, item)`` for every Form A or Form B entry in ``source``.

    Accepts a single spec, a single Form B request document, or a
    ``rocke_attention_specs/v1`` list containing either or both forms.
    ``defaults`` in a spec list apply to Form A entries only; Form B entries
    ignore ``defaults``.
    """
    origin = str(source) if isinstance(source, (str, Path)) else "<dict>"
    if isinstance(source, str) and source.lstrip().startswith("{"):
        origin = "<string>"
    obj = _read(source)
    if not isinstance(obj, Mapping):
        raise SpecError(
            "",
            f"{origin}: the top level must be a JSON object, got {type(obj).__name__}",
        )
    if obj.get("schema") != SPEC_LIST_SCHEMA:
        item = load_request(obj) if is_request_document(obj) else load_spec(obj)
        return [(origin, item)]

    m = _object(obj, "", _SPEC_LIST_KEYS)
    meta = m.get("meta")
    if meta is not None:
        if not isinstance(meta, Mapping):
            raise SpecError("meta", f"must be an object, got {meta!r}")
        _json_value(meta, "meta")
    defaults = m.get("defaults")
    if defaults is None:
        defaults = {}
    if not isinstance(defaults, Mapping):
        raise SpecError("defaults", f"must be an object, got {defaults!r}")
    entries = m.get("specs")
    if not isinstance(entries, list) or not entries:
        raise SpecError("specs", "must be a non-empty list of specs")

    out: list[tuple[str, SpecOrRequest]] = []
    seen_ids: dict[str, int] = {}
    for index, entry in enumerate(entries):
        path = f"specs[{index}]"
        if not isinstance(entry, Mapping):
            raise SpecError(path, f"must be an object, got {entry!r}")
        with _Under(path):
            if is_request_document(entry):
                item: SpecOrRequest = load_request(entry)
            else:
                item = AttentionSpec.from_json(_deep_merge(defaults, entry))
        if item.id is not None:
            if item.id in seen_ids:
                raise SpecError(
                    f"{path}.id",
                    f"duplicates specs[{seen_ids[item.id]}].id ({item.id!r})",
                )
            seen_ids[item.id] = index
        name = f"{origin}:{item.id}" if item.id is not None else f"{origin}[{index}]"
        out.append((name, item))
    return out
