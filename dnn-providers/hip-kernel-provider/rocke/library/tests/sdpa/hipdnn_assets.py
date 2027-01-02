# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Locate the hipDNN sources the SDPA contract tests cross-check against.

The SDPA graph template, the backward node's JSON helper and the golden
bundles live in the hipDNN part of the
monorepo, outside rocke. An installed test tree carries a copy under ``hipdnn/``
beside this module (the rocKE umbrella ``CMakeLists.txt`` installs it for an
embedded build); a source checkout reads the monorepo. The tests that
read them skip when neither exists, unless ``--rocke-require-hipdnn-assets`` is
given (the installed CTest entry passes it whenever it installed the copy).
"""

from __future__ import annotations

import json
from pathlib import Path

from rocke.assets import library_root

_SDPA_GRAPH_TEMPLATE = (
    "projects/hipdnn/tools/IngestorGenerator/configs/templates/"
    "attention_sdpa_fwd.graph.json"
)
_GOLDEN_BUNDLES = "dnn-providers/integration-tests/integration-test-bundles"
# The installed copy keeps each file's name under these two roots.
_INSTALLED = Path(__file__).resolve().parent / "hipdnn"
_INSTALLED_TEMPLATE = _INSTALLED / Path(_SDPA_GRAPH_TEMPLATE).name
_INSTALLED_BUNDLES = _INSTALLED / Path(_GOLDEN_BUNDLES).name
SKIP_REASON = (
    "hipDNN sources are not next to this rocke tree and no installed copy exists "
    "(not a monorepo checkout)"
)


def installed_copy_present() -> bool:
    """Whether this is an installed tree carrying the hipDNN copy (``hipdnn/``)."""
    return _INSTALLED.is_dir()


def repo_root() -> Path | None:
    """The monorepo root holding ``projects/hipdnn``, or ``None`` outside a checkout."""
    for parent in library_root().resolve().parents:
        if (parent / "projects" / "hipdnn").is_dir():
            return parent
    return None


def sdpa_graph_template() -> Path | None:
    if _INSTALLED_TEMPLATE.is_file():
        return _INSTALLED_TEMPLATE
    root = repo_root()
    path = None if root is None else root / _SDPA_GRAPH_TEMPLATE
    return path if path is not None and path.is_file() else None


def golden_bundle_root() -> Path | None:
    if _INSTALLED_BUNDLES.is_dir():
        return _INSTALLED_BUNDLES
    root = repo_root()
    path = None if root is None else root / _GOLDEN_BUNDLES
    return path if path is not None and path.is_dir() else None


def sdpa_fwd_golden_graphs() -> list[Path]:
    """The checked-in SdpaFwd graphs (not their meta, support, sweep or template files).

    A sweep root (e.g. ``Default/`` or ``BshdStats/``) carries ``graph.template.json``
    beside its ``support.json`` and ``sweep.json``: a Jinja-style template with
    ``${case...}`` placeholders, not a graph a golden-bundle test can translate.
    Templates are skipped by name, so a sweep in any bundle directory is excluded
    regardless of its folder name.
    """
    bundles = golden_bundle_root()
    if bundles is None:
        return []
    return sorted(
        p
        for p in bundles.glob("*/SdpaFwd*/**/*.json")
        if not p.name.endswith(
            ("meta.json", "support.json", "sweep.json", "template.json")
        )
    )


_SDPA_BWD_JSON_HELPER = (
    "projects/hipdnn/flatbuffers_sdk/include/hipdnn_flatbuffers_sdk/utilities/json/"
    "SdpaBackwardAttributes.hpp"
)


def sdpa_bwd_json_helper() -> Path | None:
    """hipDNN's ``SdpaBackwardAttributes`` JSON helper, the authority on the
    backward node's keys."""
    installed = _INSTALLED / Path(_SDPA_BWD_JSON_HELPER).name
    if installed.is_file():
        return installed
    root = repo_root()
    path = None if root is None else root / _SDPA_BWD_JSON_HELPER
    return path if path is not None and path.is_file() else None


def sdpa_bwd_graph_templates() -> list[Path]:
    """The SdpaBackward sweep templates (``graph.template.json``)."""
    bundles = golden_bundle_root()
    if bundles is None:
        return []
    return sorted(bundles.glob("*/SdpaBackward*/**/graph.template.json"))


def sdpa_bwd_golden_graphs() -> list[Path]:
    """The checked-in graphs with an ``SdpaBackwardAttributes`` node.

    The SdpaBackward bundles also carry each case's forward graph
    (``*_fwd_pair/``), which has no backward node; those are left out by content,
    not by folder name, as are the meta, support, sweep and template files.
    """
    bundles = golden_bundle_root()
    if bundles is None:
        return []
    out = []
    for p in sorted(bundles.glob("*/SdpaBackward*/**/*.json")):
        if p.name.endswith(
            ("meta.json", "support.json", "sweep.json", "template.json")
        ):
            continue
        nodes = json.loads(p.read_text()).get("nodes", ())
        if any(n.get("type") == "SdpaBackwardAttributes" for n in nodes):
            out.append(p)
    return out
