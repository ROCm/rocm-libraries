# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``MeshRegions`` on MeshBased logic, from the YAML key to the serialized library."""

import copy
from typing import Any

import pytest

from tensilelite import LibraryIO, Properties
from tensilelite import SolutionLibrary as SL
from tensilelite.Common import state

pytestmark = pytest.mark.unit


def _meshData(**extra: Any) -> dict[str, Any]:
    data = {
        "LibraryType": "MeshBased",
        "IndexOrder": [2, 3, 0, 1],
        "ExactLogic": [[[128, 128, 1, 128], [0, 0.0]], [[256, 256, 1, 256], [1, 0.0]]],
        "Solutions": [{"SolutionIndex": 0}, {"SolutionIndex": 1}],
    }
    data.update(extra)
    return data


def test_prepare_flattens_regions() -> None:
    data = _meshData(
        MeshRegions=[
            {"M": [1, 4096], "N": [1, 4096], "K": [1, 8192], "Batch": [1, 1]},
            {"M": [8192, -1], "N": [1, 256]},
        ],
    )
    LibraryIO.prepareLibraryLogicDict(data)
    # Key order M, N, Batch, K; an omitted dimension is unbounded on both sides.
    assert data["Library"]["meshRegions"] == [
        [1, 4096, 1, 4096, 1, 1, 1, 8192],
        [8192, -1, 1, 256, -1, -1, -1, -1],
    ]


def test_prepare_accepts_bounds_up_to_int64_max() -> None:
    int64Max = 2**63 - 1
    data = _meshData(MeshRegions=[{"M": [int64Max, int64Max], "K": [1, int64Max]}])
    LibraryIO.prepareLibraryLogicDict(data)
    assert data["Library"]["meshRegions"] == [[int64Max, int64Max, -1, -1, -1, -1, 1, int64Max]]


def test_prepare_without_regions_adds_nothing() -> None:
    data = _meshData()
    LibraryIO.prepareLibraryLogicDict(data)
    assert "meshRegions" not in data["Library"]


@pytest.mark.parametrize(
    "regions, match",
    [
        ([], "non-empty list"),
        ({"M": [1, 2]}, "non-empty list"),
        ([{}], r"MeshRegions\[0\] must be a non-empty mapping"),
        ([{"m": [1, 2]}], "unknown dimension"),
        ([{"M": [1, 2, 3]}], r"MeshRegions\[0\]\.M must be \[min, max\]"),
        ([{"M": [1.5, 2]}], r"MeshRegions\[0\]\.M must be \[min, max\]"),
        ([{"M": [True, 2]}], r"MeshRegions\[0\]\.M must be \[min, max\]"),
        ([{"K": [-2, 2]}], "-1 for unbounded"),
        ([{"M": [1, 2]}, {"N": [9, 3]}], r"MeshRegions\[1\]\.N min exceeds max"),
        ([{"K": [1, 2**63]}], r"MeshRegions\[0\]\.K bounds must be at most 9223372036854775807"),
        ([{"M": [2**63, -1]}], r"MeshRegions\[0\]\.M bounds must be at most 9223372036854775807"),
    ],
)
def test_prepare_rejects_malformed_regions(regions: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        LibraryIO.prepareLibraryLogicDict(_meshData(MeshRegions=regions))


@pytest.mark.parametrize("libraryType", ["GridBased", "Equality", "FreeSize"])
def test_prepare_rejects_regions_outside_meshbased(libraryType: str) -> None:
    data = _meshData(LibraryType=libraryType, MeshRegions=[{"M": [1, 2]}])
    with pytest.raises(ValueError, match="only applies to LibraryType MeshBased"):
        LibraryIO.prepareLibraryLogicDict(data)


class _Sol:
    def __init__(self, index: int) -> None:
        self.index = index


class _SolClass:
    @classmethod
    def FromSolutionStruct(cls, s, *a, **k):
        return _Sol(s)


class _ProblemType:
    operationIdentifier = "OP_ID"
    fusedA2A = "Disabled"

    def predicates(self, includeBatch=False, includeType=False):
        return []


def _buildState(monkeypatch: pytest.MonkeyPatch, data: dict[str, Any]) -> Any:
    """Run a prepared logic dict through MasterSolutionLibrary and return the library's state."""
    monkeypatch.setattr(
        SL.Contractions.ProblemType, "FromOriginalState", staticmethod(lambda d: _ProblemType())
    )
    data = copy.deepcopy(data)
    LibraryIO.prepareLibraryLogicDict(data)
    data.update({"ProblemType": {}, "ArchitectureName": "fallback", "CUCount": 0})
    rv, _ = SL.MasterSolutionLibrary.FromOriginalState(
        data, [0, 1], False, False, False, None, {}, False, solutionClass=_SolClass
    )
    return state(rv.library)


def _meshRow(node: Any) -> Any:
    """Return the ``{"predicate": MeshBasedMatching, "library": ...}`` row in a library state."""
    if isinstance(node, dict):
        pred = node.get("predicate")
        if isinstance(pred, dict) and pred.get("type") == "MeshBasedMatching":
            return node
        children = node.values()
    elif isinstance(node, list):
        children = node
    else:
        return None
    for child in children:
        found = _meshRow(child)
        if found is not None:
            return found
    return None


def test_serialized_predicate_carries_regions(monkeypatch: pytest.MonkeyPatch) -> None:
    row = _meshRow(_buildState(monkeypatch, _meshData(
        MeshRegions=[{"M": [1, 4096], "K": [64, -1]}, {"Batch": [1, 1]}])))
    assert row["predicate"]["value"] == [
        [1, 4096, -1, -1, -1, -1, 64, -1],
        [-1, -1, -1, -1, 1, 1, -1, -1],
    ]
    assert row["library"]["distance"] == "MeshBased"


def test_serialized_library_unchanged_without_regions(monkeypatch: pytest.MonkeyPatch) -> None:
    row = _meshRow(_buildState(monkeypatch, _meshData()))
    assert row["predicate"] == {"type": "MeshBasedMatching"}


def test_mesh_rows_merge_only_with_the_same_regions() -> None:
    def meshPredicateLibrary(regions):
        lib = SL.PredicateLibrary(tag="Problem")
        lib.rows.append({
            "predicate": Properties.Predicate(tag="MeshBasedMatching", value=regions),
            "library": SL.FreeSizeLibrary([]),
        })
        return lib

    small = ((1, 64, -1, -1, -1, -1, -1, -1),)
    merged = meshPredicateLibrary(small)
    merged.merge(meshPredicateLibrary(tuple(tuple(r) for r in small)))
    assert len(merged.rows) == 1

    merged.merge(meshPredicateLibrary(((65, 128, -1, -1, -1, -1, -1, -1),)))
    merged.merge(meshPredicateLibrary(None))
    assert len(merged.rows) == 3
