# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Global solution indices of a library holding BespokeNarrowing solutions.

hipBLASLt pins solutions by global index (getAlgosFromIndex, --solution_index,
tuning files). Adding bespoke solutions to a stock library must not move any
stock index: TensileCreateLibrary numbers every stock solution as a stock-only
run would, then the bespoke ones. A bespoke solution can share a lazy file with
stock solutions, so that file can serve two index ranges, and the lazy Mapping
must route both to it.

The logic set has three stock files in three lazy libraries and two bespoke
files: one in the lazy library of a stock file (its srcName sorts before the
stock one) and one in a new lazy library that sorts between stock ones.
"""
import copy
import shutil
from pathlib import Path

import pytest
import yaml

from toolchain_test_helpers import cxx_compiler

pytestmark = pytest.mark.unit

RECIPES = (Path(__file__).parent
           / "characterization/_codegen/data/test_data/_logic/conversion_beta")


@pytest.fixture
def restore_type_mismatch_collector():
    """generateLogicDataAndSolutions replaces Solution.py's module-level type
    mismatch collector with its own aggregate. Put the caller's back."""
    from tensilelite.SolutionStructs.Solution import (
        getTypeMismatchCollector,
        mergeTypeMismatchCollector,
        resetTypeMismatchCollector,
    )

    saved = copy.deepcopy(getTypeMismatchCollector())
    yield
    resetTypeMismatchCollector()
    mergeTypeMismatchCollector(saved)


def _bespoke(source, destination, **problemType):
    logic = yaml.safe_load(source.read_text())
    logic["ProblemType"].update(problemType)
    for solution in logic["Solutions"]:
        solution["BespokeNarrowing"] = True
    destination.write_text(yaml.safe_dump(logic, sort_keys=False))


@pytest.fixture
def logic_root(tmp_path):
    root = tmp_path / "logic"
    (root / "stock").mkdir(parents=True)
    (root / "bespoke").mkdir()
    for recipe in RECIPES.glob("*.yaml"):
        shutil.copy(recipe, root / "stock" / recipe.name)
    # Same lazy library as stock/gfx950_TN_pgr2.yaml.
    _bespoke(RECIPES / "gfx950_TN_pgr2.yaml", root / "bespoke" / "shared.yaml")
    # A new lazy library (no _SAV), sorting between the stock ones.
    _bespoke(RECIPES / "gfx950_NN_pgr0.yaml", root / "bespoke" / "no_sav.yaml",
             UseScaleAlphaVec=0)
    return root


def _build(files, lazy):
    """Run the TensileCreateLibrary numbering on files. Returns
    {(logic file name, in-file index): (global index, lazy file or None, bespoke)}
    and the lazy Mapping."""
    import tensilelite.create_library.run as Run
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Common.Capabilities import makeIsaInfoMap
    from tensilelite.Toolchain.Component import Assembler

    clang = cxx_compiler()
    isa = gfxToIsa("gfx950")
    isaInfoMap = makeIsaInfoMap([isa], clang)
    isaInfoMap[isa].asmCaps["SupportedISA"] = True
    args = {"Architecture": "gfx950", "LazyLibraryLoading": lazy,
            "CodeObjectVersion": "4", "GenSolTable": False}
    _, masterLibraries, mapping = Run.generateLogicDataAndSolutions(
        [str(f) for f in files], args, Assembler(Path(clang), "4"), isaInfoMap)

    master = masterLibraries["gfx950"]
    owners = [(None, master.solutions)] + [
        (name, lib.solutions) for name, lib in master.lazyLibraries.items()]
    found = {}
    for name, solutions in owners:
        for sol in solutions.values():
            key = (Path(sol.srcName).relative_to(files[0].parents[1]).as_posix(),
                   sol.libraryLogicIndex)
            found[key] = (sol.index, name, sol.bespokeNarrowing)
    return found, mapping


@pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "no-lazy"])
def test_stock_indices_equal_stock_only_run_and_bespoke_follow(
        logic_root, lazy, restore_type_mismatch_collector):
    stockOnly, _ = _build(sorted((logic_root / "stock").glob("*.yaml")), lazy)
    merged, _ = _build(sorted(logic_root.glob("**/*.yaml")), lazy)

    assert len(stockOnly) == 3 and len(merged) == 5
    assert not any(bespoke for _, _, bespoke in stockOnly.values())
    stockIndices = {key: entry[0] for key, entry in merged.items() if not entry[2]}
    assert stockIndices == {key: entry[0] for key, entry in stockOnly.items()}

    # Bespoke follow the last stock index, in today's relative order
    # (lazy library name, then logic file).
    bespoke = sorted((entry[0], entry[1] or "", key[0])
                     for key, entry in merged.items() if entry[2])
    assert [index for index, _, _ in bespoke] == [3, 4]
    assert [(name, src) for _, name, src in bespoke] == sorted(
        (name, src) for _, name, src in bespoke)


def test_lazy_mapping_routes_every_index_to_its_file(logic_root, restore_type_mismatch_collector):
    merged, mapping = _build(sorted(logic_root.glob("**/*.yaml")), lazy=True)

    shared = {name for index, name, bespoke in merged.values() if bespoke} & {
        name for index, name, bespoke in merged.values() if not bespoke}
    assert len(shared) == 1, "fixture no longer puts a bespoke solution in a stock lazy file"

    # The C++ loader takes the last Mapping key at or below the index.
    for key, (index, name, _) in merged.items():
        start = max(k for k in mapping if k <= index)
        assert mapping[start] == name, f"{key} index {index} routes to {mapping[start]}"
