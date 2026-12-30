# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Store-trim general/bespoke logic pairs built from vendored stock solutions.

Each parent is one stock solution in test_data, with default values left out; only the
named mechanism knobs differ from it, and general/bespoke differ only in AF0EM/AF1EM.
The synthetic subtile recipes are test-only clones of their stock parent.
Normal derivation applies; no forced acceptance is used.
"""
import copy
from pathlib import Path

import yaml

DATA = Path(__file__).resolve().parent / "test_data"
# parent: (vendored stock solution, MacroTile0, MacroTile1, DepthU, UseSubtileImpl)
PARENTS = {
    "classic_remap_off": ("store_trim_bbs_mt16x16.yaml", 16, 16, 128, False),
    "classic_remap_on": ("store_trim_bbs_mt16x16.yaml", 16, 16, 128, False),
    "subtile_remap_off": ("store_trim_bbs_mt16x16.yaml", 16, 16, 128, True),
    "subtile_remap_on": ("store_trim_bbs_mt16x16.yaml", 16, 16, 128, True),
    "classic_remainder": ("store_trim_sb_mt64x64.yaml", 64, 64, 64, False),
    "subtile_remainder": ("store_trim_subtile_mt128x448.yaml", 128, 448, 64, True),
}
STORE_KNOBS = {
    "classic_remap_off": {"StoreRemapVectorWidth": 0},
    "classic_remap_on": {"StoreRemapVectorWidth": 2},
    "subtile_remap_off": {"StoreRemapVectorWidth": 0, "1LDSBuffer": 0},
    "subtile_remap_on": {"StoreRemapVectorWidth": 2},
    "classic_remainder": {"NumElementsPerBatchStore": 3},
    "subtile_remainder": {"NumElementsPerBatchStore": 16}
}
SYNTHETIC_SUBTILE = ("subtile_remap_off", "subtile_remap_on")
# Exercise each dimension for classic/subtile stores, with and without remap.
STORE_BOUNDARY_CASES = [(parent, mode) for parent in
                        ("classic_remap_off", "classic_remap_on", "subtile_remap_off", "subtile_remap_on")
                        for mode in ("m", "n", "both")]
STORE_BOUNDARY_CASES += [("classic_remainder", "m"), ("classic_remainder", "both"),
                         ("subtile_remainder", "m")]


def make_request(out, parent, mode):
    name, mt0, mt1, du, subtile = PARENTS[parent]
    stock = yaml.safe_load((DATA / name).read_text())
    solution = copy.deepcopy(stock["Solutions"][0])
    assert (solution["MacroTile0"], solution["MacroTile1"], solution["DepthU"]) == (mt0, mt1, du)
    recipe_changes = dict(STORE_KNOBS.get(parent, {}))
    if parent in SYNTHETIC_SUBTILE:
        recipe_changes["UseSubtileImpl"] = True
    else:
        assert bool(solution.get("UseSubtileImpl", stock.get("DefaultSolution", {}).get("UseSubtileImpl", False))) == subtile
    solution.update(recipe_changes)
    m = 3 * mt0 if mode in ("m", "both") else 2 * mt0 + 3
    n = 3 * mt1 if mode in ("n", "both") else 2 * mt1 + 3
    base = {key: copy.deepcopy(stock[key]) for key in ("MinimumRequiredVersion", "ScheduleName",
            "ArchitectureName", "CUCount", "DeviceNames", "ProblemType", "DefaultSolution") if key in stock}
    base.update(Solutions=[solution], IndexOrder=[2, 3, 0, 1], LibraryType="Equality",
                ExactLogic=[[[m, n, 2, 257], [0, 0.0]]])
    pid = "store_trim_" + parent + "_" + mode
    for variant in ("general", "bespoke"):
        target = out / variant
        target.mkdir(parents=True)
        data = copy.deepcopy(base)
        if variant == "bespoke":
            if mode in ("m", "both"):
                data["Solutions"][0]["AssertFree0ElementMultiple"] = mt0
            if mode in ("n", "both"):
                data["Solutions"][0]["AssertFree1ElementMultiple"] = mt1
        (target / (pid + "_" + variant + ".yaml")).write_text(yaml.safe_dump(data, sort_keys=False))
    return out
