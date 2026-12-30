# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Variant library build (geko.optim.retime.build)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import geko.library as library
from geko.optim.retime import build
from geko.optim.retime.build import (
    RetimeBuildError,
    aux_library,
    build_variant_library,
    parse_tcl_rejection,
)
from geko.optim.retime.seeds import seed_groups
from geko.optim.retime.variants import Variant, make_variants
from tests.optim_retime.helpers import SEED_GROUP, load_fixture, seed_library

TCL_OUTPUT = (
    "Generating kernels\n"
    "reject: Cannot use auto WGMXCC with SKXCC.\n"
    '    \x1b[31mreject\x1b[0m\x1b[1;31m(state, printRejectionReason, "Cannot use auto WGMXCC with SKXCC.")\x1b[0m\n'
    "\x1b[1;35mException\x1b[0m: \x1b[35m!! Warning: Any rejection of a LibraryLogic is not expected, please check."
    "         SolutionIndex: 2 (or SolutionName/ProblemType: Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_UserArgs)\x1b[0m\n"
)


def test_parse_tcl_rejection() -> None:
    assert parse_tcl_rejection(TCL_OUTPUT) == (2, "Cannot use auto WGMXCC with SKXCC.")


def test_parse_tcl_rejection_without_an_index() -> None:
    assert parse_tcl_rejection("boom\n") == (None, "unknown")
    assert parse_tcl_rejection("reject: nope\n") == (None, "nope")


def _groups(lib: library.Library) -> dict[int, list[Variant]]:
    return {0: make_variants(lib.solutions[0], lib.default_solution)}


def _written_indices(work_dir: Path) -> list[int]:
    (path,) = (work_dir / "logic").glob("*.yaml")
    return [s["SolutionIndex"] for s in yaml.safe_load(path.read_text())["Solutions"]]


def test_build_variant_library_drops_a_rejected_variant_and_retries(
    fake_policy, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lib = load_fixture()
    groups = _groups(lib)
    variants = groups[0]
    calls = []

    def _tcl(cmd):
        calls.append(len(_written_indices(tmp_path)))
        if len(calls) == 1:
            victim = next(v for v in variants if (v.strategy, v.xcc) == ("StreamK", 2))
            return 1, f"reject: no good\nSolutionIndex: {victim.index} (or x)\n"
        return 0, "ok\n"

    monkeypatch.setattr(build, "run_captured_command", _tcl)
    out = build_variant_library("/hip", lambda: aux_library(lib, groups), variants, tmp_path)

    assert out == tmp_path / "lib"
    assert calls == [10, 9]
    assert _written_indices(tmp_path) == list(range(9))
    rejected = next(v for v in variants if (v.strategy, v.xcc) == ("StreamK", 2))
    assert rejected.state is None and rejected.reason == "rejected by TensileLite: no good"
    assert (tmp_path / "tcl.log").read_text() == "ok\n"


def test_build_variant_library_raises_on_an_unparsable_failure(
    fake_policy, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lib = load_fixture()
    groups = _groups(lib)
    monkeypatch.setattr(build, "run_captured_command", lambda cmd: (1, "segfault\n"))
    with pytest.raises(RetimeBuildError, match="segfault"):
        build_variant_library("/hip", lambda: aux_library(lib, groups), groups[0], tmp_path)


def test_build_variant_library_raises_when_the_baseline_is_rejected(
    fake_policy, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lib = load_fixture()
    groups = _groups(lib)
    baseline = next(v for v in groups[0] if v.baseline)

    def _tcl(cmd):
        return 1, f"reject: bad\nSolutionIndex: {baseline.index}\n"

    monkeypatch.setattr(build, "run_captured_command", _tcl)
    with pytest.raises(RetimeBuildError):
        build_variant_library("/hip", lambda: aux_library(lib, groups), groups[0], tmp_path)


def test_aux_library_puts_the_baseline_first_and_trims_the_dims(fake_policy) -> None:
    lib = load_fixture()
    groups = _groups(lib)
    aux = aux_library(lib, groups)
    assert [s["SolutionIndex"] for s in aux.solutions] == list(range(10))
    assert aux.solutions[0] == groups[0][6].state | {"SolutionIndex": 0}
    assert groups[0][6].index == 0
    assert aux.sizes == [[[1152, 64, 1, 5120], [0, 91651.2]]]
    assert len(lib.solutions) == 1 and len(lib.sizes[0][0]) == 8


def _plain_launch_lib() -> library.Library:
    lib = load_fixture()
    lib.solutions[0].update(DirectStoreEpilogue=True, PlainLaunch=True)
    return lib


def test_the_aux_library_holds_the_kept_variants_of_the_seed_groups(fake_policy) -> None:
    lib = _plain_launch_lib()
    groups = _groups(lib)
    seeds, _ = seed_groups(lib, [0], [seed_library()])
    aux = aux_library(lib, groups, seeds)

    ga_kept = [v for v in groups[0] if v.state is not None]
    seed_kept = [v for v in seeds[SEED_GROUP] if v.state is not None]
    # Five DataParallel variants and two siblings in each group.
    assert len(ga_kept) == len(seed_kept) == 7
    assert [s["SolutionIndex"] for s in aux.solutions] == list(range(14))
    assert [v.index for v in ga_kept if v.baseline] == [0]
    assert sorted(v.index for v in ga_kept) == list(range(7))
    assert sorted(v.index for v in seed_kept) == list(range(7, 14))
    assert aux.sizes == [[[1152, 64, 1, 5120], [0, 91651.2]]]
    for variant in ga_kept + seed_kept:
        assert aux.solutions[variant.index] == variant.state | {"SolutionIndex": variant.index}


def test_build_variant_library_drops_a_rejected_sibling_and_a_rejected_seed(
    fake_policy, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lib = _plain_launch_lib()
    groups = _groups(lib)
    seeds, _ = seed_groups(lib, [0], [seed_library()])
    variants = groups[0] + seeds[SEED_GROUP]
    plain_sibling = next(v for v in groups[0] if v.plain_launch_sibling)
    seed = next(
        v for v in seeds[SEED_GROUP] if v.state is not None and not v.is_sibling and v.xcc == 4
    )
    victims = [plain_sibling, seed]
    calls = []

    def _tcl(cmd):
        calls.append(len(_written_indices(tmp_path)))
        if len(calls) > len(victims):
            return 0, "ok\n"
        return 1, f"reject: no good\nSolutionIndex: {victims[len(calls) - 1].index} (or x)\n"

    monkeypatch.setattr(build, "run_captured_command", _tcl)
    build_variant_library("/hip", lambda: aux_library(lib, groups, seeds), variants, tmp_path)
    assert calls == [14, 13, 12]
    assert (
        plain_sibling.state is None and plain_sibling.reason == "rejected by TensileLite: no good"
    )
    assert seed.state is None and seed.index == -1
    assert next(v for v in groups[0] if v.baseline).state is not None
