# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The dense attention C++ tests check the hand-restated launch grid, fast division and
cold-score policies against golden tables generated from rocKE (and, for the score, from
the gfx942 manifest's full enumeration). A table nobody regenerates goes stale silently:
the C++ keeps passing against it after rocKE or the manifest moves. Each generator here is
rendered in memory and compared with its checked-in .inc. The gfx942 score table, a snapshot
of the whole enumeration, is compared by row diff instead (``drift``): it fails only for
what the C++ property reads, or for added / retired kernels no ALLOWED_DRIFT entry names.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import registry_enumerator  # noqa: E402

_REPO = Path(__file__).resolve().parents[5]
_PROVIDER = _REPO / "dnn-providers" / "hip-kernel-provider"
_ROCKE = _PROVIDER / "rocke"
_PACKS = _PROVIDER / "src/tests/engines/kernel_ingestor_engine/packs"
_KNOBS = _PROVIDER / "src/integration_tests/kernel_ingestor_engine"

# (directory, generator, table): the persistent grid / fast-division goldens (shared with
# gfx950), the gfx942 cold-score policy goldens over the full enumeration, and the gfx942
# knob suite's per-kernel rows from the shipped selection.
_GOLDENS = (
    (
        _PACKS,
        "gen_attention_dense_persistent_goldens.py",
        "TestAttentionDensePersistentGoldens.inc",
    ),
    (
        _PACKS,
        "gen_gfx942_attention_dense_score_goldens.py",
        "TestGfx942AttentionDenseScoreGoldens.inc",
    ),
    (
        _KNOBS,
        "gen_gfx942_attention_dense_knob_classes.py",
        "IntegrationGpuGfx942AttentionDenseKnobClasses.inc",
    ),
)


def _load(generator: Path):
    # The persistent generator imports rocKE at module scope, so bind before exec.
    registry_enumerator.bind_provider(str(_PROVIDER))
    spec = importlib.util.spec_from_file_location(
        f"_golden_{generator.stem}", generator
    )
    module = importlib.util.module_from_spec(spec)
    # Registered first: a dataclass resolves its module through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "directory,generator,table", _GOLDENS, ids=[g for _, g, _ in _GOLDENS]
)
def test_the_checked_in_golden_table_is_what_its_generator_renders(
    directory, generator, table
):
    if not (_ROCKE / "library").is_dir():
        pytest.skip(f"rocKE library not in this checkout: {_ROCKE / 'library'}")
    module = _load(directory / generator)
    assert module.OUT == directory / table
    checked_in = (directory / table).read_text(encoding="utf-8")
    if hasattr(module, "drift"):
        problems = module.drift(checked_in)
        assert not problems, f"{table}: " + "\n".join(problems)
        return
    assert (
        module.render() == checked_in
    ), f"{table} is stale: rerun {generator} (see its docstring) and commit the table"


# --- the score table's row diff, on synthetic rows -----------------------------------


@pytest.fixture(scope="module")
def score_gen():
    if not (_ROCKE / "library").is_dir():
        pytest.skip(f"rocKE library not in this checkout: {_ROCKE / 'library'}")
    return _load(_PACKS / "gen_gfx942_attention_dense_score_goldens.py")


_POLICIES = [("BF16", 64, False, False, True)]


def _row(gen, cell, block_m, *, grid=False, persistent=False, right_bound=0):
    kmd = dict.fromkeys(gen.KMD_FIELDS, 0)
    kmd.update(
        dtype="BF16",
        head_size=128,
        block_m=block_m,
        block_n=64,
        persist_decode="auto",
        nonpersist_decode="qb_minor",
        pv_loop_order="d_major",
        right_bound=right_bound,
    )
    return (cell, *(kmd[name] for name in gen.KMD_FIELDS), grid, persistent)


def _table(gen, rows):
    return gen.render_table(_POLICIES, rows)


def _drift(gen, checked_in, now, allowed=()):
    return gen.drift(_table(gen, checked_in), _POLICIES, now, allowed)


def test_the_score_table_round_trips(score_gen):
    rows = [_row(score_gen, 0, 256, grid=True), _row(score_gen, 0, 64)]
    assert score_gen.parse_table(_table(score_gen, rows)) == (_POLICIES, rows)


def test_renumbered_cells_are_not_drift(score_gen):
    old = [_row(score_gen, 0, 256, grid=True), _row(score_gen, 1, 64, grid=True)]
    new = [_row(score_gen, 5, 256, grid=True), _row(score_gen, 7, 64, grid=True)]
    assert _drift(score_gen, old, new) == []


def test_an_added_kernel_needs_a_named_entry(score_gen):
    old = [_row(score_gen, 0, 256, grid=True)]
    new = old + [_row(score_gen, 1, 64, grid=True, right_bound=128)]
    (problem,) = _drift(score_gen, old, new)
    assert "1 kernel(s) added that no ALLOWED_DRIFT entry names" in problem
    band = score_gen.AllowedDrift(
        "band cells", "lookahead kernels", "added", lambda k: k["right_bound"] > 0
    )
    assert _drift(score_gen, old, new, [band]) == []
    # An entry covers only its own kind.
    retired = score_gen.AllowedDrift(
        "band cells", "lookahead kernels", "removed", lambda k: True
    )
    assert len(_drift(score_gen, old, new, [retired])) == 1


def test_a_retired_kernel_needs_a_named_entry(score_gen):
    old = [_row(score_gen, 0, 256, grid=True), _row(score_gen, 0, 64)]
    new = old[:1]
    (problem,) = _drift(score_gen, old, new)
    assert "1 kernel(s) removed" in problem


def test_a_moved_policy_arm_always_fails(score_gen):
    old = [_row(score_gen, 0, 256, grid=True), _row(score_gen, 0, 64)]
    new = [_row(score_gen, 0, 256), _row(score_gen, 0, 64, grid=True)]
    anything = [
        score_gen.AllowedDrift("all", "", kind, lambda k: True)
        for kind in ("added", "removed")
    ]
    problems = _drift(score_gen, old, new, anything)
    assert len(problems) == 2 and all("policy arm moved" in p for p in problems)


def test_a_split_cell_fails(score_gen):
    old = [_row(score_gen, 0, 256, grid=True), _row(score_gen, 0, 64)]
    new = [_row(score_gen, 0, 256, grid=True), _row(score_gen, 1, 64)]
    assert any("splits or merges" in p for p in _drift(score_gen, old, new))


def test_a_changed_policy_table_fails(score_gen):
    rows = [_row(score_gen, 0, 256, grid=True)]
    problems = score_gen.drift(
        _table(score_gen, rows), [("BF16", 64, False, True, True)], rows, ()
    )
    assert problems == ["POLICY_GOLDENS differs from rocKE's cfvst / exp2-fast policy"]
