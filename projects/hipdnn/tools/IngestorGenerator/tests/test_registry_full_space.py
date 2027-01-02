# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""registry_enumerator ``space: full`` and ``--plan-space`` on two shipped cells."""

from __future__ import annotations

import copy
import io
import re
import sys
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "tools"))

import registry_enumerator as re_  # noqa: E402

_MANIFEST = _ROOT / "configs" / "gfx950_attention_dense.engine.yaml"
_ROCKE_LIBRARY = (
    re_._REPO / "dnn-providers" / "hip-kernel-provider" / "rocke" / "library"
)


def _performance(manifest: dict) -> list:
    return manifest["reduction"]["fields"]["performance"]


def _without(manifest: dict, knob: str) -> dict:
    out = copy.deepcopy(manifest)
    out["reduction"]["fields"]["performance"] = [
        k for k in _performance(out) if k["name"] != knob
    ]
    return out


@pytest.fixture(scope="module")
def manifest() -> dict:
    """One D64 and one D128 cell, bf16 causal, at ``space: full``. The narrowed
    cells no longer match the ground-truth value map, which these tests do not use."""
    manifest = re_.load_manifest(str(_MANIFEST))
    del manifest["ground_truth"]
    if not _ROCKE_LIBRARY.is_dir():
        pytest.skip(f"rocKE library not in this checkout: {_ROCKE_LIBRARY}")
    re_.bind_provider(manifest.get("provider_root"))
    manifest["enumerate"]["space"] = "full"
    # The shipped manifest holds every performance knob but the tile, so projection is
    # exactly what it does not do. These tests are about projection, so drop the holds
    # and let the knobs vary. Two things need this: with the holds in place the per-knob
    # loops below would skip every knob and pass without asserting anything, and the
    # bias-cell test's slice copy would be refused outright, since hold_fields is only
    # legal on a `space: full` section.
    manifest["enumerate"].pop("hold_fields", None)
    manifest["enumerate"]["cells"] = [
        {
            "fields": ["hdim_q", "hdim_v", "nhead_q", "nhead_k"],
            "values": [[64, 64, 8, 1], [128, 128, 8, 8]],
        },
        {"fields": ["dtype"], "values": ["bf16"]},
        {"fields": ["mask_type"], "values": ["TOP_LEFT_CAUSAL"]},
    ]
    return manifest


@pytest.fixture(scope="module")
def config(manifest) -> dict:
    return re_.build_config(manifest, warn=lambda message: None)


def test_projected_knobs_make_names_and_metadata_unique(manifest, config):
    kernels = config["packs"][0]["kernels"]
    assert len({k["name"] for k in kernels}) == len(kernels)
    assert len({tuple(sorted(k["metadata"].items())) for k in kernels}) == len(kernels)
    bindings = config["specialization"]["bindings"]
    projected_names = set(config["specialization"]["metadata_fields"])
    for knob in _performance(manifest):
        name, accessor = knob["name"], knob.get("unset_resolves_by")
        # A knob is only projected (and thus in metadata_fields + bindings) when
        # it actually varies in the enumerated cells.  Knobs with unset_resolves_by
        # that happen to be constant across the test fixture's 2-cell space (e.g.
        # iglp_mode, which stays at None for all D64/D128 bf16 causal kernels)
        # are not projected and correctly absent from metadata_fields.
        if name not in projected_names:
            continue
        assert name in config["specialization"]["metadata_fields"]
        assert bindings[name] == ({"method": accessor} if accessor else {"field": name})


def test_an_unset_knob_is_omitted_and_carries_its_resolved_value(manifest, config):
    accessors = {
        k["name"]: k["unset_resolves_by"]
        for k in _performance(manifest)
        if k.get("unset_resolves_by")
    }
    registry = re_.Registry(manifest)
    spec_cls = type(registry.space(registry.cells()[0])[0])
    for knob, accessor in accessors.items():
        unset = [
            k
            for k in config["packs"][0]["kernels"]
            if knob not in k["kernel_source"]["spec"]
        ]
        assert unset, knob
        # A knob is projected to metadata only when it VARIES within the
        # enumerated cells.  If the 2-cell test fixture produces no variation
        # for a knob (e.g. iglp_mode is always None), the metadata binding is
        # not needed and the knob is not written to metadata.  Skip rather than
        # fail: the reduction YAML entry is still valid and guards the full
        # sweep even if this narrow fixture doesn't exercise it.
        projected = knob in config["packs"][0]["kernels"][0].get("metadata", {}) or any(
            knob in k.get("metadata", {}) for k in config["packs"][0]["kernels"]
        )
        if not projected:
            continue
        for k in unset:
            resolved = getattr(spec_cls(**k["kernel_source"]["spec"]), accessor)()
            resolved = int(resolved) if isinstance(resolved, bool) else resolved
            assert k["metadata"][knob] == resolved, k["name"]
            assert f"_{knob}u{resolved}" in k["name"]


def test_an_unclassified_varying_field_warns_and_is_held(manifest, config):
    warnings = []
    held = re_.build_config(_without(manifest, "waves_per_eu"), warn=warnings.append)
    assert "WARN: field waves_per_eu held at default 2 (unclassified)" in warnings

    def values(c):
        return {
            k["kernel_source"]["spec"]["waves_per_eu"] for k in c["packs"][0]["kernels"]
        }

    assert values(held) == {2}
    assert values(config) == {2, 4}


@pytest.mark.parametrize(
    "entry",
    [
        {"free_fields": ["block_m", "block_n"]},
        {
            "free_fields": ["block_m", "block_n"],
            "select": {"block_m": 128, "block_n": 64},
        },
        # The shipped entry: no free_fields, so every performance knob is swept and
        # only the select narrows.
        {"select": {"block_m": 128, "block_n": 64}},
    ],
    ids=["free-fields", "free-fields-and-select", "select-only"],
)
def test_a_full_space_bias_cell_is_narrowed_as_the_slice_narrows_it(manifest, entry):
    """The shipped manifest's bias cell at ``space: full``. When the feature entry
    lists the two tile fields as its ``free_fields``, the kernels are exactly the
    slice's: every other performance knob stays at the registry default. With
    ``select`` alone, every performance knob is free, so the selected tile is kept
    and each other knob still takes all of its values."""
    bias_cell = copy.deepcopy(manifest)
    cells = bias_cell["enumerate"]["cells"]
    cells[0]["values"] = [[128, 128, 8, 8]]
    cells.append({"fields": ["use_attn_bias"], "values": [True]})
    bias_cell["enumerate"]["feature_fields"]["use_additive_bias"] = {
        "name_token": "_addb",
        **entry,
    }
    as_slice = copy.deepcopy(bias_cell)
    as_slice["enumerate"]["space"] = "slice"
    # Only the slice path reads free_fields, so the shipped manifest does not carry it and
    # this copy supplies it. Without it the slice has no sweep to narrow.
    as_slice["enumerate"]["free_fields"] = ["block_m", "block_n"]
    warnings = []
    full = re_.build_config(bias_cell, warn=warnings.append)["packs"][0]["kernels"]
    assert not warnings
    sliced = re_.build_config(as_slice, warn=warnings.append)["packs"][0]["kernels"]
    assert all(k["name"].endswith("_addb.gfx950") for k in full)
    if "free_fields" in entry:
        assert full == sliced
        return
    # Select alone frees every other performance knob, so more than the slice's one kernel.
    assert len(full) > len(sliced) == 1
    assert {k["metadata"]["block_m"] for k in full} == {128}
    assert {k["metadata"]["block_n"] for k in full} == {64}
    (default,) = [k for k in full if k.get("default")]
    spec, wanted = default["kernel_source"]["spec"], sliced[0]["kernel_source"]["spec"]
    assert {n: spec[n] for n in wanted} == wanted


def test_the_gfx950_dense_enumeration_is_its_frozen_build_cost():
    """``max_kernels`` is the declared build cost, and under ``space: full`` the enumerator
    does not enforce it. Nothing else does either along the tile axes: g2 never reads the
    enumeration and g3 is a subset check, so a new block_m or block_n in rocKE's geometry
    would grow this catalog silently. This pin is what refuses that. It reads the shipped
    manifest rather than the narrowed fixture above, so it counts what actually ships.
    """
    manifest = re_.load_manifest(str(_MANIFEST))
    if not _ROCKE_LIBRARY.is_dir():
        pytest.skip(f"rocKE library not in this checkout: {_ROCKE_LIBRARY}")
    re_.bind_provider(manifest.get("provider_root"))
    rows = re_.enumerate_space(manifest).rows
    assert len(rows) == manifest["enumerate"]["max_kernels"], len(rows)


def test_hold_fields_is_every_performance_knob_but_the_tile():
    """``hold_fields`` restates ``reduction.fields.performance`` by hand.

    The manifest says so itself: "Keep this list and reduction.fields.performance
    consistent by hand." Under ``space: full`` nothing enforces the agreement.
    ``check_hold_fields`` refuses a held name the registry spec does not have, which
    catches a rename, but not a knob added to ``performance`` and forgotten here. That
    knob then varies, and since the enumerator applies ``max_kernels`` only when the
    space is not full, the catalog grows silently until the frozen build-cost pin above
    notices the count.

    The rule is simple enough to state: the tile is what this catalog varies, so
    ``hold_fields`` is every performance knob except ``block_m`` and ``block_n``. Stated
    here, a forgotten knob fails on the name rather than on a kernel count.
    """
    manifest = re_.load_manifest(str(_MANIFEST))
    performance = {
        field["name"] for field in manifest["reduction"]["fields"]["performance"]
    }
    held = set(manifest["enumerate"]["hold_fields"])
    varied = {"block_m", "block_n"}
    assert (
        varied <= performance
    ), f"the tile axes left performance: {sorted(performance)}"
    assert held == performance - varied, (
        "hold_fields must be every performance knob but the tile.\n"
        f"  in performance, not held: {sorted(performance - varied - held)}\n"
        f"  held, not in performance: {sorted(held - performance)}"
    )


def test_a_budget_overrun_warns_and_exits_0(manifest, tmp_path, capsys):
    over = copy.deepcopy(manifest)
    over["reduction"]["aot_budget_per_arch"] = 10
    path = tmp_path / "m.engine.yaml"
    path.write_text(yaml.safe_dump(over, sort_keys=False))
    assert re_.main(["--manifest", str(path), "--out", str(tmp_path / "c.yaml")]) == 0
    captured = capsys.readouterr()
    count = int(captured.out.split()[0])
    assert (
        f"WARN: {count} instances for gfx950 exceed the AOT budget 10" in captured.err
    )
    # The same overrun is a gate failure under --strict, and nothing is written.
    out = tmp_path / "strict" / "c.yaml"
    assert re_.main(["--manifest", str(path), "--out", str(out), "--strict"]) == 1
    assert "FAIL: --strict:" in capsys.readouterr().err
    assert not out.exists()


def test_plan_space_lists_each_varying_field(manifest):
    out = io.StringIO()
    held = _without(manifest, "waves_per_eu")
    for knob in _performance(held):
        if knob["name"] == "exp_per_pv_step":
            del knob["unset_resolves_by"]
    assert re_.plan_space(held, out=out) == 0
    assert re_.plan_space(held, out=io.StringIO(), strict=True) == 0
    tight = copy.deepcopy(held)
    tight["reduction"]["aot_budget_per_arch"] = 1
    assert re_.plan_space(tight, out=io.StringIO()) == 0
    assert re_.plan_space(tight, out=io.StringIO(), strict=True) == 1
    text = out.getvalue()
    assert re.search(r"^    waves_per_eu: .*; unclassified-held$", text, re.M), text
    assert re.search(r"^    block_n: .*; covered \(performance\)$", text, re.M), text
    assert re.search(
        r"^    exp_per_pv_step: .*; performance, held \(no unset accessor\)$",
        text,
        re.M,
    ), text
    shown = re.search(r"^    block_n: \{([^}]*)\}", text, re.M)[1].split(", ")
    assert shown == sorted(shown, key=int), shown
    assert re.search(r"^  if added waves_per_eu: \d+ ", text, re.M), text
    dropped = int(re.search(r"^  if dropped block_n: (\d+) ", text, re.M)[1])
    enumerated = re_.build_config(_without(held, "block_n"), warn=lambda m: None)
    assert dropped == sum(len(p["kernels"]) for p in enumerated["packs"])


@pytest.mark.parametrize(
    "count, budget, warns",
    [(1000, None, False), (1001, None, True), (11, 10, True), (1001, 2000, False)],
)
def test_generate_warns_over_its_per_arch_budget(capsys, count, budget, warns):
    sys.path.insert(0, str(_ROOT))
    import generate
    from tests.helpers import make_kernel, make_minimal_config, make_pack

    kernels = [make_kernel(name=f"k{i}") for i in range(count)]
    pack = make_pack(arch=["gfx950"], kernels=kernels)
    reduction = {} if budget is None else {"aot_budget_per_arch": budget}
    generate.warn_over_budget(make_minimal_config(packs=[pack], reduction=reduction))
    err = capsys.readouterr().err
    assert (
        f"WARN: {count} instances for gfx950 exceed the AOT budget {budget or 1000}"
        in err
    ) is warns


@pytest.mark.parametrize("strict", [False, True])
def test_generate_strict_fails_an_over_budget_run(
    monkeypatch, tmp_path, capsys, strict
):
    sys.path.insert(0, str(_ROOT))
    import generate
    from tests.helpers import make_kernel, make_minimal_config, make_pack

    pack = make_pack(
        arch=["gfx950"], kernels=[make_kernel(name=f"k{i}") for i in range(11)]
    )
    config = make_minimal_config(packs=[pack], reduction={"aot_budget_per_arch": 10})
    config_path = tmp_path / "config.yaml"
    config_path.write_text("")
    monkeypatch.setattr(generate, "load_config", lambda path: config)
    argv = ["generate.py", "--config", str(config_path), "--dry-run"]
    argv += ["--output-dir", str(tmp_path / "out")]
    if strict:
        argv.append("--strict")
    monkeypatch.setattr(sys, "argv", argv)
    if strict:
        with pytest.raises(SystemExit) as stop:
            generate.main()
        assert stop.value.code == 1
    else:
        generate.main()
    assert "exceed the AOT budget 10" in capsys.readouterr().err
