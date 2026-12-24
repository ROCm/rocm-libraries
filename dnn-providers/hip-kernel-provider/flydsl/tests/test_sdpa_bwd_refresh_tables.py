# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Unit tests for tools/sdpa_bwd_refresh_tables.py."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

FLYDSL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLYDSL))
sys.path.insert(0, str(FLYDSL / "tools"))

import analyze  # noqa: E402
import sdpa_bwd_pins as pins_data  # noqa: E402
import sdpa_bwd_refresh_tables as refresh_tool  # noqa: E402
from generators import _sdpa_bwd_cdna_build as cdna_build  # noqa: E402
from generators import _sdpa_bwd_nondet as nondet  # noqa: E402
from generators._sdpa_bwd_spec import Spec  # noqa: E402
from sdpa_bwd_pin_build import COLUMNS as MANIFEST_COLUMNS  # noqa: E402
from sdpa_bwd_s1 import RMIR_ARCHES, pin_columns, write_csv  # noqa: E402
from sdpa_bwd_tables_from_sweep import ARCH_OUTPUTS  # noqa: E402

pytestmark = pytest.mark.quick


def _sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _write_sweep(
    root: Path,
    arch: str,
    specs_and_blobs: list[tuple[Spec, bytes, dict]],
    *,
    rmir_findings: int = 0,
    rmir_status: str = "ok",
    status: str = "ok",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec, blob, extra in specs_and_blobs:
        h = spec.hash()
        obj_dir = root / "objs" / h
        obj_dir.mkdir(parents=True, exist_ok=True)
        (obj_dir / "obj.hsaco").write_bytes(blob)
        sha = _sha(blob)
        if arch in RMIR_ARCHES:
            (obj_dir / "rmir.json").write_text(
                json.dumps(
                    {
                        "status": rmir_status,
                        "pinned_sha256": sha,
                        "matched": True,
                        "n_spill_findings": rmir_findings,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        row = {
            "hash": h,
            "spec": spec.key(),
            "status": status,
            "attempts": "1",
            "sha256": sha,
            "vgpr": str(extra.get("vgpr", 32)),
            "agpr": str(extra.get("agpr", "" if arch not in RMIR_ARCHES else 0)),
            "vgpr_total": str(
                extra.get("vgpr_total", "" if arch not in RMIR_ARCHES else 32)
            ),
            "sgpr": str(extra.get("sgpr", 40)),
            "sgpr_spill": str(extra.get("sgpr_spill", 0)),
            "vgpr_spill": str(extra.get("vgpr_spill", 0)),
            "scratch_bytes": "0",
            "lds_bytes": "0",
            "occupancy": str(
                extra.get("occupancy", "" if arch not in RMIR_ARCHES else 4)
            ),
            "rmir": rmir_status,
            "detail": "",
        }
        rows.append(row)
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return root


def _write_baseline(
    data_dir: Path,
    arch: str,
    specs_and_blobs: list[tuple[Spec, bytes, dict]],
    pin_fn_map: dict[str, str] | None = None,
) -> None:
    cols = pin_columns(arch)
    rows = []
    for spec, blob, extra in specs_and_blobs:
        row = {
            "hash": spec.hash(),
            "spec": spec.key(),
            "sha256": _sha(blob),
            "vgpr": str(extra.get("vgpr", 32)),
            "agpr": str(extra.get("agpr", "" if arch not in RMIR_ARCHES else 0)),
            "vgpr_total": str(
                extra.get("vgpr_total", "" if arch not in RMIR_ARCHES else 32)
            ),
            "sgpr": str(extra.get("sgpr", 40)),
            "sgpr_spill": str(extra.get("sgpr_spill", 0)),
            "vgpr_spill": str(extra.get("vgpr_spill", 0)),
            "scratch_bytes": "0",
            "lds_bytes": "0",
            "occupancy": str(
                extra.get("occupancy", "" if arch not in RMIR_ARCHES else 4)
            ),
        }
        if arch in RMIR_ARCHES:
            row["rmir_scan"] = "clean"
        rows.append(row)
    write_csv(data_dir / ARCH_OUTPUTS[arch].reference_csv, cols, rows)
    if pin_fn_map is not None:
        pf_rows = [
            {
                "hash": spec.hash(),
                "spec": spec.key(),
                "function_sha256": pin_fn_map[spec.hash()],
            }
            for spec, _, _ in specs_and_blobs
            if spec.hash() in pin_fn_map
        ]
        write_csv(
            data_dir / pins_data.PIN_FUNCTIONS_CSV.name,
            pins_data.PIN_FUNCTION_COLUMNS,
            pf_rows,
        )


def test_happy_path_cdna_and_rdna_refresh_with_pin_functions_and_ref_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        pins_data,
        "function_sha256",
        lambda blob: _sha(b"fn:" + blob),
    )
    data_dir = tmp_path / "data"
    ref_dir = tmp_path / "ref"

    s_cdna_plain = Spec.parse("prep,bf16,128,plain,bk,0,0,tail,0,1")
    s_cdna_combined = Spec.parse("dq,fp32,128,bias,bk,0,0,tail,0,1")
    s_cdna_reduce = Spec.parse("dbias_reduce,bf16,32,plain,bk,0,0,tail,0,1")
    s_rdna = Spec.parse("prep,bf16,64,plain,bk,0,0,tail,0,1;arch=gfx11-generic")

    old_cdna = [
        (s_cdna_plain, b"old_p", {"vgpr_spill": 2}),
        (s_cdna_combined, b"old_c", {"vgpr_spill": 0}),
        (s_cdna_reduce, b"old_r", {"vgpr_spill": 0}),
    ]
    old_rdna = [(s_rdna, b"old_g11", {"vgpr_spill": 1})]
    _write_baseline(
        data_dir,
        "gfx950",
        old_cdna,
        pin_fn_map={
            s_cdna_combined.hash(): _sha(b"fn:old_c"),
            s_cdna_reduce.hash(): _sha(b"fn:old_r"),
        },
    )
    _write_baseline(data_dir, "gfx11-generic", old_rdna)

    new_cdna = [
        (s_cdna_plain, b"new_p", {"vgpr_spill": 2}),  # unchanged spill passes
        (s_cdna_combined, b"new_c", {"vgpr_spill": 0}),
        (s_cdna_reduce, b"new_r", {"vgpr_spill": 0}),
    ]
    new_rdna = [(s_rdna, b"new_g11", {"vgpr_spill": 0})]
    s950 = _write_sweep(tmp_path / "s950", "gfx950", new_cdna)
    s11 = _write_sweep(tmp_path / "s11", "gfx11-generic", new_rdna)

    rc = refresh_tool.main(
        [
            "--sweep",
            f"gfx950={s950}",
            "--sweep",
            f"gfx11-generic={s11}",
            "--data-dir",
            str(data_dir),
            "--reference-dir",
            str(ref_dir),
        ]
    )
    assert rc == 0

    with (data_dir / "sdpa_bwd_reference.csv").open(newline="", encoding="utf-8") as fh:
        r950 = csv.DictReader(fh)
        assert tuple(r950.fieldnames or ()) == pin_columns("gfx950")
        rows950 = {r["hash"]: r for r in r950}
    assert rows950[s_cdna_plain.hash()]["sha256"] == _sha(b"new_p")
    assert rows950[s_cdna_plain.hash()]["rmir_scan"] == "clean"

    with (data_dir / "sdpa_bwd_gfx11_reference.csv").open(
        newline="", encoding="utf-8"
    ) as fh:
        r11 = csv.DictReader(fh)
        assert tuple(r11.fieldnames or ()) == pin_columns("gfx11-generic")
        assert "rmir_scan" not in (r11.fieldnames or ())
        rows11 = {r["hash"]: r for r in r11}
    assert rows11[s_rdna.hash()]["sha256"] == _sha(b"new_g11")

    pf = pins_data.read_pin_functions(data_dir / pins_data.PIN_FUNCTIONS_CSV.name)
    assert set(pf) == {s_cdna_combined.hash(), s_cdna_reduce.hash()}
    assert pf[s_cdna_combined.hash()]["function_sha256"] == _sha(b"fn:new_c")

    assert (
        ref_dir / "gfx950" / f"{s_cdna_plain.hash()}.hsaco"
    ).read_bytes() == b"new_p"
    assert (
        ref_dir / "gfx11-generic" / f"{s_rdna.hash()}.hsaco"
    ).read_bytes() == b"new_g11"


def test_row_count_or_hash_mismatch_fails(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    s1 = Spec.parse("prep,bf16,128,plain,bk,0,0,tail,0,1")
    s2 = Spec.parse("prep,f16,128,plain,bk,0,0,tail,0,1")
    _write_baseline(data_dir, "gfx950", [(s1, b"a", {}), (s2, b"b", {})])
    sweep = _write_sweep(tmp_path / "s950", "gfx950", [(s1, b"a", {})])
    with pytest.raises(refresh_tool.RefreshError, match="mismatch"):
        refresh_tool.refresh({"gfx950": sweep}, data_dir=data_dir)


def test_floor_twin_collision_fails(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    s_tail = Spec.parse("prep,bf16,128,plain,bk,0,1,tail,0,1")
    s_g1 = Spec.parse("prep,bf16,128,plain,bk,0,1,g1,0,1")
    _write_baseline(data_dir, "gfx950", [(s_tail, b"old1", {}), (s_g1, b"old2", {})])
    sweep = _write_sweep(
        tmp_path / "s950",
        "gfx950",
        [(s_tail, b"identical", {}), (s_g1, b"identical", {})],
    )
    with pytest.raises(refresh_tool.RefreshError, match="prune_floor_twins"):
        refresh_tool.refresh({"gfx950": sweep}, data_dir=data_dir)


def test_rmir_red_finding_fails(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    s1 = Spec.parse("prep,bf16,128,plain,bk,0,0,tail,0,1")
    _write_baseline(data_dir, "gfx950", [(s1, b"old", {})])
    sweep = _write_sweep(
        tmp_path / "s950", "gfx950", [(s1, b"new", {})], rmir_findings=2
    )
    with pytest.raises(refresh_tool.RefreshError, match="spill findings"):
        refresh_tool.refresh({"gfx950": sweep}, data_dir=data_dir)


def test_vgpr_spill_regression_fails_unless_allowed(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    s1 = Spec.parse("prep,bf16,128,plain,bk,0,0,tail,0,1")
    _write_baseline(data_dir, "gfx950", [(s1, b"old", {"vgpr_spill": 1})])
    sweep = _write_sweep(tmp_path / "s950", "gfx950", [(s1, b"new", {"vgpr_spill": 2})])
    with pytest.raises(refresh_tool.RefreshError, match="VGPR spill regression"):
        refresh_tool.refresh({"gfx950": sweep}, data_dir=data_dir)
    summary = refresh_tool.refresh(
        {"gfx950": sweep}, data_dir=data_dir, allow_spill_regression=True
    )
    assert summary["rows"] == 1


def test_two_x_determinism_clean_and_varying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s_prep = Spec.parse("prep,bf16,128,plain,bk,0,0,tail,0,1")
    s_merged = Spec.parse("merged,bf16,64,bias,bk,1,0,tail,0,1")
    reduce_sym = cdna_build.reduce_symbol_of(s_merged)
    assert reduce_sym is not None

    kernel_symbols = {
        b"prep_old": ["kernel_prep"],
        b"prep_run1": ["kernel_prep"],
        b"prep_run2_diff": ["kernel_prep"],
        b"merged_old": ["kernel_merged_main", reduce_sym],
        b"merged_run1": ["kernel_merged_main", reduce_sym],
        b"merged_run2_diff": ["kernel_merged_main", reduce_sym],
    }
    monkeypatch.setattr(analyze, "amdgpu_metadata", lambda blob: {"blob": blob})
    monkeypatch.setattr(
        analyze, "kernels", lambda meta: list(kernel_symbols[meta["blob"]])
    )
    monkeypatch.setattr(
        analyze,
        "function_bytes",
        lambda blob, sym: f"fn:{sym}:".encode("utf-8") + blob,
    )

    data_dir = tmp_path / "data"
    nondet_csv = data_dir / "sdpa_bwd_nondeterministic.csv"
    _write_baseline(
        data_dir,
        "gfx950",
        [(s_prep, b"prep_old", {}), (s_merged, b"merged_old", {})],
        pin_fn_map={s_merged.hash(): _sha(b"fn:kernel_merged_main:merged_old")},
    )

    run1 = _write_sweep(
        tmp_path / "r1",
        "gfx950",
        [(s_prep, b"prep_run1", {}), (s_merged, b"merged_run1", {})],
    )
    run2_clean = _write_sweep(
        tmp_path / "r2_clean",
        "gfx950",
        [(s_prep, b"prep_run1", {}), (s_merged, b"merged_run1", {})],
    )
    refresh_tool.refresh(
        {"gfx950": run1},
        second_sweeps={"gfx950": run2_clean},
        data_dir=data_dir,
        nondet_csv=nondet_csv,
    )
    assert nondet.read_rows(nondet_csv) == []
    assert nondet_csv.read_text(encoding="utf-8").splitlines() == [
        ",".join(nondet.COLUMNS)
    ]
    pf = pins_data.read_pin_functions(data_dir / pins_data.PIN_FUNCTIONS_CSV.name)
    assert set(pf) == {s_merged.hash()}
    assert pf[s_merged.hash()]["function_sha256"] == _sha(
        b"fn:kernel_merged_main:merged_run1"
    )

    run2_diff = _write_sweep(
        tmp_path / "r2_diff",
        "gfx950",
        [(s_prep, b"prep_run2_diff", {}), (s_merged, b"merged_run2_diff", {})],
    )
    refresh_tool.refresh(
        {"gfx950": run1},
        second_sweeps={"gfx950": run2_diff},
        data_dir=data_dir,
        nondet_csv=nondet_csv,
    )
    by_hash = {row.hash: row for row in nondet.read_rows(nondet_csv)}
    assert set(by_hash) == {s_prep.hash(), s_merged.hash()}

    prep_row = by_hash[s_prep.hash()]
    assert prep_row.pin_sha256 == _sha(b"prep_run1")
    assert prep_row.variant_sha256s == (_sha(b"prep_run2_diff"),)
    assert prep_row.variant_function_sha256s == ()

    merged_row = by_hash[s_merged.hash()]
    assert merged_row.pin_sha256 == _sha(b"merged_run1")
    assert merged_row.variant_sha256s == (_sha(b"merged_run2_diff"),)
    assert merged_row.variant_function_sha256s == (
        _sha(b"fn:kernel_merged_main:merged_run2_diff"),
    )


def test_rmir_strict_validation_run1(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    s1 = Spec.parse("prep,bf16,128,plain,bk,0,0,tail,0,1")
    _write_baseline(data_dir, "gfx950", [(s1, b"old", {})])

    for label, patch in (
        ("missing_sha", lambda d: d.pop("pinned_sha256")),
        ("matched_false", lambda d: d.__setitem__("matched", False)),
        ("findings_bool", lambda d: d.__setitem__("n_spill_findings", False)),
    ):
        sweep = _write_sweep(tmp_path / label, "gfx950", [(s1, b"new", {})])
        rmir_path = sweep / "objs" / s1.hash() / "rmir.json"
        doc = json.loads(rmir_path.read_text(encoding="utf-8"))
        patch(doc)
        rmir_path.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(refresh_tool.RefreshError):
            refresh_tool.refresh({"gfx950": sweep}, data_dir=data_dir)


def test_second_sweep_strict_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pins_data, "function_sha256", lambda blob: _sha(b"fn:" + blob))
    data_dir = tmp_path / "data"
    s1 = Spec.parse("prep,bf16,128,plain,bk,0,0,tail,0,1")
    _write_baseline(data_dir, "gfx950", [(s1, b"old", {"vgpr_spill": 1})])
    run1 = _write_sweep(tmp_path / "r1", "gfx950", [(s1, b"same", {"vgpr_spill": 1})])

    run2_rmir = _write_sweep(
        tmp_path / "r2_rmir",
        "gfx950",
        [(s1, b"same", {"vgpr_spill": 1})],
        rmir_findings=1,
    )
    with pytest.raises(refresh_tool.RefreshError, match="spill findings"):
        refresh_tool.refresh(
            {"gfx950": run1}, second_sweeps={"gfx950": run2_rmir}, data_dir=data_dir
        )

    run2_spill = _write_sweep(
        tmp_path / "r2_spill", "gfx950", [(s1, b"same", {"vgpr_spill": 2})]
    )
    with pytest.raises(
        refresh_tool.RefreshError, match="second-sweep VGPR spill regression"
    ):
        refresh_tool.refresh(
            {"gfx950": run1}, second_sweeps={"gfx950": run2_spill}, data_dir=data_dir
        )

    run2_spec = _write_sweep(
        tmp_path / "r2_spec", "gfx950", [(s1, b"same", {"vgpr_spill": 1})]
    )
    mpath = run2_spec / "manifest.csv"
    with mpath.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rows[0]["spec"] = "prep,f16,128,plain,bk,0,0,tail,0,1"
    with mpath.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(refresh_tool.RefreshError, match="second-sweep spec mismatch"):
        refresh_tool.refresh(
            {"gfx950": run1}, second_sweeps={"gfx950": run2_spec}, data_dir=data_dir
        )


def test_reference_dir_nonempty_precheck_atomic_and_dry_run(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ref_dir = tmp_path / "ref"
    (ref_dir / "gfx950").mkdir(parents=True)
    (ref_dir / "gfx950" / "stale.hsaco").write_bytes(b"stale")

    s1 = Spec.parse("prep,bf16,128,plain,bk,0,0,tail,0,1")
    _write_baseline(data_dir, "gfx950", [(s1, b"old", {})])
    csv_path = data_dir / ARCH_OUTPUTS["gfx950"].reference_csv
    before_csv = csv_path.read_text(encoding="utf-8")

    sweep = _write_sweep(tmp_path / "s950", "gfx950", [(s1, b"new", {})])
    with pytest.raises(refresh_tool.RefreshError, match="non-empty"):
        refresh_tool.refresh(
            {"gfx950": sweep}, data_dir=data_dir, reference_dir=ref_dir, dry_run=True
        )
    with pytest.raises(refresh_tool.RefreshError, match="non-empty"):
        refresh_tool.refresh(
            {"gfx950": sweep}, data_dir=data_dir, reference_dir=ref_dir, dry_run=False
        )
    assert csv_path.read_text(encoding="utf-8") == before_csv


def test_stale_nondet_csv_without_second_sweep_fails(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    nondet_csv = data_dir / "sdpa_bwd_nondeterministic.csv"
    s1 = Spec.parse("prep,bf16,128,plain,bk,0,0,tail,0,1")
    _write_baseline(data_dir, "gfx950", [(s1, b"old", {})])
    nondet.write(
        [
            nondet.Row(
                arch="gfx950",
                hash=s1.hash(),
                spec=s1.key(),
                kind="variants",
                pin_sha256=_sha(b"old"),
                variant_sha256s=(_sha(b"old_var"),),
                variant_function_sha256s=(),
                evidence="prior",
            )
        ],
        nondet_csv,
    )
    sweep = _write_sweep(tmp_path / "s950", "gfx950", [(s1, b"new", {})])
    with pytest.raises(refresh_tool.RefreshError, match="stale pin_sha256"):
        refresh_tool.refresh(
            {"gfx950": sweep}, data_dir=data_dir, nondet_csv=nondet_csv
        )
