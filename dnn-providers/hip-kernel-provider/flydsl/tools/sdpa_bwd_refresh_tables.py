# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Refresh SDPA backward reference tables, pin functions, and nondeterministic list from sweep outputs.

    python tools/sdpa_bwd_refresh_tables.py \\
        --sweep gfx950=/path/to/run1_gfx950 \\
        --sweep gfx942=/path/to/run1_gfx942 \\
        [--second-sweep gfx950=/path/to/run2_gfx950 ...] \\
        [--data-dir tests/data] \\
        [--reference-dir /path/to/reference] \\
        [--nondet-csv tests/data/sdpa_bwd_nondeterministic.csv] \\
        [--allow-spill-regression] \\
        [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

FLYDSL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FLYDSL))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze  # noqa: E402
import sdpa_bwd_pins as pins_data  # noqa: E402
from generators import _sdpa_bwd_cdna_build as cdna_build  # noqa: E402
from generators import _sdpa_bwd_nondet as nondet  # noqa: E402
from generators._sdpa_bwd_spec import Spec, family  # noqa: E402
from sdpa_bwd_s1 import (  # noqa: E402
    RMIR_ARCHES,
    RMIR_CLEAN,
    RMIR_COLUMN,
    pin_columns,
    sha256_file,
    write_csv,
)
from sdpa_bwd_tables_from_sweep import (  # noqa: E402
    ARCH_OUTPUTS,
    prune_floor_twins,
)


class RefreshError(RuntimeError):
    """Raised when a sweep output violates an invariant."""


def _parse_arch_dir(items: list[str] | None, flag: str) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for item in items or ():
        if "=" not in item:
            raise RefreshError(f"{flag} {item!r}: expected ARCH=DIR")
        arch, raw_dir = item.split("=", 1)
        if arch not in ARCH_OUTPUTS:
            raise RefreshError(f"{flag}: unknown arch {arch!r}")
        if arch in parsed:
            raise RefreshError(f"{flag}: duplicate arch {arch!r}")
        parsed[arch] = Path(raw_dir)
    return parsed


def _read_csv_by_hash(path: Path, label: str) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise RefreshError(f"{label}: missing file {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_hash: dict[str, dict[str, str]] = {}
    for row in rows:
        h = row.get("hash", "")
        if not h:
            raise RefreshError(f"{label}: row without hash in {path}")
        if h in by_hash:
            raise RefreshError(f"{label}: duplicate hash {h} in {path}")
        by_hash[h] = row
    return by_hash


def _spill_count(row: dict[str, str]) -> int:
    raw = (row.get("vgpr_spill") or "").strip()
    return int(raw) if raw else 0


def _validate_rmir(obj_dir: Path, arch: str, h: str, expected_sha: str) -> None:
    rmir_path = obj_dir / "rmir.json"
    if not rmir_path.is_file():
        raise RefreshError(f"{arch} {h}: missing {rmir_path}")
    try:
        doc = json.loads(rmir_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RefreshError(f"{arch} {h}: invalid JSON in {rmir_path}: {exc}") from exc
    if doc.get("status") != "ok":
        raise RefreshError(
            f"{arch} {h}: R-MIR status is {doc.get('status')!r}, expected 'ok'"
        )
    if doc.get("matched") is not True:
        raise RefreshError(
            f"{arch} {h}: R-MIR matched is {doc.get('matched')!r}, expected True"
        )
    pinned_sha = doc.get("pinned_sha256")
    if pinned_sha != expected_sha:
        raise RefreshError(
            f"{arch} {h}: rmir.json pinned_sha256 {pinned_sha!r} != {expected_sha!r}"
        )
    findings = doc.get("n_spill_findings")
    if type(findings) is not int or findings != 0:
        raise RefreshError(
            f"{arch} {h}: R-MIR reported {findings!r} spill findings (expected int 0)"
        )


def _validate_sweep_arch(
    arch: str,
    sweep_dir: Path,
    baseline: dict[str, dict[str, str]],
    *,
    allow_spill_regression: bool,
    allow_floor_twin_collisions: bool = False,
) -> tuple[dict[str, dict[str, str]], dict[str, Path]]:
    manifest_path = sweep_dir / "manifest.csv"
    rows = _read_csv_by_hash(manifest_path, f"{arch} sweep")
    if not rows:
        raise RefreshError(f"{arch} sweep: {manifest_path} is empty")

    obj_paths: dict[str, Path] = {}
    for h, row in rows.items():
        if row.get("status") != "ok":
            raise RefreshError(
                f"{arch} {h}: status is {row.get('status')!r}, expected 'ok' "
                f"({row.get('detail', '')})"
            )
        spec_str = row.get("spec", "")
        spec = Spec.parse(spec_str)
        if spec.key() != spec_str or spec.hash() != h:
            raise RefreshError(f"{arch} {h}: hash does not match spec {spec_str!r}")
        if spec.arch != arch:
            raise RefreshError(f"{arch} {h}: spec arch {spec.arch!r} != {arch!r}")

        obj_dir = sweep_dir / "objs" / h
        obj_path = obj_dir / "obj.hsaco"
        if not obj_path.is_file():
            raise RefreshError(f"{arch} {h}: missing object {obj_path}")
        if sha256_file(obj_path) != row.get("sha256"):
            raise RefreshError(f"{arch} {h}: {obj_path} sha256 does not match manifest")
        if arch in RMIR_ARCHES:
            _validate_rmir(obj_dir, arch, h, row["sha256"])
        obj_paths[h] = obj_path

    if len(rows) != len(baseline) or set(rows) != set(baseline):
        missing = sorted(set(baseline) - set(rows))
        extra = sorted(set(rows) - set(baseline))
        raise RefreshError(
            f"{arch}: row-count/spec-set mismatch vs baseline "
            f"(sweep={len(rows)}, baseline={len(baseline)}, "
            f"missing={missing[:5]}, extra={extra[:5]})"
        )

    for h, row in rows.items():
        if row["spec"] != baseline[h]["spec"]:
            raise RefreshError(
                f"{arch} {h}: spec mismatch vs baseline "
                f"({row['spec']!r} != {baseline[h]['spec']!r})"
            )

    if not allow_floor_twin_collisions:
        kept, dropped = prune_floor_twins(rows)
        if dropped or len(kept) != len(rows):
            pairs = ", ".join(f"{r['hash']}->{k['hash']}" for r, k in dropped[:5])
            raise RefreshError(
                f"{arch}: prune_floor_twins detected {len(dropped)} floor-twin "
                f"collision(s): {pairs}"
            )

    if not allow_spill_regression:
        regressions = []
        for h, row in rows.items():
            old_spill = _spill_count(baseline[h])
            new_spill = _spill_count(row)
            if new_spill > old_spill:
                regressions.append(f"{h} ({old_spill} -> {new_spill})")
        if regressions:
            raise RefreshError(
                f"{arch}: VGPR spill regression on {len(regressions)} row(s): "
                + ", ".join(regressions[:5])
            )

    ref_rows: dict[str, dict[str, str]] = {}
    cols = pin_columns(arch)
    for h, row in rows.items():
        ref_row = {col: row.get(col, "") for col in cols}
        if arch in RMIR_ARCHES:
            ref_row[RMIR_COLUMN] = RMIR_CLEAN
        ref_rows[h] = ref_row
    return ref_rows, obj_paths


def _pin_function_sha256(blob: bytes, spec: Spec) -> str:
    """Function-bytes sha256 of @p spec's primary kernel in @p blob."""
    try:
        return pins_data.function_sha256(blob)
    except ValueError:
        reduce_sym = cdna_build.reduce_symbol_of(spec)
        ks = analyze.kernels(analyze.amdgpu_metadata(blob))
        if reduce_sym and reduce_sym in ks and len(ks) == 2:
            primary = next(s for s in ks if s != reduce_sym)
            return hashlib.sha256(analyze.function_bytes(blob, primary)).hexdigest()
        raise


def _assemble_reference_arch(
    arch: str,
    ref_rows: dict[str, dict[str, str]],
    obj_paths: dict[str, Path],
    target_dir: Path,
) -> None:
    if target_dir.exists() and any(target_dir.iterdir()):
        raise RefreshError(
            f"reference dir {target_dir} already exists and is non-empty"
        )
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_dir.with_name(f"{target_dir.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        for h, row in ref_rows.items():
            if pins_data.holds_no_shipped_object(Spec.parse(row["spec"])):
                continue
            dest = tmp / f"{h}.hsaco"
            shutil.copyfile(obj_paths[h], dest)
            if sha256_file(dest) != row["sha256"]:
                raise RefreshError(f"{arch} {h}: copied sha256 mismatch in {dest}")
        if target_dir.exists():
            target_dir.rmdir()
        tmp.rename(target_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def refresh(
    sweeps: dict[str, Path],
    *,
    second_sweeps: dict[str, Path] | None = None,
    data_dir: Path | None = None,
    reference_dir: Path | None = None,
    nondet_csv: Path | None = None,
    allow_spill_regression: bool = False,
    allow_floor_twin_collisions: bool = False,
    dry_run: bool = False,
) -> dict[str, int]:
    """Validate sweep outputs and refresh reference CSVs, pin functions, and nondet CSV.

    Returns summary counts: ``{"arches": ..., "rows": ..., "pin_functions": ..., "nondet_rows": ...}``.
    """
    if not sweeps:
        raise RefreshError("at least one --sweep ARCH=DIR is required")
    data_dir = data_dir or (FLYDSL / "tests" / "data")
    nondet_csv = nondet_csv or (data_dir / "sdpa_bwd_nondeterministic.csv")
    second_sweeps = second_sweeps or {}

    extra_second = set(second_sweeps) - set(sweeps)
    if extra_second:
        raise RefreshError(
            f"--second-sweep arches {sorted(extra_second)} have no matching --sweep"
        )

    all_ref_rows: dict[str, dict[str, dict[str, str]]] = {}
    all_obj_paths: dict[str, dict[str, Path]] = {}
    baselines: dict[str, dict[str, dict[str, str]]] = {}

    for arch, sweep_dir in sorted(sweeps.items()):
        baseline_path = data_dir / ARCH_OUTPUTS[arch].reference_csv
        baseline = _read_csv_by_hash(baseline_path, f"{arch} baseline")
        ref_rows, obj_paths = _validate_sweep_arch(
            arch,
            sweep_dir,
            baseline,
            allow_spill_regression=allow_spill_regression,
            allow_floor_twin_collisions=allow_floor_twin_collisions,
        )
        baselines[arch] = baseline
        all_ref_rows[arch] = ref_rows
        all_obj_paths[arch] = obj_paths

    pin_fn_path = data_dir / pins_data.PIN_FUNCTIONS_CSV.name
    existing_pin_fns = pins_data.read_pin_functions(pin_fn_path)
    kept_pin_fns = [
        row
        for row in existing_pin_fns.values()
        if Spec.parse(row["spec"]).arch not in sweeps
    ]
    new_pin_fns: list[dict[str, str]] = []
    for arch, ref_rows in sorted(all_ref_rows.items()):
        expected_arch_hashes = {
            row["hash"]
            for row in existing_pin_fns.values()
            if Spec.parse(row["spec"]).arch == arch
        }
        arch_pin_fns: list[dict[str, str]] = []
        for h, row in ref_rows.items():
            spec = Spec.parse(row["spec"])
            if pins_data.holds_no_shipped_object(spec):
                fn_sha = _pin_function_sha256(all_obj_paths[arch][h].read_bytes(), spec)
                arch_pin_fns.append(
                    {"hash": h, "spec": row["spec"], "function_sha256": fn_sha}
                )
        if existing_pin_fns and expected_arch_hashes != {
            r["hash"] for r in arch_pin_fns
        }:
            raise RefreshError(
                f"{arch}: pin_functions hash set mismatch vs existing {pin_fn_path}"
            )
        new_pin_fns.extend(arch_pin_fns)
    combined_pin_fns = sorted([*kept_pin_fns, *new_pin_fns], key=lambda r: r["spec"])

    nondet_rows_out: list[nondet.Row] | None = None
    if second_sweeps:
        existing_nondet = nondet.read_rows(nondet_csv) if nondet_csv.is_file() else []
        kept_nondet = [r for r in existing_nondet if r.arch not in second_sweeps]
        new_nondet: list[nondet.Row] = []
        for arch, second_dir in sorted(second_sweeps.items()):
            run2 = _read_csv_by_hash(
                second_dir / "manifest.csv", f"{arch} second-sweep"
            )
            run1 = all_ref_rows[arch]
            if set(run2) != set(run1):
                raise RefreshError(
                    f"{arch}: second-sweep hash set differs from first sweep"
                )
            for h, r1 in run1.items():
                r2 = run2[h]
                if r2.get("status") != "ok":
                    raise RefreshError(
                        f"{arch} {h}: second-sweep status is {r2.get('status')!r}"
                    )
                if r2.get("spec") != r1["spec"]:
                    raise RefreshError(
                        f"{arch} {h}: second-sweep spec mismatch "
                        f"({r2.get('spec')!r} != {r1['spec']!r})"
                    )
                obj2 = second_dir / "objs" / h / "obj.hsaco"
                if not obj2.is_file():
                    raise RefreshError(
                        f"{arch} {h}: missing second-sweep object {obj2}"
                    )
                if sha256_file(obj2) != r2.get("sha256"):
                    raise RefreshError(
                        f"{arch} {h}: second-sweep sha256 mismatch for {obj2}"
                    )
                if arch in RMIR_ARCHES:
                    _validate_rmir(second_dir / "objs" / h, arch, h, r2["sha256"])
                if not allow_spill_regression:
                    old_spill = _spill_count(baselines[arch][h])
                    new_spill = _spill_count(r2)
                    if new_spill > old_spill:
                        raise RefreshError(
                            f"{arch} {h}: second-sweep VGPR spill regression "
                            f"({old_spill} -> {new_spill})"
                        )
                if r1["sha256"] != r2["sha256"]:
                    spec = Spec.parse(r1["spec"])
                    is_combined = family(
                        arch, spec.dtype, spec.kernel
                    ) == "cdna" and bool(cdna_build.reduce_symbol_of(spec))
                    fn_variants = (
                        (pins_data.function_sha256(obj2.read_bytes()),)
                        if is_combined
                        else ()
                    )
                    new_nondet.append(
                        nondet.Row(
                            arch=arch,
                            hash=h,
                            spec=r1["spec"],
                            kind="variants",
                            pin_sha256=r1["sha256"],
                            variant_sha256s=(r2["sha256"],),
                            variant_function_sha256s=fn_variants,
                            evidence=(
                                f"2x-sweep: run1={r1['sha256'][:12]} "
                                f"run2={r2['sha256'][:12]}"
                            ),
                        )
                    )
        nondet_rows_out = sorted(
            [*kept_nondet, *new_nondet], key=lambda r: (r.arch, r.hash)
        )

    if reference_dir is not None:
        for arch in sorted(all_ref_rows):
            target_dir = reference_dir / arch
            if target_dir.exists() and not target_dir.is_dir():
                raise RefreshError(
                    f"reference dir {target_dir} exists and is not a directory"
                )
            if target_dir.is_dir() and any(target_dir.iterdir()):
                raise RefreshError(
                    f"reference dir {target_dir} already exists and is non-empty"
                )

    if nondet_csv.is_file():
        for row in nondet.read_rows(nondet_csv):
            if row.arch in all_ref_rows and row.arch not in second_sweeps:
                ref_row = all_ref_rows[row.arch].get(row.hash)
                if ref_row is None or row.pin_sha256 != ref_row["sha256"]:
                    raise RefreshError(
                        f"{row.arch}: {nondet_csv} has stale pin_sha256 for {row.hash}; "
                        "--second-sweep is required to refresh it"
                    )
    if not dry_run:
        for arch, ref_rows in sorted(all_ref_rows.items()):
            write_csv(
                data_dir / ARCH_OUTPUTS[arch].reference_csv,
                pin_columns(arch),
                sorted(ref_rows.values(), key=lambda r: r["spec"]),
            )
            if reference_dir is not None:
                _assemble_reference_arch(
                    arch, ref_rows, all_obj_paths[arch], reference_dir / arch
                )
        write_csv(pin_fn_path, pins_data.PIN_FUNCTION_COLUMNS, combined_pin_fns)
        if nondet_rows_out is not None:
            nondet.write(nondet_rows_out, nondet_csv)

    return {
        "arches": len(all_ref_rows),
        "rows": sum(len(r) for r in all_ref_rows.values()),
        "pin_functions": len(combined_pin_fns),
        "nondet_rows": len(nondet_rows_out) if nondet_rows_out is not None else 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sweep",
        action="append",
        required=True,
        metavar="ARCH=DIR",
        help="Run-1 sdpa_bwd_pin_build.py output directory for ARCH (repeatable)",
    )
    parser.add_argument(
        "--second-sweep",
        action="append",
        metavar="ARCH=DIR",
        help="Optional Run-2 sdpa_bwd_pin_build.py output directory for 2x determinism",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=FLYDSL / "tests" / "data",
        help="Directory holding sdpa_bwd*_reference.csv and sdpa_bwd_pin_functions.csv",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=None,
        help="If set, assemble <reference-dir>/<arch>/<hash>.hsaco",
    )
    parser.add_argument(
        "--nondet-csv",
        type=Path,
        default=None,
        help="Path to sdpa_bwd_nondeterministic.csv (default: <data-dir>/sdpa_bwd_nondeterministic.csv)",
    )
    parser.add_argument(
        "--allow-spill-regression",
        action="store_true",
        help="Allow rows whose vgpr_spill exceeds the pre-refresh baseline",
    )
    parser.add_argument(
        "--allow-floor-twin-collisions",
        action="store_true",
        help="Allow distinct floor-twin rows that compile to identical bytes while keeping row count",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all invariants without writing CSVs or reference objects",
    )
    args = parser.parse_args(argv)
    try:
        sweeps = _parse_arch_dir(args.sweep, "--sweep")
        second_sweeps = _parse_arch_dir(args.second_sweep, "--second-sweep")
        summary = refresh(
            sweeps,
            second_sweeps=second_sweeps,
            data_dir=args.data_dir,
            reference_dir=args.reference_dir,
            nondet_csv=args.nondet_csv,
            allow_spill_regression=args.allow_spill_regression,
            allow_floor_twin_collisions=args.allow_floor_twin_collisions,
            dry_run=args.dry_run,
        )
    except (RefreshError, OSError, ValueError) as exc:
        print(f"sdpa_bwd_refresh_tables: {exc}", file=sys.stderr)
        return 1
    print(
        f"refreshed {summary['arches']} arch(es), {summary['rows']} reference row(s), "
        f"{summary['pin_functions']} pin function(s), "
        f"{summary['nondet_rows']} nondet row(s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
