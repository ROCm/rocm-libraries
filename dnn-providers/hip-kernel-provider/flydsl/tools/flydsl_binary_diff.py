# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Compare 0.3.4 vs 0.6.0 FlyDSL code objects and classify binary deltas into T0/T1/T2.

    python tools/flydsl_binary_diff.py \\
        --baseline-dir /path/to/0.3.4/descriptors/FlyDSL \\
        --candidate-dir /path/to/0.6.0/descriptors/FlyDSL \\
        --ledger-csv Results/flydsl-060-upgrade/binary-delta-ledger.csv \\
        --summary-md Results/flydsl-060-upgrade/binary-delta-summary.md
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FLYDSL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FLYDSL))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze  # noqa: E402

TIER_LABELS = {
    "T0": "TEXT-IDENTICAL",
    "T1": "MINOR-CODEGEN",
    "T2": "CONFORMANCE-REQUIRED",
}

DEFAULT_PINNED_EXCEPTIONS = frozenset({"7beb23302cd0", "2aba73ab641a"})
SOURCE_MIGRATED_FWD_OPS = frozenset(
    {"sdpa_cdna", "sdpa_cdna_dualwave", "sdpa_cdna_decode"}
)
SOURCE_MIGRATED_BWD_OPS = frozenset({"sdpa_bwd_dkdv", "sdpa_bwd_dq", "sdpa_bwd_merged"})

LEDGER_COLUMNS = (
    "op",
    "arch",
    "instance",
    "hash",
    "dtype",
    "symbol",
    "tier",
    "tier_label",
    "reasons",
    "text_identical",
    "text_sha256_before",
    "text_sha256_after",
    "inst_before",
    "inst_after",
    "inst_delta_pct",
    "vgpr_before",
    "vgpr_after",
    "agpr_before",
    "agpr_after",
    "sgpr_before",
    "sgpr_after",
    "vgpr_spill_before",
    "vgpr_spill_after",
    "sgpr_spill_before",
    "sgpr_spill_after",
    "lds_before",
    "lds_after",
    "block_before",
    "block_after",
    "kernarg_before",
    "kernarg_after",
    "spill_regression",
    "structural_error",
)


@dataclass(frozen=True)
class EntryRef:
    op: str
    arch: str
    instance: str
    hash_id: str
    dtype: str
    mfma_rows: int | None
    tile: int | None
    hsaco_path: Path
    pin_reason: str = ""


@dataclass(frozen=True)
class SymbolMetrics:
    text_sha256: str
    vgpr: int
    agpr: int
    sgpr: int
    vgpr_spill: int
    sgpr_spill: int
    lds: int
    block: int
    kernarg: int


def count_isa_instructions(isa_dump: str) -> int:
    """Count instruction lines in ``analyze.isa_text`` output, excluding directives/labels/comments."""
    count = 0
    for raw in isa_dump.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith((".", "//", ";", "#")):
            continue
        if line.endswith(":"):
            continue
        count += 1
    return count


def _extract_dtype(entry: dict[str, Any]) -> str:
    if entry.get("dtype"):
        return str(entry["dtype"]).lower()
    knobs = entry.get("knobs")
    if isinstance(knobs, dict) and knobs.get("dtype"):
        return str(knobs["dtype"]).lower()
    spec = str(entry.get("spec") or "")
    if "," in spec:
        parts = spec.split(",")
        if len(parts) >= 2 and parts[1]:
            return parts[1].split(";", 1)[0].strip().lower()
    name = str(entry.get("name") or "")
    for dt in ("bf16", "fp32", "f32", "f16", "fp16"):
        if f"_{dt}_" in name or name.endswith(f"_{dt}"):
            return dt
    return ""


def _extract_mfma_rows(entry: dict[str, Any]) -> int | None:
    knobs = entry.get("knobs")
    if isinstance(knobs, dict) and knobs.get("mfma_rows") is not None:
        val = int(knobs["mfma_rows"])
        if val > 0:
            return val
    spec = str(entry.get("spec") or "")
    m = re.search(r"(?:^|;)mfma_rows=(\d+)(?:;|$)", spec)
    if m:
        val = int(m.group(1))
        if val > 0:
            return val
    return None


def _extract_tile(entry: dict[str, Any]) -> int | None:
    knobs = entry.get("knobs")
    if isinstance(knobs, dict):
        for key in ("tile", "head_dim"):
            if knobs.get(key) is not None:
                val = int(knobs[key])
                if val > 0:
                    return val
    spec = str(entry.get("spec") or "")
    parts = spec.split(",")
    if len(parts) >= 3 and parts[2].isdigit():
        val = int(parts[2])
        if val > 0:
            return val
    return None


def _extract_hash(entry: dict[str, Any]) -> str:
    raw = entry.get("spec_hash") or entry.get("hash")
    if raw:
        return str(raw)
    file_name = str(entry.get("file") or "")
    stem = Path(file_name).stem
    if re.fullmatch(r"[0-9a-f]{12}", stem):
        return stem
    return ""


def load_manifest_entries(
    root: Path,
    *,
    ops: set[str] | None = None,
    arches: set[str] | None = None,
) -> dict[tuple[str, str, str], EntryRef]:
    """Enumerate all ``(op, arch, instance)`` entries from ``manifest.json`` files under ``root``."""
    entries: dict[tuple[str, str, str], EntryRef] = {}
    if not root.is_dir():
        return entries
    for manifest_path in sorted(root.glob("*/*/manifest.json")):
        arch = manifest_path.parent.name
        op = manifest_path.parent.parent.name
        if ops is not None and op not in ops:
            continue
        if arches is not None and arch not in arches:
            continue
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        for is_companion, record in (
            *((False, r) for r in doc.get("instances", ())),
            *((True, r) for r in doc.get("companions", ())),
        ):
            rel_file = record.get("file")
            if not rel_file:
                continue
            if is_companion and str(rel_file).startswith("../"):
                continue
            effective_op = op
            if is_companion and (
                record.get("role") in ("tailzero", "tailzero_hv")
                or str(record.get("spec") or "").startswith("tailzero")
            ):
                effective_op = "sdpa_bwd_tailzero"
            instance = str(
                record.get("name") or record.get("spec") or Path(rel_file).stem
            )
            key = (effective_op, arch, instance)
            entries[key] = EntryRef(
                op=effective_op,
                arch=arch,
                instance=instance,
                hash_id=_extract_hash(record),
                dtype=_extract_dtype(record),
                mfma_rows=_extract_mfma_rows(record),
                tile=_extract_tile(record),
                hsaco_path=manifest_path.parent / rel_file,
                pin_reason=str(record.get("pin_reason") or "").strip(),
            )
    return entries


def read_pinned_exceptions(path: Path | None) -> set[str]:
    hashes = set(DEFAULT_PINNED_EXCEPTIONS)
    if path is not None and path.is_file():
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("hash"):
                    hashes.add(row["hash"])
    return hashes


def read_nondet_entries(path: Path | None) -> tuple[set[tuple[str, str]], set[str]]:
    pairs: set[tuple[str, str]] = set()
    hashes: set[str] = set()
    if path is not None and path.is_file():
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                h = row.get("hash", "")
                a = row.get("arch", "")
                if h:
                    hashes.add(h)
                    if a:
                        pairs.add((a, h))
    return pairs, hashes


def inspect_hsaco(hsaco_path: Path) -> dict[str, SymbolMetrics]:
    """Extract per-symbol `.text` SHA256 and `amdhsa` metadata from an HSACO file."""
    blob = hsaco_path.read_bytes()
    meta = analyze.amdgpu_metadata(blob)
    ks = analyze.kernels(meta)
    out: dict[str, SymbolMetrics] = {}
    for sym, k in ks.items():
        text_bytes = analyze.function_bytes(blob, sym)
        out[sym] = SymbolMetrics(
            text_sha256=hashlib.sha256(text_bytes).hexdigest(),
            vgpr=int(k.get(".vgpr_count", 0)),
            agpr=int(k.get(".agpr_count", 0)),
            sgpr=int(k.get(".sgpr_count", 0)),
            vgpr_spill=int(k.get(".vgpr_spill_count", 0)),
            sgpr_spill=int(k.get(".sgpr_spill_count", 0)),
            lds=int(k.get(".group_segment_fixed_size", 0)),
            block=int(k.get(".max_flat_workgroup_size", 0)),
            kernarg=int(k.get(".kernarg_segment_size", 0)),
        )
    return out


def classify_symbol(
    *,
    op: str,
    arch: str,
    hash_id: str,
    dtype: str,
    mfma_rows: int | None,
    tile: int | None,
    before: SymbolMetrics,
    after: SymbolMetrics,
    inst_before: int,
    inst_after: int,
    pinned_exceptions: set[str],
    nondet_pairs: set[tuple[str, str]],
    nondet_hashes: set[str],
    baseline_pin_reason: str = "",
) -> tuple[str, list[str], float, bool, bool]:
    """Return ``(tier, reasons, inst_delta_pct, spill_regression, structural_error)``."""
    reasons: list[str] = []
    text_identical = before.text_sha256 == after.text_sha256
    inst_delta_pct = (
        abs(inst_after - inst_before) / inst_before
        if inst_before > 0
        else (0.0 if inst_after == inst_before else 1.0)
    )
    spill_regression = after.vgpr_spill > before.vgpr_spill
    structural_error = False

    # (a) source_migrated
    if op in SOURCE_MIGRATED_FWD_OPS and dtype == "bf16":
        reasons.append("source_migrated:bf16_cdna_fwd")
    if op in SOURCE_MIGRATED_BWD_OPS and arch == "gfx950" and dtype == "bf16":
        reasons.append("source_migrated:bf16_cdna_bwd")
    if (
        arch == "gfx950"
        and dtype == "bf16"
        and (
            (op == "sdpa_bwd_dkdv" and mfma_rows == 16)
            or (
                op == "sdpa_bwd_merged"
                and (mfma_rows == 16 or (mfma_rows is None and tile == 224))
            )
        )
    ):
        reasons.append("source_migrated:bf16_bwd_dkdv_m16")

    # (b) workaround_retired
    if (
        hash_id and hash_id in pinned_exceptions
    ) or baseline_pin_reason == "known-bad-fresh-build":
        reasons.append("workaround_retired:pinned_exception")
    if (
        hash_id and ((arch, hash_id) in nondet_pairs or hash_id in nondet_hashes)
    ) or baseline_pin_reason == "nondeterministic":
        reasons.append("workaround_retired:formerly_nondeterministic")
    if arch == "gfx950" and dtype in ("f32", "fp32") and op.startswith("sdpa_"):
        reasons.append("workaround_retired:gfx950_fp32_op_sel")

    # (c) large_codegen_or_structural_delta
    if inst_delta_pct > 0.10:
        reasons.append(f"large_codegen:inst_delta_pct={inst_delta_pct:.4f}")
    if abs(after.vgpr - before.vgpr) >= 16:
        reasons.append(f"large_codegen:vgpr_delta={after.vgpr - before.vgpr:+d}")
    if after.agpr != before.agpr:
        reasons.append(f"large_codegen:agpr_delta={after.agpr - before.agpr:+d}")
    if spill_regression:
        reasons.append(
            f"spill_regression:vgpr_spill={before.vgpr_spill}->{after.vgpr_spill}"
        )

    structural_diffs = []
    if after.lds != before.lds:
        structural_diffs.append("lds")
    if after.block != before.block:
        structural_diffs.append("block")
    if after.kernarg != before.kernarg:
        structural_diffs.append("kernarg")
    if structural_diffs:
        reasons.append(f"structural_delta:{'+'.join(structural_diffs)}")
        if text_identical:
            reasons.append("structural_metadata_mismatch_on_identical_text")
            structural_error = True

    if reasons:
        return "T2", reasons, inst_delta_pct, spill_regression, structural_error

    meta_identical = (
        before.vgpr == after.vgpr
        and before.agpr == after.agpr
        and before.sgpr == after.sgpr
        and before.vgpr_spill == after.vgpr_spill
        and before.sgpr_spill == after.sgpr_spill
        and before.lds == after.lds
        and before.block == after.block
        and before.kernarg == after.kernarg
    )
    if text_identical and meta_identical:
        return "T0", ["text_and_metadata_identical"], inst_delta_pct, False, False

    if text_identical:
        if before.vgpr == after.vgpr and before.vgpr_spill == after.vgpr_spill:
            reason = "text_identical_sgpr_metadata_shift"
        else:
            reason = "text_identical_non_sgpr_metadata_shift"
        return (
            "T1",
            [reason],
            inst_delta_pct,
            False,
            False,
        )
    return "T1", ["minor_codegen_delta"], inst_delta_pct, False, False


def _missing_row(
    ref: EntryRef,
    symbol: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "op": ref.op,
        "arch": ref.arch,
        "instance": ref.instance,
        "hash": ref.hash_id,
        "dtype": ref.dtype,
        "symbol": symbol,
        "tier": "T2",
        "tier_label": TIER_LABELS["T2"],
        "reasons": reason,
        "text_identical": 0,
        "text_sha256_before": "",
        "text_sha256_after": "",
        "inst_before": 0,
        "inst_after": 0,
        "inst_delta_pct": "0.0000",
        "vgpr_before": 0,
        "vgpr_after": 0,
        "agpr_before": 0,
        "agpr_after": 0,
        "sgpr_before": 0,
        "sgpr_after": 0,
        "vgpr_spill_before": 0,
        "vgpr_spill_after": 0,
        "sgpr_spill_before": 0,
        "sgpr_spill_after": 0,
        "lds_before": 0,
        "lds_after": 0,
        "block_before": 0,
        "block_after": 0,
        "kernarg_before": 0,
        "kernarg_after": 0,
        "spill_regression": 0,
        "structural_error": 1,
    }


def diff_directories(
    baseline_dir: Path,
    candidate_dir: Path,
    *,
    ops: set[str] | None = None,
    arches: set[str] | None = None,
    pinned_exceptions_csv: Path | None = None,
    nondet_csv: Path | None = None,
    always_disasm: bool = False,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Compare all objects under ``baseline_dir`` and ``candidate_dir`` and return ledger rows."""
    base_entries = load_manifest_entries(baseline_dir, ops=ops, arches=arches)
    cand_entries = load_manifest_entries(candidate_dir, ops=ops, arches=arches)
    pinned_exceptions = read_pinned_exceptions(pinned_exceptions_csv)
    nondet_pairs, nondet_hashes = read_nondet_entries(nondet_csv)

    all_keys = sorted(set(base_entries) | set(cand_entries))

    def process_key(key: tuple[str, str, str]) -> list[dict[str, Any]]:
        b_ref = base_entries.get(key)
        c_ref = cand_entries.get(key)
        if b_ref is None:
            assert c_ref is not None
            return [_missing_row(c_ref, "<missing_baseline>", "missing_in_baseline")]
        if c_ref is None:
            return [_missing_row(b_ref, "<missing_candidate>", "missing_in_candidate")]
        if not b_ref.hsaco_path.is_file():
            return [_missing_row(b_ref, "<missing_file>", "missing_baseline_hsaco")]
        if not c_ref.hsaco_path.is_file():
            return [_missing_row(c_ref, "<missing_file>", "missing_candidate_hsaco")]

        try:
            b_syms = inspect_hsaco(b_ref.hsaco_path)
            c_syms = inspect_hsaco(c_ref.hsaco_path)
        except Exception as exc:  # noqa: BLE001
            return [_missing_row(c_ref, "<parse_error>", f"parse_error:{exc}")]

        rows: list[dict[str, Any]] = []
        for sym in sorted(set(b_syms) | set(c_syms)):
            if sym not in b_syms:
                rows.append(_missing_row(c_ref, sym, "symbol_added_in_candidate"))
                continue
            if sym not in c_syms:
                rows.append(_missing_row(b_ref, sym, "symbol_removed_in_candidate"))
                continue
            bm = b_syms[sym]
            cm = c_syms[sym]
            text_identical = bm.text_sha256 == cm.text_sha256
            if always_disasm or not text_identical:
                inst_b = count_isa_instructions(
                    analyze.isa_text(b_ref.hsaco_path, symbol=sym)
                )
                inst_c = count_isa_instructions(
                    analyze.isa_text(c_ref.hsaco_path, symbol=sym)
                )
            else:
                inst_b = 0
                inst_c = 0
            tier, reasons, inst_delta_pct, spill_reg, struct_err = classify_symbol(
                op=c_ref.op,
                arch=c_ref.arch,
                hash_id=c_ref.hash_id or b_ref.hash_id,
                dtype=c_ref.dtype or b_ref.dtype,
                mfma_rows=(
                    c_ref.mfma_rows if c_ref.mfma_rows is not None else b_ref.mfma_rows
                ),
                tile=c_ref.tile if c_ref.tile is not None else b_ref.tile,
                before=bm,
                after=cm,
                inst_before=inst_b,
                inst_after=inst_c,
                pinned_exceptions=pinned_exceptions,
                nondet_pairs=nondet_pairs,
                nondet_hashes=nondet_hashes,
                baseline_pin_reason=b_ref.pin_reason,
            )
            rows.append(
                {
                    "op": c_ref.op,
                    "arch": c_ref.arch,
                    "instance": c_ref.instance,
                    "hash": c_ref.hash_id or b_ref.hash_id,
                    "dtype": c_ref.dtype or b_ref.dtype,
                    "symbol": sym,
                    "tier": tier,
                    "tier_label": TIER_LABELS[tier],
                    "reasons": ";".join(reasons),
                    "text_identical": int(text_identical),
                    "text_sha256_before": bm.text_sha256,
                    "text_sha256_after": cm.text_sha256,
                    "inst_before": inst_b,
                    "inst_after": inst_c,
                    "inst_delta_pct": f"{inst_delta_pct:.4f}",
                    "vgpr_before": bm.vgpr,
                    "vgpr_after": cm.vgpr,
                    "agpr_before": bm.agpr,
                    "agpr_after": cm.agpr,
                    "sgpr_before": bm.sgpr,
                    "sgpr_after": cm.sgpr,
                    "vgpr_spill_before": bm.vgpr_spill,
                    "vgpr_spill_after": cm.vgpr_spill,
                    "sgpr_spill_before": bm.sgpr_spill,
                    "sgpr_spill_after": cm.sgpr_spill,
                    "lds_before": bm.lds,
                    "lds_after": cm.lds,
                    "block_before": bm.block,
                    "block_after": cm.block,
                    "kernarg_before": bm.kernarg,
                    "kernarg_after": cm.kernarg,
                    "spill_regression": int(spill_reg),
                    "structural_error": int(struct_err),
                }
            )
        return rows

    all_rows: list[dict[str, Any]] = []
    max_workers = max(1, workers)
    if max_workers == 1:
        for key in all_keys:
            all_rows.extend(process_key(key))
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for chunk in pool.map(process_key, all_keys):
                all_rows.extend(chunk)
    all_rows.sort(key=lambda r: (r["op"], r["arch"], r["instance"], r["symbol"]))
    return all_rows


def write_ledger_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render_summary_md(rows: list[dict[str, Any]]) -> str:
    tier_counts = Counter(r["tier"] for r in rows)
    by_op_arch: dict[tuple[str, str], Counter] = defaultdict(Counter)
    t2_triggers: Counter = Counter()
    spill_rows = [r for r in rows if int(r["spill_regression"])]
    struct_rows = [r for r in rows if int(r["structural_error"])]

    for r in rows:
        by_op_arch[(r["op"], r["arch"])][r["tier"]] += 1
        if r["tier"] == "T2":
            for reason in str(r["reasons"]).split(";"):
                if reason:
                    t2_triggers[reason.split(":", 1)[0]] += 1

    lines = [
        "# FlyDSL Binary Delta Summary",
        "",
        f"Total kernel symbols compared: **{len(rows)}**",
        "",
        "## Overall Tier Counts",
        "",
        "| Tier | Label | Count |",
        "| --- | --- | ---: |",
    ]
    for tier in ("T0", "T1", "T2"):
        lines.append(f"| {tier} | `{TIER_LABELS[tier]}` | {tier_counts[tier]} |")
    lines += [
        "",
        f"- VGPR spill regressions: **{len(spill_rows)}**",
        f"- Structural errors: **{len(struct_rows)}**",
        "",
        "## Per-(Op, Arch) Breakdown",
        "",
        "| Op | Arch | T0 | T1 | T2 | Total |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for op, arch in sorted(by_op_arch):
        c = by_op_arch[(op, arch)]
        total = c["T0"] + c["T1"] + c["T2"]
        lines.append(
            f"| `{op}` | `{arch}` | {c['T0']} | {c['T1']} | {c['T2']} | {total} |"
        )

    lines += ["", "## T2 Trigger Breakdown", ""]
    if t2_triggers:
        lines += ["| Trigger | Count |", "| --- | ---: |"]
        for trig, cnt in sorted(t2_triggers.items()):
            lines.append(f"| `{trig}` | {cnt} |")
    else:
        lines.append("None.")

    lines += ["", "## VGPR Spill Regressions", ""]
    if spill_rows:
        lines += [
            "| Op | Arch | Instance | Symbol | Before | After |",
            "| --- | --- | --- | --- | ---: | ---: |",
        ]
        for r in spill_rows:
            lines.append(
                f"| `{r['op']}` | `{r['arch']}` | `{r['instance']}` | `{r['symbol']}` | "
                f"{r['vgpr_spill_before']} | {r['vgpr_spill_after']} |"
            )
    else:
        lines.append("None.")
    lines.append("")
    return "\n".join(lines)


def _split_filter(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    out: set[str] = set()
    for val in values:
        out.update(part.strip() for part in val.split(",") if part.strip())
    return out or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--ledger-csv", type=Path, default=None)
    parser.add_argument("--summary-md", type=Path, default=None)
    parser.add_argument("--ops", action="append", default=None)
    parser.add_argument("--arches", action="append", default=None)
    parser.add_argument(
        "--pinned-exceptions-csv",
        type=Path,
        default=FLYDSL / "tests" / "data" / "sdpa_bwd_pinned_exceptions.csv",
    )
    parser.add_argument(
        "--nondet-csv",
        type=Path,
        default=FLYDSL / "tests" / "data" / "sdpa_bwd_nondeterministic.csv",
    )
    parser.add_argument("--always-disasm", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--fail-on-spill-regression",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)

    if not args.baseline_dir.is_dir():
        print(
            f"flydsl_binary_diff: baseline directory does not exist: {args.baseline_dir}",
            file=sys.stderr,
        )
        return 1
    if not args.candidate_dir.is_dir():
        print(
            f"flydsl_binary_diff: candidate directory does not exist: {args.candidate_dir}",
            file=sys.stderr,
        )
        return 1

    rows = diff_directories(
        args.baseline_dir,
        args.candidate_dir,
        ops=_split_filter(args.ops),
        arches=_split_filter(args.arches),
        pinned_exceptions_csv=args.pinned_exceptions_csv,
        nondet_csv=args.nondet_csv,
        always_disasm=args.always_disasm,
        workers=args.workers,
    )
    if not rows:
        print(
            "flydsl_binary_diff: zero symbols compared",
            file=sys.stderr,
        )
        return 1
    if args.ledger_csv is not None:
        write_ledger_csv(rows, args.ledger_csv)
    if args.summary_md is not None:
        args.summary_md.parent.mkdir(parents=True, exist_ok=True)
        args.summary_md.write_text(render_summary_md(rows), encoding="utf-8")

    structural_errors = sum(int(r["structural_error"]) for r in rows)
    spill_regressions = sum(int(r["spill_regression"]) for r in rows)
    counts = Counter(r["tier"] for r in rows)
    print(
        f"compared {len(rows)} symbol(s): "
        f"T0={counts['T0']} T1={counts['T1']} T2={counts['T2']} "
        f"spill_regressions={spill_regressions} structural_errors={structural_errors}"
    )
    if structural_errors:
        return 1
    if args.fail_on_spill_regression and spill_regressions:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
