# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Golden LLVM-IR stability test for the GDN decode kernel.

Hashes the lowered IR for a fixed set of specs and compares against a recorded
fixture. This catches a class of change nothing else does: a refactor of the
emitter that alters the generated code *without* making it wrong. The numeric
test would still pass, because the kernel is still correct -- just different.

The two checks are complementary, not redundant:

* the numeric test catches a kernel that is **wrong**, but not one that merely
  **changed**;
* this test catches a kernel that **changed**, but says nothing about whether
  either version is correct.

A failure here is not automatically a bug. It is a claim that the emitted code
moved, and it demands an answer: intended, or not? When intended, re-record in
the same change so the diff states it out loud::

    python3 library/tests/test_gdn_decode_golden.py --write

Lowering needs no GPU and no comgr, so this runs anywhere.
"""

from __future__ import annotations

import dataclasses as dc
import hashlib
import json
import sys
from pathlib import Path

_GOLDEN = (
    Path(__file__).resolve().parent / "golden" / "gdn_decode_gfx950_ir_sha256.json"
)
_FLAVORS = ("llvm20", "llvm22", "llvm23")
_ARCH = "gfx950"

# Pin the library root ahead of everything on sys.path so that running this file
# directly does not let tests/dispatch/ shadow the real library/dispatch package.
_LIB_ROOT = str(Path(__file__).resolve().parent.parent)
if sys.path and sys.path[0] != _LIB_ROOT:
    sys.path.insert(0, _LIB_ROOT)


def _cases():
    """case id -> zero-arg builder returning a KernelDef.

    Covers the default spec, the reference path, and every legal registered
    tile, so a change to any selectable configuration is visible.
    """
    from dispatch.gdn import GdnDecodeRequest, dispatch_gdn_decode_all
    from kernels.gfx950.gdn_decode import GdnDecodeSpec, build_gdn_decode

    def build(**overrides):
        spec = dc.replace(GdnDecodeSpec(), **overrides)
        return lambda: build_gdn_decode(spec, arch=_ARCH)

    cases = {
        "default": build(),
        "simple": build(simple=True),
        "no_l2norm": build(use_qk_l2norm=False),
    }
    request = GdnDecodeRequest(batch=16, arch=_ARCH)
    for result in dispatch_gdn_decode_all(request):
        cases[f"registered_{result.candidate.spec_id}"] = (
            lambda spec=result.spec: build_gdn_decode(spec, arch=_ARCH)
        )
    return cases


def _current_flavor():
    from rocke.core.lower_llvm import _resolve_llvm_flavor

    return _resolve_llvm_flavor()


def _sha_for(build, flavor):
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

    llvm = _lower_kernel_to_llvm_python(build(), arch=_ARCH, llvm_flavor=flavor)
    data = llvm.encode("utf-8")
    return hashlib.sha256(data).hexdigest(), len(data)


def _build_doc():
    doc = {"schema": "gdn_decode_gfx950.ir_golden_sha256/v1", "flavors": {}}
    failures = []
    for flavor in _FLAVORS:
        cases = {}
        for cid, build in _cases().items():
            try:
                sha, nbytes = _sha_for(build, flavor)
            except Exception as exc:  # pragma: no cover - diagnostic only
                failures.append(f"{flavor}/{cid}: {exc}")
                continue
            cases[cid] = {"sha256": sha, "bytes": nbytes}
        doc["flavors"][flavor] = {"cases": cases}
    if failures:
        raise RuntimeError(
            "refusing to write golden fixture with lowering failures:\n  "
            + "\n  ".join(failures)
        )
    return doc

def _write_ir_artifacts(
    output_dir: Path, manifest_path: Path, *, compare_dir: Path | None = None
):
    """Write LLVM text and fail if it differs from a preserved baseline."""
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

    flavor = _current_flavor()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    failures = []
    for case_id, build in _cases().items():
        try:
            llvm = _lower_kernel_to_llvm_python(
                build(), arch=_ARCH, llvm_flavor=flavor
            )
            data = llvm.encode("utf-8")
            path = output_dir / f"{case_id}.ll"
            path.write_bytes(data)
            row = {
                "file": path.name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
            if compare_dir is not None:
                baseline = compare_dir / path.name
                if not baseline.exists():
                    failures.append(f"{case_id}: missing baseline {baseline}")
                elif baseline.read_bytes() != data:
                    failures.append(f"{case_id}: LLVM bytes differ")
                else:
                    row["baseline_match"] = True
            rows[case_id] = row
        except Exception as exc:
            failures.append(f"{case_id}: {type(exc).__name__}: {exc}")
    manifest = {
        "schema": "gdn_decode_gfx950.ir_manifest/v1",
        "arch": _ARCH,
        "llvm_flavor": flavor,
        "cases": rows,
        "failures": failures,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if failures:
        raise RuntimeError("IR artifact verification failed:\n  " + "\n  ".join(failures))


def test_gdn_decode_ir_matches_golden():
    import pytest

    if not _GOLDEN.exists():
        pytest.skip("gdn_decode golden fixture missing; generate with --write")
    golden = json.loads(_GOLDEN.read_text())
    flavor = _current_flavor()
    recorded = golden.get("flavors", {}).get(flavor)
    if not recorded:
        pytest.skip(f"no gdn_decode golden recorded for llvm flavor {flavor!r}")
    drift = []
    for cid, build in _cases().items():
        entry = recorded["cases"].get(cid, {})
        want = entry.get("sha256")
        if not want:
            drift.append(f"{cid}: no sha256 recorded ({entry})")
            continue
        got, _ = _sha_for(build, flavor)
        if got != want:
            drift.append(f"{cid}: {want} -> {got}")
    assert not drift, (
        "gdn_decode IR drift vs golden (re-record with --write if intended):\n  "
        + "\n  ".join(drift)
    )


def test_every_shipped_configuration_is_recorded():
    """A new tuned tile must arrive with a golden entry, not silently uncovered."""
    import pytest

    if not _GOLDEN.exists():
        pytest.skip("gdn_decode golden fixture missing; generate with --write")
    golden = json.loads(_GOLDEN.read_text())
    flavor = _current_flavor()
    recorded = golden.get("flavors", {}).get(flavor)
    if not recorded:
        pytest.skip(f"no gdn_decode golden recorded for llvm flavor {flavor!r}")
    missing = sorted(
        cid for cid in _cases() if not recorded["cases"].get(cid, {}).get("sha256")
    )
    assert not missing, f"configurations without a SHA-256: {missing}"


def test_golden_ir_check_rejects_entry_without_sha256(monkeypatch, tmp_path):
    import pytest

    monkeypatch.setattr(sys.modules[__name__], "_cases", lambda: {"default": object()})
    fixture = tmp_path / "gdn_decode_gfx950_ir_sha256.json"
    fixture.write_text(
        json.dumps(
            {
                "flavors": {
                    _current_flavor(): {
                        "cases": {
                            cid: {"error": "synthetic lowering failure"}
                            for cid in _cases()
                        }
                    }
                }
            }
        )
    )
    monkeypatch.setattr(sys.modules[__name__], "_GOLDEN", fixture)

    with pytest.raises(AssertionError, match="no sha256 recorded"):
        test_gdn_decode_ir_matches_golden()


def test_config_coverage_rejects_entry_without_sha256(monkeypatch, tmp_path):
    import pytest

    monkeypatch.setattr(sys.modules[__name__], "_cases", lambda: {"default": object()})
    fixture = tmp_path / "gdn_decode_gfx950_ir_sha256.json"
    fixture.write_text(
        json.dumps(
            {
                "flavors": {
                    _current_flavor(): {
                        "cases": {
                            cid: {"error": "synthetic lowering failure"}
                            for cid in _cases()
                        }
                    }
                }
            }
        )
    )
    monkeypatch.setattr(sys.modules[__name__], "_GOLDEN", fixture)

    with pytest.raises(AssertionError, match="without a SHA-256"):
        test_every_shipped_configuration_is_recorded()


def test_build_doc_refuses_lowering_failure(monkeypatch):
    import pytest

    monkeypatch.setattr(sys.modules[__name__], "_cases", lambda: {"default": object()})

    def fail_lowering(*_):
        raise RuntimeError("synthetic lowering failure")

    monkeypatch.setattr(sys.modules[__name__], "_sha_for", fail_lowering)

    with pytest.raises(RuntimeError, match="refusing to write"):
        _build_doc()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--write-ir-dir", type=Path)
    parser.add_argument("--write-manifest", type=Path)
    parser.add_argument("--compare-ir-dir", type=Path)
    args = parser.parse_args()
    if args.write_ir_dir or args.write_manifest or args.compare_ir_dir:
        if args.write_ir_dir is None or args.write_manifest is None:
            parser.error("--write-ir-dir and --write-manifest are required together")
        _write_ir_artifacts(
            args.write_ir_dir,
            args.write_manifest,
            compare_dir=args.compare_ir_dir,
        )
    elif args.write:
        _GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        _GOLDEN.write_text(json.dumps(_build_doc(), indent=2, sort_keys=True) + "\n")
        print(f"wrote {_GOLDEN}")
    else:
        test_gdn_decode_ir_matches_golden()
        test_every_shipped_configuration_is_recorded()
