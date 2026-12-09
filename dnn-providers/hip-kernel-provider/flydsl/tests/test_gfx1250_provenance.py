# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Consumer-visible compiler-cohort, catalog completeness and ordered ABI failures."""

from __future__ import annotations

import copy
import sys
from dataclasses import replace
from pathlib import Path

import pytest

FLYDSL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLYDSL))
import gen_descriptors as gd  # noqa: E402
from generators import _gfx1250_codeobject, _gfx1250_env  # noqa: E402
from generators import gen_sdpa_gfx1250 as general  # noqa: E402
from generators._codeobject import GeneratorError, arg_records  # noqa: E402
from generators._instances import instances_for  # noqa: E402


def _toolchain() -> dict:
    return {
        "flydsl_version": "0.6.0",
        "compile_target": "gfx1250",
        "aiter_kernels_commit": _gfx1250_env.AITER_KERNELS_COMMIT,
        "rdna_source_commit": _gfx1250_env.RDNA_SOURCE_COMMIT,
        "rocm_version": "10.2.0",
        "flydsl_distribution_metadata_sha256": "a" * 64,
        "flydsl_distribution_inputs_sha256": "b" * 64,
    }


@pytest.mark.parametrize(
    ("op", "arch", "version"),
    [
        ("sdpa_rdna", "gfx12-generic", "0.5.0"),
        ("sdpa_bwd_dq", "gfx11-generic", "0.5.0"),
        ("sdpa_bwd_dq", "gfx1250", "0.3.4"),
        ("sdpa_gfx1250", "gfx1250", "0.3.4"),
    ],
)
def test_a_manifest_cannot_borrow_another_compiler_cohort(
    op: str, arch: str, version: str
) -> None:
    provenance = _toolchain()
    provenance["flydsl_version"] = version
    with pytest.raises(ValueError, match="requires FlyDSL"):
        gd.validate_toolchain(op, arch, provenance, "manifest")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("compile_target", "gfx12-generic", "concrete gfx1250"),
        ("aiter_kernels_commit", "0" * 40, "pinned vendored sources"),
        ("rdna_source_commit", "0" * 40, "pinned vendored sources"),
        ("rocm_version", "unknown", "ROCm SDK provenance"),
        ("rocm_version", " ", "ROCm SDK provenance"),
        ("flydsl_distribution_inputs_sha256", None, "compiler input SHA256"),
        ("flydsl_distribution_metadata_sha256", "unrecorded", "metadata SHA256"),
    ],
)
def test_incomplete_or_relabelled_gfx1250_provenance_is_refused(
    field, value, message
) -> None:
    provenance = _toolchain()
    provenance[field] = value
    with pytest.raises(ValueError, match=message):
        gd.validate_toolchain("sdpa_gfx1250", "gfx1250", provenance, "manifest")


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "changed-feature", "reordered"]
)
def test_partial_or_changed_feature_catalog_cannot_ship(mutation: str) -> None:
    rows = [row.to_record() for row in instances_for("sdpa_gfx1250", "gfx1250")]
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif mutation == "changed-feature":
        rows[0]["knobs"]["has_dropout"] = 1
    else:
        rows[0], rows[1] = rows[1], rows[0]
    manifest = {"op": "sdpa_gfx1250", "arch": "gfx1250", "instances": rows}
    with pytest.raises(ValueError, match="complete ordered instance catalog"):
        gd.validate_gfx1250_catalog(manifest, "manifest")


def test_gfx1250_backward_schedule_key_round_trips_and_pairs_u2() -> None:
    from generators import gen_sdpa_gfx1250_bwd as bwd

    for op in bwd.OPS:
        rows = bwd._rows(op)
        schedules = {spec for _, spec in rows}
        assert len(schedules) == len(rows)
        for _, spec in rows:
            assert bwd.Schedule.parse(spec.key()) == spec
            if spec.u2 in ("dk", "dv"):
                partner = "dv" if spec.u2 == "dk" else "dk"
                assert replace(spec, u2=partner) in schedules
            if spec.kernel in ("dkdv", "dq") and spec.dtype == "bf16":
                assert spec.rne == 1 and ";rne=1" in spec.key()


@pytest.mark.parametrize("policy,width", [(20, 128), (35, 64), (35, 128)])
def test_packed_dq_cannot_reuse_bundled_codegen(policy: int, width: int) -> None:
    from generators import gen_sdpa_gfx1250_bwd as bwd

    op = "sdpa_bwd_dq"
    rows = [
        row.to_record() | {"schedule_spec": spec.key()} for row, spec in bwd._rows(op)
    ]
    pinned = [
        row
        for row in rows
        if row["knobs"].get("gfx1250_long_causal_bshd") == 35
        or (
            row["knobs"]["head_dim"] == 128
            and (
                row["knobs"].get("gfx1250_long_causal_bshd") == 20
                or (
                    row["knobs"].get("gfx1250_long_causal_bshd") == 1
                    and row["knobs"]["causal"] == 1
                )
            )
        )
    ]
    for row in pinned:
        row["device_codegen"] = bwd.DEVICE_CODEGEN_REVISION
    manifest = {
        "op": op,
        "arch": "gfx1250",
        "instances": rows,
        "companions": [{"spec": spec} for spec in bwd.companion_specs(op)],
        "toolchain": {
            "device_codegen": {
                "revision": bwd.DEVICE_CODEGEN_REVISION,
                "inputs_sha256": "b" * 64,
            }
        },
    }
    gd.validate_gfx1250_catalog(manifest, "manifest")
    (plain,) = [
        row
        for row in pinned
        if row["knobs"].get("gfx1250_long_causal_bshd") == policy
        and row["knobs"]["head_dim"] == width
        and not row["knobs"]["causal"]
    ]
    del plain["device_codegen"]
    with pytest.raises(ValueError, match="unexpected device compiler"):
        gd.validate_gfx1250_catalog(manifest, "manifest")


def test_mixed_width_producer_requires_the_qualified_compiler() -> None:
    from generators import gen_sdpa_gfx1250_bwd as bwd

    op = "sdpa_bwd_dkdv"
    rows = [row.to_record() | {"schedule_spec": spec.key()} for row, spec in bwd._rows(op)]
    mixed = {
        row["knobs"]["causal"]: row
        for row in rows
        if row["knobs"].get("gfx1250_long_causal_bshd") == 5
    }
    assert set(mixed) == {0, 1}
    for row in rows:
        if row not in mixed.values() and bwd.uses_pinned_codegen("dkdv", row["knobs"]):
            row["device_codegen"] = bwd.DEVICE_CODEGEN_REVISION
    mixed[1]["device_codegen"] = bwd.DEVICE_CODEGEN_REVISION
    manifest = {
        "op": op,
        "arch": "gfx1250",
        "instances": rows,
        "companions": [{"spec": spec} for spec in bwd.companion_specs(op)],
        "toolchain": {
            "device_codegen": {
                "revision": bwd.DEVICE_CODEGEN_REVISION,
                "inputs_sha256": "b" * 64,
            }
        },
    }
    gd.validate_gfx1250_catalog(manifest, "manifest")
    mixed[0]["device_codegen"] = bwd.DEVICE_CODEGEN_REVISION
    with pytest.raises(ValueError, match="unexpected device compiler"):
        gd.validate_gfx1250_catalog(manifest, "manifest")
    del mixed[0]["device_codegen"]
    del mixed[1]["device_codegen"]
    with pytest.raises(ValueError, match="unexpected device compiler"):
        gd.validate_gfx1250_catalog(manifest, "manifest")


@pytest.mark.parametrize(
    "mutation", ["same-sized-name-swap", "offset", "segment", "grid", "block"]
)
def test_abi_permutation_or_launch_drift_is_refused(mutation: str) -> None:
    row = instances_for("sdpa_gfx1250", "gfx1250")[0].to_record()
    row.update(
        args=arg_records(general._SEMANTIC_ARG_NAMES, general._EXPECTED_SIGNATURE),
        kernarg_segment_size=general._KERNARG_SEGMENT_SIZE,
        block=[general._prefill_block_threads(row["knobs"]), 1, 1],
        grid_rule=general._GRID_RULE,
    )
    elf = {
        "signature": general._EXPECTED_SIGNATURE,
        "kernarg_segment_size": general._KERNARG_SEGMENT_SIZE,
    }
    if mutation == "same-sized-name-swap":
        row["args"][0]["name"], row["args"][1]["name"] = (
            row["args"][1]["name"],
            row["args"][0]["name"],
        )
    elif mutation == "offset":
        row["args"][0]["offset"] = 8
    elif mutation == "segment":
        elf["kernarg_segment_size"] += 8
    elif mutation == "grid":
        row["grid_rule"] = "heads_by_qtiles_by_batch"
    else:
        row["block"][0] *= 2
    with pytest.raises(ValueError, match="ABI|geometry"):
        gd.validate_gfx1250_record("sdpa_gfx1250", row, elf, "object")


def test_rocm_environment_cannot_record_a_different_sdk(
    tmp_path: Path, monkeypatch
) -> None:
    marker = tmp_path / ".info" / "version"
    marker.parent.mkdir()
    marker.write_text("10.2.0\n", encoding="utf-8")
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    monkeypatch.setenv("ROCM_VERSION", "7.2.0")
    with pytest.raises(_gfx1250_env.FlydslEnvError, match="disagrees"):
        _gfx1250_env.rocm_version()


def test_gfx12_elf_header_cannot_hide_behind_gfx1250_metadata(monkeypatch) -> None:
    monkeypatch.setattr(_gfx1250_codeobject, "elf_flags", lambda *_: (0x59, 1))
    with pytest.raises(GeneratorError, match="e_flags"):
        _gfx1250_codeobject.verify_target(
            b"unused", {"targets": "amdgcn-amd-amdhsa-unknown-gfx1250"}, "object"
        )


def test_modified_installed_compiler_cannot_claim_its_wheel_hash(
    tmp_path: Path, monkeypatch
) -> None:
    import base64
    import hashlib
    from types import SimpleNamespace

    compiler = tmp_path / "compiler.py"
    original = b"pinned compiler input\n"
    compiler.write_bytes(original + b"unrecorded modification\n")

    class RecordedFile:
        hash = SimpleNamespace(
            mode="sha256",
            value=base64.urlsafe_b64encode(hashlib.sha256(original).digest())
            .rstrip(b"=")
            .decode(),
        )

        def __str__(self):
            return "flydsl/compiler.py"

    installed = SimpleNamespace(
        version="0.6.0",
        files=[RecordedFile()],
        read_text=lambda _: "Version: 0.6.0\n",
        locate_file=lambda _: compiler,
    )
    monkeypatch.setattr(_gfx1250_env, "assert_flydsl_version", lambda: "0.6.0")
    monkeypatch.setattr(_gfx1250_env, "distribution", lambda _: installed)
    with pytest.raises(
        _gfx1250_env.FlydslEnvError, match="differs from its wheel RECORD"
    ):
        _gfx1250_env.provenance("gfx1250")
