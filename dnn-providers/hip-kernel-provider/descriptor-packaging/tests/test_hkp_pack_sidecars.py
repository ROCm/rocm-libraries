# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests that the packer resolves and carries the model file a trained UHD names."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from hkp_pack.descriptors import (
    _BEHAVIOR_NOTES,
    _GENERIC_TYPES,
    _NUMERICAL_NOTES,
    HkpPackError,
    load_flat_input,
    type_from_filename,
)
from hkp_pack import pipeline as hkp_pipeline
from hkp_pack.pipeline import (
    _assign_uhd_packed_rel_dirs,
    _merge_generic_into_member,
    compile_intermediate,
    pack_arch,
)
from pack_helpers import GENERIC_TARGETS

pytestmark = pytest.mark.quick


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _model_uhd(artifact: str) -> dict:
    return {
        "version": "1.0",
        "id": "133a8b19-8e34-4f74-86d6-b6495a6483f3",
        "name": "Trained heuristic",
        "adapter": "tree_data",
        "features_signature": ["$kernel.tile_m"],
        "features_hash": "sha256:" + "0" * 16,
        "trained_against": {
            "ued": {"id": "699a8b19-8e34-4f74-86d6-b6495a6483f3", "revision": "1.0"},
            "kmd": {"id": "799a8b19-8e34-4f74-86d6-b6495a6483f3", "revision": "1.0"},
            "umd": [],
        },
        "objective": "max",
        "tree_data": {"artifact": artifact},
    }


# Bytes of the custom library the fixtures here write, and the digest a UHD declares.
_LIBRARY_BYTES = b"shared object"
_LIBRARY_HASH = hashlib.sha256(_LIBRARY_BYTES).hexdigest()


def _native_uhd() -> dict:
    return {
        "version": "1.0",
        "id": "233a8b19-8e34-4f74-86d6-b6495a6483f3",
        "name": "Native heuristic",
        "adapter": "native",
        "objective": "max",
        "native": {"symbol": "hipkernel.pointwise.score"},
    }


def _root_with_model_uhd(tmp_path: Path, artifact: str = "model.bin") -> Path:
    """A minimal root: one model UHD and the artifact it names."""
    root = tmp_path / "src"
    _write_json(root / "pack" / "heuristic.uhd.json", _model_uhd(artifact))
    path = root / "pack" / "model.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"HGBM-stub")
    return root


class TestResolution:
    def test_the_named_artifact_becomes_a_sidecar(self, tmp_path: Path):
        flat = load_flat_input(
            _root_with_model_uhd(tmp_path), GENERIC_TARGETS, log=lambda *_: None
        )

        (uhd,) = [d for d in flat.descriptors if d.type == "uhd"]
        (sidecar,) = uhd.sidecars
        assert sidecar.name == "model.bin"
        assert sidecar.rel_dir == Path("pack")
        assert sidecar.source.read_bytes() == b"HGBM-stub"

    def test_a_native_uhd_names_a_symbol_not_a_file(self, tmp_path: Path):
        root = tmp_path / "src"
        _write_json(root / "pack" / "native.uhd.json", _native_uhd())

        flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

        (uhd,) = [d for d in flat.descriptors if d.type == "uhd"]
        assert uhd.sidecars == []

    def test_a_native_uhd_carries_nothing_from_its_folder(self, tmp_path: Path):
        root = tmp_path / "src"
        _write_json(root / "pack" / "native.uhd.json", _native_uhd())
        (root / "pack" / "unrelated.bin").write_bytes(b"not mine")

        flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

        (uhd,) = [d for d in flat.descriptors if d.type == "uhd"]
        assert uhd.sidecars == []

    def test_an_unnamed_file_beside_a_model_uhd_is_not_carried(self, tmp_path: Path):
        """Only the named file travels, not training data or notes beside it."""
        root = _root_with_model_uhd(tmp_path)
        (root / "pack" / "training_data.csv").write_text("a,b\n1,2\n", encoding="utf-8")

        flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

        (uhd,) = [d for d in flat.descriptors if d.type == "uhd"]
        assert [s.name for s in uhd.sidecars] == ["model.bin"]

    def test_the_artifact_resolves_relative_to_its_own_descriptor(self, tmp_path: Path):
        """No root-relative fallback: a typo must not bind to a same-named file."""
        root = _root_with_model_uhd(tmp_path)
        (root / "model.bin").write_bytes(b"decoy")
        (root / "pack" / "model.bin").write_bytes(b"correct")

        flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

        (uhd,) = [d for d in flat.descriptors if d.type == "uhd"]
        assert uhd.sidecars[0].source.read_bytes() == b"correct"

    def test_an_artifact_in_a_subdirectory_keeps_its_authored_position(
        self, tmp_path: Path
    ):
        """`models/x` keeps its relative position so the path still resolves."""
        root = tmp_path / "src"
        _write_json(
            root / "rocKE" / "attn" / "heuristic.uhd.json",
            _model_uhd("models/model.bin"),
        )
        model = root / "rocKE" / "attn" / "models" / "model.bin"
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(b"nested")

        flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

        (uhd,) = [d for d in flat.descriptors if d.type == "uhd"]
        (sidecar,) = uhd.sidecars
        assert sidecar.rel_dir == Path("rocKE/attn/models")
        assert sidecar.name == "model.bin"

    def test_a_symlinked_artifact_is_staged_under_its_authored_name(
        self, tmp_path: Path
    ):
        """The runtime opens the name the UHD spells, not the link's target."""
        root = tmp_path / "src"
        _write_json(root / "pack" / "heuristic.uhd.json", _model_uhd("model.bin"))
        real = root / "pack" / "store" / "real.bin"
        real.parent.mkdir(parents=True)
        real.write_bytes(b"linked")
        try:
            (root / "pack" / "model.bin").symlink_to(Path("store") / "real.bin")
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"cannot create a symlink here: {exc}")
        flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)
        inter_dir = tmp_path / "inter" / "gfx942"

        compile_intermediate(
            flat,
            root,
            "gfx942",
            hip_compiler=None,
            hip_path=None,
            device_lib_path=None,
            inter_arch_dir=inter_dir,
            log=lambda *_: None,
        )

        assert (inter_dir / "pack" / "model.bin").read_bytes() == b"linked"
        assert not (inter_dir / "pack" / "store" / "real.bin").exists()


_POINTER = (
    "outs:\n- md5: 0123456789abcdef0123456789abcdef\n  size: 9\n  path: model.bin\n"
)


def _root_with_unpulled_model(
    tmp_path: Path, artifact: str = "model.bin", pointer: bool = True
) -> Path:
    """A model UHD whose model file was never pulled; its `.dvc` pointer is in git."""
    root = tmp_path / "src"
    _write_json(root / "pack" / "heuristic.uhd.json", _model_uhd(artifact))
    if pointer:
        pointer_path = root / "pack" / (artifact + ".dvc")
        pointer_path.parent.mkdir(parents=True, exist_ok=True)
        pointer_path.write_text(_POINTER, encoding="utf-8")
    return root


class TestUnpulledModel:
    """A model file that `dvc pull` never fetched leaves its UHD out, not the pack
    failing; a release build that sets REQUIRE_DVC_DESCRIPTORS still fails."""

    def test_an_absent_model_with_a_pointer_leaves_its_uhd_out_with_a_warning(
        self, tmp_path: Path
    ):
        root = _root_with_unpulled_model(tmp_path)
        logs: list[str] = []

        flat = load_flat_input(root, GENERIC_TARGETS, log=logs.append)

        assert [d for d in flat.descriptors if d.type == "uhd"] == []
        assert flat.sidecars_for(flat.descriptors) == []
        (warning,) = [m for m in logs if m.startswith("warning:")]
        assert "heuristic.uhd.json" in warning
        assert str(root / "pack" / "model.bin.dvc") in warning
        assert "dvc pull -r ingestor" in warning

    def test_the_pointer_of_a_nested_model_is_the_one_beside_that_model(
        self, tmp_path: Path
    ):
        root = _root_with_unpulled_model(tmp_path, "models/model.bin")
        logs: list[str] = []

        flat = load_flat_input(root, GENERIC_TARGETS, log=logs.append)

        assert [d for d in flat.descriptors if d.type == "uhd"] == []
        assert any(str(root / "pack" / "models" / "model.bin.dvc") in m for m in logs)

    def test_strict_dvc_makes_an_absent_model_with_a_pointer_an_error(
        self, tmp_path: Path
    ):
        root = _root_with_unpulled_model(tmp_path)

        with pytest.raises(HkpPackError, match="payload source not found") as caught:
            load_flat_input(
                root, GENERIC_TARGETS, log=lambda *_: None, require_dvc=True
            )

        assert "dvc pull -r ingestor" in str(caught.value)

    def test_an_absent_model_without_a_pointer_is_an_error_even_when_not_strict(
        self, tmp_path: Path
    ):
        """A missing file nothing tracks is a typo, not an un-pulled build."""
        root = _root_with_unpulled_model(tmp_path, pointer=False)
        # A pointer for some other file does not excuse this one.
        (root / "pack" / "other.bin.dvc").write_text(_POINTER, encoding="utf-8")

        with pytest.raises(HkpPackError, match="payload source not found"):
            load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

    @pytest.mark.parametrize("strict", [False, True])
    def test_a_present_model_ships_unchanged_pointer_or_not(
        self, tmp_path: Path, strict: bool
    ):
        root = _root_with_unpulled_model(tmp_path)
        (root / "pack" / "model.bin").write_bytes(b"HGBM-stub")
        logs: list[str] = []

        flat = load_flat_input(
            root, GENERIC_TARGETS, log=logs.append, require_dvc=strict
        )

        (uhd,) = [d for d in flat.descriptors if d.type == "uhd"]
        (sidecar,) = uhd.sidecars
        assert sidecar.source.read_bytes() == b"HGBM-stub"
        assert not any(m.startswith("warning:") for m in logs)

    def test_a_ued_naming_the_left_out_model_still_loads(
        self, tmp_path: Path, main_fixture: Path
    ):
        """The packer validates the dropped UHD with the UED that names it, then
        ships the UED with a dangling id, which the loader reads as the role off
        (RFC 0020 §13.2). Every other UHD of the root still ships."""
        root = _root_with_roles(
            tmp_path, main_fixture, predict_engine={"gfx942": _TFLOPS_ID}
        )
        model = _model_uhd("model.bin")
        model["id"] = _TFLOPS_ID
        model["score"] = {"metric": "tflops", "calibrated": True}
        _write_json(root / f"model_{_TFLOPS_ID[:3]}.uhd.json", model)
        (root / "model.bin.dvc").write_text(_POINTER, encoding="utf-8")

        flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

        shipped = {d.id for d in flat.by_type("uhd")}
        assert _TFLOPS_ID not in shipped
        assert {_TIME_ID, _OTHER_TFLOPS_ID, _ORDERING_ID} <= shipped
        ued = next(
            d for d in flat.by_type("ued") if d.path.name == "pointwise.ued.json"
        )
        assert ued.doc["predict_engine"] == {"gfx942": _TFLOPS_ID}


class TestRejection:
    def test_missing_artifact_is_an_error_not_a_warning(self, tmp_path: Path):
        """Do not package a model whose named bytes are missing."""
        root = tmp_path / "src"
        _write_json(root / "pack" / "heuristic.uhd.json", _model_uhd("absent.bin"))

        with pytest.raises(HkpPackError, match="payload source not found"):
            load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

    def test_an_adapter_that_reads_a_model_must_name_one(self, tmp_path: Path):
        root = tmp_path / "src"
        doc = _model_uhd("model.bin")
        del doc["tree_data"]
        _write_json(root / "pack" / "heuristic.uhd.json", doc)

        with pytest.raises(HkpPackError, match="exactly one body"):
            load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

    def test_artifact_outside_the_descriptor_directory_is_rejected(
        self, tmp_path: Path
    ):
        """Mirrors UhdParser: a model ships inside its descriptor's own directory,
        even when the file it names is elsewhere in the source tree."""
        root = tmp_path / "src"
        _write_json(
            root / "pack" / "heuristic.uhd.json", _model_uhd("../shared/model.bin")
        )
        (root / "shared").mkdir(parents=True)
        (root / "shared" / "model.bin").write_bytes(b"shared")

        with pytest.raises(HkpPackError, match="inside the descriptor's directory"):
            load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

    def test_escape_is_checked_before_existence(self, tmp_path: Path):
        root = tmp_path / "src"
        _write_json(
            root / "pack" / "heuristic.uhd.json", _model_uhd("../../nowhere.bin")
        )

        with pytest.raises(HkpPackError, match="inside the descriptor's directory"):
            load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

    def test_an_embedded_nul_is_a_packing_error(self, tmp_path: Path):
        root = tmp_path / "src"
        _write_json(root / "pack" / "heuristic.uhd.json", _model_uhd("model\0.bin"))

        with pytest.raises(HkpPackError):
            load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

    def test_symlink_to_another_descriptor_folder_is_rejected(self, tmp_path: Path):
        root = tmp_path / "src"
        _write_json(root / "pack" / "heuristic.uhd.json", _model_uhd("model.bin"))
        target = root / "pack-sibling" / "model.bin"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"outside descriptor directory")
        try:
            (root / "pack" / "model.bin").symlink_to(target)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"cannot create a symlink here: {exc}")
        with pytest.raises(HkpPackError):
            load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

    @pytest.mark.parametrize("folder", ["kpack", "KPack"])
    def test_an_artifact_under_the_archive_folder_is_rejected(
        self, tmp_path: Path, folder: str
    ):
        """`kpack/` is where the per-arch archive is written."""
        root = tmp_path / "src"
        _write_json(root / "heuristic.uhd.json", _model_uhd(f"{folder}/model.bin"))
        (root / folder).mkdir(parents=True)
        (root / folder / "model.bin").write_bytes(b"model")

        with pytest.raises(HkpPackError, match="reserved"):
            load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

    @pytest.mark.parametrize("folder", ["h", "H"])
    def test_a_descriptor_under_the_short_uhd_folder_is_rejected(
        self, tmp_path: Path, folder: str
    ):
        """`h/` is reserved case-insensitively for flattened UHDs."""
        root = tmp_path / "src"
        _write_json(root / folder / "native.uhd.json", _native_uhd())

        with pytest.raises(HkpPackError, match="reserved"):
            load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

    @pytest.mark.parametrize("payload", ["h/model.bin", "H/model.bin", "h", "H"])
    def test_an_artifact_under_the_short_uhd_folder_is_rejected(
        self, tmp_path: Path, payload: str
    ):
        """`h/` and bare `h` sidecars are reserved case-insensitively."""
        root = tmp_path / "src"
        _write_json(root / "heuristic.uhd.json", _model_uhd(payload))
        target = root / payload
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"model")

        with pytest.raises(HkpPackError, match="reserved"):
            load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


class TestIntermediateStaging:
    """compile_intermediate mirrors the authored tree before anything is pruned."""

    def test_sidecar_is_mirrored_into_the_intermediate_tree(self, tmp_path: Path):
        root = _root_with_model_uhd(tmp_path)
        flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)
        inter_dir = tmp_path / "inter" / "gfx942"

        compile_intermediate(
            flat,
            root,
            "gfx942",
            hip_compiler=None,
            hip_path=None,
            device_lib_path=None,
            inter_arch_dir=inter_dir,
            log=lambda *_: None,
        )

        assert (inter_dir / "pack" / "heuristic.uhd.json").is_file()
        staged = inter_dir / "pack" / "model.bin"
        assert staged.is_file(), "the artifact the UHD names must ride with it"
        assert staged.read_bytes() == b"HGBM-stub"

    def test_sidecar_keeps_its_authored_subpath(self, tmp_path: Path):
        root = tmp_path / "src"
        _write_json(
            root / "rocKE" / "attn" / "heuristic.uhd.json",
            _model_uhd("models/model.bin"),
        )
        nested = root / "rocKE" / "attn" / "models" / "model.bin"
        nested.parent.mkdir(parents=True, exist_ok=True)
        nested.write_bytes(b"nested")
        flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)
        inter_dir = tmp_path / "inter" / "gfx942"

        compile_intermediate(
            flat,
            root,
            "gfx942",
            hip_compiler=None,
            hip_path=None,
            device_lib_path=None,
            inter_arch_dir=inter_dir,
            log=lambda *_: None,
        )

        staged = inter_dir / "rocKE" / "attn" / "models" / "model.bin"
        assert staged.read_bytes() == b"nested"
        assert not (inter_dir / "rocKE" / "attn" / "model.bin").exists()


@pytest.mark.parametrize(
    "missing, message",
    [
        ("objective", "missing required field 'objective'"),
        ("features_signature", "missing required field 'features_signature'"),
        ("features_hash", "missing required field 'features_hash'"),
        ("trained_against", "missing required field 'trained_against'"),
        ("tree_data", "exactly one body"),
    ],
)
def test_feature_models_require_complete_headers_before_packaging(
    tmp_path, missing, message
):
    root = _root_with_model_uhd(tmp_path)
    doc = _model_uhd("model.bin")
    del doc[missing]
    _write_json(root / "pack" / "heuristic.uhd.json", doc)
    with pytest.raises(HkpPackError, match=message):
        load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


def test_custom_library_uses_library_and_carries_the_shared_object(tmp_path):
    root = tmp_path / "src"
    doc = _native_uhd()
    del doc["native"]
    doc["adapter"] = "custom_library"
    doc["custom_library"] = {
        "library": "lib/model.so",
        "symbol": "score",
        "hash": _LIBRARY_HASH,
    }
    _write_json(root / "custom.uhd.json", doc)
    (root / "lib").mkdir()
    (root / "lib" / "model.so").write_bytes(b"shared object")
    flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)
    assert flat.descriptors[0].sidecars[0].source.read_bytes() == b"shared object"
    doc["custom_library"]["artifact"] = doc["custom_library"].pop("library")
    _write_json(root / "custom.uhd.json", doc)
    with pytest.raises(HkpPackError, match="unknown fields"):
        load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


def test_explicit_semantic_revision_does_not_change_format_admission(tmp_path):
    root = tmp_path / "src"
    _write_json(
        root / "metadata.kmd.json",
        {
            "version": "1.0",
            "revision": "12.34",
            "id": "799a8b19-8e34-4f74-86d6-b6495a6483f3",
            "name": "metadata",
            "fields": [{"name": "block_size", "type": "int"}],
        },
    )
    flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)
    assert flat.descriptors[0].doc["revision"] == "12.34"
    doc = _native_uhd()
    doc["version"] = "2.0"
    _write_json(root / "native.uhd.json", doc)
    with pytest.raises(HkpPackError, match="unsupported file-format version"):
        load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


_UHD_SCHEMA = "projects/hipdnn/plugin_sdk/schemas/uhd.schema.json"


def _repo_root() -> Path | None:
    """The monorepo checkout holding the schema, or None outside one."""
    return next(
        (
            parent
            for parent in Path(__file__).resolve().parents
            if (parent / _UHD_SCHEMA).is_file()
        ),
        None,
    )


def _canonical_uhd_validator():
    """The published schema, which the runtime loader (UhdParser.hpp) mirrors."""
    jsonschema = pytest.importorskip("jsonschema")
    root = _repo_root()
    if root is None:
        pytest.skip(f"{_UHD_SCHEMA} is not in this checkout")
    return jsonschema.Draft7Validator(
        json.loads((root / _UHD_SCHEMA).read_text(encoding="utf-8"))
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "valid",
        "missing_objective",
        "missing_provenance",
        "string_dependencies",
        "wrong_body",
        "two_bodies",
        "derived_header",
        "bare_feature",
        "empty_feature",
        "invalid_hash",
        "unknown_header",
        "format_1_1",
        "unsupported_format",
        "tflops_metric",
        "time_metric",
        "units_field",
        "unregistered_metric",
        "calibrated_without_metric",
        "metric_objective_mismatch",
        "feature_semantics",
        "feature_semantics_zero",
        "feature_semantics_text",
        "unsupported_transform",
        "uppercase_ids",
        "linear_data",
        "linear_data_max_objective",
        "linear_data_metric",
        "linear_data_transform",
        "mlp_data",
        "mlp_data_time",
        "mlp_data_without_metric",
        "mlp_data_transform",
        "mlp_data_without_transform",
        "mlp_data_without_signature",
    ],
)
def test_packaging_and_canonical_schema_agree_on_uhd_headers(tmp_path, mutation):
    validator = _canonical_uhd_validator()
    doc = _model_uhd("model.bin")
    valid = mutation in (
        "valid",
        "format_1_1",
        "tflops_metric",
        "time_metric",
        "feature_semantics",
        "uppercase_ids",
        "linear_data",
        "mlp_data",
        "mlp_data_time",
    )
    if mutation.startswith("linear_data"):
        # RFC 0019 §7.5: a log slowdown, lower is better, in no registered unit.
        doc["adapter"] = "linear_data"
        doc["linear_data"] = doc.pop("tree_data")
        doc["objective"] = "min"
    if mutation.startswith("mlp_data"):
        # RFC 0019 §7.6: the log of the registered metric the artifact names.
        doc["adapter"] = "mlp_data"
        doc["mlp_data"] = doc.pop("tree_data")
        doc["score"] = {"metric": "tflops", "transform": "log"}
    if mutation == "missing_objective":
        del doc["objective"]
    elif mutation == "missing_provenance":
        del doc["trained_against"]
    elif mutation == "string_dependencies":
        doc["trained_against"] = {"ued": "1.0", "kmd": "1.0", "umd": "1.0"}
    elif mutation == "wrong_body":
        doc["table"] = doc.pop("tree_data")
    elif mutation == "two_bodies":
        doc["native"] = {"symbol": "score"}
    elif mutation == "derived_header":
        doc["derived"] = {"tiles": {"ceil_div": [100, "$kernel.tile_m"]}}
    elif mutation == "bare_feature":
        doc["features_signature"] = ["kernel.tile_m"]
    elif mutation == "empty_feature":
        doc["features_signature"] = []
    elif mutation == "invalid_hash":
        doc["features_hash"] = "sha256:not-hex"
    elif mutation == "unknown_header":
        doc["unknown"] = True
    elif mutation == "format_1_1":
        doc["version"] = "1.1"
    elif mutation == "unsupported_format":
        doc["version"] = "1.3"
    elif mutation == "tflops_metric":
        doc["score"] = {"metric": "tflops", "calibrated": True, "transform": "log1p"}
    elif mutation == "time_metric":
        # RFC 0019 §4.4: the time metric requires objective `min`.
        doc["objective"] = "min"
        doc["score"] = {"metric": "time", "calibrated": True}
    elif mutation == "units_field":
        doc["score"] = {"units": "tflops", "calibrated": True}
    elif mutation == "unregistered_metric":
        doc["score"] = {"metric": "bandwidth"}
    elif mutation == "calibrated_without_metric":
        doc["score"] = {"calibrated": True}
    elif mutation == "metric_objective_mismatch":
        doc["score"] = {"metric": "time"}
    elif mutation == "feature_semantics":
        doc["trained_against"]["feature_semantics_revision"] = 2
    elif mutation == "feature_semantics_zero":
        doc["trained_against"]["feature_semantics_revision"] = 0
    elif mutation == "feature_semantics_text":
        doc["trained_against"]["feature_semantics_revision"] = "1"
    elif mutation == "unsupported_transform":
        doc["score"] = {"transform": "softplus"}
    elif mutation == "linear_data_max_objective":
        doc["objective"] = "max"
    elif mutation == "linear_data_metric":
        doc["score"] = {"metric": "time"}
    elif mutation == "linear_data_transform":
        doc["score"] = {"transform": "log1p"}
    elif mutation == "mlp_data_time":
        doc["objective"] = "min"
        doc["score"] = {"metric": "time", "calibrated": True, "transform": "log"}
    elif mutation == "mlp_data_without_metric":
        del doc["score"]["metric"]
    elif mutation == "mlp_data_transform":
        doc["score"]["transform"] = "log1p"
    elif mutation == "mlp_data_without_transform":
        del doc["score"]["transform"]
    elif mutation == "mlp_data_without_signature":
        del doc["features_signature"]
    elif mutation == "uppercase_ids":
        doc["id"] = doc["id"].upper()
        doc["trained_against"]["ued"]["id"] = doc["trained_against"]["ued"][
            "id"
        ].upper()
    root = tmp_path / "src"
    _write_json(root / "heuristic.uhd.json", doc)
    (root / "model.bin").write_bytes(b"artifact")
    assert validator.is_valid(doc) == valid
    if valid:
        flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)
        assert flat.descriptors[0].sidecars[0].source.read_bytes() == b"artifact"
    else:
        with pytest.raises(HkpPackError):
            load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


_SLOT_CORPUS_PATH = (
    "projects/hipdnn/plugin_sdk/tests/ingestor/uhd/fixtures/conformance/"
    "trained_against_slots.json"
)
_ROOT = _repo_root()
_SLOT_CORPUS = (
    json.loads((_ROOT / _SLOT_CORPUS_PATH).read_text(encoding="utf-8"))
    if _ROOT
    else {"bases": {}, "rows": []}
)


def _patched(base: dict, patch: list) -> dict:
    """@p base with the RFC 6902 add/replace/remove steps of @p patch applied."""
    doc = copy.deepcopy(base)
    for step in patch:
        *parents, leaf = step["path"].split("/")[1:]
        node = doc
        for token in parents:
            node = node[int(token) if isinstance(node, list) else token]
        if isinstance(node, list):
            leaf = len(node) if leaf == "-" else int(leaf)
        if step["op"] == "remove":
            del node[leaf]
        elif step["op"] == "add" and isinstance(node, list):
            node.insert(leaf, step["value"])
        else:
            node[leaf] = step["value"]
    return doc


@pytest.mark.parametrize("row", _SLOT_CORPUS["rows"], ids=lambda row: row["name"])
def test_packaging_and_canonical_schema_agree_on_slot_provenance(tmp_path, row):
    """The `trained_against` header grammar of RFC 0021 §9, from the corpus the runtime
    parser and `uhd_gen` also run."""
    validator = _canonical_uhd_validator()
    patched = _patched(_SLOT_CORPUS["bases"][row["base"]], row["patch"])
    doc = _model_uhd("model.bin")
    doc["version"] = patched["version"]
    doc["trained_against"] = patched["trained_against"]
    valid = not row.get("reject")
    skipped = row.get("skip", [])
    root = tmp_path / "src"
    _write_json(root / "heuristic.uhd.json", doc)
    (root / "model.bin").write_bytes(b"artifact")
    if "schema" not in skipped:
        assert validator.is_valid(doc) == valid
    if "packer" in skipped:
        return
    if valid:
        flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)
        assert flat.descriptors[0].sidecars[0].source.read_bytes() == b"artifact"
    else:
        with pytest.raises(HkpPackError):
            load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


def _load_uhd(root: Path, doc: dict):
    """Pack-load a root holding @p doc and every artifact the fixtures here name."""
    _write_json(root / "heuristic.uhd.json", doc)
    (root / "model.bin").write_bytes(b"artifact")
    (root / "lib").mkdir(exist_ok=True)
    (root / "lib" / "model.so").write_bytes(_LIBRARY_BYTES)
    return load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


def test_schema_and_packaging_admit_the_extension_namespaces_the_loader_ignores(
    tmp_path,
):
    """RFC 0019 §4.1: `x-` and `_` keys are legal at every level, `provenance` at
    the root."""
    validator = _canonical_uhd_validator()
    doc = _model_uhd("model.bin")
    doc["x-trained-by"] = "uhd_gen 3.2"
    doc["_internal"] = {"ticket": "TICKET-0"}
    doc["provenance"] = {"dataset": "nightly", "rows": 4096}
    doc["score"] = {"metric": "tflops", "x-sampler": "sobol"}
    doc["trained_against"]["_run"] = 17
    doc["trained_against"]["ued"]["x-source"] = "nightly"
    doc["tree_data"]["x-bytes"] = 2048

    assert validator.is_valid(doc), [
        error.message for error in validator.iter_errors(doc)
    ]
    _load_uhd(tmp_path / "src", doc)

    # Any other unknown name is still refused, at the root and nested alike.
    stray_root = _model_uhd("model.bin")
    stray_root["notes"] = "not an extension key"
    stray_nested = _model_uhd("model.bin")
    stray_nested["tree_data"]["bytes"] = 2048
    for index, stray in enumerate((stray_root, stray_nested)):
        assert not validator.is_valid(stray)
        with pytest.raises(HkpPackError, match="unknown fields"):
            _load_uhd(tmp_path / f"stray{index}", stray)


def test_every_in_tree_uhd_conforms_to_the_canonical_schema():
    validator = _canonical_uhd_validator()
    root = _repo_root()
    paths = sorted(
        path
        for tree in ("projects/hipdnn", "dnn-providers")
        for path in (root / tree).rglob("*.uhd.json")
    )
    # A wrong root would make the check vacuous.
    assert paths
    errors = {
        str(path.relative_to(root)): [
            error.message
            for error in validator.iter_errors(
                json.loads(path.read_text(encoding="utf-8"))
            )
        ]
        for path in paths
    }
    assert not {path: found for path, found in errors.items() if found}


def _custom_library_uhd() -> dict:
    doc = _native_uhd()
    del doc["native"]
    doc["adapter"] = "custom_library"
    doc["custom_library"] = {
        "library": "lib/model.so",
        "symbol": "score",
        "hash": _LIBRARY_HASH,
        "config": {},
    }
    return doc


def _bounded_uhd() -> dict:
    """A model UHD sitting exactly on the parser's int32 code and revision bounds."""
    doc = _model_uhd("model.bin")
    doc["features_signature"] = ["$kernel.layout"]
    doc["categorical_encoding"] = {
        "$kernel.layout": {"nhwc": -(2**31), "nchw": 2**31 - 1}
    }
    doc["trained_against"]["kmd"]["revision"] = "999999999.999999999"
    doc["trained_against"]["feature_semantics_revision"] = 2**63 - 1
    doc["provenance"] = {"dataset": "nightly"}
    return doc


def _set(*path_and_value):
    """A mutation assigning the last argument at the key path given by the others."""
    *path, key, value = path_and_value

    def mutate(doc: dict) -> None:
        target = doc
        for step in path:
            target = target[step]
        target[key] = value

    return mutate


def _delete(*path):
    """A mutation removing the key at @p path."""
    *parents, key = path

    def mutate(doc: dict) -> None:
        target = doc
        for step in parents:
            target = target[step]
        del target[key]

    return mutate


@pytest.mark.parametrize(
    "build, mutate",
    [
        pytest.param(
            _custom_library_uhd,
            _set("custom_library", "config", {"threads": 4}),
            id="custom_library_config_not_empty",
        ),
        pytest.param(
            _bounded_uhd,
            _set("categorical_encoding", "kernel.dtype", {"fp16": 0}),
            id="categorical_field_not_a_reference",
        ),
        pytest.param(
            _bounded_uhd,
            _set("categorical_encoding", "$kernel.layout", "chwn", 2**31),
            id="categorical_code_above_int32",
        ),
        pytest.param(
            _bounded_uhd,
            _set("categorical_encoding", "$kernel.layout", "chwn", -(2**31) - 1),
            id="categorical_code_below_int32",
        ),
        pytest.param(
            _bounded_uhd,
            _set("trained_against", "ued", "revision", "1000000000.0"),
            id="revision_major_over_nine_digits",
        ),
        pytest.param(
            _bounded_uhd,
            _set("trained_against", "ued", "revision", "1.1000000000"),
            id="revision_minor_over_nine_digits",
        ),
        pytest.param(
            _bounded_uhd,
            _set("trained_against", "feature_semantics_revision", 2**63),
            id="feature_semantics_revision_over_int64",
        ),
        pytest.param(
            _bounded_uhd,
            _set("trained_against", "provenance", {"dataset": "nightly"}),
            id="provenance_below_the_root",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "provenance", {"dataset": "nightly"}),
            id="provenance_in_the_body",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "hash", _LIBRARY_HASH + "\n"),
            id="hash_trailing_newline",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "hash", _LIBRARY_HASH.upper()),
            id="hash_uppercase",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "hash", "sha256:" + _LIBRARY_HASH),
            id="hash_prefixed",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "hash", _LIBRARY_HASH[:63]),
            id="hash_63_digits",
        ),
        pytest.param(
            _custom_library_uhd,
            _delete("custom_library", "hash"),
            id="custom_library_without_hash",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "artifact", "/models/model.bin"),
            id="artifact_absolute",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "artifact", "C:\\models\\model.bin"),
            id="artifact_drive_letter",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "artifact", "\\\\server\\share\\model.bin"),
            id="artifact_unc",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "artifact", "../model.bin"),
            id="artifact_parent",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "artifact", "a/../../model.bin"),
            id="artifact_escapes_after_normalising",
        ),
        pytest.param(
            _custom_library_uhd,
            _set("custom_library", "library", "../lib/model.so"),
            id="library_parent",
        ),
        pytest.param(
            _custom_library_uhd,
            _set("custom_library", "library", r"a\b/../../outside.so"),
            id="library_mixed_separator_escape",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "artifact", r"models\model.bin"),
            id="artifact_nonportable_separator",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "artifact", "scratch/../models/model.bin"),
            id="artifact_parent_segment",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "artifact", "model\0.bin"),
            id="artifact_nul",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "artifact", "model.bin:stream"),
            id="artifact_alternate_stream",
        ),
        pytest.param(
            _bounded_uhd,
            _set("tree_data", "artifact", "models/."),
            id="artifact_names_directory",
        ),
    ],
)
def test_schema_and_packaging_refuse_what_the_runtime_parser_refuses(
    tmp_path, build, mutate
):
    validator = _canonical_uhd_validator()
    doc = build()
    assert validator.is_valid(doc), [
        error.message for error in validator.iter_errors(doc)
    ]
    _load_uhd(tmp_path / "control", doc)
    mutate(doc)
    assert not validator.is_valid(doc)
    with pytest.raises(HkpPackError):
        _load_uhd(tmp_path / "mutated", doc)


def test_schema_and_packaging_admit_a_hashed_model_in_a_subdirectory(tmp_path):
    """The control for the path and hash refusals: a file below the descriptor's
    directory, declared by its 64-digit SHA-256, is admitted by both."""
    validator = _canonical_uhd_validator()
    doc = _model_uhd("models/model.bin")
    doc["tree_data"]["hash"] = hashlib.sha256(b"nested").hexdigest()
    assert validator.is_valid(doc), [
        error.message for error in validator.iter_errors(doc)
    ]
    root = tmp_path / "src"
    _write_json(root / "heuristic.uhd.json", doc)
    (root / "models").mkdir(parents=True)
    (root / "models" / "model.bin").write_bytes(b"nested")
    flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)
    (sidecar,) = flat.descriptors[0].sidecars
    assert (sidecar.rel_dir, sidecar.name) == (Path("models"), "model.bin")


def test_packaging_refuses_an_adapter_the_loader_cannot_build(tmp_path):
    """uhdAdapterFromString refuses `onnx`, which UhdParser and the schema parse."""
    doc = _model_uhd("model.bin")
    doc["adapter"] = "onnx"
    doc["onnx"] = doc.pop("tree_data")
    with pytest.raises(HkpPackError, match="'onnx'"):
        _load_uhd(tmp_path / "src", doc)


def _static_order_uhd(body: dict) -> dict:
    doc = _native_uhd()
    doc["adapter"] = "static_order"
    del doc["native"]
    doc["static_order"] = body
    return doc


def test_packaging_refuses_static_order_criteria(tmp_path):
    """static_order takes no parameters; UhdParser refuses a declared `order`."""
    root = tmp_path / "src"
    _write_json(root / "order.uhd.json", _static_order_uhd({}))
    load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)
    _write_json(
        root / "order.uhd.json", _static_order_uhd({"order": ["priority", "id"]})
    )
    with pytest.raises(HkpPackError, match="static_order.order is not supported"):
        load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


def test_schema_refuses_static_order_criteria():
    validator = _canonical_uhd_validator()
    empty = _static_order_uhd({"x-note": "extension keys stay legal"})
    assert validator.is_valid(empty), [
        error.message for error in validator.iter_errors(empty)
    ]
    assert not validator.is_valid(_static_order_uhd({"order": ["priority", "id"]}))


def test_schema_ties_the_objective_to_the_score_metric():
    """RFC 0019 §4.4: a metric fixes `objective`; with no metric, either is legal."""
    validator = _canonical_uhd_validator()
    doc = _model_uhd("model.bin")
    doc["score"] = {"metric": "tflops", "calibrated": True}

    doc["objective"] = "max"
    assert validator.is_valid(doc), [
        error.message for error in validator.iter_errors(doc)
    ]
    doc["objective"] = "min"
    assert not validator.is_valid(doc)

    doc["score"] = {"metric": "time", "calibrated": False}
    assert validator.is_valid(doc), [
        error.message for error in validator.iter_errors(doc)
    ]
    doc["objective"] = "max"
    assert not validator.is_valid(doc)

    doc["score"] = {"calibrated": False}
    assert validator.is_valid(doc), [
        error.message for error in validator.iter_errors(doc)
    ]
    doc["objective"] = "min"
    assert validator.is_valid(doc), [
        error.message for error in validator.iter_errors(doc)
    ]


def test_schema_requires_the_signature_a_categorical_encoding_encodes():
    """RFC 0019 §4.1: a `categorical_encoding` requires a `features_signature`."""
    validator = _canonical_uhd_validator()
    doc = _native_uhd()
    doc["categorical_encoding"] = {"$kernel.layout": {"nhwc": 0, "nchw": 1}}
    assert not validator.is_valid(doc)

    doc["features_signature"] = ["$kernel.layout"]
    doc["features_hash"] = "sha256:" + "0" * 16
    doc["trained_against"] = {"selector_revision": "hkp-2026.09"}
    assert validator.is_valid(doc), [
        error.message for error in validator.iter_errors(doc)
    ]


def _metric_uhd(identity: str, metric: str | None) -> dict:
    """A native UHD scoring in @p metric, or a metric-less ordering for None."""
    doc = _native_uhd()
    doc["id"] = identity
    if metric is not None:
        doc["objective"] = {"tflops": "max", "time": "min"}[metric]
        doc["score"] = {"metric": metric, "calibrated": True}
    return doc


_TFLOPS_ID = "433a8b19-8e34-4f74-86d6-b6495a6483f3"
_TIME_ID = "533a8b19-8e34-4f74-86d6-b6495a6483f3"
_OTHER_TFLOPS_ID = "633a8b19-8e34-4f74-86d6-b6495a6483f3"
_ORDERING_ID = "733a8b19-8e34-4f74-86d6-b6495a6483f3"


def _root_with_roles(tmp_path: Path, main_fixture: Path, **roles) -> Path:
    """The main fixture plus per-metric UHDs, with its UED's roles set from @p roles."""
    root = tmp_path / "src"
    shutil.copytree(main_fixture, root)
    for identity, metric in (
        (_TFLOPS_ID, "tflops"),
        (_TIME_ID, "time"),
        (_OTHER_TFLOPS_ID, "tflops"),
        (_ORDERING_ID, None),
    ):
        _write_json(
            root / f"model_{identity[:3]}.uhd.json", _metric_uhd(identity, metric)
        )
    ued_path = root / "pointwise.ued.json"
    ued = json.loads(ued_path.read_text(encoding="utf-8"))
    ued.update(roles)
    _write_json(ued_path, ued)
    return root


def test_all_role_and_arch_models_remain_reachable_when_packaging(
    tmp_path, main_fixture
):
    from hkp_pack.descriptors import reachable_generic_ids

    root = _root_with_roles(
        tmp_path,
        main_fixture,
        predict_engine={"gfx942": [_TFLOPS_ID, _TIME_ID]},
        predict_applicable_kernels={"default": [_ORDERING_ID]},
    )
    ued_path = root / "pointwise.ued.json"
    ued = json.loads(ued_path.read_text(encoding="utf-8"))
    original = ued["sort_kernel_catalog"]["default"]
    ued["sort_kernel_catalog"]["gfx950"] = [_OTHER_TFLOPS_ID, original]
    _write_json(ued_path, ued)
    flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)
    retained = reachable_generic_ids(flat, flat.kdps())
    assert {original, _TFLOPS_ID, _TIME_ID, _OTHER_TFLOPS_ID, _ORDERING_ID} <= retained


@pytest.mark.parametrize(
    "roles, message",
    [
        # RFC 0019 §3.1: at most one model per metric for an architecture.
        (
            {"sort_kernel_catalog": {"gfx942": [_TFLOPS_ID, _OTHER_TFLOPS_ID]}},
            "metric 'tflops'",
        ),
        (
            {"predict_engine": {"default": [_TFLOPS_ID, _OTHER_TFLOPS_ID]}},
            "metric 'tflops'",
        ),
        (
            {
                "sort_kernel_catalog": {
                    "default": ["bb58374f-2972-57b1-a9cb-c358bddef2e5", _ORDERING_ID]
                }
            },
            "no metric",
        ),
        (
            {
                "predict_applicable_kernels": {
                    "default": ["bb58374f-2972-57b1-a9cb-c358bddef2e5", _ORDERING_ID]
                }
            },
            "no metric",
        ),
        ({"predict_engine": {"gfx942": _ORDERING_ID}}, "declares no score.metric"),
    ],
)
def test_packaging_rejects_ambiguous_per_metric_models(
    tmp_path, main_fixture, roles, message
):
    root = _root_with_roles(tmp_path, main_fixture, **roles)
    with pytest.raises(HkpPackError, match=message):
        load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


_TRAINED_ID = "833a8b19-8e34-4f74-86d6-b6495a6483f3"


def _trained_uhd(adapter: str) -> dict:
    """A trained model UHD of @p adapter, declared as UhdParser requires for it."""
    doc = _model_uhd("trained.bin")
    doc["id"] = _TRAINED_ID
    doc["adapter"] = adapter
    doc[adapter] = doc.pop("tree_data")
    if adapter == "linear_data":
        doc["objective"] = "min"
    elif adapter == "mlp_data":
        doc["score"] = {"metric": "tflops", "calibrated": True, "transform": "log"}
    return doc


@pytest.mark.parametrize(
    "adapter, role",
    [
        ("tree_data", "sort_kernel_catalog"),
        ("linear_data", "sort_kernel_catalog"),
        ("mlp_data", "sort_kernel_catalog"),
        ("mlp_data", "predict_engine"),
    ],
)
def test_an_engine_ships_each_trained_adapter(tmp_path, main_fixture, adapter, role):
    """An engine whose UED binds a trained model packs it with its artifact, whatever
    adapter trained it: the packer must know every adapter the runtime loads."""
    root = _root_with_roles(tmp_path, main_fixture)
    _write_json(root / "trained.uhd.json", _trained_uhd(adapter))
    (root / "trained.bin").write_bytes(b"model bytes")
    ued_path = root / "pointwise.ued.json"
    ued = json.loads(ued_path.read_text(encoding="utf-8"))
    ued[role] = {"gfx942": _TRAINED_ID}
    _write_json(ued_path, ued)

    flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)

    (uhd,) = [d for d in flat.by_type("uhd") if d.id == _TRAINED_ID]
    assert uhd.doc["adapter"] == adapter
    (sidecar,) = uhd.sidecars
    assert sidecar.source.read_bytes() == b"model bytes"


def test_one_metric_per_architecture_is_per_architecture(tmp_path, main_fixture):
    """Metric uniqueness is per (architecture, metric)."""
    root = _root_with_roles(
        tmp_path,
        main_fixture,
        predict_engine={"gfx942": _TFLOPS_ID, "gfx950": [_OTHER_TFLOPS_ID, _TIME_ID]},
    )
    load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


def test_references_resolve_in_any_letter_case(tmp_path, main_fixture):
    """The loader parses a reference to its UUID bytes, so letter case is not
    part of the match, and pruning must keep what the reference names."""
    from hkp_pack.descriptors import reachable_generic_ids

    root = _root_with_roles(
        tmp_path, main_fixture, predict_engine={"gfx942": _TFLOPS_ID.upper()}
    )
    ued_path = root / "pointwise.ued.json"
    ued = json.loads(ued_path.read_text(encoding="utf-8"))
    kmd_id = ued["metadata"]
    ued["metadata"] = kmd_id.upper()
    _write_json(ued_path, ued)
    flat = load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)
    assert {_TFLOPS_ID, kmd_id} <= reachable_generic_ids(flat, flat.kdps())


def _root_with_ued(tmp_path: Path, main_fixture: Path, mutate) -> Path:
    """The main fixture with @p mutate applied to its pointwise UED."""
    root = tmp_path / "src"
    shutil.copytree(main_fixture, root)
    ued_path = root / "pointwise.ued.json"
    ued = json.loads(ued_path.read_text(encoding="utf-8"))
    mutate(ued)
    _write_json(ued_path, ued)
    return root


def _drop(key):
    return lambda doc: doc.pop(key)


def test_packaging_admits_an_authored_empty_numerical_notes_list(
    tmp_path, main_fixture
):
    """`[]` is an explicit claim of no notes, not an absent field."""
    load_flat_input(
        _root_with_ued(
            tmp_path, main_fixture, lambda ued: ued.update(numerical_notes=[])
        ),
        GENERIC_TARGETS,
        log=lambda *_: None,
    )


@pytest.mark.parametrize("note", _NUMERICAL_NOTES)
def test_packaging_admits_every_numerical_note_name(tmp_path, main_fixture, note):
    load_flat_input(
        _root_with_ued(
            tmp_path, main_fixture, lambda ued: ued.update(numerical_notes=[note])
        ),
        GENERIC_TARGETS,
        log=lambda *_: None,
    )


def test_numerical_note_names_match_the_loader():
    """The packer and DescriptorLoader.hpp accept the same names, in enum order."""
    header = (
        Path(__file__).resolve().parents[4]
        / "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp"
    )
    text = header.read_text(encoding="utf-8")
    body = text[text.index("numericalNoteFromString(") :]
    body = body[: body.index("fail(")]
    pairs = re.findall(
        r'\{"([a-z_0-9]+)", HIPDNN_NUMERICAL_NOTE_([A-Za-z_0-9]+)\}', body
    )
    assert [name for name, _ in pairs] == list(_NUMERICAL_NOTES)
    assert all(constant.lower() == name for name, constant in pairs)


def test_behavior_note_names_match_the_loader():
    """The packer and DescriptorLoader.hpp accept the same behavior-note names."""
    header = (
        Path(__file__).resolve().parents[4]
        / "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp"
    )
    text = header.read_text(encoding="utf-8")
    body = text[text.index("behaviorNoteFromString(") :]
    body = body[: body.index("fail(")]
    pairs = re.findall(
        r'text == "([a-z_0-9]+)"\)\s*\{\s*return HIPDNN_BEHAVIOR_NOTE_([A-Za-z_0-9]+);',
        body,
    )
    assert [name for name, _ in pairs] == list(_BEHAVIOR_NOTES)
    assert all(constant.lower() == name for name, constant in pairs)


def test_packaging_admits_every_ued_field_the_loader_reads(tmp_path, main_fixture):
    """The control for the rejections below: each field, well formed, loads."""

    def mutate(ued):
        ued["knobs"] = ["block_size"]
        ued["behavior_notes"] = ["runtime_compilation", "supports_graph_capture"]
        ued["numerical_notes"] = ["nondeterministic"]
        ued["sdk_version"] = "1.2.3"
        ued["graph_match"] = {"native": "test.match", "x-note": "ignored"}
        ued["revision"] = "999999999.999999999"
        ued["provenance"] = {"tool": "hand-written"}
        ued["x-team"] = "kernels"

    load_flat_input(
        _root_with_ued(tmp_path, main_fixture, mutate),
        GENERIC_TARGETS,
        log=lambda *_: None,
    )


@pytest.mark.parametrize(
    "version",
    [
        pytest.param("1.2.3.abc1234", id="git_hash_tweak"),
        pytest.param("1.2.3.unknown", id="unknown_tweak"),
        pytest.param("1.2.2147483647", id="int_max_component"),
        pytest.param("1.2." + "0" * 5000 + "3", id="zero_padded_past_4300_digits"),
    ],
)
def test_packaging_admits_every_sdk_version_the_loader_parses(
    tmp_path, main_fixture, version
):
    """Version(text) ignores a letters-and-digits tweak and reads each component with
    std::from_chars, which takes any number of leading zeros."""
    load_flat_input(
        _root_with_ued(tmp_path, main_fixture, _set("sdk_version", version)),
        GENERIC_TARGETS,
        log=lambda *_: None,
    )


@pytest.mark.parametrize(
    "mutate, message",
    [
        pytest.param(_set("id", "ued-pointwise"), "requires a UUID", id="id_not_uuid"),
        pytest.param(
            _drop("metadata"),
            "missing required field 'metadata'",
            id="metadata_missing",
        ),
        pytest.param(
            _set("metadata", "kmd-pointwise"), "requires a UUID", id="metadata_not_uuid"
        ),
        pytest.param(
            _set("knobs", ["block_size", "block_size"]), "twice", id="knob_repeated"
        ),
        pytest.param(
            _set("knobs", ["tile_m"]), "does not declare", id="knob_not_in_kmd"
        ),
        pytest.param(
            _set("behavior_notes", ["fast_math"]),
            "unknown note",
            id="behavior_note_unknown",
        ),
        pytest.param(
            _set("behavior_notes", ["RUNTIME_COMPILATION"]),
            "unknown note",
            id="behavior_note_wrong_case",
        ),
        pytest.param(
            _set("behavior_notes", ["nondeterministic"]),
            "unknown note",
            id="behavior_note_numerical_name",
        ),
        pytest.param(
            _set("numerical_notes", ["runtime_compilation"]),
            "unknown note",
            id="numerical_note_behavior_name",
        ),
        pytest.param(
            _set("behavior_notes", "runtime_compilation"),
            "array of strings",
            id="behavior_notes_not_array",
        ),
        pytest.param(
            _set("numerical_notes", ["nondeterministic", "nondeterministic"]),
            "twice",
            id="numerical_note_repeated",
        ),
        pytest.param(
            _set("numerical_notes", ["ftz"]),
            "unknown note",
            id="numerical_note_unknown",
        ),
        pytest.param(
            _set("numerical_notes", ["NONDETERMINISTIC"]),
            "unknown note",
            id="numerical_note_wrong_case",
        ),
        pytest.param(
            _set("sdk_version", "1.2"), "MAJOR.MINOR.PATCH", id="sdk_version_short"
        ),
        pytest.param(
            _set("sdk_version", "1.2.4294967296"),
            "MAJOR.MINOR.PATCH",
            id="sdk_version_over_int",
        ),
        pytest.param(
            _set("sdk_version", "-1.2.0"),
            "MAJOR.MINOR.PATCH",
            id="sdk_version_signed",
        ),
        pytest.param(
            _set("sdk_version", "+1.2.0"),
            "MAJOR.MINOR.PATCH",
            id="sdk_version_plus_sign",
        ),
        pytest.param(
            _set("sdk_version", " 1. 2 .0"),
            "MAJOR.MINOR.PATCH",
            id="sdk_version_whitespace",
        ),
        pytest.param(
            _set("sdk_version", "1.2.0junk"),
            "MAJOR.MINOR.PATCH",
            id="sdk_version_trailing_text",
        ),
        pytest.param(
            _set("sdk_version", "1.2.0-rc1"),
            "MAJOR.MINOR.PATCH",
            id="sdk_version_prerelease_suffix",
        ),
        pytest.param(
            _set("sdk_version", "1.2.3."),
            "MAJOR.MINOR.PATCH",
            id="sdk_version_empty_tweak",
        ),
        pytest.param(
            _set("sdk_version", "1.2.3.a.b"),
            "MAJOR.MINOR.PATCH",
            id="sdk_version_dotted_tweak",
        ),
        pytest.param(
            _set("sdk_version", "1.-2.3"),
            "MAJOR.MINOR.PATCH",
            id="sdk_version_signed_minor",
        ),
        pytest.param(
            _set("sdk_version", "1.2.-3"),
            "MAJOR.MINOR.PATCH",
            id="sdk_version_signed_patch",
        ),
        pytest.param(
            _set("sdk_version", "1.2.2147483648"),
            "MAJOR.MINOR.PATCH",
            id="sdk_version_one_past_int_max",
        ),
        pytest.param(
            _set("sdk_version", "1.2." + "9" * 5000),
            "MAJOR.MINOR.PATCH",
            id="sdk_version_past_4300_digits",
        ),
        pytest.param(
            _set("graph_match", {"nodes": []}),
            "must not be empty",
            id="graph_match_declarative_arm",
        ),
        pytest.param(
            _set("graph_match", {"native": ""}),
            "nonempty string",
            id="graph_match_empty_symbol",
        ),
        pytest.param(
            _set("revision", "1000000000.0"),
            "invalid version",
            id="revision_over_nine_digits",
        ),
    ],
)
def test_packaging_refuses_what_the_engine_parser_refuses(
    tmp_path, main_fixture, mutate, message
):
    """DescriptorLoader.hpp parseEngineDescriptor, plus the knob-to-KMD check the
    loader applies before advertising an engine."""
    root = _root_with_ued(tmp_path, main_fixture, mutate)
    with pytest.raises(HkpPackError, match=message):
        load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


@pytest.mark.parametrize(
    "role_field, message",
    [
        ({"heuristic": "233a8b19-8e34-4f74-86d6-b6495a6483f3"}, "'heuristic' field"),
        (
            {"sort_kernel_catalog": "233a8b19-8e34-4f74-86d6-b6495a6483f3"},
            "arch-to-UUID map",
        ),
    ],
)
def test_packaging_rejects_a_model_named_outside_an_arch_map(
    tmp_path, role_field, message
):
    root = tmp_path / "src"
    _write_json(
        root / "engine.ued.json",
        {
            "version": "1.0",
            "id": "699a8b19-8e34-4f74-86d6-b6495a6483f3",
            "name": "test:engine",
            "metadata": "799a8b19-8e34-4f74-86d6-b6495a6483f3",
            **role_field,
        },
    )
    with pytest.raises(HkpPackError, match=message):
        load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


@pytest.mark.parametrize(
    "roles, message",
    [
        ({"predict_engine_tflops": {"gfx942": _TFLOPS_ID}}, "unknown fields"),
        ({"predict_engine": {"gfx942": []}}, "nonempty list"),
        (
            {"sort_kernel_catalog": {"gfx942": [_TFLOPS_ID, _TFLOPS_ID.upper()]}},
            "twice",
        ),
        ({"predict_engine": {"gfx942": [_TFLOPS_ID, "not-a-uuid"]}}, "requires a UUID"),
    ],
)
def test_packaging_rejects_malformed_role_values(
    tmp_path, main_fixture, roles, message
):
    root = _root_with_roles(tmp_path, main_fixture, **roles)
    with pytest.raises(HkpPackError, match=message):
        load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


def _passthrough_bundle_with_nested_uhd(
    root: Path, uhd_rel_dir: Path, artifact: str = "model.bin"
) -> tuple[Path, str]:
    """Create a self-contained passthrough bundle referencing a deeply nested UHD."""
    uhd_id = "7bd1634d-b1dc-4486-a2e6-7e576b327258"
    ued_id = "699a8b19-8e34-4f74-86d6-b6495a6483f3"
    kmd_id = "799a8b19-8e34-4f74-86d6-b6495a6483f3"
    udd_id = "899a8b19-8e34-4f74-86d6-b6495a6483f3"
    umd_id = "999a8b19-8e34-4f74-86d6-b6495a6483f3"
    kdp_id = "a99a8b19-8e34-4f74-86d6-b6495a6483f3"
    ukd_id = "b99a8b19-8e34-4f74-86d6-b6495a6483f3"

    bundle_dir = root / "rocKE" / "gfx942_attention_unified_2d"
    _write_json(
        bundle_dir / "engine.kmd.json",
        {"version": "1.0", "id": kmd_id, "name": "test:kmd", "fields": []},
    )
    _write_json(
        bundle_dir / "engine.udd.json",
        {
            "version": "1.0",
            "id": udd_id,
            "name": "test:udd",
            "dispatch_symbol": "test::udd",
        },
    )
    _write_json(
        bundle_dir / "engine.umd.json",
        {
            "version": "1.0",
            "id": umd_id,
            "name": "test:umd",
            "scope": "kernel",
            "match_symbol": "test::match",
        },
    )
    _write_json(
        bundle_dir / "engine.ued.json",
        {
            "version": "1.0",
            "id": ued_id,
            "name": "test:engine",
            "metadata": kmd_id,
            "sort_kernel_catalog": {"gfx942": [uhd_id]},
        },
    )
    _write_json(
        bundle_dir / "pack.kdp.json",
        {
            "version": "1.0",
            "id": kdp_id,
            "name": "test:pack",
            "arch": ["gfx942"],
            "engine": ued_id,
            "matchers": [umd_id],
            "dispatch": udd_id,
            "heuristic": uhd_id,
            "kernelDescriptors": [
                {
                    "version": "1.0",
                    "id": ukd_id,
                    "name": "test:kernel",
                    "arch": ["gfx942"],
                    "priority": 1,
                    "kernel_source": {
                        "kind": "embedded_source",
                        "source_file": "kernel.cpp",
                        "entry_point": "k",
                    },
                    "metadata": {},
                }
            ],
        },
    )

    uhd_doc = _model_uhd(artifact)
    uhd_doc["id"] = uhd_id
    uhd_doc["trained_against"] = {
        "ued": {"id": ued_id, "revision": "1.0"},
        "kmd": {"id": kmd_id, "revision": "1.0"},
        "umd": [{"id": umd_id, "revision": "1.0"}],
    }
    uhd_dir = root / uhd_rel_dir
    _write_json(uhd_dir / "heuristic.uhd.json", uhd_doc)
    model_path = uhd_dir / artifact
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(b"packed-model-bytes")
    return root, uhd_id


def test_pack_arch_flattens_nested_uhd_and_sidecar_into_short_dir(tmp_path):
    """Nested UHD descriptors and their sidecars land side-by-side under `h/<short_id>/`."""
    nested_rel = Path(
        "rocKE/gfx942_attention_unified_2d/heuristics/"
        "7bd1634d-b1dc-4486-a2e6-7e576b327258/sort_kernel_catalog/gfx942/tflops"
    )
    src_root, uhd_id = _passthrough_bundle_with_nested_uhd(
        tmp_path / "src", nested_rel, artifact="model.bin"
    )
    flat = load_flat_input(src_root, GENERIC_TARGETS, log=lambda *_: None)
    inter = compile_intermediate(
        flat=flat,
        arch="gfx942",
        inter_arch_dir=tmp_path / "inter" / "gfx942",
        hip_compiler="unused",
        source_root=src_root,
    )
    out_arch_dir = tmp_path / "out" / "gfx942"
    pack_arch(
        flat=flat,
        inter=inter,
        out_arch_dir=out_arch_dir,
        kpack_mod=None,
        comp=None,
        source_label="test",
    )

    short_id = hashlib.sha256(uhd_id.encode("utf-8")).hexdigest()[:8]
    inter_dir = tmp_path / "inter" / "gfx942"
    assert (inter_dir / "h" / short_id / "heuristic.uhd.json").is_file()
    assert (
        inter_dir / "h" / short_id / "model.bin"
    ).read_bytes() == b"packed-model-bytes"
    assert not (inter_dir / nested_rel).exists()

    expected_dir = out_arch_dir / "h" / short_id
    assert (expected_dir / "heuristic.uhd.json").is_file()
    assert (expected_dir / "model.bin").read_bytes() == b"packed-model-bytes"
    assert not (out_arch_dir / nested_rel).exists()

    shipped_doc = json.loads(
        (expected_dir / "heuristic.uhd.json").read_text(encoding="utf-8")
    )
    assert shipped_doc["tree_data"]["artifact"] == "model.bin"

    wheel_prefix = (
        "_rocm_sdk_libraries/bin/hipdnn_plugins/engines/arch_content/"
        "hip-kernel-provider/gfx942/"
    )
    for shipped_file in expected_dir.rglob("*"):
        if shipped_file.is_file():
            rel = shipped_file.relative_to(out_arch_dir).as_posix()
            assert len(wheel_prefix + rel) <= 120


def test_pack_arch_preserves_relative_sidecar_subpath_under_short_uhd_dir(tmp_path):
    """A nested sidecar (`models/model.bin`) keeps its subpath relative to `h/<short_id>/`."""
    nested_rel = Path(
        "rocKE/gfx942_attention_unified_2d/heuristics/"
        "7bd1634d-b1dc-4486-a2e6-7e576b327258/sort_kernel_catalog/gfx942/tflops"
    )
    src_root, uhd_id = _passthrough_bundle_with_nested_uhd(
        tmp_path / "src", nested_rel, artifact="models/model.bin"
    )
    flat = load_flat_input(src_root, GENERIC_TARGETS, log=lambda *_: None)
    inter = compile_intermediate(
        flat=flat,
        arch="gfx942",
        inter_arch_dir=tmp_path / "inter" / "gfx942",
        hip_compiler="unused",
        source_root=src_root,
    )
    out_arch_dir = tmp_path / "out" / "gfx942"
    pack_arch(
        flat=flat,
        inter=inter,
        out_arch_dir=out_arch_dir,
        kpack_mod=None,
        comp=None,
        source_label="test",
    )

    short_id = hashlib.sha256(uhd_id.encode("utf-8")).hexdigest()[:8]
    expected_dir = out_arch_dir / "h" / short_id
    assert (expected_dir / "heuristic.uhd.json").is_file()
    assert (expected_dir / "models" / "model.bin").read_bytes() == b"packed-model-bytes"


def test_assign_uhd_packed_rel_dirs_handles_hash_prefix_collisions(monkeypatch):
    """Two nested UHDs sharing a hash prefix receive distinct, deterministic dirs."""
    from types import SimpleNamespace

    uhd_a = SimpleNamespace(
        type="uhd",
        id="00000000-0000-0000-0000-000000000001",
        rel_dir=Path("rocKE/engine_a/heuristics/11111111-1111-1111-1111-111111111111"),
        path=Path("heuristic.uhd.json"),
    )
    uhd_b = SimpleNamespace(
        type="uhd",
        id="00000000-0000-0000-0000-000000000002",
        rel_dir=Path("rocKE/engine_b/heuristics/22222222-2222-2222-2222-222222222222"),
        path=Path("heuristic.uhd.json"),
    )
    uhd_shallow = SimpleNamespace(
        type="uhd",
        id="00000000-0000-0000-0000-000000000003",
        rel_dir=Path("hip/pointwise"),
        path=Path("shallow.uhd.json"),
    )
    non_uhd = SimpleNamespace(
        type="kmd",
        id="00000000-0000-0000-0000-000000000004",
        rel_dir=Path("rocKE/a"),
        path=Path("engine.kmd.json"),
    )

    monkeypatch.setattr(
        hkp_pipeline,
        "_uhd_short_id_digest",
        lambda cid: (
            ("deadbeefaa" + ("1" * 54))
            if cid.endswith("1")
            else ("deadbeefaa" + ("2" * 54))
        ),
    )

    mapping = _assign_uhd_packed_rel_dirs([uhd_b, uhd_shallow, non_uhd, uhd_a])
    assert set(mapping) == {uhd_a.id, uhd_b.id}
    assert mapping[uhd_a.id] == Path("h/deadbeef")
    assert mapping[uhd_b.id] == Path("h/deadbeefa")
    assert len(set(mapping.values())) == 2


def test_in_tree_uhd_packed_paths_stay_well_under_windows_max_path():
    """Every in-tree UHD (and sidecar) fits comfortably under Windows MAX_PATH."""
    import os
    from types import SimpleNamespace

    hkp_root = Path(__file__).resolve().parents[2]
    descriptors_root = (
        hkp_root / "src" / "engines" / "kernel_ingestor_engine" / "descriptors"
    )
    assert descriptors_root.is_dir()
    generics = []
    for path in sorted(descriptors_root.rglob("*.json")):
        dtype = type_from_filename(path)
        if dtype not in _GENERIC_TYPES:
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        rel_dir = path.parent.relative_to(descriptors_root)
        sidecars = []
        if dtype == "uhd":
            for key in (
                "tree_data",
                "table",
                "linear_data",
                "mlp_data",
                "custom_library",
            ):
                body = doc.get(key)
                if isinstance(body, dict):
                    art = body.get("artifact") or body.get("library")
                    if art:
                        sidecar_rel = Path(os.path.normpath(rel_dir / art))
                        sidecars.append(
                            SimpleNamespace(
                                rel_dir=sidecar_rel.parent, name=sidecar_rel.name
                            )
                        )
        generics.append(
            SimpleNamespace(
                type=dtype,
                id=doc["id"],
                rel_dir=rel_dir,
                path=path,
                sidecars=tuple(sidecars),
            )
        )
    uhds = [g for g in generics if g.type == "uhd"]
    assert len(uhds) >= 50
    assert any(g.type != "uhd" for g in generics)
    assert any(g.sidecars for g in uhds)

    mapping = _assign_uhd_packed_rel_dirs(generics)
    wheel_prefix = (
        "_rocm_sdk_libraries_gfx950_dcgpu/bin/hipdnn_plugins/engines/arch_content/"
        "hip-kernel-provider/gfx950/"
    )
    assert len(wheel_prefix) >= 100
    inter_prefix = (
        "C:/b/rocm-libraries/build/dnn-providers/hip-kernel-provider/"
        "descriptor-packaging/inter/gfx950/"
    )
    for uhd in uhds:
        max_rel_len = max(
            [len((uhd.rel_dir / uhd.path.name).as_posix())]
            + [len((s.rel_dir / s.name).as_posix()) for s in uhd.sidecars]
        )
        should_flatten = max_rel_len > hkp_pipeline._UHD_FLATTEN_MIN_REL_PATH_LEN
        assert (uhd.id.lower() in mapping) == should_flatten
        dest_rel_dir = mapping.get(uhd.id.lower(), uhd.rel_dir)
        packed_rels = [(dest_rel_dir / uhd.path.name).as_posix()]
        for sidecar in uhd.sidecars:
            subpath = (
                sidecar.rel_dir.relative_to(uhd.rel_dir)
                if uhd.rel_dir != Path(".")
                else sidecar.rel_dir
            )
            packed_rels.append((dest_rel_dir / subpath / sidecar.name).as_posix())
        for packed_rel in packed_rels:
            for prefix in (wheel_prefix, inter_prefix):
                full_len = len(prefix + packed_rel)
                assert full_len <= 170, f"{prefix + packed_rel} ({full_len} chars)"


def test_assign_uhd_packed_rel_dirs_avoids_unchanged_sidecar_dirs():
    from types import SimpleNamespace

    nested_uhd = SimpleNamespace(
        type="uhd",
        id="7bd1634d-b1dc-4486-a2e6-7e576b327258",
        rel_dir=Path("heuristics/very_long_engine_name/gfx942/general_bwd/variant"),
        path=Path("heuristic.uhd.json"),
        sidecars=(),
    )
    digest = hkp_pipeline._uhd_short_id_digest(nested_uhd.id.lower())
    colliding_dir = Path("h") / digest[:8]
    root_uhd_with_colliding_sidecar = SimpleNamespace(
        type="uhd",
        id="11111111-1111-1111-1111-111111111111",
        rel_dir=Path("."),
        path=Path("root.uhd.json"),
        sidecars=(
            SimpleNamespace(rel_dir=colliding_dir / "nested", name="model.bin"),
            SimpleNamespace(rel_dir=Path("h"), name=digest[:9]),
        ),
    )

    mapping = _assign_uhd_packed_rel_dirs([root_uhd_with_colliding_sidecar, nested_uhd])
    assigned = mapping[nested_uhd.id.lower()]
    assert assigned != colliding_dir
    assert assigned != Path("h") / digest[:9]
    assert assigned == Path("h") / digest[:10]


def test_compile_intermediate_flattens_nested_uhd_and_sidecar(tmp_path):
    """compile_intermediate flattens long-path UHDs and nested sidecars into `h/<short_id>/`."""
    nested_rel = Path(
        "rocKE/gfx942_attention_unified_2d/heuristics/"
        "7bd1634d-b1dc-4486-a2e6-7e576b327258/sort_kernel_catalog/gfx942/tflops"
    )
    src_root, uhd_id = _passthrough_bundle_with_nested_uhd(
        tmp_path / "src", nested_rel, artifact="models/model.bin"
    )
    flat = load_flat_input(src_root, GENERIC_TARGETS, log=lambda *_: None)
    inter_dir = tmp_path / "inter" / "gfx942"
    compile_intermediate(
        flat=flat,
        arch="gfx942",
        inter_arch_dir=inter_dir,
        hip_compiler="unused",
        source_root=src_root,
    )

    short_id = hashlib.sha256(uhd_id.encode("utf-8")).hexdigest()[:8]
    expected_dir = inter_dir / "h" / short_id
    assert (expected_dir / "heuristic.uhd.json").is_file()
    assert (expected_dir / "models" / "model.bin").read_bytes() == b"packed-model-bytes"
    assert not (inter_dir / nested_rel).exists()


def test_merge_generic_into_member_with_flattened_uhds(tmp_path):
    """_merge_generic_into_member deduplicates identical flattened UHDs and rejects conflicts."""
    nested_rel = Path(
        "rocKE/gfx942_attention_unified_2d/heuristics/"
        "7bd1634d-b1dc-4486-a2e6-7e576b327258/sort_kernel_catalog/gfx942/tflops"
    )
    src_root, uhd_id = _passthrough_bundle_with_nested_uhd(
        tmp_path / "src", nested_rel, artifact="model.bin"
    )
    flat = load_flat_input(src_root, GENERIC_TARGETS, log=lambda *_: None)
    inter = compile_intermediate(
        flat=flat,
        arch="gfx942",
        inter_arch_dir=tmp_path / "inter" / "gfx942",
        hip_compiler="unused",
        source_root=src_root,
    )
    generic_dir = tmp_path / "out" / "gfx9-4-generic"
    member_dir = tmp_path / "out" / "gfx942"
    for out_dir in (generic_dir, member_dir):
        pack_arch(
            flat=flat,
            inter=inter,
            out_arch_dir=out_dir,
            kpack_mod=None,
            comp=None,
            source_label="test",
        )
    short_id = hashlib.sha256(uhd_id.encode("utf-8")).hexdigest()[:8]
    extra_file = generic_dir / "h" / "deadbeef" / "extra.uhd.json"
    extra_file.parent.mkdir(parents=True, exist_ok=True)
    extra_file.write_text("{}\n", encoding="utf-8")

    _merge_generic_into_member(generic_dir, member_dir, tmp_path / "staging")
    assert (member_dir / "h" / short_id / "heuristic.uhd.json").is_file()
    assert (member_dir / "h" / "deadbeef" / "extra.uhd.json").is_file()

    (generic_dir / "h" / short_id / "model.bin").write_bytes(b"different-bytes")
    with pytest.raises(HkpPackError, match="different bytes"):
        _merge_generic_into_member(generic_dir, member_dir, tmp_path / "staging")


def test_assign_uhd_packed_rel_dirs_normalizes_uppercase_uuid():
    from types import SimpleNamespace

    upper_id = "7BD1634D-B1DC-4486-A2E6-7E576B327258"
    uhd = SimpleNamespace(
        type="uhd",
        id=upper_id,
        rel_dir=Path("rocKE/engine/heuristics/very_long_nested_directory_name"),
        path=Path("heuristic.uhd.json"),
        sidecars=(),
    )
    mapping = _assign_uhd_packed_rel_dirs([uhd])
    expected_digest = hashlib.sha256(upper_id.lower().encode("utf-8")).hexdigest()[:8]
    assert mapping == {upper_id.lower(): Path("h") / expected_digest}


def test_assign_uhd_packed_rel_dirs_full_digest_suffix_fallback(monkeypatch):
    from types import SimpleNamespace

    digest = "a" * 64
    monkeypatch.setattr(hkp_pipeline, "_uhd_short_id_digest", lambda _cid: digest)
    uhd_a = SimpleNamespace(
        type="uhd",
        id="00000000-0000-0000-0000-000000000001",
        rel_dir=Path("rocKE/engine_a/heuristics/11111111-1111-1111-1111-111111111111"),
        path=Path("heuristic.uhd.json"),
        sidecars=(),
    )
    uhd_b = SimpleNamespace(
        type="uhd",
        id="00000000-0000-0000-0000-000000000002",
        rel_dir=Path("rocKE/engine_b/heuristics/22222222-2222-2222-2222-222222222222"),
        path=Path("heuristic.uhd.json"),
        sidecars=(),
    )
    shallow_reserver = SimpleNamespace(
        type="kmd",
        id="00000000-0000-0000-0000-000000000003",
        rel_dir=Path("."),
        path=Path("root.uhd.json"),
        sidecars=tuple(
            SimpleNamespace(rel_dir=Path("h"), name=digest[:length])
            for length in range(hkp_pipeline._UHD_SHORT_ID_LEN, len(digest) + 1)
        ),
    )

    mapping = _assign_uhd_packed_rel_dirs([shallow_reserver, uhd_a, uhd_b])
    assert mapping[uhd_a.id] == Path("h") / f"{digest}_2"
    assert mapping[uhd_b.id] == Path("h") / f"{digest}_3"


def test_assign_uhd_packed_rel_dirs_threshold_boundary():
    from types import SimpleNamespace

    limit = hkp_pipeline._UHD_FLATTEN_MIN_REL_PATH_LEN
    name = "a.uhd.json"
    at_limit_dir = "d" * (limit - len(name) - 1)
    over_limit_dir = "e" * (limit - len(name))
    assert len(f"{at_limit_dir}/{name}") == limit
    assert len(f"{over_limit_dir}/{name}") == limit + 1

    uhd_at_limit = SimpleNamespace(
        type="uhd",
        id="00000000-0000-0000-0000-000000000001",
        rel_dir=Path(at_limit_dir),
        path=Path(name),
        sidecars=(),
    )
    uhd_over_limit = SimpleNamespace(
        type="uhd",
        id="00000000-0000-0000-0000-000000000002",
        rel_dir=Path(over_limit_dir),
        path=Path(name),
        sidecars=(),
    )
    uhd_long_sidecar = SimpleNamespace(
        type="uhd",
        id="00000000-0000-0000-0000-000000000003",
        rel_dir=Path("."),
        path=Path(name),
        sidecars=(
            SimpleNamespace(
                rel_dir=Path("m" * (limit - len("model.bin"))), name="model.bin"
            ),
        ),
    )

    mapping = _assign_uhd_packed_rel_dirs(
        [uhd_at_limit, uhd_over_limit, uhd_long_sidecar]
    )
    assert uhd_at_limit.id not in mapping
    assert uhd_over_limit.id in mapping
    assert uhd_long_sidecar.id in mapping
