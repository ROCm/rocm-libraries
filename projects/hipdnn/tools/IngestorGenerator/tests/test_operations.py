# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``engine.operations`` and ``engine.operations_match``: the UED ``operations`` and
``operations_match`` keys (RFC 0028 § 2).

An engine config may state the operation families its engine serves, and whether a graph
must hold only those families (``only``) or one of them (``any``, the loader's default).
The generator emits them after the notes, ahead of any role ``uhd_gen promote``
appended, ``operations_match`` only when set, and labels the UED with the lowest version
its members need: 1.2 with ``operations``, else 1.1 when slotted, else 1.0. The loader's
checks (closed vocabulary, non-empty, no repeat; ``operations_match`` needs
``operations`` and is ``any`` or ``only``) run at config load, so a config the runtime
would drop fails here first.
"""

import dataclasses
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

from codegen.config_loader import ConfigError, load_config
from codegen.generator import build_ued, mint_ids
from codegen.models import OPERATIONS

_ROOT = Path(__file__).resolve().parents[1]
_REPO = Path(__file__).resolve().parents[5]
_HEADER = (
    _REPO
    / "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/ingestor/OperationFamily.hpp"
)
_SHIPPED = (
    _REPO
    / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors"
)
_SLOTTED = Path(__file__).parent / "fixtures" / "slotted_three_slot.yaml"


def _base_raw():
    return {
        "authored_subpath": "unit",
        "engine": {"name": "hipkernel:Test", "knobs": ["block_size"]},
        "kmd_fields": [{"name": "block_size", "type": "int", "default_value": 64}],
        "packs": [
            {
                "name": "p",
                "kernels": [
                    {
                        "name": "k",
                        "kernel_source": {
                            "kind": "embedded_source",
                            "source_file": "K.cpp",
                            "entry_point": "K",
                        },
                        "metadata": {"block_size": 64},
                    }
                ],
            }
        ],
    }


def _unslotted(tmp_path, value, **engine):
    raw = _base_raw()
    raw["engine"]["operations"] = value
    raw["engine"].update(engine)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.dump(raw))
    return path


def _slotted(tmp_path, value, **engine):
    raw = yaml.safe_load(_SLOTTED.read_text())
    raw["engine"]["operations"] = value
    raw["engine"].update(engine)
    path = tmp_path / _SLOTTED.name
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


@pytest.fixture(params=["unslotted", "slotted"])
def author(request, tmp_path):
    """Writes a config whose engine carries the given ``operations``."""
    write = _unslotted if request.param == "unslotted" else _slotted
    return lambda value, **engine: write(tmp_path, value, **engine)


def _with_operations(config, operations, operations_match=None):
    return dataclasses.replace(
        config,
        engine=dataclasses.replace(
            config.engine, operations=operations, operations_match=operations_match
        ),
    )


# --- config load ----------------------------------------------------------------------
class TestOperationsConfig:
    def test_an_absent_key_stays_none(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text(yaml.dump(_base_raw()))
        assert load_config(path).engine.operations is None

    def test_an_absent_key_stays_none_on_a_slotted_config(self):
        assert load_config(_SLOTTED).engine.operations is None

    def test_a_listed_family_round_trips(self, author):
        assert load_config(author(["sdpa"])).engine.operations == ["sdpa"]

    def test_two_families_keep_their_order(self, author):
        operations = ["batchnorm_inference", "batchnorm_inference_variance_ext"]
        assert load_config(author(operations)).engine.operations == operations

    def test_every_vocabulary_opcode_is_accepted(self, author):
        assert OPERATIONS
        config = load_config(author(list(OPERATIONS)))
        assert config.engine.operations == list(OPERATIONS)

    @pytest.mark.parametrize(
        "value, message",
        [
            pytest.param(["convolution_fwd"], "closed vocabulary", id="unknown"),
            pytest.param(["*"], "closed vocabulary", id="wildcard"),
            pytest.param(["SDPA"], "closed vocabulary", id="upper-case"),
            pytest.param([], r"engine\.operations must not be empty", id="empty"),
            pytest.param(
                ["sdpa", "sdpa"],
                r"engine\.operations lists \['sdpa'\] more than once",
                id="repeated",
            ),
            pytest.param(
                "sdpa",
                r"engine\.operations must be a list of operation names; got str",
                id="bare-string",
            ),
            pytest.param(
                None,
                r"engine\.operations must be a list of operation names; got NoneType",
                id="explicit-null",
            ),
        ],
    )
    def test_a_bad_value_is_a_config_error(self, author, value, message):
        with pytest.raises(ConfigError, match=message):
            load_config(author(value))


# --- emission and the version rule ----------------------------------------------------
class TestOperationsEmission:
    def _slotted_ued(self, generator, tmp_path, operations):
        config = _with_operations(load_config(_SLOTTED), operations)
        generator.render(config, tmp_path)
        (path,) = (tmp_path / config.descriptor_dir).glob("*.ued.json")
        return json.loads(path.read_text("utf-8"))

    def _unslotted_ued(self, scale_add_config, operations):
        config = _with_operations(scale_add_config, operations)
        return build_ued(config, mint_ids(config))

    def test_an_untagged_unslotted_ued_stays_1_0(self, scale_add_config):
        ued = self._unslotted_ued(scale_add_config, None)
        assert "operations" not in ued and ued["version"] == "1.0"

    def test_a_tagged_unslotted_ued_is_1_2(self, scale_add_config):
        ued = self._unslotted_ued(scale_add_config, ["pointwise"])
        assert ued["operations"] == ["pointwise"] and ued["version"] == "1.2"

    def test_the_key_follows_the_notes(self, scale_add_config):
        config = _with_operations(scale_add_config, ["pointwise"])
        config = dataclasses.replace(
            config, engine=dataclasses.replace(config.engine, numerical_notes=[])
        )
        keys = list(build_ued(config, mint_ids(config)))
        assert keys[-1] == "operations"
        assert keys.index("operations") == keys.index("numerical_notes") + 1

    def test_a_promoted_role_follows_the_key(self, scale_add_config):
        """`uhd_gen promote` appends a new role at the end of the document, after the
        key, and the generator emits the role where promote put it."""
        config = _with_operations(scale_add_config, ["pointwise"])
        config = dataclasses.replace(
            config,
            engine=dataclasses.replace(
                config.engine,
                heuristics={
                    "predict_engine": {
                        "default": ["0a0e5a7c-3b1d-4e6f-9a2b-7c8d9e0f1a2b"]
                    }
                },
            ),
        )
        keys = list(build_ued(config, mint_ids(config)))
        assert keys[-2:] == ["operations", "predict_engine"]

    def test_an_untagged_slotted_ued_stays_1_1(self, generator, tmp_path):
        ued = self._slotted_ued(generator, tmp_path, None)
        assert "operations" not in ued and ued["version"] == "1.1"

    def test_a_tagged_slotted_ued_is_1_2_with_its_packs_at_1_1(
        self, generator, tmp_path
    ):
        config = _with_operations(load_config(_SLOTTED), ["sdpa_bwd"])
        generator.render(config, tmp_path)
        folder = tmp_path / config.descriptor_dir
        (ued_path,) = folder.glob("*.ued.json")
        ued = json.loads(ued_path.read_text("utf-8"))
        assert ued["operations"] == ["sdpa_bwd"] and ued["version"] == "1.2"
        assert list(ued)[-1] == "operations"
        kdps = [json.loads(p.read_text("utf-8")) for p in folder.rglob("*.kdp.json")]
        assert kdps and {kdp["version"] for kdp in kdps} == {"1.1"}


# --- operations_match -----------------------------------------------------------------
class TestOperationsMatchConfig:
    def test_an_absent_key_stays_none(self, author):
        assert load_config(author(["sdpa"])).engine.operations_match is None

    @pytest.mark.parametrize("match", ["any", "only"])
    def test_a_value_round_trips(self, author, match):
        config = load_config(author(["pointwise"], operations_match=match))
        assert config.engine.operations_match == match

    def test_it_requires_operations(self, tmp_path):
        raw = _base_raw()
        raw["engine"]["operations_match"] = "only"
        path = tmp_path / "c.yaml"
        path.write_text(yaml.dump(raw))
        with pytest.raises(
            ConfigError, match=r"engine\.operations_match requires engine\.operations"
        ):
            load_config(path)

    @pytest.mark.parametrize("value", ["none", "ONLY", "", "*"])
    def test_a_value_outside_any_and_only_is_a_config_error(self, author, value):
        with pytest.raises(
            ConfigError,
            match=rf"engine\.operations_match is '{re.escape(value)}'; expected one of",
        ):
            load_config(author(["pointwise"], operations_match=value))

    @pytest.mark.parametrize(
        "value, kind",
        [(7, "int"), (True, "bool"), (["only"], "list"), (None, "NoneType")],
    )
    def test_a_non_string_is_a_config_error(self, author, value, kind):
        with pytest.raises(
            ConfigError,
            match=rf"engine\.operations_match must be a string; got {kind}",
        ):
            load_config(author(["pointwise"], operations_match=value))


class TestOperationsMatchEmission:
    def test_an_unset_value_is_not_emitted(self, scale_add_config):
        config = _with_operations(scale_add_config, ["pointwise"])
        assert "operations_match" not in build_ued(config, mint_ids(config))

    @pytest.mark.parametrize("match", ["any", "only"])
    def test_a_set_value_follows_operations(self, scale_add_config, match):
        config = _with_operations(scale_add_config, ["pointwise"], match)
        ued = build_ued(config, mint_ids(config))
        assert ued["operations_match"] == match and ued["version"] == "1.2"
        assert list(ued)[-2:] == ["operations", "operations_match"]

    def test_a_slotted_ued_carries_it(self, generator, tmp_path):
        config = _with_operations(load_config(_SLOTTED), ["sdpa_bwd"], "only")
        generator.render(config, tmp_path)
        (ued_path,) = (tmp_path / config.descriptor_dir).glob("*.ued.json")
        ued = json.loads(ued_path.read_text("utf-8"))
        assert (ued["operations"], ued["operations_match"]) == (["sdpa_bwd"], "only")
        assert ued["version"] == "1.2"
        assert list(ued)[-2:] == ["operations", "operations_match"]


# --- the vocabulary -------------------------------------------------------------------
def _header_opcodes() -> list:
    text = _HEADER.read_text(encoding="utf-8")
    body = text[text.index("OPERATION_FAMILIES{{") :]
    body = body[: body.index("}};")]
    return re.findall(
        r'\{"([a-z_0-9]+)",\s*hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::'
        r"[A-Za-z_0-9]+\}",
        body,
    )


def test_the_vocabulary_is_the_sdk_table():
    """The generator accepts the opcodes OperationFamily.hpp maps, in table order."""
    opcodes = _header_opcodes()
    assert opcodes, f"no OPERATION_FAMILIES rows parsed from {_HEADER}"
    assert list(OPERATIONS) == opcodes


def test_the_vocabulary_is_the_packers():
    package = _REPO / "dnn-providers/hip-kernel-provider/descriptor-packaging/python"
    if not (package / "hkp_pack" / "descriptors.py").exists():
        pytest.skip("hkp_pack is not in this checkout")
    if str(package) not in sys.path:
        sys.path.insert(0, str(package))
    from hkp_pack import descriptors

    assert OPERATIONS == descriptors._OPERATIONS


# --- the shipped configs ----------------------------------------------------------------
def _shipped_operations() -> dict:
    """Engine name -> `operations` of every shipped UED (absent key: None)."""
    return {
        doc["name"]: doc.get("operations")
        for doc in (
            json.loads(path.read_text(encoding="utf-8"))
            for path in _SHIPPED.rglob("*.ued.json")
        )
    }


def _shipped_operations_match() -> dict:
    """Engine name -> `operations_match` of every shipped UED (absent key: None)."""
    return {
        doc["name"]: doc.get("operations_match")
        for doc in (
            json.loads(path.read_text(encoding="utf-8"))
            for path in _SHIPPED.rglob("*.ued.json")
        )
    }


def _generator_configs() -> list:
    return sorted(
        path
        for path in (_ROOT / "configs").glob("*.yaml")
        if not path.name.endswith((".engine.yaml", ".profile.yaml"))
    )


def test_every_config_of_a_shipped_engine_states_its_tag():
    """A shipped engine's config carries the tag and `operations_match` of its shipped
    UED, so a regeneration keeps both."""
    shipped = _shipped_operations()
    shipped_match = _shipped_operations_match()
    checked = 0
    for path in _generator_configs():
        engine = load_config(path).engine
        if engine.name not in shipped:
            continue
        checked += 1
        assert engine.operations is not None, path.name
        assert engine.operations == shipped[engine.name], path.name
        assert engine.operations_match == shipped_match[engine.name], path.name
    assert checked, "no config under configs/ names a shipped engine"


def test_every_engine_manifest_states_its_selections_tag():
    """``registry_enumerator.py`` copies the manifest's engine block into the config, and
    tests/test_registry_regeneration.py holds the two equal."""
    shipped = _shipped_operations()
    shipped_match = _shipped_operations_match()
    manifests = sorted((_ROOT / "configs").glob("*.engine.yaml"))
    assert manifests
    for path in manifests:
        engine = yaml.safe_load(path.read_text(encoding="utf-8"))["engine"]
        assert engine.get("operations") is not None, path.name
        assert engine["operations"] == shipped[engine["name"]], path.name
        assert (
            engine.get("operations_match") == shipped_match[engine["name"]]
        ), path.name
