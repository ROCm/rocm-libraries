# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""YAML config loading and validation for the generic-kernel-ingestor generator.

Every check runs before ``generator.py`` assigns any id. The five numbered checks
catch failures ``DescriptorLoader.hpp`` either accepts silently or reports only
after dropping a whole pack or engine.
"""

import gzip
import itertools
import math
import posixpath
import re
import warnings as _warnings
from collections.abc import Hashable
from pathlib import Path, PureWindowsPath
from typing import Any

import yaml

from . import generic_targets as gtmod
from . import json_input
from .models import (
    ARCH_BASE_ID_PATTERN,
    AUTHORED_TEST_SETS,
    CXX_IDENTIFIER_PATTERN,
    DIALECT_DIRECT_LOAD,
    DIALECT_PACKAGED,
    DIALECTS,
    DIRECT_LOAD_SHIPPED_PREFIX,
    EMITTABLE_KINDS_BY_DIALECT,
    ENGINE_NAME_PATTERN,
    KERNEL_SOURCE_KIND_EMBEDDED,
    KERNEL_SOURCE_KIND_HIP,
    KERNEL_SOURCE_KIND_HSACO,
    KERNEL_SOURCE_KIND_HSACO_FILE,
    KERNEL_SOURCE_KIND_KPACK,
    KERNEL_SOURCE_KIND_ROCKE,
    KERNEL_SOURCE_KIND_ROCKE_BUILDER,
    KERNEL_SOURCE_KINDS,
    KMD_FIELD_TYPES,
    KNOWN_ARCH_BASE_IDS,
    LAUNCH_NAME_PATTERN,
    MIN_LAUNCHES,
    NATIVE_SYMBOL_NAMESPACE_PATTERN,
    PATH_STEM_PATTERN,
    RESERVED_SLOT_NAME,
    ROCKE_TARGETS,
    SHARED_WORKSPACE_TOKEN_PREFIX,
    SLOT_NAME_PATTERN,
    WORKSPACE_POLICIES,
    EngineSpec,
    GraphMatchSpec,
    IngestorConfig,
    KernelSource,
    KernelSpec,
    KmdField,
    PackSpec,
    SlotSpec,
)


class ConfigError(Exception):
    """Raised when a YAML config is invalid."""

    pass


#: Stands in for every ``<<`` key while explicit keys are compared, so two merge
#: declarations collide with each other and never with an authored ``"<<"`` string.
_MERGE_KEY = object()


class _RejectRepeatedKeys:
    """Loader mixin that refuses a mapping declaring the same key twice.

    Stock construction keeps the last of two equal keys and drops the first
    without a word, so a key repeated while editing a long config silently
    replaces the value the author sees first. Each mapping node's own authored
    keys, ``<<`` included, are compared once, before ``SafeLoader.flatten_mapping``
    splices merged keys into it: an explicit key overriding a merged one, and
    precedence within one ``<<`` sequence, stay stock behaviour. Keys are built
    by the stock constructor, so two spellings YAML resolves to one value (``0x10``
    and ``16``) collide, and ``"off"`` and ``off`` (a string and ``False``) do not.

    Only construction is overridden, so the mixin works over either parser:
    see `_DuplicateKeySafeLoader`.
    """

    def __init__(self, stream):
        super().__init__(stream)
        # A merge source reached through several aliases is one node, already
        # flattened after its first visit; comparing it again would treat its
        # inherited keys as authored ones.
        self._keys_compared = set()

    def flatten_mapping(self, node):
        if node not in self._keys_compared:
            self._keys_compared.add(node)
            self._reject_repeated_keys(node)
        super().flatten_mapping(node)

    def _reject_repeated_keys(self, node) -> None:
        first_seen = {}
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                key, shown = _MERGE_KEY, "<<"
            elif key_node.tag == "tag:yaml.org,2002:value":
                # Stock flattening retags a plain ``=`` key as a string before
                # construction; no constructor exists for the value tag itself.
                key = shown = self.construct_scalar(key_node)
            else:
                key = shown = self.construct_object(key_node)
            if not isinstance(key, Hashable):
                # Stock construction reports the unhashable key itself.
                continue
            first, first_shown = first_seen.setdefault(key, (key_node, shown))
            if first is not key_node:
                raise yaml.constructor.ConstructorError(
                    f"while constructing a mapping, key {first_shown!r} is first "
                    f"declared",
                    first.start_mark,
                    f"found duplicate key {shown!r}; YAML would silently keep only "
                    f"this later value",
                    key_node.start_mark,
                )


class _PyDuplicateKeySafeLoader(_RejectRepeatedKeys, yaml.SafeLoader):
    """`_RejectRepeatedKeys` over PyYAML's pure-Python parser."""


if getattr(yaml, "__with_libyaml__", False):

    class _CDuplicateKeySafeLoader(_RejectRepeatedKeys, yaml.CSafeLoader):
        """`_RejectRepeatedKeys` over libyaml's parser, which reads a large config
        an order of magnitude faster. Construction, and so every value and every
        refused key, is the pure-Python loader's; an error's marks carry the same
        line and column but no source snippet."""

    _DuplicateKeySafeLoader = _CDuplicateKeySafeLoader
else:
    _DuplicateKeySafeLoader = _PyDuplicateKeySafeLoader


#: Private, never authored: an expanded kernel dict carries the
#: ``(where, mapping)`` of the authored ``kernel_source`` it was built from, so
#: the closed per-kind vocabulary is applied to the author's keys and reported
#: where the author can edit. Written by `_expand_axis_kernels` and
#: `_expand_one_arm`; read and dropped by `load_config`.
_AUTHORED_KERNEL_SOURCE = "_authored_kernel_source"

#: Private, never authored: the ``kernel_defaults`` keys an expander consumed
#: while building this kernel. A consumed key is read by the expander rather
#: than written into ``kernel_source``, so the closed per-kind vocabulary does
#: not apply to it. Written by `_expand_one_arm`; read by `load_config`.
_EXPANDER_CONSUMED_DEFAULTS = "_expander_consumed_defaults"


def _unique_arch(raw_arch, where: str) -> list[str]:
    """Collapse repeats in an arch list, preserving authored order, which
    reaches the descriptor bytes. The shape guard runs first: ``dict.fromkeys``
    accepts a bare string and collapses it to characters."""
    return list(dict.fromkeys(_require_sequence(raw_arch, where, what="arch ids")))


def read_yaml(path: Path) -> Any:
    """Parse one YAML file and return the document unvalidated.

    An empty file returns ``None``. A ``.gz`` path is decompressed transparently.
    Input that is not safe YAML, or a mapping declaring one key twice, raises the
    parser's ``yaml.YAMLError`` carrying the source marks.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        # _DuplicateKeySafeLoader subclasses yaml.SafeLoader; safe_load takes no Loader.
        return yaml.load(f, Loader=_DuplicateKeySafeLoader)  # nosec B506


def read_json_or_yaml(path: Path) -> Any:
    """Parse one manifest as JSON, falling back to `read_yaml`. A mapping declaring
    one key twice raises ``yaml.YAMLError`` in either format; input that is neither
    raises the YAML parser's ``yaml.YAMLError``."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        return json_input.loads(text)
    except json_input.RepeatedJsonKey as exc:
        raise yaml.YAMLError(f"{path}: {exc}") from exc
    except ValueError:
        return read_yaml(path)


def load_config(path: Path) -> IngestorConfig:
    """Load and validate a YAML config file, returning an ``IngestorConfig``.

    Parses with ``read_yaml``, so its ``yaml.YAMLError`` propagates. Raises
    ``ConfigError`` on any structural problem or failed pre-mint check; no id
    is assigned here.
    """
    raw = read_yaml(path)

    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: YAML document must be a top-level mapping.")

    # Shapes first: both key walks below index into these containers, and a
    # scalar where a mapping belongs raises an uncaught AttributeError.
    _require_config_shapes(raw)
    # Deprecated before unknown: `optional`, `default` and `schema` are also
    # unknown keys, so the generic diagnostic would bury the specific one.
    _reject_deprecated_keys(raw)
    _reject_unknown_keys(raw)

    engine_raw = raw.get("engine")
    if not engine_raw or "name" not in engine_raw:
        raise ConfigError("Missing required field 'engine.name'.")

    slots = _load_slots(raw, engine_raw)
    slotted = "slots" in raw

    engine = EngineSpec(
        name=engine_raw["name"],
        sdk_version=engine_raw.get("sdk_version", "1.0.0"),
        behavior_notes=_require_sequence(
            engine_raw.get("behavior_notes"), "engine.behavior_notes"
        ),
        numerical_notes=(
            _require_sequence(
                engine_raw["numerical_notes"],
                "engine.numerical_notes",
                "numerical note names",
                allow_null=False,
            )
            if "numerical_notes" in engine_raw
            else None
        ),
        knobs=_require_sequence(engine_raw.get("knobs"), "engine.knobs"),
        heuristic="none" if slotted else engine_raw.get("heuristic", "native"),
        census_name_symbol=engine_raw.get("census_name_symbol"),
        native_symbols_from=engine_raw.get("native_symbols_from", ""),
        shared_workspace=engine_raw.get("shared_workspace", ""),
        slug_override=engine_raw.get("slug"),
        heuristics=_load_heuristics(engine_raw, slotted),
    )

    kmd_fields = _read_kmd_fields(raw.get("kmd_fields", []), "kmd_fields")

    slots_by_name = {slot.name: slot for slot in slots}
    packs = []
    for pack_raw in raw.get("packs", []):
        if "name" not in pack_raw:
            raise ConfigError(f"packs entry missing required key 'name': {pack_raw!r}")
        pack_slot = _pack_slot(pack_raw, slotted, slots_by_name)
        pack_fields = pack_slot.kmd_fields if slotted else kmd_fields
        kmd_field_names = {f.name for f in pack_fields}
        # A pack-level `kernel_defaults` is merged UNDER each kernel's own
        # `kernel_source`, so a kernel overrides it by simply restating the key.
        defaults = pack_raw.get("kernel_defaults", {}) or {}
        _require_mapping(defaults, f"pack '{pack_raw['name']}' kernel_defaults")
        # One key below the mapping just guarded, and merged the same way: a
        # scalar here reaches `dict("oops")`, whose ValueError names neither
        # the pack nor the key.
        if "spec" in defaults:
            _require_mapping(
                defaults["spec"], f"pack '{pack_raw['name']}' kernel_defaults.spec"
            )
        default_spec = dict(defaults.get("spec", {}))
        # `kernel_defaults` collapses repetition across kernels; `axes`
        # collapses the multiplicative repetition within a knob-driven variant
        # set. See `_expand_axis_kernels`.
        axis_kernels_raw = _expand_axis_kernels(pack_raw, kmd_field_names)
        # `variants` collapses the other shape: a set where every shape carries
        # its own dispatcher-resolved spec, with no single kernel_template for
        # `axes` to cross. See `_expand_variant_kernels`.
        variant_kernels_raw = _expand_variant_kernels(
            pack_raw, {f.name: f.type for f in pack_fields}
        )
        kernels = []
        for kernel_raw in (
            list(pack_raw.get("kernels", [])) + axis_kernels_raw + variant_kernels_raw
        ):
            for required in ("name", "kernel_source"):
                if required not in kernel_raw:
                    raise ConfigError(
                        f"pack '{pack_raw['name']}' kernel entry missing required key "
                        f"'{required}': {kernel_raw!r}"
                    )
            # Type-guard before the dict merges below: `dict("oops")` raises an
            # uncaught ValueError from deep inside the merge, naming neither
            # the kernel nor the key.
            _require_mapping(
                kernel_raw["kernel_source"],
                f"pack '{pack_raw['name']}' kernel '{kernel_raw['name']}' "
                f"kernel_source",
            )
            for key in ("spec", "build"):
                if key in kernel_raw["kernel_source"]:
                    _require_mapping(
                        kernel_raw["kernel_source"][key],
                        f"pack '{pack_raw['name']}' kernel '{kernel_raw['name']}' "
                        f"kernel_source.{key}",
                    )
            if "metadata" in kernel_raw:
                _require_mapping(
                    kernel_raw["metadata"],
                    f"pack '{pack_raw['name']}' kernel '{kernel_raw['name']}' metadata",
                )
            ks_raw = {**defaults, **kernel_raw["kernel_source"]}
            ks_raw.pop("spec", None)
            ks_raw["spec"] = {
                **default_spec,
                **dict(kernel_raw["kernel_source"].get("spec", {})),
            }
            if "kind" not in ks_raw:
                raise ConfigError(
                    f"pack '{pack_raw['name']}' kernel '{kernel_raw['name']}': "
                    "kernel_source missing required key 'kind' and the pack declares "
                    "no kernel_defaults.kind."
                )
            # An embedded_source has no entry a launch could override, so name
            # the key rather than let the closed key set reject it.
            kind = ks_raw["kind"]
            if "launches" in ks_raw and not (
                isinstance(kind, str) and kind in _KNOWN_LAUNCH_OVERRIDE
            ):
                raise ConfigError(
                    f"pack '{pack_raw['name']}' kernel '{kernel_raw['name']}': "
                    f"'launches' is only valid on a kernel_source (or "
                    f"kernel_defaults) of kind {sorted(_KNOWN_LAUNCH_OVERRIDE)}, but "
                    f"the kind is {kind!r}."
                )
            # The one gate every kernel reaches, hand-authored or expanded.
            # An expanded kernel's `kernel_source` is generated, so it names
            # the authored mapping instead -- see `_AUTHORED_KERNEL_SOURCE`.
            authored_where, authored_source = kernel_raw.get(
                _AUTHORED_KERNEL_SOURCE,
                (
                    f"pack '{pack_raw['name']}' kernel "
                    f"'{kernel_raw['name']}' kernel_source",
                    kernel_raw["kernel_source"],
                ),
            )
            # A key an expander consumed is not a kernel_source key of this
            # kernel -- see `_EXPANDER_CONSUMED_DEFAULTS`.
            consumed = kernel_raw.get(_EXPANDER_CONSUMED_DEFAULTS, frozenset())
            authored_defaults = {
                key: value for key, value in defaults.items() if key not in consumed
            }
            # The defaults are a pack-level block judged against one kernel's
            # merged kind, so the diagnostic names both: the block alone may be
            # correct for the kernel it was written for.
            for source_keys, source_where in (
                (
                    authored_defaults,
                    f"pack '{pack_raw['name']}' kernel_defaults (as merged for "
                    f"kernel '{kernel_raw['name']}')",
                ),
                (authored_source, authored_where),
            ):
                _check_kernel_source_keys(source_keys, ks_raw["kind"], source_where)
            if "target" in ks_raw and ks_raw["target"] not in ROCKE_TARGETS:
                raise ConfigError(
                    f"pack '{pack_raw['name']}' kernel '{kernel_raw['name']}' "
                    f"kernel_source.target is {ks_raw['target']!r}, which hkp_pack "
                    f"does not compile for. Known targets: {list(ROCKE_TARGETS)} "
                    f"('native' builds for the shard arch, 'generic' for its LLVM "
                    f"generic processor)."
                )
            kernel_source = KernelSource(
                kind=ks_raw["kind"],
                source_file=ks_raw.get("source_file", ""),
                entry_point=ks_raw.get("entry_point", ""),
                source=ks_raw.get("source", ""),
                entry=ks_raw.get("entry", ""),
                build=dict(ks_raw.get("build", {})),
                builder=ks_raw.get("builder", ""),
                spec=dict(ks_raw.get("spec", {})),
                target=ks_raw.get("target", ""),
                file=ks_raw.get("file", ""),
                symbol=ks_raw.get("symbol", ""),
            )
            if "launches" in ks_raw:
                kernel_source.launches = _build_launches(
                    ks_raw["launches"],
                    kernel_source,
                    kmd_field_names,
                    f"pack '{pack_raw['name']}' kernel '{kernel_raw['name']}' "
                    f"kernel_source",
                )
            kernels.append(
                KernelSpec(
                    name=kernel_raw["name"],
                    kernel_source=kernel_source,
                    metadata=dict(kernel_raw.get("metadata", {})),
                    priority=kernel_raw.get("priority", 0),
                    arch=_unique_arch(
                        kernel_raw.get("arch", []),
                        f"pack '{pack_raw['name']}' kernel "
                        f"'{kernel_raw['name']}' arch",
                    ),
                    default=_default_marker(
                        kernel_raw.get("default", False),
                        f"pack '{pack_raw['name']}' kernel '{kernel_raw['name']}'",
                    ),
                    provenance=_kernel_provenance(
                        kernel_raw.get("provenance", {}),
                        f"pack '{pack_raw['name']}' kernel '{kernel_raw['name']}'",
                    ),
                )
            )
        packs.append(
            PackSpec(
                name=pack_raw["name"],
                kernels=kernels,
                arch=_unique_arch(
                    pack_raw.get("arch", []), f"pack '{pack_raw['name']}' arch"
                ),
                discriminator=pack_raw.get("discriminator", ""),
                dispatch=_pack_dispatch(pack_raw),
                slot=pack_raw.get("slot", ""),
            )
        )

    # Once over the whole engine rather than per pack: the scope of the check
    # is the scope of the identity it protects.
    _check_kernel_names_unique(packs)

    gm_raw = raw.get("graph_match") or {}
    _require_mapping(gm_raw, "graph_match")
    graph_match = GraphMatchSpec(
        shape=gm_raw.get("shape", "shared_shape"),
        discriminator=gm_raw.get("discriminator", "none"),
    )

    # Before the `dict()` below, which would raise a bare "dictionary update
    # sequence" ValueError from a scalar and preempt the shaped diagnostic.
    specialization_raw = raw.get("specialization") or {}
    _require_specialization_mapping(specialization_raw)
    if "reduction" in raw:
        # A slotted engine declares its KMD fields per slot, so `reduction` names
        # the union of the slots' fields.
        check_reduction(
            raw["reduction"],
            kmd_fields=(
                {f.name for slot in slots for f in slot.kmd_fields}
                if slotted
                else {f.name for f in kmd_fields}
            ),
            slotted=slotted,
        )

    config = IngestorConfig(
        engine=engine,
        kmd_fields=kmd_fields,
        packs=packs,
        graph_match=graph_match,
        dialect=raw.get("dialect", DIALECT_DIRECT_LOAD),
        kernel_source_kind=raw.get("kernel_source_kind", KERNEL_SOURCE_KIND_EMBEDDED),
        workspace_policy=raw.get("workspace_policy", "none"),
        authored_subpath=raw.get("authored_subpath", ""),
        specialization=dict(specialization_raw),
        reduction=dict(raw.get("reduction") or {}),
        slots=slots,
    )
    config.engine.trained_catalog_sha256 = _load_trained_catalog_sha256(
        engine_raw, config.engine.heuristics
    )
    config.engine.trained_codegen = _load_trained_codegen(
        engine_raw, config.engine.heuristics
    )

    _validate_config(config)

    return config


def _read_kmd_fields(raw_fields: list, where: str) -> list:
    """The ``KmdField`` list one ``kmd_fields`` section (the engine's, or a
    slot's) declares."""
    kmd_fields = []
    for raw_field in raw_fields:
        for required in ("name", "type"):
            if required not in raw_field:
                raise ConfigError(
                    f"{where} entry missing required key '{required}': {raw_field!r}"
                )
        kmd_fields.append(
            KmdField(
                name=raw_field["name"],
                type=raw_field["type"],
                default_value=raw_field.get("default_value"),
                builder_default=raw_field.get("builder_default", False),
            )
        )
        if not isinstance(kmd_fields[-1].builder_default, bool):
            raise ConfigError(
                f"{where} entry '{raw_field['name']}' declares builder_default "
                f"{kmd_fields[-1].builder_default!r}; it must be true or false."
            )
        if kmd_fields[-1].builder_default and kmd_fields[-1].is_mandatory:
            raise ConfigError(
                f"{where} entry '{raw_field['name']}' declares builder_default "
                f"without a default_value. builder_default lets a kernel omit the "
                f"field, which only a KMD default_value can then decide."
            )
    return kmd_fields


def _load_slots(raw: dict, engine_raw: dict) -> list:
    """Read the ``slots`` section (RFC 0021 §4); empty when the config has none.

    With ``slots`` present the selection members move into the slots, so the
    engine-level ``kmd_fields``, ``engine.knobs`` and ``specialization`` must be
    absent, as the loader refuses them beside ``slots`` in a UED.
    """
    if "slots" not in raw:
        return []
    for member, present in (
        ("kmd_fields", "kmd_fields" in raw),
        ("specialization", "specialization" in raw),
        ("engine.knobs", "knobs" in engine_raw),
    ):
        if present:
            raise ConfigError(
                f"key '{member}' must not appear beside 'slots'; declare it per slot "
                f"(slots[].{member.rsplit('.', 1)[-1]})."
            )
    if engine_raw.get("heuristic", "none") != "none":
        raise ConfigError(
            f"engine.heuristic '{engine_raw['heuristic']}' must not appear beside "
            f"'slots': a slotted engine declares its rankers per slot "
            f"(slots[].ranker). Remove it."
        )
    if not raw["slots"]:
        raise ConfigError("'slots' must declare at least one slot.")
    slots = []
    for index, slot_raw in enumerate(raw["slots"]):
        if "name" not in slot_raw:
            raise ConfigError(f"slots[{index}] missing required key 'name'.")
        name = slot_raw["name"]
        where = f"slots[{name}]"
        ranker = slot_raw.get("ranker", False)
        if not isinstance(ranker, bool):
            raise ConfigError(
                f"{where}.ranker must be true or false; got "
                f"{type(ranker).__name__} ({ranker!r})."
            )
        specialization = slot_raw.get("specialization") or {}
        _require_specialization_mapping(specialization)
        kmd_fields = _read_kmd_fields(
            slot_raw.get("kmd_fields", []), f"{where}.kmd_fields"
        )
        names = [kmd_field.name for kmd_field in kmd_fields]
        # A walk rather than a set: a name YAML read as a list or mapping is unhashable.
        repeated: list = []
        for position, field_name in enumerate(names):
            if field_name in names[:position] and field_name not in repeated:
                repeated.append(field_name)
        if repeated:
            raise ConfigError(
                f"{where}.kmd_fields declares {repeated} more than once. A slot's KMD "
                f"holds each field once; a repeat leaves its type ambiguous."
            )
        heuristics = _load_slot_heuristics(slot_raw, where, ranker)
        slots.append(
            SlotSpec(
                name=name,
                kmd_fields=kmd_fields,
                knobs=_require_sequence(slot_raw.get("knobs"), f"{where}.knobs"),
                ranker=ranker,
                specialization=dict(specialization),
                heuristics=heuristics,
                trained_catalog_sha256=_load_trained_catalog_sha256(
                    slot_raw, heuristics, where
                ),
                trained_codegen=_load_trained_codegen(slot_raw, heuristics, where),
            )
        )
    _check_slot_names(slots)
    return slots


def _load_slot_heuristics(slot_raw: dict, where: str, ranker: bool) -> dict:
    """Read ``slots[].heuristics``: the per-arch trained rankers `uhd_gen promote`
    binds into the slot's ``sort_kernel_catalog`` beside the native ``default``.
    Absent is ``{}``. A slot ranks only its catalog (no ``predict_engine``, which is
    engine-level, and no ``predict_applicable_kernels``, which slots do not carry)."""
    raw = slot_raw.get("heuristics")
    if raw is None:
        return {}
    scope = f"{where}.heuristics"
    native_missing = (
        None
        if ranker
        else f"{scope}.sort_kernel_catalog is set but {where}.ranker is not true; the "
        f"arch entries follow the slot's native 'default' UHD, which only a ranker slot "
        f"emits."
    )
    return _read_heuristic_bindings(
        raw,
        scope,
        ("sort_kernel_catalog",),
        "a slot binds only 'sort_kernel_catalog' (predict_engine is engine-level, and "
        "slots carry no predict_applicable_kernels)",
        native_missing,
    )


def _check_slot_names(slots: list) -> None:
    """RFC 0021 §4's slot-name rules, with the loader's messages so an author sees
    the same text from either tool. Runs before packs name their slots."""
    seen: list = []
    for slot in slots:
        if not isinstance(slot.name, str) or not SLOT_NAME_PATTERN.match(slot.name):
            raise ConfigError(
                f"slot name {slot.name!r} in slots must match ^[a-z][a-z0-9_]*$"
            )
        if slot.name == RESERVED_SLOT_NAME:
            raise ConfigError(
                f"slot name '{RESERVED_SLOT_NAME}' in slots is reserved for "
                f"engine-wide knobs"
            )
        if slot.name in seen:
            raise ConfigError(
                f"slot name '{slot.name}' is declared more than once in slots"
            )
        seen.append(slot.name)


def _pack_slot(pack_raw: dict, slotted: bool, slots_by_name: dict):
    """The slot a pack serves: required of every pack of a slotted engine and
    forbidden otherwise (RFC 0021 §4). None for an unslotted engine."""
    name = pack_raw["name"]
    if not slotted:
        if "slot" in pack_raw:
            raise ConfigError(
                f"pack '{name}' declares slot {pack_raw['slot']!r}, but this config "
                f"declares no 'slots'."
            )
        return None
    if "slot" not in pack_raw:
        raise ConfigError(
            f"pack '{name}' declares no 'slot', which every pack of a slotted "
            f"engine must (slots: {sorted(slots_by_name)})."
        )
    if not isinstance(pack_raw["slot"], str):
        raise ConfigError(
            f"pack '{name}' declares slot {pack_raw['slot']!r}, which must be a slot "
            f"name (a string; slots: {sorted(slots_by_name)})."
        )
    slot = slots_by_name.get(pack_raw["slot"])
    if slot is None:
        raise ConfigError(
            f"pack '{name}' names slot {pack_raw['slot']!r}, which this config does "
            f"not declare (slots: {sorted(slots_by_name)})."
        )
    return slot


def _check_kernel_names_unique(packs: list) -> None:
    """Require a unique kernel name per engine, hand-authored or expanded.

    Engine-scoped because the loader collects an engine's packs into one
    ``DescriptorSet`` by engine id, and de-duplication keys on metadata rather
    than the name.
    """
    packs_by_name: dict = {}
    for pack in packs:
        for kernel in pack.kernels:
            packs_by_name.setdefault(kernel.name, []).append(pack.name)
    collisions = {
        name: where for name, where in packs_by_name.items() if len(where) > 1
    }
    if not collisions:
        return
    # The pack list is de-duplicated for display while the count is not: a name
    # twice in one pack reads "x2 in pack(s) 'p'", which says both halves.
    shown = ", ".join(
        f"{name!r} x{len(where)} in pack(s) "
        + ", ".join(repr(p) for p in dict.fromkeys(where))
        for name, where in sorted(collisions.items())[:3]
    )
    more = f" (+{len(collisions) - 3} more)" if len(collisions) > 3 else ""
    raise ConfigError(
        f"this engine declares {len(collisions)} duplicated kernel name(s): "
        f"{shown}{more}. Kernel names must be unique across every pack of one "
        f"engine: nothing downstream catches a collision, so the entries ship as "
        f"descriptors that cannot be told apart in a log or a failure message. If "
        f"these came from a 'variants' group, its name template omits a field the "
        f"shapes differ in -- add that field to the template, or a per-arm 'tag' "
        f"that distinguishes them."
    )


def _expand_axis_kernels(pack_raw: dict, kmd_field_names: set) -> list:
    """Expand a pack's ``axes`` cross-product into ordinary kernel dicts at load
    time, indistinguishable downstream from hand-authored ones. Returns ``[]``
    if the pack declares no ``axes``."""
    axes_raw = pack_raw.get("axes")
    pack_name = pack_raw.get("name", "<unnamed>")
    template = pack_raw.get("kernel_template")
    if not axes_raw:
        if template:
            raise ConfigError(
                f"pack '{pack_name}' declares 'kernel_template' but no 'axes'. "
                f"kernel_template only has effect as the cross-product source for "
                f"axis expansion -- with no axes there is nothing to expand it "
                f"against, and it would silently produce zero kernels. Add an "
                f"'axes' mapping, or author the kernel directly under 'kernels' "
                f"and remove kernel_template."
            )
        return []
    if not isinstance(axes_raw, dict):
        raise ConfigError(
            f"pack '{pack_name}' 'axes' must be a mapping of axis name to a "
            f"non-empty list of values, got {axes_raw!r}."
        )
    if not template or "kernel_source" not in template:
        raise ConfigError(
            f"pack '{pack_name}' declares 'axes' but no 'kernel_template' with a "
            f"'kernel_source' -- axis expansion needs exactly one template kernel "
            f"to vary; without it there is nothing to cross the axes against."
        )
    _require_mapping(
        template["kernel_source"], f"pack '{pack_name}' kernel_template kernel_source"
    )

    # Sorted once: naming and value-list order below both walk axis names in
    # this fixed order, which makes the encoded name a deterministic function
    # of the combination rather than of dict iteration order.
    axis_names = sorted(axes_raw)
    for axis_name in axis_names:
        if axis_name not in kmd_field_names:
            raise ConfigError(
                f"pack '{pack_name}' axes names '{axis_name}', which no "
                f"kmd_fields entry declares. An axis expands into per-kernel "
                f"metadata, and an undeclared metadata field drops the whole "
                f"pack at resolveDescriptorSets() -- the same failure pre-mint "
                f"check #3 guards against for a hand-authored kernel; expansion "
                f"must not manufacture a config that check would have rejected "
                f"if written out by hand."
            )
        values = axes_raw[axis_name]
        if not isinstance(values, list) or not values:
            raise ConfigError(
                f"pack '{pack_name}' axis '{axis_name}' must be a non-empty "
                f"list of values, got {values!r}. An empty axis's cross-product "
                f"is empty, which would silently expand this pack to ZERO "
                f"kernels instead of failing loudly."
            )
        if len(values) == 1:
            message = (
                f"pack '{pack_name}' axis '{axis_name}' has a single value "
                f"{values!r}. A one-valued axis contributes nothing to the "
                f"cross-product -- it is enumeration wearing a costume, and "
                f"usually means either a typo (a second intended value never "
                f"added) or a value that belongs in kernel_defaults instead."
            )
            _warnings.warn(message, UserWarning, stacklevel=3)

    template_name = template.get("name", pack_name)
    template_spec = dict(template["kernel_source"].get("spec", {}) or {})
    template_metadata = dict(template.get("metadata", {}) or {})
    value_lists = [axes_raw[name] for name in axis_names]

    expanded = []
    for combo in itertools.product(*value_lists):
        axis_values = dict(zip(axis_names, combo))
        # The name encodes every axis value in this fixed order, making each
        # cross-product entry's name an injective function of its combination.
        suffix = "_".join(f"{name}{axis_values[name]}" for name in axis_names)
        kernel_name = f"{template_name}.{suffix}"

        kernel_source = {
            key: value
            for key, value in template["kernel_source"].items()
            if key != "spec"
        }
        spec = dict(template_spec)
        for axis_name, value in axis_values.items():
            spec.setdefault(axis_name, value)
        # Written for every kind and owned by `rocke` alone: a kind that reads
        # no spec drops it when the descriptor is written. This generated key
        # must not be read back as authored -- see `_AUTHORED_KERNEL_SOURCE`.
        kernel_source["spec"] = spec

        metadata = dict(template_metadata)
        for axis_name, value in axis_values.items():
            metadata.setdefault(axis_name, value)

        expanded.append(
            {
                "name": kernel_name,
                "kernel_source": kernel_source,
                "metadata": metadata,
                "priority": template.get("priority", 0),
                "arch": list(template.get("arch", [])),
                _AUTHORED_KERNEL_SOURCE: (
                    f"pack '{pack_name}' kernel_template kernel_source",
                    template["kernel_source"],
                ),
            }
        )
    return expanded


def _require_sequence(
    value, scope: str, what: str = "field names", allow_null: bool = True
) -> list:
    """Require a list of names: a bare string is valid YAML and iterates as
    characters, so ``policy_knobs: use_exp2_fast`` is never recognised. A null is an
    empty list unless ``allow_null`` is False, for a key where only absence means
    "no list"."""
    if value is None and allow_null:
        return []
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise ConfigError(
            f"{scope} must be a list of {what}; got "
            f"{type(value).__name__} ({value!r}). A bare string iterates as "
            f"characters, which silently does nothing."
        )
    return list(value)


#: The UED roles `uhd_gen promote --role` binds per arch, in the order it accepts them.
HEURISTIC_ROLES = (
    "sort_kernel_catalog",
    "predict_engine",
    "predict_applicable_kernels",
)

#: One concrete architecture name. Mirrors `device_probe.ARCH_SHAPE` and its family-word
#: refusal (tools/device_probe.py), which `codegen` cannot import; a test pins the two.
_ARCH_TOKEN = re.compile(r"gfx[0-9a-f]{3,}(?:-[a-z]+)*")
_ARCH_FAMILY_WORD = re.compile(r"-(?:generic|all|dcgpu|dgpu|igpu)(?:-|$)")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _is_arch_token(text) -> bool:
    return (
        isinstance(text, str)
        and _ARCH_TOKEN.fullmatch(text) is not None
        and not _ARCH_FAMILY_WORD.search(text)
    )


def _load_heuristics(engine_raw: dict, slotted: bool) -> dict:
    """Read ``engine.heuristics``: role -> arch -> UHD ids, as `uhd_gen promote`
    writes them into the UED. Absent is ``{}``, which emits nothing."""
    raw = engine_raw.get("heuristics")
    if raw is None:
        return {}
    scope = "engine.heuristics"
    if slotted:
        raise ConfigError(
            f"{scope} is set on a slotted engine; a slotted engine binds its rankers "
            f"per slot (slots[].ranker, slots[].heuristics), so per-arch engine "
            f"bindings are not supported."
        )
    native_missing = (
        f"{scope}.sort_kernel_catalog is set but engine.heuristic is 'none'; "
        f"the arch entries follow the native 'default' UHD, which 'none' omits."
        if engine_raw.get("heuristic") == "none"
        else None
    )
    return _read_heuristic_bindings(
        raw,
        scope,
        HEURISTIC_ROLES,
        f"expected one of {list(HEURISTIC_ROLES)} (the roles `uhd_gen promote --role` "
        f"accepts)",
        native_missing,
    )


def _read_heuristic_bindings(
    raw, scope: str, roles, roles_hint: str, native_missing: str | None
) -> dict:
    """role -> arch -> UHD ids under ``scope``, as `uhd_gen promote` writes them.
    @p native_missing refuses a ``sort_kernel_catalog`` binding when the owner emits
    no native ``default`` for the arch entries to follow."""
    _require_mapping(raw, scope)
    heuristics = {}
    for role, arches in raw.items():
        if role not in roles:
            raise ConfigError(f"{scope} names role {role!r}; {roles_hint}.")
        _require_mapping(arches, f"{scope}.{role}")
        if not arches:
            raise ConfigError(f"{scope}.{role} is empty; bind at least one arch.")
        if role == "sort_kernel_catalog" and native_missing is not None:
            raise ConfigError(native_missing)
        bound = {}
        for arch, ids in arches.items():
            key = f"{scope}.{role}.{arch}"
            if arch == "default":
                if role == "sort_kernel_catalog":
                    raise ConfigError(
                        f"{key}: the generator owns sort_kernel_catalog.default (the "
                        f"native UHD from engine.heuristic); bind arch keys only."
                    )
            elif not _is_arch_token(arch):
                raise ConfigError(
                    f"{scope}.{role} key {arch!r} is not one concrete gfx architecture "
                    f"name (e.g. gfx942) or 'default'."
                )
            ids = _require_sequence(ids, key, "UHD ids")
            if not ids:
                raise ConfigError(f"{key} is an empty list; bind at least one UHD id.")
            for uhd in ids:
                if not isinstance(uhd, str) or not _UUID.fullmatch(uhd):
                    raise ConfigError(f"{key} holds {uhd!r}, which is not a UUID.")
            if len(set(ids)) != len(ids):
                raise ConfigError(f"{key} repeats a UHD id: {ids!r}.")
            bound[arch] = ids
        heuristics[role] = bound
    return heuristics


def _drop_tag_slot(match) -> str:
    """Replace a `{tag}` slot and ONE adjacent separator when the tag is empty.

    `_x_` -> `_`, `_x` -> `` , `x_` -> ``, `x` -> ``. Keeping one separator when the
    slot sits between two rendered parts is what stops `a_{tag}_b` becoming `ab`.
    """
    text = match.group(0)
    leading = text.startswith("_")
    trailing = text.endswith("_")
    return "_" if leading and trailing else ""


#: A ``knob_set`` arm's own keys, which are NOT spec fields. Everything else in
#: an arm is written into the kernel's ``kernel_source.spec``.
_ARM_CONTROL_KEYS = frozenset({"tag", "ordinal_offset", "metadata", "default"})
#: A shape entry's own keys, likewise not spec fields.
_SHAPE_CONTROL_KEYS = frozenset({"knobs", "resolved", "ordinal"})


def _expand_variant_kernels(pack_raw: dict, kmd_field_names: dict) -> list:
    """Expand a pack's ``variants`` groups into ordinary kernel dicts at load
    time, crossing each shape list with a named knob set. Returns ``[]`` if the
    pack declares no ``variants``.

    A knob absent from an arm is absent from the emitted
    ``kernel_source.spec``, meaning the kernel's policy decides it at build
    time -- not the same as pinning ``false``, though both reach metadata as
    ``0`` -- so the shape records the policy's answer under ``resolved``.
    """
    groups = pack_raw.get("variants")
    pack_name = pack_raw.get("name", "<unnamed>")
    if not groups:
        return []
    if not isinstance(groups, list):
        raise ConfigError(
            f"pack '{pack_name}' 'variants' must be a list of groups, got "
            f"{type(groups).__name__}."
        )
    expanded = []
    for position, group in enumerate(groups):
        expanded.extend(
            _expand_one_variant_group(
                group,
                position,
                pack_name,
                kmd_field_names,
                (pack_raw.get("kernel_defaults") or {}).get("spec") or {},
            )
        )
    return expanded


def _expand_one_variant_group(
    group: dict,
    position: int,
    pack_name: str,
    kmd_field_names: dict,
    pack_spec_defaults: dict | None = None,
) -> list:
    """One ``variants[]`` group -> the kernel dicts it stands for."""
    where = f"pack '{pack_name}' variants[{position}]"
    if not isinstance(group, dict):
        raise ConfigError(f"{where} must be a mapping, got {type(group).__name__}.")
    unknown = sorted(set(group) - _KNOWN_VARIANT_GROUP)
    if unknown:
        raise ConfigError(
            f"{where} declares {unknown}, which this loader does not read. Known "
            f"keys: {sorted(_KNOWN_VARIANT_GROUP)}."
        )
    for required in ("name", "metadata", "knob_sets", "shapes"):
        if required not in group:
            raise ConfigError(f"{where} is missing required key '{required}'.")

    name_template = group["name"]
    metadata_fields = list(group["metadata"])
    vocabulary = dict(group.get("vocabulary") or {})
    # Knobs the kernel's own policy decides when the spec leaves them absent.
    # Naming them makes "absent" legible as a third state and obliges each
    # shape to state what the policy resolved to.
    policy_knobs = set(
        _require_sequence(group.get("policy_knobs"), f"{where} policy_knobs")
    )
    # A key naming a field the group does not emit has no effect: a mistyped
    # `vocabulary` entry leaves the builder's spelling in the metadata, which
    # loads cleanly, reconciles on every count, and matches nothing.
    for label, names in (
        ("vocabulary", sorted(vocabulary)),
        ("policy_knobs", sorted(policy_knobs)),
    ):
        stray = [n for n in names if n not in metadata_fields]
        if stray:
            raise ConfigError(
                f"{where} {label} names {stray}, which this group's 'metadata' list "
                f"does not carry, so it would have no effect. Declared metadata: "
                f"{metadata_fields}."
            )
    spec_order = list(_require_sequence(group.get("spec_order"), f"{where} spec_order"))
    # Spec fields constant across this group. Distinct from pack-level
    # `kernel_defaults.spec` because the emitted spec's key order differs
    # between groups of one set, and order is part of the descriptor bytes.
    if group.get("spec_defaults") is not None:
        _require_mapping(group["spec_defaults"], f"{where} spec_defaults")
    spec_defaults = {
        **(pack_spec_defaults or {}),
        **dict(group.get("spec_defaults") or {}),
    }
    for field_name, mapping in vocabulary.items():
        _require_mapping(mapping, f"{where} vocabulary['{field_name}']")

    undeclared = sorted(set(metadata_fields) - set(kmd_field_names))
    if undeclared:
        raise ConfigError(
            f"{where} lists {undeclared} in 'metadata', which no kmd_fields entry "
            f"declares. An undeclared metadata field drops the WHOLE pack at "
            f"resolveDescriptorSets(), so expansion must not manufacture one."
        )

    knob_sets = group["knob_sets"]
    if not isinstance(knob_sets, dict) or not knob_sets:
        raise ConfigError(
            f"{where} 'knob_sets' must be a non-empty mapping of set name to a "
            f"non-empty list of arms."
        )
    for set_name, arms in knob_sets.items():
        if not isinstance(arms, list) or not arms:
            raise ConfigError(
                f"{where} knob_set '{set_name}' must be a non-empty list of arms, "
                f"got {arms!r}. An empty set expands its shapes to ZERO kernels "
                f"instead of failing here."
            )

    # Spec values every shape is crossed with, first axis outermost, so a list
    # shared by every shape (a head-size bucket list) is stated once instead of
    # being copied into one shape entry per value.
    if group.get("shape_axes") is not None:
        _require_mapping(group["shape_axes"], f"{where} shape_axes")
    shape_axes = dict(group.get("shape_axes") or {})
    for axis, values in shape_axes.items():
        if axis in _SHAPE_CONTROL_KEYS or (
            spec_order and axis not in spec_order and axis not in spec_defaults
        ):
            raise ConfigError(
                f"{where} shape_axes names '{axis}', which is not a field named in "
                f"this group's spec_order. An axis value is written into every "
                f"shape's spec, so a control key or a misspelled field would change "
                f"the binary the descriptor names."
            )
        if not isinstance(values, list) or not values:
            raise ConfigError(
                f"{where} shape_axes['{axis}'] must be a non-empty list of values, "
                f"got {values!r}. An empty axis expands every shape to ZERO kernels "
                f"instead of failing here."
            )
    axis_points = [
        dict(zip(shape_axes, point))
        for point in itertools.product(*shape_axes.values())
    ]

    # A group-level arch restricts every kernel the group expands to, the same
    # as a hand-authored kernel's own `arch`: it must stay within the pack's,
    # and an absent one inherits the pack's.
    group_arch = _unique_arch(group.get("arch", []), f"{where} arch")
    expanded = []
    for index, shape in enumerate(group["shapes"]):
        shape_where = f"{where} shapes[{index}]"
        if not isinstance(shape, dict):
            raise ConfigError(
                f"{shape_where} must be a mapping, got {type(shape).__name__}."
            )
        set_name = shape.get("knobs")
        if set_name not in knob_sets:
            raise ConfigError(
                f"{shape_where} names knob_set {set_name!r}, which this group does "
                f"not declare. Declared: {sorted(knob_sets)}."
            )
        # A near-miss control key (`ordinl` for `ordinal`) would otherwise fall
        # through into the spec, changing the binary the descriptor names while
        # the config still loads. Only checkable where the group declares
        # `spec_order`, which enumerates its spec fields.
        if spec_order:
            allowed = set(spec_order) | set(spec_defaults) | _SHAPE_CONTROL_KEYS
            stray = sorted(k for k in shape if k not in allowed)
            if stray:
                raise ConfigError(
                    f"{shape_where} declares {stray}, which is neither a control key "
                    f"({sorted(_SHAPE_CONTROL_KEYS)}) nor a field named in this "
                    f"group's spec_order. A misspelled control key becomes a spec "
                    f"field silently, which changes the binary the descriptor names."
                )
        if shape.get("resolved") is not None:
            _require_mapping(shape["resolved"], f"{shape_where} resolved")
        resolved = dict(shape.get("resolved") or {})
        ordinal = shape.get("ordinal", 0)
        for point in axis_points:
            overlap = sorted(set(point) & set(shape))
            if overlap:
                raise ConfigError(
                    f"{shape_where} states {overlap}, which this group's shape_axes "
                    f"already supply. Either the axis or the shape decides a field, "
                    f"never both."
                )
            shape_spec = {
                **spec_defaults,
                **point,
                **{
                    key: value
                    for key, value in shape.items()
                    if key not in _SHAPE_CONTROL_KEYS
                },
            }
            for arm in knob_sets[set_name]:
                kernel = _expand_one_arm(
                    arm,
                    shape_spec,
                    resolved,
                    ordinal,
                    name_template,
                    metadata_fields,
                    vocabulary,
                    policy_knobs,
                    spec_order,
                    shape_where,
                    kmd_field_names,
                )
                if group_arch:
                    kernel["arch"] = list(group_arch)
                expanded.append(kernel)
    return expanded


def _expand_one_arm(
    arm: dict,
    shape_spec: dict,
    resolved: dict,
    ordinal: int,
    name_template: str,
    metadata_fields: list,
    vocabulary: dict,
    policy_knobs: set,
    spec_order: list,
    shape_where: str,
    kmd_types: dict,
) -> dict:
    """One (shape, arm) pair -> one kernel dict."""
    if not isinstance(arm, dict):
        raise ConfigError(
            f"{shape_where}: every knob_set arm must be a mapping, got "
            f"{type(arm).__name__}."
        )
    # Only checkable where the group declares `spec_order`, which is what enumerates
    # its spec fields; `shape_spec` carries the group's and pack's spec defaults.
    if spec_order:
        allowed = set(spec_order) | set(shape_spec) | _ARM_CONTROL_KEYS
        stray = sorted(key for key in arm if key not in allowed)
        if stray:
            raise ConfigError(
                f"{shape_where}: a knob_set arm declares {stray}, which is neither "
                f"a control key ({sorted(_ARM_CONTROL_KEYS)}) nor a field named in "
                f"this group's spec_order. A misspelled control key becomes a spec "
                f"field silently, which changes the binary the descriptor names."
            )
    if arm.get("metadata") is not None:
        # A group's `metadata` is a list of field names while an arm's is a
        # mapping of field to value: same key, one level apart.
        _require_mapping(arm["metadata"], f"{shape_where}: knob_set arm metadata")
    arm_metadata = dict(arm.get("metadata") or {})
    arm_spec = {k: v for k, v in arm.items() if k not in _ARM_CONTROL_KEYS}
    spec = {**shape_spec, **arm_spec}
    if spec_order:
        # The emitted spec's key order is part of the descriptor bytes, and the
        # shipped sets use an order that is neither the shape's nor sorted.
        # Stating it per group reproduces those bytes without reordering.
        ordered = {key: spec[key] for key in spec_order if key in spec}
        ordered.update({k: v for k, v in spec.items() if k not in ordered})
        spec = ordered

    metadata = {}
    for field_name in metadata_fields:
        if field_name in arm_metadata:
            # The arm states the matcher-visible value directly, which is how a
            # knob the spec does not carry gets swept: pinning one changes the
            # selected descriptor without changing the binary.
            value = arm_metadata[field_name]
        # Not `field_name in spec`: a spec key present with value None means
        # the kernel's policy decides at build time, the same tri-state as
        # omitting it (`registry_enumerator.build_config` dumps the builder's
        # dataclass, so every unset policy knob arrives present-and-None).
        elif spec.get(field_name) is not None:
            value = spec[field_name]
        elif field_name in resolved:
            # Absent from the spec but known: the binary is definite and the
            # shape says what it is. Otherwise the loader would use the KMD
            # default_value as the catalog key while the kernel was compiled
            # from the builder's own default.
            value = resolved[field_name]
        elif field_name in policy_knobs:
            raise ConfigError(
                f"{shape_where}: '{field_name}' is a policy knob left absent "
                f"from the spec, so the kernel's own policy decides it at build "
                f"time -- but this shape's 'resolved' block does not say what it "
                f"decided. The matcher compares metadata, and an absent knob "
                f"resolves to the KMD default_value, which can select a "
                f"different binary than the descriptor was built from."
            )
        else:
            raise ConfigError(
                f"{shape_where}: metadata field '{field_name}' is in neither the "
                f"shape, the arm, nor 'resolved'. Nothing here decides its value."
            )
        if isinstance(value, bool) and kmd_types[field_name] == "int":
            value = int(value)
        elif kmd_types[field_name] == "float" and type(value) in (int, float):
            value = float(value)
        if field_name in vocabulary and isinstance(value, str):
            # The matcher compares the hipDNN spelling; the spec carries the
            # builder's. Copying one over the other declines every graph while
            # the engine still loads and every count reconciles. Either spelling
            # is accepted: a builder spelling is mapped, a matcher spelling is
            # kept, since an arm's `metadata` and a shape's `resolved` state
            # matcher-visible values directly.
            mapping = vocabulary[field_name]
            if value in mapping:
                value = mapping[value]
            elif value not in mapping.values():
                raise ConfigError(
                    f"{shape_where}: metadata field '{field_name}' has value "
                    f"{value!r}, which this group's vocabulary neither maps nor "
                    f"lists as a matcher spelling. Mapped: "
                    f"{sorted(map(str, mapping))}; matcher spellings: "
                    f"{sorted(map(str, mapping.values()))}."
                )
        metadata[field_name] = value

    # A bool renders as `True`/`False` under str.format, but every shipped
    # grammar spells these flags `c1`/`p0`. Normalise so a template slot reads
    # the same as the metadata mirror of the same field.
    fields = {k: int(v) if isinstance(v, bool) else v for k, v in spec.items()}
    fields.update({f"md_{k}": v for k, v in metadata.items()})
    fields["ordinal"] = ordinal + arm.get("ordinal_offset", 0)
    try:
        fields["tag"] = str(arm.get("tag", "")).format(**fields)
        template = name_template
        if not fields["tag"]:
            # An empty tag would leave `..._p0__e1` or a trailing `_`. Drop one
            # adjacent separator from the template, where the slot's position
            # is known: a rendered-name fixup cannot tell its own separator
            # from one inside a value and could collide two kernels.
            template = re.sub(r"_?\{tag\}_?", _drop_tag_slot, template, count=1)
        name = template.format(**fields)
    except KeyError as exc:
        raise ConfigError(
            f"{shape_where}: the group's name template or tag names {exc}, which "
            f"neither the shape, the arm nor the resolved metadata provides. A name "
            f"built from a field that is not there cannot be unique."
        )
    except (ValueError, IndexError, AttributeError) as exc:
        raise ConfigError(
            f"{shape_where}: the group's name template {name_template!r} (tag "
            f"{arm.get('tag', '')!r}) could not be rendered: {exc}. Every slot must "
            f"be a plain {{field}} naming a spec field, an md_<field> metadata "
            f"mirror, {{tag}} or {{ordinal}}."
        )
    # An arm authors spec values, not kernel_source keys, so the authored
    # mapping is empty; a variant kernel's only authored kernel_source keys
    # come from the pack's `kernel_defaults`, checked separately. That check
    # must skip `spec`, the one `kernel_defaults` key this expander reads for
    # every kind, or a `variants` pack would be rejected under any kind but
    # `rocke`.
    return {
        "name": name,
        "kernel_source": {"spec": spec},
        "metadata": metadata,
        "default": _default_marker(arm.get("default", False), f"{shape_where} arm"),
        _AUTHORED_KERNEL_SOURCE: (shape_where, {}),
        _EXPANDER_CONSUMED_DEFAULTS: frozenset({"spec"}),
    }


def _default_marker(value, where: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(
            f"{where} 'default' must be true or false, got {value!r}. It marks the "
            f"cell's declared default variant, which variant reduction always keeps."
        )
    return value


#: Kernels per arch in one pack above which the AOT build is a red flag.
DEFAULT_AOT_BUDGET_PER_ARCH = 1000

_KNOWN_REDUCTION = frozenset(
    {"fields", "aot_budget_per_arch", "single_round_epsilon", "drift_multiplier"}
)

#: Reduction noise policy: the eps_min a one-round sweep assumes, and the multiple
#: of the measured round-to-round drift that eps_min takes when there are 2+ rounds.
DEFAULT_SINGLE_ROUND_EPSILON = 0.05
DEFAULT_DRIFT_MULTIPLIER = 2
_KNOWN_REDUCTION_FIELDS = frozenset({"feature", "performance", "ignored"})
_KNOWN_PERFORMANCE_KNOB = frozenset({"name", "divides", "unset_resolves_by"})


def _require_known_keys(value, known: frozenset, where: str) -> None:
    _require_mapping(value, where)
    unknown = sorted(set(value) - known)
    if unknown:
        raise ConfigError(
            f"{where} declares {unknown}, which this loader does not read. Known "
            f"keys: {sorted(known)}."
        )


def check_reduction(reduction, *, kmd_fields, slotted=False) -> None:
    """Validate a ``reduction`` block: ``fields.feature``/``performance``/``ignored``
    (each field in at most one), a ``divides`` target that is one of ``kmd_fields``
    (the engine's KMD field names, or the union of the slots' for a ``slotted``
    config, which also requires each ``feature`` name to be one of them), and a
    positive ``aot_budget_per_arch``."""
    _require_known_keys(reduction, _KNOWN_REDUCTION, "'reduction'")
    if "fields" not in reduction:
        raise ConfigError("'reduction' is missing required key 'fields'.")
    fields = reduction["fields"]
    _require_known_keys(fields, _KNOWN_REDUCTION_FIELDS, "'reduction.fields'")
    listed = []
    for key in ("feature", "ignored"):
        names = _require_sequence(fields.get(key), f"'reduction.fields.{key}'")
        if any(not isinstance(n, str) for n in names):
            raise ConfigError(
                f"'reduction.fields.{key}' must list field names; got {names!r}."
            )
        listed.extend(names)
    knobs = _require_sequence(
        fields.get("performance"), "'reduction.fields.performance'", what="knobs"
    )
    for index, knob in enumerate(knobs):
        where = f"'reduction.fields.performance[{index}]'"
        _require_known_keys(knob, _KNOWN_PERFORMANCE_KNOB, where)
        if not isinstance(knob.get("name"), str):
            raise ConfigError(f"{where} must name the knob under 'name'.")
        if "divides" in knob and not isinstance(knob["divides"], str):
            raise ConfigError(
                f"{where} 'divides' must name the shape field the knob divides; got "
                f"{knob['divides']!r}."
            )
        accessor = knob.get("unset_resolves_by")
        if accessor is not None and (
            not isinstance(accessor, str) or not accessor.isidentifier()
        ):
            raise ConfigError(
                f"{where} 'unset_resolves_by' must name one zero-argument accessor on "
                f"the spec; {accessor!r} is not an identifier."
            )
        listed.append(knob["name"])
    repeated = sorted({n for n in listed if listed.count(n) > 1})
    if repeated:
        raise ConfigError(
            f"'reduction.fields' lists {repeated} more than once. A field is a "
            f"feature, a performance knob or ignored; two classifications leave "
            f"reduction to guess which one holds."
        )
    budget = reduction.get("aot_budget_per_arch", DEFAULT_AOT_BUDGET_PER_ARCH)
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ConfigError(
            f"'reduction.aot_budget_per_arch' must be a positive integer; got "
            f"{budget!r}."
        )
    for key in ("single_round_epsilon", "drift_multiplier"):
        value = reduction.get(key, 0)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ConfigError(
                f"'reduction.{key}' must be a finite number >= 0; got {value!r}."
            )
    for index, knob in enumerate(knobs):
        target = knob.get("divides")
        if target is not None and target not in kmd_fields:
            raise ConfigError(
                f"'reduction.fields.performance[{index}]' 'divides' names "
                f"{target!r}, which is not a kmd_fields name: {sorted(kmd_fields)}."
            )
    if slotted:
        unknown = sorted(set(fields.get("feature") or []) - set(kmd_fields))
        if unknown:
            raise ConfigError(
                f"'reduction.fields.feature' names {unknown}, which no slot's "
                f"kmd_fields declares: {sorted(kmd_fields)}."
            )


def _reject_deprecated_dict_key(
    raw_items: list, key: str, item_label_key: str, message: str
) -> None:
    """Raise ``ConfigError`` if any raw item dict contains the deprecated ``key``.

    Detection is key-*presence*, not value-truthy: ``optional: false`` still
    raises. Mirrors ``DescriptorGenerator``'s own convention.
    """
    rejected = [
        item.get(item_label_key, "<unnamed>") for item in raw_items if key in item
    ]
    if not rejected:
        return
    names = ", ".join(str(n) for n in rejected)
    raise ConfigError(f"{message} Affected entries: {names}.")


def _require_mapping(value, scope: str) -> None:
    """Require a mapping: the merge would otherwise raise a ``ValueError`` from
    inside a dict comprehension, naming neither the kernel nor the key, and
    generate.py catches only ``ConfigError``."""
    if not isinstance(value, dict):
        raise ConfigError(
            f"{scope} must be a mapping; got {type(value).__name__} ({value!r}). "
            f"A scalar or list here is usually a YAML indentation slip."
        )


def _require_specialization_mapping(declaration) -> None:
    """The ``specialization`` block's own shape check, shared by both its callers."""
    if not isinstance(declaration, dict):
        raise ConfigError(
            f"'specialization' must be a mapping; got "
            f"{type(declaration).__name__} ({declaration!r})."
        )


def _require_list(mapping: dict, key: str, where: str) -> None:
    """A key the loader iterates as a list of entries is one, whenever it is written.

    Absent is fine -- every reader defaults it.
    """
    if key not in mapping or isinstance(mapping[key], list):
        return
    raise ConfigError(
        f"'{where}' must be a list of entries; got "
        f"{type(mapping[key]).__name__} ({mapping[key]!r}). A key written with no "
        f"value under it is null rather than an empty list. Delete the line, or "
        f"give it entries."
    )


def _require_config_shapes(raw: dict) -> None:
    """Require every container the key walks index into to be the expected
    type. ``'name' not in 'namey'`` is False, so a mistyped scalar reaches
    ``.get`` on a str; and a null list key reads as an empty config."""
    _require_list(raw, "packs", "packs")
    _require_list(raw, "kmd_fields", "kmd_fields")
    _require_list(raw, "slots", "slots")
    engine_raw = raw.get("engine")
    if engine_raw:
        _require_mapping(engine_raw, "engine")
    for index, slot_raw in enumerate(raw.get("slots") or []):
        _require_mapping(slot_raw, f"slots[{index}]")
        where = f"slots[{slot_raw.get('name', index)}]"
        _require_list(slot_raw, "kmd_fields", f"{where}.kmd_fields")
        for field_index, field_raw in enumerate(slot_raw.get("kmd_fields") or []):
            _require_mapping(field_raw, f"{where}.kmd_fields[{field_index}]")
    for index, field_raw in enumerate(raw.get("kmd_fields") or []):
        _require_mapping(field_raw, f"kmd_fields[{index}]")
    for index, pack_raw in enumerate(raw.get("packs") or []):
        _require_mapping(pack_raw, f"packs[{index}]")
        where = f"pack {pack_raw.get('name', '<unnamed>')!r}"
        _require_list(pack_raw, "kernels", f"{where} kernels")
        for kernel_index, kernel_raw in enumerate(pack_raw.get("kernels") or []):
            _require_mapping(kernel_raw, f"{where} kernels[{kernel_index}]")
        # Same trap one level down, at `_expand_axis_kernels`'s
        # `'kernel_source' not in template` membership test.
        if pack_raw.get("kernel_template") is not None:
            _require_mapping(pack_raw["kernel_template"], f"{where} kernel_template")


_SHA256 = re.compile(r"[0-9a-f]{64}")


def _trained_mapping(raw_owner: dict, key: str, heuristics: dict, owner: str):
    """``<owner>.<key>``, a per-arch record of what the ``<owner>.heuristics.
    sort_kernel_catalog`` models were trained on, or ``None`` when absent. When set it
    must be a mapping whose keys are exactly the bound arch keys, so every bound ranker
    is gated. Shared by every such record, for the engine and each slot alike."""
    raw = raw_owner.get(key)
    if raw is None:
        return None
    scope = f"{owner}.{key}"
    trained = set(heuristics.get("sort_kernel_catalog", {}))
    _require_mapping(raw, scope)
    if set(raw) != trained:
        raise ConfigError(
            f"{scope} keys {sorted(raw)} must equal the arch keys bound under "
            f"{owner}.heuristics.sort_kernel_catalog ({sorted(trained)})."
        )
    return raw


def _load_trained_catalog_sha256(
    raw_owner: dict, heuristics: dict, owner: str = "engine"
) -> dict:
    """Read ``<owner>.trained_catalog_sha256``: arch -> the `tools/catalog_fingerprint.py`
    hash of the catalog the ``<owner>.heuristics.sort_kernel_catalog`` models bound under
    that arch were trained on (tools/catalog_fingerprint.py prints it). When set, its keys must be
    exactly those arch keys, so every bound ranker's catalog is gated. Absent is ``{}``,
    which gates nothing. @p raw_owner is the raw mapping of the owner (the engine, or one
    slot); @p owner names it in messages: ``engine`` or ``slots[<name>]``."""
    key = "trained_catalog_sha256"
    raw = _trained_mapping(raw_owner, key, heuristics, owner)
    if raw is None:
        return {}
    for arch, digest in raw.items():
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ConfigError(
                f"{owner}.{key}.{arch} must be 64 lowercase hex digits "
                f"(tools/catalog_fingerprint.py); got {digest!r}."
            )
    return dict(raw)


_LLVM_FLAVOR = re.compile(r"llvm[0-9]+")


#: A git commit, abbreviated to at least 12 hex digits.
_COMMIT = re.compile(r"[0-9a-f]{12,40}")
#: How a ``trained_codegen`` entry's ``sha256`` relates to its ``trained_at`` commit:
#: the models were trained there and the value computed there (``retrained``); the
#: kernels' code is unchanged since, so the value is the one computed there
#: (``unchanged``); the value moved since with the kernels' instructions unchanged
#: (code objects equal apart from symbol and metadata names), such as an IR value or
#: kernel argument rename or a new fingerprint formula, and was re-recorded without a
#: retrain (``re-recorded``); or the code changed since and the models, not retrained,
#: passed Stage V against the native scorer on the code ``sha256`` names
#: (``revalidated``); or the models are not known to rank the current code well
#: (``stale``): ``sha256`` is the value the entry held when it was marked, the code
#: gate does not compare it, and ``stale_since`` names the develop commit it was
#: marked on top of. A release ships no ``stale`` entry.
TRAINED_CODEGEN_BASES = (
    "retrained",
    "unchanged",
    "re-recorded",
    "revalidated",
    "stale",
)
_TRAINED_CODEGEN_KEYS = frozenset({"llvm_flavor", "sha256", "trained_at", "basis"})
_STALE_CODEGEN_KEYS = _TRAINED_CODEGEN_KEYS | {"stale_since"}


def _load_trained_codegen(
    raw_owner: dict, heuristics: dict, owner: str = "engine"
) -> dict:
    """Read ``<owner>.trained_codegen``: arch -> ``{llvm_flavor, sha256, trained_at,
    basis}``, plus ``stale_since`` when ``basis`` is ``stale``. ``sha256`` is the `tools/codegen_fingerprint.py` fingerprint, at
    ``llvm_flavor``, of the code the catalog's kernels compile from (the packer's
    code-object identity of each launch); ``trained_at`` is a commit whose kernels compile
    from the code the ``<owner>.heuristics.sort_kernel_catalog`` models bound under that
    arch were timed on; ``basis`` (one of `TRAINED_CODEGEN_BASES`) says how ``sha256``
    relates to that commit. When set, its keys must be exactly the bound arch keys. Absent is
    ``{}``, which gates nothing: the catalog fingerprint does not see a codegen change.
    @p owner names the owner in messages: ``engine`` or ``slots[<name>]``."""
    raw = _trained_mapping(raw_owner, "trained_codegen", heuristics, owner)
    if raw is None:
        return {}
    out = {}
    for arch, entry in raw.items():
        where = f"{owner}.trained_codegen.{arch}"
        _require_mapping(entry, where)
        keys = (
            _STALE_CODEGEN_KEYS
            if entry.get("basis") == "stale"
            else _TRAINED_CODEGEN_KEYS
        )
        if set(entry) != keys:
            raise ConfigError(
                f"{where} must have exactly {sorted(keys)} with basis "
                f"{entry.get('basis')!r}; got {sorted(entry)}."
            )
        flavor, digest = entry["llvm_flavor"], entry["sha256"]
        commit, basis = entry["trained_at"], entry["basis"]
        if not isinstance(flavor, str) or not _LLVM_FLAVOR.fullmatch(flavor):
            raise ConfigError(
                f"{where}.llvm_flavor must name an LLVM flavor (llvm24); got {flavor!r}."
            )
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ConfigError(
                f"{where}.sha256 must be 64 lowercase hex digits "
                f"(tools/codegen_fingerprint.py); got {digest!r}."
            )
        if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
            raise ConfigError(
                f"{where}.trained_at must be a git commit (12 to 40 lowercase hex "
                f"digits); got {commit!r}."
            )
        if basis not in TRAINED_CODEGEN_BASES:
            raise ConfigError(
                f"{where}.basis must be one of {list(TRAINED_CODEGEN_BASES)}; "
                f"got {basis!r}."
            )
        out[arch] = {
            "llvm_flavor": flavor,
            "sha256": digest,
            "trained_at": commit,
            "basis": basis,
        }
        if basis == "stale":
            since = entry["stale_since"]
            if not isinstance(since, str) or not _COMMIT.fullmatch(since):
                raise ConfigError(
                    f"{where}.stale_since must be a git commit (12 to 40 lowercase "
                    f"hex digits); got {since!r}."
                )
            out[arch]["stale_since"] = since
    return out


#: Every key each level of the config understands. Closed on purpose -- see
#: `_reject_unknown_keys`.
_KNOWN_TOP = frozenset(
    {
        "engine",
        "kmd_fields",
        "slots",
        "packs",
        "dialect",
        "kernel_source_kind",
        "workspace_policy",
        "authored_subpath",
        "graph_match",
        "specialization",
        "reduction",
    }
)
_KNOWN_ENGINE = frozenset(
    {
        "name",
        "sdk_version",
        "behavior_notes",
        "numerical_notes",
        "knobs",
        "heuristic",
        "native_symbols_from",
        "census_name_symbol",
        "native_symbols_from",
        "shared_workspace",
        "slug",
        "heuristics",
        "trained_catalog_sha256",
        "trained_codegen",
    }
)
#: RFC 0021 §4's per-slot selection members, plus the slot's own ``specialization``.
_KNOWN_SLOT = frozenset(
    {
        "name",
        "kmd_fields",
        "knobs",
        "ranker",
        "specialization",
        "heuristics",
        "trained_catalog_sha256",
        "trained_codegen",
    }
)
_KNOWN_KMD_FIELD = frozenset({"name", "type", "default_value", "builder_default"})
_KNOWN_PACK = frozenset(
    {
        "name",
        "arch",
        "kernels",
        "kernel_defaults",
        "discriminator",
        "dispatch",
        "slot",
        "axes",
        "kernel_template",
        "variants",
    }
)
_KNOWN_VARIANT_GROUP = frozenset(
    {
        "name",
        "arch",
        "metadata",
        "knob_sets",
        "shapes",
        "vocabulary",
        "policy_knobs",
        "spec_defaults",
        "spec_order",
        "shape_axes",
    }
)
#: Per-kernel ``provenance`` keys a config may author. Informational only; the
#: compiler-owned ``effective_spec`` and the specialization contract are not among them.
_KERNEL_PROVENANCE_KEYS = frozenset({"rocke_spec_id", "rocke_tuning_id"})


def _kernel_provenance(raw, where: str) -> dict:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} provenance must be a mapping, got {raw!r}.")
    unknown = sorted(set(raw) - _KERNEL_PROVENANCE_KEYS)
    if unknown:
        raise ConfigError(
            f"{where} provenance has unknown key(s) {unknown}; known: "
            f"{sorted(_KERNEL_PROVENANCE_KEYS)}."
        )
    for key, value in raw.items():
        if not isinstance(value, str) or not value:
            raise ConfigError(
                f"{where} provenance.{key} must be a non-empty string, got {value!r}."
            )
    return dict(raw)


_KNOWN_KERNEL = frozenset(
    {"name", "kernel_source", "metadata", "priority", "arch", "default", "provenance"}
)
#: Each authored kind's MANDATORY ``kernel_source`` fields, mirroring
#: ``hkp_pack._validate_ukd_fields``. Shared with `_KNOWN_KERNEL_SOURCE_BY_KIND`
#: below so the required set and the closed vocabulary cannot drift.
_REQUIRED_KERNEL_SOURCE_FIELDS: dict = {
    KERNEL_SOURCE_KIND_EMBEDDED: ("source_file", "entry_point"),
    KERNEL_SOURCE_KIND_HIP: ("source", "entry"),
    KERNEL_SOURCE_KIND_ROCKE: ("source", "builder", "spec"),
    KERNEL_SOURCE_KIND_HSACO: ("file", "symbol"),
}
#: The fields a kind owns but may omit -- ``KernelSource.as_document`` writes them
#: for that kind, and nothing requires them.
_OPTIONAL_KERNEL_SOURCE_FIELDS: dict = {
    KERNEL_SOURCE_KIND_HIP: ("build", "launches"),
    KERNEL_SOURCE_KIND_ROCKE: ("target", "launches"),
    KERNEL_SOURCE_KIND_HSACO: ("launches",),
}
#: A ``kernel_source``'s closed key set, per kind. Only the AUTHORED kinds appear:
#: the others are rejected by `_check_kernel_source_kind_implemented` with a reason.
_KNOWN_KERNEL_SOURCE_BY_KIND: dict = {
    kind: frozenset({"kind", *required, *_OPTIONAL_KERNEL_SOURCE_FIELDS.get(kind, ())})
    for kind, required in _REQUIRED_KERNEL_SOURCE_FIELDS.items()
}
#: The keys a launch's override mapping may state, per kind: the kind's source
#: keys minus ``kind`` (a launch inherits its base source's kind, so an override
#: cannot mix kinds) and ``launches`` (no nesting), plus the authored-only
#: ``role`` for ``rocke``, which has no meaning for a prebuilt or hip source.
_KNOWN_LAUNCH_OVERRIDE: dict = {
    kind: _KNOWN_KERNEL_SOURCE_BY_KIND[kind] - {"kind", "launches"}
    | ({"role"} if kind == KERNEL_SOURCE_KIND_ROCKE else set())
    for kind in (
        KERNEL_SOURCE_KIND_HIP,
        KERNEL_SOURCE_KIND_ROCKE,
        KERNEL_SOURCE_KIND_HSACO,
    )
}


def _build_launches(raw, base: KernelSource, kmd_field_names: set, where: str) -> dict:
    """The launches a ``rocke``, ``hip`` or ``hsaco`` ``kernel_source`` declares,
    each the base source with the launch's overrides merged on, keyed by launch
    name. A launch has its base source's kind.

    An override replaces the base key it names, ``spec`` included: a launch
    built by a different builder must not inherit the base builder's spec
    fields, which ``hkp_pack`` would hydrate into the wrong dataclass. The
    same holds for a ``hip`` launch's ``build``.

    For ``rocke``, a launch with no ``spec`` override takes the kernel's own
    spec, which for a kernel expanded from ``variants`` or ``axes`` is that
    variant's. A launch WITH a ``spec`` override carries that mapping unchanged
    on every kernel the config expands: expansion varies only the kernel's own
    spec and never writes into an override, so an override is static, never
    varied per variant. Because the matcher-visible metadata is stated once per
    kernel, an override may state a kmd field only at the value the kernel's
    own spec holds; for an expanded set that rules out stating a varied one,
    which differs on every other variant.
    """
    if not isinstance(raw, dict):
        raise ConfigError(
            f"{where}.launches must be a mapping of launch name to an override "
            f"mapping, got {type(raw).__name__} ({raw!r})."
        )
    if len(raw) < MIN_LAUNCHES:
        raise ConfigError(
            f"{where}.launches names {len(raw)} launch(es) {sorted(raw)}; a "
            f"multi-launch kernel needs at least {MIN_LAUNCHES}. A single launch "
            f"is the plain kernel_source, and two spellings of one fact drift."
        )
    launches: dict = {}
    for name, override in raw.items():
        launch_where = f"{where}.launches[{name!r}]"
        if not isinstance(name, str) or not LAUNCH_NAME_PATTERN.fullmatch(name):
            raise ConfigError(
                f"{where}.launches names a launch {name!r}, which is not a "
                f"lowercase identifier ({LAUNCH_NAME_PATTERN.pattern}). It becomes "
                f"a key of the descriptor's 'sources' map, which the loader "
                f"refuses unless it is one."
            )
        _require_mapping(override, launch_where)
        known = _KNOWN_LAUNCH_OVERRIDE[base.kind]
        unknown = sorted(set(override) - known)
        if unknown:
            hint = (
                " A 'role' names one of a rocke builder module's kernels; a "
                f"'{base.kind}' launch has none."
                if "role" in unknown and base.kind != KERNEL_SOURCE_KIND_ROCKE
                else ""
            )
            raise ConfigError(
                f"{launch_where} declares {unknown}, which a launch override of a "
                f"'{base.kind}' source does not read. Known keys: {sorted(known)}. "
                f"A launch is always a '{base.kind}' source and does not nest.{hint}"
            )
        for key in ("source", "builder", "target", "role", "entry", "file", "symbol"):
            if key in override and not isinstance(override[key], str):
                raise ConfigError(
                    f"{launch_where}.{key} must be a string, got {override[key]!r}."
                )
        for key in ("spec", "build"):
            if key in override:
                _require_mapping(override[key], f"{launch_where}.{key}")
        if base.kind != KERNEL_SOURCE_KIND_ROCKE:
            launches[name] = KernelSource(
                kind=base.kind,
                source=override.get("source", base.source),
                entry=override.get("entry", base.entry),
                build=dict(override["build"] if "build" in override else base.build),
                file=override.get("file", base.file),
                symbol=override.get("symbol", base.symbol),
            )
            continue
        target = override.get("target", base.target)
        if "target" in override and target not in ROCKE_TARGETS:
            raise ConfigError(
                f"{launch_where}.target is {target!r}, which hkp_pack does not "
                f"compile for. Known targets: {list(ROCKE_TARGETS)}."
            )
        role = override.get("role", "")
        if "role" in override and not LAUNCH_NAME_PATTERN.fullmatch(role):
            raise ConfigError(
                f"{launch_where}.role is {role!r}, which is not a lowercase "
                f"identifier ({LAUNCH_NAME_PATTERN.pattern}), the rule a "
                f"KernelModule role follows."
            )
        launch = KernelSource(
            kind=KERNEL_SOURCE_KIND_ROCKE,
            source=override.get("source", base.source),
            builder=override.get("builder", base.builder),
            spec=dict(override["spec"] if "spec" in override else base.spec),
            target=target,
            role=role,
        )
        # One UKD is one selection: the metadata is stated once, so a spec value
        # that decides a matcher-visible field cannot differ between launches.
        # An override spec is static, so on an expanded set a kmd field it
        # states disagrees with every variant that varies it.
        disagree = sorted(
            field
            for field, value in launch.spec.items()
            if field in kmd_field_names and value != base.spec.get(field)
        )
        if disagree:
            raise ConfigError(
                f"{launch_where}.spec states {disagree}, which are kmd_fields and "
                f"differ from the kernel's own spec. The descriptor has one "
                f"metadata tuple for all its launches, so a matcher-visible field "
                f"cannot take a different value in one launch."
            )
        launches[name] = launch
    return launches


#: The top-level ``specialization`` block's own keys. ``engine_id``/``kmd_id``
#: are absent because ``generator.mint_ids`` assigns them (reused from a prior
#: bundle, or minted) and stamps them onto the emitted
#: contract, and so is ``consumers``, which one config contributes exactly one
#: entry to.
_KNOWN_SPECIALIZATION = frozenset(
    {
        "metadata_fields",
        "matcher_only_fields",
        "bindings",
        "vocabulary",
    }
)


def _check_kernel_source_keys(keys, kind, where: str) -> None:
    """Require a ``kernel_source`` (or ``kernel_defaults``) to spell only its
    kind's keys -- the closed set ``KernelSource.as_document`` writes and the
    runtime enforces (``parseKernelSource``, ``requireKnownKeys``).

    A non-string ``kind`` is left to `_check_kernel_source_kind_implemented`.
    """
    if not isinstance(kind, str):
        return
    allowed = _KNOWN_KERNEL_SOURCE_BY_KIND.get(kind)
    if allowed is None:
        return
    unknown = sorted(set(keys) - allowed)
    if unknown:
        raise ConfigError(
            f"{where} declares {unknown}, which kind '{kind}' does not read. Known "
            f"keys for this kind: {sorted(allowed)}. A key this kind does not own "
            f"is dropped when the descriptor is written, so the bundle generates "
            f"cleanly without whatever it was meant to configure -- check for a "
            f"typo, or for a key copied from another kind's example."
        )


def _reject_unknown_keys(raw: dict) -> None:
    """Refuse a key no level of this loader reads. The vocabularies are closed:
    an unrecognised key would otherwise be dropped by ``raw.get(key, default)``
    and ``engine.knobbs`` would emit a UED with no knobs."""

    def check(scope: str, mapping, allowed: frozenset) -> None:
        if not isinstance(mapping, dict):
            return  # shape errors belong to the callers' own diagnostics
        unknown = sorted(set(mapping) - allowed)
        if unknown:
            raise ConfigError(
                f"{scope} declares {unknown}, which this generator does not read. "
                f"Known keys: {sorted(allowed)}. An unrecognised key is silently "
                f"ignored otherwise, so the bundle would generate cleanly without "
                f"whatever you meant to configure -- check for a typo."
            )

    check("the config's top level", raw, _KNOWN_TOP)
    check("engine", raw.get("engine"), _KNOWN_ENGINE)
    for field in raw.get("kmd_fields", []) or []:
        check(
            f"kmd_fields entry {field.get('name', '<unnamed>')!r}",
            field,
            _KNOWN_KMD_FIELD,
        )
    for slot in raw.get("slots", []) or []:
        check(f"slot {slot.get('name', '<unnamed>')!r}", slot, _KNOWN_SLOT)
        for field in slot.get("kmd_fields", []) or []:
            check(
                f"slot {slot.get('name', '<unnamed>')!r} kmd_fields entry "
                f"{field.get('name', '<unnamed>')!r}",
                field,
                _KNOWN_KMD_FIELD,
            )
    for pack in raw.get("packs", []) or []:
        if not isinstance(pack, dict):
            continue
        check(f"pack {pack.get('name', '<unnamed>')!r}", pack, _KNOWN_PACK)
        for kernel in pack.get("kernels", []) or []:
            check(f"kernel {kernel.get('name', '<unnamed>')!r}", kernel, _KNOWN_KERNEL)
        # `kernel_template` is a kernel envelope too, and every kernel the pack
        # ships comes out of it: a key misspelled here is dropped from the
        # whole cross-product rather than from one entry.
        template = pack.get("kernel_template")
        if template is not None:
            check(
                f"pack {pack.get('name', '<unnamed>')!r} kernel_template",
                template,
                _KNOWN_KERNEL,
            )


def _reject_deprecated_keys(raw: dict) -> None:
    """Reject YAML keys that look plausible but name nothing this loader or the
    runtime reads.

    The ``kmd_fields[]`` keys come from RFC 0017 §4's example field: only
    ``default_value`` is real, and there is no ``optional`` key. The three
    retired top-level keys are named so an out-of-tree config still setting
    them is told they were retired.
    """
    field_lists = [raw.get("kmd_fields", [])]
    field_lists += [
        slot_raw.get("kmd_fields", []) or [] for slot_raw in raw.get("slots", []) or []
    ]
    for fields in field_lists:
        _reject_deprecated_dict_key(
            fields,
            "optional",
            "name",
            "kmd_fields[].optional is not a real key -- RFC 0017 §4's own example "
            "field carries it, but the loader's MetadataField has no such member. "
            "A field is optional exactly when it has a default_value; there is no "
            "separate optional flag.",
        )
        _reject_deprecated_dict_key(
            fields,
            "default",
            "name",
            "kmd_fields[].default is not a real key -- the loader spells it "
            "default_value, not default. Rename the key.",
        )
    if "schema" in raw:
        raise ConfigError(
            "Top-level 'schema' is not a real key. RFC 0020 §4.2 specifies a "
            "required 'schema' member on the UED (tag 'hipdnn.ued/v1'), but no "
            "shipped descriptor type on develop has ever carried one -- "
            "DescriptorLoader.hpp's parse*Descriptor() functions all reject it "
            "as an unknown key. Remove it."
        )
    if "descriptor_files_var" in raw:
        raise ConfigError(
            "Top-level 'descriptor_files_var' is retired. It was accepted as a "
            "known key when the tool shipped, but no model field, no template and "
            "no generator step ever read it -- a config that set it emitted exactly "
            "the bundle a config that omitted it emitted. Remove it; the emitted "
            "cmake_descriptor_files.txt fragment already states how this bundle's "
            "descriptors reach the build."
        )
    if "pack_kernels_var" in raw:
        raise ConfigError(
            "Top-level 'pack_kernels_var' is retired. It was accepted as a known "
            "key when the tool shipped, but no model field, no template and no "
            "generator step ever read it -- a config that set it emitted exactly "
            "the bundle a config that omitted it emitted. Remove it; the emitted "
            "cmake_target_sources.txt fragment already states which sources the "
            "pack target gains."
        )
    if "delegates_to_existing_plan" in raw:
        raise ConfigError(
            "Top-level 'delegates_to_existing_plan' is retired. It was accepted as "
            "a known key when the tool shipped, and this tool's own example configs "
            "and README set it, so a config copied from either carries it -- but no "
            "model field, no template and no generator step ever read it. Delete the "
            "line, whatever it was set to: deleting the line changes nothing about "
            "the bundle this config emits."
        )


# ---------------------------------------------------------------------------
# The five config-loader pre-mint checks (run in order below, all before any
# UUID exists anywhere in this program).
# ---------------------------------------------------------------------------


def _check_engine_name_scoped(config: IngestorConfig) -> None:
    """Pre-mint check #1: engine.name matches the scoped namespace:local regex."""
    if not ENGINE_NAME_PATTERN.match(config.engine.name):
        raise ConfigError(
            f"engine.name '{config.engine.name}' must be scoped 'namespace:local' "
            f"(e.g. 'hipkernel:MyEngine'), matching "
            f"^[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+$. An unscoped name is exactly the "
            f"collision two vendors would both pick -- the loader hashes it "
            f"(FNV-1a) into the global 64-bit engine-id space and requires "
            f"global uniqueness."
        )
    borrowed = config.engine.native_symbols_from
    if borrowed != "" and (
        not isinstance(borrowed, str)
        or not NATIVE_SYMBOL_NAMESPACE_PATTERN.match(borrowed)
        or borrowed == config.engine.own_native_symbol_namespace
    ):
        raise ConfigError(
            f"engine.native_symbols_from {borrowed!r} must state ANOTHER engine's "
            f"dotted native-symbol namespace, exactly as that engine registers it "
            f"(e.g. 'hipkernel.gfx950_attention_unified_2d', following its slug), "
            f"matching ^[A-Za-z0-9_.-]+\\.[A-Za-z0-9_]+$. Omit it to name this "
            f"engine's own ({config.engine.own_native_symbol_namespace!r})."
        )
    if config.engine.heuristic not in ("native", "none"):
        raise ConfigError(
            f"engine.heuristic '{config.engine.heuristic}' must be 'native' "
            f"(emit a UHD) or 'none' (omit it -- legal; the engine falls back "
            f"to priority-then-id ranking)."
        )


#: What ``hipdnn_data_sdk::utilities::Version``'s constructor accepts: three
#: unsigned decimal integers separated by '.', with no sign or whitespace,
#: optionally followed by '.' and an alphanumeric tweak that it ignores. Matched
#: with ``fullmatch`` so trailing text fails here as it fails in the loader.
_SDK_VERSION_PATTERN = re.compile(
    r"([0-9]+)\.([0-9]+)\.([0-9]+)(?:\.[A-Za-z0-9]+)?", re.ASCII
)
#: The largest value a version component is read into (``int``), and the range a
#: descriptor's ``priority`` is read into (``int64_t``, via ``requireInt64``).
_INT_MAX = 2**31 - 1
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1


def _version_component_fits(part: str) -> bool:
    """Whether a run of decimal digits fits ``int`` as ``std::from_chars`` reads it:
    any number of leading zeros, a value of at most ``_INT_MAX``. The length bound
    comes before ``int()``, which refuses strings longer than 4300 digits."""
    digits = part.lstrip("0") or "0"
    return len(digits) <= len(str(_INT_MAX)) and int(digits) <= _INT_MAX


def _reject_repeats(values: list, what: str, where: str) -> None:
    """``DescriptorLoader.hpp``'s ``requireNoDuplicates`` (634-645), in Python.

    Walks the list rather than building a set, so an entry YAML read as a list
    or a mapping is reported rather than raising ``TypeError: unhashable``.
    """
    repeated: list = []
    for index, value in enumerate(values):
        if value in values[:index] and value not in repeated:
            repeated.append(value)
    if repeated:
        raise ConfigError(
            f"{where} lists {repeated} more than once. requireNoDuplicates fails "
            f"the whole descriptor on a repeated {what}, so this engine would load "
            f"nothing at all."
        )


def _check_engine_declaration(config: IngestorConfig) -> None:
    """Check the engine block as ``parseEngineDescriptor`` reads it:
    ``sdk_version`` through ``requireString`` (260-266) and the ``Version``
    constructor (770-781), ``knobs``, ``behavior_notes`` and ``numerical_notes``
    for repeats (750, 753). Arch lists are exempt; `_unique_arch` collapses their repeats.
    """
    version = config.engine.sdk_version
    if not isinstance(version, str):
        raise ConfigError(
            f"engine.sdk_version must be a string; got "
            f"{type(version).__name__} ({version!r}). An unquoted 1.0 is a YAML "
            f"float, and the loader's requireString refuses a number outright. "
            f"Quote it, with all three components: '1.0.0'."
        )
    match = _SDK_VERSION_PATTERN.fullmatch(version)
    if not match or not all(_version_component_fits(part) for part in match.groups()):
        raise ConfigError(
            f"engine.sdk_version '{version}' is not a version the loader can "
            f"parse. hipdnn_data_sdk::utilities::Version reads three unsigned "
            f"integers '<major>.<minor>.<patch>' with no sign or whitespace and "
            f"throws on anything else, which fails the engine descriptor and "
            f"loads none of its packs. Use e.g. '1.0.0'."
        )
    _reject_repeats(config.engine.knobs, "knob", "engine.knobs")
    _reject_repeats(
        config.engine.behavior_notes, "behavior note", "engine.behavior_notes"
    )
    _reject_repeats(
        config.engine.numerical_notes or [],
        "numerical note",
        "engine.numerical_notes",
    )


def _check_knobs_addressable(
    config: IngestorConfig, where: str = "engine.knobs"
) -> None:
    """Pre-mint check #2 (unslotted engine): every knob names a declared int- or
    string-typed KMD field. ``GenericPlanBuilder::getCustomKnobs`` advertises an int
    field by its own value and a string field by its ordinal, its index in the
    field's value set (``KernelIngestorStateManager::knobOrdinal``); no other type is
    pinned there."""
    declared = config.kmd_field_by_name
    for knob in config.engine.knobs:
        kmd_field = declared.get(knob)
        if kmd_field is None:
            raise ConfigError(
                f"{where} names '{knob}', which no kmd_fields entry "
                f"declares. Every knob must name a declared KMD field."
            )
        if not kmd_field.is_int_typed and kmd_field.type != "string":
            raise ConfigError(
                f"{where} names '{knob}', declared in kmd_fields with "
                f"type '{kmd_field.type}'. Only int-typed fields (addressed by "
                f"value) and string-typed fields (addressed by ordinal) become "
                f"usable knobs (GenericPlanBuilder::getCustomKnobs). Retype "
                f"'{knob}' to 'int' or 'string', or remove it from {where}."
            )


def _check_knobs_int_typed(
    config: IngestorConfig, where: str = "slots[?].knobs"
) -> None:
    """Pre-mint check #2 (slot): every knob names a declared, int-typed KMD field.
    ``GenericPlanBuilder::getCustomKnobs`` filters to ``int64_t`` alternatives, so a
    slot ranker never sees a string knob. `config` is the slot's `slot_view` and
    `where` names ``slots[<name>].knobs``."""
    declared = config.kmd_field_by_name
    for knob in config.engine.knobs:
        kmd_field = declared.get(knob)
        if kmd_field is None:
            raise ConfigError(
                f"{where} names '{knob}', which no kmd_fields entry "
                f"declares. Every knob must name a declared KMD field."
            )
        if not kmd_field.is_int_typed:
            raise ConfigError(
                f"{where} names '{knob}', declared in kmd_fields with "
                f"type '{kmd_field.type}'. Only int-typed fields become "
                f"usable knobs -- a non-int knob is accepted by the loader "
                f"and then silently produces no knob at all, with no error "
                f"and no warning, discovered only at plan-build time against "
                f"a real device (GenericPlanBuilder::getCustomKnobs). Retype "
                f"'{knob}' to 'int' or remove it from {where}."
            )


_METADATA_TYPE_CHECKS = {
    "bool": lambda v: isinstance(v, bool),
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "float": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "string": lambda v: isinstance(v, str),
    "int_list": lambda v: isinstance(v, list)
    and all(isinstance(item, int) and not isinstance(item, bool) for item in v),
}


def _int64_overflow(value, field_type: str):
    """The first part of an ``int``/``int_list`` value that does not fit int64,
    or ``None`` when every integer fits. ``metadataValueFromJson`` reads every
    integer through ``requireInt64`` (``DescriptorLoader.hpp``:511-519, 531,
    550)."""
    if field_type not in ("int", "int_list"):
        return None
    for item in value if field_type == "int_list" else [value]:
        if not _INT64_MIN <= item <= _INT64_MAX:
            return item
    return None


def _check_kernel_metadata_against_kmd(config: IngestorConfig) -> None:
    """Pre-mint check #3: every kernel's metadata type-checks against the KMD,
    with no mandatory field omitted. A wrong type, an undeclared field or an
    omitted mandatory field drops the whole pack at load."""
    declared = config.kmd_field_by_name
    for field_type in {f.type for f in config.kmd_fields}:
        if field_type not in KMD_FIELD_TYPES:
            raise ConfigError(
                f"kmd_fields declares type '{field_type}', which is not one of "
                f"{KMD_FIELD_TYPES}."
            )

    for pack in config.packs:
        for kernel in pack.kernels:
            where = f"pack '{pack.name}' kernel '{kernel.name}'"
            for key in kernel.metadata:
                if key not in declared:
                    raise ConfigError(
                        f"{where}: metadata names '{key}', which no kmd_fields "
                        f"entry declares. An undeclared metadata field drops "
                        f"the whole pack at resolveDescriptorSets()."
                    )
            for kmd_field in config.kmd_fields:
                if kmd_field.is_mandatory and kmd_field.name not in kernel.metadata:
                    raise ConfigError(
                        f"{where}: omits mandatory metadata field "
                        f"'{kmd_field.name}' (its kmd_fields entry has no "
                        f"default_value, so every kernel must supply it). An "
                        f"omitted mandatory field drops the whole pack."
                    )
                if kmd_field.name in kernel.metadata:
                    value = kernel.metadata[kmd_field.name]
                    check = _METADATA_TYPE_CHECKS[kmd_field.type]
                    if not check(value):
                        raise ConfigError(
                            f"{where}: metadata '{kmd_field.name}' = {value!r} "
                            f"does not match its declared kmd_fields type "
                            f"'{kmd_field.type}'."
                        )
                    oversized = _int64_overflow(value, kmd_field.type)
                    if oversized is not None:
                        raise ConfigError(
                            f"{where}: metadata '{kmd_field.name}' carries "
                            f"{oversized!r}, which does not fit a signed 64-bit "
                            f"integer. requireInt64 fails the whole descriptor "
                            f"rather than reinterpreting it as a negative value."
                        )


def _check_kmd_default_values(config: IngestorConfig) -> None:
    """Check each KMD field's ``default_value`` against its declared ``type``,
    by the rules ``coerceToDeclaredType`` applies
    (``DescriptorLoader.hpp``:604-610). A field with no ``default_value`` is
    mandatory (``KmdField.is_mandatory``)."""
    for kmd_field in config.kmd_fields:
        if kmd_field.default_value is None:
            continue
        if not _METADATA_TYPE_CHECKS[kmd_field.type](kmd_field.default_value):
            raise ConfigError(
                f"kmd_fields entry '{kmd_field.name}' declares default_value "
                f"{kmd_field.default_value!r}, which contradicts its declared type "
                f"'{kmd_field.type}'. coerceToDeclaredType widens an authored "
                f"integer into a 'float' field and accepts nothing else, so this "
                f"KMD fails to parse and the engine loads no descriptors at all."
            )
        oversized = _int64_overflow(kmd_field.default_value, kmd_field.type)
        if oversized is not None:
            raise ConfigError(
                f"kmd_fields entry '{kmd_field.name}' declares a default_value "
                f"carrying {oversized!r}, which does not fit a signed 64-bit "
                f"integer. requireInt64 fails the KMD rather than reinterpreting "
                f"it, and a KMD that fails to parse loads no descriptors at all."
            )


def _check_kernel_priority(config: IngestorConfig) -> None:
    """Require every kernel ``priority`` to be a signed 64-bit integer.
    ``parseKernelDescriptor`` gates on ``is_number_integer()`` and reads
    through ``requireInt64`` (``DescriptorLoader.hpp``:977-984); nlohmann
    reports ``true`` as ``is_boolean``, so Python ``bool`` is refused."""
    for pack in config.packs:
        for kernel in pack.kernels:
            priority = kernel.priority
            where = f"pack '{pack.name}' kernel '{kernel.name}'"
            if isinstance(priority, bool) or not isinstance(priority, int):
                raise ConfigError(
                    f"{where} declares priority {priority!r}, which must be an "
                    f"integer. The loader gates the key on is_number_integer(), "
                    f"which is false for a boolean and for any fractional value, "
                    f"and fails the whole descriptor."
                )
            if not _INT64_MIN <= priority <= _INT64_MAX:
                raise ConfigError(
                    f"{where} declares priority {priority!r}, which does not fit a "
                    f"signed 64-bit integer. requireInt64 rejects it rather than "
                    f"reinterpreting it as a negative rank."
                )


def _generic_table() -> "gtmod.GenericTargets":
    """The generic target table; a read failure is a ConfigError."""
    try:
        return gtmod.default_table()
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _check_arch_list_generics(archs: list, where: str, table) -> None:
    """Per-list rules: no unknown generics, no generic beside its member or a generic sharing one."""
    for entry in archs:
        if gtmod.is_generic_shaped(entry) and not table.has(entry):
            raise ConfigError(
                f"{where}: arch entry '{entry}' is a generic target name absent "
                f"from the generic target table {table.path} "
                f"(known: {', '.join(table.names())})"
            )
    advice = (
        "list one, or author two packs (an explicit override plus a generic "
        "fallback are separate packs)"
    )
    for i, x in enumerate(archs):
        for y in archs[i + 1 :]:
            if table.has(x) and table.has(y):
                shared = [m for m in table.members(x) if m in table.members(y)]
                if shared:
                    raise ConfigError(
                        f"{where}: 'arch' lists '{x}' and '{y}': the two generics "
                        f"share member {shared[0]}; {advice}"
                    )
                continue
            generic, member = (x, y) if table.has(x) else (y, x)
            if table.has(generic) and member in table.members(generic):
                raise ConfigError(
                    f"{where}: 'arch' lists '{x}' and '{y}': {generic} contains "
                    f"{member}; {advice}"
                )


def _check_generic_arch(config: IngestorConfig) -> None:
    """Pre-mint check #4a: the packer's generic-target rules (see descriptor-packaging/README.md)."""
    table = _generic_table()
    for pack in config.packs:
        where = f"pack '{pack.name}'"
        _check_arch_list_generics(pack.arch, where, table)
        pack_generics = [a for a in pack.arch if gtmod.is_generic_shaped(a)]
        for kernel in pack.kernels:
            kernel_where = f"{where} kernel '{kernel.name}'"
            _check_arch_list_generics(kernel.arch, kernel_where, table)
            if kernel.kernel_source.kind == KERNEL_SOURCE_KIND_ROCKE:
                rocke_generics = [
                    a
                    for a in (pack_generics or kernel.arch)
                    if gtmod.is_generic_shaped(a)
                ]
                if rocke_generics:
                    raise ConfigError(
                        f"{kernel_where}: rocKE does not support generic targets "
                        f"yet (arch '{rocke_generics[0]}')"
                    )
            stamped = (
                list(kernel.arch or pack.arch)
                if kernel.kernel_source.kind == KERNEL_SOURCE_KIND_HSACO
                else list(kernel.arch)
            )
            for generic in stamped:
                if gtmod.is_generic_shaped(generic) and generic not in pack.arch:
                    raise ConfigError(
                        f"{kernel_where}: declares generic target '{generic}' but "
                        f"the pack does not list '{generic}'; it would ship in no "
                        f"shard"
                    )
            if not pack_generics or not stamped:
                continue
            lists_all = all(g in stamped for g in pack_generics)
            only_listed = all(a in pack.arch for a in stamped)
            if not lists_all or not only_listed:
                raise ConfigError(
                    f"{where}: pack lists generic target(s) {pack_generics} (arch "
                    f"{pack.arch}) but kernel '{kernel.name}' declares arch "
                    f"{stamped}; a kernel under a generic pack must list every "
                    f"generic of the KDP and only entries the KDP lists"
                )


def _check_kernel_arch_subset_of_pack(config: IngestorConfig) -> None:
    """Pre-mint check #4: a kernel's arch must be a subset of its pack's.

    Mirrors ``ingestor/DeviceProperties.hpp``'s ``archCovers`` over expanded device sets.
    """
    table = _generic_table()
    for pack in config.packs:
        if not pack.arch:
            continue
        for kernel in pack.kernels:
            if not kernel.arch:
                continue
            reaching = [
                a for a in kernel.arch if not gtmod.covers(pack.arch, [a], table)
            ]
            if reaching:
                raise ConfigError(
                    f"pack '{pack.name}' kernel '{kernel.name}' declares arch "
                    f"{kernel.arch}, which reaches past the pack's arch "
                    f"{pack.arch} (entries not covered: {reaching}). "
                    f"archCovers(pack.arch, kernel.arch) would fail this file "
                    f"at parse time with 'reaches past the pack's arch'."
                )


def _check_arch_shape(config: IngestorConfig) -> list[str]:
    """Pre-mint check #5: arch entries are plausible gfx-prefixed base ids.

    A shape violation (``GFX942``, ``" gfx942"``, a feature suffix) is a
    ``ConfigError``, mirroring ``isPlausibleArchBaseId``; a well-formed but
    unrecognized id (``gfx94``) is a warning. Returns the warnings emitted,
    also raised via ``warnings.warn``.
    """
    messages: list[str] = []
    table = _generic_table()

    def check_list(archs: list, where: str) -> None:
        for arch in archs:
            if not ARCH_BASE_ID_PATTERN.match(arch):
                raise ConfigError(
                    f"{where} arch entry '{arch}' is not a plausible "
                    f"gfx-prefixed base id (lowercase 'gfx' + alnum/-/_, no "
                    f"feature suffix such as ':sramecc+', no leading/trailing "
                    f"whitespace). This mirrors the loader's own "
                    f"isPlausibleArchBaseId shape check -- a value failing it "
                    f"parses fine and then declines on every device, logging "
                    f"exactly what a healthy cross-arch install logs."
                )
            if arch not in KNOWN_ARCH_BASE_IDS and not table.has(arch):
                message = (
                    f"{where} arch entry '{arch}' is well-formed but not a "
                    f"recognized gfx target id (e.g. a typo like 'gfx94' for "
                    f"'gfx942'). It will parse and load fine, then decline on "
                    f"every real device, logged as an ordinary INFO decline "
                    f"indistinguishable from a deliberate arch exclusion."
                )
                messages.append(message)
                _warnings.warn(message, UserWarning, stacklevel=3)

    for pack in config.packs:
        check_list(pack.arch, f"pack '{pack.name}'")
        for kernel in pack.kernels:
            check_list(kernel.arch, f"pack '{pack.name}' kernel '{kernel.name}'")

    return messages


def _check_dialect(config: IngestorConfig) -> None:
    """Require a known dialect, and an ``arch`` on a packaged bundle:
    ``hkp_pack._validate_kdp`` requires it where the runtime loader treats
    absence as a wildcard."""
    if config.dialect not in DIALECTS:
        raise ConfigError(
            f"dialect '{config.dialect}' must be one of {DIALECTS}. "
            f"'{DIALECT_DIRECT_LOAD}' emits descriptors the runtime loader reads "
            f"straight out of the provider's descriptors/ tree; "
            f"'{DIALECT_PACKAGED}' emits descriptors hkp_pack compiles/lowers "
            f"into a per-arch .kpack archive at build time."
        )
    if not config.is_packaged:
        return
    for pack in config.packs:
        if not pack.arch:
            raise ConfigError(
                f"pack '{pack.name}' declares no 'arch', which the packaged "
                f"dialect requires: hkp_pack validates every KDP for a non-empty "
                f"arch list and uses it to decide which per-arch shard the "
                f"descriptor ships in. (The runtime loader is laxer -- it reads "
                f"an absent arch as a wildcard -- but a packaged descriptor is "
                f"read by the packager first.)"
            )


def _check_contained_under_descriptors(
    config: IngestorConfig, subpath: str, authored: str, example: str
) -> None:
    """Reject a ``descriptors/`` subpath that is not relative or walks out of it.

    ``subpath`` is the part joined under ``descriptors/``; ``authored`` is the
    ``authored_subpath`` value as the config states it, for the message.
    """
    # Read with Windows semantics on either host so a config validated on
    # Linux and generated on Windows gets the same answer: backslash is a
    # separator there, and ``C:x`` is drive-relative rather than rooted.
    stated = PureWindowsPath(subpath)
    if stated.drive or stated.root:
        raise ConfigError(
            f"engine '{config.engine.name}' is a '{config.dialect}' bundle "
            f"whose 'authored_subpath' is '{authored}', which is not relative. "
            f"It is joined under the bundle's 'descriptors/' source root, and a "
            f"rooted or drive-qualified subpath does not join -- the descriptors "
            f"land outside --output-dir. State a path relative to 'descriptors/', "
            f"e.g. {example}."
        )
    resolved = posixpath.normpath(stated.as_posix())
    if resolved == ".." or resolved.startswith("../"):
        raise ConfigError(
            f"engine '{config.engine.name}' is a '{config.dialect}' bundle "
            f"whose 'authored_subpath' '{authored}' resolves to '{resolved}', "
            f"outside the 'descriptors/' source root it is joined into -- it "
            f"would write this bundle's files above --output-dir and install "
            f"them where hkp_pack never walks. State a path under 'descriptors/', "
            f"e.g. {example}."
        )


def _check_authored_subpath(config: IngestorConfig) -> None:
    """Check ``authored_subpath`` against the dialect's tree.

    ``direct_load`` must name one of the authored sets, each a separate pack
    target reaching a different binary, or a subpath of the production
    ``descriptors/`` root for a bundle the plugin ships. ``packaged`` is
    free-form but must be a relative subpath of the ``descriptors/`` source
    root: ``descriptor_dir`` joins the two as a string, so ``..`` or an
    absolute path would let ``render()`` write above ``--output-dir``. Checked
    lexically, since no output directory exists yet.
    """
    if config.is_packaged:
        if not config.authored_subpath:
            return
        _check_contained_under_descriptors(
            config,
            config.authored_subpath,
            config.authored_subpath,
            f"'{config.kernel_source_kind}/{config.engine.slug}' (the default)",
        )
        return
    if config.is_shipped_direct_load:
        subpath = config.authored_subpath[len(DIRECT_LOAD_SHIPPED_PREFIX) :]
        example = f"'{DIRECT_LOAD_SHIPPED_PREFIX}<producer>/{config.engine.slug}'"
        if posixpath.normpath(PureWindowsPath(subpath or ".").as_posix()) == ".":
            raise ConfigError(
                f"engine '{config.engine.name}' is a shipped "
                f"'{DIALECT_DIRECT_LOAD}' bundle whose 'authored_subpath' "
                f"'{config.authored_subpath}' names the 'descriptors/' root itself. "
                f"Name the bundle's own folder under it, e.g. {example}."
            )
        _check_contained_under_descriptors(
            config, subpath, config.authored_subpath, example
        )
        return
    if config.authored_subpath not in AUTHORED_TEST_SETS:
        stated = (
            f"'{config.authored_subpath}'" if config.authored_subpath else "nothing"
        )
        raise ConfigError(
            f"engine '{config.engine.name}' is a '{DIALECT_DIRECT_LOAD}' bundle, so "
            f"'authored_subpath' must name the authored set it is written into, and "
            f"it states {stated}. Use one of: "
            f"{', '.join(AUTHORED_TEST_SETS)}. Each is a separate pack target under "
            f"test_descriptors/, so the set decides which shard these descriptors "
            f"land in and which test binary can read them -- the consuming binary "
            f"chooses it and this tool cannot infer it. A bundle the plugin ships "
            f"instead states '{DIRECT_LOAD_SHIPPED_PREFIX}<subpath>'."
        )


def _check_kernel_source_kind_implemented(config: IngestorConfig) -> None:
    """Reject a ``kernel_source.kind`` the configured dialect cannot emit.

    Each rejection names the dialect, because the common mistake is a real kind
    belonging to the other one, which a bare "unsupported" would hide.
    """
    emittable = EMITTABLE_KINDS_BY_DIALECT[config.dialect]
    for kind_source, where in [(config.kernel_source_kind, "kernel_source_kind")] + [
        (
            kernel.kernel_source.kind,
            f"pack '{pack.name}' kernel '{kernel.name}'.kernel_source.kind",
        )
        for pack in config.packs
        for kernel in pack.kernels
    ]:
        if kind_source not in KERNEL_SOURCE_KINDS:
            raise ConfigError(
                f"{where} '{kind_source}' is not a recognized kernel_source kind. "
                f"Recognized: {', '.join(KERNEL_SOURCE_KINDS)}."
            )
        if kind_source in emittable:
            continue

        if kind_source == KERNEL_SOURCE_KIND_HSACO_FILE:
            raise ConfigError(
                f"{where} is '{kind_source}', which no adapter implements on "
                f"either path. The runtime needs supportsSourceKind() on "
                f"IKernelDispatchHandler -- a shared-SDK interface change that "
                f"does not exist on develop and wants its own sign-off."
            )
        if kind_source == KERNEL_SOURCE_KIND_KPACK:
            raise ConfigError(
                f"{where} is 'kpack', which is a PRODUCED kind, never an "
                f"authored one. hkp_pack writes it -- stamping library, "
                f"toc_key, symbol and sha256 from the artifact it actually "
                f"built -- when it lowers a 'hip', 'rocke' or 'hsaco' descriptor. "
                f"Authoring those four by hand would be a second source of "
                f"truth that silently disagrees with the archive. Author "
                f"'{KERNEL_SOURCE_KIND_ROCKE}', '{KERNEL_SOURCE_KIND_HIP}' or "
                f"'{KERNEL_SOURCE_KIND_HSACO}' under dialect '{DIALECT_PACKAGED}' "
                f"instead."
            )
        if kind_source == KERNEL_SOURCE_KIND_ROCKE_BUILDER:
            raise ConfigError(
                f"{where} is 'rocke_builder', the runtime enum spelling, which "
                f"the loader parses and nothing dispatches. A rocKE kernel never "
                f"reaches the runtime as rocKE: hkp_pack lowers it through comgr "
                f"at build time and rewrites the shipped descriptor to 'kpack'. "
                f"Author kind '{KERNEL_SOURCE_KIND_ROCKE}' under dialect "
                f"'{DIALECT_PACKAGED}'."
            )
        # A real kind, wrong dialect -- the most likely mistake, so say exactly
        # which one-line change fixes it.
        other = (
            DIALECT_PACKAGED
            if config.dialect == DIALECT_DIRECT_LOAD
            else DIALECT_DIRECT_LOAD
        )
        if kind_source in EMITTABLE_KINDS_BY_DIALECT[other]:
            raise ConfigError(
                f"{where} is '{kind_source}', which belongs to dialect "
                f"'{other}', but this config declares dialect "
                f"'{config.dialect}' (which emits "
                f"{', '.join(emittable)}). Set 'dialect: {other}', or use one "
                f"of this dialect's kinds."
            )
        raise ConfigError(
            f"{where} is '{kind_source}', which dialect '{config.dialect}' "
            f"cannot emit (it emits {', '.join(emittable)})."
        )


def _check_kernel_source_fields(config: IngestorConfig) -> None:
    """Each kernel supplies its kind's own fields, and no other kind's.

    Mirrors ``hkp_pack._validate_ukd_fields``, checked here so an author sees it
    before a comgr run rather than after.
    """
    required_by_kind = _REQUIRED_KERNEL_SOURCE_FIELDS
    for pack in config.packs:
        for kernel in pack.kernels:
            for ks, where in (
                (
                    kernel.kernel_source,
                    f"pack '{pack.name}' kernel '{kernel.name}'.kernel_source",
                ),
                *(
                    (
                        launch,
                        f"pack '{pack.name}' kernel '{kernel.name}'.kernel_source."
                        f"launches['{name}']",
                    )
                    for name, launch in kernel.kernel_source.launches.items()
                ),
            ):
                for attr in required_by_kind.get(ks.kind, ()):
                    if not getattr(ks, attr):
                        raise ConfigError(
                            f"{where} is kind '{ks.kind}' but supplies no "
                            f"'{attr}'. Kind '{ks.kind}' requires "
                            f"{', '.join(required_by_kind[ks.kind])}."
                        )
                if ks.kind == KERNEL_SOURCE_KIND_ROCKE and not isinstance(
                    ks.spec, dict
                ):
                    raise ConfigError(f"{where}: 'spec' must be a mapping.")
            ks = kernel.kernel_source
            where = f"pack '{pack.name}' kernel '{kernel.name}'.kernel_source"
            if ks.kind == KERNEL_SOURCE_KIND_HSACO and not (kernel.arch or pack.arch):
                raise ConfigError(
                    f"{where} is kind 'hsaco' but neither the kernel nor its pack "
                    f"states an 'arch'. A prebuilt code object targets specific "
                    f"processors, so it must list the arch(es) it runs on (a "
                    f"generic-target object lists every arch it runs on); without "
                    f"one it would enter every arch shard."
                )


#: A pack's ``dispatch`` name becomes part of a native symbol.
_PACK_DISPATCH_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


def _pack_dispatch(pack_raw: dict) -> str:
    """The pack's ``dispatch`` name, "" for the engine's own handler."""
    name = pack_raw.get("dispatch", "")
    if name and (not isinstance(name, str) or not _PACK_DISPATCH_NAME.match(name)):
        raise ConfigError(
            f"pack '{pack_raw['name']}' dispatch {name!r} must be a lowercase "
            f"identifier (it names the native symbol "
            f"'<namespace>.{{dispatch}}_dispatch')."
        )
    return name


def _check_launch_names_agree(config: IngestorConfig) -> None:
    """Every kernel of an engine, or of a slot for a slotted engine, names the
    same set of launches.

    A dispatch handler declares the one set of launch names it launches
    (``launchNames()``, which the generated native stub emits). The state manager
    drops a kernel whose set differs from its handler's, so a config mixing
    single-launch and multi-launch kernels on one handler, or two different sets,
    would generate cleanly and ship kernels that are dropped at load. For an
    unslotted engine the packs share its handler unless a pack names its own
    (``dispatch``); for a slotted engine each slot has its own handler, so slots
    may differ from one another (RFC 0021 §4).
    """
    scopes: dict = {}
    for pack in config.packs:
        scope = pack.slot if config.is_slotted else pack.dispatch
        for kernel in pack.kernels:
            names = frozenset(kernel.kernel_source.launches)
            where = f"pack '{pack.name}' kernel '{kernel.name}'"
            expected, first = scopes.setdefault(scope, (names, where))
            if names != expected:
                if config.is_slotted:
                    owner = f"One slot ('{scope}') has one dispatch handler"
                    split_into = "slots"
                else:
                    owner = "One dispatch handler"
                    split_into = "a pack that names its own dispatch"
                raise ConfigError(
                    f"{where} names launches {sorted(names) or 'none'}, but "
                    f"{first} names {sorted(expected) or 'none'}. {owner}, which "
                    f"declares one set of launch names, and a kernel whose set "
                    f"differs is dropped when the catalog loads. Put the kernels "
                    f"of another launch set in {split_into}."
                )


def _check_specialization_declaration(config: IngestorConfig) -> None:
    """Check the ``specialization`` block: which metadata fields the compiler
    specialized on, and how each is read off the builder object.

    It becomes the ``provenance.specialization_contract`` the emitted KDP
    carries, which is all a machine checking a shipped bundle has; every claim
    is one ``hkp_pack.agreement.validate_consumer`` tests.

    The partition over ``kmd_fields`` is exhaustive and disjoint: each field is
    either consumed by the builder (``metadata_fields``, with a binding) or
    matcher-only. A ``rocke`` kernel's spec keys reached the compiler, so they
    cannot be matcher-only; direct-load, ``hip`` and ``hsaco`` state
    ``metadata_fields: []`` explicitly. Presence is enforced at emission.
    """
    declaration = config.specialization
    if not declaration:
        return
    _require_specialization_mapping(declaration)
    unknown = sorted(set(declaration) - _KNOWN_SPECIALIZATION)
    if unknown:
        raise ConfigError(
            f"'specialization' declares {unknown}, which this loader does not "
            f"read. Known keys: {sorted(_KNOWN_SPECIALIZATION)}. 'engine_id' and "
            f"'kmd_id' are assigned at generation (reused from a prior bundle or minted) and stamped on automatically; a "
            f"'consumers' list belongs to the emitted contract, not to a config, "
            f"which declares exactly one engine and one KMD."
        )

    declared = [f.name for f in config.kmd_fields]
    partition = {}
    for key in ("metadata_fields", "matcher_only_fields"):
        value = declaration.get(key) or []
        if not isinstance(value, list) or any(not isinstance(n, str) for n in value):
            raise ConfigError(
                f"'specialization.{key}' must be a list of kmd_fields names; got "
                f"{value!r}."
            )
        repeated = sorted({n for n in value if value.count(n) > 1})
        if repeated:
            raise ConfigError(
                f"'specialization.{key}' names {repeated} more than once."
            )
        partition[key] = list(value)

    checked = set(partition["metadata_fields"])
    matcher_only = set(partition["matcher_only_fields"])
    both = sorted(checked & matcher_only)
    if both:
        raise ConfigError(
            f"'specialization' lists {both} in BOTH 'metadata_fields' and "
            f"'matcher_only_fields'. A field is either one the compiler consumed "
            f"or one only the matcher reads; a field claiming to be both makes "
            f"the declaration self-contradictory, and a checker cannot decide "
            f"whether to demand a binding for it."
        )
    unpartitioned = sorted(set(declared) - checked - matcher_only)
    invented = sorted((checked | matcher_only) - set(declared))
    if unpartitioned or invented:
        raise ConfigError(
            f"'specialization' must partition the declared kmd_fields "
            f"{sorted(declared)} exhaustively: "
            f"{unpartitioned} are in neither 'metadata_fields' nor "
            f"'matcher_only_fields', and {invented} name no kmd_fields entry. An "
            f"unlisted field reads to a checker as one nobody specialized on, so "
            f"a value that decided the compiled binary would be passed over "
            f"unchecked."
        )

    bindings = declaration.get("bindings") or {}
    _require_mapping(bindings, "'specialization.bindings'")
    if set(bindings) != checked:
        raise ConfigError(
            f"'specialization.bindings' keys {sorted(bindings)} must equal "
            f"'metadata_fields' {sorted(checked)}. A checked field without a "
            f"binding cannot be read back off the builder object, and a binding "
            f"for an unchecked field describes a read nothing performs."
        )
    for name, binding in bindings.items():
        _require_mapping(binding, f"'specialization.bindings[{name}]'")
        if set(binding) not in ({"field"}, {"method"}):
            raise ConfigError(
                f"'specialization.bindings[{name}]' is {binding!r}; it must name "
                f"exactly one of 'field' (a direct attribute of the hydrated spec "
                f"or builder object) or 'method' (an existing zero-argument "
                f"effective accessor on that same object). Naming both leaves the "
                f"checker to choose which reading is authoritative, and naming "
                f"neither leaves it nothing to read."
            )
        accessor = next(iter(binding.values()))
        if not isinstance(accessor, str) or not accessor.isidentifier():
            raise ConfigError(
                f"'specialization.bindings[{name}]' must name one explicit "
                f"attribute; {accessor!r} is not an identifier. A computed or "
                f"guessed accessor name is how a checker ends up reading a "
                f"convention nobody implemented and reporting agreement anyway."
            )

    vocabulary = declaration.get("vocabulary") or {}
    _require_mapping(vocabulary, "'specialization.vocabulary'")
    stray = sorted(set(vocabulary) - checked)
    if stray:
        raise ConfigError(
            f"'specialization.vocabulary' translates {stray}, which "
            f"'metadata_fields' does not carry, so the translation would have no "
            f"effect -- and an untranslated builder spelling in metadata loads "
            f"cleanly, reconciles on every count, and matches nothing."
        )
    for name, spellings in vocabulary.items():
        _require_mapping(spellings, f"'specialization.vocabulary[{name}]'")

    kinds = {
        kernel.kernel_source.kind for pack in config.packs for kernel in pack.kernels
    }
    if KERNEL_SOURCE_KIND_ROCKE in kinds:
        # The base spec alone: a launch may state a kmd field only at the value
        # the base spec holds (`_build_launches`), so no launch adds one.
        specialized = {
            name
            for pack in config.packs
            for kernel in pack.kernels
            for name in (kernel.kernel_source.spec or {})
        } & set(declared)
        waived = sorted(specialized & matcher_only)
        if waived:
            raise ConfigError(
                f"'specialization' calls {waived} matcher-only, but a "
                f"'{KERNEL_SOURCE_KIND_ROCKE}' kernel's kernel_source.spec carries "
                f"those keys -- they are hydrated into the spec dataclass the "
                f"builder is called with, so they demonstrably reached the "
                f"compiler. Declaring a field the compiler consumed as matcher-only "
                f"removes it from the agreement check while it keeps deciding the "
                f"binary. List them in 'metadata_fields' with a binding each."
            )
    elif checked:
        raise ConfigError(
            f"'specialization.metadata_fields' names {sorted(checked)}, but no "
            f"kernel in this config is built from a compiled specialization "
            f"(kinds: {sorted(kinds)}). The direct-load, "
            f"'{KERNEL_SOURCE_KIND_HIP}' and '{KERNEL_SOURCE_KIND_HSACO}' paths "
            f"hydrate no builder object, so there "
            f"is nothing for a binding to read back and no agreement to check. "
            f"Declare 'metadata_fields: []' and list every field under "
            f"'matcher_only_fields'."
        )


def _check_workspace_policy(config: IngestorConfig) -> None:
    if config.workspace_policy not in WORKSPACE_POLICIES:
        raise ConfigError(
            f"workspace_policy '{config.workspace_policy}' must be one of "
            f"{WORKSPACE_POLICIES}."
        )


def _check_slot_pack_discriminators(config: IngestorConfig) -> None:
    """The discriminator rule per slot (RFC 0021 §4): a slot serving one graph
    with several packs narrows them by operation, so each of its packs needs a
    discriminator; a slot with one pack needs none. Discriminators name UMD
    files and matcher symbols, so they are unique across the engine."""
    for slot in config.slots:
        packs = [p for p in config.packs if p.slot == slot.name]
        if not packs:
            raise ConfigError(
                f"slot '{slot.name}' declares no packs. Every slot is required "
                f"(RFC 0021 §3 rule 2): an engine with an empty slot declines "
                f"every graph."
            )
        if len(packs) > 1:
            missing = [p.name for p in packs if not p.discriminator]
            if missing:
                raise ConfigError(
                    f"packs {missing} declare no 'discriminator', but slot "
                    f"'{slot.name}' has {len(packs)} packs. Every pack of a "
                    f"multi-pack slot needs a discriminator to name its own "
                    f"operation-scoped matcher symbol."
                )
        else:
            if packs[0].discriminator:
                raise ConfigError(
                    f"pack '{packs[0].name}' declares a discriminator, but slot "
                    f"'{slot.name}' has only one pack. A lone pack of a slot "
                    f"needs no operation-scoped matcher. Remove the discriminator."
                )
    names = [p.discriminator for p in config.packs if p.discriminator]
    if len(names) != len(set(names)):
        raise ConfigError(f"packs declare duplicate discriminators: {names}.")


def _check_slot_declarations(config: IngestorConfig) -> None:
    """Check every slot's knobs (pre-mint check #2, per slot) and the
    ``shared_workspace`` token (RFC 0021 §4, §6)."""
    for slot in config.slots:
        view = config.slot_view(slot)
        _reject_repeats(slot.knobs, "knob", f"slots[{slot.name}].knobs")
        _check_knobs_int_typed(view, where=f"slots[{slot.name}].knobs")
    token = config.engine.shared_workspace
    if token != "" and (
        not isinstance(token, str)
        or not token.startswith(SHARED_WORKSPACE_TOKEN_PREFIX)
        or token == SHARED_WORKSPACE_TOKEN_PREFIX
    ):
        raise ConfigError(
            f"engine.shared_workspace {token!r} must name a bound token under the "
            f"'{SHARED_WORKSPACE_TOKEN_PREFIX}' root the engine's native graph "
            f"match publishes (e.g. 'ws.bytes')."
        )


def _for_each_kmd_scope(config: IngestorConfig, check) -> None:
    """Run a per-KMD check on the engine, or on each slot's `slot_view`, with
    the slot named in any refusal."""
    if not config.is_slotted:
        check(config)
        return
    for slot in config.slots:
        try:
            check(config.slot_view(slot))
        except ConfigError as error:
            raise ConfigError(f"slot '{slot.name}': {error}") from None


def _check_pack_discriminators(config: IngestorConfig) -> None:
    """A multi-pack engine either names an operation-scoped matcher symbol
    per pack, each pack declaring its own discriminator, or declares none and
    shards one catalog across its packs; a single-pack engine must not declare
    one (there is nothing to discriminate -- see the UMD policy)."""
    if config.is_slotted:
        _check_slot_pack_discriminators(config)
    elif config.is_multi_pack:
        missing = [p.name for p in config.packs if not p.discriminator]
        if missing and len(missing) != len(config.packs):
            raise ConfigError(
                f"packs {missing} declare no 'discriminator', but other packs "
                f"of this engine do. Either every pack names its own "
                f"operation-scoped matcher symbol (e.g. 'add' -> "
                f"'<engine>.add_match'), or none does and the packs are shards "
                f"of one catalog that the engine's graph_match admits alone."
            )
        names = [p.discriminator for p in config.packs if p.discriminator]
        if len(names) != len(set(names)):
            raise ConfigError(f"packs declare duplicate discriminators: {names}.")
    else:
        for pack in config.packs:
            if pack.discriminator:
                raise ConfigError(
                    f"pack '{pack.name}' declares a discriminator, but this "
                    f"engine has only one pack. A single-pack engine's "
                    f"graph_match both admits the node type and validates "
                    f"shape in one pass -- it needs no operation-scoped "
                    f"matcher, and TestConvFwdPack.cpp asserts exactly zero "
                    f"graph-scoped matchers for this shape. Remove the "
                    f"discriminator."
                )
    if not config.packs:
        raise ConfigError("packs must declare at least one pack.")
    # Pack names key the pack's descriptor id and its output filename
    # (`<engine-slug>_<pack-name>.kdp.json`), so two packs sharing a name
    # collide twice: same id, and the second file overwrites the first.
    pack_names = [pack.name for pack in config.packs]
    duplicate_names = sorted({n for n in pack_names if pack_names.count(n) > 1})
    if duplicate_names:
        raise ConfigError(
            f"packs declare duplicate names: {duplicate_names}. A pack name keys "
            f"both its descriptor id and its output file, so duplicates overwrite "
            f"each other silently."
        )
    for pack in config.packs:
        if not pack.kernels:
            raise ConfigError(f"pack '{pack.name}' declares no kernels.")


#: The ``<STEM>_MATCHER_SYMBOL`` constants ``native.cpp.j2`` emits with a
#: literal stem, outside its per-pack loop. They share the matcher-symbol
#: namespace with the per-pack constants, so a discriminator folding onto one
#: redefines it. ``tests/test_config_loader.py`` compares this tuple with the
#: stems in the template.
RESERVED_MATCHER_SYMBOL_STEMS = ("GRAPH", "KERNEL")


def _check_emitted_identifiers(config: IngestorConfig) -> None:
    """Check every name spliced into a generated C++ identifier or emitted path
    for shape and collisions.

    ``native.cpp.j2`` interpolates each kmd field name uppercased into
    ``<NAME>_FIELD`` and each pack discriminator into ``<NAME>_MATCHER_SYMBOL``
    and ``<name>OperationMatches``; the two suffixes are independent
    namespaces, and a discriminator must also avoid the reserved stems.

    The engine's local name is checked against two rules, since
    `pascal_name`/`camel_name` are C++ identifiers while `slug` is a directory
    name and file stem. It is read through `EngineSpec`, so this runs after
    check #1. A pack's name is the other half of that stem (`kdp_stem` builds
    ``<engine-slug>_<pack-name>``) and is checked for every engine.
    """
    symbol = config.engine.census_name_symbol
    if symbol is not None and (
        not isinstance(symbol, str) or not CXX_IDENTIFIER_PATTERN.fullmatch(symbol)
    ):
        raise ConfigError(
            f"engine.census_name_symbol {symbol!r} must be a C++ identifier "
            "declared by IngestorPacks.hpp."
        )

    slug = config.engine.slug_override
    if slug is not None and (
        not isinstance(slug, str) or not PATH_STEM_PATTERN.fullmatch(slug)
    ):
        raise ConfigError(
            f"engine.slug {slug!r} must be a single path stem, matching "
            f"^[A-Za-z0-9_][A-Za-z0-9_-]*$: it names the descriptor directory and "
            f"the stem of every descriptor file under it."
        )

    for derived, emitted_as in (
        (
            config.engine.pascal_name,
            "the classes 'Test<NAME>Packs' and '<NAME>DispatchHandler', the "
            "functions 'register<NAME>Symbols' and 'reset<NAME>ModuleCache', and "
            "the file 'packs/<NAME>Native.cpp'",
        ),
        (
            config.engine.camel_name,
            "the functions '<name>GraphMatches' and '<name>DispatchHandler'",
        ),
    ):
        if not CXX_IDENTIFIER_PATTERN.match(derived):
            raise ConfigError(
                f"engine.name '{config.engine.name}' derives '{derived}' from its "
                f"local name '{config.engine.local_name}', which must be a C++ "
                f"identifier, matching ^[A-Za-z_][A-Za-z0-9_]*$. It names "
                f"{emitted_as}. Anything else is not a declined match -- it is a "
                f"file nobody wrote failing to compile. Spell the local name in "
                f"PascalCase, snake_case or kebab-case."
            )
    if not PATH_STEM_PATTERN.match(config.engine.slug):
        raise ConfigError(
            f"engine.name '{config.engine.name}' derives the slug "
            f"'{config.engine.slug}' from its local name "
            f"'{config.engine.local_name}', which must be a single path stem, "
            f"matching ^[A-Za-z0-9_][A-Za-z0-9_-]*$. The slug is this bundle's "
            f"descriptor directory name and the stem of every descriptor file "
            f"under it, so a '.' or a separator does not name a badly-spelled "
            f"bundle -- it names a different directory, and '..' names the parent "
            f"of the one this config asked for. A hyphen is fine here and is "
            f"folded away in the C++ names. Spell the local name in PascalCase, "
            f"snake_case or kebab-case."
        )
    for kmd_field in config.kmd_fields:
        if not CXX_IDENTIFIER_PATTERN.match(kmd_field.name):
            raise ConfigError(
                f"kmd_fields entry '{kmd_field.name}' must be a C++ identifier, "
                f"matching ^[A-Za-z_][A-Za-z0-9_]*$. The name is emitted uppercased "
                f"as the constant '<NAME>_FIELD' in the generated native pack, so "
                f"any other character does not decline at match time -- it fails "
                f"to compile, in a file nobody wrote."
            )
    for pack in config.packs:
        if not PATH_STEM_PATTERN.match(pack.name):
            raise ConfigError(
                f"pack name '{pack.name}' must be a single path stem, matching "
                f"^[A-Za-z0-9_][A-Za-z0-9_-]*$. A multi-pack engine names its KDP "
                f"'<engine-slug>_<pack-name>.kdp.json' and gives the descriptor the "
                f"runtime name '<namespace>:<engine-slug>_<pack-name>', so a '.' or "
                f"a separator here does not name a badly-spelled pack -- it names a "
                f"different path, and '..' reaches out of the directory this config "
                f"asked for. A hyphen is fine: the pack name is never folded into a "
                f"C++ identifier, which is what this pack's 'discriminator' is for. "
                f"Spell it in snake_case or kebab-case."
            )
        if pack.discriminator and not CXX_IDENTIFIER_PATTERN.match(pack.discriminator):
            raise ConfigError(
                f"pack '{pack.name}' discriminator '{pack.discriminator}' must be "
                f"a C++ identifier, matching ^[A-Za-z_][A-Za-z0-9_]*$. It names "
                f"both the constant '<NAME>_MATCHER_SYMBOL' and the function "
                f"'{pack.discriminator}OperationMatches' in the generated native "
                f"pack, so any other character fails to compile there."
            )

    def claim(claims: dict, name: str, suffix: str, claimant: str) -> None:
        # Presence, not inequality: comparing descriptions would let an exact
        # duplicate claim a constant already taken, and the identifier is
        # emitted once per entry either way.
        constant = f"{name.upper()}{suffix}"
        if constant in claims:
            raise ConfigError(
                f"{claimant} and {claims[constant]} both emit the constant "
                f"'{constant}' in the generated native pack -- a redefinition the "
                f"compiler rejects. Two entries that differ only in case, or not at "
                f"all, land on one identifier. Rename or remove whichever of the two "
                f"this config owns."
            )
        claims[constant] = claimant

    field_claims: dict = {}
    for kmd_field in config.kmd_fields:
        claim(
            field_claims,
            kmd_field.name,
            "_FIELD",
            f"kmd_fields entry '{kmd_field.name}'",
        )

    matcher_claims: dict = {
        f"{stem}_MATCHER_SYMBOL": (
            f"the fixed {stem}_MATCHER_SYMBOL every generated native pack declares"
        )
        for stem in RESERVED_MATCHER_SYMBOL_STEMS
    }
    for pack in config.packs:
        if pack.discriminator:
            claim(
                matcher_claims,
                pack.discriminator,
                "_MATCHER_SYMBOL",
                f"pack '{pack.name}' discriminator '{pack.discriminator}'",
            )


def _check_rocke_rankers_record_their_training(config: IngestorConfig) -> None:
    """A ``sort_kernel_catalog`` binding over a rocke catalog needs both training records.

    For the engine and each slot that binds a ranker under some arch, when every kernel
    it ranks (the engine's packs, or the packs with that ``slot``) is ``kind: rocke``,
    ``trained_catalog_sha256`` and ``trained_codegen`` must be set. Their loaders already
    require the keys to equal the bound arches, so set means every bound arch is gated
    (tests/test_trained_rankers.py compares both with the shipped KDPs). Other kinds have
    no codegen fingerprint and keep the catalog record optional here.
    """
    owners = [("engine", config.engine, config.packs)] + [
        (f"slots[{slot.name}]", slot, [p for p in config.packs if p.slot == slot.name])
        for slot in config.slots
    ]
    for where, owner, packs in owners:
        bound = sorted((owner.heuristics or {}).get("sort_kernel_catalog", {}))
        kinds = {kernel.kernel_source.kind for pack in packs for kernel in pack.kernels}
        if not bound or kinds != {KERNEL_SOURCE_KIND_ROCKE}:
            continue
        missing = [
            key
            for key in ("trained_catalog_sha256", "trained_codegen")
            if not getattr(owner, key)
        ]
        if missing:
            raise ConfigError(
                f"{where} binds sort_kernel_catalog models for {bound} over a rocke "
                f"catalog without {' or '.join(f'{where}.{k}' for k in missing)}: "
                f"record the catalog (tools/catalog_fingerprint.py) and the code "
                f"(tools/codegen_fingerprint.py, with trained_at and basis) the models "
                f'were trained on, so a change to either is caught. See "Trained '
                f'rankers and catalog changes" in the README.'
            )


def _validate_config(config: IngestorConfig) -> list[str]:
    """Run every pre-mint check, in order.

    Returns any non-fatal warning messages (currently only from check #5).
    """
    # The dialect decides which kinds are legal, so it is settled first --
    # every kind diagnostic below names it.
    _check_dialect(config)

    _check_engine_name_scoped(config)  # #1
    # After the name, before the knobs: both read the engine block, and a name
    # defect is the one an author fixes first.
    _check_engine_declaration(config)
    if config.is_slotted:
        _check_slot_declarations(config)  # #2, per slot
    else:
        if config.engine.shared_workspace != "":
            raise ConfigError(
                "key 'shared_workspace' requires 'slots': only a slotted engine "
                "has a shared workspace region (RFC 0021 §6)."
            )
        _check_knobs_addressable(config)  # #2
    _for_each_kmd_scope(config, _check_kernel_metadata_against_kmd)  # #3
    # After #3, which establishes that every declared type is one of
    # KMD_FIELD_TYPES; the default_value check indexes _METADATA_TYPE_CHECKS by it.
    _for_each_kmd_scope(config, _check_kmd_default_values)
    _check_kernel_priority(config)
    _check_generic_arch(config)
    _check_kernel_arch_subset_of_pack(config)  # #4
    warnings_out = _check_arch_shape(config)  # #5

    # Additional structural checks needed for a config to generate at all;
    # not among the five loader-mirroring checks, but still pre-mint.
    _check_kernel_source_kind_implemented(config)
    _check_kernel_source_fields(config)
    _check_rocke_rankers_record_their_training(config)
    _check_launch_names_agree(config)
    # After the kind checks: the declaration's obligations depend on which
    # kinds this config builds, so an unrecognized kind is named as a kind
    # problem rather than a specialization one.
    _for_each_kmd_scope(config, _check_specialization_declaration)
    _check_workspace_policy(config)
    _check_pack_discriminators(config)
    # After the discriminator check, which decides whether a pack carries one:
    # a single-pack engine emits no matcher symbol, so there is no identifier
    # to shape.
    _check_emitted_identifiers(config)
    # Last, because it is about where the bundle is written rather than what is
    # in it.
    _check_authored_subpath(config)

    for note in config.engine.behavior_notes:
        from .models import BEHAVIOR_NOTES

        if note not in BEHAVIOR_NOTES:
            raise ConfigError(
                f"engine.behavior_notes names '{note}', which is not in the "
                f"closed vocabulary {BEHAVIOR_NOTES}. The loader hard-rejects "
                f"anything else."
            )

    for note in config.engine.numerical_notes or []:
        from .models import NUMERICAL_NOTES

        if note not in NUMERICAL_NOTES:
            raise ConfigError(
                f"engine.numerical_notes names '{note}', which is not in the "
                f"closed vocabulary {NUMERICAL_NOTES}. The loader hard-rejects "
                f"anything else, including a name in the wrong case."
            )

    return warnings_out
