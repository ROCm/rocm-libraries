# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Data models for generic-kernel-ingestor descriptor generation."""

import dataclasses
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import PureWindowsPath
from typing import Optional

from . import generic_targets as gtmod

#: KMD field types the loader accepts (``DescriptorLoader.hpp``'s ``MetadataField``).
KMD_FIELD_TYPES: tuple[str, ...] = ("bool", "int", "float", "string", "int_list")

#: The two authored dialects, not interchangeable: the dialect decides the
#: ``kernel_source`` key names, the ``kind`` vocabulary and the consumer.
#: ``direct_load`` is read by ``DescriptorLoader.hpp`` from the installed
#: ``test_descriptors/`` tree (or, when shipped, from the production tree, which
#: ``hkp_pack`` passes it into unchanged); ``packaged`` is read by ``hkp_pack``, which
#: compiles ``hip``/``rocke`` kernels, packs an ``hsaco`` code object as-is
#: without compiling, and rewrites the descriptor to ``kind: kpack``.
DIALECT_DIRECT_LOAD = "direct_load"
DIALECT_PACKAGED = "packaged"
DIALECTS: tuple[str, ...] = (DIALECT_DIRECT_LOAD, DIALECT_PACKAGED)

#: The one runtime-dispatchable kind authored directly, in ``direct_load``.
KERNEL_SOURCE_KIND_EMBEDDED = "embedded_source"
#: Runtime kind, never authored: ``hkp_pack`` stamps ``library``/``toc_key``/
#: ``symbol``/``sha256`` from the artifact it built, so a config naming this
#: kind is rejected.
KERNEL_SOURCE_KIND_KPACK = "kpack"
#: Rejected by the config loader: dispatch needs ``supportsSourceKind()``,
#: which does not exist on either path.
KERNEL_SOURCE_KIND_HSACO_FILE = "hsaco_file"
#: Legacy spelling of the runtime enum, parsed by the loader but dispatchable
#: by nothing; rocKE kernels are authored as ``rocke`` in the packaged dialect.
KERNEL_SOURCE_KIND_ROCKE_BUILDER = "rocke_builder"

#: ``packaged``-dialect authored kinds, matching ``hkp_pack``'s
#: ``_validate_ukd_fields`` vocabulary exactly.
KERNEL_SOURCE_KIND_HIP = "hip"
KERNEL_SOURCE_KIND_ROCKE = "rocke"
KERNEL_SOURCE_KIND_HSACO = "hsaco"

#: ``rocke`` ``kernel_source.target`` values, matching ``hkp_pack``'s
#: ``ROCKE_TARGETS`` exactly: compile for the shard arch itself, or for its LLVM
#: generic processor.
ROCKE_TARGET_NATIVE = "native"
ROCKE_TARGET_GENERIC = "generic"
ROCKE_TARGETS: tuple[str, ...] = (ROCKE_TARGET_NATIVE, ROCKE_TARGET_GENERIC)

#: A launch name, and a rocKE ``role``: ``rocke.helpers.KernelModule`` roles and
#: the packer's ``sources`` keys share this rule (RFC 0017 §15.1).
LAUNCH_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
#: A multi-launch kernel needs at least this many launches: one launch is
#: spelled ``kernel_source``, and two spellings of one fact drift.
MIN_LAUNCHES = 2
#: The UKD version a plain UKD carries, and the one ``sources`` needs.
UKD_VERSION_BASE = "1.0"
UKD_VERSION_SOURCES = "1.1"

#: Every kind either dialect's format accepts, emittable here or not.
KERNEL_SOURCE_KINDS: tuple[str, ...] = (
    KERNEL_SOURCE_KIND_EMBEDDED,
    KERNEL_SOURCE_KIND_HSACO_FILE,
    KERNEL_SOURCE_KIND_KPACK,
    KERNEL_SOURCE_KIND_ROCKE_BUILDER,
    KERNEL_SOURCE_KIND_HIP,
    KERNEL_SOURCE_KIND_ROCKE,
    KERNEL_SOURCE_KIND_HSACO,
)

#: Kinds each dialect emits. Anything else is a ConfigError naming the dialect.
EMITTABLE_KINDS_BY_DIALECT: dict[str, tuple[str, ...]] = {
    DIALECT_DIRECT_LOAD: (KERNEL_SOURCE_KIND_EMBEDDED,),
    DIALECT_PACKAGED: (
        KERNEL_SOURCE_KIND_HIP,
        KERNEL_SOURCE_KIND_ROCKE,
        KERNEL_SOURCE_KIND_HSACO,
    ),
}

WORKSPACE_POLICIES: tuple[str, ...] = ("none", "fixed", "derived")

#: Authored descriptor sets under the provider's ``test_descriptors/`` tree.
#: Each is its own pack target, so the named set decides which shard the
#: descriptors reach and therefore which binary can read them.
AUTHORED_TEST_SETS: tuple[str, ...] = (
    "shared",
    "unit",
    "integration",
    "archive_fixture",
)

#: A ``direct_load`` ``authored_subpath`` starting with this names a SHIPPED bundle:
#: the subpath, verbatim, under the provider's production ``descriptors/`` root. The
#: packer passes ``embedded_source`` through unchanged, and the plugin's
#: ``hkp_verify_embedded_sources`` checks each ``source_file`` against the kernels the
#: plugin embeds, so the bundle's sources must be registered on the plugin target.
DIRECT_LOAD_SHIPPED_PREFIX = "descriptors/"

#: RFC 0020 §4.2's closed vocabulary for UED ``behavior_notes``.
BEHAVIOR_NOTES: tuple[str, ...] = ("runtime_compilation", "supports_graph_capture")

#: ``DescriptorLoader.hpp``'s ``numericalNoteFromString`` vocabulary for UED
#: ``numerical_notes``: the ten cuDNN numerical-note names, lowercase, in
#: ``NumericalNote.h`` enum order. ``hkp_pack.descriptors._NUMERICAL_NOTES`` is the
#: packer's copy; a test pins the two.
NUMERICAL_NOTES: tuple[str, ...] = (
    "tensor_core",
    "down_convert_inputs",
    "reduced_precision_reduction",
    "fft",
    "nondeterministic",
    "winograd",
    "winograd_tile_4x4",
    "winograd_tile_6x6",
    "winograd_tile_13x13",
    "strict_nan_prop",
)

#: ``OperationFamily.hpp``'s ``OPERATION_FAMILIES`` opcodes, the vocabulary of UED
#: ``operations`` (RFC 0028 § 2.3), in ``NodeAttributes`` enumerator order.
#: ``hkp_pack.descriptors._OPERATIONS`` is the packer's copy; tests pin both to the header.
OPERATIONS: tuple[str, ...] = (
    "batchnorm_inference",
    "pointwise",
    "batchnorm_bwd",
    "batchnorm",
    "convolution",
    "convolution_bwd_data",
    "convolution_bwd_filter",
    "batchnorm_inference_variance_ext",
    "matmul",
    "rmsnorm",
    "layernorm",
    "sdpa",
    "block_scale_dequantize",
    "block_scale_quantize",
    "sdpa_bwd",
    "custom_op",
    "rmsnorm_bwd",
    "reduction",
    "resample",
    "layernorm_bwd",
    "resample_bwd",
    "moe_grouped_matmul",
    "moe_grouped_matmul_bwd",
    "gdn",
    "kda",
)

#: ``Descriptors.hpp`` ``OperationsMatch``, the values of UED ``operations_match``:
#: ``any`` (the loader's default) considers the engine when one graph node's family is
#: in ``operations``, ``only`` when the graph holds a node and every node's is.
OPERATIONS_MATCH: tuple[str, ...] = ("any", "only")

#: RFC 0021 §4: a slot name is a lowercase identifier, unique within the engine.
#: ``global`` is reserved, since RFC 0004 owns ``global.`` knobs.
SLOT_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
RESERVED_SLOT_NAME = "global"

#: RFC 0021 §6: the shared-workspace size is a bound token under the ``ws``
#: root, which a slotted engine's native graph match publishes.
SHARED_WORKSPACE_TOKEN_PREFIX = "ws."

ENGINE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+$")

#: A dotted native-symbol namespace as an engine registers it
#: (``hipkernel.gfx950_attention_unified_2d``): the engine namespace, a ``.``,
#: and the snake_case slug. ``engine.native_symbols_from`` must take this shape.
NATIVE_SYMBOL_NAMESPACE_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+\.[A-Za-z0-9_]+$")

#: ``native.cpp.j2`` builds ``<NAME>_FIELD`` from each kmd field name and
#: ``<NAME>_MATCHER_SYMBOL``/``<name>OperationMatches`` from each pack
#: discriminator, so a name outside this shape emits invalid C++.
CXX_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

#: A name that becomes one path component (directory name or file stem), not a
#: C++ identifier: hyphens are allowed and folded away by `_to_pascal_case`,
#: while ``.`` and path separators are rejected. Leading digits are settled
#: against the derived Pascal name.
PATH_STEM_PATTERN = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")

#: ``DescriptorLoader.hpp``'s ``isPlausibleArchBaseId``: ``gfx`` + lowercase
#: alnum/``-``/``_``, no feature suffix. A well-formed but unrecognized id
#: (``gfx94``) passes this shape check and only trips pre-mint check #5.
ARCH_BASE_ID_PATTERN = re.compile(r"^gfx[a-z0-9_-]+$")

#: Arch bucket for a kernel that names no architecture and sits in a pack that names
#: none: it ships on every arch its pack target carries. One spelling, so the budget
#: and reduction accounting cannot split across two.
EVERY_ARCH = "every arch"

#: Known real base target ids, for pre-mint check #5's warning. Unrecognized
#: is a warning, never an error, so a missing entry cannot block a new arch.
KNOWN_ARCH_BASE_IDS: frozenset[str] = frozenset(
    {
        "gfx900",
        "gfx906",
        "gfx908",
        "gfx90a",
        "gfx940",
        "gfx941",
        "gfx942",
        "gfx950",
        "gfx1030",
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1103",
        "gfx1150",
        "gfx1151",
        "gfx1152",
        "gfx1153",
        "gfx1200",
        "gfx1201",
        "gfx1250",
        "gfx1250-strict",
    }
)

#: Architecture the emitted matcher-test device fixture uses when the config
#: names none. Concrete rather than empty: the fixture constructs a device by
#: value and a device with no arch matches nothing.
DEFAULT_FIXTURE_ARCH = "gfx942"

#: Base-id prefixes whose targets run a 32-lane wavefront; everything else is
#: 64. Mirrored by hand from rocKE's arch SSOT,
#: ``dnn-providers/hip-kernel-provider/rocke/platform/python/rocke/core/arch/data/
#: arch_specs.json``; check there when a new target lands. Importing
#: ``rocke.core.arch`` would require the kernel toolchain.
WAVE32_ARCH_PREFIXES: tuple[str, ...] = ("gfx10", "gfx11", "gfx12")

WAVE32_SIZE = 32
WAVE64_SIZE = 64


def wave_size_for_arch(arch: str) -> int:
    """The wavefront width of ``arch``'s family. ``warpSize`` participates in
    ``DeviceKey``'s equality and hash
    (``plugin_sdk/include/hipdnn_plugin_sdk/ingestor/DeviceKey.hpp``), so arch
    and wave must be derived together."""
    return WAVE32_SIZE if arch.startswith(WAVE32_ARCH_PREFIXES) else WAVE64_SIZE


def _to_pascal_case(snake: str) -> str:
    """Convert ``snake_case`` or ``kebab-case`` to ``PascalCase``."""
    parts = re.split(r"[_\-]", snake)
    return "".join(p[:1].upper() + p[1:] for p in parts if p)


@dataclass
class KmdField:
    """One ``fields[]`` entry of the engine's KMD (``*.kmd.json``)."""

    name: str
    type: str
    #: ``None`` means the field is mandatory on every kernel; that is the KMD's
    #: own semantics.
    default_value: object = None
    #: Generator-only (never emitted): the builder's spec dataclass defaults this
    #: field to ``default_value`` too, so a kernel may state it in neither its
    #: metadata nor its ``kernel_source.spec``. This is how a field added to an
    #: existing engine leaves the shipped descriptors' bytes unchanged. The
    #: packer still proves the two defaults agree: it compares the completed
    #: metadata with the hydrated spec's attribute for every bound field.
    builder_default: bool = False

    @property
    def is_mandatory(self) -> bool:
        return self.default_value is None

    @property
    def is_int_typed(self) -> bool:
        """Whether this field can back a usable UED knob: ``getCustomKnobs``
        filters to ``int64_t`` alternatives, so a non-``int`` knob loads and
        produces no ``KnobT``."""
        return self.type == "int"


@dataclass
class KernelSource:
    """A kernel's ``kernel_source`` object, in either authored dialect.

    The fields are disjoint per ``kind`` and ``as_document`` writes only the
    ones that ``kind`` owns.
    """

    kind: str
    #: ``direct_load`` / ``embedded_source``.
    source_file: str = ""
    entry_point: str = ""
    #: ``packaged`` / both kinds. For ``hip``, a path relative to the
    #: descriptor naming it; for ``rocke``, a dotted Python module path
    #: resolved through the importable ``kernels`` package.
    source: str = ""
    #: ``packaged`` / ``hip``: the ``__global__`` entry point.
    entry: str = ""
    #: ``packaged`` / ``hip``: ``{"defines": {...}}``, the compile-time knobs.
    build: dict = field(default_factory=dict)
    #: ``packaged`` / ``rocke``: the builder function, which must take exactly
    #: ``(spec, *, arch)``; ``hkp_pack``'s ``_require_spec_arch_signature``
    #: refuses anything else.
    builder: str = ""
    #: ``packaged`` / ``rocke``: the builder's spec dataclass as a dict.
    #: ``hkp_pack`` hydrates it with ``Spec(**fields)``, so every non-defaulted
    #: field must be present.
    spec: dict = field(default_factory=dict)
    #: ``packaged`` / ``rocke``: the processor ``hkp_pack`` compiles for, one
    #: of `ROCKE_TARGETS`. ``native`` is the shard arch; ``generic`` is the shard
    #: arch's LLVM generic processor (``gfx11-generic`` ...), so one object
    #: serves the family. Empty omits the key, which ``hkp_pack`` reads as
    #: ``native``.
    target: str = ""
    #: ``packaged`` / ``hsaco``: a prebuilt code object's path relative to the
    #: descriptor naming it, and its kernel symbol.
    file: str = ""
    symbol: str = ""
    #: ``packaged`` / ``rocke``, authored-only: the name of one of the builder
    #: module's kernels. Empty takes the builder's primary kernel. Only a launch
    #: entry carries it; a single-launch ``kernel_source`` never does.
    role: str = ""
    #: ``packaged`` / ``rocke``, ``hip`` or ``hsaco``: the launches of a
    #: multi-stage kernel, each a FULL source of this source's kind (this source
    #: with the launch's overrides merged on), keyed by launch name. Non-empty
    #: makes this source a template: the UKD carries ``sources`` in place of
    #: ``kernel_source`` and this source's own fields are never emitted. A launch
    #: carries no launches of its own.
    launches: dict = field(default_factory=dict)

    def descriptor_fields(self) -> dict:
        """The UKD key this source is written under: ``kernel_source``, or the
        ``sources`` map of a multi-launch kernel. Every writer and every
        identity comparison goes through here, so none reads one spelling and
        ignores the other."""
        if self.launches:
            return {
                "sources": {
                    name: launch.as_document() for name, launch in self.launches.items()
                }
            }
        return {"kernel_source": self.as_document()}

    @property
    def ukd_version(self) -> str:
        """``sources`` needs UKD 1.1; every other UKD stays at 1.0."""
        return UKD_VERSION_SOURCES if self.launches else UKD_VERSION_BASE

    def authored_document(self) -> dict:
        """The ``kernel_source`` mapping a config would state to get this source
        back: this source's own object plus, for a multi-launch source, each
        launch as the override it needs, i.e. only the keys that differ from this
        source. A role-only launch is written as ``{role: ...}``, so it keeps
        inheriting each variant's spec; writing its spec in full would make it a
        static override that differs per kernel and cannot be factorised."""
        document = self._own_document()
        if self.launches:
            document["launches"] = {
                name: self._launch_override(name, launch)
                for name, launch in self.launches.items()
            }
        return document

    def _launch_override(self, name: str, launch: "KernelSource") -> dict:
        base = self._own_document()
        own = launch.as_document()
        dropped = sorted(set(base) - set(own))
        if dropped:
            raise ValueError(
                f"launch {name!r} drops {dropped} from its base kernel_source; an "
                f"override can only set a key, not remove one"
            )
        # An override never states `kind`: a launch has its base source's kind.
        return {k: v for k, v in own.items() if k != "kind" and base.get(k) != v}

    def as_document(self) -> dict:
        """The single ``kernel_source`` JSON object for this source. A
        multi-launch source has none: it is written as a ``sources`` map, so
        this refuses rather than emit the template's own fields as if they were
        a kernel (use `descriptor_fields`)."""
        if self.launches:
            raise ValueError(
                f"a kernel_source with launches {sorted(self.launches)} has no "
                f"single kernel_source object; it is written as a 'sources' map "
                f"(KernelSource.descriptor_fields)"
            )
        return self._own_document()

    def _own_document(self) -> dict:
        """This source's own fields for its kind, and nothing more. The runtime
        loader hard-fails an unknown key and ``hkp_pack`` validates a closed
        field set per kind.
        """
        if self.kind == KERNEL_SOURCE_KIND_EMBEDDED:
            return {
                "kind": self.kind,
                "source_file": self.source_file,
                "entry_point": self.entry_point,
            }
        if self.kind == KERNEL_SOURCE_KIND_HIP:
            return {
                "kind": self.kind,
                "source": self.source,
                "entry": self.entry,
                "build": self.build,
            }
        if self.kind == KERNEL_SOURCE_KIND_ROCKE:
            document = {
                "kind": self.kind,
                "source": self.source,
                "builder": self.builder,
            }
            if self.target:
                document["target"] = self.target
            document["spec"] = self.spec
            if self.role:
                document["role"] = self.role
            return document
        if self.kind == KERNEL_SOURCE_KIND_HSACO:
            return {"kind": self.kind, "file": self.file, "symbol": self.symbol}
        raise ValueError(
            f"kernel_source kind '{self.kind}' has no emitter; the config "
            f"loader should have rejected it before generation"
        )


@dataclass
class KernelSpec:
    """One kernel within a pack, inline in the emitted KDP.

    ``metadata`` maps KMD field name to authored value, type-checked against
    the engine's ``kmd_fields`` by pre-mint check #3.
    """

    name: str
    kernel_source: KernelSource
    metadata: dict = field(default_factory=dict)
    priority: int = 0
    #: Empty inherits the pack's arch, per the KDP/UKD convention.
    arch: list[str] = field(default_factory=list)
    #: The cell's declared default variant; never emitted into a descriptor.
    default: bool = False
    #: Informational ``provenance`` keys (string values) emitted verbatim on the
    #: kernel descriptor, e.g. ``rocke_spec_id``. Nothing selects on them.
    provenance: dict = field(default_factory=dict)


@dataclass
class PackSpec:
    """One ``packs[]`` entry: one ``*.kdp.json``, plus one operation-scoped UMD
    when the engine has more than one pack."""

    name: str
    kernels: list[KernelSpec] = field(default_factory=list)
    #: Empty means arch-independent; the KDP's own ``arch`` is the outermost
    #: scope a kernel's arch narrows.
    arch: list[str] = field(default_factory=list)
    #: Native symbol suffix for this pack's operation-matcher, e.g. "add" ->
    #: "hipkernel.<engine>.add_match". Emitted only when the engine has >1 pack
    #: (for a slotted engine: when the pack's slot has >1 pack).
    discriminator: str = ""
    #: The dispatch handler this pack's kernels launch through. Empty is the
    #: engine's own, ``hipkernel.<engine>.dispatch``; a name, e.g. "split_c",
    #: is ``hipkernel.<engine>.split_c_dispatch``, with its own UDD. A handler
    #: declares one set of launch names, so packs whose kernels carry another
    #: launch set (a multi-launch kernel beside single-launch ones) name one.
    dispatch: str = ""
    #: RFC 0021 §4: the slot this pack's kernels serve. Required of every pack
    #: of a slotted engine and forbidden otherwise.
    slot: str = ""

    @property
    def pascal_name(self) -> str:
        return _to_pascal_case(self.name)


@dataclass
class GraphMatchSpec:
    """The engine-level ``graph_match`` shape.

    Documentation only: neither field changes what is emitted. The pack-level
    ``discriminator`` drives operation-scoped UMD emission.
    """

    shape: str = "shared_shape"
    discriminator: str = "none"


@dataclass
class EngineSpec:
    """The engine-level YAML block (``engine:`` in the config).

    Also the shape the ``sources/`` adapters produce, so hand-built and
    inferred configs resolve to the same dataclass.
    """

    name: str
    sdk_version: str = "1.0.0"
    behavior_notes: list[str] = field(default_factory=list)
    #: ``None`` is an absent key: the engine states nothing. ``[]`` is a claim ("no
    #: note applies") and is emitted, so every reader tests ``is not None``.
    numerical_notes: list[str] | None = None
    knobs: list[str] = field(default_factory=list)
    #: "native" emits a UHD scoring on a symbol; "none" omits the UHD, which is
    #: legal for an engine with no ranking model. A slotted engine's rankers
    #: are per slot (`SlotSpec.ranker`), so its engine-level value is "none".
    heuristic: str = "native"
    #: Another engine whose native symbols this engine's descriptors name, e.g. a
    #: test-only engine serving a subset of a shipped engine's catalog through the
    #: shipped engine's registered code. Empty names this engine's own symbols.
    native_symbols_from: str = ""
    #: Optional IngestorPacks.hpp engine-name constant used by the generated
    #: census test; the descriptor still carries ``name`` above.
    census_name_symbol: str | None = None
    #: The dotted native-symbol namespace of another engine whose registered code
    #: this engine's descriptors name (``hipkernel.gfx950_attention_unified_2d``),
    #: e.g. a test-only engine serving a subset of a shipped engine's catalog
    #: through the shipped engine's code. Stated verbatim, never derived: this
    #: config cannot see the other engine's ``slug_override``. Empty names this
    #: engine's own symbols (`own_native_symbol_namespace`).
    native_symbols_from: str = ""
    #: RFC 0021 §6: the bound token holding the shared workspace region's size;
    #: only a slotted engine has one. Empty omits ``shared_workspace``.
    shared_workspace: str = ""
    #: Optional descriptor directory / file stem / native-symbol namespace. The derived
    #: slug splits before every capital, so a local name ending in a digit-capital pair
    #: (``Unified2D``) would come out as ``unified2_d``.
    slug_override: str | None = None
    #: Per-arch heuristic bindings `uhd_gen promote` writes into the UED: role ->
    #: arch (or `default`) -> UHD ids, in config order: a list per key for every role, as
    #: promote writes it. Empty emits nothing.
    heuristics: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    #: ``engine.trained_catalog_sha256``: arch -> `tools/catalog_fingerprint.py`'s hash of the
    #: catalog the ``heuristics.sort_kernel_catalog`` models bound under that arch were
    #: trained on. The loader ties a model to the UED/KMD/UMD ids only, so a catalog edit
    #: that keeps them would leave a stale model ranking silently; the regeneration gates
    #: (tests/test_trained_rankers.py) fail instead.
    trained_catalog_sha256: dict[str, str] = field(default_factory=dict)
    #: RFC 0028 § 2: the operation families (opcodes of ``OPERATIONS``) the engine
    #: serves. ``None`` is an absent key: the UED carries no ``operations`` and the
    #: engine is considered for every graph. A list is emitted and moves the UED to 1.2.
    operations: list[str] | None = None
    #: UED ``operations_match`` (``OPERATIONS_MATCH``); valid only with ``operations``.
    #: ``None`` is an absent key, which the loader reads as ``any``; a value is emitted.
    operations_match: str | None = None
    #: ``engine.trained_codegen``: arch -> ``{llvm_flavor, sha256}``, `tools/codegen_fingerprint.py`'s
    #: hash of the LLVM IR the catalog's kernels lowered to when those models were trained.
    #: The catalog fingerprint hashes descriptor fields only, so a builder or lowering edit
    #: under unchanged specs would leave a stale model ranking silently; the regeneration
    #: gates (tests/test_trained_rankers.py) fail instead.
    trained_codegen: dict[str, dict[str, str]] = field(default_factory=dict)

    @property
    def namespace(self) -> str:
        return self.name.split(":", 1)[0]

    @property
    def local_name(self) -> str:
        return self.name.split(":", 1)[1]

    @property
    def slug(self) -> str:
        """The bundle's directory name: ``slug_override`` if set, else snake_case of
        the local name."""
        if self.slug_override is not None:
            return self.slug_override
        s = re.sub(r"(?<!^)(?=[A-Z])", "_", self.local_name)
        return s.lower()

    @property
    def own_native_symbol_namespace(self) -> str:
        """The dotted namespace this engine registers its own native symbols under:
        ``hipkernel:ConvFwd`` becomes ``hipkernel.conv_fwd``. A ``slug_override``
        names it, with any ``-`` folded to ``_``; else the local name's snake_case."""
        if self.slug_override is None:
            return f"{self.namespace}.{self.slug}"
        return f"{self.namespace}.{self.slug_override.replace('-', '_')}"

    @property
    def pascal_name(self) -> str:
        return _to_pascal_case(self.local_name)

    @property
    def camel_name(self) -> str:
        """The local name in lowerCamelCase (``ConvFwd`` -> ``convFwd``), the
        prefix for this engine's free-function native symbols
        (``convFwdGraphMatches``, ``convFwdDispatchHandler``)."""
        pascal = self.pascal_name
        return pascal[:1].lower() + pascal[1:]

    @property
    def has_heuristic(self) -> bool:
        return self.heuristic != "none"


@dataclass
class SlotSpec:
    """One ``slots[]`` entry (RFC 0021): everything an engine uses to select a
    kernel, for one position in its launch order.
    """

    name: str
    kmd_fields: list[KmdField] = field(default_factory=list)
    knobs: list[str] = field(default_factory=list)
    #: Emits a metric-less UHD scoring on `IngestorConfig.slot_score_symbol`;
    #: a slot with no ranker orders its catalog by priority, then id.
    ranker: bool = False
    #: The slot's own ``specialization`` block: it partitions this slot's
    #: ``kmd_fields``.
    specialization: dict = field(default_factory=dict)
    #: Trained rankers `uhd_gen promote` bound for this slot, role -> arch -> UHD
    #: ids (only ``sort_kernel_catalog``); they follow the native ``default``.
    heuristics: dict = field(default_factory=dict)
    #: arch -> `tools/catalog_fingerprint.py` hash of this slot's catalog the models
    #: bound under ``heuristics.sort_kernel_catalog.<arch>`` were trained on.
    trained_catalog_sha256: dict = field(default_factory=dict)


@dataclass
class IngestorConfig:
    """Complete configuration for one engine's descriptor bundle.

    Human-overridable values are declared fields; anything derivable from them
    is a ``@property``.
    """

    engine: EngineSpec
    kmd_fields: list[KmdField] = field(default_factory=list)
    packs: list[PackSpec] = field(default_factory=list)
    graph_match: GraphMatchSpec = field(default_factory=GraphMatchSpec)
    dialect: str = DIALECT_DIRECT_LOAD
    kernel_source_kind: str = KERNEL_SOURCE_KIND_EMBEDDED
    workspace_policy: str = "none"
    #: Where the bundle is authored, in the tree its dialect writes into.
    #: ``packaged``: subpath under the packager's single source root, e.g.
    #: ``rocKE/gfx950_attention_dense``, preserved verbatim into the staged and
    #: installed trees; defaults to ``<kind>/<slug>``.
    #: ``direct_load``: required, one of `AUTHORED_TEST_SETS`, since the set is
    #: the consuming binary's choice; or `DIRECT_LOAD_SHIPPED_PREFIX` followed by a
    #: subpath, for a bundle the plugin ships (``descriptors/HipMlops/layernorm``).
    authored_subpath: str = ""
    specialization: dict = field(default_factory=dict)
    #: The ``reduction`` block, for selection tooling; never emitted.
    reduction: dict = field(default_factory=dict)
    #: RFC 0021: the engine's slots in launch order. Empty for an unslotted
    #: engine, whose ``kmd_fields``, ``engine.knobs`` and ``specialization``
    #: sit on the config; a slotted engine keeps them on its slots instead.
    slots: list[SlotSpec] = field(default_factory=list)

    @property
    def is_packaged(self) -> bool:
        return self.dialect == DIALECT_PACKAGED

    @property
    def is_shipped_direct_load(self) -> bool:
        """A ``direct_load`` bundle authored under the production ``descriptors/``
        root rather than one of the ``test_descriptors/`` sets."""
        return not self.is_packaged and self.authored_subpath.startswith(
            DIRECT_LOAD_SHIPPED_PREFIX
        )

    @property
    def launch_names(self) -> tuple[str, ...]:
        """The launch names the engine's dispatch handler declares, sorted; empty
        for a single-launch engine. The loader requires every kernel to name the
        same set (``_check_launch_names_agree``), so this is each kernel's set."""
        return tuple(
            sorted(
                {
                    name
                    for pack in self.packs
                    for kernel in pack.kernels
                    for name in kernel.kernel_source.launches
                }
            )
        )

    @property
    def is_multi_pack(self) -> bool:
        return len(self.packs) > 1

    @property
    def has_operation_matchers(self) -> bool:
        """Each pack narrows the engine's graph_match with its own operation-scoped
        matcher, named by its ``discriminator``. A multi-pack engine whose packs
        declare none is one catalog sharded across KDP files: every pack is
        admitted by the engine's graph_match alone, like a single pack."""
        return self.is_multi_pack and any(p.discriminator for p in self.packs)

    @property
    def is_slotted(self) -> bool:
        return bool(self.slots)

    def slot_of(self, pack: PackSpec) -> Optional[SlotSpec]:
        """The slot `pack` serves; None for an unslotted engine's pack."""
        return next((s for s in self.slots if s.name == pack.slot), None)

    def slot_view(self, slot: SlotSpec) -> "IngestorConfig":
        """This config as the unslotted engine one slot would be: that slot's
        KMD fields, knobs, specialization and packs. Lets every per-KMD check
        and builder run on a slot unchanged."""
        return dataclasses.replace(
            self,
            engine=dataclasses.replace(self.engine, knobs=list(slot.knobs)),
            kmd_fields=slot.kmd_fields,
            packs=[p for p in self.packs if p.slot == slot.name],
            specialization=slot.specialization,
            slots=[],
        )

    def has_operation_umd(self, pack: PackSpec) -> bool:
        """Whether `pack` narrows by an operation-scoped UMD: for an unslotted
        engine, only when its packs actually declare discriminators
        (``has_operation_matchers`` -- a sharded catalog with none gets no
        UMD); for a slotted engine, when the pack's slot has more than one
        pack (slots serve one graph, so a lone pack of a slot needs no
        narrowing, and a multi-pack slot always declares discriminators)."""
        if not self.is_slotted:
            return self.has_operation_matchers
        return sum(1 for p in self.packs if p.slot == pack.slot) > 1

    @property
    def descriptor_dir(self) -> str:
        """Where this bundle's descriptor files go, relative to the output dir:
        ``direct_load`` under the authored set in ``test_descriptors/`` (or, when
        shipped, its ``descriptors/`` subpath verbatim), ``packaged`` mirroring the
        packager's source root."""
        if self.is_shipped_direct_load:
            return posixpath.normpath(PureWindowsPath(self.authored_subpath).as_posix())
        if not self.is_packaged:
            return f"test_descriptors/{self.authored_subpath}/{self.engine.slug}"
        subpath = (
            self.authored_subpath or f"{self.kernel_source_kind}/{self.engine.slug}"
        )
        return f"descriptors/{subpath}"

    def kdp_stem(self, pack: PackSpec) -> str:
        """The KDP file's stem (no ``.kdp.json``): the engine slug for a
        single-pack engine (``conv_fwd.kdp.json``), slug plus pack name for a
        multi-pack engine (``pointwise_add.kdp.json``); a slotted engine always names the pack.
        """
        return (
            self.engine.slug
            if not (self.is_multi_pack or self.is_slotted)
            else f"{self.engine.slug}_{pack.name}"
        )

    @property
    def device_fixture_arch(self) -> str:
        """Architecture named by the emitted matcher-test device fixture: the
        first pack's first arch, or `DEFAULT_FIXTURE_ARCH` when the config
        restricts none; a generic stands for its first member."""
        first_pack_arch = self.packs[0].arch if self.packs else []
        if not first_pack_arch:
            return DEFAULT_FIXTURE_ARCH
        first = first_pack_arch[0]
        table = gtmod.default_table()
        return table.members(first)[0] if table.has(first) else first

    @property
    def device_fixture_wave_size(self) -> int:
        """That fixture's ``warpSize``, derived from `device_fixture_arch` so a
        wave32 target never gets a hard-coded wave64 device."""
        return wave_size_for_arch(self.device_fixture_arch)

    @property
    def kmd_field_by_name(self) -> dict:
        return {f.name: f for f in self.kmd_fields}

    @property
    def int_typed_kmd_fields(self) -> list:
        return [f for f in self.kmd_fields if f.is_int_typed]

    @property
    def native_symbol_namespace(self) -> str:
        """Dotted namespace the descriptors' native symbols live under: the one
        ``native_symbols_from`` states verbatim, else this engine's own
        (`EngineSpec.own_native_symbol_namespace`). Only an engine's own namespace
        is derived."""
        return (
            self.engine.native_symbols_from or self.engine.own_native_symbol_namespace
        )

    @property
    def graph_match_symbol(self) -> str:
        return f"{self.native_symbol_namespace}.graph_match"

    @property
    def score_symbol(self) -> str:
        return f"{self.native_symbol_namespace}.score"

    def slot_score_symbol(self, slot: SlotSpec) -> str:
        """The native ranker symbol of one slot: ``<namespace>.<slot>_score``."""
        return f"{self.native_symbol_namespace}.{slot.name}_score"

    @property
    def dispatch_symbol(self) -> str:
        return f"{self.native_symbol_namespace}.dispatch"

    def pack_dispatch_symbol(self, pack: PackSpec) -> str:
        """The dispatch symbol of ``pack``: the engine's own, or the one its
        ``dispatch`` names."""
        if not pack.dispatch:
            return self.dispatch_symbol
        return f"{self.native_symbol_namespace}.{pack.dispatch}_dispatch"

    @property
    def pack_dispatches(self) -> list[str]:
        """The ``dispatch`` names the packs use, the engine's own ("") first,
        each once, in pack order: one UDD each."""
        names = [""]
        for pack in self.packs:
            if pack.dispatch not in names:
                names.append(pack.dispatch)
        return names

    def slot_dispatch_symbol(self, slot: SlotSpec) -> str:
        """The dispatch symbol of one slot: ``<namespace>.<slot>_dispatch``."""
        return f"{self.native_symbol_namespace}.{slot.name}_dispatch"

    @property
    def kernel_match_symbol(self) -> str:
        """Kernel-scoped dtype matcher, shared across every pack."""
        return f"{self.native_symbol_namespace}.kernel_match"

    def operation_match_symbol(self, pack: PackSpec) -> str:
        """Per-pack operation-scoped matcher symbol, meaningful only when
        ``has_operation_matchers``; any other engine emits none."""
        return f"{self.native_symbol_namespace}.{pack.discriminator}_match"

    @property
    def native_class_name(self) -> str:
        """The pack file's class-name stem, e.g. ``ConvFwd`` for
        ``ConvFwdNative.cpp``."""
        return self.engine.pascal_name

    @property
    def register_symbols_fn(self) -> str:
        return f"register{self.engine.pascal_name}Symbols"

    @property
    def dispatch_handler_class(self) -> str:
        return f"{self.engine.pascal_name}DispatchHandler"
