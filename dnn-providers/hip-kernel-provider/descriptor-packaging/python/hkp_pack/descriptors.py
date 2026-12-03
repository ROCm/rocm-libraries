import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

from . import agreement
from . import generic_targets as gtmod
from . import sources as sourcesmod
from .errors import HkpPackError
from .graph_pattern import validate_graph_pattern
from .json_rules import (
    DuplicateKeyError,
    NonStandardLiteralError,
    UnrepresentableValueError,
    loads_strict,
)
from .rocke_compile import ROCKE_TARGETS

KDP_TYPE = "kdp"
UKD_TYPE = "ukd"
UED_TYPE = "ued"
_GENERIC_TYPES = {"kmd", "ued", "umd", "udd", "uhd"}
_ALL_TYPES = {KDP_TYPE, UKD_TYPE} | _GENERIC_TYPES

# The per-arch archive directory, relative to an arch shard root. Reserved: the
# packer writes the .kpack here and every packed UKD's `library` resolves into
# it, so an authored folder of this name would collide with shipped output.
# Defined here rather than in pipeline.py because the loader enforces it and
# pipeline.py imports from this module.
KPACK_DIR_NAME = "kpack"
# Every kernel_source kind a UKD may declare; _validate_ukd_fields rejects others.
UKD_KINDS = ("hip", "rocke", "hsaco", "kpack", "embedded_source")

_SCALAR_TYPES = (str, int, float, bool)

# A UED engine name is a scoped 'namespace:local' identifier (loader is
# authoritative, RFC 0020 §4.2): exactly one colon, neither first nor last, with
# the name-char class on both halves.
_UED_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+")
_UUID_RE = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
# A UHD model `hash`: the artifact's SHA-256 as UhdParser and the adapters spell it.
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def canonical_id(value):
    """The key a descriptor id or reference resolves by.

    The loader parses a UUID to its bytes, so a reference matches its target in
    any letter case. Any other value is compared as written.
    """
    if isinstance(value, str) and _UUID_RE.fullmatch(value):
        return value.lower()
    return value


# A UED's `graph_match` carries exactly one of these arms.
GRAPH_MATCH_ARMS = ("nodes", "native")


def type_from_filename(path):
    """Descriptor type token from a `<name>.<type>.json` filename.

    The type is the second-to-last dot-separated segment of the file name.
    Returns None if the name has too few segments to carry a type token.
    """
    parts = Path(path).name.split(".")
    if len(parts) < 3:
        return None
    return parts[-2]


@dataclass(frozen=True)
class Sidecar:
    """A non-descriptor file (e.g. a model) a descriptor names by relative path.

    `rel_dir` preserves the authored layout under the source root, so the authored
    relative path still resolves in the packed tree.
    """

    source: Path
    rel_dir: Path
    name: str


@dataclass
class Descriptor:
    """A parsed descriptor loaded from a flat-folder JSON file.

    Holds a generic descriptor, a KDP, or a standalone UKD. A UKD may be
    authored either inline in a KDP's kernelDescriptors vector or as its own
    `<name>.ukd.json` file that a KDP references by Id. A descriptor's type is
    derived from its filename (`<name>.<type>.json`), never from a field in the
    document.
    """

    path: Path
    doc: dict
    rel_dir: Path = Path(".")
    sidecars: list = field(default_factory=list)
    #: The `<model>.dvc` pointer of a model file that is not pulled, when the UHD is
    #: to be left out of the build (set by _resolve_sidecar).
    unpulled_pointer: object = None

    @property
    def type(self):
        return type_from_filename(self.path)

    @property
    def id(self):
        return self.doc.get("id")


@dataclass
class FlatInput:
    descriptors: list = field(default_factory=list)
    generic_targets: object = None
    #: One `{"uhd_id", "uhd", "pointer"}` entry per UHD left out of the build for an
    #: un-pulled model (set by _drop_unpulled_models; paths are source-root relative).
    unpulled_models: list = field(default_factory=list)

    def by_type(self, dtype):
        return [d for d in self.descriptors if d.type == dtype]

    def kdps(self):
        return self.by_type(KDP_TYPE)

    def generics(self):
        return [d for d in self.descriptors if d.type in _GENERIC_TYPES]

    def generic_by_id(self):
        """Generics keyed by canonical_id; look a reference up by the same key."""
        return {canonical_id(d.id): d for d in self.generics()}

    def ukds(self):
        return self.by_type(UKD_TYPE)

    def ukd_by_id(self):
        """Standalone UKDs keyed by canonical_id; look a reference up by the same key."""
        return {canonical_id(d.id): d for d in self.ukds()}

    def sidecars_for(self, descriptors):
        """Every sidecar the given descriptors name, in descriptor order."""
        return [sidecar for desc in descriptors for sidecar in desc.sidecars]


def _read_json(path):
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HkpPackError(f"cannot read descriptor {path}: {exc}") from exc
    try:
        return loads_strict(text)
    except DuplicateKeyError as exc:
        raise HkpPackError(
            f"descriptor JSON in {path.name} has duplicate key '{exc.key}'"
        ) from exc
    except NonStandardLiteralError as exc:
        raise HkpPackError(
            f"descriptor JSON in {path.name} has non-standard literal '{exc.literal}'"
        ) from exc
    except UnrepresentableValueError as exc:
        raise HkpPackError(f"descriptor JSON in {path.name}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise HkpPackError(f"malformed descriptor JSON in {path.name}: {exc}") from exc


def _require(doc, keys, where):
    for key in keys:
        if key not in doc:
            raise HkpPackError(f"{where} missing required field '{key}'")


def _validate_version(value, where):
    """A file-backed descriptor's version is '<major>.<minor>' with numeric halves.

    Mirrors the loader's parseDescriptorVersion (loader is authoritative),
    including its nine-digit cap on each half; the tool fails fast on a
    malformed value rather than shipping an ungatable file.
    """
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,9}\.[0-9]{1,9}", value):
        raise HkpPackError(
            f"{where} has invalid version '{value}' "
            "(expected '<major>.<minor>' with numeric halves of at most 9 digits)"
        )


def arch_matches(kdp_doc, arch):
    """A KDP matches an arch iff its arch list is empty (wildcard) or lists it."""
    archs = kdp_doc.get("arch")
    if not archs:
        return True
    return arch in archs


def kdp_arch_matches(kdp_doc, arch, generic_targets):
    """Whether a KDP is emitted into the pass for @arch (a generic pass: literal membership only)."""
    if generic_targets.has(arch):
        return arch in (kdp_doc.get("arch") or [])
    return arch_matches(kdp_doc, arch)


def _selected_entries(doc, arch, ukd_by_id, generic_targets):
    """Yield the entries of doc that ship for arch.

    Yields `(entry_id, ukd_doc, sdesc)`: for a standalone-UKD id ref, the id
    string, that UKD's doc, and its Descriptor; for an inline UKD, `None`, the
    entry dict itself, and `None`. The Descriptor rather than its rel_dir,
    because the walk needs its `path.name` for the error context and for the
    shipped filename as well as its `rel_dir` for the variant key.

    All three arch filters live here and nowhere else, so the prewarm and the
    serial walk cannot select different variant sets. `ukd_by_id` arrives as a
    parameter rather than being reached for through `flat`, which leaves the
    generator no way to enumerate a standalone UKD no KDP references: an orphan
    is legal input the walk never compiles.
    """
    if not kdp_arch_matches(doc, arch, generic_targets):
        return
    for entry in doc["kernelDescriptors"]:
        if isinstance(entry, str):
            sdesc = ukd_by_id[canonical_id(entry)]
            if arch_matches(sdesc.doc, arch):
                yield entry, sdesc.doc, sdesc
        elif arch_matches(entry, arch):
            yield None, entry, None


def _arch_subset_ok(ukd_arch, kdp_arch, generic_targets):
    """A UKD's arch is admissible under a referencing KDP's arch.

    An empty list on either side is a wildcard: a wildcard KDP admits any UKD,
    and a wildcard UKD is admissible under any KDP here (a standalone wildcard UKD
    under a KDP that has an `arch` is rejected separately). Two explicit lists require
    the UKD's expanded device set to lie within the KDP's (a generic stands for
    its members).
    """
    if not ukd_arch or not kdp_arch:
        return True
    return gtmod.covers(kdp_arch, ukd_arch, generic_targets)


def kdp_survives(kdp_doc, flat, arch):
    """Whether a KDP ships in a given arch's shard.

    A KDP ships iff it matches the arch and at least one of its UKD entries
    (an inline dict or a standalone resolved by id) also applies to that arch.
    A KDP whose UKDs all filter out for this arch is dropped from the shard.
    Requires a validated `flat`: every by-id entry resolves.
    """
    return any(
        True
        for _ in _selected_entries(
            kdp_doc, arch, flat.ukd_by_id(), flat.generic_targets
        )
    )


def validate_hip_build(build, where):
    """A hip UKD's build block is functional; reject anything unusable.

    Rejects when build is absent/not an object or defines is present but is not
    a flat map of macro-name -> scalar. flags, when present, must be a string
    list. The failure substring is stable ('invalid build').
    """
    if not isinstance(build, dict):
        raise HkpPackError(f"{where} has invalid build (not an object)")
    defines = build.get("defines")
    if defines is not None:
        if not isinstance(defines, dict):
            raise HkpPackError(f"{where} has invalid build (defines not a map)")
        for name, val in defines.items():
            if not isinstance(name, str) or not isinstance(val, _SCALAR_TYPES):
                raise HkpPackError(
                    f"{where} has invalid build (defines must map strings to scalars)"
                )
    flags = build.get("flags")
    if flags is not None:
        if not isinstance(flags, list) or not all(isinstance(f, str) for f in flags):
            raise HkpPackError(f"{where} has invalid build (flags not a string list)")
        for f in flags:
            if f.startswith("-fuse-cuid"):
                raise HkpPackError(
                    f"{where} has invalid build (-fuse-cuid is reserved; the tool "
                    "pins -fuse-cuid=none for reproducible code objects)"
                )


def validate_rocke_spec(spec, where):
    """A rocke UKD's spec block is a JSON object; nothing more is required here.

    Field-level correctness (the builder's spec dataclass) is a compile-time
    concern validated by build_spec in the producer, not at load time. The
    failure substring is stable ('invalid spec').
    """
    if not isinstance(spec, dict):
        raise HkpPackError(f"{where} has invalid spec (not an object)")


def validate_rocke_target(ks, where):
    """An optional rocke `kernel_source.target` names a known compile target.

    Checked at load time, not first at compile: an unknown value must not pack
    as native under a spelling that claims otherwise. Whether the shard arch has
    a generic processor is per shard and is checked by the producer.
    """
    if "target" in ks and ks["target"] not in ROCKE_TARGETS:
        raise HkpPackError(
            f"{where} kernel_source has invalid target {ks['target']!r} "
            f"(expected one of {list(ROCKE_TARGETS)})"
        )


def _reject_nonbare_arch(archs, where):
    """Reject any arch entry that is not a bare gfx base target id.

    Mirrors the loader's isPlausibleArchBaseId (loader is authoritative): 'gfx'
    followed by one or more of [a-z0-9_-]. LLVM generic targets
    ('gfx9-4-generic') are well-formed here but must also be in the generic target
    table (see `_reject_unknown_generics`); a feature suffix ('gfx942:xnack-') is
    not, since ':' is outside the set.

    Fatal rather than advisory: a suffixed arch matches no shard, so the KDP
    prunes from every arch and the pack exits 0 having installed nothing --
    indistinguishable from a legitimate arch skip.
    """
    for arch in archs or []:
        body = arch[3:]
        if (
            not arch.startswith("gfx")
            or not body
            or not all(c.islower() or c.isdigit() or c in "-_" for c in body)
        ):
            hint = (
                "it carries a feature suffix; name the base target (e.g. 'gfx942')"
                if ":" in arch
                else "expected a bare gfx target id (e.g. 'gfx942')"
            )
            raise HkpPackError(f"{where}: arch '{arch}' is not usable -- {hint}")


def _validate_provenance(provenance, where, *, produced=False):
    """Shape of one `provenance` block, wherever it is declared.

    A KDP and the kernels under it declare the same `specialization_contract`
    object, so one rule covers both and an unusable declaration fails at the
    document that wrote it.

    `effective_spec` is the producing compiler's statement about what it observed,
    so an authored input claiming one is refused. `produced` is true only for a
    shipped `kpack` kernel, never for a KDP, which has no payload bytes to bind.
    """
    if not isinstance(provenance, dict):
        raise HkpPackError(f"{where}: provenance must be an object")
    if not produced and "effective_spec" in provenance:
        raise HkpPackError(
            f"{where}: provenance.effective_spec is reserved for the producing "
            "compiler and cannot be authored"
        )
    if "specialization_contract" in provenance:
        contract = provenance["specialization_contract"]
        if (
            not isinstance(contract, dict)
            or set(contract) != {"schema_version", "consumers"}
            or contract["schema_version"] != 1
            or not isinstance(contract["consumers"], list)
            or not contract["consumers"]
        ):
            raise HkpPackError(
                f"{where}: specialization_contract must be "
                "{'schema_version': 1, 'consumers': [...]} with at least one consumer"
            )


def _validate_embedded_source_file(source_file, where):
    """Reject an embedded_source `source_file` that cannot act as an identity.

    The value names the source file and is not normalised anywhere. A '..'
    segment lets one file be named by two different spellings, so one file
    takes two identities. An absolute path names a location on one machine,
    and the emitted key must be the same on every machine.
    """
    if not isinstance(source_file, str) or not source_file:
        raise HkpPackError(
            f"{where} kernel_source 'source_file' must be a non-empty string"
        )
    posix = source_file.replace("\\", "/")
    if ".." in posix.split("/"):
        raise HkpPackError(
            f"{where} kernel_source source_file '{source_file}' must not "
            "contain a '..' segment"
        )
    if posix.startswith("/") or PureWindowsPath(source_file).is_absolute():
        raise HkpPackError(
            f"{where} kernel_source source_file '{source_file}' must be "
            "relative to its descriptor, not absolute"
        )


def _validate_hip_source(ks, where):
    """A hip kernel_source's `source`, `entry` and `build`; shared by a UKD's
    `kernel_source` and each authored `sources` entry."""
    _require(ks, ["source", "entry"], where)
    if "build" not in ks:
        raise HkpPackError(f"{where} has invalid build (absent)")
    validate_hip_build(ks["build"], where)


def _validate_hsaco_source(ks, where):
    """A hsaco kernel_source's `file` and `symbol`; shared by a UKD's
    `kernel_source` and each authored `sources` entry."""
    _require(ks, ["file", "symbol"], where)
    for field_name in ("file", "symbol"):
        value = ks[field_name]
        if not isinstance(value, str) or not value:
            raise HkpPackError(
                f"{where} hsaco '{field_name}' must be a non-empty string"
            )
    if not ks["symbol"].isascii():
        raise HkpPackError(f"{where} hsaco 'symbol' must be ASCII")


def _validate_launch_limits(ks, where, version):
    """A packed kernel_source's optional launch limits: both or neither, each an
    integer (not a bool) in its `sources.LAUNCH_LIMITS` range, under a UKD
    `version` that reads them. A source without them was packed before they were
    recorded."""
    present = [key for key in sourcesmod.LAUNCH_LIMITS if key in ks]
    if not present:
        return
    missing = [key for key in sourcesmod.LAUNCH_LIMITS if key not in ks]
    if missing:
        raise HkpPackError(
            f"{where} kpack carries '{present[0]}' without '{missing[0]}'; the "
            "launch limits are recorded together"
        )
    for key in present:
        if not sourcesmod.valid_launch_limit(key, ks[key]):
            raise HkpPackError(
                f"{where} kpack '{key}' must be {sourcesmod.launch_limit_range(key)}, "
                f"got {ks[key]!r}"
            )
    if not isinstance(version, str) or not sourcesmod.reads(
        version, sourcesmod.LAUNCH_LIMITS_VERSION
    ):
        raise HkpPackError(
            f"{where} carries launch limits under version '{version}' "
            f"(needs {sourcesmod.LAUNCH_LIMITS_VERSION} or later)"
        )


def _validate_kpack_source(ks, where, version):
    """A packed kernel_source's required keys, its optional launch limits (see
    `_validate_launch_limits`) and its optional `identity`, 64 lowercase hex like
    the loader requires, under a UKD `version` that reads it; shared by a UKD's
    `kernel_source` and each packed `sources` entry."""
    _require(ks, ["library", "toc_key", "symbol", "sha256", "signature"], where)
    _validate_launch_limits(ks, where, version)
    if "identity" not in ks:
        return
    if not (isinstance(ks["identity"], str) and _SHA256_RE.fullmatch(ks["identity"])):
        raise HkpPackError(
            f"{where} kpack 'identity' must be 64 lowercase hexadecimal digits, "
            f"got {ks['identity']!r}"
        )
    if not isinstance(version, str) or not sourcesmod.reads(
        version, sourcesmod.IDENTITY_VERSION
    ):
        raise HkpPackError(
            f"{where} carries 'identity' under version '{version}' "
            f"(needs {sourcesmod.IDENTITY_VERSION} or later)"
        )


def _require_hsaco_arch(ukd, where):
    """An hsaco UKD's non-empty `arch`, for one launch or a `sources` map. Its code
    objects are built for specific archs, so a wildcard would ship their bytes into
    every shard."""
    if not ukd.get("arch"):
        raise HkpPackError(
            f"{where} hsaco requires a non-empty 'arch' naming the arch(es) "
            "its code objects run on"
        )


def _validate_sources(ukd, where):
    """A UKD's `sources` map: two or more launches, all rocke, all hip or all
    hsaco (authored) or all kpack (packed). Returns the kind they share. Launches
    may name one kernel.

    A single entry says what `kernel_source` says, so it is refused: two spellings
    of one fact is how descriptors drift. embedded_source entries are refused.
    """
    sources = ukd["sources"]
    if not isinstance(sources, dict) or len(sources) < 2:
        raise HkpPackError(
            f"{where} sources must be an object with at least two launches "
            "(one launch is a kernel_source)"
        )
    kinds = set()
    for name, ks in sources.items():
        if not sourcesmod.LAUNCH_NAME.match(name):
            raise HkpPackError(
                f"{where} sources has invalid launch name {name!r} "
                "(expected a lowercase identifier)"
            )
        if not isinstance(ks, dict) or "kind" not in ks:
            raise HkpPackError(f"{where} sources '{name}' missing 'kind'")
        kind = ks["kind"]
        if kind in sourcesmod.UNSUPPORTED_AUTHORED_KINDS or kind not in (
            "rocke",
            "hip",
            "hsaco",
            "kpack",
        ):
            raise sourcesmod.refuse_authored_kind(where, name, kind)
        kinds.add(kind)
        if kind == "rocke":
            _require(ks, ["source", "builder", "spec"], f"{where} sources '{name}'")
            validate_rocke_spec(ks["spec"], where)
            validate_rocke_target(ks, where)
            if "role" in ks and (
                not isinstance(ks["role"], str)
                or not sourcesmod.LAUNCH_NAME.match(ks["role"])
            ):
                raise HkpPackError(
                    f"{where} sources '{name}' has invalid role {ks['role']!r} "
                    "(expected a lowercase identifier)"
                )
        elif kind == "hip" or kind == "hsaco":
            if "role" in ks:
                raise HkpPackError(
                    f"{where} sources '{name}' carries 'role', which only a rocke "
                    "entry may have"
                )
            if kind == "hip":
                _validate_hip_source(ks, f"{where} sources '{name}'")
            else:
                _validate_hsaco_source(ks, f"{where} sources '{name}'")
        else:
            _validate_kpack_source(ks, f"{where} sources '{name}'", ukd.get("version"))
            if "role" in ks:
                raise HkpPackError(
                    f"{where} sources '{name}' carries 'role', which is authored-only"
                )
    if len(kinds) != 1:
        raise HkpPackError(f"{where} sources mix kernel kinds {sorted(kinds)}")
    kind = kinds.pop()
    if kind == "kpack":
        version = ukd.get("version")
        if not isinstance(version, str) or not sourcesmod.reads(
            version, sourcesmod.SOURCES_VERSION
        ):
            raise HkpPackError(
                f"{where} carries sources under version '{version}' "
                f"(needs {sourcesmod.SOURCES_VERSION} or later)"
            )
    return kind


def _validate_ukd_fields(ukd, where, log=print):
    """Validate the shape shared by inline and standalone UKDs.

    Both authoring forms carry the same fields; only the surrounding context
    (an entry in a KDP's kernelDescriptors vs. its own file) differs, which the
    caller conveys via `where`.
    """
    if not isinstance(ukd, dict):
        raise HkpPackError(f"{where} is not a JSON object")
    _require(ukd, ["id", "name"], where)
    if "kernel_source" in ukd and "sources" in ukd:
        raise HkpPackError(
            f"{where} carries both 'kernel_source' and 'sources'; a UKD carries "
            "exactly one"
        )
    if "kernel_source" not in ukd and "sources" not in ukd:
        raise HkpPackError(
            f"{where} missing required field 'kernel_source' (a multi-launch UKD "
            "carries 'sources' instead)"
        )
    _require(ukd, ["metadata", "priority"], where)
    if "arch" in ukd:
        arch = ukd["arch"]
        if not isinstance(arch, list) or not all(
            isinstance(a, str) and a for a in arch
        ):
            raise HkpPackError(
                f"{where} 'arch' must be a list of strings (empty = wildcard)"
            )
        _reject_nonbare_arch(arch, where)
    if "sources" in ukd:
        kind = _validate_sources(ukd, where)
        _validate_provenance(ukd.get("provenance", {}), where, produced=kind == "kpack")
        if kind == "hsaco":
            _require_hsaco_arch(ukd, where)
        return
    ks = ukd["kernel_source"]
    if not isinstance(ks, dict) or "kind" not in ks:
        raise HkpPackError(f"{where} kernel_source missing 'kind'")
    kind = ks["kind"]
    if kind not in UKD_KINDS:
        raise HkpPackError(
            f"{where} kernel_source has unsupported kind '{kind}' "
            f"(expected one of {', '.join(repr(k) for k in UKD_KINDS)})"
        )
    _validate_provenance(ukd.get("provenance", {}), where, produced=kind == "kpack")
    if kind == "hip":
        _validate_hip_source(ks, where)
    elif kind == "rocke":
        _require(ks, ["source", "builder", "spec"], where)
        validate_rocke_spec(ks["spec"], where)
        validate_rocke_target(ks, where)
    elif kind == "hsaco":
        _validate_hsaco_source(ks, where)
        _require_hsaco_arch(ukd, where)
    elif kind == "kpack":
        _validate_kpack_source(ks, where, ukd.get("version"))
    else:
        _require(ks, ["source_file", "entry_point"], where)
        _validate_embedded_source_file(ks["source_file"], where)


def _validate_inline_ukd(ukd, kdp_path, log=print):
    if not isinstance(ukd, dict):
        raise HkpPackError(f"inline UKD in {kdp_path.name} is not a JSON object")
    where = f"UKD '{ukd.get('id', '?')}' in {kdp_path.name}"
    # An inline UKD carries its own version, independent of the enclosing KDP's.
    _require(ukd, ["version"], where)
    _validate_version(ukd.get("version"), where)
    _validate_ukd_fields(ukd, where, log)


def _validate_standalone_ukd(desc, log=print):
    """A standalone `<name>.ukd.json` carries the same fields as an inline UKD.

    Kind-specific checks are delegated to _validate_ukd_fields, so a standalone
    UKD may be of any kind that function accepts. Its optional `arch` narrows
    the shards it ships in (empty/omitted = wildcard, applying to every
    referencing arch) and must be a subset of each referencing KDP's arch,
    checked in _validate_references.
    """
    doc = desc.doc
    where = f"standalone UKD {desc.path.name}"
    _validate_ukd_fields(doc, where, log)


# RFC 0021 §4: a slot name is a lowercase identifier; `global` belongs to RFC 0004.
_SLOT_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")
_RESERVED_SLOT_NAME = "global"
# UED members that move into each slot (RFC 0021 §4): none may stay beside `slots`.
_SLOT_ENGINE_MEMBERS = (
    "metadata",
    "sort_kernel_catalog",
    "knobs",
    "predict_applicable_kernels",
)
_SLOT_KEYS = ("name", "metadata", "sort_kernel_catalog", "knobs")


def _require_slot_version(doc, member, where):
    """RFC 0021 §9: slot members exist from format 1.1.

    Mirrors the loader's requireSlotVersion and versionIsSupported: major 1 and
    minor exactly 1 is the span a slotted file may declare; the version's shape
    was already checked by _validate_version.
    """
    major, minor = (int(half) for half in doc["version"].split("."))
    if major == 1 and minor < 1:
        raise HkpPackError(
            f"{where} declares version {doc['version']} but uses slot member "
            f"'{member}'; slot members require version 1.1"
        )
    if major != 1 or minor > 1:
        # The loader's versionIsSupported skips a descriptor above 1.1, so a slotted
        # file declaring more would pack and then silently drop at load.
        raise HkpPackError(
            f"{where} declares version {doc['version']} but uses slot member "
            f"'{member}'; this packer supports slot members only at version 1.1"
        )


def _validate_slot_name(name, where):
    if not isinstance(name, str) or not _SLOT_NAME_RE.fullmatch(name):
        raise HkpPackError(
            f"slot name {name!r} in {where} must match ^[a-z][a-z0-9_]*$"
        )
    if name == _RESERVED_SLOT_NAME:
        raise HkpPackError(
            f"slot name '{name}' in {where} is reserved for engine-wide knobs"
        )


def _validate_kdp(desc, log=print):
    doc = desc.doc
    path = desc.path
    where = f"KDP {path.name}"
    _require(
        doc,
        ["name", "arch", "matchers", "engine", "dispatch", "kernelDescriptors"],
        where,
    )
    arch = doc["arch"]
    if not isinstance(arch, list) or not all(isinstance(a, str) and a for a in arch):
        raise HkpPackError(
            f"{where} 'arch' must be a list of strings (empty = wildcard)"
        )
    _reject_nonbare_arch(arch, where)
    _validate_provenance(doc.get("provenance", {}), where)
    if "slot" in doc:
        _require_slot_version(doc, "slot", where)
        _string(doc["slot"], f"{where}.slot")
        _validate_slot_name(doc["slot"], where)
    kds = doc["kernelDescriptors"]
    if not isinstance(kds, list) or not kds:
        raise HkpPackError(f"{where} 'kernelDescriptors' must be a non-empty list")
    # Entries are heterogeneous: an inline UKD object, or a bare id string naming
    # a standalone `<name>.ukd.json` file (resolved in _validate_references).
    for ukd in kds:
        if isinstance(ukd, str):
            continue
        _validate_inline_ukd(ukd, path, log)


def _validate_ued(desc, op_schema_registry=None):
    """Mirrors parseEngineDescriptor; knobs are checked against the KMD in
    _validate_references, once every file is loaded.

    A `nodes` pattern is resolved against the op-schema registry. See
    graph_pattern.resolve_op_schema_registry for the default path. Only the
    runtime checks that a native symbol is registered.
    """
    doc = desc.doc
    where = f"UED {desc.path.name}"
    if "heuristic" in doc:
        raise HkpPackError(
            f"{where}: a top-level 'heuristic' field is not supported; use role/arch maps"
        )
    # The loader's requireKnownKeys also admits an unprefixed `provenance`.
    _known_keys(doc, (*UED_KEYS, "provenance"), where)
    _validate_uuid(doc["id"], f"{where}.id")
    name = doc.get("name")
    if not isinstance(name, str) or not _UED_NAME_RE.fullmatch(name):
        raise HkpPackError(
            f"{where} name '{name}' must be scoped 'namespace:local' "
            "matching ^[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+$"
        )
    slotted = "slots" in doc
    if slotted:
        _require_slot_version(doc, "slots", where)
        for member in _SLOT_ENGINE_MEMBERS:
            if member in doc:
                raise HkpPackError(
                    f"key '{member}' in {where} must not appear beside 'slots'; "
                    "declare it per slot"
                )
        _validate_slots(doc["slots"], where)
    else:
        _require(doc, ["metadata"], where)
        _validate_uuid(doc["metadata"], f"{where}.metadata")
    for key in ("knobs", "behavior_notes", "numerical_notes"):
        _validate_unique_strings(doc.get(key, []), key, where)
    for note in doc.get("behavior_notes", []):
        if note not in _BEHAVIOR_NOTES:
            raise HkpPackError(
                f"{where}.behavior_notes has unknown note '{note}' "
                f"(expected one of {', '.join(_BEHAVIOR_NOTES)})"
            )
    for note in doc.get("numerical_notes", []):
        if note not in _NUMERICAL_NOTES:
            raise HkpPackError(
                f"{where}.numerical_notes has unknown note '{note}' "
                f"(expected one of {', '.join(_NUMERICAL_NOTES)})"
            )
    if "sdk_version" in doc:
        version = doc["sdk_version"]
        if not isinstance(version, str) or not _sdk_version_fits(version):
            raise HkpPackError(
                f"{where}.sdk_version {version!r} is not a MAJOR.MINOR.PATCH version"
            )
    if "graph_match" in doc:
        graph_match = doc["graph_match"]
        graph_where = f"{where} graph_match"
        if not isinstance(graph_match, dict):
            raise HkpPackError(f"{graph_where} must be a JSON object")
        _known_keys(graph_match, (*GRAPH_MATCH_ARMS, "provenance"), graph_where)
        if "nodes" in graph_match and "native" in graph_match:
            raise HkpPackError(
                f"{graph_where} carries both 'nodes' and 'native'; name exactly one"
            )
        if "nodes" not in graph_match and "native" not in graph_match:
            raise HkpPackError(
                f"{graph_where} carries neither 'nodes' nor 'native'; name exactly one"
            )
        if "native" in graph_match:
            _string(graph_match["native"], f"{graph_where}.native")
        else:
            validate_graph_pattern(graph_match["nodes"], where, op_schema_registry)
    # RFC 0021 §6: the bound token holding the shared region's size. Only a native
    # graph match can publish it; the token's value is the runtime's to check.
    if "shared_workspace" in doc:
        _require_slot_version(doc, "shared_workspace", where)
        if not slotted:
            raise HkpPackError(f"key 'shared_workspace' in {where} requires 'slots'")
        _string(doc["shared_workspace"], f"{where}.shared_workspace")
        if "native" not in doc.get("graph_match", {}):
            raise HkpPackError(
                f"key 'shared_workspace' in {where} requires a native graph_match"
            )
    for role in _UHD_ROLES:
        if role in doc:
            _validate_role_map(doc[role], role, where)


def _validate_unique_strings(values, key, where):
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise HkpPackError(f"{where}.{key} must be an array of strings")
    seen = set()
    for value in values:
        if value in seen:
            raise HkpPackError(f"{where}.{key} lists '{value}' twice")
        seen.add(value)


def _validate_role_map(entries, role, where):
    """An arch-to-UUID map; every role may list one UHD per metric (RFC 0019 §3.1)."""
    if not isinstance(entries, dict) or not entries:
        raise HkpPackError(f"{where}.{role} must be a nonempty arch-to-UUID map")
    for arch, value in entries.items():
        if arch != "default":
            _reject_nonbare_arch([arch], where)
        entry_where = f"{where}.{role}.{arch}"
        if isinstance(value, str):
            _validate_uuid(value, entry_where)
            continue
        if not isinstance(value, list) or not value:
            raise HkpPackError(
                f"{entry_where} must be a UUID or a nonempty list of UUIDs"
            )
        seen = set()
        for identity in value:
            _validate_uuid(identity, entry_where)
            if canonical_id(identity) in seen:
                raise HkpPackError(f"{entry_where} lists {identity} twice")
            seen.add(canonical_id(identity))


def _validate_slots(slots, where):
    """RFC 0021 §4: a nonempty ordered list of uniquely named slots, each with a
    KMD and optionally a ranker and knobs. Mirrors the loader's slot parse."""
    if not isinstance(slots, list) or not slots:
        raise HkpPackError(f"key 'slots' in {where} must be a non-empty array of slots")
    seen = set()
    for index, slot in enumerate(slots):
        _known_keys(slot, _SLOT_KEYS, f"slots[{index}] in {where}")
        _string(slot.get("name"), f"slots[{index}].name in {where}")
        name = slot["name"]
        _validate_slot_name(name, where)
        if name in seen:
            raise HkpPackError(
                f"slot name '{name}' is declared more than once in {where}"
            )
        seen.add(name)
        slot_where = f"{where} slot '{name}'"
        _require(slot, ["metadata"], slot_where)
        _validate_uuid(slot["metadata"], f"{slot_where}.metadata")
        # A slot ranker is a single UHD per arch: its metric-less rule is checked
        # in _validate_role_metrics, once the UHDs are loaded.
        if "sort_kernel_catalog" in slot:
            _validate_role_map(
                slot["sort_kernel_catalog"], "sort_kernel_catalog", slot_where
            )
        _validate_unique_strings(slot.get("knobs", []), "knobs", slot_where)


# hipdnn_data_sdk::utilities::Version reads `sdk_version` as MAJOR.MINOR.PATCH:
# three unsigned decimal integers separated by '.', with no sign or whitespace,
# optionally followed by '.' and an alphanumeric tweak that it ignores.
_SDK_VERSION_RE = re.compile(
    r"([0-9]+)\.([0-9]+)\.([0-9]+)(?:\.[A-Za-z0-9]+)?", re.ASCII
)


def _sdk_version_fits(text):
    """Whether Version(text) parses: the shape above, each part within int. A part
    may carry any number of leading zeros, as std::from_chars reads it; the length
    bound comes before int(), which refuses strings longer than 4300 digits."""
    parsed = _SDK_VERSION_RE.fullmatch(text)
    if parsed is None:
        return False
    for part in parsed.groups():
        digits = part.lstrip("0") or "0"
        if len(digits) > 10 or int(digits) >= 2**31:
            return False
    return True


def _role_references(doc, role):
    """Every UHD id a UED role names, flattening the list form of a scoring role."""
    for value in doc.get(role, {}).values():
        if isinstance(value, list):
            yield from value
        else:
            yield value


# The loader's enum vocabularies, mirrored so a bad spelling is a pack-time
# error rather than a runtime file-drop. Loader is authoritative:
# DescriptorLoader.hpp matchScopeFromString / uhdAdapterFromString /
# metadataTypeFromString / behaviorNoteFromString. `onnx` is absent because
# uhdAdapterFromString refuses it: no adapter implements it.
_MATCH_SCOPES = ("graph", "kernel")
_UHD_ADAPTERS = (
    "static_order",
    "native",
    "tree_data",
    "table",
    "linear_data",
    "mlp_data",
    "custom_library",
)
_BEHAVIOR_NOTES = ("runtime_compilation", "supports_graph_capture")
# DescriptorLoader.hpp numericalNoteFromString: the ten cuDNN numerical-note names, in
# NumericalNote.h enum order.
_NUMERICAL_NOTES = (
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
# ScoreTransform.hpp SUPPORTED_TRANSFORMS, less the empty name `text()` refuses.
_SCORE_TRANSFORMS = ("identity", "log1p", "log", "exp", "sqrt")
_UHD_ROLES = ("sort_kernel_catalog", "predict_engine", "predict_applicable_kernels")
# Every top-level UED key the runtime loader accepts, and the ones every UED
# requires (an unslotted one also requires `metadata`). The JSON Schema in
# projects/hipdnn/plugin_sdk/schemas declares the same sets.
UED_KEYS = (
    "version",
    "revision",
    "id",
    "name",
    "sdk_version",
    *_UHD_ROLES,
    "slots",
    "shared_workspace",
    "metadata",
    "knobs",
    "behavior_notes",
    "numerical_notes",
    "graph_match",
)
UED_REQUIRED_KEYS = ("version", "id", "name")
# RFC 0019 §4.4 ranking-metric registry (RankingMetrics.hpp): metric -> required
# UHD `objective`.
_RANKING_METRIC_OBJECTIVES = {"tflops": "max", "time": "min"}
_METADATA_TYPES = ("bool", "int", "float", "string", "int_list")


def _require_enum(doc, key, allowed, where):
    value = doc.get(key)
    if value not in allowed:
        raise HkpPackError(
            f"{where} has invalid {key} '{value}' "
            f"(expected one of {', '.join(allowed)})"
        )


def _validate_umd(desc):
    """UMD: scope is a closed enum and exactly one of match_symbol and criteria.

    Mirrors parseMatchDescriptor. A bad scope drops the matcher at load, which
    cascades: a KDP naming a matcher no descriptor defines loses its pack, and
    an engine with no loadable pack is dropped entirely.

    `criteria` is checked for shape only: an expression object or a `$`-reference.
    The loader compiles the expression and resolves its references against each
    engine the UMD is paired with.
    """
    where = f"UMD {desc.path.name}"
    _require(desc.doc, ["name", "scope"], where)
    _require_enum(desc.doc, "scope", _MATCH_SCOPES, where)
    native = "match_symbol" in desc.doc
    if native == ("criteria" in desc.doc):
        raise HkpPackError(
            f"{where} must declare exactly one of 'match_symbol' and 'criteria'"
        )
    if native:
        return
    criteria = desc.doc["criteria"]
    if isinstance(criteria, dict):
        return
    # `$$...` escapes a literal string starting with `$`; it is not a reference.
    if (
        isinstance(criteria, str)
        and len(criteria) > 1
        and criteria[0] == "$"
        and criteria[1] != "$"
    ):
        return
    raise HkpPackError(
        f"{where} criteria {criteria!r} is a literal, which states no check; "
        "use an expression object or a '$' reference"
    )


# The reserved dispatch symbol a declarative UDD resolves to; its versioned
# aliases extend it with '.'. Loader is authoritative: CompiledLaunch.hpp
# DECLARATIVE_LAUNCH_SYMBOL.
DECLARATIVE_LAUNCH_SYMBOL = "hipdnn.declarative_launch"
# The keys of the declarative arm. Any one of them selects it; `launches` and
# `intermediates` select it only to be refused as not supported yet.
_UDD_DECLARATIVE_KEYS = (
    "grid",
    "block",
    "shared_mem_bytes",
    "workspace_bytes",
    "args_signature",
)
_UDD_UNSUPPORTED_KEYS = ("launches", "intermediates")
_LAUNCH_ARG_KINDS = ("pointer", "workspace", "scalar")
_LAUNCH_SCALAR_TYPES = ("i32", "u32", "i64", "f32")
# The keys each supported argument source takes besides `from`.
_LAUNCH_SOURCE_KEYS = {
    "tensor": ("ref",),
    "dim": ("ref", "axis"),
    "stride": ("ref", "axis"),
}
_LAUNCH_SCALAR_SOURCES = ("dim", "stride", "expr")
_UNSUPPORTED_LAUNCH_SOURCES = ("scalar", "attribute")
_LAUNCH_REF_RE = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*")
# Largest magnitude a double holds exactly as an integer; formulas are evaluated
# in double.
_EXACT_INTEGER_LIMIT = 2**53
_UINT32_MAX = 2**32 - 1
_FLT_MAX = 3.4028234663852886e38
# Literal range per formula rule: (low, high) for whole numbers, None for f32.
_LAUNCH_LITERAL_RANGES = {
    "grid_block": (1, _UINT32_MAX),
    "shared_mem_bytes": (0, _UINT32_MAX),
    "workspace_bytes": (0, _EXACT_INTEGER_LIMIT),
    "i32": (-(2**31), 2**31 - 1),
    "u32": (0, _UINT32_MAX),
    "i64": (-_EXACT_INTEGER_LIMIT, _EXACT_INTEGER_LIMIT),
    "f32": None,
}


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_launch_formula(value, rule, where):
    """One launch formula: an expression object, a `$`-reference, or a number.

    Mirrors compileLaunch: any other literal is refused, and a number literal is
    checked against its rule here, since evaluation could only refuse it later.
    """
    if isinstance(value, dict):
        return
    if (
        isinstance(value, str)
        and len(value) > 1
        and value[0] == "$"
        and value[1] != "$"
    ):
        return
    if not _is_number(value):
        raise HkpPackError(
            f"{where} {value!r} is not a formula; "
            "use an expression object, a '$' reference or a number"
        )
    bounds = _LAUNCH_LITERAL_RANGES[rule]
    if bounds is None:
        if not abs(value) <= _FLT_MAX:
            raise HkpPackError(f"{where} {value!r} is not a finite f32 value")
        return
    low, high = bounds
    whole = isinstance(value, int) or value.is_integer()
    if not whole or abs(value) > _EXACT_INTEGER_LIMIT or not low <= value <= high:
        raise HkpPackError(
            f"{where} {value!r} must be a whole number in [{low}, {high}]"
        )


def _udd_known_keys(value, allowed, where):
    """_known_keys for a UDD object. The loader's requireKnownKeys also admits an
    unprefixed `provenance`, at every level."""
    _known_keys(value, (*allowed, "provenance"), where)


def _validate_launch_dim3(doc, key, where):
    dim3 = doc[key]
    dim3_where = f"{where} {key}"
    _udd_known_keys(dim3, ("x", "y", "z"), dim3_where)
    _require(dim3, ("x", "y", "z"), dim3_where)
    for axis in ("x", "y", "z"):
        _validate_launch_formula(dim3[axis], "grid_block", f"{dim3_where}.{axis}")


def _validate_launch_source(arg, kind, where):
    """An argument's `source`, which must suit its kind. Mirrors compileLaunch."""
    if "source" not in arg:
        raise HkpPackError(f"{where} missing required field 'source'")
    source = arg["source"]
    source_where = f"{where} source"
    if not isinstance(source, dict):
        raise HkpPackError(f"{source_where} must be an object")
    origin = source.get("from")
    if origin in _UNSUPPORTED_LAUNCH_SOURCES:
        raise HkpPackError(f"{source_where} 'from': '{origin}' is not supported yet")
    allowed = ("tensor",) if kind == "pointer" else _LAUNCH_SCALAR_SOURCES
    if origin not in allowed:
        raise HkpPackError(
            f"{source_where} has invalid from {origin!r} for a {kind} argument "
            f"(expected one of {', '.join(allowed)})"
        )
    keys = ("expr",) if origin == "expr" else _LAUNCH_SOURCE_KEYS[origin]
    _udd_known_keys(source, ("from", *keys), source_where)
    _require(source, keys, source_where)
    if origin == "expr":
        _validate_launch_formula(source["expr"], arg["type"], f"{source_where} expr")
        return
    ref = source["ref"]
    if not isinstance(ref, str) or not _LAUNCH_REF_RE.fullmatch(ref):
        raise HkpPackError(
            f"{source_where} ref {ref!r} must be a '$'-prefixed pattern variable"
        )
    if "axis" in keys:
        axis = source["axis"]
        if isinstance(axis, bool) or not isinstance(axis, int) or axis < 0:
            raise HkpPackError(
                f"{source_where} axis {axis!r} must be a non-negative integer"
            )


def _validate_launch_arguments(doc, where):
    arguments = doc["args_signature"]
    if not isinstance(arguments, list):
        raise HkpPackError(f"{where} 'args_signature' must be an array")
    names = set()
    for index, arg in enumerate(arguments):
        arg_where = f"{where} args_signature[{index}]"
        if not isinstance(arg, dict):
            raise HkpPackError(f"{arg_where} must be an object")
        if "offset" in arg:
            raise HkpPackError(f"{arg_where} key 'offset' is not supported yet")
        _udd_known_keys(arg, ("name", "kind", "type", "source"), arg_where)
        _require(arg, ("name", "kind"), arg_where)
        _string(arg["name"], f"{arg_where}.name")
        if arg["name"] in names:
            raise HkpPackError(f"{arg_where} repeats argument name '{arg['name']}'")
        names.add(arg["name"])
        arg_where = f"{where} argument '{arg['name']}'"
        _require_enum(arg, "kind", _LAUNCH_ARG_KINDS, arg_where)
        kind = arg["kind"]
        if kind == "scalar":
            _require(arg, ("type",), arg_where)
            _require_enum(arg, "type", _LAUNCH_SCALAR_TYPES, arg_where)
        elif "type" in arg:
            raise HkpPackError(f"{arg_where} is a {kind} argument and takes no 'type'")
        if kind == "workspace":
            if "source" in arg:
                raise HkpPackError(
                    f"{arg_where} is a workspace argument and takes no 'source'"
                )
            continue
        _validate_launch_source(arg, kind, arg_where)


def _validate_udd(desc):
    """UDD: exactly one of dispatch_symbol and the declarative launch keys.

    Mirrors parseDispatchDescriptor and compileLaunch: the static checks the
    loader makes when it reads the file. A formula's references are resolved
    later, against each engine the UDD is paired with, so only their shape is
    checked here.
    """
    doc = desc.doc
    where = f"UDD {desc.path.name}"
    for key in _UDD_UNSUPPORTED_KEYS:
        if key in doc:
            raise HkpPackError(f"{where} key '{key}' is not supported yet")
    _udd_known_keys(
        doc,
        ("version", "id", "name", "dispatch_symbol", *_UDD_DECLARATIVE_KEYS),
        where,
    )
    _require(doc, ["name"], where)
    native = "dispatch_symbol" in doc
    if native == any(key in doc for key in _UDD_DECLARATIVE_KEYS):
        raise HkpPackError(
            f"{where} must declare exactly one of 'dispatch_symbol' and the "
            "declarative launch keys"
        )
    if native:
        symbol = doc["dispatch_symbol"]
        _string(symbol, f"{where} dispatch_symbol")
        if symbol == DECLARATIVE_LAUNCH_SYMBOL or symbol.startswith(
            DECLARATIVE_LAUNCH_SYMBOL + "."
        ):
            raise HkpPackError(
                f"{where} names dispatch_symbol '{symbol}', which is reserved for "
                "declarative launches"
            )
        return
    _require(doc, ["grid", "block", "args_signature"], where)
    _validate_launch_dim3(doc, "grid", where)
    _validate_launch_dim3(doc, "block", where)
    for key in ("shared_mem_bytes", "workspace_bytes"):
        if key in doc:
            _validate_launch_formula(doc[key], key, f"{where} {key}")
    _validate_launch_arguments(doc, where)


def _validate_uuid(value, where):
    if not isinstance(value, str) or not _UUID_RE.fullmatch(value):
        raise HkpPackError(f"{where} requires a UUID, got {value!r}")


def _known_keys(value, allowed, where):
    """Reject keys outside @p allowed; `x-` and `_` keys are extension data the
    runtime ignores at every level (UhdParser keys(), DescriptorLoader
    requireKnownKeys)."""
    if not isinstance(value, dict):
        raise HkpPackError(f"{where} must be an object")
    unknown = sorted(
        key for key in value if key not in allowed and not key.startswith(("x-", "_"))
    )
    if unknown:
        raise HkpPackError(
            f"{where} has unknown fields {unknown}; "
            "extension keys must start with 'x-' or '_'"
        )


def _string(value, where):
    if not isinstance(value, str) or not value:
        raise HkpPackError(f"{where} must be a nonempty string")


#: UHD file-format versions, and each `trained_against` member a version gates, in the order
#: UhdParser.hpp checks them: the first version it may appear in and how a refusal names it
#: (uhd_gen's provenance.py keeps the same table).
_UHD_VERSIONS = ("1.0", "1.1", "1.2")
_UHD_MEMBER_RULES = {
    "slot": ("1.1", "uses slot provenance ('slot' or 'kmds')"),
    "kmds": ("1.1", "uses slot provenance ('slot' or 'kmds')"),
    "codegen_revision": ("1.2", "records codegen_revision"),
}


def _validate_trained_against(value, where, version):
    # RFC 0019 §4.1: names either the descriptor set (ued/kmd/umd, all or none) or,
    # for a model bound by provider-declared UUID, a selector_revision. Either may add
    # feature_semantics_revision (integer >= 1) and codegen_revision (nonempty string,
    # from UHD 1.2); neither stands in for the descriptor set or selector_revision.
    # RFC 0021 §9 adds the slot forms, valid from UHD 1.1: `slot` beside `kmd`, or
    # `kmds` in place of `kmd`. @p version is the UHD's own. Loader is authoritative:
    # UhdParser.hpp.
    for member, (first, refusal) in _UHD_MEMBER_RULES.items():
        if (
            isinstance(value, dict)
            and member in value
            and _UHD_VERSIONS.index(version) < _UHD_VERSIONS.index(first)
        ):
            raise HkpPackError(f"{where} {refusal}, which requires UHD version {first}")
    _known_keys(
        value,
        (
            "ued",
            "kmd",
            "kmds",
            "slot",
            "umd",
            "selector_revision",
            "feature_semantics_revision",
            "codegen_revision",
        ),
        where,
    )
    if "feature_semantics_revision" in value:
        semantics = value["feature_semantics_revision"]
        if (
            isinstance(semantics, bool)
            or not isinstance(semantics, int)
            or not 1 <= semantics < 2**63
        ):
            raise HkpPackError(
                f"{where}.feature_semantics_revision must be an integer >= 1"
            )
    if "codegen_revision" in value:
        _string(value["codegen_revision"], f"{where}.codegen_revision")
    names_descriptor_set = _names_descriptor_set(value)
    if "selector_revision" in value:
        revision = value["selector_revision"]
        if not isinstance(revision, str) or not revision:
            raise HkpPackError(f"{where}.selector_revision must be a nonempty string")
    elif not names_descriptor_set:
        raise HkpPackError(
            f"{where} must name a descriptor set (ued/kmd/umd) or a selector_revision"
        )
    if "slot" in value and "kmd" not in value:
        raise HkpPackError(f"{where}.slot requires kmd, and excludes kmds")
    if "kmd" in value and "kmds" in value:
        raise HkpPackError(f"{where} names both kmd and kmds")
    if not names_descriptor_set:
        return
    # All three or none: `kmds` stands in for `kmd`.
    kmd_key = "kmds" if "kmds" in value else "kmd"
    _require(value, ("ued", kmd_key, "umd"), where)
    if not isinstance(value["umd"], list):
        raise HkpPackError(f"{where}.umd must be an array")
    if kmd_key == "kmds":
        _validate_kmds(value["kmds"], where)
    if "slot" in value:
        _validate_slot_name(value["slot"], f"{where}.slot")
    for kind in ("ued", "kmd", "umd"):
        if kind == "kmd" and kmd_key == "kmds":
            continue
        dependencies = value[kind] if kind == "umd" else [value[kind]]
        seen = set()
        for dependency in dependencies:
            entry_where = f"{where}.{kind}"
            _known_keys(dependency, ("id", "revision"), entry_where)
            _require(dependency, ("id", "revision"), entry_where)
            _validate_uuid(dependency["id"], entry_where)
            _validate_version(dependency["revision"], f"{entry_where} revision")
            identity = dependency["id"].lower()
            if identity in seen:
                raise HkpPackError(f"{entry_where} repeats dependency {identity}")
            seen.add(identity)


def _validate_kmds(kmds, where):
    """`trained_against.kmds`: one `{slot, id, revision}` per slot, no repeats."""
    if not isinstance(kmds, list) or not kmds:
        raise HkpPackError(f"{where}.kmds must be a non-empty array")
    names = set()
    for entry in kmds:
        entry_where = f"{where}.kmds"
        _known_keys(entry, ("slot", "id", "revision"), entry_where)
        _require(entry, ("slot", "id", "revision"), entry_where)
        _string(entry["slot"], f"{entry_where}.slot")
        _validate_slot_name(entry["slot"], f"{where}.kmds")
        if entry["slot"] in names:
            raise HkpPackError(f"{where}.kmds names slot '{entry['slot']}' twice")
        names.add(entry["slot"])
        _validate_uuid(entry["id"], entry_where)
        _validate_version(entry["revision"], f"{entry_where} revision")


def _validate_uhd(desc, source_root, require_dvc=False):
    """Mirror the canonical Draft7 header, then resolve artifact sidecars safely.

    Packaging requires artifacts to exist, except a DVC-tracked model that was not
    pulled (see _resolve_sidecar); runtime may retain an unavailable model binding.
    """
    doc = desc.doc
    where = f"UHD {desc.path.name}"
    _known_keys(
        doc,
        (
            "version",
            "id",
            "name",
            "adapter",
            "features_signature",
            "features_hash",
            "categorical_encoding",
            "trained_against",
            "objective",
            "score",
            # Free-form authoring notes, never read; root only.
            "provenance",
            *_UHD_ADAPTERS,
        ),
        where,
    )
    _require(doc, ("version", "id", "name", "adapter"), where)
    if doc["version"] not in _UHD_VERSIONS:
        raise HkpPackError(
            f"{where}: unsupported file-format version {doc['version']!r}"
        )
    _validate_uuid(doc["id"], where)
    _string(doc["name"], f"{where}.name")
    _require_enum(doc, "adapter", _UHD_ADAPTERS, where)
    adapter = doc["adapter"]
    bodies = [key for key in _UHD_ADAPTERS if key in doc]
    if bodies != [adapter] or not isinstance(doc[adapter], dict):
        raise HkpPackError(
            f"{where} requires exactly one body matching adapter '{adapter}'"
        )
    if adapter != "static_order" or "objective" in doc:
        _require(doc, ("objective",), where)
        _require_enum(doc, "objective", ("max", "min"), where)
    if adapter in ("tree_data", "table", "linear_data", "mlp_data"):
        _require(doc, ("features_signature", "features_hash", "trained_against"), where)
    if "features_signature" in doc:
        signature = doc["features_signature"]
        if not isinstance(signature, list) or not signature:
            raise HkpPackError(f"{where}.features_signature must be a nonempty array")
        for entry in signature:
            if not (
                (isinstance(entry, str) and entry.startswith("$") and len(entry) > 1)
                or (isinstance(entry, dict) and len(entry) == 1)
            ):
                raise HkpPackError(
                    f"{where}.features_signature requires bare references or inline expressions"
                )
        _require(doc, ("features_hash", "trained_against"), where)
    if "features_hash" in doc:
        value = doc["features_hash"]
        if not isinstance(value, str) or not re.fullmatch(
            r"sha256:[0-9a-f]{16}", value
        ):
            raise HkpPackError(f"{where}.features_hash must be a sha256 digest")
    if "trained_against" in doc:
        _validate_trained_against(
            doc["trained_against"], f"{where}.trained_against", doc["version"]
        )
    if "categorical_encoding" in doc:
        encoding = doc["categorical_encoding"]
        if not isinstance(encoding, dict):
            raise HkpPackError(f"{where}.categorical_encoding must be an object")
        for name, codes in encoding.items():
            if not name.startswith("$"):
                raise HkpPackError(
                    f"{where}.categorical_encoding key '{name}' must be a '$' reference"
                )
            if (
                not isinstance(codes, dict)
                or not codes
                or any(
                    type(code) is not int or not -(2**31) <= code < 2**31
                    for code in codes.values()
                )
            ):
                raise HkpPackError(
                    f"{where}.categorical_encoding.{name} must map values to int32 codes"
                )
    if "score" in doc:
        score = doc["score"]
        _known_keys(score, ("metric", "calibrated", "transform"), f"{where}.score")
        if "transform" in score:
            _require_enum(score, "transform", _SCORE_TRANSFORMS, f"{where}.score")
        if "metric" in score and (
            not isinstance(score["metric"], str)
            or score["metric"] not in _RANKING_METRIC_OBJECTIVES
        ):
            raise HkpPackError(
                f"{where}.score.metric {score['metric']!r} is not a registered ranking "
                f"metric (expected one of {', '.join(_RANKING_METRIC_OBJECTIVES)})"
            )
        if "calibrated" in score and not isinstance(score["calibrated"], bool):
            raise HkpPackError(f"{where}.score.calibrated must be a boolean")
        # A calibrated score is comparable across engines only in a named quantity
        # (RFC 0019 §4.4).
        if score.get("calibrated") and "metric" not in score:
            raise HkpPackError(f"{where}: a calibrated score requires score.metric")
        # The metric fixes the ranking direction; `objective` must agree with it.
        if "metric" in score:
            expected = _RANKING_METRIC_OBJECTIVES[score["metric"]]
            if doc.get("objective") != expected:
                raise HkpPackError(
                    f"{where}: score.metric '{score['metric']}' requires objective "
                    f"'{expected}', got {doc.get('objective')!r}"
                )
    if adapter == "linear_data":
        # A log slowdown against the catalog's best (RFC 0019 §7.5): lower is better and in
        # no registered unit, as UhdParser requires.
        score = doc.get("score", {})
        if (
            doc["objective"] != "min"
            or "metric" in score
            or score.get("calibrated")
            or score.get("transform", "identity") != "identity"
        ):
            raise HkpPackError(
                f"{where}: linear_data requires objective 'min' and no score.metric, "
                "calibration or transform"
            )
    if adapter == "mlp_data":
        # The log of the metric the artifact names (RFC 0019 §7.6), as UhdParser requires;
        # the loader checks the artifact's metric against score.metric.
        score = doc.get("score", {})
        if "metric" not in score or score.get("transform") != "log":
            raise HkpPackError(
                f"{where}: mlp_data requires score.metric and score.transform 'log'"
            )
    body = doc[adapter]
    if adapter == "static_order":
        # static_order ranks by UKD priority, then descriptor id. Declared criteria are
        # refused, as UhdParser refuses them, rather than packed and ignored.
        if isinstance(body, dict) and "order" in body:
            raise HkpPackError(
                f"{where}.static_order.order is not supported: declared ordering criteria are "
                "not implemented; static_order ranks by priority, then descriptor id"
            )
        _known_keys(body, (), f"{where}.{adapter}")
        return
    if adapter == "native":
        _known_keys(body, ("symbol",), f"{where}.{adapter}")
        _string(body.get("symbol"), f"{where}.native.symbol")
        return
    key = "library" if adapter == "custom_library" else "artifact"
    allowed = (
        ("library", "symbol", "hash", "config")
        if adapter == "custom_library"
        else ("artifact", "hash")
    )
    _known_keys(body, allowed, f"{where}.{adapter}")
    _string(body.get(key), f"{where}.{adapter}.{key}")
    _validate_contained_path(body[key], f"{where}.{adapter}.{key}")
    # A library is loaded as code, so it must declare the digest it is verified
    # against; any other artifact without one is digested by the loader.
    if adapter == "custom_library" or "hash" in body:
        _require(body, ("hash",), f"{where}.{adapter}")
        if not isinstance(body["hash"], str) or not _SHA256_RE.fullmatch(body["hash"]):
            raise HkpPackError(
                f"{where}.{adapter}.hash must be the SHA-256 of the {key} as 64 "
                f"lowercase hexadecimal digits, got {body['hash']!r}"
            )
    if adapter == "custom_library":
        _string(body.get("symbol"), f"{where}.{adapter}.symbol")
        # The runtime supports no library configuration; only `{}` loads.
        if "config" in body and body["config"] != {}:
            raise HkpPackError(f"{where}.custom_library.config must be an empty object")
    sidecar = _resolve_sidecar(desc, source_root, body[key], require_dvc)
    if sidecar is not None:
        desc.sidecars.append(sidecar)


def _validate_contained_path(payload, where):
    """Mirror UhdParser's portable '/'-separated descriptor-relative asset names."""
    segments = payload.split("/")
    if (
        not payload
        or payload.startswith("/")
        or any(char in payload for char in ("\\", ":", "\0"))
        or ".." in segments
        or segments[-1] in ("", ".")
    ):
        raise HkpPackError(
            f"{where} {payload!r} must be a relative path inside the descriptor's directory"
        )


def _resolve_sidecar(desc, source_root, payload, require_dvc=False):
    """Resolve a descriptor-relative payload path to a carriable Sidecar.

    No root-relative fallback (matching compile_hip_variant): a typo must not bind
    to a same-named file elsewhere. The path is already known to stay inside the
    descriptor's directory (_validate_contained_path).

    The staged location is the authored path, lexically normalised as UhdParser
    normalises it before opening it. Symlinks are followed only to check
    containment and to read the bytes, so a link is staged under its own name.
    """
    where = f"UHD {desc.path.name}"
    dest = Path(os.path.normpath(Path(desc.rel_dir) / payload))
    try:
        root = Path(source_root).resolve()
        resolved = (root / dest).resolve()
        directory = (root / desc.rel_dir).resolve()
        # Symlinks must remain inside the descriptor's directory, not merely the source root.
        escapes = not resolved.is_relative_to(directory)
        found = resolved.is_file()
    except (OSError, ValueError) as exc:
        raise HkpPackError(
            f"{where} payload path {payload!r} is unusable: {exc}"
        ) from exc

    if escapes:
        raise HkpPackError(
            f"{where} payload escapes the descriptor's directory: {payload} "
            f"(from {Path(desc.rel_dir).as_posix()}, resolved to {resolved})"
        )
    # Same rule, and same case-insensitivity, as an authored descriptor folder.
    if dest.parts and dest.parts[0].lower() == KPACK_DIR_NAME:
        raise HkpPackError(
            f"{where} payload {payload} lands in the reserved '{KPACK_DIR_NAME}/' "
            "folder, where the per-arch archive is written"
        )
    if not found:
        # A model tracked by a DVC pointer that was never pulled is not a bug in
        # the descriptor. Strict builds (release) still refuse it.
        pointer = (Path(source_root) / dest).with_name(dest.name + ".dvc")
        if not require_dvc and pointer.is_file():
            desc.unpulled_pointer = pointer
            return None
        raise HkpPackError(
            f"{where} payload source not found: {payload} (looked for {resolved}, "
            f"resolved relative to descriptor folder {Path(desc.rel_dir).as_posix()})"
            + (
                f"; its DVC pointer {pointer} exists, so run: dvc pull -r ingestor "
                f"{pointer}"
                if pointer.is_file()
                else ""
            )
        )
    return Sidecar(source=resolved, rel_dir=dest.parent, name=dest.name)


def _validate_kmd(desc):
    """KMD: a list of fields, each with a name and a type from the enum.

    Mirrors parseMetadataSchema. The default_value/type agreement the loader
    also checks is not duplicated: it would have to match the loader's JSON-kind
    coercion rules exactly, and a near-miss would reject descriptors the runtime
    accepts.
    """
    where = f"KMD {desc.path.name}"
    _require(desc.doc, ["name", "fields"], where)
    fields = desc.doc["fields"]
    if not isinstance(fields, list):
        raise HkpPackError(f"{where} 'fields' must be a list")
    for entry in fields:
        if not isinstance(entry, dict):
            raise HkpPackError(f"{where} has a 'fields' entry that is not an object")
        entry_where = f"{where} field '{entry.get('name')}'"
        _require(entry, ["name", "type"], entry_where)
        _require_enum(entry, "type", _METADATA_TYPES, entry_where)


def _validate_shape(
    desc, source_root, log=print, op_schema_registry=None, *, require_dvc=False
):
    doc = desc.doc
    path = desc.path
    if not isinstance(doc, dict):
        raise HkpPackError(f"descriptor {path.name} is not a JSON object")
    _require(doc, ["id"], f"descriptor {path.name}")
    dtype = desc.type
    if dtype not in _ALL_TYPES:
        raise HkpPackError(
            f"descriptor {path.name} has unknown type token '{dtype}' "
            "(expected <name>.<type>.json)"
        )
    # Every file-backed descriptor the tool reads carries a gatable version; only
    # the inline UKD form is exempt (rejected in _validate_inline_ukd).
    _require(doc, ["version"], f"descriptor {path.name}")
    _validate_version(doc.get("version"), f"descriptor {path.name}")
    if dtype in ("ued", "kmd", "umd") and "revision" in doc:
        _validate_version(doc["revision"], f"descriptor {path.name} revision")
    if dtype == UKD_TYPE:
        _validate_standalone_ukd(desc, log)
    if dtype == KDP_TYPE:
        _validate_kdp(desc, log)
    if dtype == UED_TYPE:
        _validate_ued(desc, op_schema_registry)
    if dtype == "umd":
        _validate_umd(desc)
    if dtype == "udd":
        _validate_udd(desc)
    if dtype == "uhd":
        _validate_uhd(desc, source_root, require_dvc)
    if dtype == "kmd":
        _validate_kmd(desc)


def _excluded_prefixes(exclude_folders):
    """Each `exclude_folders` entry as a tuple of lower-cased path segments."""
    prefixes = set()
    for name in exclude_folders:
        parts = tuple(
            part.lower() for part in name.replace("\\", "/").split("/") if part
        )
        if parts:
            prefixes.add(parts)
    return prefixes


def _under_excluded(rel_path, excluded):
    """Whether a file at `rel_path` (relative to the root) is inside an excluded folder."""
    parts = tuple(part.lower() for part in rel_path.parts)
    return any(
        len(parts) > len(prefix) and parts[: len(prefix)] == prefix
        for prefix in excluded
    )


def _find_folder(root, prefix):
    """The folder of `root` whose segments match `prefix` case-insensitively, or None."""
    folder = root
    for segment in prefix:
        matches = sorted(
            child
            for child in folder.iterdir()
            if child.is_dir() and child.name.lower() == segment
        )
        if not matches:
            return None
        folder = matches[0]
    return folder


def load_flat_input(
    root,
    generic_targets,
    log=print,
    *,
    exclude_folders=(),
    disabled_kinds=(),
    op_schema_registry=None,
    require_dvc=False,
):
    """Load and structurally validate every *.json descriptor under a root.

    Walks the root recursively: a descriptor's authored subpath is meaningful
    and is carried through to the staged and installed layouts. Loads the KDPs
    (with inline hip UKDs), standalone `<name>.ukd.json` files a KDP references
    by Id, and the by-Id generic files (UMD/UED/UDD/KMD/UHD), plus the HIP
    sources the UKDs name. Each descriptor's type is derived from its
    `<name>.<type>.json` filename. A `*.json` whose name carries no type token
    is not one of ours: warn and skip it rather than aborting the pack, so an
    incidental file in the source folder is tolerated. A hidden path -- any
    dot-prefixed segment, or a dot-prefixed filename -- is warned and skipped
    the same way, so nothing the walk passes over is invisible. Raises
    HkpPackError on any malformed / missing-field / unknown-type /
    dangling-reference descriptor that IS type-tagged. A duplicate JSON key at
    any depth also raises, in every descriptor type. That is stricter than the
    runtime loader, which keeps the last occurrence in a KDP.

    `op_schema_registry` is the registry a UED's `graph_match.nodes` pattern
    resolves against. graph_pattern.resolve_op_schema_registry supplies the
    default. The registry is read only when a UED carries a pattern.

    `exclude_folders` names folders of the root that are not content in this
    build: nothing under one is read, validated or shipped. An entry is a
    top-level child (a disabled family, `rocKE`) or a `/`-separated path under
    the root (a bundle whose large files were not fetched,
    `rocKE/<bundle>`). It matches case-insensitively, as the reserved `kpack/`
    folder does, and one naming no folder is ignored (a root need not carry
    every family).
    `disabled_kinds` names `kernel_source` kinds this build has no producer
    for: those UKDs are still read and validated, then pruned like an
    arch-pruned UKD once validation passes. An unknown kind raises HkpPackError.
    A UHD whose model file is absent while a `<model>.dvc` pointer sits beside it
    (a `dvc pull` that was not run) is validated, then left out with a warning: the
    UHD and its model do not ship, and a UED naming it keeps a dangling UHD id, which
    the loader treats as that role being off. `require_dvc` makes it an error
    instead, as a release build wants. A missing model with no pointer is always an
    error.

    There is exactly ONE root. Child folders under it scope the content (a
    `hip/` tree and a `rocKE/` tree, per-integration folders beneath those);
    producer selection is per-UKD on `kernel_source.kind`, never per-root. Two
    descriptors therefore cannot share a path, so the filesystem itself enforces
    the uniqueness that a multi-root merge had to check for.
    """
    root = Path(root)
    if not root.is_dir():
        raise HkpPackError(f"input folder does not exist: {root}")

    unknown = sorted(set(disabled_kinds) - set(UKD_KINDS))
    if unknown:
        raise HkpPackError(
            f"cannot disable unknown kernel_source kind(s) {unknown}; "
            f"known kinds are {list(UKD_KINDS)}"
        )

    # Case-insensitive for the same reason as the `kpack/` guard below: the packed
    # tree is also consumed on Windows, where `rocKE` and `rocke` are one directory.
    excluded = _excluded_prefixes(exclude_folders)
    for prefix in sorted(excluded):
        folder = _find_folder(root, prefix)
        if folder is not None:
            log(f"excluding folder {folder.relative_to(root).as_posix()}/")

    descriptors = []
    for jp in sorted(root.rglob("*.json")):
        rel_path = jp.relative_to(root)
        # An excluded folder (a disabled family, or a bundle whose DVC files were not
        # pulled) is not content in this build: its files are never read, so they can
        # neither ship nor fail validation.
        if _under_excluded(rel_path, excluded):
            continue
        # A dot-prefixed segment at any depth, or a dot-prefixed filename. The
        # source root is user-supplied and plausibly a checkout, so `.git/`,
        # `.venv/` and friends are skipped rather than refused, unlike the
        # reserved `kpack/` below -- a hidden path collides with nothing.
        if any(part.startswith(".") for part in rel_path.parts):
            log(f"skipping hidden path {rel_path}")
            continue
        if type_from_filename(jp) is None:
            log(f"skipping non-descriptor file {rel_path}")
            continue
        rel_dir = jp.parent.relative_to(root)
        # `kpack/` at the arch root is where the archive itself is written, and
        # `library` on every packed UKD is a path that ends there. An authored
        # folder of that name lands descriptors inside the reserved directory,
        # intermixed with the archive -- today they survive only because the
        # archive happens to be written last. Refuse the name rather than depend
        # on write order.
        # The comparison is case-insensitive. On Linux `KPACK/` and `kpack/` are
        # distinct directories and coexist harmlessly (verified), so a
        # case-sensitive check would be correct here -- but the packed tree also
        # gets built and consumed on Windows, where they are the SAME directory
        # and the collision this guard exists to prevent comes back. Rejecting
        # both spellings costs an author nothing and keeps the rule identical on
        # every platform.
        if rel_dir.parts and rel_dir.parts[0].lower() == KPACK_DIR_NAME:
            raise HkpPackError(
                f"authored folder '{KPACK_DIR_NAME}/' is reserved: it is where "
                f"the per-arch archive is written, and every packed UKD's "
                f"'library' resolves into it. Rename it "
                f"(offending descriptor: {jp.relative_to(root)})"
            )
        desc = Descriptor(
            path=jp,
            doc=_read_json(jp),
            rel_dir=rel_dir,
        )
        _validate_shape(desc, root, log, op_schema_registry, require_dvc=require_dvc)
        descriptors.append(desc)

    flat = FlatInput(descriptors=descriptors, generic_targets=generic_targets)
    _reject_inline_standalone_collision(flat)
    _reject_duplicate_ids(flat)
    validate_generic_arch(flat)
    _validate_references(flat)
    _warn_orphan_standalone_ukds(flat, log)
    if disabled_kinds:
        _drop_disabled_kinds(flat, frozenset(disabled_kinds), log)
    _drop_unpulled_models(flat, log, root)
    return flat


def _arch_entries(doc):
    """The `arch` list of a descriptor document (empty when absent)."""
    return list(doc.get("arch") or [])


def _reject_unknown_generics(archs, file_name, table):
    for entry in archs:
        if gtmod.is_generic_shaped(entry) and not table.has(entry):
            raise HkpPackError(
                f"{file_name}: arch entry '{entry}' is a generic target name absent "
                f"from the generic target table {table.path} "
                f"(known: {', '.join(table.names())})"
            )


def _reject_mixed_generic_list(archs, file_name, table):
    """A list may not hold a generic with a member it contains, nor two generics sharing a member."""
    advice = (
        "list one, or author two KDPs (an explicit override plus a generic "
        "fallback are separate packs)"
    )
    for i, x in enumerate(archs):
        for y in archs[i + 1 :]:
            if table.has(x) and table.has(y):
                shared = [m for m in table.members(x) if m in table.members(y)]
                if shared:
                    raise HkpPackError(
                        f"{file_name}: 'arch' lists '{x}' and '{y}': the two "
                        f"generics share member {shared[0]}; {advice}"
                    )
                continue
            generic, member = (x, y) if table.has(x) else (y, x)
            if table.has(generic) and member in table.members(generic):
                raise HkpPackError(
                    f"{file_name}: 'arch' lists '{x}' and '{y}': {generic} contains "
                    f"{member}; {advice}"
                )


def validate_generic_arch(flat):
    """Packer-side generic-target rules over every KDP/UKD `arch`; see descriptor-packaging/README.md."""
    table = flat.generic_targets
    ukd_by_id = flat.ukd_by_id()
    for desc in flat.descriptors:
        if desc.type not in (KDP_TYPE, UKD_TYPE):
            continue
        name = desc.path.name
        _reject_unknown_generics(_arch_entries(desc.doc), name, table)
        _reject_mixed_generic_list(_arch_entries(desc.doc), name, table)
        if desc.type == KDP_TYPE:
            for entry in desc.doc.get("kernelDescriptors", []):
                if isinstance(entry, dict):
                    _reject_unknown_generics(_arch_entries(entry), name, table)
                    _reject_mixed_generic_list(_arch_entries(entry), name, table)

    for kdp in flat.kdps():
        file_name = kdp.path.name
        kdp_arch = _arch_entries(kdp.doc)
        kdp_generics = [a for a in kdp_arch if gtmod.is_generic_shaped(a)]
        for entry in kdp.doc.get("kernelDescriptors", []):
            if isinstance(entry, str):
                sdesc = ukd_by_id.get(entry)
                if sdesc is None:
                    continue
                ukd, standalone = sdesc.doc, sdesc
            else:
                ukd, standalone = entry, None
            ukd_arch = _arch_entries(ukd)
            ukd_generics = [a for a in ukd_arch if gtmod.is_generic_shaped(a)]
            kind = sourcesmod.kind_of(ukd)
            if kind == "rocke" and (kdp_generics or ukd_generics):
                generic = (kdp_generics or ukd_generics)[0]
                raise HkpPackError(
                    f"{file_name}: rocKE does not support generic targets yet "
                    f"(arch '{generic}')"
                )
            ukd_label = f"UKD '{ukd.get('id', '?')}'"
            if standalone is not None and not ukd_arch and kdp_arch:
                raise HkpPackError(
                    f"{file_name}: standalone UKD '{ukd.get('id')}' "
                    f"({standalone.path.name}) has an empty 'arch' (unrestricted) "
                    f"but the KDP lists {kdp_arch}; a standalone UKD under a KDP "
                    "with an arch must declare an arch of its own"
                )
            for generic in ukd_generics:
                if generic not in kdp_arch:
                    raise HkpPackError(
                        f"{file_name}: {ukd_label} declares generic target "
                        f"'{generic}' but the KDP does not list '{generic}'; it "
                        "would ship in no shard"
                    )
            if not kdp_generics:
                continue
            if standalone is not None:
                who = f"standalone UKD '{ukd.get('id')}' ({standalone.path.name})"
            else:
                who = f"inline UKD '{ukd.get('name', ukd.get('id', '?'))}'"
            if standalone is None and not ukd_arch:
                continue  # inline UKD with no arch inherits the KDP's
            lists_all = all(g in ukd_arch for g in kdp_generics)
            only_listed = all(a in kdp_arch for a in ukd_arch)
            if not lists_all or not only_listed:
                raise HkpPackError(
                    f"{file_name}: KDP lists generic target(s) {kdp_generics} "
                    f"(arch {kdp_arch}) but {who} declares arch {ukd_arch}; a UKD under "
                    "a generic KDP must list every generic of the KDP and only "
                    "entries the KDP lists"
                )


def _drop_unpulled_models(flat, log, root):
    """Drop every UHD whose model file is absent but tracked by a DVC pointer.

    Runs after validation, so the dropped UHD is still checked and the UEDs naming
    it still resolve against it. Nothing of it ships: not the UHD, not its model.
    A UED left naming it is a dangling UHD id, which the loader treats as a role
    that is off for the architecture, not as an error (RFC 0020 §13.2); the engine
    stays available. Each one is noted on `flat.unpulled_models`, which the packer
    writes beside the packed tree (see pipeline.UNPULLED_RECORD) so a census can tell
    a model left out on purpose from a UHD the packer lost.
    """
    kept = []
    for desc in flat.descriptors:
        if desc.unpulled_pointer is not None:
            log(
                f"warning: not shipping UHD {desc.path.name} (id '{desc.id}'): its "
                f"model file is not pulled; run: dvc pull -r ingestor "
                f"{desc.unpulled_pointer}"
            )
            flat.unpulled_models.append(
                {
                    "uhd_id": canonical_id(desc.id),
                    "uhd": (Path(desc.rel_dir) / desc.path.name).as_posix(),
                    "pointer": Path(desc.unpulled_pointer).relative_to(root).as_posix(),
                }
            )
            continue
        kept.append(desc)
    flat.descriptors = kept


def _drop_disabled_kinds(flat, disabled_kinds, log):
    """Prune every UKD whose kind this build has no producer for, as arch pruning
    prunes one that does not apply.

    Runs after validation, so a disabled UKD is still checked and an unknown kind
    is still an error. Each KDP keeps only its enabled entries; a KDP left with
    none is dropped with the disabled standalone UKDs, and the generics only it
    reached are pruned later like any other unreachable generic.
    """
    ukd_by_id = flat.ukd_by_id()

    def _disabled(entry):
        doc = ukd_by_id[canonical_id(entry)].doc if isinstance(entry, str) else entry
        return sourcesmod.kind_of(doc) in disabled_kinds

    dropped = set()
    for kdp in flat.kdps():
        entries = kdp.doc.get("kernelDescriptors", [])
        kept = [e for e in entries if not _disabled(e)]
        if len(kept) == len(entries):
            continue
        log(
            f"{kdp.path.name}: skipping {len(entries) - len(kept)} UKD(s) of a "
            f"disabled kind ({', '.join(sorted(disabled_kinds))})"
        )
        if kept:
            kdp.doc["kernelDescriptors"] = kept
        else:
            dropped.add(id(kdp))
    kept_descriptors = []
    for d in flat.descriptors:
        if id(d) in dropped:
            continue
        if d.type == UKD_TYPE:
            kind = sourcesmod.kind_of(d.doc)
            if kind in disabled_kinds:
                log(
                    f"standalone UKD {d.path.name} (id '{d.doc.get('id')}'): "
                    f"skipping disabled kind '{kind}'"
                )
                continue
        kept_descriptors.append(d)
    flat.descriptors = kept_descriptors


def _reject_inline_standalone_collision(flat):
    """An inline UKD id colliding with a standalone UKD is ambiguous by-id.

    A subset of the global id-uniqueness rule, kept ahead of it for its more
    specific message: a by-id KDP reference cannot pick between an inline and a
    standalone UKD of the same id.
    """
    ukd_ids = set(flat.ukd_by_id())
    for kdp in flat.kdps():
        for entry in kdp.doc.get("kernelDescriptors", []):
            if isinstance(entry, dict) and canonical_id(entry.get("id")) in ukd_ids:
                raise HkpPackError(
                    f"inline UKD Id '{entry.get('id')}' in {kdp.path.name} "
                    "collides with a standalone UKD of the same Id"
                )


def _reject_duplicate_ids(flat):
    """Every descriptor id is unique across ALL types and forms at pack time.

    Build-time invariant, deliberately stronger than the loader, which keys on
    (type, id) and permits the same id on descriptors of different types. Packing
    hard-fails on any repeat so a copy-pasted id can never ship. Iterates in
    sorted-file then authored order so the "already defined by" pointer is
    deterministic.
    """
    seen = {}

    def _claim(desc_id, source):
        if desc_id is None:
            return
        key = canonical_id(desc_id)
        if key in seen:
            raise HkpPackError(
                f"duplicate descriptor id '{desc_id}': defined by {seen[key]} "
                f"and {source}"
            )
        seen[key] = source

    for desc in sorted(flat.descriptors, key=lambda d: d.path.name):
        _claim(desc.id, desc.path.name)
        if desc.type == KDP_TYPE:
            for entry in desc.doc.get("kernelDescriptors", []):
                if isinstance(entry, dict):
                    _claim(entry.get("id"), f"inline UKD in {desc.path.name}")


def _warn_orphan_standalone_ukds(flat, log):
    """Warn (non-fatal) for each standalone UKD no KDP references by id.

    An orphan still packs; the warning flags a likely authoring slip (a UKD file
    that no pack pulls in).
    """
    referenced = set()
    for kdp in flat.kdps():
        for entry in kdp.doc.get("kernelDescriptors", []):
            if isinstance(entry, str):
                referenced.add(canonical_id(entry))
    for ukd in flat.ukds():
        if canonical_id(ukd.id) not in referenced:
            log(
                f"standalone UKD {ukd.path.name} (id '{ukd.id}') is not referenced "
                "by any KDP"
            )


def _validate_references(flat):
    ids = {canonical_id(d.id) for d in flat.descriptors}
    ukd_by_id = flat.ukd_by_id()
    for kdp in flat.kdps():
        doc = kdp.doc
        kdp_arch = doc.get("arch") or []
        refs = list(doc.get("matchers", []))
        refs += [doc.get("engine"), doc.get("dispatch")]
        for ref in refs:
            if ref is not None and canonical_id(ref) not in ids:
                raise HkpPackError(
                    f"KDP {kdp.path.name} references unknown descriptor Id '{ref}'"
                )
        for entry in doc.get("kernelDescriptors", []):
            if isinstance(entry, str):
                sdesc = ukd_by_id.get(canonical_id(entry))
                if sdesc is None:
                    raise HkpPackError(
                        f"KDP {kdp.path.name} references unknown UKD Id '{entry}'"
                    )
                udoc = sdesc.doc
            else:
                udoc = entry
            if not _arch_subset_ok(
                udoc.get("arch") or [], kdp_arch, flat.generic_targets
            ):
                raise HkpPackError(
                    f"UKD '{udoc.get('id')}' arch {udoc.get('arch')} is not a "
                    f"subset of KDP {kdp.path.name} arch {doc.get('arch')}"
                )
    by_kind = {
        kind: {canonical_id(d.id): d for d in flat.by_type(kind)}
        for kind in ("kmd", "uhd")
    }
    for ued in flat.by_type("ued"):
        for ref, kind in _ued_references(ued.doc):
            if canonical_id(ref) not in by_kind[kind]:
                raise HkpPackError(
                    f"UED {ued.path.name} references unknown {kind.upper()} descriptor Id '{ref}'"
                )
        # The loader drops an engine exposing a knob its KMD does not declare; a
        # slotted engine's knobs are checked against each slot's own KMD.
        for who, scope in _selection_scopes(ued):
            kmd = by_kind["kmd"][canonical_id(scope["metadata"])]
            declared = {entry["name"] for entry in kmd.doc["fields"]}
            for knob in scope.get("knobs", []):
                if knob not in declared:
                    raise HkpPackError(
                        f"{who} exposes knob '{knob}', which KMD "
                        f"{kmd.path.name} does not declare"
                    )
        _validate_role_metrics(ued, by_kind["uhd"])
        _validate_slot_provenance(ued, by_kind["uhd"])
    _validate_slot_packs(flat)


def _selection_scopes(ued):
    """The (label, document) pairs that own a KMD and knobs: the engine, or each slot."""
    if "slots" not in ued.doc:
        return [(f"UED {ued.path.name}", ued.doc)]
    return [
        (f"UED {ued.path.name} slot '{slot['name']}'", slot)
        for slot in ued.doc["slots"]
    ]


def _ued_references(doc):
    """Every (id, kind) a UED names: its KMDs, and the UHDs of its roles and slot rankers."""
    if "metadata" in doc:
        yield doc["metadata"], "kmd"
    for slot in doc.get("slots", []):
        yield slot["metadata"], "kmd"
        for ref in _role_references(slot, "sort_kernel_catalog"):
            yield ref, "uhd"
    for role in _UHD_ROLES:
        for ref in _role_references(doc, role):
            yield ref, "uhd"


def _validate_slot_packs(flat):
    """RFC 0021 §4: `KDP.slot` is required for a slotted engine's pack, forbidden
    otherwise, and names a declared slot; a kernel serves at most one slot.

    RFC 0021 §6: a slotted engine's pack dispatches through a native handler. A
    slot's kernel finds its scratch past the shared region through the offset
    tokens, and a declarative launch passes the workspace base instead. The
    runtime drops such a pack; the packer refuses it.

    The kernel check covers kernels whose identity is static: an inline UKD's id
    or a standalone UKD named by id.
    """
    ued_by_id = {canonical_id(d.id): d for d in flat.by_type("ued")}
    generics = flat.generic_by_id()
    claimed = {}
    for kdp in flat.kdps():
        ued = ued_by_id.get(canonical_id(kdp.doc.get("engine")))
        if ued is None:
            continue
        slot = kdp.doc.get("slot")
        engine = ued.doc["name"]
        if "slots" not in ued.doc:
            if slot is not None:
                raise HkpPackError(
                    f"KDP {kdp.path.name} declares slot '{slot}', but engine "
                    f"'{engine}' declares no slots"
                )
            continue
        agreement.pack_kmd_reference(ued.doc, kdp.doc, f"KDP {kdp.path.name}")
        udd = generics.get(canonical_id(kdp.doc.get("dispatch")))
        if udd is not None and "dispatch_symbol" not in udd.doc:
            raise HkpPackError(
                f"KDP {kdp.path.name} of slotted engine '{engine}' dispatches through "
                f"UDD {udd.path.name}, a declarative launch; a slotted engine needs a "
                "native dispatch_symbol, because a declarative launch's workspace "
                "arguments are not offset past the shared region"
            )
        served = claimed.setdefault(canonical_id(ued.id), {})
        for entry in kdp.doc["kernelDescriptors"]:
            kernel = canonical_id(entry if isinstance(entry, str) else entry.get("id"))
            if served.setdefault(kernel, slot) != slot:
                raise HkpPackError(
                    f"KDP {kdp.path.name} lists kernel {kernel}, which already "
                    f"serves slot '{served[kernel]}' of engine '{engine}'; a "
                    "kernel serves at most one slot"
                )


def _validate_role_metrics(ued, uhd_by_id):
    """At most one model per metric for each architecture a role names.

    RFC 0019 §3.1: the loader disables a metric with two models. A `predict_engine`
    model must declare a metric. A slot ranker must not (RFC 0021 §7): a slot has
    no time of its own, so the loader rejects an engine whose slot ranker names one.
    """
    scopes = [(f"UED {ued.path.name}", ued.doc, _UHD_ROLES, False)]
    scopes += [
        (who, slot, ("sort_kernel_catalog",), True)
        for who, slot in _selection_scopes(ued)
        if slot is not ued.doc
    ]
    for prefix, scope, roles, slot_ranker in scopes:
        for role in roles:
            for arch, value in scope.get(role, {}).items():
                where = f"{prefix}.{role}.{arch}"
                by_metric = {}
                for ref in [value] if isinstance(value, str) else value:
                    metric = (uhd_by_id[canonical_id(ref)].doc.get("score") or {}).get(
                        "metric"
                    )
                    if metric is None and role == "predict_engine":
                        raise HkpPackError(
                            f"{where} names UHD '{ref}', which declares no "
                            "score.metric; an engine prediction needs one"
                        )
                    if metric is not None and slot_ranker:
                        raise HkpPackError(
                            f"{where} names UHD '{ref}', which declares "
                            f"score.metric '{metric}'; a slot ranker must be metric-less"
                        )
                    if metric in by_metric:
                        what = f"metric '{metric}'" if metric else "no metric"
                        raise HkpPackError(
                            f"{where} names two UHDs with {what}: "
                            f"'{by_metric[metric]}' and '{ref}'"
                        )
                    by_metric[metric] = ref


def _workspace_token_read(signature):
    """The smallest `$ws.*` reference a feature signature reads, or None.

    Reads statically: every string leaf of an entry is a reference when it begins
    with a single `$`, as ExpressionSet::isReference decides. RFC 0021 §6 reserves
    the `ws.` root for the shared region, so a slot ranker could never bind it.
    """
    found = []

    def walk(node):
        if isinstance(node, str):
            if len(node) > 1 and node[0] == "$" and node[1] != "$":
                if node[1:].startswith("ws."):
                    found.append(node)
        elif isinstance(node, list):
            for child in node:
                walk(child)
        elif isinstance(node, dict):
            for child in node.values():
                walk(child)

    walk(signature)
    return min(found) if found else None


def _names_descriptor_set(trained):
    return isinstance(trained, dict) and any(
        key in trained for key in ("ued", "kmd", "kmds", "umd")
    )


def _require_descriptor_set(trained, where):
    """A model bound to a slotted engine that records `trained_against` records a
    descriptor set; a `selector_revision` alone leaves the set it was trained on
    unchecked, and the loader disables such a model."""
    if trained is not None and not _names_descriptor_set(trained):
        raise HkpPackError(
            f"{where}: trained_against records no descriptor set, which a model "
            "bound to a UED must"
        )


def _refuse_slot_provenance(ued, uhd_by_id):
    """An engine that declares no slots cannot satisfy a model naming slot
    provenance (`slot` or `kmds`); the loader disables that model."""
    for role in _UHD_ROLES:
        for ref in _role_references(ued.doc, role):
            uhd = uhd_by_id[canonical_id(ref)]
            trained = uhd.doc.get("trained_against")
            if isinstance(trained, dict) and ("slot" in trained or "kmds" in trained):
                raise HkpPackError(
                    f"UED {ued.path.name} {role} UHD {uhd.path.name}: "
                    "trained_against names slot provenance ('slot' or 'kmds'), "
                    "which an engine that declares no slots cannot satisfy"
                )


def _validate_slot_provenance(ued, uhd_by_id):
    """RFC 0021 §8/§9: the slot rankers and the engine prediction of a slotted
    engine, as far as the packer can resolve them.

    A slot ranker reads no `ws.*` token and, when it records `trained_against`,
    names a descriptor set, its own slot and that slot's KMD. A `predict_engine` model records
    `kmds` naming every declared slot once, each with the slot's KMD. Revisions
    and the matchers a model was trained on bind at load, when the loaded packs
    exist, and stay the loader's to check. An unslotted engine is refused any slot
    provenance instead (see `_refuse_slot_provenance`).
    """
    slots = ued.doc.get("slots")
    if slots is None:
        _refuse_slot_provenance(ued, uhd_by_id)
        return
    kmd_of = {slot["name"]: canonical_id(slot["metadata"]) for slot in slots}
    for who, slot in _selection_scopes(ued):
        for ref in _role_references(slot, "sort_kernel_catalog"):
            uhd = uhd_by_id[canonical_id(ref)]
            where = f"{who} ranker UHD {uhd.path.name}"
            token = _workspace_token_read(uhd.doc.get("features_signature"))
            if token is not None:
                raise HkpPackError(
                    f"{where}: feature signature reads '{token}', a "
                    "shared-workspace token a slotted engine reserves"
                )
            trained = uhd.doc.get("trained_against")
            _require_descriptor_set(trained, where)
            if trained is None:
                continue
            if "kmds" in trained:
                raise HkpPackError(
                    f"{where}: trained_against names kmds, but the ranker of "
                    f"slot '{slot['name']}' must name its own slot's kmd"
                )
            if "slot" not in trained:
                raise HkpPackError(
                    f"{where}: trained_against names no slot, but the ranker of "
                    f"slot '{slot['name']}' must name the slot it was trained for"
                )
            if trained["slot"] != slot["name"]:
                raise HkpPackError(
                    f"{where}: trained_against names slot '{trained['slot']}', "
                    f"but the ranker serves slot '{slot['name']}'"
                )
            if canonical_id(trained["kmd"]["id"]) != kmd_of[slot["name"]]:
                raise HkpPackError(
                    f"{where}: trained_against names a KMD other than the one "
                    f"of slot '{slot['name']}'"
                )
    for ref in _role_references(ued.doc, "predict_engine"):
        uhd = uhd_by_id[canonical_id(ref)]
        where = f"UED {ued.path.name} predict_engine UHD {uhd.path.name}"
        trained = uhd.doc.get("trained_against")
        _require_descriptor_set(trained, where)
        if trained is None:
            continue
        if "slot" in trained:
            raise HkpPackError(
                f"{where}: trained_against names a single slot, but a slotted "
                "engine's predict_engine model must name every slot's KMD in kmds"
            )
        if "kmds" not in trained:
            raise HkpPackError(
                f"{where}: trained_against names kmd, but a slotted engine's "
                "predict_engine model must name every slot's KMD in kmds"
            )
        named = {}
        for entry in trained["kmds"]:
            if entry["slot"] not in kmd_of:
                raise HkpPackError(
                    f"{where}: trained_against kmds names slot '{entry['slot']}', "
                    "which the engine does not declare"
                )
            if canonical_id(entry["id"]) != kmd_of[entry["slot"]]:
                raise HkpPackError(
                    f"{where}: trained_against kmds names a KMD other than the "
                    f"one of slot '{entry['slot']}'"
                )
            named[entry["slot"]] = entry
        for name in kmd_of:
            if name not in named:
                raise HkpPackError(
                    f"{where}: trained_against kmds does not name slot '{name}'"
                )


def reachable_generic_ids(flat, surviving_kdps):
    """Canonical ids (canonical_id) of the generics reachable from surviving KDPs.

    Walks KDP -> {matchers, engine, dispatch} and UED -> {role models, metadata,
    each slot's metadata and ranker} transitively. A generic survives pruning iff its canonical id is in this set.
    """
    by_id = flat.generic_by_id()
    reachable = set()
    pending = []
    for kdp in surviving_kdps:
        doc = kdp.doc
        pending += list(doc.get("matchers", []))
        pending += [doc.get("engine"), doc.get("dispatch")]
    while pending:
        rid = canonical_id(pending.pop())
        if rid is None or rid in reachable or rid not in by_id:
            continue
        reachable.add(rid)
        gdesc = by_id[rid]
        if gdesc.type == "ued":
            pending += [ref for ref, _kind in _ued_references(gdesc.doc)]
    return reachable
