# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The jitkc descriptor bundle a packed KDP ships beside it.

A UKD names a jitkc descriptor (`<name>.jitkcd.json`) in one of two ways:

- a `kernel_source` of kind `jitkc` names it in `descriptor`; the provider compiles
  the UKD's knob vector from it at run time;
- an AOT UKD (kind `hsaco`, shipped as `kpack`) names it in the string metadata
  field `jitkc_descriptor`; the provider compiles from it only for a fused graph.

A UKD may also name the descriptors of its engine's auxiliary kernels (pre-passes,
reductions) in the string metadata field `jitkc_auxiliaries`, a JSON object
{name: path}; each is a bundle of its own (`jitkc hipdnn` writes them under
`jitkc_aux/<name>/`).

Either path is relative to the descriptor holding the UKD. The bundle is that
jitkc descriptor, the kernel file it names (`kernel`, defaulting to
`<name>.jitkc`) and every file under the `jitkc_modules/` folder beside it. A
shard ships the bundle at the same relative paths, so the provider resolves it
against the shipped KDP's directory exactly as the CLI wrote it.

The bundle files are not descriptors. The descriptor walk skips them, and the
verify tools do too (`is_bundle_file`).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from .errors import HkpPackError

KIND = "jitkc"
DESCRIPTOR_SUFFIX = ".jitkcd.json"
MODULES_DIR = "jitkc_modules"
DIGESTS = "digests.json"
#: The KMD string field an AOT UKD names its jitkc descriptor in.
DESCRIPTOR_FIELD = "jitkc_descriptor"
#: The KMD string field an AOT UKD carries its launch metadata in.
ARTIFACT_FIELD = "jitkc_artifact"
#: The KMD string field naming an engine's auxiliary kernel descriptors: a JSON object
#: {name: path}, each path relative to the UKD's descriptor (`hipdnn.auxiliaries`).
AUXILIARIES_FIELD = "jitkc_auxiliaries"

# jitkc's validModuleName (J/src/core/modules.cpp).
_MODULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*\Z")


def is_jitkc_descriptor(path) -> bool:
    """Whether `path` names a jitkc descriptor (`<name>.jitkcd.json`)."""
    return Path(path).name.endswith(DESCRIPTOR_SUFFIX)


def is_bundle_file(rel_path) -> bool:
    """Whether a file of a descriptor tree belongs to a jitkc bundle.

    True for a jitkc descriptor and for anything under a `jitkc_modules/` folder.
    """
    path = PurePosixPath(Path(rel_path).as_posix())
    return is_jitkc_descriptor(path) or MODULES_DIR in path.parts[:-1]


def _relative_path_error(value) -> str | None:
    """Why `value` cannot name a file relative to a descriptor, or None."""
    if not isinstance(value, str) or not value:
        return "must be a non-empty string"
    posix = value.replace("\\", "/")
    if posix.startswith("/") or PureWindowsPath(value).is_absolute():
        return "must be relative to its descriptor, not absolute"
    if ".." in posix.split("/"):
        return "must not contain a '..' segment"
    return None


def validate_descriptor_ref(value, where, label):
    """Reject a jitkc descriptor reference that cannot ship beside its descriptor.

    It must be relative, free of '..' (the shard keeps it beside the referencing
    descriptor) and name a `*.jitkcd.json` file. Existence is checked when the
    bundle resolves (`resolve_bundle`).
    """
    problem = _relative_path_error(value)
    if problem is None and not is_jitkc_descriptor(value):
        problem = f"must name a '*{DESCRIPTOR_SUFFIX}' file"
    if problem is not None:
        raise HkpPackError(f"{where} {label} {value!r} {problem}")


def descriptor_refs(ukd, where="UKD"):
    """The jitkc descriptors a UKD document names, in a stable order.

    `kernel_source.descriptor` for kind `jitkc`, then a non-empty
    `metadata.jitkc_descriptor`, then each path of a non-empty
    `metadata.jitkc_auxiliaries` in name order (the engine's auxiliary kernels, which
    ship as bundles of their own). A `jitkc_descriptor` that is not a string, or a
    `jitkc_auxiliaries` that is not a JSON object of descriptor paths, is refused; an
    empty one names nothing.
    """
    refs = []
    kernel_source = ukd.get("kernel_source")
    if isinstance(kernel_source, dict) and kernel_source.get("kind") == KIND:
        refs.append(kernel_source["descriptor"])
    metadata = ukd.get("metadata")
    if isinstance(metadata, dict) and DESCRIPTOR_FIELD in metadata:
        value = metadata[DESCRIPTOR_FIELD]
        if not isinstance(value, str):
            raise HkpPackError(
                f"{where} metadata '{DESCRIPTOR_FIELD}' must be a string, not "
                f"{type(value).__name__}"
            )
        if value:
            validate_descriptor_ref(value, where, f"metadata '{DESCRIPTOR_FIELD}'")
            if value not in refs:
                refs.append(value)
    if isinstance(metadata, dict) and metadata.get(AUXILIARIES_FIELD):
        for ref in auxiliary_refs(metadata[AUXILIARIES_FIELD], where).values():
            if ref not in refs:
                refs.append(ref)
    return refs


def auxiliary_refs(value, where="UKD"):
    """The {name: path} map a `jitkc_auxiliaries` field holds, in name order.

    Refuses a value that is not a string holding a JSON object whose values are
    descriptor references (validate_descriptor_ref).
    """
    label = f"metadata '{AUXILIARIES_FIELD}'"
    if not isinstance(value, str):
        raise HkpPackError(
            f"{where} {label} must be a string, not {type(value).__name__}"
        )
    try:
        parsed = json.loads(value)
    except ValueError as exc:
        raise HkpPackError(f"{where} {label} is not JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HkpPackError(f"{where} {label} must be a JSON object of name: path")
    refs = {}
    for name in sorted(parsed):
        validate_descriptor_ref(parsed[name], where, f"{label} entry {name!r}")
        refs[name] = parsed[name]
    return refs


@dataclass(frozen=True)
class BundleFile:
    """One file of a bundle: where it is read from and where the shard puts it.

    `rel_dir` and `name` place it in the shard, as `Sidecar` does.
    """

    source: Path
    rel_dir: Path
    name: str


def _contained_file(base, local, where, what):
    """`base/local` resolved, required to be a file inside `base`."""
    try:
        path = Path(os.path.normpath(base / local)).resolve()
        is_file = path.is_file()
    except (OSError, ValueError) as exc:
        raise HkpPackError(f"{where}: {what} cannot be resolved: {exc}") from exc
    if not path.is_relative_to(base):
        raise HkpPackError(
            f"{where}: {what} escapes the source root (resolved to {path})"
        )
    if not is_file:
        raise HkpPackError(f"{where}: {what} not found (looked for {path})")
    return path


def _read_object(path, where, what):
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise HkpPackError(f"{where}: cannot read {what} {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise HkpPackError(f"{where}: {what} {path} is not a JSON object")
    return doc


def _module_path(name):
    """`a/b.lua` for module `a.b`; `std.x` is `std/x.lua` by the same rule."""
    return PurePosixPath(*name.split(".")).with_suffix(".lua")


def resolve_bundle(base, local_dir, rel_dir, ref, where):
    """Resolve and check the bundle of the jitkc descriptor `ref`.

    `base` is the tree holding the referencing descriptor, `local_dir` that
    descriptor's directory within it, and `rel_dir` its directory in the shard.
    Returns the bundle's files, sorted by shard path.

    Fails when the jitkc descriptor or its kernel file is missing or leaves the
    tree, when `jitkc_modules/` exists without `digests.json`, and when
    `digests.json` lists a module whose file is absent. The runtime checks each
    module's digest itself.
    """
    base = Path(base).resolve()
    ref_path = PurePosixPath(ref.replace("\\", "/"))
    descriptor = _contained_file(
        base, Path(local_dir) / ref_path, where, f"jitkc descriptor '{ref}'"
    )
    doc = _read_object(descriptor, where, "jitkc descriptor")
    kernel = doc.get("kernel")
    if kernel is None:
        name = doc.get("name")
        if not isinstance(name, str) or not name:
            raise HkpPackError(
                f"{where}: jitkc descriptor '{ref}' names neither 'kernel' nor "
                "'name', so its kernel file is unknown"
            )
        kernel = f"{name}.jitkc"
    problem = _relative_path_error(kernel)
    if problem is not None:
        raise HkpPackError(
            f"{where}: jitkc descriptor '{ref}' kernel {kernel!r} {problem}"
        )

    shard_dir = PurePosixPath(Path(rel_dir).as_posix()) / ref_path.parent
    local_parent = Path(local_dir) / ref_path.parent
    kernel_rel = PurePosixPath(kernel.replace("\\", "/"))
    kernel_path = _contained_file(
        base, local_parent / kernel_rel, where, f"jitkc kernel file '{kernel}'"
    )
    files = {
        shard_dir / ref_path.name: descriptor,
        shard_dir / kernel_rel: kernel_path,
    }

    modules = base / local_parent / MODULES_DIR
    if modules.exists():
        digests_path = modules / DIGESTS
        if not digests_path.is_file():
            raise HkpPackError(
                f"{where}: {modules} has no {DIGESTS}; a jitkc module bundle "
                "lists each module it holds there"
            )
        listed = _read_object(digests_path, where, "module digest list").get("modules")
        if not isinstance(listed, dict):
            raise HkpPackError(
                f"{where}: {digests_path} is not a digest list "
                '({"modules": {name: digest}})'
            )
        for name, digest in sorted(listed.items()):
            if not _MODULE_NAME.match(name) or not isinstance(digest, str):
                raise HkpPackError(f"{where}: {digests_path} has bad entry {name!r}")
            _contained_file(
                base,
                local_parent / MODULES_DIR / _module_path(name),
                where,
                f"module '{name}' listed in {DIGESTS}",
            )
        for path in sorted(p for p in modules.rglob("*") if not p.is_dir()):
            rel = PurePosixPath(path.relative_to(modules).as_posix())
            files[shard_dir / MODULES_DIR / rel] = _contained_file(
                base,
                local_parent / MODULES_DIR / rel,
                where,
                f"bundled module file '{rel}'",
            )

    return tuple(
        BundleFile(source=source, rel_dir=Path(dest.parent), name=dest.name)
        for dest, source in sorted(files.items())
    )
