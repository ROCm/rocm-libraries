# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The registered batchnorm AOT instance lists of the hipDNN batchnorm engines.

One list per engine, ``dispatch/batchnorm_instances/<arch>_batchnorm_<op>.json`` with
``op`` one of ``infer``, ``fwd_train`` and ``bwd``: the kernels
(``builders/common/batchnorm.py``: one record per compiled kernel, helpers included) the
shipped ``hipkernel:<Arch>Batchnorm<Op>Aot`` catalog packages. The shipped AOT catalog
(``projects/hipdnn/tools/IngestorGenerator/configs/<arch>_batchnorm_<op>_aot_<dtype>.instances.json``)
is generated from these lists, so the registered list and the shipped catalog stay 1:1:
an addition or removal is made here and the generator tools propagate it.

A list is a set, not a priority order: it is written sorted by ``(dtype, label)``.

A record spells ``label`` (the kernel's rocKE name, a lossless identity check), ``dtype``,
``kernel_family``, ``mode``, ``role``, ``out_dtype`` (when it is not ``same``), ``helper``
(when 1) and the geometry fields its family states; the list's header carries ``arch``,
``op``, the LLVM flavor the kernels are swept and compiled under, and the kernel ABI
version of the lists (``BATCHNORM_ABI_VERSION`` of
``rocke.dispatch.families.batchnorm``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DEFAULT_LLVM_FLAVORS",
    "InstanceList",
    "InstanceListError",
    "format_instance_list",
    "instance_list_path",
    "load_instance_list",
    "registered_instance_records",
]

#: The LLVM flavor a batchnorm engine's catalog is swept, hashed and compiled under.
DEFAULT_LLVM_FLAVORS: dict[str, str] = {"gfx950": "llvm22"}

_INSTANCE_DIR = Path(__file__).resolve().with_name("batchnorm_instances")
_OPS = ("infer", "fwd_train", "bwd")
#: The registered lists, by (arch, op).
_INSTANCE_LISTS: dict[tuple[str, str], str] = {
    ("gfx950", op): f"gfx950_batchnorm_{op}.json" for op in _OPS
}
#: Record keys; geometry keys follow (any other integer key).
_FIXED_KEYS = ("label", "dtype", "kernel_family", "mode", "role", "out_dtype", "helper")
_DEFAULTS = {"role": "main", "out_dtype": "same", "helper": 0}


class InstanceListError(ValueError):
    """A list that does not load, or is registered under the wrong arch or op."""


@dataclass(frozen=True)
class InstanceList:
    """A parsed list file."""

    arch: str
    op: str
    llvm_flavor: str
    abi_version: str
    comment: tuple[str, ...]
    records: tuple[dict, ...]


def instance_list_path(arch: str, op: str) -> Path:
    return _INSTANCE_DIR / _INSTANCE_LISTS[(arch, op)]


def _record_sort_key(record: dict) -> tuple:
    return (record["dtype"], record["label"])


def _full_record(raw: dict, where: str) -> dict:
    record = {**_DEFAULTS, **raw}
    for key in ("label", "dtype", "kernel_family", "mode"):
        if not isinstance(record.get(key), str) or not record[key]:
            raise InstanceListError(f"{where}: record needs a string {key!r}: {raw!r}")
    for key, value in record.items():
        if key not in _FIXED_KEYS and (type(value) is not int):
            raise InstanceListError(f"{where}: field {key!r} must be an int: {raw!r}")
    return record


def load_instance_list(path: Path) -> InstanceList:
    """Parse and check one list file; every record is returned with its defaults filled."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InstanceListError(f"{path}: {exc}") from None
    where = Path(path).name
    for key in ("arch", "op", "llvm_flavor", "abi_version", "instances"):
        if key not in doc:
            raise InstanceListError(f"{where}: missing {key!r}")
    unknown = set(doc) - {
        "comment",
        "arch",
        "op",
        "llvm_flavor",
        "abi_version",
        "instances",
    }
    if unknown:
        raise InstanceListError(f"{where}: unknown key(s) {sorted(unknown)}")
    records = tuple(_full_record(r, where) for r in doc["instances"])
    seen = set()
    for record in records:
        key = (record["dtype"], record["label"], record["out_dtype"])
        if key in seen:
            raise InstanceListError(f"{where}: duplicate instance {record['label']}")
        seen.add(key)
    if list(records) != sorted(records, key=_record_sort_key):
        raise InstanceListError(f"{where}: instances are not sorted by (dtype, label)")
    comment = doc.get("comment", [])
    return InstanceList(
        arch=doc["arch"],
        op=doc["op"],
        llvm_flavor=doc["llvm_flavor"],
        abi_version=doc["abi_version"],
        comment=tuple(comment),
        records=records,
    )


def _sparse(record: dict) -> dict:
    out = {}
    for key, value in record.items():
        if key in _DEFAULTS and value == _DEFAULTS[key]:
            continue
        if key not in _FIXED_KEYS and value == 0:
            continue
        out[key] = value
    return out


def format_instance_list(lst: InstanceList) -> str:
    """``lst`` as the canonical file text: sparse records, one per line, sorted."""
    records = sorted(
        (_full_record(r, "format") for r in lst.records), key=_record_sort_key
    )
    lines = ",\n".join(
        "    " + json.dumps(_sparse(r), separators=(", ", ": ")) for r in records
    )
    comment = json.dumps(list(lst.comment), indent=2).replace("\n", "\n  ")
    return (
        "{\n"
        f'  "comment": {comment},\n'
        f'  "arch": {json.dumps(lst.arch)},\n'
        f'  "op": {json.dumps(lst.op)},\n'
        f'  "llvm_flavor": {json.dumps(lst.llvm_flavor)},\n'
        f'  "abi_version": {json.dumps(lst.abi_version)},\n'
        '  "instances": [\n'
        f"{lines}\n"
        "  ]\n"
        "}\n"
    )


def registered_instance_records(arch: str, op: str) -> tuple[dict, ...]:
    """The records of the registered list of ``(arch, op)`` (defaults filled), sorted by
    ``(dtype, label)``. Fails when the list declares another arch or op than it is
    registered under: a broken list, not a missing kernel."""
    path = instance_list_path(arch, op)
    lst = load_instance_list(path)
    if (lst.arch, lst.op) != (arch, op):
        raise InstanceListError(
            f"{path.name}: declares {lst.arch} {lst.op}, registered as {arch} {op}"
        )
    return lst.records
