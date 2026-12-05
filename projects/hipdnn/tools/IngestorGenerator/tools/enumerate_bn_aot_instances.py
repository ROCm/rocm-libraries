#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build the rocKE batchnorm AOT instance lists a hipkernel batchnorm pack ships.

One tool for every batchnorm engine of the rocKE adapter's ``TARGETS``, chosen by
``--arch`` (gfx950 by default). The catalog is rocKE's own registered instance list of
each engine (``dispatch/batchnorm_instances/<arch>_batchnorm_<op>.json``, read with
:func:`read_rocke_catalog`) -- rocKE is the only source of "what instances exist"; this
tool mirrors nothing by hand. :data:`EXCLUDES` (optional; empty when absent) names
instances rocKE registers that the pack must not ship, each with a reason.

Every instance must convert (``make_bn_aot_config.py``), carry the instance id its fields
describe, and every primary kernel's helper kernels (the ``reduce`` half of a two-launch
kernel, the statistics pre-pass kernels of a backward kernel) must be listed too; nothing is
dropped silently. The list header records the kernel ABI version
(``rocke.dispatch.families.batchnorm.BATCHNORM_ABI_VERSION``) and the LLVM flavor the
kernels are swept, hashed and compiled under, which the process must lower
(:func:`check_flavor`).

The output is one JSON object per engine and dtype (:data:`INSTANCE_LIST`): the header
(``engine``, ``arch``, ``op``, ``dtype``, ``llvm_flavor``, ``abi_version``, ``source``) and
``instances``, one record per line (primaries first, then helpers, each by label and geometry
rank). A split, NHWC (not fused) or read-once kernel is listed once per geometry rank
(``geom_rank`` 0 to ``GEOM_RANKS - 1``, rank 0 unwritten): the same compiled code run with the
kernel's best, second and third best launch geometry::

    ROCKE_LLVM_FLAVOR=llvm22 python tools/enumerate_bn_aot_instances.py \\
        --rocke-root "$ROCKE" --output-dir configs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import conv_aot_common as _common  # noqa: E402
import make_bn_aot_config as _cfg  # noqa: E402

ARCH = _cfg.DEFAULT_ARCH
DTYPES = _cfg.DTYPES
OPS = _cfg.OPS
#: File name of one engine's per-dtype instance list.
INSTANCE_LIST = "{arch}_batchnorm_{op}_aot_{dtype}.instances.json"
DEFAULT_OUTPUT_DIR = _common.DEFAULT_OUTPUT_DIR
#: Known-bug exclusions of an engine: JSON list of ``{"label": ..., "reason": ...}``.
EXCLUDES = str(DEFAULT_OUTPUT_DIR / "{arch}_batchnorm_{op}_aot.excludes.json")
DEFAULT_ROCKE_ROOT = _cfg.DEFAULT_ROCKE_ROOT

_bind_rocke = _common.bind_rocke
read_excludes = _common.read_excludes


def read_rocke_catalog(op: str, arch: str = ARCH) -> list:
    """rocKE's own registered instances of ``(arch, op)``, as records (defaults filled), in
    the list's order (a set sorted by dtype and label). rocKE must already be bound."""
    from dispatch.batchnorm_instances import registered_instance_records

    return [dict(r) for r in registered_instance_records(arch, op)]


def catalog_header(arch: str, op: str) -> dict:
    """``llvm_flavor`` and ``abi_version`` the registered list declares."""
    from dispatch.batchnorm_instances import instance_list_path, load_instance_list

    lst = load_instance_list(instance_list_path(arch, op))
    return {"llvm_flavor": lst.llvm_flavor, "abi_version": lst.abi_version}


def check_flavor(arch: str, op: str) -> int:
    """0 when this process lowers the LLVM flavor the list is named for (and the adapter's
    target and the list agree on it); otherwise a message naming ``ROCKE_LLVM_FLAVOR``.
    """
    from rocke.core.lower_llvm import _resolve_llvm_flavor

    adapter = _cfg._adapter()
    wanted = catalog_header(arch, op)["llvm_flavor"]
    if wanted != adapter.TARGETS[arch].llvm_flavor:
        print(
            f"the {arch} {op} list names LLVM flavor {wanted}, the adapter packages "
            f"{adapter.TARGETS[arch].llvm_flavor}",
            file=sys.stderr,
        )
        return 1
    have = _resolve_llvm_flavor()
    if have != wanted:
        print(
            f"the catalog's instances are named for LLVM flavor {wanted}, this process "
            f"lowers {have}: rerun with ROCKE_LLVM_FLAVOR={wanted}",
            file=sys.stderr,
        )
        return 1
    return 0


def split_records(arch: str, op: str, records: list):
    """``(specs, problems)``: the specs of ``records`` and the reasons of the unsupported."""
    specs, problems = [], []
    for record in records:
        spec, reason = _cfg.instance_spec(arch, op, record)
        if spec is None:
            problems.append((record.get("label", "?"), reason))
        else:
            specs.append(spec)
    return specs, problems


def missing_helpers(specs: list) -> list:
    """Labels of the helper kernels the primaries of ``specs`` launch that are not listed."""
    adapter = _cfg._adapter()
    listed = {s.label for s in specs}
    need = {h.label for s in specs if not s.helper for h in adapter.helper_specs(s)}
    return sorted(need - listed)


def instance_document(
    arch: str, op: str, dtype: str, specs: list, header: dict
) -> dict:
    adapter = _cfg._adapter()
    # The catalog offers a split, NHWC or read-once kernel once per geometry rank.
    ordered = sorted(
        (s for s in adapter.batchnorm_aot_catalog(specs) if s.dtype == dtype),
        key=lambda s: (s.helper, s.label, s.geom_rank),
    )
    return {
        "engine": _cfg.product_engine(arch, op),
        "arch": arch,
        "op": op,
        "dtype": dtype,
        "llvm_flavor": header["llvm_flavor"],
        "abi_version": header["abi_version"],
        "source": f"rocke/library/dispatch/batchnorm_instances/{arch}_batchnorm_{op}.json",
        "instances": [adapter.spec_to_record(s) for s in ordered],
    }


def write_instances(path: Path, doc: dict) -> None:
    """The document with one instance per line, ``newline=""`` so the file is LF on every
    platform."""
    head = {k: v for k, v in doc.items() if k != "instances"}
    lines = ",\n".join(
        "  " + json.dumps(_sparse(r), separators=(",", ":")) for r in doc["instances"]
    )
    body = json.dumps(head, indent=1)[:-2]
    path.write_text(
        f'{body},\n "instances": [\n{lines}\n ]\n}}\n', encoding="utf-8", newline=""
    )


def _sparse(record: dict) -> dict:
    defaults = {"role": "main", "out_dtype": "same", "helper": 0}
    out = {}
    for key, value in record.items():
        if key in defaults and value == defaults[key]:
            continue
        if key not in _FIXED and value == 0:
            continue
        out[key] = value
    return out


_FIXED = ("label", "dtype", "kernel_family", "mode", "role", "out_dtype", "helper")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--rocke-root",
        type=Path,
        default=DEFAULT_ROCKE_ROOT,
        help="rocKE tree (platform/, library/); default: the in-repo tree.",
    )
    parser.add_argument(
        "--arch",
        default=ARCH,
        help="The engines' architecture, one of the adapter's TARGETS (default: %(default)s).",
    )
    parser.add_argument(
        "--op",
        choices=OPS,
        action="append",
        help="Only this operation's engine (repeatable; default: all three).",
    )
    parser.add_argument(
        "--excludes",
        type=Path,
        default=None,
        help="Known-bug exclusions, JSON [{label, reason}, ...] (default: "
        f"{EXCLUDES}; absent file means none).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Folder for the per-dtype lists ({INSTANCE_LIST}; default: %(default)s).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Write nothing; fail when a committed list differs from what would be written.",
    )
    args = parser.parse_args(argv)
    arch = args.arch
    _bind_rocke(args.rocke_root)
    _cfg.check_arch(parser, arch)
    failed = False
    stale = False
    # Every list is written only after every requested operation converted, so a failure
    # leaves all committed lists as they were.
    pending = []
    print(f"{'op':10s} {'dtype':6s} {'primary':>7s} {'helper':>6s}")
    for op in args.op or OPS:
        excludes_path = args.excludes or Path(EXCLUDES.format(arch=arch, op=op))
        excludes = read_excludes(excludes_path)
        records = read_rocke_catalog(op, arch)
        if excludes:
            listed = {r["label"] for r in records}
            unknown = sorted(set(excludes) - listed)
            if unknown:
                print(
                    f"{excludes_path}: exclude(s) not in the {op} catalog: {unknown}",
                    file=sys.stderr,
                )
                return 1
            for label, reason in excludes.items():
                print(f"excluded {label}: {reason}", file=sys.stderr)
            records = [r for r in records if r["label"] not in excludes]
        if check_flavor(arch, op):
            return 1
        specs, problems = split_records(arch, op, records)
        for label, reason in problems:
            print(f"unsupported instance {label}: {reason}", file=sys.stderr)
            failed = True
        for label in missing_helpers(specs):
            print(f"helper kernel not listed: {label}", file=sys.stderr)
            failed = True
        if failed:
            continue
        header = catalog_header(arch, op)
        for dtype in DTYPES:
            doc = instance_document(arch, op, dtype, specs, header)
            primary = sum(1 for r in doc["instances"] if not r["helper"])
            print(
                f"{op:10s} {dtype:6s} {primary:7d} {len(doc['instances']) - primary:6d}"
            )
            path = args.output_dir / INSTANCE_LIST.format(arch=arch, op=op, dtype=dtype)
            if args.check:
                import tempfile

                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp) / path.name
                    write_instances(tmp_path, doc)
                    if not path.exists() or path.read_text() != tmp_path.read_text():
                        print(f"{path} is out of date", file=sys.stderr)
                        stale = True
            else:
                pending.append((path, doc))
    if failed:
        print("unsupported catalog entries; nothing written", file=sys.stderr)
        return 1
    if stale:
        return 1
    for path, doc in pending:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_instances(path, doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
