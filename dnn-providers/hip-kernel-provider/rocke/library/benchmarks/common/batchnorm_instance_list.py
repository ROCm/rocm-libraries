# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Edit the batchnorm AOT instance lists.

A list (``dispatch/batchnorm_instances/<arch>_batchnorm_<op>.json``) holds one record per
compiled kernel of an engine: the primary kernels the engine serves problems with and the
helper kernels their plans launch (the ``reduce`` half of a two-launch kernel and, in the
backward engine, the training kernels of the statistics pre-pass). This tool names kernels
by their rocKE labels (the names the sweeps and the dispatcher use), adds the helpers a
primary needs by itself, and writes the list canonically (sorted, sparse records).

  labels LIST                 print the instances' labels
  new LIST --op OP [LABEL...] write a new list of the labelled kernels (+ their helpers);
                              --from FILE reads one label per line, '#' starting a comment
  add LIST [LABEL...]         add the labelled kernels (+ their helpers)
  check LIST                  report helper closure and canonical formatting
  format LIST                 rewrite LIST canonically; --check only reports whether it is

Examples:
  python batchnorm_instance_list.py new gfx950_batchnorm_infer.json --op infer --from labels.txt
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from builders.common import batchnorm as bn
from dispatch.batchnorm_instances import (
    DEFAULT_LLVM_FLAVORS,
    InstanceList,
    format_instance_list,
    load_instance_list,
)
from rocke.dispatch.families.batchnorm import BATCHNORM_ABI_VERSION

COMMENT = (
    "Batchnorm AOT instances registered for the hipkernel batchnorm engine of this list.",
    "",
    "One record per compiled kernel, a set sorted by (dtype, label): the kernels the engine",
    "serves problems with and the helper kernels (helper: 1) their plans launch.",
    "A record spells the fields of builders/common/batchnorm.py's spec that leave their",
    "defaults; its label is the kernel's rocKE name.",
    "",
    "The shipped AOT catalog (projects/hipdnn/tools/IngestorGenerator/configs/",
    "<arch>_batchnorm_<op>_aot_<dtype>.instances.json) is generated from this list, so an",
    "addition or removal is made here and propagated by the generator tools.",
    "",
    "Edit with library/benchmarks/common/batchnorm_instance_list.py (labels, new, add,",
    "check, format).",
)


def _labels(args: argparse.Namespace) -> list[str]:
    labels = list(args.label)
    if args.from_file:
        for line in Path(args.from_file).read_text(encoding="utf-8").splitlines():
            name = line.split("#", 1)[0].strip()
            if name:
                labels.append(name)
    if not labels:
        raise SystemExit("error: no labels given (LABEL... or --from FILE)")
    return labels


def _universe(op: str, arch: str) -> dict:
    return {s.label: s for s in bn.enumerate_specs(op, arch)}


def _with_helpers(specs: list) -> list:
    out, seen = [], set()
    for spec in specs:
        for s in (spec, *bn.helper_specs(spec)):
            if s.label not in seen:
                seen.add(s.label)
                out.append(s)
    return out


def _resolve(labels: list[str], op: str, arch: str) -> list:
    universe = _universe(op, arch)
    specs = []
    for label in labels:
        if label not in universe:
            raise SystemExit(f"error: {label} is not a {arch} {op} batchnorm kernel")
        specs.append(universe[label])
    return specs


def _list_of(arch: str, op: str, specs: list) -> InstanceList:
    records = tuple(bn.spec_to_record(s) for s in _with_helpers(specs))
    return InstanceList(
        arch=arch,
        op=op,
        llvm_flavor=DEFAULT_LLVM_FLAVORS[arch],
        abi_version=BATCHNORM_ABI_VERSION,
        comment=COMMENT,
        records=records,
    )


def _write(path: Path, lst: InstanceList) -> None:
    """Validate ``lst`` before ``path`` ever sees it (a broken list left on disk breaks
    every loader), then replace ``path``."""
    text = format_instance_list(lst)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        loaded = load_instance_list(tmp)
        for record in loaded.records:
            bn.spec_from_record(lst.op, lst.arch, record)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    print(f"{path}: {len(lst.records)} instances")


def _specs_of(lst: InstanceList) -> list:
    return [bn.spec_from_record(lst.op, lst.arch, r) for r in lst.records]


def _cmd_labels(args: argparse.Namespace) -> None:
    for record in load_instance_list(args.list).records:
        print(record["label"])


def _cmd_new(args: argparse.Namespace) -> None:
    if args.list.exists():
        raise SystemExit(f"error: {args.list} exists; use add")
    _write(
        args.list,
        _list_of(args.arch, args.op, _resolve(_labels(args), args.op, args.arch)),
    )


def _cmd_add(args: argparse.Namespace) -> None:
    lst = load_instance_list(args.list)
    have = _specs_of(lst)
    added = _resolve(_labels(args), lst.op, lst.arch)
    known = {s.label for s in have}
    for spec in added:
        if spec.label in known:
            raise SystemExit(f"error: {spec.label} is already listed")
    _write(args.list, _list_of(lst.arch, lst.op, have + added))


def _cmd_check(args: argparse.Namespace) -> None:
    lst = load_instance_list(args.list)
    specs = _specs_of(lst)
    labels = {s.label for s in specs}
    missing = sorted(
        {h.label for s in specs if not s.helper for h in bn.helper_specs(s)} - labels
    )
    if missing:
        raise SystemExit(f"error: helper(s) not listed: {missing[:5]} ({len(missing)})")
    if args.list.read_text(encoding="utf-8") != format_instance_list(lst):
        raise SystemExit(f"{args.list} is not canonically formatted")
    print(f"{args.list}: ok, {len(specs)} instances")


def _cmd_format(args: argparse.Namespace) -> None:
    lst = load_instance_list(args.list)
    text = format_instance_list(lst)
    if args.list.read_text(encoding="utf-8") == text:
        return
    if args.check:
        raise SystemExit(f"{args.list} is not canonically formatted")
    _write(args.list, lst)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("labels", help="print the instances' labels")
    p.add_argument("list", type=Path)
    p.set_defaults(run=_cmd_labels)
    for name, run, helptext in (
        ("add", _cmd_add, "add labelled kernels (and their helpers) to a list"),
        ("new", _cmd_new, "write a new list of labelled kernels (and their helpers)"),
    ):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("list", type=Path)
        p.add_argument("label", nargs="*")
        p.add_argument("--from", dest="from_file", help="file of labels")
        if name == "new":
            p.add_argument("--op", required=True, choices=bn.OPS)
            p.add_argument("--arch", default="gfx950", choices=sorted(bn.TARGETS))
        p.set_defaults(run=run)
    p = sub.add_parser("check", help="check helper closure and formatting")
    p.add_argument("list", type=Path)
    p.set_defaults(run=_cmd_check)
    p = sub.add_parser("format", help="rewrite a list canonically")
    p.add_argument("list", type=Path)
    p.add_argument("--check", action="store_true", help="only report")
    p.set_defaults(run=_cmd_format)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
