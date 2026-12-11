#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Turn rocKE AOT batchnorm instances into a batchnorm AOT engine config.

One tool for every batchnorm engine of the rocKE adapter's ``TARGETS``
(``builders/common/batchnorm.py``): per architecture ``--arch`` and operation ``--op``
(``infer``, ``fwd_train``, ``bwd``), ``hipkernel:Gfx950BatchnormInferAot``,
``hipkernel:Gfx950BatchnormFwdTrainAot`` and ``hipkernel:Gfx950BatchnormBwdAot``.
The input is the per-dtype instance lists ``tools/enumerate_bn_aot_instances.py`` writes
(``configs/<arch>_batchnorm_<op>_aot_<dtype>.instances.json``); the output is a
packaged-dialect generator config, followed by a ``--stabilize-ids`` step. The YAML dumper,
variant layout and id derivation are the conv AOT tools' shared ones
(``conv_aot_common.py``), with each engine as its own product engine: kernel ids are
``uuid5(INSTANCE_UUID_NAMESPACE, instance_id)`` and the bundle names its own native
symbols.

Every instance is one rocKE kernel (an ``apply`` or ``reduce`` half of a two-launch kernel
included: the ``helper`` field says which kernels only another instance's plan launches).
The catalog is split into one pack per ``X`` dtype, each with one variant; a spec states all
its fields (they are all ints and strings), and the engine's knobs are the fields that tell
two kernels apart::

    python tools/make_bn_aot_config.py --arch "$ARCH" --op "$OP" --rocke-root "$ROCKE" \\
        --instances configs/"$ARCH"_batchnorm_"$OP"_aot_{fp16,bf16,fp32}.instances.json \\
        --output "$WORK"/bn_aot.yaml
    python generate.py --config "$WORK"/bn_aot.yaml --output-dir "$GENERATED" --force
    python tools/make_bn_aot_config.py --arch "$ARCH" --op "$OP" \\
        --stabilize-ids "$GENERATED"/<...>/*.kdp.json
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
import launch_surface  # noqa: E402
from codegen.models import EngineSpec  # noqa: E402

DEFAULT_ARCH = "gfx950"
#: The operations of the three engines.
OPS = ("infer", "fwd_train", "bwd")
#: The ``X`` dtypes the lists are split by.
DTYPES = ("fp16", "bf16", "fp32")
#: The rocKE adapter every kernel of every batchnorm bundle is built by.
ADAPTER_SOURCE = "builders/common/batchnorm.py"
#: The in-repo rocKE tree, the default ``--rocke-root``.
DEFAULT_ROCKE_ROOT = (
    launch_surface.find_repo_root(_HERE) / "dnn-providers/hip-kernel-provider/rocke"
)
#: The generator variant (kernel name) of every instance, after ``{arch}`` / ``{op}``;
#: ``{dtype}`` and ``{instance_id}`` are left for the generator.
VARIANT_NAME = "{arch}_batchnorm_{op}_aot_{dtype}_{instance_id}"

#: The KMD fields that hold strings; every other one is an int.
_STRING_FIELDS = (
    "dtype",
    "kernel_family",
    "mode",
    "role",
    "layout",
    "out_dtype",
    "instance_id",
)

_bind_rocke = _common.bind_rocke
engine_slug = _common.engine_slug
dump_config = _common.dump_config
INSTANCE_UUID_NAMESPACE = _common.INSTANCE_UUID_NAMESPACE


def _adapter():
    import builders.common.batchnorm as adapter

    return adapter


def arches() -> tuple:
    """The architectures with packaged batchnorm engines: the adapter's ``TARGETS``."""
    return tuple(_adapter().TARGETS)


def ops() -> tuple:
    return _adapter().OPS


def product_engine(arch: str = DEFAULT_ARCH, op: str = "infer") -> str:
    """The shipped engine of ``(arch, op)``: the adapter's ``TARGETS[arch].engines[op]``."""
    adapter = _adapter()
    if arch not in adapter.TARGETS or op not in adapter.OPS:
        raise ValueError(f"no packaged batchnorm engine for arch {arch!r}, op {op!r}")
    return adapter.TARGETS[arch].engine(op)


def product_native_namespace(arch: str = DEFAULT_ARCH, op: str = "infer") -> str:
    """The native-symbol namespace :func:`product_engine` registers."""
    return EngineSpec(name=product_engine(arch, op)).own_native_symbol_namespace


def adapter_builder(arch: str = DEFAULT_ARCH, op: str = "infer") -> str:
    """The adapter's typed builder of ``(arch, op)``, ``build_<arch>_batchnorm_<op>_aot``."""
    adapter = _adapter()
    product_engine(arch, op)
    name = f"build_{arch}_batchnorm_{op}_aot"
    if not callable(getattr(adapter, name, None)):
        raise ValueError(f"the adapter has no builder {name}")
    return name


def spec_class(arch: str, op: str):
    return _adapter().spec_class(op, arch)


def spec_order() -> tuple:
    """The descriptor spec order: every spec field (the KMD's required fields)."""
    return _adapter().SPEC_ORDER


def engine_knobs() -> tuple:
    """The UED knobs: every field that tunes or tells apart a kernel. Left out are the
    fields that only restate the problem the instance was matched to (``dtype``,
    ``layout``), the constants (``wave_size``) and ``instance_id``."""
    adapter = _adapter()
    return (
        "kernel_family",
        "mode",
        "role",
        "helper",
        "out_dtype",
    ) + tuple(adapter.GEOMETRY_FIELDS)


def kmd_fields() -> list:
    """The KMD of the engines: every spec field, required."""
    return [
        {"name": name, "type": "string" if name in _STRING_FIELDS else "int"}
        for name in spec_order()
    ]


def kernel_uuid(
    instance_id: str,
    engine_name: str | None = None,
    arch: str = DEFAULT_ARCH,
    op: str = "infer",
) -> str:
    """:func:`conv_aot_common.kernel_uuid` with the ``(arch, op)`` engine as the product."""
    product = product_engine(arch, op)
    return _common.kernel_uuid(instance_id, engine_name or product, product)


def stabilize_ids(
    kdp_path: Path,
    engine_name: str | None = None,
    arch: str = DEFAULT_ARCH,
    op: str = "infer",
) -> int:
    product = product_engine(arch, op)
    return _common.stabilize_ids(kdp_path, engine_name or product, product)


def read_instance_file(path: Path) -> dict:
    """One ``enumerate_bn_aot_instances.py`` list: its header and records."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    for key in (
        "engine",
        "arch",
        "op",
        "dtype",
        "llvm_flavor",
        "abi_version",
        "instances",
    ):
        if key not in doc:
            raise ValueError(f"{path}: missing {key!r}")
    return doc


def instance_spec(arch: str, op: str, record: dict):
    """``(spec, "")`` for a supported record -- an instance of the engine's spec class --
    else ``(None, reason)``."""
    adapter = _adapter()
    try:
        spec = adapter.spec_from_record(op, arch, record)
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    ok, reason = adapter.supports_batchnorm_aot(spec)
    return (spec, "") if ok else (None, reason)


def shard_name(spec) -> str:
    """The pack ``spec`` belongs to: its ``X`` dtype."""
    return spec.dtype


def build_config(
    specs: list,
    engine_name: str | None = None,
    authored_subpath: str = "",
) -> dict:
    """The generator config for ``specs`` (already validated, de-duplicated, all of one
    engine: one architecture, one operation).

    One pack per ``X`` dtype, one variant per pack stating every spec field. ``engine_name``
    (by default the engine's own product name) other than the product engine borrows its
    native symbols.
    """
    pairs = {(spec.ARCH, spec.OP) for spec in specs}
    if len(pairs) != 1:
        raise ValueError(f"one engine's catalog is one (arch, op), got {sorted(pairs)}")
    ((arch, op),) = pairs
    product, builder = product_engine(arch, op), adapter_builder(arch, op)
    engine_name = engine_name or product
    metadata = list(spec_order())
    shards: dict = {}
    for spec in specs:
        shards.setdefault(shard_name(spec), []).append(spec)
    packs = []
    for shard in sorted(shards):
        packs.append(
            {
                "name": shard,
                "arch": [arch],
                "kernel_defaults": {
                    "kind": "rocke",
                    "source": ADAPTER_SOURCE,
                    "builder": builder,
                },
                "variants": [
                    _common.variant(
                        VARIANT_NAME.replace("{arch}", arch).replace("{op}", op),
                        spec_order(),
                        shards[shard],
                    )
                ],
            }
        )
    engine = {
        "name": engine_name,
        "sdk_version": "1.3.0",
        "knobs": list(engine_knobs()),
        "heuristic": "native",
    }
    if engine_name != product:
        engine["native_symbols_from"] = product_native_namespace(arch, op)
    return {
        "dialect": "packaged",
        "authored_subpath": authored_subpath or f"rocKE/{engine_slug(engine_name)}",
        "engine": engine,
        "kmd_fields": kmd_fields(),
        "kernel_source_kind": "rocke",
        # The split partials, the statistics pre-pass results and the read-once exchange
        # words are sized per problem by the native handler's workspaceBytes.
        "workspace_policy": "derived",
        "graph_match": {"shape": "shared_shape", "discriminator": "none"},
        "specialization": {
            "metadata_fields": metadata,
            "matcher_only_fields": [],
            "bindings": {name: {"field": name} for name in metadata},
        },
        "packs": packs,
    }


def check_arch(parser: argparse.ArgumentParser, arch: str) -> None:
    """Refuse ``--arch`` through ``parser`` unless ``arch`` is one of :func:`arches`;
    rocKE must already be bound."""
    if arch not in arches():
        parser.error(
            f"argument --arch: invalid choice: {arch!r} "
            f"(choose from {', '.join(sorted(arches()))})"
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--rocke-root",
        type=Path,
        default=DEFAULT_ROCKE_ROOT,
        help="rocKE tree (platform/, library/; default: the in-repo tree).",
    )
    parser.add_argument(
        "--instances",
        type=Path,
        nargs="+",
        help="The engine's per-dtype instance lists, read as one catalog.",
    )
    parser.add_argument("--output", type=Path, help="Generator config to write.")
    parser.add_argument(
        "--arch",
        default=DEFAULT_ARCH,
        help="The engine's architecture, one of the adapter's TARGETS (default: %(default)s).",
    )
    parser.add_argument(
        "--op",
        required=True,
        choices=OPS,
        help="The engine's operation: inference, training forward or backward.",
    )
    parser.add_argument(
        "--engine-name",
        default=None,
        help="Engine the bundle declares, and whose kernel ids --stabilize-ids "
        "derives (default: the --arch --op engine).",
    )
    parser.add_argument(
        "--authored-subpath",
        default="",
        help="The bundle's authored subpath (default: rocKE/<engine slug>).",
    )
    parser.add_argument(
        "--stabilize-ids",
        type=Path,
        nargs="+",
        metavar="KDP",
        help="Rewrite each generated .kdp.json's kernel UUIDs from instance_id, then exit.",
    )
    args = parser.parse_args(argv)
    _bind_rocke(args.rocke_root)
    check_arch(parser, args.arch)
    args.engine_name = args.engine_name or product_engine(args.arch, args.op)

    if args.stabilize_ids:
        for kdp in args.stabilize_ids:
            count = stabilize_ids(kdp, args.engine_name, args.arch, args.op)
            print(f"{kdp}: stabilized {count} kernel id(s)")
        return 0
    if not (args.instances and args.output):
        parser.error("--instances and --output are required")

    specs, seen, rejected = [], set(), []
    for path in args.instances:
        doc = read_instance_file(path)
        if (doc["arch"], doc["op"]) != (args.arch, args.op):
            parser.error(f"{path} is a {doc['arch']} {doc['op']} list")
        for index, record in enumerate(doc["instances"]):
            spec, reason = instance_spec(args.arch, args.op, record)
            if spec is None:
                rejected.append((f"{path.name}[{index}]", reason))
            elif spec.instance_id not in seen:
                seen.add(spec.instance_id)
                specs.append(spec)
    specs.sort(key=lambda s: (s.dtype, s.label))
    for where, reason in rejected:
        print(f"unsupported instance {where}: {reason}", file=sys.stderr)
    if rejected:
        print(
            f"{len(rejected)} unsupported instance(s); nothing written", file=sys.stderr
        )
        return 1
    if not specs:
        print("no supported instances; nothing written", file=sys.stderr)
        return 1
    sources = ", ".join(path.name for path in args.instances)
    header = (
        f"# Generated by tools/make_bn_aot_config.py from {sources}; "
        "do not edit by hand.\n"
    )
    config = build_config(specs, args.engine_name, args.authored_subpath)
    args.output.write_text(header + dump_config(config), newline="")
    print(f"{len(specs)} instance(s) written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
