#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the native-NCDHW implicit-GEMM descriptors of the gfx950 or the gfx942
backward-weight AOT engine.

The catalog is ``INSTANCES`` and ``INSTANCES_V2`` (gfx950) or ``INSTANCES_GFX942`` and
``INSTANCES_GFX942_V2`` of rocKE's ``builders/common/convolution3d_ncdhw_igw.py``; the
bundle's name picks it.
``<bundle>_ncdhw_igw_{single,split}[_v2]_fp16.kdp.json`` (one launch, or the gradient launch
and its fold) and the two kinds' ``.udd.json`` go into the bundle's root (small, kept in git). The
metadata fields the engine's matchers do not read are ranking features, at the depthwise
3-D instances' neutral values but for the tile.

    python tools/make_conv3d_igw_kdp.py --rocke "$ROCKE" \\
        --bundle "$DESC"/rocKE/gfx942_conv_wgrad_aot
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

SOURCE = "builders/common/convolution3d_ncdhw_igw.py"
BUILDER = "build_gfx950_conv3d_ncdhw_igw_aot"
VARIANT = "ncdhw_igw"
#: The instances' ordinals (`threads`) start past every one the other packs use.
THREADS_BASE = 5000


def _uuid(name: str) -> str:
    return str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name))


def _kernel(bundle: str, neutral: dict, spec, ordinal: int) -> dict:
    fields = dataclasses.asdict(spec)
    k = spec.kernel_spec()
    metadata = {
        **neutral,
        **fields,
        "direct_variant": VARIANT,
        "tile_m": k.tile_m,
        "tile_n": k.tile_n,
        "tile_k": k.tile_k,
        "warp_m": k.warp_m,
        "warp_n": k.warp_n,
        "filter_h": k.tr,
        "filter_w": k.tc,
        "stride_h": k.sr,
        "stride_w": k.sc,
        "pad_h": k.tr // 2,
        "pad_w": k.tc // 2,
        "cpg": 0,
        "kpg": 0,
        "threads": THREADS_BASE + ordinal,
    }
    launch = lambda builder: {  # noqa: E731
        "kind": "rocke",
        "source": SOURCE,
        "builder": builder,
        "spec": fields,
    }
    source = (
        {"sources": {"conv": launch(BUILDER), "fold": launch(f"{BUILDER}_fold")}}
        if k.split
        else {"kernel_source": launch(BUILDER)}
    )
    return {
        "version": "1.1" if k.split else "1.0",
        # Both catalogs may hold an instance; the gfx950 ids came first.
        "id": _uuid(
            spec.instance_id
            if bundle.startswith("gfx950")
            else f"{bundle} {spec.instance_id}"
        ),
        "name": f"{bundle}_{spec.instance_id.replace('-', '_')}",
        **source,
        "metadata": metadata,
        "priority": 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True)
    ap.add_argument(
        "--rocke", required=True, help="rocke dir (library + platform/python)"
    )
    a = ap.parse_args()
    sys.path[:0] = [f"{a.rocke}/library", f"{a.rocke}/platform/python"]
    import builders.common.convolution3d_ncdhw_igw as igw

    bundle = Path(a.bundle)
    load = lambda name: json.loads((bundle / name).read_text())  # noqa: E731
    kmd = load(f"{bundle.name}.kmd.json")
    engine = load(f"{bundle.name}.ued.json")["id"]
    arch, _, family = bundle.name.partition("_")
    # The gfx950 depthwise pack's values, and zeros for the fields only this engine has.
    like = json.loads(
        (
            bundle.parent
            / f"gfx950_{family}"
            / f"gfx950_{family}_ncdhw_dw_fp16.kdp.json"
        ).read_text()
    )["kernelDescriptors"][0]["metadata"]
    names = [f["name"] for f in kmd["fields"]]
    neutral = {
        f["name"]: like.get(f["name"], "" if f["type"] == "string" else 0)
        for f in kmd["fields"]
    }
    spec_fields = [f.name for f in dataclasses.fields(igw.Gfx950Conv3dIgwAotSpec)]
    catalog = {
        "gfx950": {"": igw.INSTANCES, "_v2": igw.INSTANCES_V2},
        "gfx942": {"": igw.INSTANCES_GFX942, "_v2": igw.INSTANCES_GFX942_V2},
    }[arch]
    packs: dict[tuple, list] = {
        (kind, version): [] for version in catalog for kind in ("single", "split")
    }
    labels = [(label, v) for v, instances in catalog.items() for label in instances]
    for ordinal, (label, version) in enumerate(labels, 1):
        spec = igw.Gfx950Conv3dIgwAotSpec(label)
        ok, why = igw.supports_gfx950_conv3d_ncdhw_igw_aot(spec, arch=arch)
        if not ok:
            sys.exit(f"refused: {label}: {why}")
        kind = "split" if spec.kernel_spec().split else "single"
        packs[kind, version].append(_kernel(bundle.name, neutral, spec, ordinal))
    for (kind, version), kernels in packs.items():
        if not kernels:
            continue
        name = f"hipkernel:{bundle.name}_ncdhw_igw_{kind}{version}_fp16"
        udd = {
            "version": "1.0",
            "id": _uuid(f"hipkernel:{bundle.name}_ncdhw_igw_{kind} dispatch"),
            "name": f"{arch.capitalize()}ConvWgradAot native-NCDHW implicit-GEMM {kind} dispatch",
            "dispatch_symbol": f"hipkernel.{bundle.name}.ncdhw_igw_{kind}_dispatch",
        }
        kdp = {
            "version": "1.0",
            "id": _uuid(name),
            "name": name,
            "matchers": [load("kernel_dtype_matches_graph.umd.json")["id"]],
            "engine": engine,
            "dispatch": udd["id"],
            "arch": [arch],
            "provenance": {
                "specialization_contract": {
                    "schema_version": 1,
                    "consumers": [
                        {
                            "engine_id": engine,
                            "kmd_id": kmd["id"],
                            "metadata_fields": spec_fields,
                            "matcher_only_fields": [
                                n for n in names if n not in spec_fields
                            ],
                            "bindings": {n: {"field": n} for n in spec_fields},
                            "vocabulary": {},
                        }
                    ],
                }
            },
            "kernelDescriptors": kernels,
        }
        for stem, document in (("", udd), (f"{version}_fp16", kdp)):
            suffix = "udd" if document is udd else "kdp"
            path = bundle / f"{bundle.name}_ncdhw_igw_{kind}{stem}.{suffix}.json"
            path.write_text(json.dumps(document, indent=2) + "\n")
            print(path, len(document.get("kernelDescriptors", ())))


if __name__ == "__main__":
    main()
