#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the native-NCDHW implicit-GEMM descriptors of the gfx950 forward and
backward-data AOT engines.

The catalog is ``INSTANCES`` of rocKE's ``builders/common/convolution3d_ncdhw_ig.py``.
``<bundle>_ncdhw_ig_fp16.kdp.json`` and its ``.udd.json`` go into each bundle's root
(small, kept in git). The metadata fields the engines' matchers do not read are ranking
features, at the depthwise 3-D instances' neutral values but for the tile.

    python tools/make_conv3d_ig_kdp.py --rocke "$ROCKE" --descriptors "$DESC"/rocKE
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

SOURCE = "builders/common/convolution3d_ncdhw_ig.py"
BUILDER = "build_gfx950_conv3d_ncdhw_ig_aot"
VARIANT = "ncdhw_ig"
ENGINES = {"fwd": "Gfx950ConvFwdAot", "dgrad": "Gfx950ConvDgradAot"}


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
        "filter_h": 1,
        "filter_w": 1,
        "stride_h": 2 if k.s2 else 1,
        "stride_w": 2 if k.s2 else 1,
        "pad_h": 0,
        "pad_w": 0,
        "block_q": ordinal,
    }
    return {
        "version": "1.0",
        "id": _uuid(spec.instance_id),
        "name": f"{bundle}_{spec.instance_id.replace('-', '_')}",
        "kernel_source": {
            "kind": "rocke",
            "source": SOURCE,
            "builder": BUILDER,
            "spec": fields,
        },
        "metadata": metadata,
        "priority": 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--descriptors", required=True, help="the rocKE descriptor directory"
    )
    ap.add_argument(
        "--rocke", required=True, help="rocke dir (library + platform/python)"
    )
    a = ap.parse_args()
    sys.path[:0] = [f"{a.rocke}/library", f"{a.rocke}/platform/python"]
    import builders.common.convolution3d_ncdhw_ig as ig

    for direction, engine_name in ENGINES.items():
        bundle = Path(a.descriptors) / f"gfx950_conv_{direction}_aot"
        load = lambda name: json.loads((bundle / name).read_text())  # noqa: E731
        kmd = load(f"{bundle.name}.kmd.json")
        engine = load(f"{bundle.name}.ued.json")["id"]
        neutral = load(f"{bundle.name}_ncdhw_dw_fp16.kdp.json")["kernelDescriptors"][0][
            "metadata"
        ]
        names = [f["name"] for f in kmd["fields"]]
        spec_fields = [f.name for f in dataclasses.fields(ig.Gfx950Conv3dIgAotSpec)]
        kernels = []
        for label in ig.INSTANCES:
            spec = ig.Gfx950Conv3dIgAotSpec(label)
            if spec.kernel_spec().dgrad != (direction == "dgrad"):
                continue
            ok, why = ig.supports_gfx950_conv3d_ncdhw_ig_aot(spec)
            if not ok:
                sys.exit(f"refused: {label}: {why}")
            kernels.append(_kernel(bundle.name, neutral, spec, len(kernels) + 1))
        name = f"hipkernel:{bundle.name}_ncdhw_ig_fp16"
        udd = {
            "version": "1.0",
            "id": _uuid(f"hipkernel:{bundle.name}_ncdhw_ig dispatch"),
            "name": f"{engine_name} native-NCDHW implicit-GEMM dispatch",
            "dispatch_symbol": f"hipkernel.{bundle.name}.ncdhw_ig_dispatch",
        }
        kdp = {
            "version": "1.0",
            "id": _uuid(name),
            "name": name,
            "matchers": [load("kernel_dtype_matches_graph.umd.json")["id"]],
            "engine": engine,
            "dispatch": udd["id"],
            "arch": ["gfx950"],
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
        for stem, document in (("", udd), ("_fp16", kdp)):
            kind = "udd" if document is udd else "kdp"
            path = bundle / f"{bundle.name}_ncdhw_ig{stem}.{kind}.json"
            path.write_text(json.dumps(document, indent=2) + "\n")
            print(path, len(document.get("kernelDescriptors", ())))


if __name__ == "__main__":
    main()
