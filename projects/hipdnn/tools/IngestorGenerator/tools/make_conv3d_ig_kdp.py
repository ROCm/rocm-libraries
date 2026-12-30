#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the native-NCDHW implicit-GEMM descriptors of the gfx950 and gfx942 forward
and backward-data AOT engines.

The catalogs are ``INSTANCES`` (gfx942: ``INSTANCES_GFX942``) of rocKE's ``builders/common/convolution3d_ncdhw_ig.py``
(depth filters) and ``convolution3d_ncdhw_ig2.py`` (1x3x3).
``<bundle>_ncdhw_ig_fp16.kdp.json``, ``<bundle>_ncdhw_ig2_fp16.kdp.json`` and the
``.udd.json`` they share go into each bundle's root (small, kept in git). The metadata fields the engines' matchers do not read are ranking
features, at the depthwise 3-D instances' neutral values but for the tile.

    python tools/make_conv3d_ig_kdp.py --rocke "$ROCKE" --descriptors "$DESC"/rocKE
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

DISPATCH = "ncdhw_ig"
VARIANTS = ("ncdhw_ig", "ncdhw_ig2")
ARCHS = ("gfx950", "gfx942")
ENGINES = {"fwd": "ConvFwdAot", "dgrad": "ConvDgradAot"}


def _uuid(name: str) -> str:
    return str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name))


def _shape(variant: str, k) -> dict:
    """The tile's reduction, and the filter in the image plane."""
    if variant == "ncdhw_ig2":
        size, stride, tile_k = 3, k.stride, 9 * k.ck
    else:
        size, stride, tile_k = 1, 2 if k.s2 else 1, k.tile_k
    return {
        "tile_k": tile_k,
        "filter_h": size,
        "filter_w": size,
        "stride_h": stride,
        "stride_w": stride,
        "pad_h": size // 2,
        "pad_w": size // 2,
    }


def _kernel(bundle: str, variant: str, neutral: dict, spec, ordinal: int) -> dict:
    fields = dataclasses.asdict(spec)
    k = spec.kernel_spec()
    metadata = {
        **neutral,
        **fields,
        "direct_variant": variant,
        "tile_m": k.tile_m,
        "tile_n": k.tile_n,
        "warp_m": k.warp_m,
        "warp_n": k.warp_n,
        **_shape(variant, k),
        "block_q": ordinal,
    }
    return {
        "version": "1.0",
        "id": _uuid(
            spec.instance_id
            if bundle.startswith("gfx950")
            else f"{bundle}:{spec.instance_id}"
        ),
        "name": f"{bundle}_{spec.instance_id.replace('-', '_')}",
        "kernel_source": {
            "kind": "rocke",
            "source": f"builders/common/convolution3d_{variant}.py",
            "builder": f"build_gfx950_conv3d_{variant}_aot",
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
    from builders.common import convolution3d_ncdhw_ig as ig
    from builders.common import convolution3d_ncdhw_ig2 as ig2

    catalogs = {
        "ncdhw_ig": (
            {"gfx950": ig.INSTANCES, "gfx942": ig.INSTANCES_GFX942},
            ig.Gfx950Conv3dIgAotSpec,
            ig.supports_gfx950_conv3d_ncdhw_ig_aot,
        ),
        "ncdhw_ig2": (
            {"gfx950": ig2.INSTANCES, "gfx942": ig2.INSTANCES_GFX942},
            ig2.Gfx950Conv3dIg2AotSpec,
            ig2.supports_gfx950_conv3d_ncdhw_ig2_aot,
        ),
    }
    for arch, (direction, engine_name) in itertools.product(ARCHS, ENGINES.items()):
        bundle = Path(a.descriptors) / f"{arch}_conv_{direction}_aot"
        load = lambda name: json.loads((bundle / name).read_text())  # noqa: E731
        kmd = load(f"{bundle.name}.kmd.json")
        engine = load(f"{bundle.name}.ued.json")["id"]
        dw = f"gfx950_conv_{direction}_aot"
        neutral = load(f"../{dw}/{dw}_ncdhw_dw_fp16.kdp.json")["kernelDescriptors"][0][
            "metadata"
        ]
        names = [f["name"] for f in kmd["fields"]]
        dispatch = f"{bundle.name}_{DISPATCH}"
        udd = {
            "version": "1.0",
            "id": _uuid(f"hipkernel:{dispatch} dispatch"),
            "name": f"{arch.capitalize()}{engine_name} native-NCDHW implicit-GEMM dispatch",
            "dispatch_symbol": f"hipkernel.{bundle.name}.{DISPATCH}_dispatch",
        }
        documents = {f"{dispatch}.udd.json": udd}
        for variant in VARIANTS:
            instances, spec_type, supports = catalogs[variant]
            spec_fields = [f.name for f in dataclasses.fields(spec_type)]
            kernels = []
            for label in instances[arch]:
                spec = spec_type(label)
                if spec.kernel_spec().dgrad != (direction == "dgrad"):
                    continue
                ok, why = supports(spec, arch=arch)
                if not ok:
                    sys.exit(f"refused: {label}: {why}")
                kernels.append(
                    _kernel(bundle.name, variant, neutral, spec, len(kernels) + 1)
                )
            if not kernels:
                continue
            name = f"{bundle.name}_{variant}_fp16"
            documents[f"{name}.kdp.json"] = {
                "version": "1.0",
                "id": _uuid(f"hipkernel:{name}"),
                "name": f"hipkernel:{name}",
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
        for file, document in documents.items():
            path = bundle / file
            path.write_text(json.dumps(document, indent=2) + "\n")
            print(path, len(document.get("kernelDescriptors", ())))


if __name__ == "__main__":
    main()
