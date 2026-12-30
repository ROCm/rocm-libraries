#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the native-NCDHW depthwise 3x3x3 descriptors of the gfx942 conv AOT engines.

The catalog is ``INSTANCES_GFX942`` of rocKE's ``builders/common/convolution3d_ncdhw_dw.py``.
``<bundle>_ncdhw_dw_fp16.kdp.json`` goes into each bundle's root (small, kept in git); the
packs share the matcher of their engine. The engines read the instance from its label; every
other metadata field is a ranking feature: the KMD default, or the filter's own value.

    python tools/make_conv3d_dw_ncdhw_kdp.py --rocke "$ROCKE" --descriptors "$DESC"/rocKE
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

ARCH = "gfx942"
SOURCE = "builders/common/convolution3d_ncdhw_dw.py"
BUILDER = "build_gfx950_conv3d_ncdhw_dw_aot"
#: Each engine's field that holds the instances' ordinals.
ORDINAL_FIELD = {"fwd": "block_q", "dgrad": "block_q", "wgrad": "q_tiles"}


def _uuid(name: str) -> str:
    return str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name))


def _kernel(bundle: str, direction: str, kmd: dict, spec, ordinal: int) -> dict:
    fields = dataclasses.asdict(spec)
    stride = spec.kernel_spec().problem.stride
    metadata = {
        f["name"]: f.get("default_value", 0 if f["type"] == "int" else "")
        for f in kmd["fields"]
    }
    metadata.update(
        fields,
        pipeline="direct",
        epilogue="direct",
        layout="NCHW",
        kernel_family=2,
        direct_variant="ncdhw_dw",
        filter_h=3,
        filter_w=3,
        stride_h=stride[1],
        stride_w=stride[2],
        pad_h=1,
        pad_w=1,
        dilation_h=1,
        dilation_w=1,
        cpg=1,
        kpg=1,
    )
    metadata[ORDINAL_FIELD[direction]] = ordinal
    return {
        "version": "1.0",
        "id": _uuid(f"{bundle}/{spec.instance_id}"),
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
    import builders.common.convolution3d_ncdhw_dw as dw

    for direction in ORDINAL_FIELD:
        bundle = Path(a.descriptors) / f"{ARCH}_conv_{direction}_aot"
        load = lambda name: json.loads((bundle / name).read_text())  # noqa: E731
        kmd = load(f"{bundle.name}.kmd.json")
        engine = load(f"{bundle.name}.ued.json")["id"]
        names = [f["name"] for f in kmd["fields"]]
        spec_fields = [f.name for f in dataclasses.fields(dw.Gfx950Conv3dDwAotSpec)]
        kernels = []
        for label in dw.INSTANCES_GFX942:
            spec = dw.Gfx950Conv3dDwAotSpec(label)
            if spec.kernel_spec().direction != direction:
                continue
            ok, why = dw.supports_gfx950_conv3d_ncdhw_dw_aot(spec, arch=ARCH)
            if not ok:
                sys.exit(f"refused: {label}: {why}")
            kernels.append(_kernel(bundle.name, direction, kmd, spec, len(kernels) + 1))
        name = f"hipkernel:{bundle.name}_ncdhw_dw_fp16"
        kdp = {
            "version": "1.0",
            "id": _uuid(name),
            "name": name,
            "matchers": [load("kernel_dtype_matches_graph.umd.json")["id"]],
            "engine": engine,
            "dispatch": load(f"{bundle.name}_ncdhw_dw.udd.json")["id"],
            "arch": [ARCH],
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
        path = bundle / f"{bundle.name}_ncdhw_dw_fp16.kdp.json"
        path.write_text(json.dumps(kdp, indent=2) + "\n")
        print(path, len(kernels))


if __name__ == "__main__":
    main()
