#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the 3-D implicit-GEMM KDP of the gfx950 forward AOT engine.

The catalog is ``LABELS`` of rocKE's ``builders/common/convolution_ig_3d.py``; the
descriptor file ``<bundle>_3d_ig.kdp.json`` goes into the bundle's root (small, kept in
git). The metadata fields the engine's matcher does not read are ranking features: the KMD
default, or the kernel spec's field of that name.

    python tools/make_conv3d_fixed_filter_ig_kdp.py --rocke "$ROCKE" \\
        --bundle "$DESC"/rocKE/gfx950_conv_fwd_aot
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

SOURCE = "builders/common/convolution_ig_3d.py"
BUILDER = "build_gfx950_conv3d_ig_aot"
#: The instances' ordinals (`block_q`) start past every one another pack uses, which
#: keeps each enrolled knob tuple of the engine apart.
ORDINAL_BASE = 6000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True)
    ap.add_argument(
        "--rocke", required=True, help="rocke dir (library + platform/python)"
    )
    a = ap.parse_args()
    sys.path[:0] = [f"{a.rocke}/library", f"{a.rocke}/platform/python"]
    import builders.common.convolution_ig_3d as ig

    bundle = Path(a.bundle)
    load = lambda name: json.loads((bundle / name).read_text())  # noqa: E731
    kmd = load(f"{bundle.name}.kmd.json")
    engine = load(f"{bundle.name}.ued.json")["id"]
    names = [f["name"] for f in kmd["fields"]]
    spec_fields = [f.name for f in dataclasses.fields(ig.Gfx950Conv3dIgAotSpec)]
    kernels = []
    for ordinal, label in enumerate(ig.LABELS, 1):
        spec = ig.Gfx950Conv3dIgAotSpec(label)
        ok, why = ig.supports_gfx950_conv3d_ig_aot(spec)
        if not ok:
            sys.exit(f"refused: {label}: {why}")
        fields = dataclasses.asdict(spec)
        igemm = spec.igemm_spec()
        metadata = {}
        for field in kmd["fields"]:
            value = getattr(igemm, field["name"], None)
            if isinstance(value, bool):
                value = int(value)
            if not isinstance(value, (int, str)):
                neutral = "" if field["type"] == "string" else 0
                value = field.get("default_value", neutral)
            metadata[field["name"]] = value
        metadata.update(fields)
        metadata["block_q"] = ORDINAL_BASE + ordinal
        ident = uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, f"3d:{label}")
        kernels.append(
            {
                "version": "1.0",
                "id": str(ident),
                "name": f"{bundle.name}_3d_ig_{ident.hex[:20]}",
                "kernel_source": {
                    "kind": "rocke",
                    "source": SOURCE,
                    "builder": BUILDER,
                    "spec": fields,
                },
                "metadata": metadata,
                "priority": 0,
            }
        )
    name = f"hipkernel:{bundle.name}_3d_ig"
    kdp = {
        "version": "1.0",
        "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name)),
        "name": name,
        "matchers": [load("kernel_dtype_matches_graph.umd.json")["id"]],
        "engine": engine,
        "dispatch": load(f"{bundle.name}_3d_ig.udd.json")["id"],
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
        "arch": ["gfx950"],
        "kernelDescriptors": kernels,
    }
    path = bundle / f"{bundle.name}_3d_ig.kdp.json"
    path.write_text(json.dumps(kdp, indent=2) + "\n")
    print(path, len(kernels))


if __name__ == "__main__":
    main()
