#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the 3-D dense KDPs of the gfx950 forward and backward-data AOT engines.

The catalog is ``LABELS`` of rocKE's ``builders/common/convolution_dense_3d.py``. One
descriptor file per launch sequence goes into each bundle's root (small, kept in git):
``<bundle>_3d_dense_<plain|fold|stack>.kdp.json``, and the plain sequence's ``k1w``
cells in ``.._plain_k1w.kdp.json``. The metadata fields the engines'
matchers do not read are ranking features, at a neutral value but for the tile.

    python tools/make_conv3d_dense_kdp.py --rocke "$ROCKE" --descriptors "$DESC"/rocKE
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

SOURCE = "builders/common/convolution_dense_3d.py"
BUILDER = "build_gfx950_conv3d_dense_aot"
#: The instances' ordinals (`block_q`) start past every one another pack uses, which
#: keeps each enrolled knob tuple of an engine apart.
ORDINAL_BASE = 5000


def _kernel(bundle: Path, neutral: dict, spec, ordinal: int) -> dict:
    fields = dataclasses.asdict(spec)
    rr = spec.rr_spec()
    ident = uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, spec.instance_id)
    metadata = {
        **neutral,
        **fields,
        "filter_h": 3,
        "filter_w": 3,
        "pad_h": 0,
        "pad_w": 0,
        "block_h": rr.tp,
        "block_waves": 8,
        "block_q": ORDINAL_BASE + ordinal,
    }
    return {
        "version": "1.1",
        "id": str(ident),
        "name": f"{bundle.name}_3d_dense_{ident.hex[:20]}",
        "sources": {
            launch: {
                "kind": "rocke",
                "source": SOURCE,
                "builder": BUILDER + ("" if launch == "conv" else f"_{launch}"),
                "spec": fields,
            }
            for launch in spec.launches()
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
    import builders.common.convolution_dense_3d as d3

    for direction in d3.DIRECTIONS:
        bundle = Path(a.descriptors) / f"gfx950_conv_{direction}_aot"
        load = lambda name: json.loads((bundle / name).read_text())  # noqa: E731
        kmd = load(f"{bundle.name}.kmd.json")
        engine = load(f"{bundle.name}.ued.json")["id"]
        # A label-carried 2-D instance's metadata: neutral in every tile field.
        neutral = json.loads(
            (bundle / "artifacts" / f"{bundle.name}_label_rr_bf16.kdp.json").read_text()
        )["kernelDescriptors"][0]["metadata"]
        names = [f["name"] for f in kmd["fields"]]
        spec_fields = [f.name for f in dataclasses.fields(d3.Gfx950Conv3dDenseAotSpec)]
        packs: dict[str, list] = {}
        for ordinal, label in enumerate(d3.LABELS, 1):
            spec = d3.Gfx950Conv3dDenseAotSpec(label)
            if spec.parts()["direction"] != direction:
                continue
            ok, why = d3.supports_gfx950_conv3d_dense_aot(spec)
            if not ok:
                sys.exit(f"refused: {label}: {why}")
            launches = spec.launches()
            kind = next((k for k in ("fold", "stack") if k in launches), "plain")
            kind += "_k1w" if spec.parts().get("k1w") else ""
            packs.setdefault(kind, []).append(_kernel(bundle, neutral, spec, ordinal))
        for kind, kernels in packs.items():
            name = f"hipkernel:{bundle.name}_3d_dense_{kind}"
            kdp = {
                "version": "1.0",
                "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name)),
                "name": name,
                "matchers": [load("kernel_dtype_matches_graph.umd.json")["id"]],
                "engine": engine,
                "dispatch": load(
                    f"{bundle.name}_3d_dense_{kind.removesuffix('_k1w')}.udd.json"
                )["id"],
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
            path = bundle / f"{bundle.name}_3d_dense_{kind}.kdp.json"
            path.write_text(json.dumps(kdp, indent=2) + "\n")
            print(path, len(kernels))


if __name__ == "__main__":
    main()
