#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the three-channel NDHWC 3x3x3 KDPs of the gfx942 conv AOT engines.

The catalog is ``LABELS`` of rocKE's ``builders/common/convolution_few_channels_3d.py``.
Each bundle gets ``<bundle>_3d_few_channels.kdp.json`` in its root (small, kept in git); a
backward-weight kernel packages two launches, the gradient and the fold of its slabs.
Every metadata field the engine's matcher does not read is a ranking feature: at the KMD's
default, or for a categorical one a value the ranking model encodes.

    python tools/make_conv3d_few_channels_kdp.py --rocke "$ROCKE" \\
        --descriptors "$DESC"/rocKE
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

SOURCE = "builders/common/convolution_few_channels_3d.py"
BUILDER = "build_gfx942_conv3d_few_channels_aot"
#: The knob holding an instance's ordinal, which keeps each enrolled knob tuple of the
#: engine apart, and where the ordinals start: past every one another pack uses.
ORDINALS = {"fwd": "block_q", "dgrad": "block_q", "wgrad": "threads"}
ORDINAL_BASE = 9500
#: Values the engines' ranking models encode: a kernel they cannot score makes them rank the
#: whole catalog of a graph by priority.
CATEGORIES = {
    "fwd": {"pipeline": "mem", "epilogue": "cshuffle"},
    "dgrad": {"pipeline": "mem", "epilogue": "cshuffle"},
    "wgrad": {"pipeline": "mem", "epilogue": "default"},
}


def write_bundle(bundle: Path, direction: str, few) -> None:
    load = lambda name: json.loads((bundle / name).read_text())  # noqa: E731
    kmd = load(f"{bundle.name}.kmd.json")
    engine = load(f"{bundle.name}.ued.json")["id"]
    names = [f["name"] for f in kmd["fields"]]
    spec_type = few.Gfx942Conv3dFewChannelsAotSpec
    spec_fields = [f.name for f in dataclasses.fields(spec_type)]
    kernels = []
    for ordinal, label in enumerate(few.LABELS[direction], 1):
        spec = spec_type(label)
        ok, why = few.supports_gfx942_conv3d_few_channels_aot(spec)
        if not ok:
            sys.exit(f"refused: {label}: {why}")
        fields = dataclasses.asdict(spec)
        metadata = {
            f["name"]: f.get("default_value", "" if f["type"] == "string" else 0)
            for f in kmd["fields"]
        }
        metadata.update(CATEGORIES[direction])
        metadata.update(fields)
        metadata[ORDINALS[direction]] = ORDINAL_BASE + ordinal
        launch = lambda builder: {  # noqa: E731
            "kind": "rocke",
            "source": SOURCE,
            "builder": builder,
            "spec": fields,
        }
        ident = uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, f"3d:{label}")
        kernel = {
            "version": "1.0",
            "id": str(ident),
            "name": f"{bundle.name}_3d_few_channels_{ident.hex[:20]}",
        }
        if direction == "wgrad":
            kernel["version"] = "1.1"
            kernel["sources"] = {
                "conv": launch(BUILDER),
                "fold": launch(f"{BUILDER}_fold"),
            }
        else:
            kernel["kernel_source"] = launch(BUILDER)
        kernels.append({**kernel, "metadata": metadata, "priority": 0})
    name = f"hipkernel:{bundle.name}_3d_few_channels"
    kdp = {
        "version": "1.0",
        "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name)),
        "name": name,
        "matchers": [load("kernel_dtype_matches_graph.umd.json")["id"]],
        "engine": engine,
        "dispatch": load(f"{bundle.name}_3d_few_channels.udd.json")["id"],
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
        "arch": ["gfx942"],
        "kernelDescriptors": kernels,
    }
    path = bundle / f"{bundle.name}_3d_few_channels.kdp.json"
    path.write_text(json.dumps(kdp, indent=2) + "\n")
    print(path, len(kernels))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--descriptors", required=True, help="the directory of the engine bundles"
    )
    ap.add_argument(
        "--rocke", required=True, help="rocke dir (library + platform/python)"
    )
    a = ap.parse_args()
    sys.path[:0] = [f"{a.rocke}/library", f"{a.rocke}/platform/python"]
    import builders.common.convolution_few_channels_3d as few

    for direction in ORDINALS:
        write_bundle(
            Path(a.descriptors) / f"gfx942_conv_{direction}_aot", direction, few
        )


if __name__ == "__main__":
    main()
