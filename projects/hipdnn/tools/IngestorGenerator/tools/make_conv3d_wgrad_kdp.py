#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the 3-D dense wgrad KDPs of the gfx950 wgrad AOT engine.

The catalog is ``LABELS`` of rocKE's ``builders/common/convolution_wgrad_3d.py``. Three
descriptor files go into the bundle's root (small, kept in git):
``<bundle>_3d_single.kdp.json`` (one launch storing dW) and ``<bundle>_3d_fold.kdp.json``
(the gradient kernel and the two slab folds), whose ``EVEN_LABELS`` have a file of their
own, ``<bundle>_3d_fold_even.kdp.json``. Every metadata field the engine's matcher
does not read is a ranking feature: the KMD default, or the label's knob of that name.

    python tools/make_conv3d_wgrad_kdp.py --rocke "$ROCKE" \\
        --bundle "$DESC"/rocKE/gfx950_conv_wgrad_aot
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common

SOURCE = "builders/common/convolution_wgrad_3d.py"
BUILDER = "build_gfx950_conv3d_wgrad_aot"
#: The instances' ordinals (`threads`) start past every one the label-carried 2-D packs use.
THREADS_BASE = 3000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True)
    ap.add_argument(
        "--rocke", required=True, help="rocke dir (library + platform/python)"
    )
    a = ap.parse_args()
    sys.path[:0] = [f"{a.rocke}/library", f"{a.rocke}/platform/python"]
    import builders.common.convolution_wgrad_3d as w3

    bundle = Path(a.bundle)
    load = lambda name: json.loads((bundle / name).read_text())  # noqa: E731
    kmd = load(f"{bundle.name}.kmd.json")
    engine = load(f"{bundle.name}.ued.json")["id"]
    matcher = load("kernel_dtype_matches_graph.umd.json")["id"]
    # A direct instance's metadata: the fields the 3-D instances leave at a neutral value.
    direct = json.loads(
        (bundle / "artifacts" / f"{bundle.name}_c2b_bf16.kdp.json").read_text()
    )["kernelDescriptors"][0]["metadata"]
    names = [f["name"] for f in kmd["fields"]]
    spec_fields = [f.name for f in dataclasses.fields(w3.Gfx950Conv3dWgradAotSpec)]
    packs: dict[str, list] = {"single": [], "fold": [], "fold_even": []}
    for ordinal, label in enumerate(w3.LABELS, 1):
        spec = w3.Gfx950Conv3dWgradAotSpec(label)
        ok, why = w3.supports_gfx950_conv3d_wgrad_aot(spec)
        if not ok:
            sys.exit(f"refused: {label}: {why}")
        kind = "fold" if spec.is_slab else "single"
        fields = dataclasses.asdict(spec)
        tiled = spec.tiled_spec()
        # The dataclass's knobs of the KMD's names, then the filter; the ordinal in
        # `threads` keeps every enrolled knob tuple of the engine apart.
        metadata = {}
        for name in names:
            value = direct.get(name, 0)
            if hasattr(tiled, name) and isinstance(getattr(tiled, name), (bool, int)):
                value = int(getattr(tiled, name))
            metadata[name] = value
        metadata.update(fields)
        metadata.update(
            direct_variant="direct_wgrad_tiled",
            filter_h=w3.FILTER[1],
            filter_w=w3.FILTER[2],
            pad_h=0,
            pad_w=0,
            cpg=0,
            kpg=0,
            threads=THREADS_BASE + ordinal,
        )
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
            "name": f"{bundle.name}_3d_{fields['dtype']}_{ident.hex[:20]}",
        }
        if kind == "single":
            kernel["kernel_source"] = launch(BUILDER)
        else:
            kernel["version"] = "1.1"
            kernel["sources"] = {
                "conv": launch(BUILDER),
                "fold2": launch(f"{BUILDER}_fold2"),
                "fold8": launch(f"{BUILDER}_fold8"),
            }
        if label in w3.EVEN_LABELS:
            kind = "fold_even"
        packs[kind].append({**kernel, "metadata": metadata, "priority": 0})
    for kind, kernels in packs.items():
        name = f"hipkernel:{bundle.name}_3d_{kind}"
        kdp = {
            "version": "1.0",
            "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name)),
            "name": name,
            "matchers": [matcher],
            "engine": engine,
            "dispatch": load(f"{bundle.name}_3d_{kind.removesuffix('_even')}.udd.json")[
                "id"
            ],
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
        path = bundle / f"{bundle.name}_3d_{kind}.kdp.json"
        path.write_text(json.dumps(kdp, indent=2) + "\n")
        print(path, len(kernels))


if __name__ == "__main__":
    main()
