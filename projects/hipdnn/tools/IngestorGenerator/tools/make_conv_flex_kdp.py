#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the flex packs of a gfx950 conv AOT engine.

rocKE's flattened-pixel MFMA direct conv (``direct_fwd_flex_mfma``, and its strided
dgrad form ``direct_dgrad_flex_mfma``) is an NHWC kernel; the engines run it on NCHW
graphs between their own NCHW transposes, as they run their NHWC kernels
(``packs/ConvFlexGeometry.hpp``). This tool adds such kernels next to the engine's
catalog without touching any existing descriptor, as
``make_conv_nchw_native_kdp.py`` does for the native-NCHW kernels (whose helpers it
reuses):

* ``<bundle>_nchw_flex_<dtype>.kdp.json``: single-launch instances, dispatched by
  the engine's main UDD;
* ``<bundle>_nchw_flex_split_c_<dtype>.kdp.json``: split-C forward instances
  (``sources`` ``conv`` and ``reduce``), dispatched by ``--split-c-udd``.

Each kernel's ``instance_id`` is its rocKE label, ``layout`` ``NCHW`` and
``kernel_family`` 3 (``KERNEL_FAMILY_FLEX``). The dgrad engine takes
``direct_dgrad_flex_mfma`` labels (split_c 1, ``wt``) and ``direct_fwd_flex_mfma``
labels with ``wt`` (the stride-1 dgrad as a forward over dY).

    python tools/make_conv_flex_kdp.py --bundle "$DESC"/rocKE/gfx950_conv_fwd_aot \\
        --direction fwd --labels flex_fwd_labels.txt \\
        --split-c-udd "$DESC"/rocKE/gfx950_conv_fwd_aot/gfx950_conv_fwd_aot_split_c.udd.json
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import uuid
from pathlib import Path

import conv_aot_common as _common
import make_conv_nchw_native_kdp as _native

SPLIT_C_ALGORITHM = "direct_fwd_flex_mfma"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rocke-root", type=Path, default=_native.DEFAULT_ROCKE_ROOT)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--direction", choices=("fwd", "dgrad"), required=True)
    parser.add_argument("--labels", action="append", required=True)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--split-c-udd", type=Path, default=None)
    parser.add_argument("--ordinal-field", default="block_q")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    _common.bind_rocke(args.rocke_root)
    from builders.common import convolution_nchw_native as native
    from kernels.conv.kernel_identity import KernelIdentity

    bundle = _native.load_bundle(args.bundle)
    kmd, ued = bundle["kmd"], bundle["ued"]
    kmd_names = {f["name"] for f in kmd["fields"]}
    kmd_types = {f["name"]: f["type"] for f in kmd["fields"]}
    if args.ordinal_field not in ued["knobs"] or kmd_types.get(args.ordinal_field) != "int":
        parser.error(f"--ordinal-field {args.ordinal_field} is not an int knob of the UED")
    umd = [u for u in bundle["umds"] if u.get("scope") == "kernel"]
    if len(umd) != 1:
        parser.error("the bundle must hold exactly one kernel-scope UMD")

    requested = _native.read_labels(args.labels)
    wanted = list(dict.fromkeys(requested))
    if args.mirror:
        wanted = list(dict.fromkeys(wanted + [native.mirror_label(x) for x in wanted]))
    dropped, kept = {}, []
    for label in wanted:
        why = native.nchw_native_label_reason(label)
        identity = KernelIdentity.from_label(label) if why is None else None
        if why is None and not native.is_flex_algorithm(identity.algorithm):
            why = f"{identity.algorithm} is not a flex family"
        if why is None:
            knobs = json.loads(identity.knobs) if identity.knobs else {}
            if args.direction == "fwd":
                if identity.direction != "direct_fwd" or knobs.get("wt"):
                    why = "the forward engine takes direct_fwd_flex_mfma without wt"
            elif identity.direction == "direct_dgrad":
                if not knobs.get("wt") or knobs.get("split_c", 1) != 1:
                    why = "the dgrad engine takes direct_dgrad_flex_mfma with wt, split_c 1"
            elif not knobs.get("wt") or knobs.get("split_c", 1) != 1:
                why = "the dgrad engine takes a forward flex kernel with wt, split_c 1"
        if why is None:
            kept.append((label, identity))
        else:
            dropped[label] = why
    kept.sort(key=lambda entry: entry[0])

    single, split = [], []
    tuples = collections.defaultdict(list)
    for label, identity in kept:
        spec = native.probe_spec(label)
        metadata = {**_native.ranking_fields(identity, spec), **_native.FIXED}
        metadata.update(
            dtype=identity.dtype_a,
            instance_id=label,
            kernel_family=native.KERNEL_FAMILY_FLEX,
        )
        metadata = _native.complete({k: v for k, v in metadata.items() if k in kmd_names}, kmd)
        for name, allowed in bundle["vocab"].items():
            value = metadata.get(name)
            if isinstance(value, str) and any(value not in codes for codes in allowed):
                raise SystemExit(f"{label}: {name}={value!r} is unknown to the engine's ranker")
        is_split = spec.split_c > 1 and identity.algorithm == SPLIT_C_ALGORITHM
        entry = {"identity": identity, "metadata": metadata, "split": is_split, "key": label}
        (split if is_split else single).append(entry)
        tuples[tuple(metadata[k] for k in ued["knobs"])].append(entry)
    for group in tuples.values():
        if len(group) > 1:
            for ordinal, entry in enumerate(group, start=1):
                entry["metadata"][args.ordinal_field] = ordinal
    every = single + split
    final = collections.Counter(tuple(e["metadata"][k] for k in ued["knobs"]) for e in every)
    if any(n > 1 for n in final.values()):
        raise SystemExit("knob tuples still collide after the ordinal")
    engine_id = ued["id"]
    split_udd = None
    if split:
        if args.split_c_udd is None:
            parser.error("split-C instances need --split-c-udd")
        split_udd = json.loads(args.split_c_udd.read_text())

    def source(builder, spec_dict):
        return {"kind": "rocke", "source": _native.NATIVE_SOURCE, "builder": builder, "spec": spec_dict}

    def descriptor(entry):
        md = entry["metadata"]
        label = entry["key"]
        spec_dict = {name: md[name] for name in _native.SPEC_FIELDS}
        digest = hashlib.sha1(label.encode()).hexdigest()[:20]
        body = {
            "version": "1.1" if entry["split"] else "1.0",
            "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, label)),
            "name": f"{bundle['name']}_nchw_flex_{md['dtype']}_{digest}",
        }
        if entry["split"]:
            body["sources"] = {
                "conv": source(_native.NATIVE_BUILDER, spec_dict),
                "reduce": source(_native.SPLIT_REDUCE_BUILDER, spec_dict),
            }
        else:
            body["kernel_source"] = source(_native.NATIVE_BUILDER, spec_dict)
        body["metadata"] = md
        body["priority"] = 0
        return body

    def write(suffix, entries, dispatch_id):
        path = args.bundle / f"{bundle['name']}{suffix}.kdp.json"
        if not entries:
            if path.exists():
                path.unlink()
            return
        name = f"hipkernel:{bundle['name']}{suffix}"
        kdp = {
            "version": "1.0",
            "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name)),
            "name": name,
            "matchers": [umd[0]["id"]],
            "engine": engine_id,
            "dispatch": dispatch_id,
            "provenance": _native.contract(engine_id, kmd),
            "kernelDescriptors": [descriptor(e) for e in entries],
            "arch": ["gfx950"],
        }
        with open(path, "w", newline="\n") as stream:
            json.dump(kdp, stream, indent=2)
            stream.write("\n")

    for dtype in ("fp16", "bf16"):
        of = lambda entries: [e for e in entries if e["metadata"]["dtype"] == dtype]  # noqa: E731
        write(f"_nchw_flex_{dtype}", of(single), bundle["udd"]["id"])
        write(f"_nchw_flex_split_c_{dtype}", of(split), split_udd["id"] if split_udd else None)

    report = {
        "requested": len(dict.fromkeys(requested)),
        "candidates": len(wanted),
        "entries": len(every),
        "single": len(single),
        "split_c": len(split),
        "families": dict(
            collections.Counter(f"{e['identity'].algorithm}/{e['identity'].dtype_a}" for e in every)
        ),
        "dropped": dropped,
        "ordinals": sum(1 for g in tuples.values() if len(g) > 1),
    }
    text = json.dumps(report, indent=2)
    if args.report:
        args.report.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
