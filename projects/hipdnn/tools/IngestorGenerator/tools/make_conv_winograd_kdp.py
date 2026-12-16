#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the Winograd packs of a gfx950 conv AOT engine.

rocKE's shape-generic Winograd pipeline (``builders/common/convolution_winograd_aot.py``)
runs as one multi-launch kernel per pipeline label: ``sources`` k1 / k2 / k3 / k4 (and
k2a for a split bf16 prescale), each built from the label by its own builder. The engines
run it on NHWC graphs as is and on NCHW graphs between their NCHW transposes
(``packs/ConvWinogradGeometry.hpp``). Existing descriptors stay untouched; this writes,
in ``--bundle``:

* ``<bundle>_nchw_wino_<dtype>.kdp.json`` (dispatch ``<bundle>_nchw_wino.udd.json``);
* ``<bundle>_nchw_wino_ps_<dtype>.kdp.json`` (dispatch ``<bundle>_nchw_wino_ps.udd.json``),

and the two UDDs. Each kernel's ``instance_id`` is the label, ``layout`` ``NCHW`` and
``kernel_family`` 4; the forward engine takes labels whose K1 reads a forward filter,
the dgrad engine those whose K1 reads the dgrad's own (``_dg``). ``--mirror`` adds the
other 16-bit I/O dtype's pipeline (``mirror_label``).

    python tools/make_conv_winograd_kdp.py --bundle "$DESC"/rocKE/gfx950_conv_fwd_aot \\
        --direction fwd --labels wino_labels.txt --mirror --allow-winograd

The gfx950 conv fwd and dgrad engines ship no Winograd instance; the tool refuses to write
into them unless ``--allow-winograd`` is given (a bundle of a separate Winograd engine).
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

SOURCE = "builders/common/convolution_winograd_aot.py"
BUILDER = "build_gfx950_conv_winograd_aot_{}"
DISPATCH = {"": "wino_dispatch", "_ps": "wino_ps_dispatch"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rocke-root", type=Path, default=_native.DEFAULT_ROCKE_ROOT)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--direction", choices=("fwd", "dgrad"), required=True)
    parser.add_argument("--labels", action="append", required=True)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--ordinal-field", default="block_q")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--allow-winograd",
        action="store_true",
        help="write the packs although the gfx950 conv fwd/dgrad engines no longer ship Winograd",
    )
    args = parser.parse_args(argv)
    if not args.allow_winograd:
        parser.error(
            "the gfx950 conv fwd/dgrad engines do not ship Winograd instances (its numerics "
            "differ from a direct convolution's); pass --allow-winograd for a separate engine"
        )

    _common.bind_rocke(args.rocke_root)
    from builders.common import convolution_winograd_aot as WA

    bundle = _native.load_bundle(args.bundle)
    kmd, ued = bundle["kmd"], bundle["ued"]
    kmd_names = {f["name"] for f in kmd["fields"]}
    kmd_types = {f["name"]: f["type"] for f in kmd["fields"]}
    if args.ordinal_field not in ued["knobs"] or kmd_types.get(args.ordinal_field) != "int":
        parser.error(f"--ordinal-field {args.ordinal_field} is not an int knob of the UED")
    umd = [u for u in bundle["umds"] if u.get("scope") == "kernel"]
    if len(umd) != 1:
        parser.error("the bundle must hold exactly one kernel-scope UMD")

    requested = []
    for path in args.labels:
        for line in Path(path).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                requested.append(WA.strip_label(line.split()[0]))
    wanted = list(dict.fromkeys(requested))
    if args.mirror:
        mirrors = [WA.mirror_label(x) for x in wanted]
        wanted = list(dict.fromkeys(wanted + [m for m in mirrors if m]))
    dropped, kept = {}, []
    for label in wanted:
        why = WA.label_reason(label)
        if why is None and WA.is_dgrad(label) != (args.direction == "dgrad"):
            why = f"K1 filter reader does not fit the {args.direction} engine"
        if why is None:
            kept.append(label)
        else:
            dropped[label] = why
    kept.sort()

    entries = []
    for label in kept:
        lab = WA.parse_label(label)
        metadata = dict(_native.FIXED)
        metadata.update(
            filter_h=3, filter_w=3, stride_h=1, stride_w=1,
            dtype=lab.io, instance_id=label, kernel_family=WA.KERNEL_FAMILY_WINOGRAD,
        )  # fmt: skip
        metadata = _native.complete({k: v for k, v in metadata.items() if k in kmd_names}, kmd)
        for name, allowed in bundle["vocab"].items():
            value = metadata.get(name)
            if isinstance(value, str) and any(value not in codes for codes in allowed):
                raise SystemExit(f"{label}: {name}={value!r} is unknown to the engine's ranker")
        entries.append({"label": label, "metadata": metadata, "ps": bool(lab.k2a)})
    tuples = collections.defaultdict(list)
    for e in entries:
        tuples[tuple(e["metadata"][k] for k in ued["knobs"])].append(e)
    for group in tuples.values():
        if len(group) > 1:
            for ordinal, e in enumerate(group, start=1):
                e["metadata"][args.ordinal_field] = ordinal
    final = collections.Counter(tuple(e["metadata"][k] for k in ued["knobs"]) for e in entries)
    if any(n > 1 for n in final.values()):
        raise SystemExit("knob tuples still collide after the ordinal")
    engine_id = ued["id"]

    udds = {}
    for suffix, symbol in DISPATCH.items():
        name = f"{bundle['name']}_nchw_wino{suffix}"
        udd = {
            "version": "1.0",
            "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, f"hipkernel:{name}.udd")),
            "name": f"{bundle['name']} Winograd{' split-prescale' if suffix else ''} dispatch",
            "dispatch_symbol": f"hipkernel.{bundle['name']}.{symbol}",
        }
        (args.bundle / f"{name}.udd.json").write_text(json.dumps(udd, indent=2) + "\n")
        udds[suffix] = udd["id"]

    def descriptor(e):
        md = e["metadata"]
        spec = {name: md[name] for name in _native.SPEC_FIELDS}
        digest = hashlib.sha1(e["label"].encode()).hexdigest()[:20]
        sources = {
            launch: {"kind": "rocke", "source": SOURCE, "builder": BUILDER.format(launch),
                     "spec": spec}  # fmt: skip
            for launch in WA.launches(e["label"])
        }
        return {
            "version": "1.1",
            "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, e["label"])),
            "name": f"{bundle['name']}_nchw_wino_{md['dtype']}_{digest}",
            "sources": sources,
            "metadata": md,
            "priority": 0,
        }

    for dtype in ("fp16", "bf16"):
        for suffix in DISPATCH:
            of = [e for e in entries if e["metadata"]["dtype"] == dtype and e["ps"] == bool(suffix)]
            path = args.bundle / f"{bundle['name']}_nchw_wino{suffix}_{dtype}.kdp.json"
            if not of:
                if path.exists():
                    path.unlink()
                continue
            name = f"hipkernel:{bundle['name']}_nchw_wino{suffix}_{dtype}"
            kdp = {
                "version": "1.0",
                "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name)),
                "name": name,
                "matchers": [umd[0]["id"]],
                "engine": engine_id,
                "dispatch": udds[suffix],
                "provenance": _native.contract(engine_id, kmd),
                "kernelDescriptors": [descriptor(e) for e in of],
                "arch": ["gfx950"],
            }
            with open(path, "w", newline="\n") as stream:
                json.dump(kdp, stream, indent=2)
                stream.write("\n")

    report = {
        "requested": len(dict.fromkeys(requested)),
        "candidates": len(wanted),
        "entries": len(entries),
        "split_prescale": sum(e["ps"] for e in entries),
        "by_dtype": dict(collections.Counter(e["metadata"]["dtype"] for e in entries)),
        "launches": sum(len(WA.launches(e["label"])) for e in entries),
        "dropped": dropped,
    }
    text = json.dumps(report, indent=2)
    if args.report:
        args.report.write_text(text + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "dropped"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
