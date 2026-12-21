#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the flex packs of a gfx950 conv AOT engine.

rocKE's flattened-pixel MFMA direct conv (``direct_fwd_flex_mfma``, and its strided
dgrad form ``direct_dgrad_flex_mfma``) is an NHWC kernel; the engines run it on NCHW
graphs between their own NCHW transposes, as they run their NHWC kernels
(``packs/ConvFlexGeometry.hpp``). This tool adds such kernels next to the engine's
catalog without touching any existing descriptor, with the
helpers of ``conv_label_kdp_common.py``:

* ``<bundle>_nchw_flex_<dtype>.kdp.json``: single-launch instances, dispatched by
  the engine's main UDD;
* ``<bundle>_nchw_flex_split_c_<dtype>.kdp.json``: split-C forward instances
  (``sources`` ``conv`` and ``reduce``), dispatched by ``--split-c-udd``;
* ``<bundle>_nchw_flex_rtc[_split_c]_<dtype>.kdp.json`` (dgrad): instances that read the
  transposed filter (``sources`` ``transpose``, ``conv`` [, ``reduce``]).

The packs go to the bundle's ``artifacts/`` (DVC content; a pack the bundle already ships
is rewritten where it is), and a rerun keeps the ordinals and the order of the instances
those packs already hold (``conv_label_kdp_common.Kept``; ``--renumber`` opts out).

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
import conv_label_kdp_common as _native

TRANSPOSE_BUILDER = "build_gfx950_conv_nchw_native_aot_flex_transpose"
#: Fixed metadata of every flex instance, where the KMD has the field: placeholder
#: values the engine's other families also use (and its ranker knows).
FIXED = {
    "layout": "NCHW",
    "direct_variant": "none",
    "pipeline": "direct",
    "epilogue": "direct",
    "atom": "none",
    "wave_size": 64,
}
#: The pack kinds of one run, by file-name infix: single launch, then multi-launch.
KINDS = ("", "rtc", "split_c", "rtc_split_c")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rocke-root", type=Path, default=_native.DEFAULT_ROCKE_ROOT)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--direction", choices=("fwd", "dgrad"), required=True)
    parser.add_argument("--labels", action="append", required=True)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument(
        "--prep-flip-labels",
        action="append",
        default=[],
        help="dgrad engine: forward flex labels without wt and with split_c 1, shipped as "
        "single-launch kernels; the engine's merged prep launch makes the flipped filter "
        "they read (packs/ConvNchwTranspose.hpp)",
    )
    parser.add_argument("--split-c-udd", type=Path, default=None)
    parser.add_argument(
        "--udd",
        action="append",
        default=[],
        metavar="KIND=UDD",
        help="dispatch of a multi-launch pack: split_c, rtc (transpose, conv) or rtc_split_c",
    )
    parser.add_argument("--ordinal-field", default="block_q")
    parser.add_argument(
        "--renumber",
        action="store_true",
        help="number every instance afresh instead of keeping the ordinals and order "
        "of the packs this run rewrites",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="write the packs here (default: where the bundle ships them, else its artifacts/)",
    )
    parser.add_argument(
        "--suffix",
        default="_nchw_flex",
        help="file / name suffix of the written packs (a pack of NHWC-graph flex instances uses _nhwc_flex)",
    )
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    _common.bind_rocke(args.rocke_root)
    from builders.common import convolution_nchw_native as native
    from kernels.conv.kernel_identity import KernelIdentity

    _native.check_dvc_outputs(args.bundle)
    bundle = _native.load_bundle(args.bundle)
    kmd, ued = bundle["kmd"], bundle["ued"]
    kmd_names = {f["name"] for f in kmd["fields"]}
    kmd_types = {f["name"]: f["type"] for f in kmd["fields"]}
    if (
        args.ordinal_field not in ued["knobs"]
        or kmd_types.get(args.ordinal_field) != "int"
    ):
        parser.error(
            f"--ordinal-field {args.ordinal_field} is not an int knob of the UED"
        )
    umd = [u for u in bundle["umds"] if u.get("scope") == "kernel"]
    if len(umd) != 1:
        parser.error("the bundle must hold exactly one kernel-scope UMD")

    requested = _native.read_labels(args.labels)
    prep_flip = (
        set(_native.read_labels(args.prep_flip_labels))
        if args.prep_flip_labels
        else set()
    )
    requested = list(dict.fromkeys(list(requested) + sorted(prep_flip)))
    wanted = list(dict.fromkeys(requested))
    if args.mirror:
        wanted = list(dict.fromkeys(wanted + [native.mirror_label(x) for x in wanted]))
        # a prep-flip label's mirrored twin is a prep-flip single launch too
        prep_flip |= {native.mirror_label(x) for x in prep_flip}
    dropped, kept = {}, []
    for label in wanted:
        why = native.nchw_native_label_reason(label)
        identity = KernelIdentity.from_label(label) if why is None else None
        if why is None and not native.is_flex_algorithm(identity.algorithm):
            why = f"{identity.algorithm} is not a flex family"
        if why is None:
            knobs = json.loads(identity.knobs) if identity.knobs else {}
            if args.direction == "fwd":
                if (
                    identity.direction != "direct_fwd"
                    or knobs.get("wt")
                    or knobs.get("onchw")
                ):
                    why = "the forward engine takes direct_fwd_flex_mfma without wt or onchw"
            elif identity.direction not in ("direct_dgrad", "direct_fwd"):
                why = "the dgrad engine takes dgrad flex and forward flex kernels"
        if why is None:
            kept.append((label, identity))
        else:
            dropped[label] = why
    kept.sort(key=lambda entry: entry[0])

    single, split = [], []
    tuples = collections.defaultdict(list)
    for label, identity in kept:
        spec = native.probe_spec(label)
        metadata = {**_native.ranking_fields(identity, spec), **FIXED}
        metadata.update(
            dtype=identity.dtype_a,
            instance_id=label,
            kernel_family=native.KERNEL_FAMILY_FLEX,
        )
        metadata = _native.complete(
            {k: v for k, v in metadata.items() if k in kmd_names}, kmd
        )
        for name, allowed in bundle["vocab"].items():
            value = metadata.get(name)
            if isinstance(value, str) and any(value not in codes for codes in allowed):
                raise SystemExit(
                    f"{label}: {name}={value!r} is unknown to the engine's ranker"
                )
        knobs = json.loads(identity.knobs) if identity.knobs else {}
        is_split = spec.split_c > 1
        flip = label in prep_flip
        # The dgrad engine runs a kernel as prep-flip only when it is a single launch
        # (no sources): a split-C one would be planned as rtc and refused at prepare.
        if flip and (
            args.direction != "dgrad"
            or identity.direction != "direct_fwd"
            or knobs.get("wt")
            or is_split
        ):
            raise SystemExit(
                f"{label}: --prep-flip-labels takes forward flex labels without wt and "
                "with split_c 1, dgrad engine only"
            )
        rtc = args.direction == "dgrad" and not knobs.get("wt") and not flip
        launches = ()
        if rtc or is_split:
            launches = ("transpose",) * rtc + ("conv",) + ("reduce",) * is_split
        kind = "_".join(
            x for x in (("rtc" if rtc else ""), ("split_c" if is_split else "")) if x
        )
        # a forward label in the dgrad bundle (via forward) is also a kernel of the forward
        # bundle: its id must differ there
        key = (
            label
            if identity.direction == f"direct_{args.direction}"
            else f"{label}@dgrad"
        )
        entry = {
            "identity": identity,
            "metadata": metadata,
            "split": is_split,
            "key": key,
            "launches": launches,
            "kind": kind,
        }
        (split if kind else single).append(entry)
        # The engine's candidates share the graph's dtype: a tuple collides within one.
        tuples[
            (metadata["dtype"],)
            + tuple(metadata[k] for k in ued["knobs"] if k != args.ordinal_field)
        ].append(entry)

    def file_name(kind, dtype):
        return f"{bundle['name']}{args.suffix}{'_' + kind if kind else ''}_{dtype}.kdp.json"

    own = [
        _native.pack_path(args.bundle, file_name(kind, dtype), args.out_dir)
        for kind in KINDS
        for dtype in ("fp16", "bf16")
    ]
    kept_packs = _native.Kept(own, args.ordinal_field, renumber=args.renumber)
    entry_key = lambda e: e["metadata"]["instance_id"]  # noqa: E731
    kept_packs.number(tuples.values(), lambda e: e["metadata"], entry_key)
    every = single + split
    final = collections.Counter(
        (e["metadata"]["dtype"],) + tuple(e["metadata"][k] for k in ued["knobs"])
        for e in every
    )
    if any(n > 1 for n in final.values()):
        raise SystemExit("knob tuples still collide after the ordinal")
    engine_id = ued["id"]
    udds = {}
    for item in args.udd:
        name, _, path = item.partition("=")
        udds[name] = json.loads(Path(path).read_text())
    if args.split_c_udd is not None:
        udds.setdefault("split_c", json.loads(args.split_c_udd.read_text()))
    for kind in sorted({e["kind"] for e in split}):
        if kind not in udds:
            parser.error(f"{kind} instances need --udd {kind}=<udd>")

    def source(builder, spec_dict):
        return {
            "kind": "rocke",
            "source": _native.NATIVE_SOURCE,
            "builder": builder,
            "spec": spec_dict,
        }

    def descriptor(entry):
        md = entry["metadata"]
        label = entry["key"]
        spec_dict = {name: md[name] for name in _native.SPEC_FIELDS}
        digest = hashlib.sha1(label.encode(), usedforsecurity=False).hexdigest()[:20]
        body = {
            "version": "1.1" if entry["launches"] else "1.0",
            "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, label)),
            "name": f"{bundle['name']}{args.suffix}_{md['dtype']}_{digest}",
        }
        if entry["launches"]:
            builders = {
                "transpose": TRANSPOSE_BUILDER,
                "conv": _native.NATIVE_BUILDER,
                "reduce": _native.SPLIT_REDUCE_BUILDER,
            }
            body["sources"] = {
                x: source(builders[x], spec_dict) for x in entry["launches"]
            }
        else:
            body["kernel_source"] = source(_native.NATIVE_BUILDER, spec_dict)
        body["metadata"] = md
        body["priority"] = 0
        return body

    written = {}

    def write(kind, dtype, entries, dispatch_id):
        path = _native.pack_path(args.bundle, file_name(kind, dtype), args.out_dir)
        if not entries:
            if path.exists():
                path.unlink()
            return
        entries = kept_packs.sorted(path.name, entries, entry_key)
        name = f"hipkernel:{path.name.removesuffix('.kdp.json')}"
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
        _native.write_json(path, kdp)
        written[str(path)] = len(entries)

    for dtype in ("fp16", "bf16"):
        of = lambda entries: [
            e for e in entries if e["metadata"]["dtype"] == dtype
        ]  # noqa: E731
        write("", dtype, of(single), bundle["udd"]["id"])
        for kind in KINDS[1:]:
            entries = [e for e in of(split) if e["kind"] == kind]
            write(kind, dtype, entries, udds[kind]["id"] if entries else None)

    report = {
        "requested": len(dict.fromkeys(requested)),
        "candidates": len(wanted),
        "entries": len(every),
        "single": len(single),
        "split_c": len(split),
        "kdps": written,
        "families": dict(
            collections.Counter(
                f"{e['identity'].algorithm}/{e['identity'].dtype_a}" for e in every
            )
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
