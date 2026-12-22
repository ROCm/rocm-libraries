#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the generic label packs of a gfx950 conv AOT engine.

rocKE NHWC direct kernels the engines' specs do not describe (tap1d, small-C / small-K,
row-stream, pp; ``builders/common/convolution_direct_label.py``) are added next to the
engine's catalog without touching any existing descriptor (helpers in
``conv_label_kdp_common.py``): ``<bundle>_label_<dtype>.kdp.json``, single-launch
instances dispatched by the engine's main UDD, and ``<bundle>_label_rr_<dtype>.kdp.json``,
the two-launch rr instances (``wfmt``, ``conv``) dispatched by ``--rr-udd``. Each kernel's
``instance_id`` is its rocKE label, ``layout`` NHWC and ``kernel_family`` 3; the other KMD
fields hold the label's capabilities (ranking features) and placeholder values the
engine's ranker knows. Instances whose enrolled knob tuples collide carry an ordinal in
``--ordinal-field``. The packs go to the bundle's ``artifacts/`` (DVC content: run
``dvc add artifacts`` after), and a rerun keeps the ordinals and the order of
the instances those packs hold (``conv_label_kdp_common.Kept``; ``--renumber`` opts out).

    python tools/make_conv_direct_label_kdp.py --bundle "$DESC"/rocKE/gfx950_conv_fwd_aot \\
        --direction fwd --labels fwd_labels.txt --mirror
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

SOURCE = "builders/common/convolution_direct_label.py"
BUILDER = "build_gfx950_conv_direct_label_aot"
FIXED = {
    "direct_variant": "none",
    "pipeline": "direct",
    "epilogue": "direct",
    "atom": "none",
    "wave_size": 64,
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rocke-root", type=Path, default=_native.DEFAULT_ROCKE_ROOT)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--direction", choices=("fwd", "dgrad"), required=True)
    parser.add_argument("--labels", action="append", required=True)
    parser.add_argument("--mirror", action="store_true")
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
        help="write the packs here (default: the bundle's artifacts/)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="refuse a run that drops an instance a pack it rewrites holds now (it is "
        "otherwise only reported on stderr)",
    )
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--rr-udd",
        type=Path,
        default=None,
        help="the UDD of the two-launch rr pack (wfmt, conv); rr labels need it",
    )
    args = parser.parse_args(argv)

    _native.check_dvc_outputs(args.bundle)
    _common.bind_rocke(args.rocke_root)
    from builders.common import convolution_direct_label as lab
    from kernels.conv.kernel_identity import KernelIdentity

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

    # A kernel another pack family ships (fx, ig, the catalog) is served there: one
    # kernel never ships in two packs, whatever string names it.
    elsewhere = _native.shipped_hashes(
        args.bundle, KernelIdentity, lambda name: "_label_" in name
    )
    wanted = list(dict.fromkeys(_native.read_labels(args.labels)))
    if args.mirror:
        wanted = list(
            dict.fromkeys(x for w in wanted for x in (w, lab.mirror_label(w)))
        )
    dropped, entries = {}, []
    for label in sorted(wanted):
        why = lab.direct_label_reason(label)
        identity = None
        if why is None:
            identity = KernelIdentity.from_label(label)
            if identity.stable_hash() in elsewhere:
                why = f"shipped already in {elsewhere[identity.stable_hash()]}"
            elif args.direction not in lab.label_engines(identity):
                why = f"{identity.algorithm} runs in the {lab.label_engines(identity)} engine(s)"
        if why is not None:
            dropped[label] = why
            continue
        spec = lab.probe_spec(label)
        metadata = {
            **_native.ranking_fields(identity, spec),
            **FIXED,
            "layout": lab.LABEL_LAYOUT,
            "kernel_family": lab.KERNEL_FAMILY_DIRECT_LABEL,
        }
        metadata.update(dtype=identity.dtype_a, instance_id=label)
        metadata = _native.complete(
            {k: v for k, v in metadata.items() if k in kmd_names}, kmd
        )
        for name, allowed in bundle["vocab"].items():
            value = metadata.get(name)
            if isinstance(value, str) and any(value not in codes for codes in allowed):
                raise SystemExit(
                    f"{label}: {name}={value!r} is unknown to the engine's ranker"
                )
        entries.append(
            {
                "label": label,
                "metadata": metadata,
                "rr": identity.algorithm == lab.RR_ALGORITHM,
            }
        )

    def file_name(rr, dtype):
        return f"{bundle['name']}_label{'_rr' if rr else ''}_{dtype}.kdp.json"

    kept_packs = _native.Kept(
        [
            _native.pack_path(args.bundle, file_name(rr, dtype), args.out_dir)
            for rr in (False, True)
            for dtype in ("fp16", "bf16")
        ],
        args.ordinal_field,
        renumber=args.renumber,
    )
    entry_key = lambda e: e["label"]  # noqa: E731
    tuples = collections.defaultdict(list)
    for e in entries:
        # The engine's candidates share the graph's dtype: a tuple collides within one.
        tuples[
            tuple(e["metadata"][k] for k in _native.knob_names(ued, args.ordinal_field))
        ].append(e)
    # Every other pack of the bundle (flex runs, fx, ig, the catalog) counts: flex
    # metadata leaves most label knobs at their defaults, so two runs numbering alone
    # would hand out the same ordinals.
    own_names = {
        file_name(rr, dtype) for rr in (False, True) for dtype in ("fp16", "bf16")
    }
    taken, others = _native.bundle_tuples(
        args.bundle, kmd, ued, args.ordinal_field, lambda name: name in own_names
    )
    kept_packs.number(tuples, lambda e: e["metadata"], entry_key, taken)
    _native.check_unambiguous([e["metadata"] for e in entries], others, ued)

    kept_packs.check_lost(
        {
            file_name(rr, dtype): [
                entry_key(e)
                for e in entries
                if e["metadata"]["dtype"] == dtype and e["rr"] == rr
            ]
            for rr in (False, True)
            for dtype in ("fp16", "bf16")
        },
        args.strict,
    )
    written = {}
    if any(e["rr"] for e in entries) and args.rr_udd is None:
        parser.error("rr labels need --rr-udd")
    rr_udd = json.loads(args.rr_udd.read_text()) if args.rr_udd else None
    # The dgrad engine's rr formats the dgrad's own filter (the dg weight format).
    builders = {
        "wfmt": BUILDER + "_rr_wfmt" + ("_dg" if args.direction == "dgrad" else ""),
        "conv": BUILDER,
    }
    for dtype, rr in (("fp16", False), ("bf16", False), ("fp16", True), ("bf16", True)):
        mine = [e for e in entries if e["metadata"]["dtype"] == dtype and e["rr"] == rr]
        suffix = f"_label{'_rr' if rr else ''}_{dtype}"
        path = _native.pack_path(args.bundle, file_name(rr, dtype), args.out_dir)
        if not mine:
            if path.exists():
                path.unlink()
            continue
        mine = kept_packs.sorted(path.name, mine, entry_key)
        name = f"hipkernel:{bundle['name']}{suffix}"
        kernels = []
        for e in mine:
            md = e["metadata"]
            spec_dict = {k: md[k] for k in _native.SPEC_FIELDS}
            digest = hashlib.sha1(
                e["label"].encode(), usedforsecurity=False
            ).hexdigest()[:20]
            body = {
                "version": "1.1" if rr else "1.0",
                # a forward label in the dgrad bundle is also a kernel of the forward one
                "id": str(
                    uuid.uuid5(
                        _common.INSTANCE_UUID_NAMESPACE,
                        "label:"
                        + e["label"]
                        + (
                            "@dgrad"
                            if args.direction == "dgrad"
                            and e["label"].startswith("fwd-")
                            else ""
                        ),
                    )
                ),
                "name": f"{bundle['name']}{suffix}_{digest}",
            }
            if rr:
                body["sources"] = {
                    launch: {
                        "kind": "rocke",
                        "source": SOURCE,
                        "builder": builders[launch],
                        "spec": spec_dict,
                    }
                    for launch in lab.RR_LAUNCHES
                }
            else:
                body["kernel_source"] = {
                    "kind": "rocke",
                    "source": SOURCE,
                    "builder": BUILDER,
                    "spec": spec_dict,
                }
            body["metadata"] = md
            body["priority"] = 0
            kernels.append(body)
        kdp = {
            "version": "1.0",
            "id": str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, name)),
            "name": name,
            "matchers": [umd[0]["id"]],
            "engine": ued["id"],
            "dispatch": rr_udd["id"] if rr else bundle["udd"]["id"],
            "provenance": _native.contract(ued["id"], kmd),
            "kernelDescriptors": kernels,
            "arch": ["gfx950"],
        }
        _native.write_json(path, kdp)
        written[str(path)] = len(kernels)
    report = {
        "requested": len(wanted),
        "kept": len(entries),
        "kdps": written,
        "dropped": dropped,
    }
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "dropped"}))
    for label, why in dropped.items():
        print(f"  dropped {label}: {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
