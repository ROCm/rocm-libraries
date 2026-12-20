#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Add rocKE direct conv instances to a gfx950 conv AOT engine's catalog.

The engines' own specs (``Gfx950Conv{Fwd,Dgrad,Wgrad}AotSpec``) already carry every
knob of their direct variants (depthwise std / spatial / tiled / col / win, grouped,
non-grouped and grouped-halo with split-C, depthwise and grouped dgrad, depthwise
wgrad); their shipped catalog holds a sample of each. This tool packages more of them
-- the labels a corpus row wins with -- next to the catalog, without touching any
existing descriptor:

* ``<bundle>_fx_<dtype>.kdp.json``: single-launch instances (and, for dgrad / wgrad,
  the weight-transform / fold helpers they launch, which the engine looks up in the
  pack the instance came from), dispatched by the engine's main UDD;
* ``<bundle>_fx_split_<dtype>.kdp.json`` (fwd): split-C non-grouped instances
  (``sources`` ``conv`` and ``reduce``), dispatched by the bundle's split-C UDD.

Each label goes through the engine's own catalog tool (``instance_spec`` of
``make_conv_{aot,dgrad_aot,wgrad_aot}_config.py``), so an instance is exactly what the
engine's catalog would hold for that identity; the builder is the engine's own. An
instance whose ``instance_id`` the bundle already ships is dropped. Kernel ids are
``uuid5("fx:" + instance_id)`` so a helper the bundle also ships keeps an id of its own.

    python tools/make_conv_direct_kdp.py --bundle "$DESC"/rocKE/gfx950_conv_fwd_aot \\
        --direction fwd --labels fx_fwd.txt --mirror --report fx_fwd.json
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import sys
import uuid
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import conv_aot_common as _common  # noqa: E402

DEFAULT_ROCKE_ROOT = (
    _HERE.parents[3] / "dnn-providers" / "hip-kernel-provider" / "rocke"
)
SOURCES = {
    "fwd": "builders/common/convolution_forward.py",
    "dgrad": "builders/common/convolution_backward_data.py",
    "wgrad": "builders/common/convolution_backward_filter.py",
}
FX_SOURCE = "builders/common/convolution_direct_label.py"
FX_BUILDERS = {
    "fwd": "build_gfx950_conv_fwd_aot_fx",
    "dgrad": "build_gfx950_conv_dgrad_aot_fx",
}
BUILDERS = {
    "fwd": "build_gfx950_conv_fwd_aot",
    "dgrad": "build_gfx950_conv_dgrad_aot",
    "wgrad": "build_gfx950_conv_wgrad_aot",
}


#: The capabilities a direct instance bakes (a graph matches them exactly).
CAPS = (
    "filter_h",
    "filter_w",
    "stride_h",
    "stride_w",
    "pad_h",
    "pad_w",
    "dilation_h",
    "dilation_w",
    "cpg",
    "kpg",
)
#: Direct variants whose launch reads block_q (fwd grouped; dgrad MFMA / fused / 4c).
ORDINAL_USERS = (
    "grouped",
    "grouped_dgrad_mfma",
    "dgrad_mfma_rtc",
    "grouped_dgrad_fused",
    "grouped_dgrad_4c",
    "mfma",
    "mfma_rtc",
    "fused",
    "4c",
)


def read_labels(paths):
    out = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            line = line.split("#")[0].strip()
            if line and line.split()[0] not in out:
                out.append(line.split()[0])
    return out


def mirror_label(label: str) -> str:
    for a, b in (("-fp16-", "-bf16-"), ("-bf16-", "-fp16-")):
        if a in label:
            return label.replace(a, b, 1)
    return label


def bundle_kdps(bundle: Path):
    for f in sorted(bundle.rglob("*.kdp.json")):
        if "_fx_" in f.name:
            continue
        yield f, json.loads(f.read_text())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rocke-root", type=Path, default=DEFAULT_ROCKE_ROOT)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--direction", choices=sorted(SOURCES), required=True)
    ap.add_argument("--labels", action="append", required=True)
    ap.add_argument(
        "--mirror", action="store_true", help="add the fp16<->bf16 twin of each label"
    )
    ap.add_argument("--out-dir", type=Path, default=None, help="default: the bundle")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args(argv)

    _common.bind_rocke(args.rocke_root)
    from kernels.conv.kernel_identity import KernelIdentity

    d = args.direction
    if d == "fwd":
        import make_conv_aot_config as cfg

        def with_helpers(ids):
            return ids

    elif d == "dgrad":
        import enumerate_conv_dgrad_aot_instances as enum
        import make_conv_dgrad_aot_config as cfg

        with_helpers = enum.with_helpers
    else:
        import enumerate_conv_wgrad_aot_instances as enum
        import make_conv_wgrad_aot_config as cfg

        with_helpers = enum.with_helpers

    bundle = args.bundle
    name = bundle.name
    shipped, keys_of, headers = set(), {}, {}
    ued = list(json.loads(next(bundle.glob("*.ued.json")).read_text())["knobs"])
    kmd_default = {
        f["name"]: f.get("default_value")
        for f in json.loads(next(bundle.glob("*.kmd.json")).read_text())["fields"]
    }
    tuples = set()
    same_spec = set()

    def enrolled(meta):
        """The enrolled knob tuple, with the baked capabilities: two kernels whose
        capabilities differ never serve one graph, so only equal ones can be ambiguous.
        """
        names = ["dtype", *ued, *CAPS]
        return tuple(meta.get(n, kmd_default.get(n)) for n in names)

    def spec_key(meta):
        """Every KMD field but instance_id (defaults filled): two instances equal here are
        one kernel, whatever LLVM flavor their identities name."""
        return tuple(
            sorted(
                (n, meta.get(n, v))
                for n, v in kmd_default.items()
                if n != "instance_id"
            )
        )

    for f, kdp in bundle_kdps(bundle):
        for k in kdp.get("kernelDescriptors", []):
            meta = k["metadata"]
            shipped.add(meta.get("instance_id"))
            tuples.add(enrolled(meta))
            same_spec.add(spec_key(meta))
            src = k.get("kernel_source") or next(
                iter(k.get("sources", {}).values()), None
            )
            if src is None or "spec" not in src or meta.get("layout", "NHWC") != "NHWC":
                continue
            variant = (
                meta.get("kernel_family"),
                meta.get("direct_variant"),
                "sources" in k,
            )
            keys_of.setdefault(variant, list(src["spec"]))
            headers.setdefault("split" if "sources" in k else "main", kdp)

    labels = read_labels(args.labels)
    if args.mirror:
        labels = list(
            dict.fromkeys(x for lab in labels for x in (lab, mirror_label(lab)))
        )
    dropped, identities = [], []
    for label in labels:
        try:
            identities.append(KernelIdentity.from_label(label).to_dict())
        except Exception as exc:  # noqa: BLE001 - reported
            dropped.append((label, f"parse: {exc}"[:200]))
    identities = with_helpers(identities)

    packs = collections.defaultdict(list)
    ordinal = 0
    seen = set()
    for ident in identities:
        label = KernelIdentity.from_dict(ident).label()
        spec, why = cfg.instance_spec(ident)
        if spec is None:
            dropped.append((label, why[:200]))
            continue
        is_helper = ident["direction"].endswith("_helper")
        if spec.instance_id in seen:
            continue
        seen.add(spec.instance_id)
        if spec.instance_id in shipped:
            # A helper the catalog ships is found there (the engines look a helper up
            # in any pack of the archive when the instance's own pack lacks it).
            if not is_helper:
                dropped.append((label, "shipped already"))
            continue
        full = {
            k: (int(v) if isinstance(v, bool) else v)
            for k, v in dataclasses.asdict(spec).items()
        }
        split = d == "fwd" and int(full.get("split_c", 1) or 1) > 1
        variant = (full.get("kernel_family"), full.get("direct_variant"), split)
        keys = keys_of.get(variant)
        if keys is None:
            order = cfg.spec_order(spec) if d != "wgrad" else None
            if order is None:
                dropped.append(
                    (
                        label,
                        f"no shipped instance of variant {variant} to copy the spec keys from",
                    )
                )
                continue
            keys = list(order)
        spec_out = {k: full[k] for k in keys if k in full}
        if not is_helper and spec_key(spec_out) in same_spec:
            dropped.append(
                (label, "shipped already (the same spec under another LLVM flavor)")
            )
            continue
        if not is_helper:
            tup = enrolled(spec_out)
            if tup in tuples:
                # Another instance (his or ours) enrolls the same knob tuple (they
                # differ only in baked capabilities): tag this one with an ordinal in
                # block_q, a knob its variant does not read; the engine resets it to 0
                # before decoding the instance.
                if (
                    d not in FX_BUILDERS
                    or full.get("block_q", 0) != 0
                    or full.get("direct_variant") in ORDINAL_USERS
                ):
                    dropped.append((label, "enrolled knob tuple taken"))
                    continue
                ordinal += 1
                spec_out["block_q"] = ordinal
                tup = enrolled(spec_out)
            tuples.add(tup)
        packs[(spec.dtype, split)].append((label, spec_out, is_helper))

    out_dir = args.out_dir or bundle
    report = {"dropped": dropped, "kdps": {}}
    for (dtype, split), entries in sorted(packs.items()):
        if all(h for _, _, h in entries):
            continue  # helpers only: nothing launches them
        kind = "split" if split else "main"
        head = headers[kind]
        kdp_name = f"hipkernel:{name}_fx{'_split' if split else ''}_{dtype}"
        out = {k: v for k, v in head.items() if k != "kernelDescriptors"}
        out["id"] = str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, kdp_name))
        out["name"] = kdp_name
        kernels = []
        for label, spec_out, _ in entries:
            iid = spec_out["instance_id"]
            tagged = (
                spec_out.get("block_q", 0) != 0
                and d in FX_BUILDERS
                and spec_out.get("direct_variant") not in ORDINAL_USERS
            )
            src_file, builder = (
                (FX_SOURCE, FX_BUILDERS[d]) if tagged else (SOURCES[d], BUILDERS[d])
            )
            kid = str(uuid.uuid5(_common.INSTANCE_UUID_NAMESPACE, "fx:" + iid))
            kname = f"{name}_fx_{dtype}_{iid}"
            if split:
                kernels.append(
                    {
                        "version": "1.1",
                        "id": kid,
                        "name": kname,
                        "sources": {
                            "conv": {
                                "kind": "rocke",
                                "source": src_file,
                                "builder": builder,
                                "spec": spec_out,
                            },
                            "reduce": {
                                "kind": "rocke",
                                "source": src_file,
                                "builder": builder + "_split_reduce",
                                "spec": spec_out,
                            },
                        },
                        "metadata": dict(spec_out),
                        "priority": 0,
                    }
                )
            else:
                kernels.append(
                    {
                        "version": "1.0",
                        "id": kid,
                        "name": kname,
                        "kernel_source": {
                            "kind": "rocke",
                            "source": src_file,
                            "builder": builder,
                            "spec": spec_out,
                        },
                        "metadata": dict(spec_out),
                        "priority": 0,
                    }
                )
        out["kernelDescriptors"] = kernels
        path = out_dir / f"{name}_fx{'_split' if split else ''}_{dtype}.kdp.json"
        path.write_text(json.dumps(out, indent=2) + "\n")
        report["kdps"][str(path)] = [label for label, _, _ in entries]
        print(
            f"{path.name}: {len(kernels)} kernels ({sum(h for _, _, h in entries)} helpers)"
        )
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + "\n")
    for label, why in dropped:
        print(f"  dropped {label}: {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
