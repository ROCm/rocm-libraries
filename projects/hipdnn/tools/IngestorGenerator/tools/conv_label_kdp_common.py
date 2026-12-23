#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Shared pieces of the label-carried conv KDP tools (``make_conv_flex_kdp.py``,
``make_conv_direct_label_kdp.py``, ``make_conv_implicit_label_kdp.py``,
``make_conv_direct_kdp.py``).

A label-carried instance names its rocKE kernel by the ``KernelIdentity`` label in
``instance_id``; its descriptor's other metadata fields are matcher-only (KMD defaults,
the identity's caps and the spec's resolved tiles as ranking features). The tools add
such instances next to a gfx950 conv AOT engine's catalog without touching any existing
descriptor; this module holds what they share: the bundle reader, the KMD completion,
the specialization contract and the ranking fields, and how a rerun keeps the packs it
rewrites stable:

* A pack is DVC content (``descriptors/README.md``): it is read from and written to
  the bundle's ``artifacts/`` (:func:`pack_path`); run ``dvc add artifacts`` after.
* Every instance of a pack the run rewrites keeps its ordinal and its place in that
  pack; an instance the pack does not hold yet comes after them, and where it needs an
  ordinal it takes one past every ordinal its knob tuple already uses
  (:class:`Kept`). ``--renumber`` numbers every instance afresh.
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

_GENERATOR_ROOT = Path(__file__).resolve().parent.parent
if str(_GENERATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(_GENERATOR_ROOT))

from codegen.prior_ids import dvc_dir_md5 as dir_md5  # noqa: E402

#: rocKE in this checkout (tools/ -> repository root -> dnn-providers).
DEFAULT_ROCKE_ROOT = (
    Path(__file__).resolve().parents[5]
    / "dnn-providers"
    / "hip-kernel-provider"
    / "rocke"
)
#: The builder module of the native-NCHW and flex instances, and its builders.
NATIVE_SOURCE = "builders/common/convolution_nchw_native.py"
NATIVE_BUILDER = "build_gfx950_conv_nchw_native_aot"
SPLIT_REDUCE_BUILDER = "build_gfx950_conv_nchw_native_aot_split_reduce"
#: The spec fields the builders read (Gfx950ConvNchwNativeAotSpec and the label
#: specs), bound to the KMD fields of the same name; every other KMD field is
#: matcher-only.
SPEC_FIELDS = ("instance_id", "dtype", "wave_size", "layout", "kernel_family")


def ranking_fields(identity, spec) -> dict:
    """KMD values of the identity's caps and of the spec's resolved tiles (by meaning)."""
    fields = {
        "filter_h": identity.filter_h,
        "filter_w": identity.filter_w,
        "stride_h": identity.stride_h,
        "stride_w": identity.stride_w,
        "pad_h": identity.pad_h,
        "pad_w": identity.pad_w,
        "dilation_h": identity.dilation_h,
        "dilation_w": identity.dilation_w,
        "cpg": identity.cpg,
        "kpg": identity.kpg,
    }
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    fields["grouped"] = int(bool(knobs.get("grouped") or knobs.get("grp")))
    for kmd_name, spec_names in (
        ("tile_h", ("tile_i", "tile_h")),
        ("tile_w", ("tile_j", "tile_w")),
        ("tile_k_out", ("tile_k",)),
        ("ck", ("ck",)),
        ("waves_m", ("waves_m",)),
        ("waves_n", ("waves_n",)),
        ("split_c", ("split_c",)),
        ("waves_per_eu", ("waves_per_eu",)),
    ):
        for name in spec_names:
            value = getattr(spec, name, None)
            if isinstance(value, (int, bool)):
                fields[kmd_name] = int(value)
                break
    return fields


def instance_hash(instance_id, identity_cls) -> str:
    """The stable hash an ``instance_id`` names: the id itself when it is a hash (the
    catalog and fx packs), the hash of the identity when it is a rocKE label (the label
    and ig packs). Packs keyed differently still compare like with like."""
    try:
        return identity_cls.from_label(instance_id).stable_hash()
    except (ValueError, KeyError, TypeError, AttributeError):
        return instance_id  # not a label: already a hash


def shipped_hashes(bundle: Path, identity_cls, skip) -> dict:
    """``{stable hash: pack name}`` of every instance of the bundle's packs but those
    whose file name ``skip`` accepts."""
    out = {}
    for path in sorted(bundle.rglob("*.kdp.json")):
        if skip(path.name):
            continue
        for desc in json.loads(path.read_text()).get("kernelDescriptors", []):
            iid = desc["metadata"].get("instance_id")
            if iid is not None:
                out.setdefault(instance_hash(iid, identity_cls), path.name)
    return out


def read_labels(paths) -> list:
    labels = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                labels.append(line.split()[0])
    return labels


def load_bundle(bundle: Path) -> dict:
    name = bundle.name

    def read(suffix):
        path = bundle / f"{name}{suffix}"
        if not path.is_file():
            raise SystemExit(
                f"{path} not found: the bundle folder must be named after its "
                f"descriptors ({name}{suffix}); was it renamed?"
            )
        return json.loads(path.read_text())

    out = {
        "name": name,
        "kmd": read(".kmd.json"),
        "ued": read(".ued.json"),
        "udd": read(".udd.json"),
    }
    umds = sorted(bundle.glob("*.umd.json"))
    out["umds"] = [json.loads(p.read_text()) for p in umds]
    vocab = {}
    for model in sorted(bundle.glob("heuristics/**/heuristic.uhd.json")):
        for key, codes in (
            json.loads(model.read_text()).get("categorical_encoding", {}).items()
        ):
            vocab.setdefault(key.removeprefix("$kernel."), []).append(set(codes))
    out["vocab"] = vocab
    return out


def complete(metadata: dict, kmd: dict) -> dict:
    """``metadata`` over every KMD field, in KMD order; a missing field takes its default."""
    out = {}
    for field in kmd["fields"]:
        name = field["name"]
        if name in metadata:
            out[name] = metadata[name]
        elif "default_value" in field:
            out[name] = field["default_value"]
        else:
            out[name] = "" if field["type"] == "string" else 0
    return out


def contract(engine_id: str, kmd: dict) -> dict:
    names = [f["name"] for f in kmd["fields"]]
    bound = [n for n in names if n in SPEC_FIELDS]
    return {
        "specialization_contract": {
            "schema_version": 1,
            "consumers": [
                {
                    "engine_id": engine_id,
                    "kmd_id": kmd["id"],
                    "metadata_fields": bound,
                    "matcher_only_fields": [n for n in names if n not in SPEC_FIELDS],
                    "bindings": {n: {"field": n} for n in bound},
                    "vocabulary": {},
                }
            ],
        }
    }


#: The bundle's DVC output the tools write their packs into.
ARTIFACTS = "artifacts"
#: The capabilities a direct instance bakes (a graph matches them exactly): two kernels
#: whose capabilities differ never serve one graph, so only equal ones can be ambiguous.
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


def knob_names(ued: dict, ordinal_field: str):
    """``(dtype, the UED's knobs but the ordinal)``: the tuple an ordinal disambiguates."""
    return ("dtype", *[k for k in ued["knobs"] if k != ordinal_field])


def enrolled_tuple(meta: dict, ued: dict, default: dict | None = None) -> tuple:
    """The whole enrolled tuple of one descriptor's metadata: dtype, the UED knobs and
    the baked capabilities (``CAPS``). Two kernels whose capabilities differ never serve
    one graph, so only equal tuples can be ambiguous. A missing field takes ``default``'s
    value (the KMD defaults) when given."""
    default = default or {}
    return tuple(meta.get(n, default.get(n)) for n in ("dtype", *ued["knobs"], *CAPS))


def bundle_tuples(bundle: Path, kmd: dict, ued: dict, ordinal_field: str, skip):
    """What the bundle's packs but those whose file name ``skip`` accepts enroll.

    ``taken``: ``{knob tuple (the ordinal aside): ordinals in use}`` and ``full``: a
    Counter of the whole enrolled tuple, capabilities included. Every pack counts (the
    flex runs of the other suffixes, the label, fx and ig packs, the catalog): two
    runs into one bundle must not number the same tuple alike. A missing field takes the
    KMD default."""
    default = {f["name"]: f.get("default_value") for f in kmd["fields"]}
    base_names = knob_names(ued, ordinal_field)
    taken, full = {}, collections.Counter()
    for path in sorted(Path(bundle).rglob("*.kdp.json")):
        if skip(path.name):
            continue
        for desc in json.loads(path.read_text()).get("kernelDescriptors", []):
            meta = desc["metadata"]
            get = lambda n: meta.get(n, default.get(n))  # noqa: E731
            ordinal = get(ordinal_field)
            taken.setdefault(tuple(get(n) for n in base_names), set()).add(
                ordinal if isinstance(ordinal, int) else 0
            )
            full[enrolled_tuple(meta, ued, default)] += 1
    return taken, full


def check_unambiguous(entries, others, ued: dict) -> None:
    """Refuse entries (metadata dicts) whose whole enrolled tuple, capabilities included,
    another entry of the run or of ``others`` (``bundle_tuples``' ``full``) also holds.
    """
    mine = collections.Counter(enrolled_tuple(m, ued) for m in entries)
    clash = [t for t, n in mine.items() if n + others.get(t, 0) > 1]
    if clash:
        raise SystemExit(
            f"knob tuples still collide after the ordinal ({len(clash)} tuple(s), "
            "within this run or with another pack of the bundle)"
        )


def check_dvc_outputs(bundle: Path) -> None:
    """Refuse a bundle whose DVC outputs (artifacts/, heuristics/) are not pulled.

    Without a ``dvc pull`` the directories are missing or partial: the checks against
    the bundle's catalog and its ranker vocabulary would see nothing, and a following
    ``dvc add artifacts`` would drop the committed catalogs. A directory with every
    file but other content (a stale pull) is refused when it is not a tool output
    (heuristics/); ``artifacts/`` is what the tools write, so there it only warns (an
    earlier run's packs are expected until ``dvc add artifacts``)."""
    for meta in sorted(Path(bundle).glob("*.dvc")):
        text = meta.read_text()
        path = re.search(r"^\s*path:\s*(\S+)\s*$", text, re.M)
        nfiles = re.search(r"^\s*nfiles:\s*(\d+)\s*$", text, re.M)
        md5 = re.search(r"^[\s-]*md5:\s*([0-9a-f]+)\.dir\s*$", text, re.M)
        if path is None or nfiles is None:
            continue  # a single-file output
        out = Path(bundle) / path.group(1)
        found = sum(1 for f in out.rglob("*") if f.is_file()) if out.is_dir() else -1
        if found < int(nfiles.group(1)):
            raise SystemExit(
                f"{out} is not pulled ({meta.name} records {nfiles.group(1)} files, "
                f"found {max(found, 0)}): run `dvc pull -r ingestor` first"
            )
        if md5 is not None and dir_md5(out) != md5.group(1):
            if path.group(1) == ARTIFACTS:
                print(
                    f"warning: {out} differs from {meta.name} (a stale pull, or packs "
                    "an earlier run wrote: check `dvc status`)",
                    file=sys.stderr,
                )
            else:
                raise SystemExit(
                    f"{out} differs from {meta.name} (a stale or edited pull): run "
                    "`dvc checkout` / `dvc pull -r ingestor` first"
                )


def pack_path(bundle: Path, file_name: str, out_dir: Path | None = None) -> Path:
    """Where a run writes the pack ``file_name``: ``out_dir`` when given, else the
    bundle's ``artifacts/``, where it ships its packs."""
    return (
        Path(out_dir if out_dir is not None else Path(bundle) / ARTIFACTS) / file_name
    )


def write_json(path: Path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n") as stream:
        json.dump(document, stream, indent=2)
        stream.write("\n")


class Kept:
    """What a rerun keeps of the packs it rewrites: each instance's ordinal and its
    place in its pack, keyed by ``key(descriptor)`` (``metadata.instance_id`` by
    default). Empty with ``renumber``, or when no such pack exists yet."""

    def __init__(self, paths, ordinal_field: str, renumber: bool = False, key=None):
        self.ordinal_field = ordinal_field
        self.key = key or (lambda desc: desc["metadata"].get("instance_id"))
        self.ordinals = {}
        self.order = {}
        #: the instances each existing pack holds now (kept even with ``renumber``)
        self.before = {}
        for path in paths:
            path = Path(path)
            if not path.exists():
                continue
            descs = json.loads(path.read_text()).get("kernelDescriptors", [])
            self.before[path.name] = [self.key(d) for d in descs]
            if renumber:
                continue
            self.order[path.name] = {self.key(d): i for i, d in enumerate(descs)}
            for d in descs:
                value = d["metadata"].get(ordinal_field)
                if value is not None:
                    self.ordinals.setdefault(self.key(d), value)

    def check_lost(self, new: dict, strict: bool = False) -> list:
        """The instances the packs this run rewrites hold now and the run no longer
        writes (``new``: ``{pack file name: keys}``; a pack missing from it is removed).
        They are reported on stderr; with ``strict`` the run stops (call this before
        writing anything)."""
        now = {name: set(keys) for name, keys in new.items()}
        lost = [
            f"{name}: {key}"
            for name, keys in self.before.items()
            for key in keys
            if key not in now.get(name, ())
        ]
        if lost:
            shown = "\n  ".join(lost[:20]) + (
                f"\n  ... {len(lost) - 20} more" if len(lost) > 20 else ""
            )
            message = (
                f"{len(lost)} shipped instance(s) disappear from their pack:\n  {shown}"
            )
            if strict:
                raise SystemExit(message)
            print("warning: " + message, file=sys.stderr)
        return lost

    def number(self, groups, metadata, key, taken=None):
        """Set the ordinal of every entry of each group of entries that share a knob
        tuple (the ordinal field aside): a kept entry takes its old ordinal; a fresh
        entry alone in its tuple keeps the KMD default; any other fresh entry takes the
        next ordinal past every one its tuple uses. ``metadata(entry)`` is the dict
        holding the field, ``key(entry)`` the entry's key. ``groups`` is a list of
        groups, or a dict of them by tuple; ``taken`` maps such a tuple to the ordinals
        the bundle's other packs already use for it (``bundle_tuples``): they count as
        in use, and a fresh entry whose tuple another pack holds is not alone."""
        items = groups.items() if isinstance(groups, dict) else enumerate(groups)
        for tup, group in items:
            elsewhere = set((taken or {}).get(tup, ())) if taken else set()
            used = set(elsewhere)
            for entry in group:
                ordinal = self.ordinals.get(key(entry))
                if ordinal is not None:
                    metadata(entry)[self.ordinal_field] = ordinal
                    used.add(ordinal)
            fresh = [e for e in group if key(e) not in self.ordinals]
            if len(group) == 1 and fresh and not elsewhere:
                continue
            for entry in fresh:
                ordinal = max(used | {0}) + 1
                metadata(entry)[self.ordinal_field] = ordinal
                used.add(ordinal)

    def sorted(self, file_name: str, entries, key):
        """``entries`` of the pack ``file_name``: the kept ones in their old order, then
        the others in the run's own order."""
        order = self.order.get(file_name, {})
        return [
            e
            for _, e in sorted(
                enumerate(entries),
                key=lambda ie: (order.get(key(ie[1]), len(order)), ie[0]),
            )
        ]
