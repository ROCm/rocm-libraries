# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Check that every packed shard carries exactly the FlyDSL objects checked in.

    python tools/check_shards.py --content-dir <descriptors>/FlyDSL \\
        --out-root <arch_content>/hip-kernel-provider --arches gfx1100 gfx1151 ...

Runs after the product pack. ``gen_descriptors.py --check`` proves the authored
tree is consistent before the pack; this proves what the pack *shipped*. For
every requested arch and every content directory whose objects run on it (a
generic target's members, or the concrete arch itself), the arch's shard must
hold one shipped UKD per manifest instance, and each must

* list that shard's arch and nothing else,
* name, in its provenance, the checked-in object under that content directory,
* carry the payload SHA256 the manifest records for that object -- the digest
  the packer computed from the bytes it put in the archive, and the one the
  runtime verifies at load.

A dQ or merged row is a multi-launch UKD: it lists its objects under ``sources`` and
carries, in its provenance, ``origin_kind`` ``hsaco`` and ``sources``: per launch the
packed ``file``, ``sha256`` and ``symbol``. The launches are the row's own (``dq`` or
``merged``), the manifest's ``dbias_reduce`` companion of the row's bias dtype when the row
names a reduce symbol and the manifest lists one (a gfx11 dQ row that stores dB), and the
manifest's ``tailzero`` companion of the row's dtype when it lists one (its ``tailzero_hv``
companion for a row of the value-head split, ``u2=dq``; ``gen_descriptors.py``
refuses a dQ or merged manifest without it; this tool checks what the pack shipped against the manifest it is given). Each must be the checked-in object
it names; a companion kept in another op's folder is resolved relative to the row's own.

A dK-only dK/dV row of the value-head split (``u2=dk``) is a multi-launch UKD too: ``dkdv``, then ``dvonly``, the manifest's dV-only row (``u2=dv``)
whose Spec equals its own apart from ``u2``. A dV-only row is no UKD of its own.
A gfx1250 split dK/dV UKD ships one producer and the split policy's merge.

The gfx1250 backward decode UKD ships one producer and its row-specific dQ merge.

A sink-twin prep row (``sink=1``) is a multi-launch UKD too: ``prep``, then ``dsink_reduce``, the object of its dtype in the content op
``sdpa_bwd_dsink_reduce`` (a sibling folder, named as the merged tail-zero companions are). That op's manifest names no UKD of its own.

So for a generic target, every member's shard is shown to ship the one shared
object set, byte for byte, and no member is left without it.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import sys
from dataclasses import replace
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
# The packer's own reader for the provenance it moves out of each packed UKD.
sys.path.insert(0, str(_HERE.parent.parent / "descriptor-packaging" / "python"))

from generators import _arch_families as families  # noqa: E402
from generators._instances import (  # noqa: E402
    GFX1250_BWD_D64_MQA_MERGES,
    GFX1250_BWD_FP16_D256_MQA_MERGES,
    GFX1250_BWD_FP32_HEAD_MERGES,
)
from hkp_pack import provenance_sidecar  # noqa: E402
from gen_descriptors import (  # noqa: E402
    GFX1250_HELPER_OPS,
    GFX1250_OPS,
    GFX1250_BWD_OPS,
    GFX1250_BWD_DECODE,
    is_gfx1250_bwd,
    is_gfx1250_decode,
    is_gfx1250_helper,
    parse_backward_schedule,
    validate_gfx1250_bwd_slots,
    validate_gfx1250_catalog,
    validate_toolchain,
)

MANIFEST_NAME = "manifest.json"


def _manifests(content_dir: Path) -> list[tuple[str, str, dict]]:
    """(op, content arch, manifest) for every checked-in object set."""
    found = []
    for path in sorted(content_dir.glob(f"*/gfx*/{MANIFEST_NAME}")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        found.append((path.parent.parent.name, path.parent.name, manifest))
    return found


# The launches of a multi-launch row, as ``gen_descriptors.py`` packs them: the op's own object, then its dBias reduce companion
# when the manifest lists one for the row (a gfx11 dQ row that stores dB; a gfx950 combined row holds the reduce in its own
# object and has none), then the tail-zero companion that every dQ and merged row launches.
MAIN_LAUNCH = {"sdpa_bwd_dq": "dq", "sdpa_bwd_merged": "merged"}
# The launch name of the op's own object in a multi-launch row.
LAUNCH_NAME = {
    **MAIN_LAUNCH,
    "sdpa_bwd_dkdv": "dkdv",
    "sdpa_bwd_prep": "prep",
    GFX1250_BWD_DECODE: "producer",
}
DKDV_SPLIT_MERGES = {
    2: "c2_merge",
    6: "c3_merge",
    7: "c4_merge",
    9: "c2_merge",
    **GFX1250_BWD_D64_MQA_MERGES,
    **GFX1250_BWD_FP16_D256_MQA_MERGES,
    **GFX1250_BWD_FP32_HEAD_MERGES,
    64: "c2_runtime_bf16_merge",
    65: "c2_runtime_f16_merge",
}
REDUCE_ROLE = "dbias_reduce"
TAILZERO_ROLE = "tailzero"
# The V-head tail-zero object, the ``tailzero`` launch of a ``u2=dq`` row; the dV-only object, the second launch of a ``u2=dk`` row.
TAILZERO_HV_ROLE = "tailzero_hv"
DVONLY_ROLE = "dvonly"
SPLIT_REDUCE_ROLE = "split_reduce"
# The dSink reduce, the second launch of a sink-twin prep row (``sink=1``). Its objects are the content op ``sdpa_bwd_dsink_reduce``'s,
# which no shard holds a UKD of: a prep row names the object of its dtype in that op's folder.
DSINK_REDUCE_ROLE = "dsink_reduce"
COMPANION_ONLY_OPS = ("sdpa_bwd_dsink_reduce",)


def _bias_dtype(record: dict) -> str:
    """The dtype of the bias of the row @p record: FLOAT for a ``bias_f32`` row, else its dtype."""
    return "fp32" if record["knobs"].get("bias_f32") == 1 else record["dtype"]


def _tailzero_role(record: dict) -> str:
    """The companion role of the ``tailzero`` launch of the row @p record."""
    return TAILZERO_HV_ROLE if record["knobs"].get("u2") == "dq" else TAILZERO_ROLE


def _is_dvonly(record: dict) -> bool:
    return record["knobs"].get("u2") == "dv"


def _dvonly_of(manifest: dict, record: dict, spec_field: str) -> dict | None:
    """The dV-only record whose Spec equals the dK-only row's apart from ``u2``."""
    if record["knobs"].get("u2") != "dk":
        return None
    concrete = spec_field == "schedule_spec"
    wanted = replace(
        parse_backward_schedule(record[spec_field], concrete=concrete), u2="dv"
    )
    return next(
        (
            other
            for other in manifest["instances"]
            if _is_dvonly(other)
            and parse_backward_schedule(other[spec_field], concrete=concrete) == wanted
        ),
        None,
    )


def _companions_of(companions: list[dict], role: str) -> list[dict]:
    """The manifest ``companions`` entries of @p role (the first field of their ``spec``)."""
    return [c for c in companions if c["spec"].split(";")[0].split(",")[0] == role]


def _companion_of(companions: list[dict], role: str, dtype: str) -> dict | None:
    """The companion of @p role for @p dtype (the second field of its ``spec``), or None."""
    return next(
        (
            c
            for c in _companions_of(companions, role)
            if c["spec"].split(";")[0].split(",")[1] == dtype
        ),
        None,
    )


def _launches_reduce(companions: list[dict], record: dict) -> bool:
    """Whether the row @p record launches a standalone dBias reduce companion: it names a reduce symbol and the manifest has reduce
    companions. A combined row (gfx942, gfx90a: the fp32 rows beside 16-bit rows with standalone reduces) holds its reduce kernel inside its own object.
    """
    return bool(
        record["knobs"].get("reduce_symbol")
        and record.get("ship") != "combined"
        and _companions_of(companions, REDUCE_ROLE)
    )


def _launches_split_reduce(record: dict) -> bool:
    return record["knobs"].get("split_q") == 1 or record["knobs"].get("split_kv") == 1


def _launches_companions(companions: list[dict], record: dict) -> bool:
    """Whether the manifest gives the row @p record a companion launch (a reduce it names, a split_reduce, or a tail-zero of its dtype)."""
    return (
        _launches_reduce(companions, record)
        or _launches_split_reduce(record)
        or bool(_companion_of(companions, _tailzero_role(record), record["dtype"]))
    )


def _launch_problems(
    where,
    name,
    document,
    record,
    manifest,
    want_dir,
    main_launch,
    spec_field,
    sibling_objects,
) -> list[str]:
    """What is wrong with the ``sources`` UKD @p document of the manifest row @p record.

    @p sibling_objects are the manifest rows of the companion-only ops of the same target (``COMPANION_ONLY_OPS``), each with its ``file``
    spelled relative to this op's folder.
    """
    provenance = document.get("provenance", {})
    if provenance.get("origin_kind") != "hsaco":
        return [f"{where}: {name} was not packed from an hsaco"]
    companions = manifest.get("companions", [])
    wanted = {main_launch: (record["file"], record["sha256"], record["symbol"])}
    if main_launch == "producer":
        merge = record["merge"]
        wanted["merge"] = (merge["file"], merge["sha256"], merge["symbol"])
    policy = record["knobs"].get("bwd_policy")
    merge_role = DKDV_SPLIT_MERGES.get(policy)
    if main_launch == "dkdv" and merge_role is not None:
        merge = _companion_of(companions, merge_role, record["dtype"])
        if merge is None:
            return [f"{where}: {name} has no {merge_role} companion"]
        wanted["producer"] = wanted.pop(main_launch)
        wanted["merge"] = (merge["file"], merge["sha256"], merge["symbol"])
    reduce_symbol = record["knobs"].get("reduce_symbol", "")
    if _launches_reduce(companions, record):
        reduce = _companion_of(companions, REDUCE_ROLE, _bias_dtype(record))
        if reduce is None or reduce["symbol"] != reduce_symbol:
            return [
                f"{where}: {name} has no {REDUCE_ROLE} companion for reduce symbol {reduce_symbol!r}"
            ]
        wanted[REDUCE_ROLE] = (reduce["file"], reduce["sha256"], reduce["symbol"])
    elif reduce_symbol:
        # No standalone reduce object: the reduce is a second kernel of the row's own object.
        wanted[REDUCE_ROLE] = (record["file"], record["sha256"], reduce_symbol)
    if record["knobs"].get("u2") == "dk":
        dvonly = _dvonly_of(manifest, record, spec_field)
        if dvonly is None:
            return [f"{where}: {name} has no dV-only row (u2=dv) in the manifest"]
        wanted[DVONLY_ROLE] = (dvonly["file"], dvonly["sha256"], dvonly["symbol"])
    if record["knobs"].get("sink") == 1:
        dsink = _companion_of(sibling_objects, DSINK_REDUCE_ROLE, record["dtype"])
        if dsink is None:
            return [
                f"{where}: {name} has no {DSINK_REDUCE_ROLE} object of dtype {record['dtype']} in {COMPANION_ONLY_OPS[0]}"
            ]
        wanted[DSINK_REDUCE_ROLE] = (dsink["file"], dsink["sha256"], dsink["symbol"])
    if _launches_split_reduce(record):
        sr = _companion_of(companions, SPLIT_REDUCE_ROLE, record["dtype"])
        if sr is None:
            return [
                f"{where}: {name} has no {SPLIT_REDUCE_ROLE} companion for dtype {record['dtype']!r}"
            ]
        wanted[SPLIT_REDUCE_ROLE] = (sr["file"], sr["sha256"], sr["symbol"])
    tailzero = _companion_of(companions, _tailzero_role(record), record["dtype"])
    if tailzero is not None:
        wanted[TAILZERO_ROLE] = (
            tailzero["file"],
            tailzero["sha256"],
            tailzero["symbol"],
        )
    problems = []
    packed = provenance.get("sources", {})
    if set(packed) != set(wanted) or set(document.get("sources", {})) != set(wanted):
        return [
            f"{where}: {name} ships launches {sorted(packed)}, not {sorted(wanted)}"
        ]
    for launch, (file, digest, symbol) in wanted.items():
        entry = packed[launch]
        shipped = document["sources"][launch]
        # A companion kept in another op's folder (the merged tail-zero) is named relative to this one.
        want_file = posixpath.normpath(f"{want_dir}/{file}")
        if entry.get("file") != want_file:
            problems.append(
                f"{where}: {name} launch {launch} was packed from {entry.get('file')!r}, "
                f"not {want_file!r}"
            )
        if entry.get("sha256") != digest or shipped.get("sha256") != digest:
            problems.append(
                f"{where}: {name} launch {launch} ships payload {entry.get('sha256')}, "
                f"but the checked-in object is {digest}"
            )
        if entry.get("symbol") != symbol:
            problems.append(
                f"{where}: {name} launch {launch} is symbol {entry.get('symbol')!r}, not {symbol!r}"
            )
    return problems


def check(content_dir: Path, out_root: Path, arches: list[str]) -> list[str]:
    problems: list[str] = []
    manifests = _manifests(content_dir)
    if not manifests:
        return [f"no */gfx*/{MANIFEST_NAME} under {content_dir}"]
    if "gfx1250" in arches:
        present = {op for op, target, _ in manifests if target == "gfx1250"}
        try:
            validate_gfx1250_bwd_slots(present, str(content_dir))
        except ValueError as exc:
            problems.append(str(exc))
        # A standalone backward content root has no forward descriptors. If
        # the forward cohort is enrolled, all its helpers remain mandatory.
        forward_ops = GFX1250_OPS | GFX1250_HELPER_OPS
        forward = not (present & GFX1250_BWD_OPS) or any(
            (content_dir / op).is_dir() for op in GFX1250_OPS
        )
        if forward:
            for op in sorted(forward_ops - present):
                problems.append(
                    f"gfx1250: missing required {op}/gfx1250/{MANIFEST_NAME}"
                )
    for op, target, manifest in manifests:
        if (
            op in GFX1250_OPS
            or is_gfx1250_helper(op, target)
            or is_gfx1250_bwd(op, target)
            or op == GFX1250_BWD_DECODE
            or is_gfx1250_decode(op, target)
        ):
            try:
                validate_toolchain(
                    op, target, manifest.get("toolchain", {}), f"{op}/{target}"
                )
                validate_gfx1250_catalog(manifest, f"{op}/{target}")
            except ValueError as exc:
                problems.append(str(exc))

    for arch in arches:
        served = 0
        for op, target, manifest in manifests:
            # The objects of a companion-only op ship as the launches of other ops' rows, never as UKDs of their own.
            if op in COMPANION_ONLY_OPS or not families.covers(target, arch):
                continue
            served += 1
            spec_field = "schedule_spec" if is_gfx1250_bwd(op, target) else "spec"
            folder = out_root / arch / content_dir.name / op / target
            shipped = {}
            shipped_ids = set()
            # Each object ships as an inline UKD of its target's KDP; a packed UKD's
            # provenance lives in the KDP's sidecar beside it.
            for path in sorted(folder.glob("*.kdp.json")):
                kdp = json.loads(path.read_text(encoding="utf-8"))
                provenance_sidecar.attach(path, kdp)
                for document in kdp.get("kernelDescriptors", []):
                    if isinstance(document, dict):
                        kernel_id = document.get("id")
                        if kernel_id is not None:
                            if kernel_id in shipped_ids:
                                problems.append(
                                    f"{arch}: {op}/{target} ships duplicate kernel ID {kernel_id}"
                                )
                            shipped_ids.add(kernel_id)
                        # Selective engines can reference the same authored object
                        # via distinct kernel IDs. Validate every reference.
                        shipped.setdefault(document["name"], []).append(document)
            where = f"{arch}: {content_dir.name}/{op}/{target}"
            # A dV-only row is the second launch of its dK-only row, no UKD of its own.
            expected = {
                record["name"]: record
                for record in manifest["instances"]
                if not _is_dvonly(record)
            }
            for name in sorted(set(expected) - set(shipped)):
                problems.append(f"{where}: {name} is not in the shard")
            for name in sorted(set(shipped) - set(expected)):
                problems.append(f"{where}: {name} ships but no manifest names it")
            for name, document in (
                (name, document)
                for name in sorted(set(expected) & set(shipped))
                for document in shipped[name]
            ):
                record = expected[name]
                provenance = document.get("provenance", {})
                source = document.get("kernel_source", {})
                want_dir = f"{content_dir.name}/{op}/{target}"
                sibling_objects = [
                    {**instance, "file": f"../../{other}/{target}/{instance['file']}"}
                    for other, other_target, other_manifest in manifests
                    if other in COMPANION_ONLY_OPS and other_target == target
                    for instance in other_manifest["instances"]
                ]
                want_file = f"{want_dir}/{record['file']}"
                if document.get("arch") != [arch]:
                    problems.append(
                        f"{where}: {name} lists arch {document.get('arch')}"
                    )
                if "sources" in document and op not in LAUNCH_NAME:
                    problems.append(
                        f"{where}: {name} ships launches, but {op} rows have one"
                    )
                    continue
                if "sources" in document:
                    problems += _launch_problems(
                        where,
                        name,
                        document,
                        record,
                        manifest,
                        want_dir,
                        LAUNCH_NAME[op],
                        sibling_objects=sibling_objects,
                        spec_field=spec_field,
                    )
                    continue
                if (
                    (
                        op == "sdpa_bwd_dkdv"
                        and record["knobs"].get("bwd_policy") in DKDV_SPLIT_MERGES
                    )
                    or op == GFX1250_BWD_DECODE
                    or _launches_companions(manifest.get("companions", []), record)
                    or _dvonly_of(manifest, record, spec_field)
                    or record["knobs"].get("sink") == 1
                ):
                    problems.append(
                        f"{where}: {name} launches companion objects "
                        "but ships as one launch"
                    )
                if provenance.get("origin_kind") != "hsaco":
                    problems.append(f"{where}: {name} was not packed from an hsaco")
                if provenance.get("file") != want_file:
                    problems.append(
                        f"{where}: {name} was packed from {provenance.get('file')!r}, "
                        f"not {want_file!r}"
                    )
                if source.get("sha256") != record["sha256"]:
                    problems.append(
                        f"{where}: {name} ships payload {source.get('sha256')}, but "
                        f"the checked-in object is {record['sha256']}"
                    )
        if not served:
            problems.append(f"{arch}: no checked-in FlyDSL object set runs on it")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--content-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--arches", nargs="+", required=True)
    args = parser.parse_args(argv)

    problems = check(args.content_dir, args.out_root, args.arches)
    for problem in problems:
        print(f"SHARD FAIL: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"FlyDSL shards verified for {', '.join(args.arches)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
