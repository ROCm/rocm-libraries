import argparse
import sys
from pathlib import Path

# Put the package dir ahead of everything, including this script's own dir:
# tools/ also holds a module literally named hkp_pack (this file), which would
# otherwise shadow the hkp_pack package when tools/ is sys.path[0].
_PKG_ROOT = str(Path(__file__).resolve().parent.parent / "python")
while _PKG_ROOT in sys.path:
    sys.path.remove(_PKG_ROOT)
sys.path.insert(0, _PKG_ROOT)

from hkp_pack.errors import HkpPackError  # noqa: E402
from hkp_pack.pipeline import GROUP_NAME, run_pipeline  # noqa: E402
from hkp_pack.source_tree import parse_extra_root  # noqa: E402


def _split_arches(values):
    arches = []
    for value in values:
        for tok in value.replace(",", ";").split(";"):
            tok = tok.strip()
            if tok:
                # GPU_TARGETS entries may carry feature suffixes (gfx942:xnack-).
                arches.append(tok.split(":", 1)[0])
    # De-dup, preserve order.
    seen = set()
    ordered = []
    for a in arches:
        if a not in seen:
            seen.add(a)
            ordered.append(a)
    return ordered


def _parse_args(argv):
    p = argparse.ArgumentParser(
        prog="hkp_pack",
        description="Compile authored hip and rocKE UKDs, pack authored hsaco code "
        "objects as-is without compiling, prune per arch, and pack a per-arch "
        "kpack release tree for the hip-kernel-provider.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "environment:\n"
            "  HKP_PACK_JOBS  Worker processes used to compile distinct "
            "variants within one\n"
            "                 arch. Defaults to min(32, cpus available to this "
            "process),\n"
            "                 which respects a cgroup or affinity limit rather "
            "than the\n"
            "                 host core count. The cap is per-worker startup, "
            "not memory:\n"
            "                 a worker costs about 250 ms to load rocke+comgr, "
            "so too many\n"
            "                 workers make a pack slower. The best count grows "
            "with the\n"
            "                 variant count, and 32 is a compromise -- measured "
            "on gfx942,\n"
            "                 a 1672-variant pack is fastest near 48 workers "
            "while a\n"
            "                 200-variant pack is 2.5x faster on 12 than on 32, "
            "so set this\n"
            "                 explicitly when packing a small arch. Arches are "
            "always\n"
            "                 packed one at a time.\n"
            "                 Set HKP_PACK_JOBS=1 to force serial execution -- "
            "a compile\n"
            "                 failure then raises from the walk itself, with a "
            "single clean\n"
            "                 traceback and nothing else in flight. Anything "
            "that is not an\n"
            "                 integer of 1 or more -- including 0 -- is an "
            "error, not a\n"
            "                 fallback to the default. On any worker count "
            "the first\n"
            "                 variant that fails to compile stops the pack and "
            "the queued\n"
            "                 variants are cancelled.\n"
            "  HKP_OP_SCHEMA_REGISTRY\n"
            "                 The op-schema registry JSON when "
            "--op-schema-registry is not\n"
            "                 given.\n"
            "  HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE\n"
            "                 Why the build has no registry. Used only when "
            "neither the\n"
            "                 argument nor HKP_OP_SCHEMA_REGISTRY names one: a "
            "UED with a\n"
            "                 graph_match.nodes pattern then fails with this "
            "text."
        ),
    )
    p.add_argument(
        "--source-root",
        required=True,
        help="The authored source root (KDP + generic JSON + HIP sources + prebuilt "
        "hsaco code objects, which are packed without compiling). "
        "Walked recursively; child folders scope the content (e.g. hip/, "
        "rocKE/, per-integration folders) and each descriptor's authored "
        "subpath is preserved into the staged and installed trees. Producer "
        "selection is per-UKD on kernel_source.kind, not per-folder.",
    )
    p.add_argument(
        "--out-root",
        required=True,
        help="Root under which <out-root>/<gfx>/ release folders are written.",
    )
    p.add_argument(
        "--arches",
        action="append",
        default=[],
        help="';'- or ','-separated gfx arch list; repeatable. The tool loops "
        "internally over the full list in one run. Empty installs nothing.",
    )
    p.add_argument(
        "--hip-compiler",
        required=True,
        help="Path to the HIP compiler (clang++ or amdclang++) used for "
        "--offload-device-only compilation.",
    )
    p.add_argument(
        "--hip-path",
        default=None,
        help="HIP runtime root passed as --hip-path to the compiler.",
    )
    p.add_argument(
        "--hip-device-lib-path",
        default=None,
        help="Device bitcode library directory passed as "
        "--hip-device-lib-path to the compiler.",
    )
    p.add_argument(
        "--inter-root",
        required=True,
        help="Build-only intermediate root (never shipped). Required: the caller "
        "owns where compile scratch lands. Deriving it from --out-root would put "
        "scratch inside whatever tree the output is written to, which is now a "
        "staged, installable directory.",
    )
    p.add_argument(
        "--generic-targets-json",
        required=True,
        help="The generic GPU target table (gpu_generic_targets.json).",
    )
    p.add_argument(
        "--kpack-python-dir",
        default=None,
        help="Path to the rocm-kpack 'python' directory (overrides any "
        "installed rocm_kpack).",
    )
    p.add_argument(
        "--group",
        default=GROUP_NAME,
        help="Archive group name for this root. The shipped archive is "
        "<arch>/kpack/<group>_<arch>.kpack, so two roots staged into one "
        "descriptor tree MUST NOT share a group -- otherwise the second "
        "overwrites the first and its descriptors name an archive that no "
        "longer holds their kernels. Defaults to the shipped group.",
    )
    p.add_argument(
        "--source-label",
        required=True,
        help="The name of the build rule that packs this root. Recorded in "
        "each pass-through descriptor's provenance, so a reader of the staged "
        "tree can find the invocation that wrote the folder.",
    )
    p.add_argument(
        "--rocke-wheel-stamp",
        default=None,
        help="Path to the rocke wheel content-digest stamp. Its digest is "
        "recorded in each rocKE UKD's provenance, so a shipped kernel names "
        "the wheel that produced it.",
    )
    p.add_argument(
        "--exclude-folder",
        action="append",
        default=[],
        metavar="NAME",
        help="A folder of the source root that this build does not pack: a "
        "top-level child (a descriptor family whose build flag is off) or a "
        "'/'-separated path under the root (a bundle whose DVC files were not "
        "pulled), matched case-insensitively. A name that matches no folder is "
        "ignored. Repeatable.",
    )
    p.add_argument(
        "--disable-kind",
        action="append",
        default=[],
        metavar="KIND",
        help="A kernel_source kind this build has no producer for. Its UKDs are "
        "pruned like arch-pruned ones, and a KDP left with none is dropped. "
        "Repeatable; an unknown kind is an error.",
    )
    p.add_argument(
        "--op-schema-registry",
        default=None,
        help="Path to the op-schema registry JSON a UED's graph_match.nodes "
        "pattern resolves against. Defaults to HKP_OP_SCHEMA_REGISTRY, then "
        "to the committed projects/hipdnn/flatbuffers_sdk/op_schema_registry.json "
        "of the repository this tool lives in. Read only when a UED carries a "
        "pattern.",
    )
    p.add_argument(
        "--require-dvc",
        action="store_true",
        help="A model file that is absent while its `<model>.dvc` pointer exists "
        "(a `dvc pull` that was not run) is an error. Without it the model's UHD "
        "is left out of the shipped tree with a warning.",
    )
    p.add_argument(
        "--extra-root",
        action="append",
        default=[],
        metavar="FOLDER=DIR",
        help="Mount the descriptor tree DIR at FOLDER of the source root: it packs "
        "as if it were copied to <source-root>/FOLDER, and its descriptors ship "
        "under FOLDER. FOLDER is a '/'-separated relative path the source root "
        "does not have; DIR is a directory outside the source root, typically "
        "generated by the build (a jitkc AOT catalog). Repeatable.",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    arches = _split_arches(args.arches)
    run_pipeline(
        source_root=Path(args.source_root),
        arches=arches,
        out_root=Path(args.out_root),
        hip_compiler=args.hip_compiler,
        generic_targets_json=Path(args.generic_targets_json),
        rocm_kpack_dir=args.kpack_python_dir,
        inter_root=Path(args.inter_root),
        rocke_wheel_stamp=args.rocke_wheel_stamp,
        group=args.group,
        source_label=args.source_label,
        exclude_folders=tuple(args.exclude_folder),
        disabled_kinds=tuple(args.disable_kind),
        op_schema_registry=args.op_schema_registry,
        require_dvc=args.require_dvc,
        extra_roots=tuple(parse_extra_root(text) for text in args.extra_root),
        hip_path=args.hip_path,
        device_lib_path=args.hip_device_lib_path,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except HkpPackError as exc:
        print(f"hkp_pack: error: {exc}", file=sys.stderr)
        sys.exit(1)
