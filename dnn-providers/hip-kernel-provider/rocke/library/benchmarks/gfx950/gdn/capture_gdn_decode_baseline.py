#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Capture exact pre-change GDN production-auto LLVM and HSACO artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ARCH = "gfx950"
ABI = "rocke-gdn-decode/v1"
SCHEMA = "rocke.gdn_decode.prechange_baseline/v1"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _run(command, *, cwd=None, env=None, capture=False):
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        check=True,
        text=True,
        capture_output=capture,
    )


def _git(repo: Path, *args: str) -> str:
    return _run(["git", *args], cwd=repo, capture=True).stdout.strip()

def _create_sparse_worktree(repo: Path, worktree: Path, revision: str) -> None:
    """Checkout only rocKE so partial clones do not fetch unrelated monorepo blobs."""
    _run(
        [
            "git",
            "worktree",
            "add",
            "--detach",
            "--no-checkout",
            str(worktree),
            revision,
        ],
        cwd=repo,
    )
    _run(["git", "sparse-checkout", "init", "--cone"], cwd=worktree)
    _run(
        [
            "git",
            "sparse-checkout",
            "set",
            "dnn-providers/hip-kernel-provider/rocke",
        ],
        cwd=worktree,
    )
    _run(["git", "checkout", revision], cwd=worktree)


def _worker(source_root: Path, revision: str, batches: tuple[int, ...], output_dir: Path):
    rocke = source_root / "dnn-providers/hip-kernel-provider/rocke"
    old_sys_path = list(sys.path)
    for name in tuple(sys.modules):
        if (
            name == "dispatch"
            or name.startswith("dispatch.")
            or name == "kernels"
            or name.startswith("kernels.")
        ):
            sys.modules.pop(name, None)
    sys.path[:0] = [str(rocke / "library"), str(rocke / "platform/python")]
    try:
        from dataclasses import asdict
        from dispatch.gdn import GdnDecodeRequest, dispatch_gdn_decode
        from kernels.gfx950.gdn_decode import gdn_decode_signature
        from rocke.helpers.compile import compile_kernel

        output_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for batch in batches:
            result = dispatch_gdn_decode(GdnDecodeRequest(batch=batch, arch=ARCH))
            spec = result.spec
            artifact = compile_kernel(result.build(), arch=ARCH)
            stem = f"b{batch}-{artifact.kernel_name}"
            llvm_path = output_dir / f"{stem}.ll"
            hsaco_path = output_dir / f"{stem}.hsaco"
            llvm_data = artifact.llvm_text.encode("utf-8")
            hsaco_data = bytes(artifact.hsaco)
            llvm_path.write_bytes(llvm_data)
            hsaco_path.write_bytes(hsaco_data)
            rows.append(
                {
                    "batch": batch,
                    "source_revision": revision,
                    "spec": asdict(spec),
                    "candidate": result.candidate.name,
                    "algorithm": result.candidate.algorithm,
                    "spec_id": result.candidate.spec_id,
                    "kernel_name": artifact.kernel_name,
                    "abi_version": ABI,
                    "signature": list(gdn_decode_signature(spec)),
                    "grid": list(result.grid),
                    "block": list(result.block),
                    "llvm_file": llvm_path.name,
                    "llvm_sha256": _sha(llvm_data),
                    "llvm_bytes": len(llvm_data),
                    "hsaco_file": hsaco_path.name,
                    "hsaco_sha256": _sha(hsaco_data),
                    "hsaco_bytes": len(hsaco_data),
                }
            )
        return rows
    finally:
        sys.path[:] = old_sys_path


def _validate_files(manifest: dict, code_dir: Path) -> None:
    seen_batches = set()
    for row in manifest["rows"]:
        batch = int(row["batch"])
        if batch in seen_batches:
            raise ValueError(f"duplicate baseline batch {batch}")
        seen_batches.add(batch)
        for kind in ("llvm", "hsaco"):
            data = (code_dir / row[f"{kind}_file"]).read_bytes()
            if _sha(data) != row[f"{kind}_sha256"]:
                raise ValueError(f"{kind} hash mismatch for batch {batch}")
            if len(data) != row[f"{kind}_bytes"]:
                raise ValueError(f"{kind} byte count mismatch for batch {batch}")
        if row["abi_version"] != ABI:
            raise ValueError(f"unexpected ABI for batch {batch}")


def _validate_loadable(manifest: dict, code_dir: Path) -> None:
    """Load every code object when HIP is visible; capture remains torch-free."""
    try:
        from rocke.runtime.launcher import KernelLauncher
    except Exception:
        return
    launchers = []
    for row in manifest["rows"]:
        launchers.append(
            KernelLauncher(
                hsaco=(code_dir / row["hsaco_file"]).read_bytes(),
                kernel_name=row["kernel_name"],
                signature=row["signature"],
            )
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--batches", default="1,16,64,256")
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-code-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path)
    args = parser.parse_args(argv)

    repo = (args.repo or Path.cwd()).resolve()
    repo = Path(_git(repo, "rev-parse", "--show-toplevel"))
    revision = _git(repo, "rev-parse", f"{args.source_revision}^{{commit}}")
    batches = tuple(int(value) for value in args.batches.split(","))
    if len(set(batches)) != len(batches) or any(batch <= 0 for batch in batches):
        parser.error("--batches must contain unique positive integers")
    if args.output_code_dir.exists() and any(args.output_code_dir.iterdir()):
        raise RuntimeError(f"output code directory is not empty: {args.output_code_dir}")

    worktree = Path(tempfile.mkdtemp(prefix="aick2294-baseline-"))
    shutil.rmtree(worktree)
    registered = False
    try:
        _create_sparse_worktree(repo, worktree, revision)
        registered = True
        if _git(worktree, "status", "--porcelain"):
            raise RuntimeError(f"refusing dirty baseline source {worktree}")
        rows = _worker(worktree, revision, batches, args.output_code_dir)
        manifest = {
            "schema": SCHEMA,
            "arch": ARCH,
            "abi_version": ABI,
            "source_revision": revision,
            "batches": list(batches),
            "rows": rows,
        }
        _validate_files(manifest, args.output_code_dir)
        _validate_loadable(manifest, args.output_code_dir)
        args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.output_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(f"captured {len(rows)} baseline code objects from {revision}")
        return 0
    finally:
        if worktree.exists() and registered:
            try:
                dirty = bool(_git(worktree, "status", "--porcelain"))
            except Exception:
                dirty = True
            if not dirty:
                _run(["git", "worktree", "remove", str(worktree)], cwd=repo)
            else:
                print(f"preserving dirty worktree for inspection: {worktree}", file=sys.stderr)
        elif worktree.exists():
            shutil.rmtree(worktree, ignore_errors=True)
            _run(["git", "worktree", "prune"], cwd=repo)


if __name__ == "__main__":
    raise SystemExit(main())
