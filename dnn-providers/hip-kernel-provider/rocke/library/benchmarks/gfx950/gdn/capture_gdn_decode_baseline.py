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


APPROVED_BASELINE_REVISION = "260616e02ab8fc3d89b5cbd9e363a7f04641af29"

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
                    "kernel_id": result.kernel_id.as_dict(),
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

def _worker_subprocess(
    source_root: Path, revision: str, batches: tuple[int, ...], output_dir: Path
):
    rows_path = output_dir.parent / f".{output_dir.name}-rows.json"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [
                str(source_root / "dnn-providers/hip-kernel-provider/rocke/library"),
                str(source_root / "dnn-providers/hip-kernel-provider/rocke/platform/python"),
            ]
        ),
    }
    command = [
        sys.executable,
        __file__,
        "--internal-worker-root",
        str(source_root),
        "--internal-worker-revision",
        revision,
        "--batches",
        ",".join(map(str, batches)),
        "--output-code-dir",
        str(output_dir),
        "--internal-worker-rows",
        str(rows_path),
    ]
    _run(command, env=env)
    rows = json.loads(rows_path.read_text())
    rows_path.unlink()
    return rows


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
        from kernels.gfx950.gdn_decode import (
            GdnDecodeSpec,
            gdn_decode_grid,
            gdn_decode_signature,
            is_valid_spec,
        )

        materialized = GdnDecodeSpec(**row["spec"])
        ok, why = is_valid_spec(materialized, arch=ARCH)
        if not ok:
            raise ValueError(f"invalid baseline spec for batch {batch}: {why}")
        if materialized.kernel_name() != row["kernel_name"]:
            raise ValueError(f"kernel name mismatch for batch {batch}")
        if list(gdn_decode_signature(materialized)) != row["signature"]:
            raise ValueError(f"signature mismatch for batch {batch}")
        if list(gdn_decode_grid(batch, materialized)) != row["grid"]:
            raise ValueError(f"grid mismatch for batch {batch}")
        if [materialized.block_size, 1, 1] != row["block"]:
            raise ValueError(f"block mismatch for batch {batch}")


def _validate_loadable(manifest: dict, code_dir: Path) -> None:
    """Load every code object and verify its exported kernel symbol."""
    from rocke.runtime.launcher import KernelLauncher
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
    parser.add_argument("--source-revision")
    parser.add_argument("--batches", default="1,16,64,256")
    parser.add_argument("--output-manifest", type=Path)
    parser.add_argument("--output-code-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--internal-worker-root", type=Path)
    parser.add_argument("--internal-worker-revision")
    parser.add_argument("--internal-worker-rows", type=Path)
    args = parser.parse_args(argv)
    batches = tuple(int(value) for value in args.batches.split(","))
    if args.internal_worker_root:
        actual = _git(args.internal_worker_root, "rev-parse", "HEAD")
        if actual != args.internal_worker_revision:
            raise ValueError("isolated worker source revision mismatch")
        rows = _worker(
            args.internal_worker_root,
            actual,
            batches,
            args.output_code_dir,
        )
        args.internal_worker_rows.write_text(
            json.dumps(rows, sort_keys=True, allow_nan=False) + "\n"
        )
        return 0
    if not args.source_revision or not args.output_manifest:
        parser.error("producer mode requires --source-revision and --output-manifest")
    from benchmarks.gfx950.gdn.environment_guard import validate_environment

    environment = validate_environment()

    repo = (args.repo or Path.cwd()).resolve()
    repo = Path(_git(repo, "rev-parse", "--show-toplevel"))
    revision = _git(repo, "rev-parse", f"{args.source_revision}^{{commit}}")
    if revision != APPROVED_BASELINE_REVISION:
        raise ValueError(
            f"baseline source must be {APPROVED_BASELINE_REVISION}, got {revision}"
        )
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
        rows = _worker_subprocess(worktree, revision, batches, args.output_code_dir)
        manifest = {
            "schema": SCHEMA,
            "arch": ARCH,
            "abi_version": ABI,
            "source_revision": revision,
            "batches": list(batches),
            "environment_manifest_sha256": environment["manifest_sha256"],
            "code_dir": args.output_code_dir.name,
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
