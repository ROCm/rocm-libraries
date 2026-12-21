#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Run many configurations from one Python parity emitter import.

The differential parent needs only output presence and SHA-256 for LLVM mode.
Keeping that reduction in this worker avoids sending every full LLVM module
through a pipe while amortizing Python and rocKE imports across a family.
Emitter ``main()`` functions must therefore be reentrant: module state persists
between configurations, while ``sys.argv`` and captured streams are reset. A
configuration's output must not depend on which configurations ran before it in
the process: a golden check splits a family's configurations over several
processes (``run_diff.config_chunks``), so the set that runs first differs from
the single process of a parity run, and both compare with one golden.

With ``--flavor`` (once per flavor), the worker reports each configuration once
per LLVM flavor, in the order the flavors are given. An emitter that goes
through ``run_emit`` builds the configuration's kernel once and lowers it at
every flavor (``rocke.tests.llvm_flavor_frames``); any other emitter, or every
emitter under a reference Python root that predates that module, runs once per
flavor in ``ll`` mode, with ``ROCKE_LLVM_FLAVOR`` set to that flavor.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import traceback

# How an emitter process is told which LLVM flavor to write IR for; the
# --flavor fallback sets it in this process around each run instead.
FLAVOR_ENV = "ROCKE_LLVM_FLAVOR"


def _exit_code(exc: SystemExit) -> int:
    if exc.code is None:
        return 0
    if isinstance(exc.code, int):
        return exc.code
    return 1


def _load_main(path: Path):
    spec = importlib.util.spec_from_file_location("_rocke_parity_batch_emitter", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load parity emitter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    main = getattr(module, "main", None)
    if not callable(main):
        raise TypeError(f"parity emitter has no callable main(): {path}")
    return main


# A line an emitter prints between the kernels of one output, such as
# fused_moe_e2e's "; === fused_moe_e2e stage: ROUTER ===". It is not
# ck.dsl.ir/v1 text, so it is kept as written rather than parsed.
_BANNER_PREFIX = ";"


def canonical_text(text: str) -> str:
    """The canonical form of an emitter's ck.dsl.ir/v1 output: each kernel
    canonicalized (stable SSA ids, locations stripped) and each banner line
    kept as written, in output order.

    An output holds one kernel or several, each starting at its format header
    line, with banner lines between them. One kernel and no banner
    canonicalizes to that kernel's canonical text alone. Raises ``ValueError``
    for text that holds no kernel or does not parse."""
    from rocke.core.ir_serialize import FORMAT_NAME, canonicalize, parse

    pieces: list[str] = []
    kernel_lines: list[str] = []
    kernels = 0

    def end_kernel() -> None:
        nonlocal kernels
        if kernel_lines:
            pieces.append(canonicalize(parse("\n".join(kernel_lines) + "\n")))
            kernel_lines.clear()
            kernels += 1

    for line in text.splitlines():
        if line.startswith(_BANNER_PREFIX):
            end_kernel()
            pieces.append(line + "\n")
        elif line.split(" ", 1)[0] == FORMAT_NAME:
            end_kernel()
            kernel_lines.append(line)
        elif kernel_lines or line.strip():
            kernel_lines.append(line)
    end_kernel()
    if not kernels:
        raise ValueError("no ck.dsl.ir kernel in the output")
    return "".join(pieces)


def canonical_digest(output: bytes) -> tuple[str | None, str | None]:
    """sha256 of an emitter output's canonical form (:func:`canonical_text`),
    or (None, reason) when the text does not parse.

    Applied to both engines' IR, it separates a byte mismatch that is only
    incidental SSA-id renumbering (equal canonical hashes) from real structural
    drift (differing attrs or op order). The one definition of the canonical
    hash: this worker computes it in its own process, and run_diff.py calls it
    for output it holds itself."""
    try:
        canonical = canonical_text(output.decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001 -- the reason is the result
        return None, f"{type(exc).__name__}: {exc}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest(), None


def _call_main(main, argv: list[str]) -> tuple[int, bytes, str]:
    """Run an emitter's ``main()`` with ``argv``: its exit code, its stdout as
    UTF-8 bytes and its stderr."""
    stdout = io.StringIO()
    stderr = io.StringIO()
    previous_argv = sys.argv
    sys.argv = argv
    try:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                result = main()
                returncode = int(result or 0)
            except SystemExit as exc:
                returncode = _exit_code(exc)
                if exc.code is not None and not isinstance(exc.code, int):
                    stderr.write(f"{exc.code}\n")
            except Exception:  # noqa: BLE001 -- preserve emitter failure as evidence
                returncode = 1
                traceback.print_exc(file=stderr)
    finally:
        sys.argv = previous_argv
    return returncode, stdout.getvalue().encode("utf-8"), stderr.getvalue()


def _record(index: int, returncode: int, output: bytes, stderr: str) -> dict:
    """The record of one configuration's output, as the parent reads it."""
    return {
        "idx": index,
        "returncode": returncode,
        "has_output": bool(output),
        "sha256": hashlib.sha256(output).hexdigest() if output else None,
        "stderr": stderr,
    }


def _run_one(
    main,
    emitter: Path,
    index: int,
    mode: str,
    output_dir: Path | None,
    canonical: bool = False,
) -> dict:
    returncode, output, stderr = _call_main(main, [str(emitter), str(index), mode])
    if output_dir is not None:
        (output_dir / f"{index}.out").write_bytes(output)
    record = _record(index, returncode, output, stderr)
    if canonical:
        record["canonical_sha"], record["canonical_error"] = (
            canonical_digest(output) if output else (None, None)
        )
    return record


@contextmanager
def _emitter_flavor(flavor: str) -> Iterator[None]:
    """``ROCKE_LLVM_FLAVOR`` set to ``flavor`` in this process while the block
    runs, then put back as it was."""
    before = os.environ.get(FLAVOR_ENV)
    os.environ[FLAVOR_ENV] = flavor
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(FLAVOR_ENV, None)
        else:
            os.environ[FLAVOR_ENV] = before


def _run_one_per_flavor(
    main, emitter: Path, index: int, flavors: list[str]
) -> list[dict]:
    """One configuration in ``ll`` mode once per flavor, ``ROCKE_LLVM_FLAVOR``
    set to it: what an emitter that does not implement the ll-at-flavors mode
    runs. Each record names its flavor."""
    records = []
    for flavor in flavors:
        with _emitter_flavor(flavor):
            record = _run_one(main, emitter, index, "ll", None)
        records.append({**record, "flavor": flavor})
    return records


def _run_one_at_flavors(
    main, emitter: Path, index: int, flavors: list[str], frames_protocol
) -> list[dict] | None:
    """One configuration built once and lowered at each of ``flavors`` in the
    ll-at-flavors mode of ``frames_protocol`` (``rocke.tests.llvm_flavor_frames``),
    one record per flavor; None when the emitter does not implement the mode. A
    flavor without a frame (the builder refused the configuration) or with a
    failure frame has no output and the call's exit code, at least 1."""
    argv = [
        str(emitter),
        str(index),
        frames_protocol.LL_AT_FLAVORS_MODE,
        frames_protocol.flavor_list_argument(flavors),
    ]
    returncode, output, stderr = _call_main(main, argv)
    frames = frames_protocol.split_llvm_flavor_frames(output)
    if frames is None:
        return None
    records = []
    for flavor in flavors:
        text = frames.get(flavor)
        code = returncode if text is not None else max(returncode, 1)
        records.append({**_record(index, code, text or b"", stderr), "flavor": flavor})
    return records


def _failed_without_output(record: dict) -> bool:
    """True when the config exited non-zero without printing anything."""
    return record["returncode"] != 0 and not record["has_output"]


def _ends_the_config_list(record: dict) -> bool:
    """True when the emitter reported the index is past its last config."""
    return not record["has_output"] and "unknown config" in record["stderr"].lower()


def _report_at_flavors(
    main, emitter: Path, indices: list[int], flavors: list[str]
) -> int:
    """Print every flavor's record of each of ``indices``, building each
    config once while the emitter implements the ll-at-flavors mode."""
    try:
        # Imported here rather than at the top, as _emit_common does: a
        # reference Python root (run_diff.py --pyroot) that predates the module
        # runs every emitter once per flavor instead.
        from rocke.tests import llvm_flavor_frames as frames_protocol
    except ImportError:
        frames_protocol = None
    builds_once = frames_protocol is not None
    for index in indices:
        print(f"active config {index}", file=sys.stderr, flush=True)
        records = (
            _run_one_at_flavors(main, emitter, index, flavors, frames_protocol)
            if builds_once
            else None
        )
        if records is None:
            builds_once = False
            records = _run_one_per_flavor(main, emitter, index, flavors)
        for record in records:
            print(json.dumps(record, separators=(",", ":")), flush=True)
        if all(_ends_the_config_list(record) for record in records):
            break
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--canonical",
        action="store_true",
        help="also report each output's canonical ck.dsl.ir/v1 hash",
    )
    parser.add_argument(
        "--recheck-failures-in",
        metavar="MODE",
        help="run again, in MODE and in this process, each config that exits "
        "non-zero without printing anything; report that run as the record's "
        "'recheck'",
    )
    parser.add_argument(
        "--flavor",
        dest="flavors",
        action="append",
        default=[],
        metavar="FLAVOR",
        help="with mode ll, once per LLVM flavor: report each config at every "
        "flavor given, in that order, building its kernel once where the "
        "emitter allows it",
    )
    parser.add_argument("emitter", type=Path)
    # The emitter owns its mode list (``_emit_common.MODES`` for most) and
    # answers an unknown one with "unknown mode", which callers rely on.
    parser.add_argument("mode")
    parser.add_argument("indices", nargs="+", type=int)
    args = parser.parse_args()
    if args.flavors and (
        args.mode != "ll"
        or args.output_dir
        or args.canonical
        or args.recheck_failures_in
    ):
        parser.error(
            f"--flavor failed - mode={args.mode!r}, expected mode 'll' and no "
            "--output-dir, --canonical or --recheck-failures-in"
        )

    emitter_main = _load_main(args.emitter)
    if args.flavors:
        return _report_at_flavors(
            emitter_main, args.emitter, args.indices, args.flavors
        )
    for index in args.indices:
        print(f"active config {index}", file=sys.stderr, flush=True)
        record = _run_one(
            emitter_main,
            args.emitter,
            index,
            args.mode,
            args.output_dir,
            args.canonical,
        )
        ends_the_list = _ends_the_config_list(record)
        if (
            args.recheck_failures_in
            and _failed_without_output(record)
            and not ends_the_list
        ):
            record["recheck"] = _run_one(
                emitter_main, args.emitter, index, args.recheck_failures_in, None
            )
        # One flushed record per configuration lets the parent apply TIMEOUT to
        # each invocation while retaining this process and its imported module.
        print(json.dumps(record, separators=(",", ":")), flush=True)
        if ends_the_list:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
