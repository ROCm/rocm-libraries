# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``rocke-attention-spec``: validate, explain and run attention spec files.

::

    rocke-attention-spec validate FILE...
    rocke-attention-spec explain FILE... [--arch gfx950] [--num-cus N] [--json]
    rocke-attention-spec run FILE... [--check] [--iters N] [--batches N]
                         [--direction fwd|bwd|both] [--arch ...] [--json]

``FILE`` is one spec or a ``rocke_attention_specs/v1`` spec list (every entry is
handled). ``validate`` and ``explain --arch`` need no GPU; ``run`` launches on
the local GPU only. Exit status: 0 when every spec validates / is supported /
runs (and passes ``--check``), 1 when one is declined, cannot run, has no
block for ``--direction`` or fails its check, 2 for an invalid file or usage
error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from .spec import (
    SPEC_LIST_SCHEMA,
    AttentionSpec,
    SpecError,
    decode_spec_json,
    load_spec,
    load_spec_list,
)

__all__ = ["load_specs", "main"]

EXIT_OK, EXIT_FAILED, EXIT_INVALID = 0, 1, 2


def load_specs(path: str | Path) -> list[tuple[str, AttentionSpec]]:
    """``(name, spec)`` for every spec in ``path`` (one spec or a spec list).

    ``name`` is ``FILE`` for a single spec and ``FILE[i]`` (or ``FILE:id``) for
    a spec-list entry. The file is decoded as :func:`.spec.load_spec` decodes
    it (a duplicate key is an error). Raises :class:`SpecError` for an invalid
    file, including one whose top level is not a JSON object.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SpecError("", f"cannot read {path}: {exc.strerror or exc}") from None
    obj = decode_spec_json(text, str(path))
    if not isinstance(obj, Mapping):
        raise SpecError(
            "", f"{path}: the top level must be a JSON object, got {type(obj).__name__}"
        )
    if obj.get("schema") == SPEC_LIST_SCHEMA:
        specs = load_spec_list(obj).specs
        return [
            (f"{path}:{s.id}" if s.id is not None else f"{path}[{i}]", s)
            for i, s in enumerate(specs)
        ]
    return [(str(path), load_spec(obj))]


def _specs(files: Sequence[str]) -> Iterator[tuple[str, AttentionSpec]]:
    for file in files:
        yield from load_specs(file)


def _emit(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def _cmd_validate(args) -> int:
    rows = []
    for name, spec in _specs(args.files):
        rows.append({"spec": name, "directions": list(spec.directions)})
        if not args.json:
            print(f"{name}: ok ({'+'.join(spec.directions)})")
    if args.json:
        _emit(rows)
    return EXIT_OK


_REASON_CHARS = 240


def _short(reason: str) -> str:
    """A decline reason or run error cut to one readable line (``--json`` has
    it whole)."""
    reason = " ".join(str(reason).split())
    if len(reason) <= _REASON_CHARS:
        return reason
    return reason[:_REASON_CHARS].rstrip() + " ... (--json for every reason)"


def _explain_text(name: str, info: dict[str, Any]) -> str:
    lines = []
    for direction, entry in info.items():
        target = entry.get("target", {})
        cus = target.get("num_cus")
        where = f"{target.get('arch')}, " + (f"{cus} CUs" if cus else "CUs unset")
        if entry.get("supported"):
            sel = entry.get("selected", {})
            path = f" path={sel['path']}" if sel.get("path") else ""
            kernel = f" kernel={sel['kernel']}" if sel.get("kernel") else ""
            lines.append(
                f"{name} [{direction}] ({where}): {sel.get('candidate')}{path}{kernel}"
            )
        else:
            lines.append(
                f"{name} [{direction}] ({where}): DECLINED: {_short(entry['reason'])}"
            )
    return "\n".join(lines)


def _cmd_explain(args) -> int:
    from .explain import explain

    rows, status = [], EXIT_OK
    for name, spec in _specs(args.files):
        info = explain(spec, arch=args.arch, num_cus=args.num_cus)
        if not all(entry["supported"] for entry in info.values()):
            status = EXIT_FAILED
        rows.append({"spec": name, "explain": info})
        if not args.json:
            print(_explain_text(name, info))
    if args.json:
        _emit(rows)
    return status


def _run_text(name: str, direction: str, res) -> str:
    parts = [f"{name} [{direction}]: {res.candidate}"]
    if res.path:
        parts.append(f"path={res.path}" + (" (fallback)" if res.fallback else ""))
    if res.kernels:
        parts.append("kernel=" + ",".join(res.kernels))
    if res.us is not None:
        parts.append(f"{res.us:.2f} us")
    if res.passed is not None:
        verdict = "PASS" if res.passed else "FAIL"
        checks = [
            f"{out} max_abs={err:.3g} (tol {res.tolerance[out]:.3g})"
            for out, err in res.max_abs.items()
        ]
        parts.append(", ".join(checks) + f" {verdict}")
        parts += [_short(problem) for problem in res.problems]
    return "  ".join(parts)


def _cmd_run(args) -> int:
    from .run import run

    rows, status = [], EXIT_OK
    for name, spec in _specs(args.files):
        directions = [d for d in spec.directions if args.direction in (None, "both", d)]
        if not directions:
            status = EXIT_FAILED
            reason = f"no {args.direction} block"
            rows.append({"spec": name, "error": reason})
            if not args.json:
                print(f"{name}: {reason}")
            continue
        try:
            results = run(
                spec,
                arch=args.arch,
                num_cus=args.num_cus,
                check=args.check,
                iters=args.iters,
                warmup=args.warmup,
                batches=args.batches,
                seed=args.seed,
                directions=directions,
            )
        except (SpecError, NotImplementedError, ValueError) as exc:
            status = EXIT_FAILED
            error = f"{type(exc).__name__}: {exc}"
            rows.append({"spec": name, "error": error})
            if not args.json:
                print(f"{name}: {_short(error)}")
            continue
        for direction, res in results.items():
            if res.passed is False:
                status = EXIT_FAILED
            rows.append({"spec": name, **res.to_json()})
            if not args.json:
                print(_run_text(name, direction, res))
    if args.json:
        _emit(rows)
    return status


def _nonnegative(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return value


def _positive(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rocke-attention-spec",
        description="Validate, explain and run rocKE attention spec files.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument(
            "files", nargs="+", metavar="FILE", help="spec or spec-list file"
        )
        p.add_argument("--json", action="store_true", help="print JSON")
        return p

    command("validate", "Check that every spec loads (no GPU).")
    for name, help_text in (
        ("explain", "Show the tailored request and the kernel dispatch selects."),
        ("run", "Launch every spec on the current GPU."),
    ):
        p = command(name, help_text)
        p.add_argument("--arch", help="target arch (default: spec target, else device)")
        p.add_argument(
            "--num-cus", type=_positive, help="CU count (default: as dispatch)"
        )
    run_p = sub.choices["run"]
    run_p.add_argument("--check", action="store_true", help="compare to the reference")
    run_p.add_argument("--iters", type=_nonnegative, default=0, help="timed launches")
    run_p.add_argument(
        "--warmup", type=_nonnegative, default=3, help="untimed launches"
    )
    run_p.add_argument(
        "--batches",
        type=_positive,
        default=1,
        help="timed batches of --iters; the median is reported, the first discarded",
    )
    run_p.add_argument(
        "--direction",
        choices=("fwd", "bwd", "both"),
        help="run only this direction (default: every block a spec has)",
    )
    run_p.add_argument(
        "--seed", type=int, help="input seed (default: spec inputs.seed)"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handler = {"validate": _cmd_validate, "explain": _cmd_explain, "run": _cmd_run}
    try:
        return handler[args.command](args)
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
