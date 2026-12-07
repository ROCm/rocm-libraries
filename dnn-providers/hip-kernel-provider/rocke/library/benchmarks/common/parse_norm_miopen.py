# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Parse MIOpenDriver ``bnorm*``/``layernorm*`` case lines for the norm shard runner.

Neither ``benchmark_batchnorm2d_aot.py`` nor ``benchmark_layernorm2d_aot.py``
takes a case file -- see ``run_norm_shards.py``'s module docstring for why --
so a MIOpenDriver case file has to be turned into the ``(dims, dtype, mode)``
tuples those two scripts' CLIs actually accept. This is deliberately not
``benchmark_implicit_gemm_conv.parse_miopen_cmd`` (or its grouped-conv/direct-conv
siblings): those return a conv-shaped ``(ConvGeometry, dtype, forw)``, the same
reason ``norm_bench_common`` already gives for not reusing
``case_results``/``early_stop`` for this family.

Not every MIOpenDriver line is runnable by the current kernel families -- see
``run_norm_shards.py``'s module docstring (and the plan this was built from)
for the exact scope:

* ``bnormfp16``/``bnormbfp16``/bare ``bnorm`` (fp32) + ``--layout NCHW`` (or
  ``NCDHW`` with ``-D``, depth folded into the height) + ``--forw 1``
  (training) or ``--forw 2`` (inference) + ``--mode 1`` (spatial -- the only
  mode rocke's one-CTA-per-channel batchnorm2d implements; ``--mode 0``,
  per-activation, is a different normalization entirely). ``--layout NHWC``
  and ``--forw 0`` (backward) only when the caller opts in (see
  :func:`parse_bnorm_line`); a fused ``--activ_mode`` (anything but ``0``, no
  fusion) is out of scope.
* ``layernormbfp16`` + ``-L NW`` + ``-F 1`` (forward) + ``--mode 1``
  (weight-and-bias, matching rocke's gamma/beta affine) + a
  ``--normalized_dim`` of ``1`` (the only axis ``NW``'s layout admits that
  matches rocke's "reduce over cols" semantics -- MIOpenDriver itself
  refuses ``--normalized_dim >= 2`` for layout ``NW``). ``-F 0`` (backward),
  ``--mode 0`` (elemwise-only, no affine), a fused ``--activ_mode``, and any
  other ``--normalized_dim`` are out of scope.

Every flag above is recognized in both its short (``-m``) and long
(``--mode``) MIOpenDriver spelling -- a captured case file mixes both freely,
and a parser that only reads one spelling silently treats an out-of-scope
line (e.g. ``-m 0``, fused ``-f 2``, layernorm ``--layout NHWC``) as if it
were a plain, in-scope case and times it as the wrong op.

A skipped line is reported, not silently dropped: :func:`parse_file` returns a
``Counter`` of skip reasons alongside the cases it could parse.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

_INT_FLAG = r"-{{1,2}}(?:{short}|{long})\s+(-?\d+)"
_STR_FLAG = r"-{{1,2}}(?:{short}|{long})\s+(\S+)"


def _int_flag(line: str, short: str, long: str):
    """Read an integer flag by either its short (``-m``) or long (``--mode``) spelling."""
    m = re.search(_INT_FLAG.format(short=re.escape(short), long=re.escape(long)), line)
    return int(m.group(1)) if m else None


def _str_flag(line: str, short: str, long: str):
    """Read a string flag by either its short (``-L``) or long (``--layout``) spelling."""
    m = re.search(_STR_FLAG.format(short=re.escape(short), long=re.escape(long)), line)
    return m.group(1) if m else None


def _letter_flag(line: str, letter: str):
    """Read an integer flag that has no separate long spelling (e.g. ``-n``)."""
    return _int_flag(line, letter, letter)


# Script filenames the two in-scope families' AOT benchmarks live under,
# relative to this directory -- the single place that name is spelled, so
# ``norm_compile_all.py``/``norm_shard_worker.py``/``compare_norm_vs_miopen.py``
# do not each carry their own copy of this mapping.
SCRIPT_NAMES = {
    "bnorm": "benchmark_batchnorm2d_aot.py",
    "lnorm": "benchmark_layernorm2d_aot.py",
}


@dataclass(frozen=True)
class ParsedCase:
    """One in-scope case, ready to become an AOT script's argv."""

    family: str  # "bnorm" | "lnorm"
    dims: Tuple[
        Tuple[str, int], ...
    ]  # sorted dims.items(), e.g. (("c", 64), ("h", 28), ...)
    dtype: str  # "fp16" | "bf16" | "fp32" (bnorm)
    mode: str  # "training" | "inference" | "backward" (bnorm) | "forward" (lnorm)
    layout: str = "NCHW"  # "NHWC" only from parse_bnorm_line(..., nhwc=True)

    @property
    def dims_dict(self) -> Dict[str, int]:
        return dict(self.dims)

    @property
    def dedup_key(self) -> tuple:
        return (self.family, self.dims, self.dtype, self.mode)

    def script(self, scripts_dir) -> Path:
        """This case's AOT benchmark script, under *scripts_dir*."""
        return Path(scripts_dir) / SCRIPT_NAMES[self.family]

    def argv(self, *, arch: str) -> List[str]:
        """This case's AOT script flags (everything but ``--results``)."""
        dims = self.dims_dict
        if self.family == "bnorm":
            return [
                "--n",
                str(dims["n"]),
                "--c",
                str(dims["c"]),
                "--h",
                str(dims["h"]),
                "--w",
                str(dims["w"]),
                "--training" if self.mode == "training" else "--inference",
                "--dtype",
                self.dtype,
                *(("--layout", self.layout) if self.layout != "NCHW" else ()),
                "--arch",
                arch,
            ]
        return [
            "--rows",
            str(dims["rows"]),
            "--cols",
            str(dims["cols"]),
            "--kind",
            "layernorm",
            "--dtype",
            self.dtype,
            "--arch",
            arch,
        ]

    def key(self) -> str:
        """The ``case_key()`` this case's AOT run reports its rows under."""
        from benchmarks.common.norm_bench_common import case_key

        if self.family == "bnorm":
            return case_key(
                self.dims_dict,
                dtype=self.dtype,
                family="batchnorm2d",
                extra=f"training={self.mode == 'training'}",
            )
        return case_key(
            self.dims_dict, dtype=self.dtype, family="norm2d", extra="kind=layernorm"
        )

    def to_dict(self) -> dict:
        """JSON-serializable form (round-trips through :meth:`from_dict`)."""
        return {
            "family": self.family,
            "dims": [list(kv) for kv in self.dims],
            "dtype": self.dtype,
            "mode": self.mode,
            "layout": self.layout,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ParsedCase":
        return cls(
            family=d["family"],
            dims=tuple((k, v) for k, v in d["dims"]),
            dtype=d["dtype"],
            mode=d["mode"],
            layout=d.get("layout", "NCHW"),
        )


BNORM_DTYPES = {"bnormfp16": "fp16", "bnormbfp16": "bf16", "bnorm": "fp32"}
_LNORM_DTYPES = {"layernormfp16": "fp16", "layernormbfp16": "bf16"}


def parse_bnorm_line(line: str, backward: bool = False, nhwc: bool = False):
    """One ``MIOpenDriver bnorm*`` line to a :class:`ParsedCase`, or a skip reason.

    ``backward=True`` additionally accepts ``--forw 0 -b 1`` rows (mode ``"backward"``);
    ``nhwc=True`` accepts ``--layout NHWC`` rows (``ParsedCase.layout == "NHWC"``)."""
    m = re.match(r"\s*(?:MIOpenDriver\s+)?(\S+)", line)
    if not m:
        return None, "unparseable"
    token = m.group(1)
    dtype = BNORM_DTYPES.get(token)
    if dtype is None:
        return None, f"unknown-token({token})"

    layout = _str_flag(line, "L", "layout") or "NCHW"
    depth = _int_flag(line, "D", "in_d")
    if layout == "NCDHW":
        if depth is None:
            return None, "missing-dims"
    elif layout == "NHWC" and nhwc and depth is None:
        pass
    elif layout != "NCHW" or depth is not None:
        return None, f"unsupported-layout({layout})"

    forw = _int_flag(line, "F", "forw")
    if forw == 2:
        mode = "inference"
    elif forw == 1:
        mode = "training"
    elif forw == 0:
        if not (backward and _letter_flag(line, "b") == 1):
            return None, "backward-only(forw=0)"
        mode = "backward"
    else:
        return None, f"unknown-forw({forw})"

    # rocke's batchnorm2d is one-CTA-per-channel: MIOpenDriver's "spatial"
    # mode (-m/--mode 1), not its default "per-activation" mode (0) -- a
    # different normalization axis entirely, not a tuning variant of this
    # one. A fused activation (-f/--activ_mode != 0) is likewise a different
    # op this family does not implement.
    mode_flag = _int_flag(line, "m", "mode")
    if mode_flag is None:
        mode_flag = 0  # MIOpenDriver's own default (per-activation)
    if mode_flag != 1:
        return None, f"unsupported-mode({mode_flag})"
    activ = _int_flag(line, "f", "activ_mode")
    if activ not in (None, 0):
        return None, f"fused-activation({activ})"

    n, c, h, w = (_letter_flag(line, letter) for letter in ("n", "c", "H", "W"))
    if None in (n, c, h, w):
        return None, "missing-dims"
    if layout == "NCDHW":
        # NCDHW is contiguous N,C,(D,H,W): the same memory as NCHW with the depth folded into the height.
        h *= depth
    dims = tuple(sorted({"n": n, "c": c, "h": h, "w": w}.items()))
    return (
        ParsedCase(
            family="bnorm",
            dims=dims,
            dtype=dtype,
            mode=mode,
            layout="NHWC" if layout == "NHWC" else "NCHW",
        ),
        None,
    )


def parse_lnorm_line(line: str):
    """One ``MIOpenDriver layernorm*`` line to a :class:`ParsedCase`, or a skip reason."""
    m = re.match(r"\s*(?:MIOpenDriver\s+)?(\S+)", line)
    if not m:
        return None, "unparseable"
    token = m.group(1)
    dtype = _LNORM_DTYPES.get(token)
    if dtype is None:
        return None, (
            "unsupported-dtype(fp32)"
            if token == "layernorm"
            else f"unknown-token({token})"
        )

    layout = _str_flag(line, "L", "layout")
    if layout != "NW":
        return None, f"unsupported-layout({layout})"

    forw = _int_flag(line, "F", "forw")
    if forw == 0:
        return None, "backward-only(F=0)"
    if forw != 1:
        return None, f"unknown-forw({forw})"

    # rocke's layernorm2d always applies a gamma/beta affine, so only
    # MIOpenDriver's weight-and-bias mode (-m/--mode 1) matches it; mode 0
    # (elemwise-only, no affine) is a different op. A fused activation
    # (-f/--activ_mode != 0) is out of scope the same way bnorm's is.
    mode_flag = _int_flag(line, "m", "mode")
    if mode_flag is None:
        mode_flag = 0  # MIOpenDriver's own default (elemwise-only)
    if mode_flag != 1:
        return None, f"unsupported-mode({mode_flag})"
    activ = _int_flag(line, "f", "activ_mode")
    if activ not in (None, 0):
        return None, f"fused-activation({activ})"

    # For layout NW, MIOpenDriver itself only accepts normalized_dim in
    # {0, 1} (its "< 2" check) -- 1 (the W/last axis) is rocke's "reduce
    # over cols" semantics; 0 is a different (per-row-of-N) reduction.
    normalized_dim = _int_flag(line, "o", "normalized_dim")
    if normalized_dim is None:
        normalized_dim = (
            3  # MIOpenDriver's own default; invalid for NW, so always skipped below
        )
    if normalized_dim != 1:
        return None, f"unsupported-normalized-dim({normalized_dim})"

    rows, cols = _letter_flag(line, "N"), _letter_flag(line, "W")
    if None in (rows, cols):
        return None, "missing-dims"
    dims = tuple(sorted({"rows": rows, "cols": cols}.items()))
    return ParsedCase(family="lnorm", dims=dims, dtype=dtype, mode="forward"), None


_PARSERS = {"bnorm": parse_bnorm_line, "lnorm": parse_lnorm_line}


def parse_file(path, family: str) -> Tuple[List[ParsedCase], Counter]:
    """Every in-scope, deduplicated :class:`ParsedCase` in *path*, plus skip counts.

    Lines are dealt in first-seen order; a line whose ``dedup_key`` repeats an
    earlier one is counted under ``"duplicate"`` rather than run again.
    """
    parser = _PARSERS[family]
    skips: Counter = Counter()
    cases: List[ParsedCase] = []
    seen = set()
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        case, reason = parser(line)
        if case is None:
            skips[reason] += 1
            continue
        if case.dedup_key in seen:
            skips["duplicate"] += 1
            continue
        seen.add(case.dedup_key)
        cases.append(case)
    return cases, skips
