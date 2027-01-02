# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Convert the attention benchmarks' shape files into attention spec lists.

Every converter writes ``rocke_attention_specs/v1`` (see
``dispatch/attention_spec/README.md``), so one harness
(:mod:`benchmarks.common.attention_spec_bench`) runs any of them:

========================  ==========================================================
Source                    Converter
========================  ==========================================================
UA trace NDJSON           :func:`ua_specs` (vLLM / aiter ``unified_attention`` captures)
decode shapes JSON        :func:`decode_specs` (the three ``decode_shapes.json`` forms)
backward census           :func:`census_specs` (``sdpa_bwd_census/v1``)
gfx1151 SDPA suite        :func:`gfx1151_specs` (``benchmarks/gfx1151/attention/cases.py``)
dense-prefill sweep       :func:`dense_prefill_specs`; :func:`dense_shape_records` emits the trace
shape-list ``attention``  :func:`shape_line_specs`; :func:`spec_to_shape_line` is the inverse
========================  ==========================================================

A source field that changes the computation and has no spec equivalent raises
:class:`ConversionError` naming the item and the field; it is never dropped.
With ``strict=False`` a list converter records such items under
``meta["unconverted"]`` (item and reason) and converts the rest. Fields that only
describe an item (model, suite, priority, ...) become ``labels``.

Masks, in each source's words (``left`` counts the diagonal, as the spec's does):

- UA / decode: always causal (bottom-right); ``window_size = [W - 1, 0]`` or
  ``sliding_window = W`` is a ``W``-key window.
- census: ``causal_tl`` / ``causal_br`` / ``swa`` (bottom-right, ``window`` keys).
- gfx1151: ``causal_topleft`` / ``causal_bottomright``; ``window`` keys.
- shape lines: ``full`` / ``causal`` / ``swin`` + ``window``, bottom-right everywhere.

CLI::

    python -m benchmarks.common.attention_spec_convert shape-lines shapes.txt -o out.json
    python -m benchmarks.common.attention_spec_convert regenerate   # benchmarks/specs/
    python -m benchmarks.common.attention_spec_convert emit-shapes --arch gfx950 -o s.jsonl

``benchmarks/specs/`` holds the lists converted from the in-tree sources
(:func:`in_tree_spec_lists`); a test fails when one is stale.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dispatch.attention_spec.spec import SpecList, load_spec

__all__ = [
    "ConversionError",
    "census_specs",
    "census_to_spec",
    "decode_records",
    "decode_specs",
    "decode_to_spec",
    "dense_prefill_specs",
    "gfx1151_specs",
    "gfx1151_to_spec",
    "in_tree_spec_lists",
    "main",
    "read_shape_lines",
    "regenerate",
    "shape_line_specs",
    "shape_line_to_spec",
    "spec_to_shape_line",
    "ua_records",
    "ua_specs",
    "ua_to_spec",
]


class ConversionError(ValueError):
    """An item has a field the spec cannot represent (or the item is malformed)."""

    def __init__(self, item: str, reason: str) -> None:
        super().__init__(f"{item}: {reason}")
        self.item = item
        self.reason = reason


# --------------------------------------------------------------------- common


def _fp8_kv(item: str, fnuz: bool, arch: str | None) -> dict[str, Any]:
    """The spec's ``fp8`` block. FNUZ vs OCP follows the target arch in a spec,
    so a source that names the format must agree with ``arch``."""
    from kernels.common.fmha_fwd_fp8 import arch_fp8_is_fnuz

    if arch is None:
        if fnuz:
            raise ConversionError(
                item,
                "FNUZ FP8 K / V: the spec takes the FP8 format from the arch; "
                "convert with arch= an FNUZ arch (gfx942)",
            )
        return {"kv": True}
    try:
        arch_fnuz = arch_fp8_is_fnuz(arch)
    except (KeyError, ValueError) as ex:
        raise ConversionError(
            item, f"{arch}: unknown arch, so its FP8 encoding is unknown"
        ) from ex
    if fnuz != arch_fnuz:
        fmt = "FNUZ" if fnuz else "OCP"
        raise ConversionError(item, f"{fmt} FP8 K / V cannot run on {arch}")
    return {"kv": True}


def _window(left: int, align: str = "bottom_right") -> dict[str, Any]:
    return {"type": "sliding_window", "left": left, "right": 0, "align": align}


def _causal(align: str = "bottom_right") -> str | dict[str, Any]:
    return "causal" if align == "bottom_right" else {"type": "causal", "align": align}


def _shape(body: dict[str, Any], q_lens: Sequence[int], kv_lens: Sequence[int]) -> None:
    """``batch`` + ``seq_len`` when every sequence is the same, else ``varlen``."""
    if len(set(q_lens)) == 1 and len(set(kv_lens)) == 1:
        body["batch"] = len(q_lens)
        body["seq_len"] = {"q": q_lens[0], "kv": kv_lens[0]}
    else:
        body["varlen"] = {"seq_lens_q": list(q_lens), "seq_lens_kv": list(kv_lens)}


def _spec(item: str, body: dict[str, Any], target: Mapping[str, Any] | None):
    if target:
        body["target"] = dict(target)
    try:
        return load_spec(body)
    except ValueError as exc:
        raise ConversionError(item, f"not a valid spec: {exc}") from exc


def _unique_ids(bodies: list[dict[str, Any]]) -> None:
    seen: dict[str, int] = {}
    for body in bodies:
        base = body["id"]
        if base in seen:
            seen[base] += 1
            body["id"] = f"{base}__{seen[base]}"
        else:
            seen[base] = 0


def _spec_list(
    items: Iterable[tuple[str, Callable[[], dict[str, Any]]]],
    meta: Mapping[str, Any],
    *,
    target: Mapping[str, Any] | None,
    strict: bool,
) -> SpecList:
    bodies, unconverted = [], []
    for item, make in items:
        try:
            body = make()
            _spec(item, dict(body), target)  # validate before renaming ids
            bodies.append(body)
        except ConversionError as exc:
            if strict:
                raise
            unconverted.append({"item": exc.item, "reason": exc.reason})
    if not bodies:
        suffix = (
            f"; first: {unconverted[0]['item']}: {unconverted[0]['reason']}"
            if unconverted
            else ""
        )
        raise ConversionError("input", "no item converted" + suffix)
    _unique_ids(bodies)
    meta = dict(meta)
    if unconverted:
        meta["unconverted"] = unconverted
    specs = tuple(_spec(b["id"], b, target) for b in bodies)
    return SpecList(specs=specs, meta=meta)


def _labels(source: Mapping[str, Any], keys: Iterable[str]) -> dict[str, Any]:
    return {k: source[k] for k in keys if source.get(k) is not None}


def _known(item: str, record: Mapping[str, Any], known: Iterable[str]) -> None:
    unknown = sorted(set(record) - set(known))
    if unknown:
        raise ConversionError(
            item, f"unknown field(s) {unknown}: add them to the converter"
        )


def _required(item: str, record: Mapping[str, Any], keys: Iterable[str]) -> None:
    missing = [k for k in keys if record.get(k) is None]
    if missing:
        raise ConversionError(item, f"missing field(s) {missing}")


def _flag(
    item: str, record: Mapping[str, Any], key: str, *, default: bool = False
) -> bool:
    """Read an optional boolean field without truthy coercion."""
    value = record.get(key)
    if value is None:
        return default
    if type(value) is not bool:
        raise ConversionError(item, f"{key} must be a bool, got {value!r}")
    return value


def _optional_nonneg_int(item: str, record: Mapping[str, Any], key: str) -> int:
    value = record.get(key)
    if value is None:
        return 0
    if type(value) is not int or value < 0:
        raise ConversionError(item, f"{key} must be a non-negative int, got {value!r}")
    return value


def _positive_int(item: str, record: Mapping[str, Any], key: str) -> int:
    value = record.get(key)
    if type(value) is not int or value <= 0:
        raise ConversionError(item, f"{key} must be a positive int, got {value!r}")
    return value


def _optional_nonneg_float(item: str, record: Mapping[str, Any], key: str) -> float:
    value = record.get(key)
    if value is None:
        return 0.0
    if (
        type(value) is bool
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ConversionError(
            item, f"{key} must be a non-negative finite number, got {value!r}"
        )
    return float(value)


# ----------------------------------------------------------------- UA NDJSON

_UA_DTYPES = {
    "torch.bfloat16": "bf16",
    "torch.float16": "fp16",
    "torch.float8_e4m3fn": "fp8",
    "torch.float8_e4m3fnuz": "fp8fnuz",
}

_UA_FIELDS = (
    "call_idx", "kind", "ALL_DECODE", "q_shape", "k_shape", "v_shape",
    "block_table_shape", "num_seqs", "num_query_heads", "num_kv_heads",
    "num_queries_per_kv", "head_size", "block_size", "max_seqlen_q",
    "max_seqlen_k", "softmax_scale", "softcap", "window_size", "has_sinks",
    "has_alibi", "has_output_scale", "q_dtype", "k_dtype", "v_dtype", "out_dtype",
    # Derived shapes and capture context; they do not change the computation.
    "out_shape", "cu_seqlens_q_shape", "seqused_k_shape", "device", "device_name",
    "config", "target_num_prgms", "model", "variant", "why_2d",
)  # fmt: skip


def ua_records(paths: Iterable[str | Path]) -> list[tuple[str, dict[str, Any]]]:
    """``(item name, record)`` for every line of the NDJSON files."""
    out = []
    for path in paths:
        path = Path(path)
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                out.append((f"{path.name}:{n + 1}", json.loads(line)))
    return out


def _distribute_lens(total: int, num_seqs: int, cap: int) -> list[int]:
    """The per-sequence query lengths the UA benchmarks fabricate from a trace's
    summary: an even split with the first sequence pinned at ``max_seqlen_q``."""
    if num_seqs < 1:
        raise ConversionError("ua", f"num_seqs must be >= 1, got {num_seqs}")
    if total < num_seqs:
        return [total] + [0] * (num_seqs - 1)
    base, rem = divmod(total, num_seqs)
    lens = [base + (1 if i < rem else 0) for i in range(num_seqs)]
    if cap > 0 and lens[0] < cap and total >= cap and num_seqs > 1:
        deficit = cap - lens[0]
        lens[0] = cap
        idx = max(range(1, num_seqs), key=lambda i: lens[i])
        if lens[idx] >= deficit:
            lens[idx] -= deficit
        else:
            for j in range(1, num_seqs):
                take = min(lens[j], deficit)
                lens[j] -= take
                deficit -= take
                if deficit == 0:
                    break
    return lens


def ua_to_spec(
    item: str, rec: Mapping[str, Any], *, arch: str | None = None
) -> dict[str, Any]:
    """One UA launch record. Query lengths are split as the UA benchmarks split
    them; every K/V length is ``max_seqlen_k`` (the trace records no more)."""
    _known(item, rec, _UA_FIELDS)
    _required(
        item,
        rec,
        ("q_shape", "num_seqs", "num_query_heads", "num_kv_heads", "head_size",
         "block_size", "max_seqlen_q", "max_seqlen_k", "softmax_scale"),
    )  # fmt: skip
    if _flag(item, rec, "has_output_scale"):
        raise ConversionError(item, "has_output_scale: the spec has no output scale")
    q_dtype = _UA_DTYPES.get(str(rec.get("q_dtype")))
    if q_dtype not in ("bf16", "fp16") or str(rec.get("out_dtype")) != rec["q_dtype"]:
        raise ConversionError(
            item, f"q / out dtype {rec.get('q_dtype')} / {rec.get('out_dtype')}"
        )
    body: dict[str, Any] = {"schema_version": 1, "dtype": q_dtype}
    kv = {_UA_DTYPES.get(str(rec.get(k))) for k in ("k_dtype", "v_dtype")}
    if len(kv) != 1:
        raise ConversionError(item, "k_dtype and v_dtype differ")
    (kv_dtype,) = kv
    if kv_dtype in ("fp8", "fp8fnuz"):
        body["fp8"] = _fp8_kv(item, kv_dtype == "fp8fnuz", arch)
    elif kv_dtype != q_dtype:
        raise ConversionError(item, f"k / v dtype {rec.get('k_dtype')}")
    heads, kv_heads, dim = (
        int(rec["num_query_heads"]),
        int(rec["num_kv_heads"]),
        int(rec["head_size"]),
    )
    body["heads"] = {"q": heads, "kv": kv_heads}
    body["head_dim"] = dim
    num_seqs, total_q = int(rec["num_seqs"]), int(rec["q_shape"][0])
    q_lens = _distribute_lens(total_q, num_seqs, int(rec["max_seqlen_q"]))
    if min(q_lens) < 1:
        raise ConversionError(item, f"an empty query sequence ({q_lens})")
    _shape(body, q_lens, [int(rec["max_seqlen_k"])] * num_seqs)
    body["kv_cache"] = {"paged": True, "page_size": int(rec["block_size"])}
    left, right = (int(x) for x in rec.get("window_size", (-1, -1)))
    if left < 0 and right <= 0:
        body["mask"] = "causal"
    elif left >= 0 and right == 0:
        body["mask"] = _window(left + 1)
    else:
        raise ConversionError(item, f"window_size {[left, right]}")
    scale = float(rec["softmax_scale"])
    if not math.isclose(scale, 1.0 / math.sqrt(dim), rel_tol=1e-6):
        body["scale"] = scale
    softcap = _optional_nonneg_float(item, rec, "softcap")
    if softcap > 0:
        body["softcap"] = softcap
    if _flag(item, rec, "has_sinks"):
        body["sinks"] = True
    if _flag(item, rec, "has_alibi"):
        body["alibi"] = True
    body["fwd"] = {}
    body["id"] = (
        f"ua_d{dim}_b{rec['block_size']}_h{heads}kv{kv_heads}"
        f"_q{rec['max_seqlen_q']}_k{rec['max_seqlen_k']}_ns{num_seqs}_tq{total_q}"
    )
    body["labels"] = {
        "source": item,
        **_labels(rec, ("kind", "call_idx", "model", "variant")),
        **({"aiter_config": rec["config"]} if rec.get("config") else {}),
    }
    return body


def ua_specs(
    paths: Iterable[str | Path],
    *,
    arch: str | None = None,
    target: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> SpecList:
    records = ua_records(paths)
    return _spec_list(
        ((n, lambda n=n, r=r: ua_to_spec(n, r, arch=arch)) for n, r in records),
        {"source": "ua_ndjson", "files": sorted({n.split(":")[0] for n, _ in records})},
        target=target,
        strict=strict,
    )


# ------------------------------------------------------------- decode shapes

_DECODE_FIELDS = (
    "batch", "seqlen_q", "seqlen_k", "num_query_heads", "num_kv_heads",
    "head_size", "block_size", "dtype", "label", "use_sinks", "sliding_window",
    "use_fp8", "fp8_fnuz",
)  # fmt: skip
# Fields of a model group that only describe it.
_DECODE_GROUP_LABELS = ("model", "note", "_comment", "arch", "cohort")
_DECODE_REQUIRED = (
    "batch",
    "seqlen_q",
    "seqlen_k",
    "num_query_heads",
    "num_kv_heads",
    "head_size",
    "block_size",
    "dtype",
)


def decode_records(paths: Iterable[str | Path]) -> list[tuple[str, dict[str, Any]]]:
    """``(item name, merged shape)`` from the decode benchmarks' three JSON forms:
    ``{"models": [{defaults, "shapes": [...]}]}``, ``{"meta": {...}, "shapes":
    [...]}`` or a bare list (the decode benchmarks' older form)."""
    out = []
    for path in paths:
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            groups = [({}, raw)]
        elif "models" in raw:
            groups = [(m, m.get("shapes", [])) for m in raw["models"]]
        else:
            groups = [(raw.get("meta", {}), raw.get("shapes", []))]
        for defaults, entries in groups:
            base = {k: v for k, v in defaults.items() if k != "shapes"}
            for entry in entries:
                out.append((f"{path.name}[{len(out)}]", {**base, **entry}))
    return out


def decode_to_spec(
    item: str, shape: Mapping[str, Any], *, arch: str | None = None
) -> dict[str, Any]:
    known = {k: v for k, v in shape.items() if k not in _DECODE_GROUP_LABELS}
    _known(item, known, _DECODE_FIELDS)
    _required(item, shape, _DECODE_REQUIRED)
    dtype = str(shape["dtype"])
    body: dict[str, Any] = {
        "schema_version": 1,
        "dtype": dtype,
        "batch": int(shape["batch"]),
        "heads": {"q": int(shape["num_query_heads"]), "kv": int(shape["num_kv_heads"])},
        "seq_len": {"q": int(shape["seqlen_q"]), "kv": int(shape["seqlen_k"])},
        "head_dim": int(shape["head_size"]),
        "kv_cache": {"paged": True, "page_size": int(shape["block_size"])},
    }
    window = _optional_nonneg_int(item, shape, "sliding_window")
    body["mask"] = _window(window) if window > 0 else "causal"
    if _flag(item, shape, "use_sinks"):
        body["sinks"] = True
    use_fp8 = _flag(item, shape, "use_fp8")
    fp8_fnuz = _flag(item, shape, "fp8_fnuz")
    if use_fp8:
        body["fp8"] = _fp8_kv(item, fp8_fnuz, arch)
    elif fp8_fnuz:
        raise ConversionError(item, "fp8_fnuz without use_fp8")
    body["fwd"] = {}
    label = str(shape.get("label", f"kv{shape['seqlen_k']}"))
    body["id"] = label
    body["labels"] = {
        "suite": "decode",
        **_labels(shape, ("model", "cohort")),
        "source": item,
    }
    return body


def decode_specs(
    paths: Iterable[str | Path],
    *,
    arch: str | None = None,
    target: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> SpecList:
    records = decode_records(paths)
    return _spec_list(
        ((n, lambda n=n, s=s: decode_to_spec(n, s, arch=arch)) for n, s in records),
        {"source": "decode_shapes", "files": [str(Path(p).name) for p in paths]},
        target=target,
        strict=strict,
    )


# ------------------------------------------------------------------- census

_CENSUS_FIELDS = (
    "id", "model", "d", "hq", "hkv", "hv", "b", "sq", "skv", "mask", "window",
    "dtype", "layout", "seqlens", "seqlens_kv", "padded_q", "padded_kv",
    "stage_vec", "weight", "tag", "core", "parent",
)  # fmt: skip


def census_to_spec(cell: Mapping[str, Any]) -> dict[str, Any]:
    """One ``sdpa_bwd_census/v1`` cell as a backward-only spec."""
    item = str(cell.get("id", "?"))
    _known(item, cell, _CENSUS_FIELDS)
    _required(
        item, cell, ("d", "hq", "hkv", "b", "sq", "skv", "mask", "dtype", "layout")
    )
    if cell.get("hv") is not None and cell["hv"] != cell["hkv"]:
        raise ConversionError(item, "hv: the spec has one K / V head count")
    for key in ("padded_q", "padded_kv"):
        if cell.get(key) is not None:
            raise ConversionError(item, f"{key}: the spec has no padded batch")
    if cell.get("stage_vec", 8) != 8:
        raise ConversionError(item, "stage_vec: a kernel knob, not a problem field")
    body: dict[str, Any] = {
        "schema_version": 1,
        "dtype": cell["dtype"],
        "heads": {"q": int(cell["hq"]), "kv": int(cell["hkv"])},
        "head_dim": int(cell["d"]),
    }
    layout = cell["layout"]
    if layout == "thd":
        if cell.get("seqlens") is None:
            raise ConversionError(item, "missing field(s) ['seqlens'] on thd cell")
        q = [int(n) for n in cell["seqlens"]]
        kv = [int(n) for n in (cell.get("seqlens_kv") or q)]
        if int(cell["b"]) != len(q):
            raise ConversionError(item, f"b={cell['b']} but {len(q)} seqlens")
        body["varlen"] = {"seq_lens_q": q, "seq_lens_kv": kv}
    else:
        for key in ("seqlens", "seqlens_kv"):
            if cell.get(key) is not None:
                raise ConversionError(item, f"{key} on a {layout} cell")
        body["batch"] = int(cell["b"])
        body["seq_len"] = {"q": int(cell["sq"]), "kv": int(cell["skv"])}
        body["layout"] = layout
    mask = cell["mask"]
    if mask == "none":
        body["mask"] = "none"
    elif mask == "causal_tl":
        body["mask"] = _causal("top_left")
    elif mask == "causal_br":
        body["mask"] = _causal()
    elif mask == "swa":
        body["mask"] = _window(_positive_int(item, cell, "window"))
    else:
        raise ConversionError(item, f"mask {mask!r}")
    if mask != "swa" and cell.get("window") is not None:
        raise ConversionError(item, f"window on a {mask!r} cell")
    body["bwd"] = {}
    body["id"] = item
    body["labels"] = {
        "suite": "bwd_census",
        **_labels(cell, ("model", "weight", "tag", "core", "parent")),
    }
    return body


def census_specs(
    path: str | Path | None = None,
    *,
    target: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> SpecList:
    """The committed census (default) or ``path``."""
    if path is None:
        path = Path(__file__).with_name("attention_bwd_census.json")
    census = json.loads(Path(path).read_text(encoding="utf-8"))
    if census.get("schema") != "sdpa_bwd_census/v1":
        raise ConversionError(str(path), f"schema {census.get('schema')!r}")
    return _spec_list(
        ((c["id"], lambda c=c: census_to_spec(c)) for c in census["configs"]),
        {"source": "sdpa_bwd_census/v1", "mask_semantics": census["mask_semantics"]},
        target=target,
        strict=strict,
    )


# ------------------------------------------------------------ gfx1151 suite


def gfx1151_to_spec(case: Any) -> dict[str, Any]:
    """One ``benchmarks.gfx1151.attention.cases.SdpaCase`` (forward)."""
    item = case.name
    if case.qq_bias:
        raise ConversionError(item, "qq_bias: the spec has no query-query bias")
    body: dict[str, Any] = {
        "schema_version": 1,
        "dtype": case.dtype,
        "heads": {"q": case.heads_q, "kv": case.heads_kv},
        "head_dim": case.head_dim,
    }
    if case.layout == "dense":
        body["batch"] = case.batch
        body["seq_len"] = {"q": case.seqlen_q, "kv": case.seqlen_k}
    else:
        q = list(case.q_lengths) or [case.seqlen_q] * case.batch
        kv = list(case.k_lengths) or [case.seqlen_k] * case.batch
        if min(q + kv) < 1:
            raise ConversionError(item, f"an empty sequence (q {q}, kv {kv})")
        if case.layout == "paged":
            body["kv_cache"] = {"paged": True, "page_size": case.block_size}
            _shape(body, q, kv)
        else:
            body["varlen"] = {"seq_lens_q": q, "seq_lens_kv": kv}
    if case.window < 0:
        raise ConversionError(item, f"window must be non-negative, got {case.window!r}")
    if case.softcap < 0:
        raise ConversionError(
            item, f"softcap must be non-negative, got {case.softcap!r}"
        )
    align = "top_left" if case.mask == "causal_topleft" else "bottom_right"
    if case.mask == "none":
        body["mask"] = "none"
    elif case.window > 0:
        body["mask"] = _window(case.window, align)
    else:
        body["mask"] = _causal(align)
    if case.softcap > 0:
        body["softcap"] = case.softcap
    if case.sinks:
        body["sinks"] = True
    if case.alibi:
        body["alibi"] = True
    if case.kv_dtype:
        body["fp8"] = {"kv": True}
    body["fwd"] = {}
    body["id"] = item
    body["labels"] = {"suite": "gfx1151_sdpa", "group": case.group}
    body["inputs"] = {"seed": case.seed}
    return body


def gfx1151_specs(
    cases: Iterable[Any] | None = None,
    *,
    target: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> SpecList:
    """The fixed gfx1151 SDPA suite (default) or ``cases``."""
    if cases is None:
        from benchmarks.gfx1151.attention.cases import CASES as cases
    return _spec_list(
        ((c.name, lambda c=c: gfx1151_to_spec(c)) for c in cases),
        {"source": "benchmarks/gfx1151/attention/cases.py"},
        target=target,
        strict=strict,
    )


# ------------------------------------------------------- dense-prefill sweep


# The configurations the dense-prefill benchmarks time, by arch and mode, as
# ``(mode, variant, label, q_lens, hq, hkv, causal, window)``; every sequence
# has as many keys as queries. The two arches' sweeps differ.


def _gfx942_dense_configs(mode: str, hq: int, hkv: int) -> list[tuple]:
    cfgs: list[tuple] = []
    if mode in ("causal", "all"):
        for s in (2048, 4096, 8192):
            cfgs.append(("causal", "gqa_causal", f"S={s}", [s], hq, hkv, True, 0))
        cfgs.append(
            ("causal", "gqa_causal_b4", "S=2048 B=4", [2048] * 4, hq, hkv, True, 0)
        )
    if mode in ("mha", "all"):
        for h in (16, 32):
            for s in (2048, 4096):
                cfgs.append(("mha", "mha", f"H={h} S={s}", [s], h, h, True, 0))
    if mode in ("gqa", "all"):
        # non-power-of-2 GQA groups (common serving shapes)
        for q, kv in ((40, 8), (28, 4)):
            cfgs.append(
                ("gqa", "gqa_nonpow2", f"{q}/{kv} S=2048", [2048], q, kv, True, 0)
            )
    if mode in ("full", "all"):
        for s in (2048, 4096):
            cfgs.append(("full", "non_causal", f"S={s}", [s], hq, hkv, False, 0))
    if mode == "swa":
        # W == 0 is the full-causal baseline; no window past the sequence
        for s in (2048, 4096, 8192):
            for w in (0, 512, 1024, 2048):
                if w <= s:
                    tag = f"W={w}" if w else "full-causal"
                    cfgs.append(
                        ("swa", "gqa_swa", f"S={s} {tag}", [s], hq, hkv, True, w)
                    )
    if mode == "persistent":
        # the causal cohort with the persistent grid forced on
        for s in (2048, 4096, 8192):
            cfgs.append(
                ("persistent", "gqa_causal_persist", f"S={s}", [s], hq, hkv, True, 0)
            )
        cfgs.append(
            (
                "persistent",
                "gqa_causal_persist_b4",
                "S=2048 B=4",
                [2048] * 4,
                hq,
                hkv,
                True,
                0,
            )
        )
    return cfgs


def _gfx950_dense_configs(mode: str, hq: int, hkv: int) -> list[tuple]:
    cfgs: list[tuple] = []
    if mode in ("causal", "all"):
        for s in (2048, 4096, 8192):
            cfgs.append(("causal", "gqa_causal", f"S={s}", [s], hq, hkv, True, 0))
    if mode in ("mha", "all"):
        for h in (16, 32):
            for s in (4096, 8192):
                cfgs.append(("mha", "mha", f"H={h} S={s}", [s], h, h, True, 0))
    if mode in ("swa", "all"):
        for s in (4096, 8192):
            for w in (0, 512, 1024, 2048, 4096):
                if w <= s:
                    tag = f"W={w}" if w else "full-causal"
                    cfgs.append(("swa", "swa", f"S={s} {tag}", [s], hq, hkv, True, w))
    if mode in ("varlen", "all"):
        batches = (
            [2048, 2048, 2048, 2048],
            [512, 1024, 2048, 4096],
            [256, 512, 768, 1024, 1536, 2048],
            [1024] * 8,
        )
        for lens in batches:
            for w in (0, 1024):
                tag = f"W={w}" if w else "full-causal"
                label = f"B={len(lens)} total={sum(lens)} {tag}"
                cfgs.append(("varlen", "varlen", label, list(lens), hq, hkv, True, w))
    if mode in ("persistent", "all"):
        for s in (2048, 4096, 8192):
            cfgs.append(("persistent", "persistent", f"S={s}", [s], hq, hkv, True, 0))
    return cfgs


_DENSE_CONFIGS = {"gfx942": _gfx942_dense_configs, "gfx950": _gfx950_dense_configs}
#: Each arch's dense-prefill modes. gfx942's ``all`` is causal, mha, gqa and full;
#: gfx950's is every mode.
DENSE_MODE_CHOICES = {
    "gfx942": ("causal", "mha", "gqa", "full", "swa", "persistent", "all"),
    "gfx950": ("causal", "mha", "swa", "varlen", "persistent", "all"),
}


def _dense_configs(arch: str, mode: str, hq: int, hkv: int, d: int = 128):
    """``(mode, variant, label, q_lens, hq, hkv, causal, window)`` per dense-prefill
    configuration ``arch`` times in ``mode`` (``d`` does not change the set)."""
    del d
    if arch not in _DENSE_CONFIGS:
        raise ConversionError("dense-prefill", f"no dense-prefill sweep for {arch!r}")
    return _DENSE_CONFIGS[arch](mode, hq, hkv)


def dense_shape_records(
    arch: str, *, dtype: str = "bf16", hq: int = 128, hkv: int = 8, d: int = 128
) -> list[dict[str, Any]]:
    """Every dense-prefill shape ``arch`` times, as rocKE benchmark-trace records:
    the schema ``mine_shapes.py --rocke-bench`` reads. ``window_size`` is
    ``[left, right]`` (``[-1, 0]`` causal, ``[W - 1, 0]`` a W-token window,
    ``[-1, -1]`` none) and ``causal`` states the mask. The persistent mode
    re-measures the causal cohort, so its rows repeat request shapes. A gfx950
    batch of more than one sequence is packed (``varlen`` with its ``seqlens``);
    gfx942 times equal-length batches as a dense ``num_seqs`` batch."""
    if dtype not in ("bf16", "fp16"):
        # The schema has one q_dtype and no KV-storage field: an fp8-K/V run
        # cannot be written without losing that.
        raise ConversionError("emit-shapes", f"dtype {dtype!r}: bf16 or fp16 only")
    modes = [m for m in DENSE_MODE_CHOICES[arch] if m != "all"]
    records = []
    for mode in modes:
        for _m, variant, label, lens, q, kv, causal, w in _dense_configs(
            arch, mode, hq, hkv, d
        ):
            record = {
                "model": "benchmark_dense_prefill_live",
                "variant": f"{mode}/{variant}",
                "label": label,
                "num_seqs": len(lens),
                "max_seqlen_q": max(lens),
                "max_seqlen_k": max(lens),
                "num_query_heads": q,
                "num_kv_heads": kv,
                "head_size": d,
                "q_dtype": dtype,
                "causal": causal,
                "window_size": [w - 1, 0] if w else ([-1, 0] if causal else [-1, -1]),
                "has_sinks": False,
            }
            if arch == "gfx950" and len(lens) > 1:
                record["varlen"] = True
                record["seqlens"] = list(lens)
            records.append(record)
    return records


def dense_prefill_specs(
    arch: str,
    *,
    dtype: str = "bf16",
    hq: int = 128,
    hkv: int = 8,
    d: int = 128,
    mode: str = "all",
    pins: Mapping[str, Mapping[str, Any]] | None = None,
    target: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> SpecList:
    """The dense-prefill configurations ``arch`` (gfx942 / gfx950) times in
    ``mode`` (one of :data:`DENSE_MODE_CHOICES`, or a comma list of them), at
    the default heads / head size unless given. ``dtype="fp8"`` is bf16 Q / O
    with OCP FP8 K / V. ``pins`` maps a mode to the ``expert`` block its specs carry, e.g.
    ``{"persistent": {"algorithm": "attention_dense_persist"}}`` (the default
    pins none: the specs then run on whatever kernel production selects)."""

    def make(cfg) -> dict[str, Any]:
        m, variant, label, q_lens, h, hk, causal, window = cfg
        body: dict[str, Any] = {
            "schema_version": 1,
            "dtype": "bf16" if dtype == "fp8" else dtype,
            "heads": {"q": h, "kv": hk},
            "head_dim": d,
        }
        if dtype == "fp8":  # the gfx950 script's fp8: bf16 Q / O with FP8 K / V
            body["fp8"] = _fp8_kv(f"{variant} {label}", False, arch)
        _shape(body, q_lens, q_lens)
        # Every dense-prefill sequence has q == kv, where top-left and
        # bottom-right coincide; pinned dense grid kernels use top-left.
        if window:
            body["mask"] = _window(window, "top_left")
        else:
            body["mask"] = _causal("top_left") if causal else "none"
        body["fwd"] = {}
        body["id"] = f"dense_{variant}_{label}".replace(" ", "_").replace("=", "")
        body["labels"] = {"suite": "dense_prefill", "mode": m, "variant": variant}
        if pins and m in pins:
            body["expert"] = dict(pins[m])
        return body

    configs = [
        cfg
        for one in mode.split(",")
        for cfg in _dense_configs(arch, one.strip(), hq, hkv, d)
    ]
    if not configs:
        raise ConversionError(
            "dense-prefill", f"no configs for arch={arch!r}, mode={mode!r}"
        )
    return _spec_list(
        ((f"{c[1]} {c[2]}", lambda c=c: make(c)) for c in configs),
        {"source": f"dense_prefill:{arch}"},
        target=target,
        strict=strict,
    )


# -------------------------------------------------------------- shape lines

# Fields that change the computation; everything else in _SHAPE_LINE_LABELS
# only describes the case.
_SHAPE_LINE_PROBLEM = (
    "B", "Sq", "Skv", "Hq", "Hkv", "D", "dtype", "mask", "window", "softcap",
    "sinks", "block", "varlen", "doc_mask", "document_lengths", "has_alibi",
    "has_output_scale", "kv_dtype", "direction", "lse", "bias", "bias_lengths",
    "tensor_layout", "dropout_p",
)  # fmt: skip
_SHAPE_LINE_LABELS = (
    "capability", "ck", "fly", "idx", "kernel", "model", "note", "phase",
    "priority", "purpose", "requires_arch", "shared_by", "suite", "ticket_group",
    "variant",
)  # fmt: skip
SHAPE_LINE_DEFAULT_BLOCK = 64


def _packed_documents(item: str, case: Mapping[str, Any]) -> list[int]:
    """Packed document lengths: the given lengths, else a 1:1:2:4:8 split of
    ``Sq``. Packed documents need ``B = 1``, ``Sq = Skv``, causal."""
    if (
        not _flag(item, case, "varlen")
        or not _flag(item, case, "doc_mask")
        or case["B"] != 1
        or case["Sq"] != case["Skv"]
        or (case.get("mask") or "causal") != "causal"
    ):
        raise ConversionError(
            item, "packed documents require B=1, Sq=Skv, causal, varlen and doc_mask"
        )
    lengths = case.get("document_lengths")
    if lengths is None:
        n = int(case["Sq"])
        bounds = (0, n // 16, n // 8, n // 4, n // 2, n)
        lengths = [b - a for a, b in zip(bounds, bounds[1:]) if b > a]
    lengths = [int(x) for x in lengths]
    if not lengths or sum(lengths) != case["Sq"] or min(lengths) < 1:
        raise ConversionError(item, f"document_lengths {lengths} do not sum to Sq")
    return lengths


def shape_line_to_spec(
    case: Mapping[str, Any], *, item: str | None = None
) -> dict[str, Any]:
    """One ``attention <json>`` shape-list case. ``block`` is written as an
    explicit ``kv_cache.page_size`` (shape-line default is 64, spec default 16)."""
    item = item or f"idx {case.get('idx', '?')}"
    _known(item, case, _SHAPE_LINE_PROBLEM + _SHAPE_LINE_LABELS)
    _required(item, case, ("B", "Sq", "Skv", "Hq", "Hkv", "D", "dtype"))
    if _flag(item, case, "has_output_scale"):
        raise ConversionError(item, "has_output_scale: the spec has no output scale")
    body: dict[str, Any] = {
        "schema_version": 1,
        "dtype": case["dtype"],
        "heads": {"q": int(case["Hq"]), "kv": int(case["Hkv"])},
        "head_dim": int(case["D"]),
    }
    varlen = _flag(item, case, "varlen")
    doc_mask = _flag(item, case, "doc_mask")
    if varlen or doc_mask or "document_lengths" in case:
        body["varlen"] = {"seq_lens_q": _packed_documents(item, case)}
    else:
        body["batch"] = int(case["B"])
        body["seq_len"] = {"q": int(case["Sq"]), "kv": int(case["Skv"])}
    layout = case.get("tensor_layout") or "bshd"
    if layout != "bshd":
        body["layout"] = layout
    if case.get("block") is None:
        page_size = SHAPE_LINE_DEFAULT_BLOCK
    else:
        page_size = _positive_int(item, case, "block")
    body["kv_cache"] = {"paged": True, "page_size": page_size}
    mask = case.get("mask") or "causal"
    window = _optional_nonneg_int(item, case, "window")
    if mask == "full" and not window:
        body["mask"] = "none"
    elif mask == "causal" and not window:
        body["mask"] = "causal"
    elif mask == "swin" and window > 0:
        body["mask"] = _window(window)
    else:
        raise ConversionError(item, f"mask {mask!r} with window {window}")
    softcap = _optional_nonneg_float(item, case, "softcap")
    if softcap > 0:
        body["softcap"] = softcap
    if _flag(item, case, "sinks"):
        body["sinks"] = True
    if _flag(item, case, "has_alibi"):
        body["alibi"] = True
    kv_dtype = case.get("kv_dtype")
    if kv_dtype:
        if str(kv_dtype).lower() != "fp8":
            raise ConversionError(item, f"kv_dtype {kv_dtype!r}")
        body["fp8"] = {"kv": True}
    bias = case.get("bias")
    if bias is not None:
        broadcast = {"padding": "per_batch", "shared": "shared"}.get(bias)
        if broadcast is None:
            raise ConversionError(item, f"bias {bias!r}")
        body["bias"] = {"broadcast": broadcast}
        lengths = case.get("bias_lengths")
        if lengths is not None:
            lengths = [int(n) for n in lengths]
            if bias == "shared" and len(lengths) == 1:
                # One shared mask: the spec writes it once per batch entry.
                lengths = lengths * int(case["B"])
            body["inputs"] = {"bias_key_lengths": lengths}
    elif case.get("bias_lengths") is not None:
        raise ConversionError(item, "bias_lengths needs bias")
    dropout_p = _optional_nonneg_float(item, case, "dropout_p")
    if dropout_p >= 1.0:
        raise ConversionError(item, f"dropout_p must be < 1, got {dropout_p!r}")
    if dropout_p > 0:
        body["dropout"] = {"p": dropout_p}
    direction = case.get("direction") or "fwd"
    lse = _flag(item, case, "lse")
    if direction == "bwd":
        if lse:
            raise ConversionError(item, "lse is a forward output; direction is bwd")
        body["bwd"] = {}
    elif direction == "fwd":
        body["fwd"] = {"lse": True} if lse else {}
    else:
        raise ConversionError(item, f"direction {direction!r}")
    body["id"] = f"shape_{case['idx']}" if "idx" in case else item
    body["labels"] = {"suite": "shape_lines", **_labels(case, _SHAPE_LINE_LABELS)}
    return body


def spec_to_shape_line(spec: Any) -> dict[str, Any]:
    """The shape-line case for ``spec`` (an :class:`AttentionSpec`): the inverse
    of :func:`shape_line_to_spec` on the problem fields, plus the spec's labels."""
    case: dict[str, Any] = {
        k: v for k, v in (spec.labels or {}).items() if k in _SHAPE_LINE_LABELS
    }
    case.update(
        Hq=spec.heads.q, Hkv=spec.heads.kv, D=spec.head_dim.qk, dtype=spec.dtype
    )
    if spec.head_dim.v != spec.head_dim.qk:
        raise ConversionError(str(spec.id), "shape lines have one head size")
    if spec.varlen is not None:
        lengths = list(spec.varlen.seq_lens_q)
        if list(spec.varlen.seq_lens_kv) != lengths:
            raise ConversionError(
                str(spec.id), "shape-line packed documents are self-attention"
            )
        case.update(B=1, Sq=sum(lengths), Skv=sum(lengths), varlen=True, doc_mask=True)
        case["document_lengths"] = lengths
    else:
        case.update(B=spec.batch, Sq=spec.seq_len.q, Skv=spec.seq_len.kv)
    if isinstance(spec.layout, str) and spec.layout != "bshd":
        case["tensor_layout"] = spec.layout
    elif not isinstance(spec.layout, str):
        raise ConversionError(str(spec.id), "shape lines have no explicit strides")
    if spec.kv_cache is None or not spec.kv_cache.paged:
        raise ConversionError(str(spec.id), "shape-line unified lane pages K / V")
    case["block"] = spec.kv_cache.page_size
    mask = spec.mask
    if mask.type == "none":
        case["mask"] = "full"
    elif mask.align != "bottom_right":
        raise ConversionError(str(spec.id), "shape-line masks are bottom-right")
    elif mask.type == "causal":
        case["mask"] = "causal"
    elif mask.right == 0 and mask.left is not None:
        case.update(mask="swin", window=mask.left)
    else:
        raise ConversionError(str(spec.id), f"mask {mask.to_json()}")
    if spec.softcap:
        case["softcap"] = spec.softcap
    if spec.sinks:
        case["sinks"] = True
    if spec.alibi:
        case["has_alibi"] = True
    if spec.fp8 is not None and spec.fp8.kv:
        case["kv_dtype"] = "fp8"
    if spec.bias is not None:
        names = {"per_batch": "padding", "shared": "shared"}
        if spec.bias.broadcast not in names or spec.bias.dtype != "fp32":
            raise ConversionError(str(spec.id), f"bias {spec.bias.to_json()}")
        case["bias"] = names[spec.bias.broadcast]
        if spec.inputs is not None and spec.inputs.bias_key_lengths is not None:
            lengths = list(spec.inputs.bias_key_lengths)
            if case["bias"] == "shared":
                if len(set(lengths)) != 1:
                    raise ConversionError(str(spec.id), "a shared bias has one length")
                lengths = lengths[:1]
            case["bias_lengths"] = lengths
    if spec.dropout is not None:
        case["dropout_p"] = spec.dropout.p
    if spec.scale is not None:
        raise ConversionError(str(spec.id), "shape lines use the default scale")
    directions = set(spec.directions)
    if directions == {"bwd"}:
        case["direction"] = "bwd"
    elif directions != {"fwd"}:
        raise ConversionError(str(spec.id), "a shape-line case has one direction")
    elif spec.fwd.lse:
        case["lse"] = True
    return case


def read_shape_lines(path: str | Path) -> list[tuple[str, dict[str, Any]]]:
    """``(item name, case)`` per ``attention <json>`` line; ``#`` comments and
    blank lines are skipped, any other line is an error."""
    path = Path(path)
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        op, _, payload = line.partition(" ")
        if op != "attention":
            raise ConversionError(
                f"{path.name}:{n + 1}", f"not an attention line: {op!r}"
            )
        out.append((f"{path.name}:{n + 1}", json.loads(payload)))
    return out


def shape_line_specs(
    path: str | Path,
    *,
    target: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> SpecList:
    cases = read_shape_lines(path)
    return _spec_list(
        ((n, lambda n=n, c=c: shape_line_to_spec(c, item=n)) for n, c in cases),
        {"source": "attention shape lines", "file": Path(path).name},
        target=target,
        strict=strict,
    )


# ----------------------------------------------------- the committed lists

BENCHMARKS = Path(__file__).resolve().parents[1]
SPECS_DIR = BENCHMARKS / "specs"


def _dense_pins() -> dict[str, dict[str, dict[str, str]]]:
    from dispatch.attention.candidate import DENSE_ALGORITHM
    from dispatch.attention.gfx942_dense import SPEC_ID as GFX942_DENSE_SPEC_ID
    from dispatch.attention.gfx950_dense import GFX950_DENSE_VARIANTS

    by_variant = {v.variant_id: v for v in GFX950_DENSE_VARIANTS}
    grid = {
        "algorithm": by_variant["grid"].algorithm,
        "spec_id": by_variant["grid"].spec_id,
    }
    persist = {
        "algorithm": by_variant["persist"].algorithm,
        "spec_id": by_variant["persist"].spec_id,
    }
    gfx942 = {"algorithm": DENSE_ALGORITHM, "spec_id": GFX942_DENSE_SPEC_ID}
    # --mode persistent forces the persistent grid on (the script's --persistent on).
    gfx942_persist = {**gfx942, "knobs": {"persistent": True}}
    return {
        "gfx950": {
            "causal": grid,
            "mha": grid,
            "swa": grid,
            "varlen": grid,
            "persistent": persist,
        },
        "gfx942": {
            **{m: gfx942 for m in ("causal", "mha", "gqa", "full", "swa")},
            "persistent": gfx942_persist,
        },
    }


# The ``--variants`` of the prefill2d scripts as ``expert`` pins: each hand-built
# variant's geometry (MFMA shape, transposition, warps, rows per warp and tile
# multiple) is one registered unified-2D configuration, and the ``combo``
# variants also pin the scripts' combo knobs (:func:`prefill2d_variant_pin`).
# ``prod`` is the production selection (no pin) and ``sweep`` is ``--mode sweep``.
_PREFILL2D_VARIANT_SPEC_IDS = {
    "gfx950": {
        "combo": "gfx950_u2d_transposed32_nw4_mw32_t2xb_llvm",
        "combo_nw2": "gfx950_u2d_transposed32_nw2_mw32_t2xb_llvm",
        "combo_t1": "gfx950_u2d_transposed32_nw4_mw32_t1xb_llvm",
        "combo_t4": "gfx950_u2d_transposed32_nw4_mw32_t4xb_llvm",
        "fallback": "gfx950_u2d_narrow_nw4_mw16_t2xb_llvm",
        "fallback_nw2": "gfx950_u2d_narrow_nw2_mw16_t2xb_llvm",
    },
    "gfx942": {
        "combo": "gfx942_u2d_transposed_x8_nw4_mw32_t2xb_llvm",
        "combo_nw1": "gfx942_u2d_transposed_x8_nw1_mw32_t2xb_llvm",
        "combo_nw2": "gfx942_u2d_transposed_x8_nw2_mw32_t2xb_llvm",
        "fallback": "gfx942_u2d_narrow_nw4_mw16_t2xb_llvm",
    },
}
# Variants no registered configuration reproduces.
PREFILL2D_DROPPED_VARIANTS = {
    "r4_t32": "32x32 MFMA with only the QK transposition: no registered configuration",
    "combo_sw": "the combo configuration already applies its sliding-window rule",
    "combo_earlyv": "the transposed configurations have no early-V schedule knob",
}


# The scripts' ``combo`` flag set beyond the geometry, as expert knobs laid over
# the configuration's default tuning for the problem (which keeps, for example,
# the single-buffered K a large tile needs to fit LDS). Without them a combo
# pin runs that default tuning alone (the transposed QK only), which is not
# what the scripts measured. gfx942's transposed-x8 configurations refuse
# use_transposed_half_local_pv and use_mfma32_skip_legacy_qreg, so its combo
# leaves them out.
PREFILL2D_COMBO_KNOBS: dict[str, dict[str, Any]] = {
    "gfx950": {
        "use_transposed_scalar_state": True,
        "use_transposed_half_local_pv": True,
        "use_mfma32_skip_legacy_qreg": True,
        "waves_per_eu": 4,
    },
    "gfx942": {"use_transposed_scalar_state": True, "waves_per_eu": 4},
}
# On only without a sliding window, as in the scripts.
_COMBO_UNBANDED_KNOBS = {
    "use_transposed_mask_once": True,
    "use_transposed_mask_limit": True,
}


def _fast_paged_kv_shape(spec: Any, variant: str) -> bool:
    """Whether the kernels admit ``use_fast_paged_kv_desc`` for ``spec`` under
    ``variant``: bf16 K / V, h64kv8, head dim 64, page 32, a 64-key tile (page
    32 at the default tile multiple of 2) and 4 warps. The scripts set it on
    every combo; the kernels refuse it elsewhere."""
    return (
        variant == "combo"
        and spec.dtype == "bf16"
        and spec.fp8 is None
        and (spec.head_dim.qk, spec.head_dim.v) == (64, 64)
        and (spec.heads.q, spec.heads.kv) == (64, 8)
        and spec.kv_cache is not None
        and spec.kv_cache.page_size == 32
    )


def prefill2d_variant_pins(arch: str) -> dict[str, dict[str, str] | None]:
    """``{variant: geometry pin}`` for ``arch``'s prefill2d ``--variants``
    (``prod``: ``None``, the production selection). The pin a spec runs with
    is :func:`prefill2d_variant_pin`'s."""
    from dispatch.attention import ATTENTION_EXECUTION_REGISTRY

    algorithms = {
        c.spec_id: c.algorithm for c in ATTENTION_EXECUTION_REGISTRY.candidates()
    }
    out: dict[str, dict[str, str] | None] = {"prod": None}
    for variant, spec_id in _PREFILL2D_VARIANT_SPEC_IDS[arch].items():
        out[variant] = {"algorithm": algorithms[spec_id], "spec_id": spec_id}
    return out


def _default_knobs(arch: str, pin: Mapping[str, str], spec: Any) -> dict | None:
    """The knobs of the default tuning the geometry ``pin`` selects for
    ``spec`` on ``arch``; ``None`` when the pin is declined or refused."""
    from dispatch.attention import dispatch_attention
    from dispatch.attention_spec.spec import Expert
    from dispatch.attention_spec.tailor import tailor

    tailored = tailor(dataclasses.replace(spec, expert=Expert(**pin)), arch=arch)
    fwd = tailored.get("fwd")
    if fwd is None or fwd.declines:
        return None
    try:
        return dict(dispatch_attention(fwd.request).spec.knobs)
    except ValueError:  # PinRefused included
        return None


def prefill2d_variant_pin(
    arch: str, variant: str, spec: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The ``expert`` pin (JSON form) of prefill2d ``variant`` for one spec
    (JSON form): the geometry pin, plus for a ``combo`` variant the scripts'
    combo knobs (:data:`PREFILL2D_COMBO_KNOBS`) laid over the knobs of the
    default tuning the geometry selects for the spec. As in the scripts, the
    mask-once and mask-limit knobs are on only without a sliding window, and
    ``use_fast_paged_kv_desc`` is on only where the kernels admit it."""
    pin = prefill2d_variant_pins(arch)[variant]
    if pin is None or not variant.startswith("combo"):
        return pin
    parsed = load_spec(spec)
    default = _default_knobs(arch, pin, parsed)
    if default is None:  # the geometry itself is refused: run reports why
        return pin
    knobs = {**default, **PREFILL2D_COMBO_KNOBS[arch]}
    windowed = parsed.mask.type == "sliding_window" and parsed.mask.left is not None
    if not windowed:
        knobs.update(_COMBO_UNBANDED_KNOBS)
    if _fast_paged_kv_shape(parsed, variant):
        knobs["use_fast_paged_kv_desc"] = True
    return {**pin, "knobs": knobs}


# The dense-prefill modes each committed list covers: gfx942's ``all`` leaves
# out its ``swa`` and ``persistent`` modes; gfx950's ``all`` has every mode.
DENSE_MODES = {"gfx942": "all,swa,persistent", "gfx950": "all"}
# gfx1250 has no in-tree prefill shape file; its list takes the arch-neutral
# gfx950 prefill sets (the d256 set is gfx950's).
GFX1250_PREFILL_SOURCES = (
    "aiter_ua_prefill_bench.json",
    "gpt_oss_sink_prefill_shapes.json",
)


DENSE_PINS = _dense_pins()


def _shape_files(arch: str, kind: str) -> list[Path]:
    folder = BENCHMARKS / arch / "attention" / kind
    return sorted(p for p in folder.glob("*.json") if not p.name.startswith("mla_"))


def in_tree_spec_lists() -> dict[str, SpecList]:
    """The spec lists committed under ``benchmarks/specs/``, by file name, each
    converted from its in-tree source."""
    out = {
        "bwd_census.json": census_specs(),
        "gfx1151_sdpa.json": gfx1151_specs(strict=False),
    }
    for arch in ("gfx942", "gfx950"):
        out[f"decode_{arch}.json"] = decode_specs(
            [p for p in _shape_files(arch, "decode") if "shapes" in p.name], arch=arch
        )
        out[f"ua_prefill_{arch}.json"] = ua_specs(
            _shape_files(arch, "prefill"), arch=arch
        )
        out[f"dense_prefill_{arch}.json"] = dense_prefill_specs(
            arch, mode=DENSE_MODES[arch], pins=DENSE_PINS[arch]
        )
    out["ua_prefill_gfx1250.json"] = ua_specs(
        [
            BENCHMARKS / "gfx950" / "attention" / "prefill" / name
            for name in GFX1250_PREFILL_SOURCES
        ],
        arch="gfx1250",
        target={"arch": "gfx1250"},
    )
    return out


def spec_list_text(spec_list: SpecList) -> str:
    return json.dumps(spec_list.to_json(), indent=1) + "\n"


def regenerate(check: bool = False) -> list[str]:
    """Write (or with ``check``, compare) every committed list; the stale names."""
    stale = []
    for name, spec_list in in_tree_spec_lists().items():
        path, text = SPECS_DIR / name, spec_list_text(spec_list)
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            stale.append(name)
            if not check:
                path.write_text(text, encoding="utf-8")
    return stale


# ---------------------------------------------------------------------- CLI


def _write(spec_list: SpecList, out: str | None) -> None:
    text = spec_list_text(spec_list)
    if out is None:
        sys.stdout.write(text)
    else:
        Path(out).write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="source", required=True)

    def add(name: str, inputs: str | None) -> argparse.ArgumentParser:
        p = sub.add_parser(name)
        if inputs == "+":
            p.add_argument("inputs", nargs="+")
        elif inputs == "?":
            p.add_argument("inputs", nargs="?")
        p.add_argument("-o", "--out", help="output file (default: stdout)")
        p.add_argument("--target-arch", help="write target.arch into every spec")
        p.add_argument(
            "--lenient",
            action="store_true",
            help="record unrepresentable items in meta.unconverted instead of failing",
        )
        return p

    add("ua", "+").add_argument("--arch", help="the FP8 format's arch")
    add("decode", "+").add_argument("--arch", help="the FP8 format's arch")
    add("census", "?")
    add("gfx1151", None)
    add("shape-lines", "+")
    p = add("dense-prefill", None)
    p.add_argument("--arch", required=True, choices=("gfx942", "gfx950"))
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--hq", type=int, default=128)
    p.add_argument("--hkv", type=int, default=8)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--mode", default="all")
    emit = sub.add_parser(
        "emit-shapes",
        help="write the dense-prefill shapes as JSONL for mine_shapes.py --rocke-bench",
    )
    emit.add_argument("--arch", required=True, choices=tuple(_DENSE_CONFIGS))
    emit.add_argument("--dtype", default="bf16", choices=("bf16", "fp16"))
    emit.add_argument("--hq", type=int, default=128)
    emit.add_argument("--hkv", type=int, default=8)
    emit.add_argument("--d", type=int, default=128)
    emit.add_argument("-o", "--out", required=True, help="output JSONL file")
    regen = sub.add_parser(
        "regenerate", help=f"rewrite {SPECS_DIR.name}/ from the tree"
    )
    regen.add_argument("--check", action="store_true", help="only report stale lists")
    args = parser.parse_args(argv)
    if args.source == "regenerate":
        stale = regenerate(check=args.check)
        for name in stale:
            print(f"{'stale' if args.check else 'wrote'}: {name}", file=sys.stderr)
        return 1 if (stale and args.check) else 0
    if args.source == "emit-shapes":
        records = dense_shape_records(
            args.arch, dtype=args.dtype, hq=args.hq, hkv=args.hkv, d=args.d
        )
        Path(args.out).write_text(
            "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
        )
        print(f"wrote {args.out}  ({len(records)} shapes)", file=sys.stderr)
        return 0

    common = {
        "target": {"arch": args.target_arch} if args.target_arch else None,
        "strict": not args.lenient,
    }
    try:
        if args.source == "ua":
            result = ua_specs(args.inputs, arch=args.arch, **common)
        elif args.source == "decode":
            result = decode_specs(args.inputs, arch=args.arch, **common)
        elif args.source == "census":
            result = census_specs(args.inputs, **common)
        elif args.source == "gfx1151":
            result = gfx1151_specs(**common)
        elif args.source == "shape-lines":
            (path,) = args.inputs
            result = shape_line_specs(path, **common)
        else:
            result = dense_prefill_specs(
                args.arch,
                dtype=args.dtype,
                hq=args.hq,
                hkv=args.hkv,
                d=args.d,
                mode=args.mode,
                **common,
            )
    except ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _write(result, args.out)
    skipped = len(result.meta.get("unconverted", ()))
    print(
        f"{len(result.specs)} specs"
        + (f", {skipped} unconverted (meta.unconverted)" if skipped else ""),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
