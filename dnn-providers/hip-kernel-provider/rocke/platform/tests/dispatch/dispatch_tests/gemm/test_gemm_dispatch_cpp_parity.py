# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Decision parity of the C++ GEMM dispatcher (rocke/gemm_dispatch.h) with this package.

``cpp/include/rocke/gemm_dispatch.h`` claims to pick what ``dispatch_gemm_fp16`` /
``dispatch_gemm_bf16`` pick. Its decisions never reach emitted IR, so the byte-identity
gate cannot hold it to that. Both are pinned to one file instead,
``platform/tests/golden/gemm_dispatch_parity_vectors.json``:

* this test recomputes every recorded answer with the current Python and requires it;
* the C++ test ``rocke_gemm_dispatch_parity``
  (``platform/tests/instances/test_gemm_dispatch_parity.cpp``) loads the same file and
  the same selector models and requires the same answers from the C++ port.

So a change to the Python dispatcher fails here first. After an intended change,
regenerate the file (``python tests/dispatch/dispatch_tests/gemm/
test_gemm_dispatch_cpp_parity.py --regenerate`` from ``platform``), then run the C++ test;
when it fails, mirror the change in ``cpp/instances/common/gemm_dispatch_*.cpp``.

The file holds three tables:

* ``dispatch``: a deterministic grid of requests (skinny, square, K-tail, ragged, long-K
  and big-grid shapes; every layout; fp16 / bf16 and the dtype aliases ``half``, ``f16``,
  ``F16``, ``FP16``, ``BF16``; gfx950 and gfx942) with the pick: candidate, spec id, config
  string, the body's dtype and layout, or a refusal. The C++ dispatcher's scope is gfx950
  (gemm_dispatch.h); for gfx942 rows the C++ test requires a refusal and counts the rows as
  not mirrored.
* ``configs``: config strings and what ``selector.parse_config`` makes of them (the
  canonical ``config_string`` of the spec, or a refusal), for the one C++ parser.
* ``cf32``: the body-rule thresholds, the "cost" rule coefficients with the route aliases,
  the operand split modes, the native-first thresholds and the launch limits of every body
  of ``dispatch/gemm/cf32.py``, which ``rocke/instance_gemm_cf32.h`` restates.

Every request runs with the dispatcher's defaults: no ``ROCKE_GEMM_*`` override. Pure
host code; the selector models are DVC data (``dvc pull``).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from rocke.core.golden_file import rerecord_hint, stamp_fingerprint

GOLDEN_NAME = "gemm_dispatch_parity_vectors"
# Source tree: rocke/platform/tests/golden. Installed tree: tests/golden.
VECTORS = Path(__file__).resolve().parents[3] / "golden" / f"{GOLDEN_NAME}.json"

ARCHES = ("gfx950", "gfx942")
LAYOUTS = ("RCR", "RRR", "CRR", "CCR")

# (M, N, K): skinny (one extent small), square, K-tail (K % 64 != 0, K % 8 == 0), ragged
# (no tile multiple), long K and big grids
SHAPES = (
    (1, 4096, 4096),
    (8, 1024, 2048),
    (16, 4096, 4096),
    (32, 512, 8192),
    (64, 1024, 1024),
    (4096, 16, 4096),
    (4096, 1, 1024),
    (128, 128, 128),
    (256, 256, 256),
    (1024, 1024, 1024),
    (2048, 2048, 2048),
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (512, 4096, 4104),
    (256, 768, 520),
    (768, 4096, 520),
    (1024, 1024, 1032),
    (4096, 4096, 4168),
    (1000, 777, 520),
    (1000, 1000, 1000),
    (333, 4096, 4096),
    (4096, 555, 2048),
    (1536, 1536, 96),
    (256, 256, 16384),
    (8192, 1024, 256),
    (16384, 16384, 128),
)
# the dtype aliases normalize_dtype folds, on shapes of each region
ALIASES = ("half", "f16", "F16", "FP16", "BF16")
ALIAS_SHAPES = (
    (1, 4096, 4096),
    (16, 4096, 4096),
    (128, 128, 128),
    (4096, 4096, 4096),
    (512, 4096, 4104),
    (1000, 777, 520),
)


def cases() -> list[dict[str, Any]]:
    """The request grid, in a fixed order."""
    out: list[dict[str, Any]] = []

    def add(arch, dtype, layout, shape):
        M, N, K = shape
        out.append(
            {"M": M, "N": N, "K": K, "arch": arch, "dtype": dtype, "layout": layout}
        )

    for shape in SHAPES:
        for layout in LAYOUTS:
            for dtype in ("fp16", "bf16"):
                add("gfx950", dtype, layout, shape)
        # gfx942: no C++ mirror (refusals); one layout per dtype records the gap
        for dtype in ("fp16", "bf16"):
            add("gfx942", dtype, "RCR", shape)
    for shape in ALIAS_SHAPES:
        for dtype in ALIASES:
            for layout in ("RCR", "RRR"):
                add("gfx950", dtype, layout, shape)
    return out


def _clean_env() -> None:
    for k in [k for k in os.environ if k.startswith("ROCKE_GEMM_")]:
        del os.environ[k]


def python_pick(case: dict[str, Any]) -> dict[str, Any]:
    """The Python dispatcher's answer to one request (the recorded row without inputs)."""
    from rocke.dispatch.gemm import GemmRequest, dispatch_gemm_bf16, dispatch_gemm_fp16
    from rocke.dispatch.gemm.common import normalize_dtype
    from rocke.dispatch.gemm.selector import config_string
    from rocke.instances.common.gemm_skinny import SkinnyGemmSpec

    lay = case["layout"]
    req = GemmRequest(
        M=case["M"],
        N=case["N"],
        K=case["K"],
        arch=case["arch"],
        dtype=case["dtype"],
        layout=lay,
        trans_a=lay[0] == "C",
        trans_b=lay[1] == "C",
    )
    fn = (
        dispatch_gemm_bf16
        if normalize_dtype(case["dtype"]) == "bf16"
        else dispatch_gemm_fp16
    )
    try:
        r = fn(req)
    except ValueError:
        # no candidate supports the request
        return {"ok": False}
    spec = r.spec
    if isinstance(spec, SkinnyGemmSpec):
        dtype, layout = spec.dtype, spec.layout.upper()
    else:
        dtype, layout = spec.data.dtype_a, spec.data.layout.upper()
    return {
        "ok": True,
        "candidate": r.candidate.name,
        "spec_id": r.candidate.spec_id,
        "skinny": isinstance(spec, SkinnyGemmSpec),
        "config": config_string(spec),
        "dtype_body": dtype,
        "layout_body": layout,
    }


# Config strings for the one C++ parser: the grammar of selector.parse_config (int(v) /
# float(v) literals with underscores and surrounding whitespace, the optional "|", empty
# items), every value kind, and strings the TraitSpec refuses. Each value has its field's
# type, so the canonical string is the same in both engines.
CONFIGS = (
    "t128x128x32_w2x2x1_a32x32x16|",
    "t128x128x32_w2x2x1_a32x32x16",
    "  t256x256x64_w2x2x1_a16x16x32|direct_to_lds=True,dtl_stages=2  ",
    "t128x128x32_w2x2x1_a32x32x16|split_k= 2",
    "t128x128x32_w2x2x1_a32x32x16|split_k=1_0",
    "t128x128x32_w2x2x1_a32x32x16|split_k=+4",
    "t128x128x32_w2x2x1_a32x32x16|split_k=4\t",
    "t128x128x32_w2x2x1_a32x32x16|waves_per_eu=None",
    "t128x128x32_w2x2x1_a32x32x16|waves_per_eu=2",
    "t128x128x32_w2x2x1_a32x32x16|emit_sched_hints=False",
    "t128x128x32_w2x2x1_a32x32x16|epilogue=default,pipeline=compv3",
    "t128x128x32_w2x2x1_a32x32x16|lds_swizzle_l=-1,persistent_ctas=256",
    "t128x128x32_w2x2x1_a32x32x16|,,pad_m=True,,",
    "t0128x128x32_w2x2x1_a32x32x16|",
    "t128x128x32_w2x2x1_a32x32x16|no_such_field=1",
    "t128x128x32_w2x2x1_a32x32x16|split_k=1__0",
    "t128x128x32_w2x2x1_a32x32x16|split_k=_1",
    "t128x128x32_w2x2x1_a32x32x16|pipeline=1_0",
    "t128x128x32_w2x2x1_a32x32x16|epilogue=0x10",
    "t128x128x32_w2x2x1_a32x32x16|epilogue=nan(1)",
    "t128x128x32_w2x2x1_a32x32x16|epilogue=inf",
    "t128x128x32_w2x2x1_a32x32x16|epilogue=1e5",
    "t128x128x32_w2x2x1_a32x32x16|epilogue=1_0.5",
    "t128x128x32_w2x2x1_a32x32x16|epilogue=.",
    "t128x128x32_w2x2x1_a32x32x16|epilogue=cshuffle,epilogue=default",
    "t128x128_w2x2x1_a32x32x16|",
    "x128x128x32_w2x2x1_a32x32x16|",
)


def python_config(cfg: str) -> str | None:
    """The canonical config string of what parse_config makes of ``cfg`` (None: refused)."""
    from rocke.dispatch.gemm.selector import config_string, parse_config
    from rocke.instances.common.gemm_universal import (
        TileSpec,
        TraitSpec,
        UniversalGemmSpec,
    )

    try:
        tile, trait = parse_config(cfg)
        spec = UniversalGemmSpec(
            name="cfg", tile=TileSpec(**tile), trait=TraitSpec(**trait)
        )
    except (TypeError, ValueError):
        return None
    for k, v in trait.items():
        # a value of another kind than its field (a float or a string for an int, ...) is
        # Python's laxness, which a typed C++ field cannot copy: not a parity case
        want = type(getattr(TraitSpec(), k))
        if v is not None and want is not type(None) and type(v) is not want:
            return None
    return config_string(spec)


def cf32_table() -> dict[str, Any]:
    """The cf32.py constants that rocke/instance_gemm_cf32.h restates."""
    from rocke.dispatch.gemm import cf32 as C

    routes = sorted(set(C.CF32_COST) | set(C.CF32_ROUTE_ALIAS) | {"f8"})
    bodies = sorted(
        {b for r in C.CF32_COST.values() for b in r} | set(C._VP_BODIES) | {"RIW", "Z"}
    )
    cost = []
    for route in routes:
        for body in bodies:
            c = C.gemm_body_coef(body, route)
            cost.append(
                {"route": route, "body": body, "coef": None if c is None else list(c)}
            )
    split = []
    native = []
    for arch in ("gfx942", "gfx950"):
        for route in routes:
            split.append(
                {"arch": arch, "route": route, "mode": C.split_mode(arch, route)}
            )
            native.append(
                {
                    "arch": arch,
                    "route": route,
                    "lim": C.CF32_NATIVE_FIRST.get(arch, {}).get(route, 0.0),
                }
            )
    limits = []
    for arch, names in (
        ("gfx950", C.CF32_BODIES["gfx950"]),
        ("gfx942", tuple(sorted(C._VP_BODIES))),
    ):
        for name in names:
            tile, trait, block = C.cf32_body(name, arch)
            spec = _cf32_spec(tile, trait, block)
            limits.append({"arch": arch, "body": name, **C.gemm_launch_limits(spec)})
    return {
        "thresholds": {
            "sk_always_waves": C.CF32_SK_ALWAYS_WAVES,
            "sk_max_waves": C.CF32_SK_MAX_WAVES,
            "sk_max_tail": C.CF32_SK_MAX_TAIL,
            "small_max_waves": C.CF32_SMALL_MAX_WAVES,
        },
        "cost": cost,
        "split_mode": split,
        "native_first": native,
        "launch_limits": limits,
    }


def _cf32_spec(tile, trait, block):
    from rocke.instances.common.gemm_universal import DataSpec, UniversalGemmSpec

    return UniversalGemmSpec(
        name="cf32",
        tile=tile,
        trait=trait,
        data=DataSpec(dtype_a="bf16", dtype_b="bf16", dtype_c="fp32"),
        block_size=block,
    )


def build() -> dict[str, Any]:
    from rocke.helpers.split_k import num_cus

    _clean_env()
    rows = []
    for c in cases():
        rows.append({**c, "cus": num_cus(c["arch"]), **python_pick(c)})
    return {
        "_comment": (
            "Generated by tests/dispatch/dispatch_tests/gemm/"
            "test_gemm_dispatch_cpp_parity.py --regenerate. Read by that test and by the "
            "C++ test rocke_gemm_dispatch_parity. Do not edit by hand."
        ),
        "dispatch": rows,
        "configs": [{"cfg": c, "canonical": python_config(c)} for c in CONFIGS],
        "cf32": cf32_table(),
    }


def _dump(doc: dict[str, Any]) -> str:
    """One row per line, so a regenerate diff names the changed requests."""
    lines = ["{"]
    keys = list(doc)
    for i, key in enumerate(keys):
        tail = "," if i + 1 < len(keys) else ""
        value = doc[key]
        if key in ("dispatch", "configs"):
            rows = [json.dumps(r, separators=(",", ":")) for r in value]
            lines.append(f' "{key}": [')
            lines.extend(
                f"  {r}{',' if j + 1 < len(rows) else ''}" for j, r in enumerate(rows)
            )
            lines.append(f" ]{tail}")
        else:
            lines.append(f' "{key}": {json.dumps(value, sort_keys=True)}{tail}')
    lines.append("}")
    return "\n".join(lines) + "\n"


def _recorded() -> dict[str, Any]:
    return json.loads(VECTORS.read_text(encoding="utf-8"))


_CASES = cases()


def test_grid_is_the_recorded_grid():
    keys = ("M", "N", "K", "arch", "dtype", "layout")
    got = [tuple(r[k] for k in keys) for r in _recorded()["dispatch"]]
    want = [tuple(c[k] for k in keys) for c in _CASES]
    assert got == want, "the request grid changed\n" + rerecord_hint(GOLDEN_NAME)


@pytest.mark.parametrize(
    "i",
    range(len(_CASES)),
    ids=[
        f"{c['arch']}-{c['dtype']}-{c['layout']}-{c['M']}x{c['N']}x{c['K']}"
        for c in _CASES
    ],
)
def test_dispatch_matches_recorded(i, monkeypatch):
    from rocke.helpers.split_k import num_cus

    for k in [k for k in os.environ if k.startswith("ROCKE_GEMM_")]:
        monkeypatch.delenv(k)
    row = _recorded()["dispatch"][i]
    case = _CASES[i]
    want = {k: v for k, v in row.items() if k not in case and k != "cus"}
    assert row["cus"] == num_cus(case["arch"])
    assert (
        python_pick(case) == want
    ), f"the Python pick of {case} changed\n" + rerecord_hint(GOLDEN_NAME)


def test_aliases_pick_what_their_dtype_picks():
    """normalize_dtype aliases are the same request: the C++ test then holds the C++
    dispatcher to the alias rows too."""
    rows = _recorded()["dispatch"]
    by_key = {
        (r["M"], r["N"], r["K"], r["arch"], r["dtype"], r["layout"]): r for r in rows
    }
    canon = {
        "half": "fp16",
        "f16": "fp16",
        "F16": "fp16",
        "FP16": "fp16",
        "BF16": "bf16",
    }
    checked = 0
    for r in rows:
        if r["dtype"] not in canon:
            continue
        base = by_key[
            (r["M"], r["N"], r["K"], r["arch"], canon[r["dtype"]], r["layout"])
        ]
        strip = ("dtype",)
        assert {k: v for k, v in r.items() if k not in strip} == {
            k: v for k, v in base.items() if k not in strip
        }, (r, base)
        checked += 1
    assert checked == len(ALIAS_SHAPES) * len(ALIASES) * 2


def test_configs_match_recorded():
    rec = _recorded()["configs"]
    assert [r["cfg"] for r in rec] == list(CONFIGS), rerecord_hint(GOLDEN_NAME)
    for r in rec:
        assert (
            python_config(r["cfg"]) == r["canonical"]
        ), f"parse_config({r['cfg']!r}) changed\n" + rerecord_hint(GOLDEN_NAME)


def test_cf32_matches_recorded():
    assert cf32_table() == _recorded()["cf32"], (
        "a cf32.py constant changed: mirror it in cpp/instances/common/gemm_cf32.cpp / "
        "rocke/instance_gemm_cf32.h\n" + rerecord_hint(GOLDEN_NAME)
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--regenerate"]:
        VECTORS.write_text(_dump(stamp_fingerprint(build())), encoding="utf-8")
    else:
        sys.exit("usage: test_gemm_dispatch_cpp_parity.py --regenerate")
