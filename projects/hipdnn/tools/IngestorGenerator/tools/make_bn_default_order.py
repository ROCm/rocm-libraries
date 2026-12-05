#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Write the C++ tables of the batchnorm static default order from rocKE's model files.

The model of each engine is data in rocKE (``dispatch/batchnorm_default_order/
<arch>_batchnorm_<op>.json``, evaluated by ``dispatch/batchnorm_default_order.py``). The native
pack evaluates the same trees; this tool flattens the three models of an architecture into the
generated header ``packs/BatchnormAotOrderModel.hpp`` (one set of arrays per operation: node
feature, integer threshold, absolute child indices, leaf value, and the root of every tree).

Regenerate after a model change::

    python tools/make_bn_default_order.py --rocke-root "$ROCKE" \\
        --output "$PROVIDER"/src/engines/kernel_ingestor_engine/packs/BatchnormAotOrderModel.hpp
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import make_bn_aot_config as _cfg  # noqa: E402

_CPP_OPS = {"infer": "INFER", "fwd_train": "FWD_TRAIN", "bwd": "BWD"}


def _flatten(model: dict) -> dict:
    """One model as flat node arrays with absolute child indices."""
    feature, threshold, left, right, value, roots = [], [], [], [], [], []
    for tree in model["trees"]:
        offset = len(feature)
        roots.append(offset)
        for i in range(len(tree["feature"])):
            feature.append(tree["feature"][i])
            threshold.append(tree["threshold"][i])
            leaf = tree["feature"][i] < 0
            left.append(-1 if leaf else offset + tree["left"][i])
            right.append(-1 if leaf else offset + tree["right"][i])
            value.append(tree["value"][i])
    return dict(
        base=model["base"],
        feature=feature,
        threshold=threshold,
        left=left,
        right=right,
        value=value,
        roots=roots,
    )


def _array(name: str, ctype: str, values: list, literal) -> list:
    lines = [f"inline constexpr std::array<{ctype}, {len(values)}> {name}{{"]
    for start in range(0, len(values), 12):
        chunk = ", ".join(literal(v) for v in values[start : start + 12])
        lines.append(f"    {chunk},")
    lines.append("};")
    return lines


def _int(v: int) -> str:
    return f"{v}LL" if abs(v) >= 2**31 else str(v)


def _real(v: float) -> str:
    return repr(float(v))


def render(arch: str) -> str:
    import dispatch.batchnorm_default_order as order

    out = [
        "// Copyright © Advanced Micro Devices, Inc., or its affiliates.",
        "// SPDX-License-Identifier:  MIT",
        "",
        "#pragma once",
        "",
        "// clang-format off",
        "// GENERATED, do not edit: projects/hipdnn/tools/IngestorGenerator/tools/",
        "// make_bn_default_order.py from rocke/library/dispatch/batchnorm_default_order/*.json.",
        "// The boosted trees of the batchnorm static default order (BatchnormAotOrder.hpp).",
        "",
        "#include <array>",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "namespace hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot::order_model",
        "{",
        "",
        f"inline constexpr size_t FEATURE_COUNT = {len(order.FEATURES)};",
        "",
    ]
    for op in _cfg.OPS:
        flat = _flatten(order.load_model(arch, op))
        name = _CPP_OPS[op]
        out.append(f"// {op}: {len(flat['roots'])} trees, {len(flat['feature'])} nodes")
        out.append(f"inline constexpr double {name}_BASE = {_real(flat['base'])};")
        out += _array(f"{name}_FEATURE", "int32_t", flat["feature"], str)
        out += _array(f"{name}_THRESHOLD", "int64_t", flat["threshold"], _int)
        out += _array(f"{name}_LEFT", "int32_t", flat["left"], str)
        out += _array(f"{name}_RIGHT", "int32_t", flat["right"], str)
        out += _array(f"{name}_VALUE", "double", flat["value"], _real)
        out += _array(f"{name}_ROOTS", "int32_t", flat["roots"], str)
        out.append("")
    out += [
        "} // namespace hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot::order_model",
        "",
    ]
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rocke-root", type=Path, default=_cfg.DEFAULT_ROCKE_ROOT)
    parser.add_argument("--arch", default=_cfg.DEFAULT_ARCH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    _cfg._bind_rocke(args.rocke_root)
    _cfg.check_arch(parser, args.arch)
    args.output.write_text(render(args.arch), encoding="utf-8", newline="")
    print(f"order model tables written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
