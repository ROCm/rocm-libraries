# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The static default order of the hipDNN batchnorm AOT engines.

Which of the serving instances of an engine runs first when no ranker or autotune sweep
decides: a boosted-tree model (``batchnorm_default_order/<arch>_batchnorm_<op>.json``)
predicts, from the problem, the instance's fields and the launch plan it makes
(:func:`order_features`, all integers), the log of the instance's time relative to the best
instance of the problem. The instance with the smallest prediction runs first.

The model is data, fitted offline on the shipped catalog's measured times (see the file's
``provenance``); the native pack restates exactly this evaluation (``BatchnormAotOrder.hpp``,
generated from the same files) and the golden vectors pin the two together. All inputs are
integers, thresholds are integers (``x <= threshold`` goes left) and the leaf values are
summed in tree order, so Python and C++ produce the same double.

``order_score`` is a number in ``(0, 1]`` that grows as the prediction falls: the engine
scores a kernel ``priority + order_score + TIE_WEIGHT * catalog_order`` (the last term is the
catalog order of the pack, the deterministic tie-break).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

__all__ = [
    "FEATURES",
    "TIE_WEIGHT",
    "load_model",
    "model_path",
    "order_features",
    "order_prediction",
    "order_score",
]

_MODEL_DIR = Path(__file__).resolve().with_name("batchnorm_default_order")
_OPS = ("infer", "fwd_train", "bwd")
#: Weight of the catalog order in the engine's score.
TIE_WEIGHT = 1e-6
#: The prediction is clamped to this range before it becomes a score.
PREDICTION_FLOOR = -1.0
PREDICTION_CEIL = 100.0

_FAMILIES = ("dyn", "flat", "split", "nhwc", "mcw", "ro", "bwd")
_ROLES = ("main", "infer", "fused", "reduce", "apply")
_DTYPES = ("fp16", "bf16", "fp32")
_ELEMENT_BYTES = {"fp16": 2, "bf16": 2, "fp32": 4}
_GEOMETRY = (
    "block_size",
    "vec",
    "channels_per_block",
    "n_groups",
    "fast_reduce",
    "unroll",
    "aligned",
    "tx",
    "regs",
    "waves",
    "cpw",
    "npw",
    "slots",
    "reg_chunks",
    "recompute_stats",
)

#: The model's inputs, in order. ``bl*`` are bit lengths; ``bpc`` / ``bpt`` / ``chanCtas`` are
#: integer quotients of the main launch; the last five describe how the problem's extents fit
#: the kernel's tiles (channel tiles of an NHWC kernel, the spatial tiles of a one-block kernel).
FEATURES = (
    ("N", "C", "HW", "M", "blN", "blC", "blHW", "blM", "blBytes")
    + ("nhwc", "outF32", "saved", "dtype", "family", "role")
    + tuple("i_" + name for name in _GEOMETRY)
    + (
        "nSteps",
        "gridMain",
        "gridFirst",
        "blockMain",
        "fills",
        "workspace",
        "statsLaunches",
        "geomRank",
        "bytesPerCta",
        "bytesPerThread",
        "ctasPerChannel",
        "tilesPerRow",
        "tileUtilPct",
        "hwModVec",
        "hwTilePct",
        "mModBlockVec",
        "i_ragged",
    )
)


def model_path(arch: str, op: str) -> Path:
    if op not in _OPS:
        raise ValueError(f"no batchnorm engine for operation {op!r}")
    return _MODEL_DIR / f"{arch}_batchnorm_{op}.json"


@lru_cache(maxsize=None)
def load_model(arch: str, op: str) -> dict:
    """The parsed model file of engine ``(arch, op)``."""
    doc = json.loads(model_path(arch, op).read_text(encoding="utf-8"))
    if tuple(doc["features"]) != FEATURES:
        raise ValueError(f"{model_path(arch, op).name}: features differ from FEATURES")
    return doc


def order_features(spec, problem, plan) -> list[int]:
    """The model input of ``spec`` on ``problem``, ``plan`` being
    ``batchnorm_aot_plan(spec, problem)``."""
    n, c, h, w = int(problem.n), int(problem.c), int(problem.h), int(problem.w)
    hw = h * w
    m = n * hw
    nbytes = m * c * _ELEMENT_BYTES[problem.dtype]
    first, main = plan.steps[0], plan.steps[-1]
    tx, vec, block = int(spec.tx), int(spec.vec), int(spec.block_size)
    v = max(1, vec)
    bv = max(1, block * v)
    tile = max(1, tx * vec)
    tiles = -(-c // tile) if tx else 0
    grid_main = main.grid[0] * main.grid[1] * main.grid[2]
    grid_first = first.grid[0] * first.grid[1] * first.grid[2]
    ctas = max(1, grid_main)
    threads = ctas * max(1, main.block)
    return (
        [
            n,
            c,
            hw,
            m,
            n.bit_length(),
            c.bit_length(),
            hw.bit_length(),
            m.bit_length(),
            nbytes.bit_length(),
            int(problem.layout == "NHWC"),
            int(problem.out_dtype != "same"),
            int(bool(problem.saved)) if problem.op != "infer" else 0,
            _DTYPES.index(problem.dtype),
            _FAMILIES.index(spec.kernel_family),
            _ROLES.index(spec.role),
        ]
        + [int(getattr(spec, name)) for name in _GEOMETRY]
        + [
            len(plan.steps),
            grid_main,
            grid_first,
            main.block,
            len(plan.memset_spans()),
            plan.workspace_bytes,
            plan.stats_launches,
            int(spec.geom_rank),
            nbytes // ctas,
            nbytes // threads,
            grid_main // max(1, c),
            tiles,
            (c * 100) // (tiles * tile) if tiles else 0,
            hw % v,
            (
                (hw * 100) // (-(-hw // bv) * bv)
                if spec.kernel_family in ("dyn", "bwd")
                else 0
            ),
            m % bv if block else 0,
            int(spec.ragged),
        ]
    )


def order_prediction(model: dict, features) -> float:
    """The model's predicted log time ratio: the base plus the leaf each tree reaches, summed
    in tree order."""
    total = float(model["base"])
    for tree in model["trees"]:
        node = 0
        feature, threshold = tree["feature"], tree["threshold"]
        while feature[node] >= 0:
            node = (
                tree["left"][node]
                if features[feature[node]] <= threshold[node]
                else tree["right"][node]
            )
        total += tree["value"][node]
    return total


def order_score(model: dict, features) -> float:
    """A score in ``(0, 1]``, higher for a lower prediction (the model's part of the
    engine's score)."""
    prediction = min(
        max(order_prediction(model, features), PREDICTION_FLOOR), PREDICTION_CEIL
    )
    return 1.0 / (2.0 + prediction)
