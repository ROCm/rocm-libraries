#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Helpers shared by the plan-driven bundle generators.

The batchnorm inference generator imports these. The convolution forward and
SDPA backward generators hold their own copies of the same functions; they move
here when those generators are next changed.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import support_sidecar  # noqa: E402
from bundle_discovery import SWEEP_SUPPORT_NAME  # noqa: E402

# --------------------------------------------------------------------------
# Graph templates
# --------------------------------------------------------------------------

PER_TENSOR_PLACEHOLDERS = ("dims", "strides", "data_type")


def ph(name):
    return "${case." + name + "}"


def tensor_template(uid, name, virtual, **extra):
    """A template tensor whose dims, strides and data type come from the case."""
    t = {
        "data_type": ph("data_type"),
        "dims": ph("dims"),
        "name": name,
        "strides": ph("strides"),
        "uid": uid,
        "virtual": virtual,
    }
    t.update(extra)
    return t


def placeholders(tpl):
    """Case-wide placeholder paths of a template (not the per-tensor ones)."""
    found = set()

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, str) and v.startswith("${case.") and v.endswith("}"):
            path = v[len("${case.") : -1]
            if path not in PER_TENSOR_PLACEHOLDERS:
                found.add(path)

    walk(tpl)
    return found


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------


def seed(case_id, uid):
    """Fill seed of one tensor (or of the case, with uid "case"), from the id."""
    return (
        int(hashlib.sha1(f"{case_id}/{uid}".encode()).hexdigest()[:8], 16) % (2**31 - 1)
        + 1
    )


def recipe(spec, seed_value):
    """``metadata.inputs`` entry of a ("fixed", value) or ("free", lo, hi) spec."""
    if spec[0] == "fixed":
        return {"kind": "fixed", "value": spec[1], "seed": seed_value}
    return {"kind": "free", "lo": spec[1], "hi": spec[2], "seed": seed_value}


def tok(v):
    return "x".join(str(i) for i in v)


def numel(dims):
    return math.prod(dims)


def strides(dims, layout, extra=()):
    """Strides of ``dims`` (N, C, spatial...) channels-first ('cf') or
    channels-last ('cl'). ``extra`` pads each dim's extent before the stride of
    the next-slower dim is computed, which gives non-packed tensors."""
    r = len(dims) - 2
    spatial = list(range(r + 1, 1, -1))  # fastest first
    order = spatial + [1, 0] if layout == "cf" else [1] + spatial + [0]
    st = [0] * len(dims)
    acc = 1
    for dim in order:
        st[dim] = acc
        acc *= dims[dim] + (extra[dim] if extra else 0)
    return st


def canon(c, labels):
    """Stable key of a case: every field except the ``labels``."""
    return json.dumps(
        {k: v for k, v in sorted(c.items()) if k not in labels}, sort_keys=True
    )


def short_hash(key):
    return hashlib.sha1(key.encode()).hexdigest()[:6]


def purpose(probe_reasons, regression):
    """probe, regression (pins an escaped bug; claimed like a claim) or claim."""
    if probe_reasons:
        return "probe"
    return "regression" if regression else "claim"


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def dump(obj):
    return json.dumps(obj, indent=2, sort_keys=False) + "\n"


def sidecar_text(bundle_dir, levels, level, sub, claim_ids):
    """The ``support.json`` of the sweep ``sub`` in ``level``. Claims are harvested,
    never written by a generator: the existing sidecars of the same sweep in every
    level keep the claims of the cases in ``claim_ids``, so regenerating, or a case
    moving to another level, does not erase a harvest."""
    claims = set()
    for lv in levels:
        old = bundle_dir / lv / sub / SWEEP_SUPPORT_NAME
        claims |= {c for c in support_sidecar.load(old) if c.case in claim_ids}
    return support_sidecar.render(bundle_dir / level / sub / SWEEP_SUPPORT_NAME, claims)
