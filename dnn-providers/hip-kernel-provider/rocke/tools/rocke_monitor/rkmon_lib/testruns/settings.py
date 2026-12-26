# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The test runs feature's settings (deploy keys `features.test_runs.*`), read in this one place, each with its default.

The running configuration holds no `features.test_runs` until the deploy schema names it, so every reader here goes
around the strict mapping (as config.older does): a configuration that holds nothing reads as the feature off.

- `raw(cfg) -> dict`: config `features.test_runs` as the settings hold it; {} when they hold none.
- `enabled(cfg) -> bool`: `features.test_runs.enabled` is true (default false).
- CONTEXTS: each context's name -> its kind (`pull_request` or `scheduled`).
- POINTS: the hook points, in the order a run meets them.
- `hook(cfg, point, context=None) -> str | None`: the hook reference named for POINT (`hooks.<point>`), and for the
  plan a context's own `plan` first; None when none is named.
- `backends(cfg) -> {name: backend}`: each backend over its type's defaults: `slots` (1, local), and `storage` with
  `envs` (None: the backend's own place) and `allow_writable_parents` (false).
- `environments(cfg) -> {name: [component]}`: each environment's components, in order.
- `runners(cfg) -> [runner]`: each runner over its defaults (`accelerator` None, `devices` 0 without an accelerator and
  1 with one, `exclusive_machine` false, `labels` {}, `placement` {}).
- `context(cfg, name) -> dict`: context NAME over its defaults: `kind`, `enabled` (false), `plan` (None),
  `plan_options` ({}), `runners` (the names, with `all` spelled out), `blocking_runners` ([]),
  `non_blocking_runners` ([]), `label_overrides` ({}), `infra_retries` (1 for review, 3 otherwise).
- `counted_runners(ctx) -> [name]`: the runners whose blocking jobs a context's gate counts: review's
  `blocking_runners`, a scheduled context's `runners` less its `non_blocking_runners`.
"""

from __future__ import annotations

CONTEXTS = {"review": "pull_request", "nightly": "scheduled", "weekly": "scheduled"}
POINTS = ("plan", "preflight", "prepare", "parse", "classify")
INFRA_RETRIES = {"pull_request": 1, "scheduled": 3}
BACKEND_DEFAULTS = {"local": {"slots": 1}}
STORAGE_DEFAULTS = {"envs": None, "allow_writable_parents": False}


def _map(value) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value) -> list:
    return list(value) if isinstance(value, list) else []


def raw(cfg) -> dict:
    """Config `features.test_runs` as the settings hold it; {} when they hold none."""
    feats = dict.get(cfg, "features") if isinstance(cfg, dict) else None
    return _map(dict.get(feats, "test_runs") if isinstance(feats, dict) else None)


def enabled(cfg) -> bool:
    """`features.test_runs.enabled` is true."""
    return raw(cfg).get("enabled") is True


def hook(cfg, point: str, context: str | None = None) -> str | None:
    """The hook reference for POINT; for the plan, the context's own `plan` first."""
    if point not in POINTS:
        raise ValueError(f"{point} is no hook point")
    if point == "plan" and context:
        own = _map(_map(raw(cfg).get("contexts")).get(context)).get("plan")
        if own:
            return str(own)
    ref = _map(raw(cfg).get("hooks")).get(point)
    return str(ref) if ref else None


def backends(cfg) -> dict:
    """Each backend over its type's defaults."""
    out = {}
    for name, b in _map(raw(cfg).get("backends")).items():
        b = _map(b)
        kind = str(b.get("type") or "")
        storage = dict(STORAGE_DEFAULTS, **_map(b.get("storage")))
        storage["allow_writable_parents"] = storage["allow_writable_parents"] is True
        out[str(name)] = {
            **BACKEND_DEFAULTS.get(kind, {}),
            **b,
            "type": kind,
            "storage": storage,
        }
    return out


def environments(cfg) -> dict:
    """Each environment's components, in order."""
    return {
        str(name): [_map(c) for c in _list(_map(env).get("components"))]
        for name, env in _map(raw(cfg).get("environments")).items()
    }


def runners(cfg) -> list[dict]:
    """Each runner over its defaults."""
    out = []
    for r in _list(raw(cfg).get("runners")):
        r = _map(r)
        acc = r.get("accelerator") or None
        out.append(
            {
                "exclusive_machine": False,
                "labels": {},
                "placement": {},
                **r,
                "name": str(r.get("name") or ""),
                "accelerator": acc,
                "devices": int(r.get("devices") or (1 if acc else 0)),
            }
        )
    return out


def context(cfg, name: str) -> dict:
    """Context NAME over its defaults, `runners` spelled out."""
    if name not in CONTEXTS:
        raise ValueError(f"{name} is no context of test runs")
    c = _map(_map(raw(cfg).get("contexts")).get(name))
    kind = CONTEXTS[name]
    names = [r["name"] for r in runners(cfg)]
    listed = c.get("runners")
    return {
        "plan": None,
        "plan_options": {},
        "label_overrides": {},
        "infra_retries": INFRA_RETRIES[kind],
        **c,
        "name": name,
        "kind": kind,
        "enabled": c.get("enabled") is True,
        "runners": names if listed == "all" else [str(r) for r in _list(listed)],
        "blocking_runners": [str(r) for r in _list(c.get("blocking_runners"))],
        "non_blocking_runners": [str(r) for r in _list(c.get("non_blocking_runners"))],
    }


def counted_runners(ctx: dict) -> list[str]:
    """The runners whose blocking jobs the context's gate counts."""
    if ctx["kind"] == "pull_request":
        return list(ctx["blocking_runners"])
    skip = set(ctx["non_blocking_runners"])
    return [r for r in ctx["runners"] if r not in skip]
