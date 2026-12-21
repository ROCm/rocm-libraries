# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The tuned-family template end to end, on a toy kernel.

The smallest family built on :mod:`rocke.dispatch.tuning`: a request, a
kernel spec, a tuned-spec wrapper, a :class:`KnobSpace` subclass, and one
candidate per variant. ``rocke/dispatch/ARCHITECTURE.md`` section 14 walks
through the same pieces; attention (``library/dispatch/attention``) is the
production user.
"""

from __future__ import annotations

import unittest
from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace
from typing import Optional, Tuple

from rocke.dispatch.core import (
    Capability,
    CandidateRegistry,
    KernelId,
    PinRefused,
    make_kernel_id,
    pin_to_spec,
)
from rocke.dispatch.tuning import (
    KnobSpace,
    gated,
    make_tuned_candidate,
    normalize_knobs,
    sample_count,
    values,
)
from rocke.dispatch.tuning.testing import TuningContractError, assert_tuning_contract
from rocke.tests.arch_marks import arch_specific

ABI = "rocke-toy/v1"

# The toy family names gfx950 as a fixed label. The tuning mechanics under test
# do not depend on the arch, so one arch is enough.
_toy_arch = arch_specific(
    ("gfx950",), reason="toy family fixture: the arch is a fixed label, not behavior"
)


# -------------------------------------------------------------- the request
@dataclass(frozen=True)
class ToyRequest:
    m: int
    arch: str = "gfx950"
    dtype: str = "bf16"
    algorithm: str = "auto"
    spec_id: str = "auto"
    tuning_id: str = "auto"
    tuning_knobs: Tuple[Tuple[str, object], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "tuning_knobs", normalize_knobs(self.tuning_knobs))

    def normalized(self) -> dict:
        return asdict(self)

    def dims(self):
        return {"m": int(self.m)}

    def features(self):
        return frozenset()


# ----------------------------------------------------------- the kernel spec
@dataclass(frozen=True)
class ToyKernel:
    m: int
    tile: int
    unroll: int = 1
    prefetch: bool = False
    prefetch_depth: int = 1  # read only while prefetch is on
    swizzle: Optional[bool] = None  # None: resolved_swizzle() decides
    waves_per_eu: int = 2

    def __post_init__(self):
        if self.unroll not in (1, 2, 4):
            raise ValueError(f"unroll must be 1, 2 or 4, got {self.unroll}")

    def resolved_swizzle(self) -> bool:
        return self.swizzle if self.swizzle is not None else self.tile >= 128


@dataclass(frozen=True)
class ToyTunedSpec:
    arch: str
    candidate_name: str
    tuning_id: str
    variant_id: str
    config_key: str
    knobs: Tuple[Tuple[str, object], ...]
    kernel: ToyKernel

    def identity(self) -> dict:
        return {"arch": self.arch, "kernel": asdict(self.kernel)}

    def launch_grid(self):
        return (-(-self.kernel.m // self.kernel.tile), 1, 1)

    def launch_block(self):
        return (256, 1, 1)


# ------------------------------------------------------------- the space
AXES = (
    values("unroll", 1, (1, 2, 4)),
    gated("prefetch", {"prefetch_depth": (1, 2, 3)}),
    values("swizzle", None, (True, False)),
)


@dataclass(frozen=True)
class ToySpace(KnobSpace):
    # The occupancy hint is swept outside the walk and shown in the id stem.
    outer_knob = "waves_per_eu"

    def axes(self, base):
        return AXES

    def build(self, base, knobs):
        return replace(base, **knobs)

    def inert(self, base, kernel):
        if (
            kernel.swizzle is not None
            and kernel.swizzle == replace(kernel, swizzle=None).resolved_swizzle()
        ):
            return {"swizzle": "restates its policy"}
        return {}

    def validate(self, base, kernel):
        if kernel.unroll * kernel.tile > 256:
            return False, "unroll x tile exceeds the register budget"
        return True, "ok"

    def defaults(self, base, kernel):
        # Everything the knobs are a delta against, minus the problem (m).
        return {k: v for k, v in asdict(base).items() if k != "m"}

    def outer_default(self, base):
        return base.waves_per_eu

    def outer_values(self, base, level):
        tried = (2, 4) if level == "production" else (1, 2, 3, 4)
        return (base.waves_per_eu,) + tuple(v for v in tried if v != base.waves_per_eu)

    def stem(self, kernel):
        return f"{self.variant_id}_wpe{kernel.waves_per_eu}"

    def stem_prefix(self):
        return f"{self.variant_id}_wpe"

    def wrap(self, base, kernel, knobs, key, tid):
        return ToyTunedSpec(
            arch=self.arch,
            candidate_name=self.candidate_name,
            tuning_id=tid,
            variant_id=self.variant_id,
            config_key=key,
            knobs=knobs,
            kernel=kernel,
        )


# ------------------------------------------------------------ the candidates
def _candidate(tile: int, space_type=ToySpace, base_fn=None, **hooks):
    variant_id = f"tile{tile}"
    name = f"toy_gfx950_{variant_id}"

    def default_base(req: ToyRequest) -> ToyKernel:
        if int(req.m) <= 0:
            raise ValueError("m must be positive")
        return ToyKernel(m=int(req.m), tile=tile)

    return make_tuned_candidate(
        name=name,
        family="toy",
        algorithm="toy_tuned",
        spec_id=f"gfx950_{variant_id}",
        abi_version=ABI,
        priority=30,
        capability=Capability(arches=("gfx950",), dtypes=("bf16",)),
        space=space_type(
            abi=ABI,
            arch="gfx950",
            path="toy",
            variant_id=variant_id,
            candidate_name=name,
        ),
        base=base_fn or default_base,
        request_errors=lambda req: [],
        signature=lambda spec: (),
        build=lambda spec, arch: spec.kernel,
        bind_torch=lambda request, spec, tensors, **kw: None,
        grid=lambda spec, req: spec.launch_grid(),
        **hooks,
    )


def _registry(space_type=ToySpace) -> CandidateRegistry:
    registry = CandidateRegistry("toy")
    for tile in (64, 128):
        registry.register(_candidate(tile, space_type))
    return registry


def _kid(req, candidate, spec) -> KernelId:
    return make_kernel_id(req, candidate, spec, op="toy")


@_toy_arch
class TestToyFamily(unittest.TestCase):
    def test_every_candidate_keeps_the_contract(self):
        for candidate in _registry().candidates():
            with self.subTest(candidate=candidate.name):
                counts = assert_tuning_contract(
                    candidate,
                    [ToyRequest(m=1024), ToyRequest(m=100)],
                    other_requests=[ToyRequest(m=4096)],
                    default_knobs={"unroll": 1, "prefetch_depth": 3},
                    refused_knobs=[{"unroll": 3}, {"tile": 32}, {"not_a_knob": 1}],
                )
                self.assertGreater(counts["replays"], 0)
                self.assertGreater(counts["portable"], 0)

    def test_restated_policy_and_gateless_sub_knobs_are_dropped(self):
        candidate = _registry().get("toy_gfx950_tile128")
        req = ToyRequest(m=1024, algorithm="toy_tuned", spec_id="gfx950_tile128")
        default = candidate.select_spec(req)
        for knobs in ({"swizzle": True}, {"prefetch_depth": 2}):
            with self.subTest(knobs=knobs):
                self.assertEqual(
                    candidate.select_spec(replace(req, tuning_knobs=knobs)), default
                )
        kept = candidate.select_spec(
            replace(req, tuning_knobs={"prefetch": True, "prefetch_depth": 2})
        )
        self.assertEqual(dict(kept.knobs), {"prefetch": True, "prefetch_depth": 2})

    def test_opt_in_and_the_validator_gate(self):
        candidate = _registry().get("toy_gfx950_tile128")
        self.assertFalse(candidate.admits(ToyRequest(m=1024))[0])
        req = ToyRequest(m=1024, algorithm="toy_tuned", spec_id="gfx950_tile128")
        ok, why = candidate.admits(replace(req, tuning_knobs={"unroll": 4}))
        self.assertFalse(ok)
        self.assertIn("register budget", why)

    def test_the_request_base_is_memoized_across_resolution_sweep_and_sample(self):
        calls = []

        def base(req):
            calls.append(req)
            return ToyKernel(m=int(req.m), tile=64)

        candidate = _candidate(64, base_fn=base)
        req = ToyRequest(m=1024, algorithm="toy_tuned", spec_id="gfx950_tile64")
        self.assertTrue(candidate.admits(req)[0])
        candidate.select_spec(replace(req))
        tuple(candidate.sweep_space(req))
        tuple(candidate.sample_space(req, 2, 3))
        self.assertEqual(calls, [req])

        candidate.select_spec(replace(req, m=2048))
        self.assertEqual([call.m for call in calls], [1024, 2048])

    def test_sweep_results_pin_their_spec(self):
        registry = _registry()
        results = list(registry.iter_dispatch_all(ToyRequest(m=1024), kernel_id=_kid))
        self.assertTrue(results)
        for result in results:
            self.assertEqual(result.kernel_id.tuning_id, result.spec.tuning_id)
            self.assertEqual(result.request.tuning_knobs, result.spec.knobs)
            self.assertEqual(result.candidate.select_spec(result.request), result.spec)
        hashes = {r.kernel_id.request_hash for r in results}
        self.assertEqual(len(hashes), len(results))


@_toy_arch
class TestStalePins(unittest.TestCase):
    def test_a_pin_that_no_longer_resolves_raises_and_never_falls_back(self):
        registry = _registry()
        req = ToyRequest(m=1024, algorithm="toy_tuned", spec_id="gfx950_tile64")
        stored = registry.get("toy_gfx950_tile64").select_spec(
            replace(req, tuning_knobs={"unroll": 2})
        )
        pin = replace(req, tuning_id=stored.tuning_id, tuning_knobs=stored.knobs)
        self.assertEqual(registry.select(pin).select_spec(pin), stored)
        for label, stale, reason in (
            (
                "removed",
                replace(pin, spec_id="gfx950_tile32"),
                "no registered candidate",
            ),
            ("mismatch", replace(pin, tuning_knobs={"unroll": 4}), "canonicalize to"),
            (
                "unknown",
                replace(pin, tuning_knobs=(), tuning_id="tile64_wpe2@" + "0" * 16),
                "unknown tuning_id",
            ),
        ):
            with self.subTest(label), self.assertRaises(PinRefused) as raised:
                registry.select(stale)
            self.assertIn(reason, str(raised.exception))

    def test_bad_knob_values_fail_when_the_request_is_built(self):
        with self.assertRaisesRegex(TypeError, "JSON scalar"):
            ToyRequest(m=8, tuning_knobs={"unroll": [2]})

    def test_adding_a_declared_default_intentionally_rekeys_every_config(self):
        class AddedDefaultSpace(ToySpace):
            def defaults(self, base, kernel):
                return {**super().defaults(base, kernel), "future_default": False}

        req = ToyRequest(m=1024, algorithm="toy_tuned", spec_id="gfx950_tile64")
        old = _candidate(64)
        upgraded = _candidate(64, AddedDefaultSpace)
        stored = old.select_spec(replace(req, tuning_knobs={"unroll": 2}))
        pin = replace(req, tuning_id=stored.tuning_id, tuning_knobs=stored.knobs)

        ok, why = upgraded.admits(pin)
        self.assertFalse(ok)
        current = upgraded.select_spec(replace(pin, tuning_id="auto"))
        self.assertNotEqual(current.tuning_id, stored.tuning_id)
        self.assertIn(stored.tuning_id, why)
        self.assertIn(current.tuning_id, why)
        self.assertIn("re-sweep/revalidate", why)
        self.assertIn("no fallback", why)

    def test_an_unknown_bare_id_reports_the_current_default(self):
        candidate = _candidate(64)
        req = ToyRequest(m=1024, algorithm="toy_tuned", spec_id="gfx950_tile64")
        current = candidate.select_spec(req)
        stale = replace(req, tuning_id="tile64_wpe2@" + "0" * 16)

        ok, why = candidate.admits(stale)
        self.assertFalse(ok)
        self.assertIn(current.tuning_id, why)
        self.assertIn("re-swept/revalidated", why)
        self.assertIn("No fallback", why)

    def test_the_opt_in_refusal_names_both_selectors(self):
        candidate = _registry().get("toy_gfx950_tile128")
        ok, why = candidate.admits(ToyRequest(m=1024, spec_id="gfx950_tile128"))
        self.assertFalse(ok)
        self.assertIn("algorithm='toy_tuned'", why)


@_toy_arch
class TestPinToSpec(unittest.TestCase):
    def test_an_untuned_spec_clears_a_stale_pin(self):
        candidate = _registry().get("toy_gfx950_tile64")
        stale = ToyRequest(m=8, tuning_id="foo@bar", tuning_knobs={"unroll": 2})
        pinned = pin_to_spec(stale, candidate, SimpleNamespace(tuning_id=""))
        self.assertEqual((pinned.tuning_id, pinned.tuning_knobs), ("auto", ()))

    def test_knobs_that_do_not_normalize_raise(self):
        candidate = _registry().get("toy_gfx950_tile64")
        bad = SimpleNamespace(tuning_id="tile64_wpe2@k", knobs=(("unroll", [2]),))
        with self.assertRaises(TypeError):
            pin_to_spec(ToyRequest(m=8), candidate, bad)


@_toy_arch
class TestSampleCount(unittest.TestCase):
    def test_a_negative_sample_is_refused(self):
        self.assertEqual(sample_count("full", 0), 0)
        self.assertEqual(sample_count("production", 8), 0)
        with self.assertRaisesRegex(ValueError, ">= 0"):
            sample_count("full", -1)


class _LenientSpace(ToySpace):
    """A space whose walk emits non-canonical points: its axis declares the
    wrong default for ``unroll`` (so ``unroll=1`` restates the kernel's), and
    its ``is_valid`` only checks that the spec builds."""

    def axes(self, base):
        return (values("unroll", 99, (1, 2, 4)),) + AXES[1:]

    def is_valid(self, base, knobs):
        try:
            self.build(base, {**self.fixed(base), **knobs})
        except ValueError:
            return False
        return True


@_toy_arch
class TestFullWalk(unittest.TestCase):
    def test_the_full_walk_yields_each_config_once(self):
        space = _LenientSpace(
            abi=ABI,
            arch="gfx950",
            path="toy",
            variant_id="tile64",
            candidate_name="toy",
        )
        base = ToyKernel(m=1024, tile=64)
        ids = [s.tuning_id for s in space.stream(base, "full")]
        self.assertTrue(ids)
        self.assertEqual(len(ids), len(set(ids)))
        default_id = space.canonicalize(base, {})[0].tuning_id
        self.assertEqual(ids.count(default_id), 1)


@dataclass(frozen=True)
class _NoOuterSpace(ToySpace):
    """The same space with no outer knob and the default stem."""

    outer_knob = None

    def stem(self, kernel):
        return KnobSpace.stem(self, kernel)

    def stem_prefix(self):
        return KnobSpace.stem_prefix(self)


@_toy_arch
class TestOuterKnob(unittest.TestCase):
    def test_the_outer_knob_is_optional(self):
        candidate = _registry(_NoOuterSpace).get("toy_gfx950_tile64")
        assert_tuning_contract(candidate, [ToyRequest(m=1024)])
        req = ToyRequest(m=1024, algorithm="toy_tuned", spec_id="gfx950_tile64")
        spec = candidate.select_spec(req)
        self.assertEqual(spec.tuning_id, f"tile64@{spec.config_key}")
        ok, why = candidate.admits(replace(req, tuning_knobs={"waves_per_eu": 4}))
        self.assertFalse(ok)
        self.assertIn("not tunable", why)

    def test_equal_outer_values_of_another_type_are_one_config(self):
        candidate = _registry().get("toy_gfx950_tile64")
        req = ToyRequest(m=1024, algorithm="toy_tuned", spec_id="gfx950_tile64")
        by_int = candidate.select_spec(replace(req, tuning_knobs={"waves_per_eu": 4}))
        by_float = candidate.select_spec(
            replace(req, tuning_knobs={"waves_per_eu": 4.0})
        )
        self.assertEqual(by_int.tuning_id, by_float.tuning_id)
        self.assertEqual(by_int.tuning_id, f"tile64_wpe4@{by_int.config_key}")
        ok, why = candidate.admits(replace(req, tuning_knobs={"waves_per_eu": "4"}))
        self.assertFalse(ok)
        self.assertIn("takes int", why)


class _OuterInertSpace(ToySpace):
    """A drop rule that reads the outer knob: at the base's two waves per EU
    the kernel unrolls by 4 anyway, so ``unroll=4`` restates it there only."""

    outer_dependent_knobs = frozenset({"unroll"})

    def inert(self, base, kernel):
        inert = dict(super().inert(base, kernel))
        if kernel.unroll == 4 and kernel.waves_per_eu == 2:
            inert["unroll"] = "the policy at two waves per EU"
        return inert


class TestOuterDependentDrops(unittest.TestCase):
    def test_a_knob_dropped_at_one_outer_value_is_listed_at_the_others(self):
        candidate = _registry(_OuterInertSpace).get("toy_gfx950_tile64")
        assert_tuning_contract(candidate, [ToyRequest(m=1024)])
        space = _OuterInertSpace(
            abi=ABI,
            arch="gfx950",
            path="toy",
            variant_id="tile64",
            candidate_name="toy_gfx950_tile64",
        )
        base = ToyKernel(m=1024, tile=64)
        for level, outers in (("production", {4}), ("full", {1, 3, 4})):
            specs = list(space.stream(base, level))
            ids = [s.tuning_id for s in specs]
            self.assertEqual(len(ids), len(set(ids)), level)
            unrolled = {s.kernel.waves_per_eu for s in specs if s.kernel.unroll == 4}
            self.assertEqual(unrolled, outers, level)
            # Where it is dropped, the knob set is its unroll-less twin.
            at_two = {s.tuning_id for s in specs if s.kernel.waves_per_eu == 2}
            restated = space.canonicalize(base, {"unroll": 4, "waves_per_eu": 2})[0]
            self.assertIn(restated.tuning_id, at_two, level)
            self.assertEqual(restated.knobs, ())
        pinned = space.canonicalize(base, {"unroll": 4, "waves_per_eu": 3})[0]
        self.assertEqual(dict(pinned.knobs), {"unroll": 4, "waves_per_eu": 3})


class _IgnoresKnobs(ToySpace):
    """A broken space: pinned knobs are silently ignored."""

    def canonicalize(self, base, knobs):
        return super().canonicalize(base, {})


@_toy_arch
class TestTheKitCatchesBrokenSpaces(unittest.TestCase):
    def test_ignoring_pinned_knobs_is_caught(self):
        candidate = _registry(_IgnoresKnobs).get("toy_gfx950_tile64")
        with self.assertRaises(TuningContractError):
            assert_tuning_contract(candidate, [ToyRequest(m=1024)])


def _routed_registry(seen=None) -> CandidateRegistry:
    """Two non-opt-in tiles: ``auto`` goes to tile128 from m=512, else tile64."""

    def route(tile):
        def route_auto(req):
            if (tile == 128) == (req.m >= 512):
                return True, "ok"
            return False, f"auto takes the other tile at m={req.m}"

        return route_auto

    def precheck(req):
        if seen is not None:
            seen.append(req)
        return True, "ok"

    registry = CandidateRegistry("toy")
    for tile in (64, 128):
        registry.register(_candidate(tile, route_auto=route(tile), precheck=precheck))
    return registry


@_toy_arch
class TestRouteAuto(unittest.TestCase):
    def test_a_routed_candidate_answers_auto_with_its_default(self):
        registry = _routed_registry()
        for m, chosen in ((100, "toy_gfx950_tile64"), (1024, "toy_gfx950_tile128")):
            with self.subTest(m=m):
                req = ToyRequest(m=m)
                candidate = registry.select(req)
                self.assertEqual(candidate.name, chosen)
                self.assertFalse(candidate.opt_in)
                pinned = replace(req, algorithm="toy_tuned", spec_id=candidate.spec_id)
                self.assertEqual(
                    candidate.select_spec(req), candidate.select_spec(pinned)
                )
                other = next(c for c in registry.candidates() if c is not candidate)
                ok, why = other.admits(req)
                self.assertFalse(ok)
                self.assertIn("auto takes the other tile", why)

    def test_a_pin_bypasses_the_route_and_a_mismatched_selector_is_refused(self):
        registry = _routed_registry()
        tile64 = registry.get("toy_gfx950_tile64")
        pinned = ToyRequest(m=1024, spec_id="gfx950_tile64")
        self.assertTrue(tile64.admits(pinned)[0])
        knobbed = replace(pinned, tuning_knobs={"unroll": 2})
        self.assertEqual(dict(tile64.select_spec(knobbed).knobs), {"unroll": 2})
        ok, why = tile64.admits(ToyRequest(m=100, algorithm="other"))
        self.assertFalse(ok)
        self.assertIn("algorithm", why)
        with self.assertRaises(PinRefused):
            registry.select(replace(knobbed, tuning_knobs={"unroll": 3}))

    def test_sweeps_and_the_precheck_see_the_pinned_request(self):
        seen = []
        registry = _routed_registry(seen)
        tile128 = registry.get("toy_gfx950_tile128")
        req = ToyRequest(m=1024)
        self.assertTrue(tile128.admits(req)[0])
        self.assertEqual(
            (seen[-1].algorithm, seen[-1].spec_id), ("toy_tuned", "gfx950_tile128")
        )
        swept = list(tile128.sweep_space(req))
        self.assertEqual(swept[0], tile128.select_spec(req))
        self.assertTrue(list(tile128.sample_space(req, 2, 0)))
        # A sweep pins each candidate, so the route does not hide the other.
        results = registry.dispatch_all(req, kernel_id=_kid)
        self.assertEqual(
            {r.candidate.name for r in results},
            {"toy_gfx950_tile64", "toy_gfx950_tile128"},
        )
        for result in results:
            self.assertEqual(result.candidate.select_spec(result.request), result.spec)

    def test_without_route_auto_the_candidate_stays_opt_in(self):
        candidate = _candidate(64)
        self.assertTrue(candidate.opt_in)
        ok, why = candidate.admits(ToyRequest(m=100))
        self.assertFalse(ok)
        self.assertIn("opt-in", why)

    def _auto_knobs_candidate(self, tile, knobs):
        return _candidate(
            tile,
            route_auto=lambda req: (True, "ok"),
            auto_knobs=lambda req: knobs,
        )

    def test_auto_knobs_run_on_auto_only(self):
        for knobs, want in (({"unroll": 2}, {"unroll": 2}), ({}, {})):
            with self.subTest(knobs=knobs):
                candidate = self._auto_knobs_candidate(64, knobs)
                auto = candidate.select_spec(ToyRequest(m=1024))
                self.assertEqual(dict(auto.knobs), want)
                pinned = ToyRequest(m=1024, spec_id=candidate.spec_id)
                self.assertEqual(candidate.select_spec(pinned).knobs, ())

    def test_auto_knobs_that_do_not_resolve_raise_with_the_reason(self):
        # tile128 x unroll 4 exceeds the toy register budget, while tile128's
        # default builds: auto must not quietly run the default instead.
        candidate = self._auto_knobs_candidate(128, {"unroll": 4})
        with self.assertRaisesRegex(RuntimeError, "register budget"):
            candidate.admits(ToyRequest(m=1024))
        # A request the space cannot build at all is refused, not raised.
        ok, why = candidate.admits(ToyRequest(m=0))
        self.assertFalse(ok)
        self.assertIn("m must be positive", why)

    def test_auto_knobs_need_route_auto(self):
        with self.assertRaisesRegex(ValueError, "auto_knobs needs route_auto"):
            _candidate(64, auto_knobs=lambda req: {"unroll": 2})

    def test_auto_knobs_never_replace_the_callers_tuning_pin(self):
        # A family whose request check lets an auto request carry its own
        # knobs: the hook's stack must not silently replace them.
        candidate = self._auto_knobs_candidate(64, {"unroll": 2})
        mine = candidate.select_spec(ToyRequest(m=1024, tuning_knobs={"unroll": 4}))
        self.assertEqual(dict(mine.knobs), {"unroll": 4})
        # A stored tuning_id alone is a pin too.
        by_id = candidate.select_spec(ToyRequest(m=1024, tuning_id=mine.tuning_id))
        self.assertEqual(by_id, mine)

    def test_resolve_cache_distinguishes_equal_valued_knob_types(self):
        # Python treats 2 == 2.0 and 1 == True as equal cache keys; caching a
        # valid pin must not bypass type refusal for an equal-valued malformed
        # pin, and caching a refused pin must not poison the valid one.
        class _IntOnlySpace(ToySpace):
            def canonicalize(self, base, knobs):
                if "unroll" in knobs and type(knobs["unroll"]) is not int:
                    return None, f"unroll={knobs['unroll']!r} must be int"
                return super().canonicalize(base, knobs)

        candidate = _candidate(
            64, space_type=_IntOnlySpace, route_auto=lambda req: (True, "ok")
        )
        valid = ToyRequest(m=1024, tuning_knobs={"unroll": 2})
        bad = ToyRequest(m=1024, tuning_knobs={"unroll": 2.0})
        self.assertTrue(candidate.admits(valid)[0])
        ok, why = candidate.admits(bad)
        self.assertFalse(ok)
        self.assertIn("must be int", why)
        # Reverse order on a fresh candidate: refused 2.0 must not poison 2.
        fresh = _candidate(
            64, space_type=_IntOnlySpace, route_auto=lambda req: (True, "ok")
        )
        self.assertFalse(fresh.admits(bad)[0])
        self.assertTrue(fresh.admits(valid)[0])

    def test_resolve_base_and_knob_types_distinguish_equal_valued_types(self):
        from rocke.dispatch.tuning.axes import KnobAxis, knob_types, value_type_key

        def strict_base(req: ToyRequest) -> ToyKernel:
            if type(req.m) is not int or req.m <= 0:
                raise ValueError(f"m={req.m!r} must be a positive int")
            return ToyKernel(m=req.m, tile=64)

        cand = _candidate(64, base_fn=strict_base, route_auto=lambda req: (True, "ok"))
        self.assertTrue(cand.admits(ToyRequest(m=1))[0])
        ok, why = cand.admits(ToyRequest(m=True))
        self.assertFalse(ok)
        self.assertIn("must be a positive int", why)
        fresh = _candidate(64, base_fn=strict_base, route_auto=lambda req: (True, "ok"))
        self.assertFalse(fresh.admits(ToyRequest(m=1.0))[0])
        self.assertTrue(fresh.admits(ToyRequest(m=1))[0])

        bool_axis = (KnobAxis("x", ((), (("x", True),))),)
        int_axis = (KnobAxis("x", ((), (("x", 1),))),)
        self.assertEqual(knob_types(bool_axis), {"x": bool})
        self.assertEqual(knob_types(int_axis), {"x": int})
        self.assertNotEqual(value_type_key((1, 2)), value_type_key((True, 2.0)))
        tuple_bool_axis = (KnobAxis("x", ((), (("x", (True,)),))),)
        tuple_int_axis = (KnobAxis("x", ((), (("x", (1,)),))),)
        self.assertEqual(knob_types(tuple_bool_axis), {"x": tuple})
        self.assertEqual(knob_types(tuple_int_axis), {"x": tuple})


if __name__ == "__main__":
    unittest.main()
