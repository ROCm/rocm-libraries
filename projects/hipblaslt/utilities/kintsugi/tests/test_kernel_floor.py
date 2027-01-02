# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The floor of a zero-shot library. The sizes that no kernel TensileLite derives for it can
serve leave its size domain, by the generator's own answers, and nothing else changes."""

import contextlib
import inspect
import json
import random
from types import SimpleNamespace

import pytest
from kintsugi.advisor import models
from kintsugi.advisor.zeroshot import coverage, floor, mx, oracle, shapes, synth

from .advisor_cases import needs_generator
from .test_zeroshot import needs_scorer

A, B = floor.READS
NT = {"TransposeA": False, "TransposeB": True}
TN = {"TransposeA": True, "TransposeB": False}
DEVICE = {"N_CU": 80, "totalGlobalMem": 16 << 30}
# The generator's words for one 4-bit element (SolutionStructs/Solution.py).
HALF_BYTE = "invalid local write block width (nwcv=1, bpe=0.5, bpr=4, localWriteWidth=0.125)"
NO_FLAT_LOADS = "BufferLoad=0 does not support UseBias due to no suppress no load."
NO_FLAT_STORES = "GlobalSplitU requires BufferStore (flat store workspace addressing not supported)"


def _types(a="F8", b="F4", d="S"):
    return models.Types(a, b, d, "S")


KERNEL = {
    A: 1,
    B: 2,
    "DepthU": 128,
    "MacroTile0": 16,
    "MacroTile1": 32,
    "BufferLoad": True,
    "BufferStore": True,
    "AssertFree0ElementMultiple": 1,
    "AssertFree1ElementMultiple": 1,
}


def _floor(*kernels, problem_type=NT, types=None, **evidence):
    """A floor as ``floor.derive`` records it. Each of ``kernels`` set on ``KERNEL`` is one
    floor kernel, and without any the floor kernel is ``KERNEL`` itself."""
    found = {
        "kernels": [dict(KERNEL, **kernel) for kernel in kernels or ({},)],
        "problem_type": dict(problem_type),
        "types": vars(types or _types()).copy(),
        "evidence": {
            A: {"narrower": []},
            B: {"narrower": [{"asked": 1, "requests": 27, "refused": {HALF_BYTE: 27}}]},
            "BufferLoad": {"refused": {NO_FLAT_LOADS: 9}},
            "BufferStore": {"refused": {NO_FLAT_STORES: 6}},
            **evidence,
        },
    }
    for name in floor.BUFFERS:  # as derived by the oracle the floor was asked of
        found["evidence"][name].setdefault("without", not found["kernels"][0][name])
    # One family, the search's own, whose narrow seeds ask for the reads of the floor kernels.
    reads = {name: found["kernels"][0][name] for name in (A, B)}
    found["evidence"].setdefault("families", [{"instruction": [16, 16, 128, 1], "reads": reads}])
    found["evidence"].setdefault("asked_of", "Cijk_fake")
    found["no_kernel"] = floor.no_kernel(found)
    return found


def _domain(found=None, types=None, budget=16 << 30):
    profile = {"N_CU": 80, "totalGlobalMem": budget}
    return shapes.domain("test", types or _types(), profile=profile, floor=found)


@pytest.fixture(autouse=True)
def _no_override(request, monkeypatch):
    """The unit tests name their own budgets; a real synthesis keeps the session's setting."""
    if "ready" not in request.fixturenames:
        monkeypatch.delenv(shapes.MEMORY_SETTING, raising=False)


# --- the one implementation of the offset predicates ------------------------------------------


def test_the_buffer_offset_limit_is_the_predicate_of_the_runtime_model():
    types = models.Types("F8", "F8", "S", "S")
    nn = {"TransposeA": False, "TransposeB": False}
    kernel = {"BufferLoad": True, "BufferStore": True, "MacroTile0": 32, "MacroTile1": 32}
    kernel.update(DepthU=128, GlobalReadVectorWidthA=16, GlobalReadVectorWidthB=16)
    small = {"m": 64, "n": 64, "k": 64, "batch": 1}
    loads = {"m": 92242306, "n": 5, "k": 64, "batch": 1}  # 92242306 * 64 bytes of A
    stores = {"m": 132031048, "n": 12, "k": 32, "batch": 1}  # 132031048 * 12 * 4 bytes of D
    assert models.offset_limit(kernel, small, nn, types) is None
    assert models.offset_limit(kernel, loads, nn, types) == "BufferLoadOffsetLimitCheck A"
    assert models.offset_limit(kernel, stores, nn, types) == "BufferStoreOffsetLimitCheck"
    for size in (small, loads, stores):
        assert models.runtime_predicates(kernel, size, nn, types) == models.offset_limit(
            kernel, size, nn, types
        )
    # The limit holds whatever else the kernel asserts. Its leading free size is checked first.
    short = {"m": 8, "n": 5, "k": 1 << 30, "batch": 1}
    refused = models.runtime_predicates(kernel, short, nn, types)
    assert refused == "LeadingFree0SizesGreaterOrEqual 16"
    assert models.offset_limit(kernel, short, nn, types) == "BufferLoadOffsetLimitCheck B"
    assert models.offset_limit(dict(kernel, BufferLoad=False), loads, nn, types) is None


# --- the domain with a floor ------------------------------------------------------------------


def test_a_floor_raises_the_least_size_and_names_the_rule():
    plain, domain = _domain(), _domain(_floor())
    assert shapes.FLOOR not in plain and domain[shapes.FLOOR] == _floor()
    assert _strict(domain[shapes.FLOOR]["kernels"]) == _strict([KERNEL])
    # B is transposed and read two elements at a time, so N = 1 has no kernel. A reads one.
    assert [domain["box"][axis][0] for axis in shapes.AXES] == [1, 2, 1, 1]
    size = {"m": 5, "n": 1, "k": 9, "batch": 153}
    assert shapes.outside_reason(size, plain) is None
    assert shapes.outside_reason(size, domain) == "no kernel: LeadingFree1SizesGreaterOrEqual 2"
    assert shapes.outside_reason(dict(size, n=2), domain) is None
    assert shapes.outside_reason(dict(size, m=1, n=2), domain) is None
    # What the API itself refuses keeps its own reason, below the floor or not.
    high = domain["box"]["n"][1]
    assert shapes.outside_reason(dict(size, n=0), domain) == f"n outside [2, {high}]"
    assert shapes.outside_reason(dict(size, n=-3), domain) == f"n outside [2, {high}]"
    assert shapes.outside_reason(dict(size, n=2.0), domain) == f"n outside [2, {high}]"
    # Above its ceiling a size has the box's reason, as without the floor.
    above = {"m": 1, "n": high + 1, "k": 1, "batch": 1}
    assert shapes.outside_reason(above, plain) == f"n outside [1, {high}]"
    assert shapes.outside_reason(above, domain) == f"n outside [2, {high}]"
    limit = domain["box"]["k"][1]
    assert limit == shapes.INDEX_MAX
    assert shapes.outside_reason({"m": 1, "n": 2, "k": limit + 1, "batch": 1}, domain) == (
        f"k outside [1, {limit}]"
    )
    assert "m outside [1, " in shapes.outside_reason(dict(size, m=0), domain)
    assert "budget" in shapes.outside_reason(dict(size, m=1 << 28, k=1 << 10, batch=1), domain)
    assert "stride" in shapes.outside_reason(dict(size, m=1 << 28, k=1 << 10), domain)
    # Neither operand's leading size is free when A is transposed and B is not.
    tn = _domain(_floor(problem_type=TN))
    assert [tn["box"][axis][0] for axis in "mn"] == [1, 1]
    assert shapes.outside_reason(size, tn) is None


def test_sizes_beyond_the_offsets_of_the_floor_have_no_kernel():
    plain, domain = _domain(), _domain(_floor())
    cases = {
        # (M * min(DepthU, K)) bytes of A; (N * min(DepthU, K)) / 2 bytes of the transposed B;
        # M * min(MacroTile1, N) * 4 bytes of D.
        (92242306, 6, 50, 1): "BufferLoadOffsetLimitCheck A",
        (2, 70000000, 128, 1): "BufferLoadOffsetLimitCheck B",
        (35264320, 96, 9, 1): "BufferStoreOffsetLimitCheck",
    }
    for size, rule in cases.items():
        shape = dict(zip(shapes.AXES, size))
        assert shapes.outside_reason(shape, plain) is None, size
        assert shapes.outside_reason(shape, domain) == f"no kernel: {rule}", size
        assert shapes.no_kernel_reason(shape, domain[shapes.FLOOR]) == rule
    # A kernel without buffer loads has no load limit; the store limit of D still holds.
    flat = _domain(_floor({"BufferLoad": False}))
    assert flat[shapes.FLOOR]["kernels"][0]["BufferLoad"] is False
    reasons = [shapes.outside_reason(dict(zip(shapes.AXES, size)), flat) for size in cases]
    assert reasons == [None, None, "no kernel: BufferStoreOffsetLimitCheck"]
    # The ceilings of the box are those of the domain without the floor. With N at its
    # least value of 2, M ends inside the box, at the store offset of D (M * 2 * 4 bytes),
    # and one more is the generator's refusal.
    assert shapes.unfloored(domain) == plain
    last = (0xFFFFF000 - 1) // 8
    assert last < domain["box"]["m"][1] == plain["box"]["m"][1]
    past = {"m": last + 1, "n": 2, "k": 1, "batch": 1}
    assert shapes.outside_reason(dict(past, m=last), domain) is None
    assert shapes.outside_reason(past, plain) is None
    assert shapes.outside_reason(past, domain) == "no kernel: BufferStoreOffsetLimitCheck"
    # The domain is of packed sizes, so a field of a request in the dict changes no answer.
    inside = {"m": 64, "n": 32, "k": 64, "batch": 1}
    assert shapes.outside_reason(dict(inside, lda=1 << 26, stratum="x"), domain) is None
    assert shapes.no_kernel_reason(dict(inside, lda=1 << 26), domain[shapes.FLOOR]) is None
    # Beside the least sizes each axis ends at or below its ceiling, where a joint limit or
    # the floor says.
    corner = {a: domain["box"][a][0] for a in shapes.AXES}
    for axis in shapes.AXES:
        last = shapes._upper(domain, corner, axis, domain["box"][axis][1])
        assert shapes.outside_reason(dict(corner, **{axis: last}), domain) is None
        if last < shapes.INDEX_MAX and axis != "batch":
            assert shapes.outside_reason(dict(corner, **{axis: last + 1}), domain)


def test_a_size_is_outside_only_when_every_floor_kernel_refuses_it():
    """TensileLite derives two kernel families, neither below the other, with a 16 x 32 and a
    32 x 16 macro tile and no 16 x 16 one. A size one of them takes is inside; a size that
    would need the least of both at once has no kernel."""
    types = _types("F8", "F8")
    tall, wide = {"MacroTile0": 16, "MacroTile1": 32}, {"MacroTile0": 32, "MacroTile1": 16}
    found = _floor(tall, wide, problem_type=TN, types=types)
    assert [(k["MacroTile0"], k["MacroTile1"]) for k in found["kernels"]] == [(16, 32), (32, 16)]
    plain, domain = _domain(types=types), _domain(found, types=types)
    # K * min(MacroTile0, M) bytes of the transposed A, K * min(MacroTile1, N) bytes of B.
    both = {"m": 45, "n": 35, "k": 145129952, "batch": 1}
    assert shapes.outside_reason(both, plain) is None
    assert shapes.outside_reason(both, domain) == (
        "no kernel: BufferLoadOffsetLimitCheck B, BufferLoadOffsetLimitCheck A"
    )
    assert shapes.no_kernel_reason(dict(both, n=10), found) is None  # the 16 x 32 tile reads it
    assert shapes.no_kernel_reason(dict(both, m=10), found) is None  # the 32 x 16 tile
    assert shapes.outside_reason(dict(both, m=10), domain) is None
    # Each family alone refuses more than the two together, and one kernel of the least
    # values of both (16 x 16, which no kernel has) would refuse less.
    for alone in (tall, wide):
        one = _domain(_floor(alone, problem_type=TN, types=types), types=types)
        assert shapes.outside_reason(both, one).startswith("no kernel: BufferLoadOffsetLimitCheck")
    least = floor.least(found)
    assert [least[name] for name in floor.EXTENT] == [128, 16, 16]
    pointwise = _floor({"MacroTile0": 16, "MacroTile1": 16}, problem_type=TN, types=types)
    assert shapes.no_kernel_reason(both, pointwise) is None
    # The box is that of the domain without the floor. Along K, beside M of 10, the two
    # families together reach as far as the longer of them.
    assert domain["box"] == plain["box"]
    start = dict(both, m=10, k=1)
    reach = lambda found: shapes._upper(found, start, "k", found["box"]["k"][1])  # noqa: E731
    each = [
        reach(_domain(_floor(alone, problem_type=TN, types=types), types=types))
        for alone in (tall, wide)
    ]
    assert reach(domain) == max(each) > min(each)
    sample = shapes.sobol(256, 5, domain) + shapes.boundary_strata(5, 8, domain)
    assert all(shapes.no_kernel_reason(s, found) is None for s in sample)
    # The list states that one condition. Each floor kernel may fail another check.
    assert found["no_kernel"] == [
        {
            "sizes": "every floor kernel fails a 32-bit buffer offset check (the load of A or "
            "B or the store of D); the floor kernels: DepthU 128 with macro tile 16 x 32; "
            "DepthU 128 with macro tile 32 x 16",
            "rule": "BufferLoadOffsetLimitCheck or BufferStoreOffsetLimitCheck",
            "why": f"{NO_FLAT_LOADS}; {NO_FLAT_STORES}",
            "api": "accepted",
        }
    ]


def test_a_recorded_floor_decides_from_its_json_alone():
    domain = _domain(_floor())
    recorded = json.loads(json.dumps(domain))
    assert recorded == domain
    sample = shapes.sobol(256, 9, domain) + shapes.boundary_strata(9, 8, domain)
    assert sample == shapes.sobol(256, 9, recorded) + shapes.boundary_strata(9, 8, recorded)
    for size in ((5, 1, 9, 153), (92242306, 6, 50, 1), (35264320, 96, 9, 1), (7, 3, 11, 2)):
        shape = dict(zip(shapes.AXES, size))
        assert shapes.outside_reason(shape, recorded) == shapes.outside_reason(shape, domain)
    # The caps of a challenge keep the floor and start from its least sizes.
    capped = shapes.capped(recorded, max_mnk=1 << 40, max_elements=1 << 30)
    assert capped[shapes.FLOOR] == domain[shapes.FLOOR] and capped["box"]["n"][0] == 2
    assert all(s["n"] >= 2 for s in shapes.sobol(64, 5, capped))
    with pytest.raises(ValueError, match="cannot hold a 1x2x1 GEMM"):
        shapes.capped(recorded, max_elements=4)


def test_a_floor_that_asserts_nothing_changes_no_sample():
    """A library whose kernels read one element and need neither buffer keeps the domain
    without a floor byte for byte, with no floor key and the same Sobol and Halton draws in
    every split."""
    plain = _domain()
    empty = _floor({A: 1, B: 1, "BufferLoad": False, "BufferStore": False})
    assert empty["no_kernel"] == []
    for found in (None, {}, empty):
        domain = _domain(found)
        assert domain == plain and json.dumps(domain) == json.dumps(plain)
        assert shapes.floored(plain, found) is plain
    excluded, same = {}, {}
    assert synth.split_sizes(11, _domain(empty), excluded) == synth.split_sizes(11, plain, same)
    assert excluded == same
    # A wide read of an operand whose leading size is not free asserts nothing either.
    nn = {"TransposeA": False, "TransposeB": False}
    wide = _floor({A: 1, B: 16, "BufferLoad": False, "BufferStore": False}, problem_type=nn)
    assert _domain(wide) == plain


def test_every_stratum_is_kept_and_starts_at_the_least_size():
    """Raising a lower bound drops no stratum. One whose literal corner is below the bound is
    drawn from the bound, and a tiny value below it is named and passed over."""
    found = _floor({A: 4, B: 2})
    plain, domain = _domain(budget=1 << 50), _domain(found, budget=1 << 50)
    assert [domain["box"][axis][0] for axis in "mn"] == [4, 2]
    before, after = {}, {}
    old = shapes.boundary_strata(3, 32, plain, excluded=before)
    new = shapes.boundary_strata(3, 32, domain, excluded=after)
    assert not before
    assert {s["stratum"] for s in new} == {s["stratum"] for s in old} == set(shapes.STRATA)
    counts = lambda sample: {  # noqa: E731
        name: sum(1 for s in sample if s["stratum"] == name) for name in shapes.STRATA
    }
    assert counts(new) == counts(old)
    assert all(shapes.outside_reason(s, domain) is None for s in new)
    assert min(s["m"] for s in new) == 4 and min(s["n"] for s in new) == 2
    assert min(s["m"] for s in old) == 1 and min(s["n"] for s in old) == 1
    # Each tiny value below the bound is named with the rule; the others keep their place.
    rule = "no kernel: LeadingFree{}SizesGreaterOrEqual {}"
    assert after == {
        "tiny_m = 1": rule.format(0, 4),
        "tiny_m = 2": rule.format(0, 4),
        "tiny_m = 3": rule.format(0, 4),
        "tiny_n = 1": rule.format(1, 2),
    }
    tiny = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33)
    for axis, least in (("m", 4), ("n", 2)):
        values = {s[axis] for s in new if s["stratum"] == f"tiny_{axis}"}
        assert values == {value for value in tiny if value >= least}
    # A value keeps the draws of its own place in the list.
    partners = lambda sample, value: [  # noqa: E731
        shapes.key(s) for s in sample if s["stratum"] == "tiny_n" and s["n"] == value
    ]
    assert partners(new, 33)[:2] == partners(old, 33)[:2]
    # Strata whose literal corner has M or N of 1 start at the bound instead.
    low = ("long_k", "skinny_m", "skinny_n", "large_k", "large_batch", "batch_saturation")
    assert any(s["m"] < 4 or s["n"] < 2 for s in old if s["stratum"] in low)
    for name in low:
        assert all(s["m"] >= 4 and s["n"] >= 2 for s in new if s["stratum"] == name), name
    # With fewer draws than tiny values, the first values that are left get them.
    few = shapes.boundary_strata(3, 4, domain)
    assert sorted(s["n"] for s in few if s["stratum"] == "tiny_n") == [2, 3, 4, 5]
    assert sorted(s["m"] for s in few if s["stratum"] == "tiny_m") == [4, 5, 7, 8]


def test_draws_and_local_neighbours_stay_above_the_least_size():
    domain = _domain(_floor({A: 4, B: 2}))
    sample = shapes.sobol(512, 7, domain)
    assert min(s["m"] for s in sample) >= 4 and min(s["n"] for s in sample) >= 2
    assert min(s["n"] for s in sample) < 4 < 64 < max(s["n"] for s in sample)
    assert all(shapes.outside_reason(s, domain) is None for s in sample)
    base = {"m": 4, "n": 2, "k": 3, "batch": 2}
    near = list(shapes.refinements(base, domain))
    assert all(shapes.outside_reason(s, domain) is None for s in near)
    assert {s["m"] for s in near} >= {4, 5} and min(s["n"] for s in near) == 2
    # Beside a size at an offset limit the neighbours stop at the limit.
    far = {"m": 30000000, "n": 96, "k": 9, "batch": 1}  # 30000000 * 32 * 4 bytes of D
    assert shapes.outside_reason(far, domain) is None
    near = list(shapes.refinements(far, domain))
    assert all(shapes.outside_reason(s, domain) is None for s in near)
    assert max(s["m"] for s in near) == (0xFFFFF000 - 1) // (32 * 4)


def test_the_prime_stratum_draws_above_a_raised_least_size():
    """A read of 32 elements of B leaves N of 32 or more. The primes of that side are drawn
    from there up to where N ends beside the least primes of the other sides, whatever the
    common ceiling of the stratum."""
    found = _floor({B: 32})
    domain = _domain(found, budget=20480)  # the common ceiling of the stratum is 61
    assert domain["box"]["n"][0] == 32
    excluded = {}
    sample = shapes.boundary_strata(3, 32, domain, excluded=excluded)
    primes = [s for s in sample if s["stratum"] == "prime"]
    assert len(primes) > 16 and "prime" not in excluded
    assert all(shapes._is_prime(s[axis]) for s in primes for axis in "mnk")
    assert min(s["n"] for s in primes) >= 37 and max(s["n"] for s in primes) > 61
    assert max(max(s["m"], s["k"]) for s in primes) <= 61
    assert min(s["m"] for s in primes) < 32 > min(s["k"] for s in primes)
    # A common ceiling below the least N keeps the stratum. (2, 37, 2, 1) needs 337 bytes
    # of the 4,096.
    excluded = {}
    tiny = shapes.boundary_strata(3, 32, _domain(found, budget=4096), excluded=excluded)
    primes = [s for s in tiny if s["stratum"] == "prime"]
    assert primes and "prime" not in excluded
    assert all(shapes._is_prime(s[axis]) for s in primes for axis in "mnk")
    assert all(s["n"] >= 37 and max(s["m"], s["k"]) <= 27 for s in primes)


def test_a_floor_that_leaves_no_size_is_an_error():
    types = _types(d="Z")
    assert _domain(types=types, budget=64)["box"]["n"] == [1, 3]
    # A read of 32 elements of B needs 32 columns of D, and 64 bytes hold three.
    with pytest.raises(ValueError, match="leaves no size in the domain"):
        _domain(_floor({B: 32}, types=types), types=types, budget=64)


def test_the_sizes_left_out_are_listed_with_the_generators_words():
    found = _floor()
    assert found["no_kernel"] == [
        {
            "sizes": "N < 2",
            "rule": "LeadingFree1SizesGreaterOrEqual 2",
            "why": HALF_BYTE,
            "api": "accepted",
        },
        {
            "sizes": "every floor kernel fails a 32-bit buffer offset check (the load of A or "
            "B or the store of D); the floor kernels: DepthU 128 with macro tile 16 x 32",
            "rule": "BufferLoadOffsetLimitCheck or BufferStoreOffsetLimitCheck",
            "why": f"{NO_FLAT_LOADS}; {NO_FLAT_STORES}",
            "api": "accepted",
        },
    ]
    (flat,) = _floor({B: 1, "BufferLoad": False})["no_kernel"]
    assert flat["rule"] == "BufferStoreOffsetLimitCheck" and flat["why"] == NO_FLAT_STORES
    assert flat["sizes"].startswith("every floor kernel fails a 32-bit buffer offset check (the")
    assert "(the store of D);" in flat["sizes"]
    # A request TensileLite answers with the buffer on has no refusal to quote.
    kept = _floor(BufferStore={"refused": {}, "kept_on": 6})
    assert kept["no_kernel"][-1]["why"] == f"{NO_FLAT_LOADS}; {floor.KEPT_ON}"


# --- asking the generator ---------------------------------------------------------------------


class Generator:
    """A stand-in for TensileLite. It answers each request by rules of its own, in its own
    words, and keeps what it was asked. A request is the genome with the parameters set."""

    problem_name = "Cijk_fake"
    facts = {"wave32": False}

    def __init__(self, *extra, **rules):
        self.rules = dict(
            depth=128,  # the instruction sums 128 K per call
            tile1=32,  # one 4-bit element per lane is no read
            reads={A: (8, ()), B: (16, (1, 3, 6))},  # (default width, widths refused)
            loads=NO_FLAT_LOADS,
            stores="kept",
        )
        self.rules.update(rules)
        self.extra = extra  # more rules, each from (request, macro tile) to its refusal or None
        self.asked = []
        self.cache = {}  # every answer given, as an oracle keeps them

    def derive_many(self, requests):
        self.asked += requests
        found = []
        for request in requests:
            key = json.dumps(request, sort_keys=True)
            if key not in self.cache:
                self.cache[key] = self._derive(request)
            found.append(self.cache[key])
        return found

    @staticmethod
    def tile(request):
        sides = (request.get("mi") or [16, 16])[:2]
        return [side * request[f"wt{i}"] * request[f"wg{i}"] for i, side in enumerate(sides)]

    def _derive(self, request):
        why = self._refusal(request)
        if why:
            return oracle.Certificate(request, False, [why])
        tile = self.tile(request)
        state = {
            "DepthU": request["du"],
            "MacroTile0": tile[0],
            "MacroTile1": tile[1],
            "BufferLoad": request.get("BufferLoad", True),
            # Asked for flat stores of an unsplit kernel, the generator turns them back on.
            "BufferStore": request.get("BufferStore", True) or self.rules["stores"] == "kept",
            "AssertFree0ElementMultiple": 1,
            "AssertFree1ElementMultiple": 1,
        }
        for name, (default, _) in self.rules["reads"].items():
            state[name] = request.get(name, default)
        return oracle.Certificate(request, True, [], state, None, json.dumps(state))

    def _refusal(self, request):
        rules, tile = self.rules, self.tile(request)
        if request["du"] % (request.get("mi") or [0, 0, rules["depth"]])[2]:
            return "LoopIters need to greater than 0"
        if tile[1] < rules["tile1"]:
            return "Could not find valid memory instruction for operation=LocalRead"
        for name, (_, refused) in rules["reads"].items():
            if request.get(name) in refused:
                return HALF_BYTE if request[name] == 1 else f"{name} {request[name]} is odd"
        for rule in self.extra:
            why = rule(request, tile)
            if why:
                return why
        if request.get("BufferLoad") is False and rules["loads"]:
            return rules["loads"]
        if request.get("BufferStore") is False and rules["stores"] != "kept":
            if rules["stores"] and (request.get("sk") or request.get("GlobalSplitU") != 1):
                return rules["stores"]
        return None


# The size gate of a narrow-read kernel (``Synthesis.narrow_limits``), as the stand-in search
# writes it. ``Synthesis.requests`` sets it, ``Synthesis.params`` does not.
GATE = {0: 16}


def _search(generator, layout=NT, types=None, pins=None):
    """What ``floor.derive`` reads of a synthesis, over ``generator``."""
    pins = dict(pins or {})

    def params(genomes, instruction=None):
        """Like ``Synthesis.params``. After the pins, a narrow-read genome asks for its width
        of each operand."""
        out = []
        for genome in genomes:
            item = dict(genome, **pins)
            for name in floor.READS if genome.get("grvw") else ():
                item[name] = genome["grvw"]
            out.append(item)
        return out

    def requests(genomes):
        """Like ``Synthesis.requests``, which adds the size gate of its kernel to the
        parameters of a narrow-read genome. A seed asked through ``params`` alone would not
        carry it."""
        out = params(genomes)
        for genome, item in zip(genomes, out):
            if genome.get("grvw"):
                item["AssertAnySizeLessThan"] = dict(GATE)
        return genomes, out

    return SimpleNamespace(
        mode="mi",
        arch=None,
        instruction=[16, 16, 128, 1],
        oracle=generator,
        logic_type=dict(layout),
        types=types or _types(),
        params=params,
        requests=requests,
        # The oracle's name stands for the resolved fields of its problem type.
        resolved_type=lambda oracle: {"Named": oracle.problem_name},
    )


PROBE = dict(wt0=2, wt1=2, wg0=2, wg1=2, du=256, pgr=2, lds1=0, sk=0)
ONE = [PROBE]  # the seeds of a search that starts from its probe kernel alone


def _families(references, unsearched=None):
    """The families ``floor.derive`` is told to ask about. The search's own is tried on the
    ``references`` that name no instruction shape, and each one that names a shape is a family."""
    families = [{"instruction": None, "kernels": [g for g in references if not g.get("mi")]}]
    for genome in references:
        if genome.get("mi"):
            families.append({"instruction": genome["mi"], "kernels": [genome]})
            why = (unsearched or {}).get(tuple(genome["mi"]))
            if why:
                families[-1]["unsearched"] = why
    return families


def _derive(search, references, oracle=None, seeds=None, unsearched=None, **more):
    """``floor.derive`` for a search whose seeds are known, which are the probe kernel alone
    unless a test names them."""
    seeds = [PROBE] if seeds is None else seeds
    return floor.derive(search, _families(references, unsearched), oracle, seeds, **more)


def _known(shape=(), **fields):
    """A kernel an oracle derived before a floor was asked of it, ``KERNEL`` with ``fields``
    set. Returns ``(instruction shape, certificate)``; a vector kernel has no shape."""
    state = dict(KERNEL, **fields)
    asked = {"MatrixInstruction": [*shape, 1, 2, 2, 2, 2] if shape else []}
    return list(shape), oracle.Certificate(asked, True, [], state, None, json.dumps(state))


def _family_reads(found, shape=None):
    """The least reads of one family as a floor records them. Without a shape the family is
    the search's own, and a shape the floor has no family of has none."""
    for index, family in enumerate(found["evidence"].get("families") or []):
        if (index == 0 and shape is None) or (shape and list(shape) == family["instruction"]):
            return dict(family.get("reads") or {})
    return {}


def _strict(value):
    """``value`` and its JSON, to compare both. A buffer flag that is 1 is not one that is
    true (the runtime predicates read a flag with ``is True``, so a floor kernel that carries
    1 checks nothing), and a tuple of kernels is not the list a floor holds."""
    return value, json.dumps(value, sort_keys=True)


def _extents(found):
    return [[kernel[name] for name in floor.EXTENT] for kernel in found["kernels"]]


def _derived(generator, *extra, **rules):
    """The state of every kernel ``generator`` derived, answered again by the same rules."""
    again = Generator(*extra, **rules)
    return [c.state for c in again.derive_many(generator.asked) if c.legal]


@needs_generator
def test_the_floor_is_what_the_generator_derives_and_says():
    generator = Generator()
    found = _derive(_search(generator, pins={B: 16}), [PROBE])
    assert _strict(found["kernels"]) == _strict([KERNEL])
    assert found["problem_type"] == NT and found["types"] == vars(_types())
    assert "only when every one of these kernels refuses it" in found["rule"]
    evidence = found["evidence"]
    # A reads one element at once; B is refused at one and derived at two, as asked.
    assert evidence[A]["default"] == 8 and evidence[A]["narrower"][0]["derived_with"] == {A: 1}
    one, two = evidence[B]["narrower"]
    assert one["asked"] == 1 and list(one["refused"]) == [HALF_BYTE]
    assert two["asked"] == 2 and two["derived_with"] == {B: 2}
    assert evidence[A]["derived"] == 1 and evidence[B]["derived"] == 2
    (family,) = evidence["families"]
    assert family["instruction"] == [16, 16, 128, 1] and family["reference"] == PROBE
    # Every registry depth below 128 was asked and refused in the generator's words.
    asked = {request["du"] for request in generator.asked}
    assert set(range(2, 129)) <= asked
    assert family["DepthU"]["default"] == 256 and family["DepthU"]["derived_at"] == 128
    assert list(family["DepthU"]["refused"]) == [
        "LoopIters need to greater than 0",
        "Could not find valid memory instruction for operation=LocalRead",
    ]
    # Every pair of smaller tiles was asked, also with the narrow reads. The 16-wide tile of
    # side 1 has no kernel, and the 16 x 32 pair is the smallest that has one.
    (step,) = family["tiles"]["steps"]
    assert step["products"] == [1, 2] and [step[name] for name in floor.TILES] == [16, 32]
    assert any("LocalRead" in why for why in family["tiles"]["refused"])
    small = [r for r in generator.asked if Generator.tile(r) == [16, 16]]
    assert {(r.get(A), r.get(B)) for r in small} >= {(None, 16), (1, 16), (None, 2), (1, 2)}
    assert {tuple(Generator.tile(r)) for r in generator.asked} >= {(32, 16), (48, 16), (64, 16)}
    # Flat loads are refused; flat stores come back on, which is no kernel without them.
    assert evidence["BufferLoad"]["refused"] == {NO_FLAT_LOADS: 6}
    assert evidence["BufferLoad"]["asked_of"] == "Cijk_fake"
    assert evidence["BufferStore"]["kept_on"] == 6 and not evidence["BufferStore"]["refused"]
    assert {r.get("pgr") for r in generator.asked if r.get("BufferLoad") is False} == {0, 1, 2}
    assert [item["rule"] for item in found["no_kernel"]] == [
        "LeadingFree1SizesGreaterOrEqual 2",
        "BufferLoadOffsetLimitCheck or BufferStoreOffsetLimitCheck",
    ]
    assert found["no_kernel"][0]["why"] == HALF_BYTE
    assert found["no_kernel"][1]["why"] == f"{NO_FLAT_LOADS}; {floor.KEPT_ON}"
    assert json.loads(json.dumps(found)) == found
    # Asked again, the generator is asked the same and the floor is the same.
    again = Generator()
    assert _derive(_search(again, pins={B: 16}), [PROBE]) == found
    assert again.asked == generator.asked and evidence["requests"] == len(generator.asked)
    domain = _domain(found)
    assert domain["box"]["n"][0] == 2 and domain["box"]["m"][0] == 1
    size = {"m": 583, "n": 1, "k": 66, "batch": 281}
    assert shapes.outside_reason(size, domain) == "no kernel: LeadingFree1SizesGreaterOrEqual 2"


@needs_generator
def test_each_kernel_family_has_a_floor_kernel_of_its_own():
    """Neither the least depth nor the least tile is every kernel's. The floor keeps one
    kernel per family, and a size is left out only when all of them refuse it."""
    nn = {"TransposeA": False, "TransposeB": False}
    # Two instruction shapes, 16 x 16 summing 128 of K per call and 32 x 32 summing 64.
    other = dict(PROBE, du=64, mi=[32, 32, 64, 1])
    shapes_ = _derive(_search(Generator(tile1=16), layout=nn), [PROBE, other])
    assert _extents(shapes_) == [[128, 16, 16], [64, 32, 32]]
    assert [f["instruction"] for f in shapes_["evidence"]["families"]] == [
        [16, 16, 128, 1],
        [32, 32, 64, 1],
    ]
    assert [f["DepthU"]["derived"] for f in shapes_["evidence"]["families"]] == [128, 64]
    least = floor.least(shapes_)
    assert [least[name] for name in floor.EXTENT] == [64, 16, 16] and least[A] == 1
    # M * min(DepthU, K) bytes of A and M * min(MacroTile1, N) * 4 bytes of D. The shallow
    # loop comes with the wide tile only.
    size = {"m": 50000000, "n": 40, "k": 100, "batch": 1}
    assert shapes.no_kernel_reason(size, shapes_) == (
        "BufferLoadOffsetLimitCheck A, BufferStoreOffsetLimitCheck"
    )
    assert shapes.no_kernel_reason(dict(size, n=20), shapes_) is None
    assert shapes.no_kernel_reason(dict(size, k=80), shapes_) is None
    # A shape the generator refuses is no family.
    refused = dict(PROBE, du=100, mi=[32, 32, 64, 1])
    assert _extents(_derive(_search(Generator(tile1=16)), [PROBE, refused])) == [[128, 16, 16]]

    # One shape has two smallest tiles, since the generator has no 16 x 16 kernel.
    def corner(request, tile):
        return "Number of defined SGPRS (117) overflowed max SGPRS (106)." * (tile == [16, 16])

    search = _search(Generator(corner, tile1=16), layout=TN, types=_types("F8", "F8"))
    stairs = _derive(search, [PROBE])
    assert _extents(stairs) == [[128, 16, 32], [128, 32, 16]]
    steps = stairs["evidence"]["families"][0]["tiles"]["steps"]
    assert [step["products"] for step in steps] == [[1, 2], [2, 1]]
    assert corner({}, [16, 16]) in stairs["evidence"]["families"][0]["tiles"]["refused"]
    both = {"m": 45, "n": 35, "k": 145129952, "batch": 1}
    assert shapes.no_kernel_reason(both, stairs) is not None
    assert shapes.no_kernel_reason(dict(both, m=10), stairs) is None


@needs_generator
def test_a_shape_the_search_cannot_rank_is_a_floor_family_all_the_same():
    """TensileLite's kernels decide what has a kernel, not Origami's ranking. A size only an
    unranked instruction shape serves stays in the domain."""
    nn = {"TransposeA": False, "TransposeB": False}
    other = dict(PROBE, du=64, mi=[32, 32, 64, 1])
    why = "legal; Origami's profile has no such instruction"
    search = _search(Generator(tile1=16), layout=nn)
    found = _derive(search, [PROBE, other], unsearched={(32, 32, 64, 1): why})
    assert _extents(found) == [[128, 16, 16], [64, 32, 32]]
    first, second = found["evidence"]["families"]
    assert "unsearched" not in first and second["unsearched"] == why
    assert second["instruction"] == [32, 32, 64, 1] and second["DepthU"]["derived"] == 64
    # Left out, that shape would take the sizes only its shallow loop loads with it.
    size = {"m": 50000000, "n": 20, "k": 100, "batch": 1}
    ranked = _derive(_search(Generator(tile1=16), layout=nn), [PROBE])
    assert shapes.no_kernel_reason(size, ranked) == "BufferLoadOffsetLimitCheck A"
    assert shapes.no_kernel_reason(size, found) is None
    assert shapes.outside_reason(size, _domain(found)) is None


@needs_generator
def test_each_family_keeps_its_own_least_reads():
    """A family the search cannot use may read less than the search's own. The domain keeps
    the least of all families, for that size has a kernel, and the record keeps what each
    family reads at least and what it was refused."""
    from kintsugi.advisor.zeroshot import genes

    # One element of B is read by the second instruction shape only.
    def other_only(request, tile):
        if request.get(B) == 1 and not request.get("mi"):
            return HALF_BYTE

    rules = dict(depth=1, tile1=16, reads={A: (8, ()), B: (16, ())})
    generator = Generator(other_only, **rules)
    search = _search(generator)
    other = dict(PROBE, du=64, mi=[32, 32, 64, 1])
    why = "legal; Origami's profile has no such instruction"
    seeds = genes.Space("mi", None, wavefront=64).seeds()
    found = _derive(search, [PROBE, other], seeds=seeds, unsearched={(32, 32, 64, 1): why})
    own, unsearched = found["evidence"]["families"]
    assert own["reads"] == {A: 1, B: 2} and unsearched["reads"] == {A: 1, B: 1}
    assert _family_reads(found) == {A: 1, B: 2}
    assert _family_reads(found, [32, 32, 64, 1]) == {A: 1, B: 1}
    # N = 1 has a kernel, of the family the search cannot use, so it stays in the domain.
    assert found["kernels"][0][B] == 1 and shapes.least_sizes(found) == {"m": 1, "n": 1}
    assert [floor.least(found)[name] for name in (A, B)] == [1, 1]
    # One element of B was asked nine ways (alone, and beside each of the eight widths of A)
    # on every kernel of the search's family, which are its two kernels and each kernel the
    # narrow seeds are placed on. All were refused. The second family derived it on its first ask.
    placed = {json.dumps(dict(g, grvw=0), sort_keys=True) for g in seeds if g["grvw"]}
    assert len(placed) == 96
    assert found["evidence"][B]["narrower"] == [{"asked": 1, "requests": 2, "derived_with": {B: 1}}]
    assert own["narrower"][B] == [
        {
            "asked": 1,
            "requests": 9 * (2 + len(placed)),
            "refused": {HALF_BYTE: 9 * (2 + len(placed))},
        }
    ]
    ones = [r for r in generator.asked if r.get(B) == 1 and not r.get("grvw") and A not in r]
    assert len(ones) >= (2 + len(placed)) + 2
    assert found["evidence"][B]["requests"] == 9 * (2 + len(placed)) + 2
    assert found["evidence"][A]["requests"] == (2 + len(placed)) + 2
    # The seeds were asked as the search asks them and no other way. The ones that read one
    # element ask for one of each operand, which their family refuses.
    narrow = [genome for genome in seeds if genome["grvw"] == 1]
    _, requests = search.requests(narrow)
    assert {(request[A], request[B]) for request in requests} == {(1, 1)}
    told = {json.dumps(request, sort_keys=True) for request in generator.asked}
    assert all(json.dumps(request, sort_keys=True) in told for request in requests)
    asked = [request for request in generator.asked if request.get("grvw")]
    assert {(request[A], request[B]) for request in asked} == {(1, 1), (2, 2)}
    again = Generator(other_only, **rules)
    assert not any(c.legal for c in again.derive_many(requests))
    assert floor.breaches(found, _derived(generator, other_only, **rules)) == []


@needs_generator
def test_a_depth_or_a_tile_only_some_kernels_take_is_found():
    # The shallowest loop needs a wave tile of three or more on a side.
    def deep(request, tile):
        if request["du"] % 256 and max(request["wt0"], request["wt1"]) < 3:
            return "needs a dimension of at least 3 MFMA tiles per wave"

    generator = Generator(deep, tile1=16)
    found = _derive(_search(generator), [PROBE])
    assert _extents(found) == [[128, 16, 16]]
    family = found["evidence"]["families"][0]
    assert family["tiles"]["steps"][0]["products"] == [1, 1]
    assert family["DepthU"]["default"] == 256 and family["DepthU"]["derived"] == 128
    # The small tiles were asked at 128 and refused. A tile of the seed lattice derived it.
    small = [r for r in generator.asked if r["du"] == 128 and max(r["wt0"], r["wt1"]) < 3]
    assert small and {deep(r, None) for r in small} == {deep({"du": 1, "wt0": 1, "wt1": 1}, None)}
    assert any(r["du"] == 128 and max(r["wt0"], r["wt1"]) >= 3 for r in generator.asked)

    # The 16-wide tile of side 0 takes a read of at most 16 elements of A; the default is 32.
    def coalesced(request, tile):
        if tile[0] == 16 and request.get(A, 32) > 16:
            return "GRVWA(32) > Coaleased(16)"

    reads = {A: (32, (1, 2, 3)), B: (8, ())}
    found = _derive(_search(Generator(coalesced, tile1=16, reads=reads)), [PROBE])
    assert _extents(found) == [[128, 16, 16]] and found["kernels"][0][A] == 4
    (step,) = found["evidence"]["families"][0]["tiles"]["steps"]
    assert step["products"] == [1, 1] and step["with"] == {A: 4}
    assert found["evidence"][A]["default"] == 32
    assert [item["sizes"] for item in found["no_kernel"]][0] == "M < 4"

    # The smallest tile at one depth only, which is neither the reference's nor twice it. It
    # is asked at every depth a search starts from and at every registry depth below those.
    def shallow(request, tile):
        if tile == [16, 16] and request["du"] != 128:
            return "the 16 x 16 tile takes DepthU 128 only"

    generator = Generator(shallow, tile1=16)
    found = _derive(_search(generator), [PROBE])
    tiles = found["evidence"]["families"][0]["tiles"]
    (step,) = tiles["steps"]
    assert step["products"] == [1, 1] and step["genome"]["du"] == 128
    assert _extents(found) == [[128, 16, 16]]
    depths = {256, 512, *range(2, 16), 16, 32, 64, 128}
    assert set(tiles["depths"]) == depths and tiles["depths"][:2] == [256, 512]
    refused = Generator(lambda request, tile: "no 16 x 16 tile" * (tile == [16, 16]), tile1=16)
    _derive(_search(refused), [PROBE])
    assert {r["du"] for r in refused.asked if Generator.tile(r) == [16, 16]} >= depths


@needs_generator
def test_the_tiles_of_an_instruction_with_unequal_sides_are_asked_laid_both_ways():
    """``SourceSwap`` lays the two sides of a matrix instruction the other way on the macro
    tile. Where the sides differ and the search tries the swap, the tiles are asked both
    ways, so a swapped kernel of the search is not below the floor."""
    from kintsugi.advisor.zeroshot import genes

    class Turned(Generator):
        """A 32 x 16 instruction, whose sides the swap exchanges."""

        @staticmethod
        def tile(request):
            sides = [16, 32] if request.get("swap") else [32, 16]
            return [side * request[f"wt{i}"] * request[f"wg{i}"] for i, side in enumerate(sides)]

    def search(generator, space=None, instruction=(32, 16, 128, 1)):
        found = _search(generator)
        found.instruction = list(instruction)
        if space is not None:
            found.space = space
        return found

    swapped = dict(KERNEL, MacroTile0=16, MacroTile1=64)
    # A search without a gene space lays the instruction one way, and so do the requests.
    generator = Turned()
    plain = _derive(search(generator), [PROBE])
    assert _extents(plain) == [[128, 32, 32]] and floor.breaches(plain, [swapped])
    assert not any(request.get("swap") for request in generator.asked)
    # The swap is a gene of the search, so each pair is asked the other way too. The swapped
    # 16 x 32 tile is the smallest, and the swapped kernel is no longer below the floor.
    generator = Turned()
    found = _derive(search(generator, genes.Space("mi", None, wavefront=64)), [PROBE])
    assert _strict(found["kernels"]) == _strict([KERNEL])
    assert floor.breaches(found, [swapped]) == []
    steps = found["evidence"]["families"][0]["tiles"]["steps"]
    assert [
        (step["products"], bool(step["genome"].get("swap")), step["MacroTile0"], step["MacroTile1"])
        for step in steps
    ] == [([1, 2], False, 32, 32), ([1, 1], True, 16, 32)]
    # A target that takes no swap is asked one way.
    space = genes.Space("mi", None, wavefront=64)
    space.inactive["swap"] = "the target takes no other value"
    generator = Turned()
    assert _extents(_derive(search(generator, space), [PROBE])) == [[128, 32, 32]]
    assert not any(request.get("swap") for request in generator.asked)
    # An instruction with equal sides has the same macro tiles either way, and is asked one way.
    generator = Generator()
    square = search(generator, genes.Space("mi", None, wavefront=64), (16, 16, 128, 1))
    assert _strict(_derive(square, [PROBE])["kernels"]) == _strict([KERNEL])
    assert not any(request.get("swap") for request in generator.asked)


@needs_generator
def test_no_kernel_the_probe_derived_is_below_the_floor():
    """The floor is built from every kernel its requests derived, whoever asked. A tile the
    staircase was refused and a later request derives is a floor kernel all the same."""

    # The 16 x 16 tile needs the prefetch the seeds carry; the reference kernel has another.
    def prefetched(request, tile):
        if tile == [16, 16] and request["pgr"] != 2:
            return "the 16 x 16 tile needs PrefetchGlobalRead 2"

    types = _types("F8", "F8")
    generator = Generator(prefetched, tile1=16)
    found = _derive(_search(generator, layout=TN, types=types), [dict(PROBE, pgr=1)])
    steps = found["evidence"]["families"][0]["tiles"]["steps"]
    assert [step["products"] for step in steps] == [[1, 2], [2, 1]]
    assert found["evidence"]["families"][0]["DepthU"]["derived_at"] == 128
    assert _extents(found) == [[128, 16, 16]]
    # 2^27 of K is 2 GiB a load under the 16-wide tile and 4 GiB under the 32-wide ones the
    # staircase found.
    size = {"m": 32, "n": 32, "k": 1 << 27, "batch": 1}
    stairs = [{"MacroTile0": 16, "MacroTile1": 32}, {"MacroTile0": 32, "MacroTile1": 16}]
    assert shapes.no_kernel_reason(size, _floor(*stairs, problem_type=TN, types=types))
    assert shapes.no_kernel_reason(size, found) is None
    derived = _derived(generator, prefetched, tile1=16)
    assert len(derived) > 20 and floor.breaches(found, derived) == []
    # Kernels of a family nothing was asked of bound nothing, so the floor claims nothing.
    other = dict(PROBE, mi=[32, 32, 64, 1], du=64, grvw=0)
    alone = _derive(_search(Generator(tile1=16), layout=TN, types=types), [PROBE], seeds=[other])
    assert _extents(alone) == [[1, 1, 1]]
    assert shapes.no_kernel_reason({"m": 9, "n": 9, "k": 1 << 31, "batch": 1}, alone) is None


@needs_generator
@pytest.mark.parametrize("seed", range(6))
def test_no_seed_kernel_is_below_the_floor(seed):
    """Whatever part of the seed grid the generator derives, the floor that asked the seeds
    bounds every one of them. A search can only undercut it with a kernel its seeds did not
    hold (a feature seed, a mutation). The generator here answers every request, seed or
    not, by a coin of its own."""
    from kintsugi.advisor.zeroshot import genes

    def coin(request, tile):
        if request != PROBE:
            words = json.dumps(request, sort_keys=True)
            return "refused" * (random.Random(f"{seed} {words}").random() < 0.6)

    rules = dict(depth=1, tile1=16, reads={A: (8, ()), B: (8, ())}, loads=None, stores=None)
    generator = Generator(coin, **rules)
    search = _search(generator)
    through, calls = search.requests, []
    search.requests = lambda genomes: calls.append(list(genomes)) or through(genomes)
    seeds = genes.Space("mi", None, wavefront=64).seeds()
    assert sum(1 for genome in seeds if genome["grvw"]) > 100 < len(seeds) - 100
    found = _derive(search, [PROBE], seeds=seeds)
    # Every seed reached the search's own ``requests`` while the floor was derived, the wide
    # ones in one whole batch, then the narrow ones, and no other list of genomes.
    batches = [[g for g in seeds if not g["grvw"]], [g for g in seeds if g["grvw"]]]
    assert calls[:2] == batches and all(call in batches for call in calls)
    told = {json.dumps(request, sort_keys=True) for request in generator.asked}
    # The search asks the seeds exactly as the floor asked them, so the oracle has every
    # answer, and each kernel among them is bounded by a floor kernel.
    _, requests = search.requests(seeds)
    assert all(json.dumps(request, sort_keys=True) in told for request in requests)
    states = [c.state for c in Generator(coin, **rules).derive_many(requests) if c.legal]
    assert len(states) > 100 and floor.breaches(found, states) == []
    # A narrow-read seed was asked that one way, once.
    narrow = [genome for genome in seeds if genome["grvw"]]
    reading = [request for request in generator.asked if request.get("grvw")]
    assert reading == search.requests(narrow)[1]
    # That way is the search's request, with the size gate of a narrow-read kernel, and not
    # the parameters of the genome alone. Those are another request, with another answer.
    assert all(request["AssertAnySizeLessThan"] == GATE for request in reading)
    bare = search.params(narrow, search.instruction)
    assert not any("AssertAnySizeLessThan" in request for request in bare)
    assert not any(json.dumps(request, sort_keys=True) in told for request in bare)
    derived = Generator(coin, **rules).derive_many(reading)
    assert found["evidence"]["seeds"] == {
        "asked": len(seeds),
        "derived": len(states),
        "narrow": {
            "asked": len(narrow),
            "derived": sum(1 for certificate in derived if certificate.legal),
        },
    }
    # Nor is any other kernel the floor's own requests derived.
    assert floor.breaches(found, _derived(generator, coin, **rules)) == []
    # With the probe kernel as its only seed the same generator leaves the kernels of the
    # other seeds below the floor.
    lone = Generator(coin, **rules)
    alone = _derive(_search(lone), [PROBE])
    assert alone["evidence"]["seeds"]["asked"] == alone["evidence"]["seeds"]["derived"] == 1
    assert _extents(found) != _extents(alone) or floor.breaches(alone, states) == []
    assert floor.breaches(alone, _derived(lone, coin, **rules)) == []
    # Asked without any seed, the same generator's floor rests on its probe kernel and the
    # six buffer requests of it. It claims nothing of reads, tiles and depth, whatever the
    # coin, so neither a seed kernel nor a kernel of its own requests is below it.
    unseeded = Generator(coin, **rules)
    nothing = _derive(_search(unseeded), [PROBE], seeds=())
    assert (
        nothing["evidence"]["unclaimed"] == floor.UNCLAIMED and "seeds" not in nothing["evidence"]
    )
    assert len(unseeded.asked) == nothing["evidence"]["requests"] == 1 + 3 + 3
    own = _derived(unseeded, coin, **rules)
    flags = {name: not any(state[name] is False for state in own) for name in floor.BUFFERS}
    least = dict.fromkeys((A, B, *floor.EXTENT), 1)
    assert _strict(nothing["kernels"]) == _strict([dict(KERNEL, **least, **flags)])
    assert floor.breaches(nothing, states) == [] and floor.breaches(nothing, own) == []


@needs_generator
def test_a_read_only_some_seed_kernels_take_is_found(monkeypatch):
    """The search asks its narrow-read seeds for the floor's width and no narrower one, so
    the floor of a read rests on every kernel those seeds are placed on, not on a few
    references. A width one of them takes is found."""
    from kintsugi.advisor.zeroshot import genes

    # One element of A is read on a 32-wide tile only, and beside the default read of B.
    def narrow(request, tile):
        if request.get(A) == 1 and (tile[0] != 32 or B in request):
            return "GRVWA 1 needs a 32-wide tile"

    rules = dict(depth=1, tile1=16, reads={A: (2, ()), B: (8, ())})
    seeds = genes.Space("mi", None, wavefront=64).seeds()
    placed = {(g["wt0"] * g["wg0"], g["wt1"] * g["wg1"]) for g in seeds if g["grvw"]}
    assert {(2, 1), (1, 1), (4, 4)} <= placed
    placed_on = {json.dumps(dict(g, grvw=0), sort_keys=True) for g in seeds if g["grvw"]}
    # The references are 16 and 64 wide. Alone they miss it, and M = 1 would leave the domain.
    alone = _derive(_search(Generator(narrow, **rules)), [PROBE])
    assert alone["kernels"][0][A] == 2 and alone["no_kernel"][0]["sizes"] == "M < 2"
    assert alone["no_kernel"][0]["why"] == "GRVWA 1 needs a 32-wide tile"
    generator = Generator(narrow, **rules)
    found = _derive(_search(generator), [PROBE], seeds=seeds)
    evidence = found["evidence"][A]
    assert evidence["default"] == 2 and evidence["narrower"][0]["derived_with"] == {A: 1}
    assert found["kernels"][0][A] == 1 and evidence["derived"] == 1
    assert shapes.least_sizes(found) == {"m": 1, "n": 1}
    # The seeds themselves ask both operands narrow, which this generator refuses. The width
    # was found by asking A alone on the kernels the seeds are placed on.
    assert found["evidence"]["seeds"]["narrow"]["derived"] > 0
    ones = [r for r in generator.asked if r.get(A) == 1 and r.get("grvw") == 1]
    assert ones and not any(c.legal for c in Generator(narrow, **rules).derive_many(ones))
    assert floor.breaches(found, _derived(generator, narrow, **rules)) == []

    # A width that needs another one of the other operand is found on the seed kernels too.
    # Here one element of A is read on a 32-wide tile, beside four elements of B and no other.
    def paired(request, tile):
        if request.get(A) == 1 and (tile[0] != 32 or request.get(B) != 4):
            return "GRVWA 1 needs a 32-wide tile and GRVWB 4"

    generator = Generator(paired, **rules)
    found = _derive(_search(generator), [PROBE], seeds=seeds)
    evidence = found["evidence"][A]
    assert evidence["narrower"] == [
        {"asked": 1, "requests": evidence["requests"], "derived_with": {A: 1, B: 4}}
    ]
    # Asked alone, on every kernel, and refused, then beside every width of B, all eight.
    assert evidence["requests"] == 9 * (2 + len(placed_on))
    assert found["kernels"][0][A] == 1 and shapes.least_sizes(found)["m"] == 1
    assert _derive(_search(Generator(paired, **rules)), [PROBE])["kernels"][0][A] == 2

    # An operand whose narrower widths could not all be asked claims nothing (one element).
    monkeypatch.setattr(floor, "READ_REQUESTS", 8)
    short = _derive(_search(Generator()), [PROBE])
    assert short["evidence"][B]["cut_short_at"] == 1 and short["evidence"][B]["derived"] == 16
    assert short["evidence"][B]["requests"] == 8
    assert short["kernels"][0][B] == 1 and short["kernels"][0][A] == 1
    assert [item["rule"] for item in short["no_kernel"]] == [
        "BufferLoadOffsetLimitCheck or BufferStoreOffsetLimitCheck"
    ]


@needs_generator
def test_a_buffer_the_generator_derives_off_bounds_nothing():
    plain = Generator(loads=None, stores=None, reads={A: (8, ()), B: (8, ())}, tile1=16, depth=4)
    found = _derive(_search(plain), [dict(PROBE, du=32)])
    (kernel,) = found["kernels"]
    assert kernel["BufferLoad"] is False and kernel["BufferStore"] is False
    assert found["evidence"]["BufferLoad"]["derived_off_with"] == {"BufferLoad": False}
    assert found["evidence"]["families"][0]["DepthU"]["derived_at"] == 4
    assert [kernel[name] for name in (A, B, *floor.EXTENT)] == [1, 1, 4, 16, 16]
    assert found["no_kernel"] == [] and _domain(found) == _domain()
    # Flat stores need an unsplit kernel that is not persistent, so they are asked beside each.
    split = Generator(loads=None, stores=NO_FLAT_STORES, tile1=16)
    found = _derive(_search(split), [PROBE])
    assert found["kernels"][0]["BufferStore"] is False
    assert found["evidence"]["BufferStore"]["derived_off_with"] == {
        "BufferStore": False,
        "GlobalSplitU": 1,
    }
    stores = [r for r in split.asked if r.get("BufferStore") is False]
    assert {(r.get("GlobalSplitU"), r["sk"]) for r in stores} == {(None, 0), (1, 0), (None, 3)}

    # Every listed request is made, also after one derived the buffer off. A kernel only a
    # later one derives counts for the floor all the same. Here flat loads derive at every
    # prefetch, and one element of A is read at the last only.
    def late(request, tile):
        if request.get("BufferLoad") is False:
            request.setdefault(A, 1 if request["pgr"] == 2 else 4)

    lazy = Generator(late, loads=None, stores=None, tile1=16, reads={A: (4, (1, 2, 3)), B: (8, ())})
    found = _derive(_search(lazy), [dict(PROBE, pgr=1)])
    assert found["evidence"]["BufferLoad"]["derived_off_with"] == {"BufferLoad": False}
    assert {r["pgr"] for r in lazy.asked if r.get("BufferLoad") is False} == {0, 1, 2}
    assert found["evidence"]["BufferLoad"]["requests"] == 6
    assert found["kernels"][0][A] == 1 and found["evidence"][A]["derived"] == 1
    # The read requests were refused one, two and three elements, which the family keeps;
    # none of them is below the read of one element a buffer request derived.
    told = found["evidence"]["families"][0]["narrower"][A]
    assert [step["asked"] for step in told] == [1, 2, 3] and all(step["refused"] for step in told)
    assert found["evidence"][A]["narrower"] == []


@needs_generator
def test_the_floor_is_the_least_of_everything_its_oracle_derived():
    """A kernel the oracle derived before its floor was asked, for whoever asked, counts like
    the answers to the floor's own requests. The floor comes down to it."""
    own, other = [16, 16, 128, 1], [32, 32, 64, 1]
    plain = _derive(_search(Generator()), [PROBE])
    assert _strict(plain["kernels"]) == _strict([KERNEL])
    assert plain["evidence"]["derived_before"] == {"kernels": 0, "vector": 0, "below": 0}
    # A kernel at or above the floor changes nothing; one below it is a floor kernel.
    above, shallow = _known(own, DepthU=256, MacroTile1=64), _known(own, DepthU=64)
    found = _derive(_search(Generator()), [PROBE], known=[above, shallow])
    assert _extents(found) == [[64, 16, 32]]
    assert found["evidence"]["derived_before"] == {"kernels": 2, "vector": 0, "below": 1}
    assert floor.breaches(found, [above[1].state, shallow[1].state]) == []
    assert (
        floor.breaches(plain, [above[1].state]) == [] != floor.breaches(plain, [shallow[1].state])
    )
    # The assembler is asked of a kernel below the floor of the others, and of no other one.
    # What it does not take is no kernel, and its words are kept.
    asked = []

    def assembler(certificate):
        asked.append(certificate)
        return "error: unknown operand" if certificate is shallow[1] else None

    found = _derive(_search(Generator()), [PROBE], known=[above, shallow], assembles=assembler)
    assert _strict(found["kernels"]) == _strict([KERNEL])
    assert found["evidence"]["derived_before"] == {
        "kernels": 1,
        "vector": 0,
        "below": 0,
        "left_out": [{"kernel": dict(KERNEL, DepthU=64), "refusal": "error: unknown operand"}],
        "not_assembled": {"error: unknown operand": 1},
    }
    assert shallow[1] in asked and above[1] not in asked
    # A vector kernel TensileLite derived for the type of a matrix-instruction library is a
    # kernel of the type and a family of its own, here one that reads one element of B.
    vector = _known((), DepthU=8, MacroTile0=32, MacroTile1=32, **{B: 1})
    found = _derive(_search(Generator()), [PROBE], known=[vector])
    assert _extents(found) == [[128, 16, 32], [8, 32, 32]]
    assert [kernel[B] for kernel in found["kernels"]] == [1, 1]
    assert found["evidence"]["derived_before"] == {"kernels": 1, "vector": 1, "below": 1}
    assert [family["instruction"] for family in found["evidence"]["families"]] == [own]
    assert (
        floor.breaches(found, [vector[1].state]) == [] != floor.breaches(plain, [vector[1].state])
    )
    size = {"m": 5, "n": 1, "k": 9, "batch": 153}
    assert shapes.no_kernel_reason(size, plain) and shapes.no_kernel_reason(size, found) is None
    # Without the seeds too. There only a buffer flag is claimed, and it is read from all.
    flat = _known((), BufferLoad=False)
    found = floor.derive(_search(Generator()), _families([PROBE]), known=[flat])
    assert found["kernels"][0]["BufferLoad"] is False and found["kernels"][0]["BufferStore"] is True
    assert found["evidence"]["derived_before"] == {"kernels": 1, "vector": 1, "below": 1}
    # Of two kernels alike, one of which the assembler refuses, the other counts and the
    # refusal is kept, whichever comes first. Each is held against the floor of the floor's
    # own requests, not against one the other has already lowered.
    twin = _known(own, DepthU=64)
    takes = lambda kernel: "error: unknown operand" if kernel is twin[1] else None  # noqa: E731
    for known in ([shallow, twin], [twin, shallow]):
        found = _derive(_search(Generator()), [PROBE], known=known, assembles=takes)
        assert _extents(found) == [[64, 16, 32]]
        assert found["evidence"]["derived_before"] == {
            "kernels": 1,
            "vector": 0,
            "below": 1,
            "left_out": [{"kernel": dict(KERNEL, DepthU=64), "refusal": "error: unknown operand"}],
            "not_assembled": {"error: unknown operand": 1},
        }
    # A kernel another oracle derived is judged by that oracle's assembler, and every refusal
    # is kept, not the most frequent ones.
    theirs = [
        (*_known(own, DepthU=depth), lambda kernel, depth=depth: f"no {depth}")
        for depth in (8, 16, 32, 64)
    ]
    found = _derive(_search(Generator()), [PROBE], known=theirs)
    assert _strict(found["kernels"]) == _strict([KERNEL])
    assert found["evidence"]["derived_before"] == {
        "kernels": 0,
        "vector": 0,
        "below": 0,
        "left_out": [
            {"kernel": dict(KERNEL, DepthU=depth), "refusal": f"no {depth}"}
            for depth in (8, 16, 32, 64)
        ],
        "not_assembled": {"no 16": 1, "no 32": 1, "no 64": 1, "no 8": 1},
    }
    # A kernel of a shape whose instruction the assembler does not have is none by the
    # shape's name. Every kernel of the shape carries that instruction.
    stray = _known(other, DepthU=64, MacroTile0=32, MacroTile1=32)
    families = [
        {"instruction": None, "kernels": [PROBE]},
        {"instruction": other, "kernels": [dict(PROBE, du=64, mi=other)]},
    ]
    missing = Published()
    missing.assembler = {tuple(other): "invalid instruction: v_mfma_f32_32x32x64_f8f6f4"}
    final = synth.final_refusal
    found = floor.derive(
        _search(missing), families, None, ONE, missing.assembles, final, known=[stray]
    )
    assert found["evidence"]["discarded"] == {str(other): {missing.assembler[tuple(other)]: 1}}
    assert found["evidence"]["unbuilt"] == [str(other)]
    assert _strict(found["kernels"]) == _strict([KERNEL])
    assert found["evidence"]["derived_before"] == {"kernels": 0, "vector": 0, "below": 0}
    # One of a shape whose named kernels only ran out is judged by itself. It derived, so it
    # is a kernel, of a family nothing was asked of; unless the assembler refuses that one.
    pressure = "Number of defined SGPRS (117) overflowed max SGPRS (106)."
    for refusal in (None, "error: unknown operand"):
        out = Published(lambda request, tile: pressure * bool(request.get("mi")))
        out.assembles = lambda kernel, refusal=refusal: refusal if kernel is stray[1] else None
        found = floor.derive(_search(out), families, None, ONE, out.assembles, final, known=[stray])
        assert found["evidence"]["discarded"] == {str(other): {pressure: 1}}
        assert "unbuilt" not in found["evidence"]
        assert _extents(found) == ([[128, 16, 32]] if refusal else [[1, 1, 1]])
        kernel = dict(KERNEL, DepthU=64, MacroTile0=32, MacroTile1=32)
        assert found["evidence"]["derived_before"] == (
            {
                "kernels": 0,
                "vector": 0,
                "below": 0,
                "left_out": [{"kernel": kernel, "refusal": refusal}],
                "not_assembled": {refusal: 1},
            }
            if refusal
            else {"kernels": 1, "vector": 0, "below": 1}
        )
    # One of a shape nothing was asked of is a kernel of which no more is known. Nothing is
    # claimed of its tile and its depth, so nothing of any.
    found = _derive(_search(Generator()), [PROBE], known=[stray])
    assert _extents(found) == [[1, 1, 1]]
    assert found["evidence"]["derived_before"] == {"kernels": 1, "vector": 0, "below": 1}
    # A read is left out by the refusals of the widths below it. Where the least read is one
    # of kernels no read was asked of, there are none, so nothing is claimed of that read.
    reads = {A: (8, ()), B: (16, (1, 2, 3))}
    wide = _derive(_search(Generator(reads=reads)), [PROBE])
    assert wide["kernels"][0][B] == 4 and wide["no_kernel"][0]["sizes"] == "N < 4"
    two = _known((), DepthU=256, **{B: 2})
    found = _derive(_search(Generator(reads=reads)), [PROBE], known=[two])
    assert _extents(found) == [[128, 16, 32]] and found["kernels"][0][B] == 1
    assert found["evidence"][B]["derived"] == 2
    assert found["evidence"]["families"][0]["reads"][B] == 4
    assert not any(item["sizes"].startswith("N <") for item in found["no_kernel"])
    assert floor.breaches(found, [two[1].state]) == []
    # A kernel of another oracle may bring a read down and never up. One of the search's
    # oracle that reads two elements, of the family that was asked, leaves the read
    # unclaimed as the vector kernel left it; the same kernel of the floor's own oracle is
    # one of the published type, and the family's refusals stand behind N < 2.
    again = _known([16, 16, 128, 1], **{B: 2})
    theirs = floor.Known(*again, None, False)
    found = _derive(_search(Generator(reads=reads)), [PROBE], known=[two, theirs])
    assert found["kernels"][0][B] == 1 and found["evidence"][B]["derived"] == 2
    assert not any(item["sizes"].startswith("N <") for item in found["no_kernel"])
    found = _derive(_search(Generator(reads=reads)), [PROBE], known=[two, again])
    assert found["kernels"][0][B] == 2 and found["evidence"]["families"][0]["reads"][B] == 2
    assert [item["sizes"] for item in found["no_kernel"]][0] == "N < 2"
    assert found["no_kernel"][0]["why"] == HALF_BYTE
    # Whether the oracle the floor is asked of derived a kernel without a buffer is kept
    # apart from the floor's flag, which a kernel of another oracle turns off as well.
    for mine in (True, False):
        flat = floor.Known(own, _known(own, BufferStore=False)[1], None, mine)
        found = _derive(_search(Generator()), [PROBE], known=[flat])
        assert [kernel["BufferStore"] for kernel in found["kernels"]] == [False]
        assert found["evidence"]["BufferStore"]["without"] is mine
        assert found["evidence"]["BufferLoad"]["without"] is False


@needs_generator
def test_a_kernel_the_assembler_refused_stays_refused():
    """A kernel left out when the earlier kernels joined is no kernel afterwards either. A
    pass that asks the same request later is told the assembler's refusal, not given the
    answer the oracle kept."""
    own = [16, 16, 128, 1]

    # The 16 x 16 tile reads one element of B, which nothing else does, and derives at
    # depth 256 with its default read of A.
    def one_of_b(request, tile):
        if (tile == [16, 16]) != (request.get(B) == 1):
            return "one element of B is read on the 16 x 16 tile, and there only"
        if tile == [16, 16] and (request["du"] != 256 or A in request):
            return "the 16 x 16 tile derives at depth 256 with its default read of A"

    rules = dict(tile1=16, reads={A: (8, ()), B: (8, ())})
    alone = _derive(_search(Generator(one_of_b, **rules)), [PROBE])
    assert _extents(alone) == [[128, 16, 32], [128, 32, 16]] and alone["kernels"][0][B] == 2
    # The oracle derived that tile before, and another kernel that reads one element of B.
    generator = Generator(one_of_b, **rules)
    small = dict(PROBE, wt0=1, wt1=1, wg0=1, wg1=1, **{B: 1})
    (kept,) = generator.derive_many([small])
    assert kept.legal and kept.state["MacroTile1"] == 16
    known = [(own, kept, lambda kernel: "error: unknown operand"), _known(own, **{B: 1})]
    found = _derive(_search(generator), [PROBE], known=known)
    # The second brings the read down, and the tiles are asked with it. Among them is the
    # request of the first, which is answered with the assembler's refusal.
    assert found["kernels"][0][B] == 1 and generator.asked.count(small) == 2
    assert _extents(found) == [[128, 16, 32], [128, 32, 16]]
    assert found["evidence"]["derived_before"] == {
        "kernels": 1,
        "vector": 0,
        "below": 1,
        "left_out": [
            {
                "kernel": dict(KERNEL, DepthU=256, MacroTile1=16, **{A: 8, B: 1}),
                "refusal": "error: unknown operand",
            }
        ],
        "not_assembled": {"error: unknown operand": 1},
    }
    # Taken by the assembler, the same kernel is a floor kernel.
    generator = Generator(one_of_b, **rules)
    known = [(own, generator.derive_many([small])[0]), _known(own, **{B: 1})]
    assert _extents(_derive(_search(generator), [PROBE], known=known)) == [[128, 16, 16]]
    # What a pass is told of a refused kernel is the assembler's refusal, marked as the
    # assembler's, since the generator derived that kernel.
    generator = Generator(one_of_b, **rules)
    (kept,) = generator.derive_many([small])
    probe = floor._Probe(_search(generator), None, ONE)
    probe.rejected[id(kept)] = "error: unknown operand"
    bare = {key: value for key, value in small.items() if key != B}
    (told,) = probe.ask(("tile", ()), [bare], {B: 1})
    assert not told.legal and told.reasons == ["the assembler: error: unknown operand"]
    assert floor._why([told]) == {"the assembler: error: unknown operand": 1}
    assert probe.states == [] and probe.requests == 1 and generator.asked.count(small) == 2


@needs_generator
def test_an_earlier_kernel_of_a_shape_that_is_no_family_is_asked_of_the_assembler():
    """A kernel of a shape nothing was asked of leaves nothing claimed of any tile or depth,
    also where it lies above the floor of the other kernels. So the assembler is asked of it
    there too, and what the assembler does not take is no kernel."""
    other = [32, 32, 64, 1]
    families = [
        {"instruction": None, "kernels": [PROBE]},
        {"instruction": other, "kernels": [dict(PROBE, du=64, mi=other)]},
    ]
    # The generator refuses the kernel the shape is tried on, so the shape is no family.
    pressure = "Number of defined SGPRS (117) overflowed max SGPRS (106)."
    stray = _known(other, DepthU=256, MacroTile0=64, MacroTile1=64)
    plain = _derive(_search(Generator()), [PROBE])
    assert _extents(plain) == [[128, 16, 32]] and floor.breaches(plain, [stray[1].state]) == []
    for refusal in (None, "error: unknown operand"):
        out, asked = Published(lambda request, tile: pressure * bool(request.get("mi"))), []

        def assembles(kernel, refusal=refusal, asked=asked):
            asked.append(kernel)
            return refusal if kernel is stray[1] else None

        final = synth.final_refusal
        found = floor.derive(_search(out), families, None, ONE, assembles, final, known=[stray])
        assert found["evidence"]["discarded"] == {str(other): {pressure: 1}}
        assert "unbuilt" not in found["evidence"] and stray[1] in asked
        assert _extents(found) == ([[128, 16, 32]] if refusal else [[1, 1, 1]])
        kernel = dict(KERNEL, DepthU=256, MacroTile0=64, MacroTile1=64)
        assert found["evidence"]["derived_before"] == (
            {
                "kernels": 0,
                "vector": 0,
                "below": 0,
                "left_out": [{"kernel": kernel, "refusal": refusal}],
                "not_assembled": {refusal: 1},
            }
            if refusal
            else {"kernels": 1, "vector": 0, "below": 0}
        )


@needs_generator
def test_a_buffer_flag_is_read_from_everything_derived(monkeypatch):
    """Neither buffer flag is decided while requests are still made. Here every request for
    flat loads is refused, and the unsplit kernel asked for flat stores comes back without
    either buffer, so a kernel without buffer loads exists, whichever request derived it."""

    def unsplit(request, tile):
        if request.get("GlobalSplitU") == 1:
            request["BufferLoad"] = False
        elif request.get("BufferLoad") is False:
            return NO_FLAT_LOADS

    rules = dict(loads=None, stores=NO_FLAT_STORES)
    for seeds in (None, ONE):
        generator = Generator(unsplit, **rules)
        found = floor.derive(_search(generator), _families([PROBE]), None, seeds)
        assert [kernel["BufferLoad"] for kernel in found["kernels"]] == [False]
        assert [kernel["BufferStore"] for kernel in found["kernels"]] == [False]
        loads, stores = (found["evidence"][name] for name in floor.BUFFERS)
        # No request for flat loads derived a kernel; the store request that did is named.
        assert "derived_off_with" not in loads
        assert loads["refused"] == {NO_FLAT_LOADS: 3 * len(found["evidence"]["references"])}
        assert stores["derived_off_with"] == {
            "BufferLoad": False,
            "BufferStore": False,
            "GlobalSplitU": 1,
        }
        assert not any("OffsetLimit" in item["rule"] for item in found["no_kernel"])
        assert floor.breaches(found, _derived(generator, unsplit, **rules)) == []
    # A floor is held against everything it was built from before it is returned. One that
    # is above a kernel of its own collection is an error, not a floor.
    kernels = floor._kernels
    wrong = lambda *args: [dict(kernel, BufferLoad=True) for kernel in kernels(*args)]  # noqa: E731
    monkeypatch.setattr(floor, "_kernels", wrong)
    for seeds in (None, ONE):
        with pytest.raises(
            RuntimeError, match="above a kernel it was built from.*BufferLoad False"
        ):
            floor.derive(_search(Generator(unsplit, **rules)), _families([PROBE]), None, seeds)
    # A kernel the oracle derived before is of that collection like the answers to the
    # floor's own requests. Here no request derives a kernel without buffer loads, and one
    # derived before is the only one.
    flat = _known([16, 16, 128, 1], BufferLoad=False)
    # Whichever oracle derived it, the floor's own or the search's where that is another.
    for known in (flat, floor.Known(*flat, mine=False)):
        for seeds in (None, ONE):
            plain = Generator()
            with pytest.raises(
                RuntimeError, match="above a kernel it was built from.*BufferLoad False"
            ):
                floor.derive(_search(plain), _families([PROBE]), None, seeds, known=[known])
            assert not any(state["BufferLoad"] is False for state in _derived(plain))


@needs_generator
def test_a_floor_claims_nothing_of_what_its_requests_did_not_settle(monkeypatch):
    """No seed is as none given, and passes that still ask after ``ROUNDS`` rounds have not
    made every request of their lists. Nothing is then claimed of reads, tiles and depth."""
    least = dict.fromkeys((A, B, *floor.EXTENT), 1)
    for seeds in (None, (), []):
        found = floor.derive(_search(Generator()), _families([PROBE]), None, seeds)
        assert _strict(found["kernels"]) == _strict([dict(KERNEL, **least)])
        assert (
            found["evidence"]["unclaimed"] == floor.UNCLAIMED and "seeds" not in found["evidence"]
        )
    # The passes ask by what was derived. Here the first round finds the narrow reads, the
    # second asks the tiles and the depths with them, and the third asks nothing further.
    settled = _derive(_search(Generator()), [PROBE])
    assert _strict(settled["kernels"]) == _strict([KERNEL])
    assert settled["evidence"]["rounds"] == 3 and "unclaimed" not in settled["evidence"]
    monkeypatch.setattr(floor, "ROUNDS", 2)
    generator = Generator()
    found = _derive(_search(generator), [PROBE])
    assert _strict(found["kernels"]) == _strict([dict(KERNEL, **least)])
    assert found["evidence"]["unclaimed"] == floor.UNSETTLED and found["evidence"]["rounds"] == 2
    # What was derived is bounded all the same, and what would be left out stays inside.
    assert floor.breaches(found, _derived(generator)) == []
    size = {"m": 5, "n": 1, "k": 9, "batch": 153}
    assert shapes.no_kernel_reason(size, settled) and shapes.no_kernel_reason(size, found) is None


@needs_generator
def test_a_read_found_late_is_asked_of_the_tiles_again(monkeypatch):
    """The passes ask by what was derived, so a read that joins after the tiles were asked
    sends the tiles round again. Here it is one element of B, which the 16-wide tile needs
    and which a kernel the oracle derived before brings."""
    nn = {"TransposeA": False, "TransposeB": False}

    def one_of_b(request, tile):
        if (tile[1] == 16) != (request.get(B) == 1):
            return "one element of B is read on a 16-wide tile, and there only"

    rules = dict(depth=64, tile1=16, reads={A: (2, (1,)), B: (2, ())})
    types = _types("F8", "F8")
    alone = _derive(_search(Generator(one_of_b, **rules), layout=nn, types=types), [PROBE])
    assert _extents(alone) == [[64, 16, 32]] and alone["evidence"]["rounds"] == 2
    # B bounds no size here, and no read request of the family's kernels derives one element
    # of it. A kernel the oracle derived before did, on a 64 x 16 tile.
    earlier = _known([16, 16, 128, 1], DepthU=256, MacroTile0=64, MacroTile1=16, **{A: 2, B: 1})
    generator = Generator(one_of_b, **rules)
    found = _derive(_search(generator, layout=nn, types=types), [PROBE], known=[earlier])
    (own,) = found["evidence"]["families"]
    assert own["reads"] == {A: 2}
    assert found["evidence"][B]["default"] == 2 and found["evidence"][B]["derived"] == 1
    # The tiles were asked again with it, so the 16 x 16 tile is the smallest, not 16 x 32.
    assert own["tiles"]["steps"] == [
        {
            "products": [1, 1],
            "genome": dict(PROBE, wt0=1, wt1=1, wg0=1, wg1=1),
            "MacroTile0": 16,
            "MacroTile1": 16,
            "with": {B: 1},
        }
    ]
    assert _extents(found) == [[64, 16, 16]] and found["evidence"]["rounds"] == 4
    assert found["evidence"]["derived_before"] == {"kernels": 1, "vector": 0, "below": 1}
    # 2^27 of K under a 16-wide tile of B is a load of 2 GiB; under the 32-wide one, 4 GiB.
    size = {"m": 8, "n": 32, "k": 1 << 27, "batch": 1}
    assert shapes.no_kernel_reason(size, found) is None
    assert shapes.no_kernel_reason(size, alone) == "BufferLoadOffsetLimitCheck B"
    assert floor.breaches(found, [*_derived(generator, one_of_b, **rules), earlier[1].state]) == []
    # Stopped short, the floor claims nothing of reads, tiles and depth, which is one of each
    # and not what the unfinished rounds had found. It is stopped in the round the earlier
    # kernel joins in, which itself asks nothing further (2), and in the next, which the kernel
    # sends the tiles round in (3).
    for rounds in (2, 3):
        monkeypatch.setattr(floor, "ROUNDS", rounds)
        generator = Generator(one_of_b, **rules)
        short = _derive(_search(generator, layout=nn, types=types), [PROBE], known=[earlier])
        assert short["evidence"]["unclaimed"] == floor.UNSETTLED
        assert short["evidence"]["rounds"] == rounds
        assert short["evidence"]["derived_before"] == {"kernels": 1, "vector": 0, "below": 1}
        claimed = [[kernel[name] for name in (A, *floor.EXTENT)] for kernel in short["kernels"]]
        assert claimed == [[1, 1, 1, 1]] and not any(B in kernel for kernel in short["kernels"])
        assert shapes.no_kernel_reason(size, short) is None
        derived = [*_derived(generator, one_of_b, **rules), earlier[1].state]
        assert floor.breaches(short, derived) == []


@needs_generator
def test_the_reads_and_the_buffers_are_asked_of_every_kernel_of_a_family():
    """The reference only says where the tiles and depths of a family start. Its reads and
    the six buffer requests are asked of every kernel it was tried on that derives, and of
    its smallest tile kernels as they derived, with the reads they derived with."""
    from kintsugi.advisor.zeroshot import genes

    narrow_side = dict(PROBE, wt1=1, wg1=1)  # a 64 x 16 tile, tried after the probe kernel

    # Flat stores derive on the 64 x 16 tile only.
    def flat_stores(request, tile):
        if request.get("BufferStore") is False and tile != [64, 16]:
            return NO_FLAT_STORES

    rules = dict(tile1=16, stores=None)
    generator = Generator(flat_stores, **rules)
    families = [{"instruction": None, "kernels": [PROBE, narrow_side]}]
    found = floor.derive(_search(generator), families, None, ONE)
    (own,) = found["evidence"]["families"]
    assert own["reference"] == PROBE and own["tried"] == {"kernels": 2, "derived": 2}
    assert found["evidence"]["references"][:2] == [PROBE, narrow_side]
    assert [kernel["BufferStore"] for kernel in found["kernels"]] == [False]
    assert found["evidence"]["BufferStore"]["derived_off_with"] == {"BufferStore": False}
    stores = [request for request in generator.asked if request.get("BufferStore") is False]
    assert {tuple(Generator.tile(request)) for request in stores} == {(64, 64), (64, 16), (16, 16)}
    # The reads as well. One element of B is refused on each of the three kernels alone, so
    # each is asked for it beside every registry width of A. That is the one request and the
    # eight pairs, in that order, kernel by kernel.
    small = dict(PROBE, wt0=1, wt1=1, wg0=1, wg1=1)
    widths = sorted(width for width in genes.registry(A) if type(width) is int and width > 0)
    assert len(widths) == 8 and widths[0] == 1

    def ones(genome):
        """The requests for one element of B on a kernel, in the order they were made."""
        named = lambda request: {k: v for k, v in request.items() if k not in (A, B)}  # noqa: E731
        return [r for r in generator.asked if r.get(B) == 1 and named(r) == genome]

    nine = lambda genome: [  # noqa: E731
        dict(genome, **{B: 1}),
        *(dict(genome, **{B: 1, A: width}) for width in widths),
    ]
    for genome in (PROBE, narrow_side, small):
        assert ones(genome) == nine(genome)
    # The same family started from its probe kernel alone keeps the store check.
    alone = _derive(_search(Generator(flat_stores, **rules)), [PROBE])
    assert [kernel["BufferStore"] for kernel in alone["kernels"]] == [True]

    # The 16 x 16 tile reads two elements of B and no other number, and flat loads derive on
    # that tile only. Asked of the tile as it derived, they derive.
    def flat_loads(request, tile):
        if tile == [16, 16] and request.get(B) != 2:
            return "the 16 x 16 tile reads two elements of B"
        if request.get("BufferLoad") is False and tile != [16, 16]:
            return NO_FLAT_LOADS

    rules = dict(tile1=16, loads=None, reads={A: (8, ()), B: (8, (1,))})
    generator = Generator(flat_loads, **rules)
    found = _derive(_search(generator), [PROBE])
    (step,) = found["evidence"]["families"][0]["tiles"]["steps"]
    assert step["products"] == [1, 1] and step["with"] == {B: 2}
    assert [kernel["BufferLoad"] for kernel in found["kernels"]] == [False]
    loads = [request for request in generator.asked if request.get("BufferLoad") is False]
    small = [request for request in loads if Generator.tile(request) == [16, 16]]
    assert [(request["pgr"], request[B]) for request in small] == [(0, 2), (1, 2), (2, 2)]
    tiles = {tuple(Generator.tile(request)) for request in loads}
    assert tiles == {(64, 64), (16, 32), (32, 16), (16, 16)}
    # The tile is found after the family's first kernel, and it is asked for one element of
    # B like that kernel, in place of the two it derived with. It is asked alone and beside
    # each width of A, and all are refused.
    found_late = dict(PROBE, wt0=1, wt1=1, wg0=1, wg1=1)
    assert ones(PROBE) == nine(PROBE) and ones(found_late) == nine(found_late)
    again = Generator(flat_loads, **rules)
    assert not any(certificate.legal for certificate in again.derive_many(ones(found_late)))
    # Flat stores of that tile are asked the three ways, each with its two elements of B.
    stores = [request for request in generator.asked if request.get("BufferStore") is False]
    tile = dict(PROBE, wt0=1, wt1=1, wg0=1, wg1=1, **{B: 2})
    assert [request for request in stores if Generator.tile(request) == [16, 16]] == [
        dict(tile, BufferStore=False),
        dict(tile, BufferStore=False, GlobalSplitU=1),
        dict(tile, sk=3, BufferStore=False),
    ]
    assert floor.breaches(found, _derived(generator, flat_loads, **rules)) == []


@needs_generator
def test_a_family_that_starts_from_a_narrow_seed_is_asked_its_default_tiles():
    """A family may start from a narrow-read seed. Its tiles and depths are asked from that
    kernel as the generator reads it by default, the seed's own kernel counts with its
    certificate, and the record tells the reads no request named from those a seed named."""
    seeds = [
        dict(wt0=1, wt1=1, wg0=1, wg1=2, du=128, pgr=2, lds1=0, sk=0, grvw=2),
        dict(wt0=1, wt1=1, wg0=1, wg1=2, du=128, pgr=2, lds1=0, sk=0, grvw=0),
    ]

    # The probe kernel is out of registers, and the 16 x 16 tile derives at depth 256 as the
    # generator reads it, with no read named.
    def default_only(request, tile):
        if tile == [64, 64]:
            return "Number of defined SGPRS (117) overflowed max SGPRS (106)."
        if tile == [16, 16] and (request["du"] != 256 or A in request or B in request):
            return "the 16 x 16 tile derives at depth 256 with its default reads"

    rules = dict(tile1=16, reads={A: (8, (1,)), B: (8, ())})
    generator = Generator(default_only, **rules)
    found = _derive(_search(generator), [PROBE], seeds=seeds)
    (own,) = found["evidence"]["families"]
    assert own["reference"] == seeds[0] and own["tried"]["derived"] == 0
    (step,) = own["tiles"]["steps"]
    assert step["products"] == [1, 1] and step["genome"]["du"] == 256 and "with" not in step
    assert "grvw" not in step["genome"] and _extents(found) == [[128, 16, 16]]
    # A reads eight elements where no request names a read, the narrow seed two. One is
    # refused, in the generator's words.
    record = found["evidence"][A]
    assert (record["default"], record["narrow_seeds"], record["derived"]) == (8, 2, 2)
    assert [step["asked"] for step in record["narrower"]] == [1]
    assert list(record["narrower"][0]["refused"]) == [HALF_BYTE]
    assert found["no_kernel"][0]["sizes"] == "M < 2" and found["no_kernel"][0]["why"] == HALF_BYTE
    assert floor.breaches(found, _derived(generator, default_only, **rules)) == []


@needs_generator
def test_a_read_request_equal_to_an_earlier_one_keeps_its_own_width():
    """A pass keeps how it asked each request, whoever asked the same parameters first. A
    pinned read of one element makes the default request of a kernel and the request for
    one element of it the same, and the read pass still records its width."""
    seed = dict(PROBE, grvw=2)
    rules = dict(depth=1, tile1=16, reads={A: (8, (1,)), B: (8, ())})
    generator = Generator(**rules)
    found = _derive(_search(generator, pins={A: 1}), [PROBE], seeds=[seed])
    (own,) = found["evidence"]["families"]
    # Every default request carries the pinned read, and is refused, so the family starts
    # from its narrow-read seed, which reads two.
    assert own["reference"] == seed and own["tried"] == {
        "kernels": 1,
        "derived": 0,
        "refused": {HALF_BYTE: 1},
    }
    (step,) = own["tiles"]["steps"]
    assert step["products"] == [1, 1] and step["with"] == {A: 2}
    # One element of A is asked of the seed, of the kernel it is placed on and of the smallest
    # tile, alone and beside each of the eight widths of B. The seed reads two of B itself,
    # so one of those is its request for A alone, which leaves 26 requests. The kernel the
    # seed is placed on was asked the same parameters before, as the family's probe kernel
    # with its pin.
    assert found["evidence"][A]["narrower"] == [
        {"asked": 1, "requests": 9 * 3 - 1, "refused": {HALF_BYTE: 9 * 3 - 1}}
    ]
    assert dict(PROBE, **{A: 1}) in generator.asked
    assert found["kernels"][0][A] == 2 and found["no_kernel"][0]["why"] == HALF_BYTE


@needs_generator
def test_a_size_left_out_is_explained_by_the_family_that_reads_the_least():
    """The refusals quoted for a read are those of the families whose least read is the
    least of all. A family that reads more refused more widths, in other words."""
    other = dict(PROBE, du=64, mi=[32, 32, 64, 1])

    def by_family(request, tile):
        if request.get("mi") and request.get(B) in (1, 2, 3):
            return "the wide instruction reads four elements of B"
        if not request.get("mi") and request.get(B) == 1:
            return "the narrow instruction reads two elements of B"

    rules = dict(tile1=16, reads={A: (8, ()), B: (16, ())})
    found = _derive(_search(Generator(by_family, **rules)), [PROBE, other])
    own, wide = found["evidence"]["families"]
    assert own["reads"] == {A: 1, B: 2} and wide["reads"] == {A: 1, B: 4}
    # The least of the library is the first family's here, and the last one's below.
    assert floor.least(found)[B] == 2
    narrow, least = "the narrow instruction reads two elements of B", {"asked": 2, "requests": 2}
    assert found["evidence"][B]["narrower"] == [
        {"asked": 1, "requests": 18, "refused": {narrow: 18}},
        dict(least, derived_with={B: 2}),
    ]
    assert found["evidence"][B]["requests"] == 18 + 2 + 3 * 18 + 2
    assert [item["why"] for item in found["no_kernel"] if item["sizes"] == "N < 2"] == [narrow]
    # What the other family was told is in its own record.
    told = wide["narrower"][B]
    assert [step["asked"] for step in told] == [1, 2, 3, 4] and "derived_with" in told[3]
    assert [step.get("refused") for step in told[:3]] == [
        {"the wide instruction reads four elements of B": 18}
    ] * 3

    # The other way round, the family that reads the least is the second one. N < 2 is
    # explained by what that family was refused, not by the refusals of the search's own.
    def by_other(request, tile):
        if not request.get("mi") and request.get(B) in (1, 2, 3):
            return "the narrow instruction reads four elements of B"
        if request.get("mi") and request.get(B) == 1:
            return "the wide instruction reads two elements of B"

    found = _derive(_search(Generator(by_other, **rules)), [PROBE, other])
    own, wide = found["evidence"]["families"]
    assert own["reads"] == {A: 1, B: 4} and wide["reads"] == {A: 1, B: 2}
    assert found["kernels"][0][B] == 2 and floor.least(found)[B] == 2
    second = "the wide instruction reads two elements of B"
    assert found["evidence"][B]["narrower"] == [
        {"asked": 1, "requests": 18, "refused": {second: 18}},
        dict(least, derived_with={B: 2}),
    ]
    assert found["evidence"][B]["requests"] == 3 * 18 + 2 + 18 + 2
    assert [item for item in found["no_kernel"] if item["sizes"].startswith("N <")] == [
        {
            "sizes": "N < 2",
            "rule": "LeadingFree1SizesGreaterOrEqual 2",
            "why": second,
            "api": "accepted",
        }
    ]
    told = own["narrower"][B]
    assert [step["asked"] for step in told] == [1, 2, 3, 4] and "derived_with" in told[3]
    assert [step.get("refused") for step in told[:3]] == [
        {"the narrow instruction reads four elements of B": 18}
    ] * 3

    # Neither family reads the least of both operands. The search's own reads one element
    # of A and four of B, the other four of A and two of B. Each size is explained by the
    # family that reads the least of its operand, whatever the two read of the other one.
    def crossed(request, tile):
        if not request.get("mi") and request.get(B) in (1, 2, 3):
            return "the narrow instruction reads four elements of B"
        if request.get("mi") and request.get(B) == 1:
            return "the wide instruction reads two elements of B"
        if request.get("mi") and request.get(A) in (1, 2, 3):
            return "the wide instruction reads four elements of A"

    found = _derive(_search(Generator(crossed, **rules)), [PROBE, other])
    own, wide = found["evidence"]["families"]
    assert own["reads"] == {A: 1, B: 4} and wide["reads"] == {A: 4, B: 2}
    assert [found["kernels"][0][name] for name in (A, B)] == [1, 2]
    assert [floor.least(found)[name] for name in (A, B)] == [1, 2]
    assert found["evidence"][B]["narrower"] == [
        {"asked": 1, "requests": 18, "refused": {second: 18}},
        dict(least, derived_with={B: 2}),
    ]
    assert found["evidence"][A]["narrower"] == [{"asked": 1, "requests": 2, "derived_with": {A: 1}}]
    # M = 1 has a kernel, so the read of B is all that leaves a size out.
    assert [item for item in found["no_kernel"] if "floor kernel" not in item["sizes"]] == [
        {
            "sizes": "N < 2",
            "rule": "LeadingFree1SizesGreaterOrEqual 2",
            "why": second,
            "api": "accepted",
        }
    ]


@needs_generator
def test_the_depth_lattice_takes_the_groups_and_the_prefetches_there_are():
    """The lattice of a shallower loop has the smallest groups the gene space admits, which
    for a vector kernel are the least thread grids of the registry and never one thread a
    side, and the prefetch of every seed given, beside the reference's own."""
    from kintsugi.advisor.zeroshot import genes

    def whole(space, tile, groups, prefetches):
        """The seed lattice as the gene space admits it, each kernel by its two tile sides,
        its two group sides and its prefetch. It has every pair of sides of the seed octave,
        on every group, at every prefetch, in the order a search starts (small tiles first)."""
        low, high = genes.SEED_OCTAVES[space.mode][tile]
        sides = [side for side in range(low, high + 1) if side & (side - 1) == 0]
        return [
            (tile0, tile1, *group, prefetch)
            for prefetch in prefetches
            for group in groups
            for tile0 in sides
            for tile1 in sides
            if space.admits(space.genes[f"{tile}0"], tile0)
            and space.admits(space.genes[f"{tile}1"], tile1)
            and space.admits(space.genes["wg"], group)
        ]

    def asked(lattice, tile):
        return [(g[f"{tile}0"], g[f"{tile}1"], g["wg0"], g["wg1"], g["pgr"]) for g in lattice]

    oracle_ = SimpleNamespace(facts={"wave32": False})
    vector = SimpleNamespace(mode="mac", arch=None, instruction=None, oracle=oracle_)
    reference = dict(synth.seed_genomes("mac")[0], pgr=2)
    probe = floor._Probe(vector, None, [dict(reference, pgr=1), dict(reference, pgr=0)])
    grids = sorted(probe.space.grids)
    least = [g for g in grids if not any(o != g and o[0] <= g[0] and o[1] <= g[1] for o in grids)]
    assert (1, 1) not in grids and least and probe.groups() == least
    lattice = probe.lattice(reference)
    own = (reference["wg0"], reference["wg1"])
    assert {(g["wg0"], g["wg1"]) for g in lattice} == {*least, own}
    assert {g["pgr"] for g in lattice} == {0, 1, 2}
    # Every group is asked at every prefetch, none at the first prefetch only.
    assert {(g["wg0"], g["wg1"], g["pgr"]) for g in lattice} == {
        (*group, prefetch) for group in (*least, own) for prefetch in (0, 1, 2)
    }
    low, high = genes.SEED_OCTAVES["mac"]["tt"]
    sides = {side for side in range(low, high + 1) if side & (side - 1) == 0}
    assert {g["tt0"] for g in lattice} <= sides and all(probe.admits(g) for g in lattice)
    # The whole lattice, kernel by kernel. Every tile the space admits keeps every prefetch.
    groups = [*least, *([own] if own not in least else [])]
    want = whole(probe.space, "tt", groups, (0, 1, 2))
    assert asked(lattice, "tt") == want
    assert len({side for side, _, _, _, prefetch in want if prefetch == 2}) > 1
    # A matrix-instruction kernel has a group of one wave a side.
    matrix = SimpleNamespace(mode="mi", arch=None, instruction=[16, 16, 128, 1], oracle=oracle_)
    probe = floor._Probe(matrix, None, [PROBE])
    assert probe.groups() == [(1, 1)]
    assert {g["pgr"] for g in probe.lattice(dict(PROBE, pgr=1))} == {1, 2}
    # The reference's own group of two waves a side beside it, each at both prefetches.
    assert {(g["wg0"], g["wg1"], g["pgr"]) for g in probe.lattice(dict(PROBE, pgr=1))} == {
        (1, 1, 2),
        (2, 2, 2),
        (1, 1, 1),
        (2, 2, 1),
    }
    want = whole(probe.space, "wt", [(1, 1), (2, 2)], (2, 1))
    assert asked(probe.lattice(dict(PROBE, pgr=1)), "wt") == want
    assert len({side for side, _, _, _, prefetch in want if prefetch == 1}) > 1


@needs_generator
def test_the_whole_floor_is_asked_of_the_type_the_library_is_published_with():
    """A library published as another problem type than its search (patterns attached after
    selection) is served by kernels of that type. Every request of the floor, the seeds
    among them, goes to its oracle, and none to the search's."""
    published = Generator()
    published.problem_name = "Cijk_fake_Bias"
    # The search's own type would derive flat loads, flat stores and a 16-wide tile of B.
    searched = Generator(loads=None, stores=None, tile1=16)
    narrow = dict(PROBE, grvw=1)
    found = _derive(_search(searched), [PROBE], published, seeds=[PROBE, narrow])
    assert not searched.asked and len(published.asked) == found["evidence"]["requests"]
    assert _strict(found["kernels"]) == _strict([KERNEL])
    # The published type derives no kernel without either buffer, so both flags are the boolean.
    (kernel,) = found["kernels"]
    assert kernel["BufferLoad"] is True and kernel["BufferStore"] is True
    assert found["evidence"]["asked_of"] == "Cijk_fake_Bias"
    assert found["evidence"]["asked_type"] == {"Named": "Cijk_fake_Bias"}
    assert found["evidence"]["BufferLoad"]["asked_of"] == "Cijk_fake_Bias"
    assert found["evidence"]["seeds"]["asked"] == 2
    asked = [request for request in published.asked if request.get("grvw")]
    # The narrow seed is asked as the search asks it, with one element of each operand.
    assert [(request[A], request[B]) for request in asked] == [(1, 1)]
    # Every kernel that type derived is bounded, whoever asked for it.
    assert floor.breaches(found, _derived(published)) == []
    own = _derive(_search(Generator(loads=None, stores=None, tile1=16)), [PROBE])
    assert _extents(own) == [[128, 16, 16]] and own["kernels"][0]["BufferLoad"] is False
    assert own["evidence"]["asked_of"] == "Cijk_fake"
    assert own["evidence"]["asked_type"] == {"Named": "Cijk_fake"}


@needs_generator
def test_without_the_seeds_of_a_search_nothing_is_claimed_of_reads_tiles_and_depth(monkeypatch):
    """A floor asked before the seeds of the search are known would rest on a few reference
    kernels, which the first seed may undercut. It claims the least any kernel can assert,
    and asks the buffers only."""
    generator = Generator()
    found = floor.derive(_search(generator), _families([PROBE]))
    least = dict.fromkeys((A, B, *floor.EXTENT), 1)
    assert _strict(found["kernels"]) == _strict([dict(KERNEL, **least)])
    assert found["evidence"]["unclaimed"] == floor.UNCLAIMED
    # Every floor says which type it was asked of, this one too.
    assert found["evidence"]["asked_of"] == "Cijk_fake"
    assert found["evidence"]["asked_type"] == {"Named": "Cijk_fake"}
    # The reference, then each buffer off beside what the generator ties to it.
    assert len(generator.asked) == found["evidence"]["requests"] == 1 + 3 + 3
    assert found["evidence"]["BufferLoad"]["refused"] == {NO_FLAT_LOADS: 3}
    assert [item["rule"] for item in found["no_kernel"]] == [
        "BufferLoadOffsetLimitCheck or BufferStoreOffsetLimitCheck"
    ]
    assert found["no_kernel"][0]["sizes"].endswith("DepthU 1 with macro tile 1 x 1")
    # What the floor of the same generator leaves out with its seeds known stays inside.
    known = _derive(_search(Generator()), [PROBE])
    assert _strict(known["kernels"]) == _strict([KERNEL]) and "unclaimed" not in known["evidence"]
    for size in ((5, 1, 9, 153), (92242306, 6, 50, 1), (35264320, 96, 9, 1)):
        shape = dict(zip(shapes.AXES, size))
        assert shapes.no_kernel_reason(shape, known) and not shapes.no_kernel_reason(shape, found)
    assert _family_reads(found) == {} and floor.breaches(found, _derived(generator)) == []
    assert json.loads(json.dumps(found)) == found
    # A synthesis passes its seeds once they are placed, and says so when they are not.
    asked = []
    monkeypatch.setattr(floor, "derive", lambda *args, **more: asked.append((args, more)))
    search = _bare()
    search.notes = []
    search.floor_families = lambda: _families([PROBE])
    search.published_oracle = lambda: "the published oracle"
    search.derived_kernels = lambda oracle=None: [("derived before by", oracle)]
    assert search.kernel_floor() is None
    search._floor, search.seeds = False, [PROBE, dict(PROBE, du=512)]
    search.kernel_floor()
    assert [args for args, _ in asked] == [
        (search, _families([PROBE]), "the published oracle", None),
        (search, _families([PROBE]), "the published oracle", search.seeds),
    ]
    # It also passes where the floor's notes go, who assembles a kernel, and which refusal of
    # a shape's first kernel is final. The assembler asked is the published type's; a refusal
    # is final by who gave it, the generator's tables or the assembler's instruction set.
    for _, more in asked:
        assert set(more) == {"assembles", "final", "notes", "known"}
        assert more["notes"] is search.notes
        # What the published oracle and the search's derived before the floor was asked is
        # part of it, each kernel with the assembler of the oracle it came from.
        assert [kernel[:2] for kernel in more["known"]] == [
            ("derived before by", "the published oracle"),
            ("derived before by", search.oracle),
        ]
        search._assembles = lambda certificate, oracle=None: (certificate, oracle)
        assert [kernel[2]("a kernel") for kernel in more["known"]] == [
            ("a kernel", "the published oracle"),
            ("a kernel", search.oracle),
        ]
        search._assembles = lambda certificate, oracle=None: (certificate, oracle)
        assert more["assembles"]("a kernel") == ("a kernel", "the published oracle")
        tables = "Invalid MFMA configuration: no such instruction for the types"
        isa = "invalid instruction: v_mfma_f32_32x32x8_f16"
        final = more["final"]
        assert final is synth.final_refusal
        assert final(tables, False) is True and final(isa, True) is True
        assert final(isa, False) is False and final(tables, True) is False
        pressure = "codegen: Number of defined SGPRS (117) overflowed max SGPRS (106)."
        assert final(pressure, False) is False and final("error: unknown operand", True) is False


@needs_generator
def test_no_legal_reference_kernel_is_no_floor(monkeypatch):
    """A library whose every kernel the generator refuses has nothing to bound. No floor is
    invented, and its domain stays as it was."""
    refuses = Generator(depth=1 << 20)
    assert _derive(_search(refuses), [PROBE, dict(PROBE, du=512)]) is None
    assert len(refuses.asked) == 2
    # A family whose smaller tiles could not all be asked claims nothing of its tile.
    monkeypatch.setattr(floor, "TILE_REQUESTS", 4)
    found = _derive(_search(Generator()), [PROBE])
    assert _extents(found) == [[128, 1, 1]]
    tiles = found["evidence"]["families"][0]["tiles"]
    assert tiles["steps"] is None and tiles["cut_short_at"] == [1, 1]
    assert shapes.no_kernel_reason({"m": 35264320, "n": 96, "k": 9, "batch": 1}, found) is None


def test_a_kernel_no_floor_kernel_bounds_is_a_breach():
    assert _strict([KERNEL]) != _strict([dict(KERNEL, BufferLoad=1)]) and KERNEL["BufferLoad"] == 1
    found = _floor()
    assert floor.breaches(found, [KERNEL, dict(KERNEL, DepthU=256, MacroTile1=64)]) == []
    shallow = [dict(KERNEL, DepthU=64), dict(KERNEL, DepthU=32)]
    assert floor.breaches(found, shallow) == [
        "a derived kernel has DepthU 32 with macro tile 16 x 32: no floor kernel asserts as little"
    ]
    below = dict(KERNEL, BufferLoad=False, MacroTile1=16)
    below[B] = 1
    assert floor.breaches(found, [below]) == [
        "a derived kernel has BufferLoad False, below the floor's True",
        f"a derived kernel has {B} 1, below the floor's 2",
        "a derived kernel has DepthU 128 with macro tile 16 x 16: no floor kernel asserts as "
        "little",
    ]
    # A larger element multiple undoes the pointer shift the floor counts for B.
    lattice = dict(KERNEL, AssertFree1ElementMultiple=32)
    assert floor.breaches(found, [lattice]) == [
        "a derived kernel has AssertFree1ElementMultiple 32, above the floor's 1"
    ]
    assert floor.breaches(found, [dict(KERNEL, AssertFree0ElementMultiple=32)]) == []
    # A kernel that reads more at once shifts the pointer further, whatever its multiple.
    assert floor.breaches(found, [dict(lattice, **{B: 64})]) == []
    assert floor.breaches(found, [dict(KERNEL, AssertFree1ElementMultiple=2, **{B: 4})]) == []
    assert floor.breaches(found, [dict(KERNEL, AssertFree1ElementMultiple=2)]) == [
        "a derived kernel has AssertFree1ElementMultiple 2, above the floor's 1"
    ]
    # Without buffer loads no pointer is shifted, and a larger multiple is none either.
    flat = _floor({"BufferLoad": False})
    assert floor.breaches(flat, [dict(lattice, BufferLoad=False)]) == []
    assert floor.breaches(flat, [lattice]) == []
    # With several floor kernels a derived kernel must assert as much as one of them, field
    # by field. The least of each field taken from different floor kernels bounds nothing.
    two = _floor({"MacroTile0": 16, "MacroTile1": 32}, {"MacroTile0": 32, "MacroTile1": 16})
    fine = [dict(KERNEL, MacroTile0=16, MacroTile1=64), dict(KERNEL, MacroTile0=48, MacroTile1=16)]
    assert floor.breaches(two, fine) == []
    assert floor.breaches(two, [*fine, dict(KERNEL, DepthU=256, MacroTile0=16, MacroTile1=16)]) == [
        "a derived kernel has DepthU 256 with macro tile 16 x 16: no floor kernel asserts as "
        "little"
    ]


# --- the synthesis ----------------------------------------------------------------------------


def _bare(found=False, mode="mi"):
    search = object.__new__(synth.Synthesis)
    search.types, search.mode, search._floor = _types(), mode, found
    search.oracle = SimpleNamespace(cache={})  # an oracle that has derived nothing yet
    search.seed, search.kernels = 11, []
    search.domain = shapes.domain("test", search.types, profile=DEVICE)
    search._annotate = lambda found: found
    return search


def test_the_sizes_of_a_synthesis_are_drawn_from_the_floored_domain():
    plain, search = _bare(None), _bare(_floor())
    plain.make_sizes()
    search.make_sizes()
    assert shapes.FLOOR not in plain.domain and search.domain[shapes.FLOOR] == _floor()
    for name in ("train", "unseen", "routing", "final_test"):
        sizes = getattr(search, name)
        assert sizes and all(shapes.outside_reason(s, search.domain) is None for s in sizes)
        assert min(s["n"] for s in sizes) >= 2
        assert any(s["n"] == 1 for s in getattr(plain, name))
    assert search.excluded_strata["tiny_n = 1"].startswith("no kernel: LeadingFree1")
    assert "tiny_n = 1" not in plain.excluded_strata
    # Before the mode is chosen nothing is asked, and nothing is left out.
    early = _bare(mode=None)
    assert early.kernel_floor() is None and not early.derives_without("BufferLoad")
    early.make_sizes()
    assert early.domain == plain.domain and early.train == plain.train


@needs_generator
def test_the_other_kernels_of_a_shape_are_those_the_coverage_probe_tries():
    """One list of kernels decides whether an instruction shape has any. It is the one the
    coverage probe asks before it calls a shape refused, the mode probe's own first."""

    class Recorder:
        asked = []

        def derive_many(self, requests):
            self.asked += requests
            return [oracle.Certificate(request, False, ["refused"]) for request in requests]

    for shape in ([32, 32, 64, 1], [16, 16, 4, 1]):
        recorder = Recorder()
        recorder.asked = []
        coverage._search(recorder, [shape], fma=False, classify=False)
        kernels = synth.alternatives(shape)
        assert recorder.asked == [synth.mi_params(genome, shape) for genome in kernels]
        assert kernels[0] == synth.mi_probe_genome(shape) and len(kernels) == 6


@needs_generator
def test_the_kernel_families_of_a_synthesis(monkeypatch):
    """Every instruction shape TensileLite derives and the assembler takes is a family of
    the floor, ranked or not. A shape is none when the generator's tables refuse it, when the
    assembler has no such instruction, or when every kernel of it the coverage probe tries
    is refused. A vector library whose type has such a shape claims no floor."""
    unranked = "legal; Origami's profile has no such instruction"
    tables = "Invalid MFMA configuration: no such instruction for the types"
    isa = "invalid instruction: v_mfma_f32_32x32x8_f16"
    tiles = "needs a dimension of at least 3 MFMA tiles per wave, got MIWaveTile=[2, 2]"
    pinned = "UseSubtileImpl=1 requires MatrixInst 16x16"
    # A refusal of the generator as ``_usable`` words it for the search (its reasons, cut).
    said = lambda reason: str([reason])  # noqa: E731
    verdicts = {
        (16, 16, 128, 1): {"status": "refused", "reason": said(tables)},
        (16, 16, 16, 1): {"status": "refused", "reason": said(tables)},
        (32, 32, 8, 1): {"status": "not assembled", "reason": isa},
        (32, 32, 64, 1): {"status": "legal"},
        (16, 16, 64, 1): {"status": "unranked", "reason": unranked},
        (32, 16, 128, 1): {"status": "refused", "reason": said(pinned)},
        (16, 16, 4, 1): {"status": "not assembled", "reason": "error: unknown operand"},
        (16, 16, 32, 1): {"status": "scorer refused", "reason": "no latency"},
        (16, 16, 8, 1): {"status": "refused", "reason": said(tiles)},
    }
    table = [list(shape) for shape in verdicts if shape not in ((16, 16, 16, 1), (32, 32, 8, 1))]
    monkeypatch.setattr(coverage, "fields", lambda label: {})
    monkeypatch.setattr(coverage, "mi_shapes", lambda fields: table)
    # What the generator and the assembler of the published type make of the probe kernel of
    # each shape; the search's verdicts above say the same, and more of what its scorer ranks.
    asked, truth = [], dict(verdicts)

    def bare(mode="mi"):
        search = _bare(mode=mode)
        search.label, search.mx, search.notes, search.instruction = "any", None, [], None
        search.arch, search.logic_type = None, dict(NT)
        search.resolved_type = lambda oracle: {}

        def probe(request):
            """Whether ``request`` is the probe kernel of its shape, whatever else it sets."""
            standard = synth.mi_probe_genome(request["mi"])
            return {key: request.get(key) for key in standard} == standard

        def derive_many(requests):
            """The probe kernel of a shape is refused where ``truth`` says so. Of the other
            kernels, the 16 x 16 x 8 shape derives on a wave tile of four; nothing else asked
            does. The search's own kernels derive (a vector seed, its instruction's probe)."""
            asked.extend(requests)
            found = []
            for request in requests:
                shape = request.get("mi")
                if not shape or (shape == search.instruction and probe(request)):
                    legal, why = True, None
                elif probe(request):
                    verdict = truth[tuple(shape)]
                    legal, why = verdict["status"] != "refused", verdict.get("reason", "")[2:-2]
                else:
                    legal, why = shape == [16, 16, 8, 1] and request["wt0"] == 4, pinned
                found.append(
                    oracle.Certificate(
                        request,
                        legal,
                        [] if legal else [why],
                        dict(KERNEL) if legal else None,
                        None,
                        json.dumps(request, sort_keys=True),
                    )
                )
            return found

        def assembles(certificate, oracle=None):
            """The assembler takes every kernel but the probe ``truth`` calls not assembled."""
            request = certificate.genome
            verdict = truth[tuple(request["mi"])] if request.get("mi") else {}
            if verdict.get("status") == "not assembled" and probe(request):
                return verdict["reason"]
            return None

        # The verdicts the search has are what its mode probe made of each shape. None is
        # asked for again, of any oracle.
        search.mode_verdicts = {str(list(shape)): verdict for shape, verdict in verdicts.items()}
        search._usable = None
        search.oracle = SimpleNamespace(
            derive_many=derive_many, facts={"wave32": False}, problem_name="Cijk_fake", cache={}
        )
        search.params = lambda genomes, shape, search=False: [
            dict(genome, mi=list(shape)) if shape else dict(genome) for genome in genomes
        ]
        search._assembles = assembles
        return search

    def tried(shape, kernels=6):
        """The first ``kernels`` requests of a shape, in the order they are tried."""
        return [dict(genome, mi=list(shape)) for genome in synth.alternatives(shape)[:kernels]]

    def buffers(kernels):
        """The six requests for a kernel without a buffer, on each of ``kernels``. They are
        flat loads at each prefetch, then flat stores as it is, unsplit and persistent."""
        loads = [dict(k, pgr=prefetch, BufferLoad=False) for prefetch in (0, 1, 2) for k in kernels]
        stores = [dict(k, BufferStore=False) for k in kernels]
        stores += [dict(k, BufferStore=False, GlobalSplitU=1) for k in kernels]
        return loads + stores + [dict(k, sk=3, BufferStore=False) for k in kernels]

    def derives(shape):
        """The kernels of a shape that derive here, of those it is tried on."""
        if truth[tuple(shape)]["status"] == "refused" and list(shape) != [16, 16, 128, 1]:
            return tried(shape)[4:] if list(shape) == [16, 16, 8, 1] else []
        return tried(shape)[:1]

    def resolved(search):
        """``(references, unsearched, discarded)`` as the floor of ``search`` records them."""
        found = search.kernel_floor()
        families = found["evidence"]["families"]
        unsearched = {
            tuple(family["instruction"]): family["unsearched"]
            for family in families
            if "unsearched" in family
        }
        references = [family["reference"] for family in families]
        return references, unsearched, found["evidence"].get("discarded", {})

    search = bare()
    search.instruction = [16, 16, 128, 1]
    search.unranked = [[16, 16, 32, 1]]  # tried before the shape the search uses
    references, unsearched, discarded = resolved(search)
    assert references[0] == synth.mi_probe_genome([16, 16, 128, 1])
    assert [genome.get("mi") for genome in references] == [
        None,
        [16, 16, 32, 1],
        [32, 32, 64, 1],
        [16, 16, 64, 1],
        [16, 16, 8, 1],
    ]
    # The shape whose probe kernel was refused starts from the kernel of it that derived.
    assert references[-1] == dict(synth.alternatives([16, 16, 8, 1])[4], mi=[16, 16, 8, 1])
    assert references[-1]["wt0"] == 4 and references[1] == dict(
        synth.mi_probe_genome([16, 16, 32, 1]), mi=[16, 16, 32, 1]
    )
    assert unsearched == {
        (16, 16, 32, 1): "no latency",
        (16, 16, 64, 1): unranked,
        (16, 16, 8, 1): f"the probe kernel of the shape is refused ({said(tiles)}); another "
        "kernel of it derives",
    }
    # What is no family, in the generator's and the assembler's words. A refusal of the
    # tables or of the instruction itself is final, any other one after every kernel asked.
    assert discarded == {
        "[16, 16, 16, 1]": {tables: 1},
        "[32, 32, 8, 1]": {isa: 1},
        "[16, 16, 4, 1]": {"error: unknown operand": 1, pinned: 5},
        "[32, 16, 128, 1]": {pinned: 6},
    }
    # Every kernel of every shape is asked of the published type, the search's own first.
    # That is one where the first refusal is final, six else. Then each buffer off on the
    # references.
    order = [
        ((16, 16, 128, 1), 6),
        ((16, 16, 32, 1), 6),
        ((16, 16, 16, 1), 1),
        ((32, 32, 8, 1), 1),
        ((16, 16, 4, 1), 6),
        ((32, 32, 64, 1), 6),
        ((16, 16, 64, 1), 6),
        ((32, 16, 128, 1), 6),
        ((16, 16, 8, 1), 6),
    ]
    discovery = [request for shape, kernels in order for request in tried(shape, kernels)]
    assert len(discovery) == 44
    # Then all six buffer requests on every kernel of each family that derived. That is one
    # of each but the last, which has the two on a wave tile of four.
    families = [(16, 16, 128, 1), (16, 16, 32, 1), (32, 32, 64, 1), (16, 16, 64, 1), (16, 16, 8, 1)]
    assert [len(derives(shape)) for shape in families] == [1, 1, 1, 1, 2]
    assert asked == discovery + [r for shape in families for r in buffers(derives(shape))]
    assert len(asked) == 44 + 6 * 6 and {tuple(request["mi"]) for request in asked} == set(verdicts)
    families = search.kernel_floor()["evidence"]["families"]
    assert families[0]["tried"] == {"kernels": 6, "derived": 1, "refused": {pinned: 5}}
    assert families[-1]["tried"] == {
        "kernels": 6,
        "derived": 2,
        "refused": {pinned: 3, tiles: 1},
    }
    # The verdicts of an open gene space are read, not asked for again. The space does not
    # rank the second shape, takes the third, and its scorer refuses a shape that the
    # verdicts above call refused. What it has no verdict of keeps the verdict above.
    census = {
        "[32, 32, 64, 1]": {"status": "unranked", "reason": unranked},
        "[16, 16, 64, 1]": {"status": "legal"},
        "[32, 16, 128, 1]": {"status": "scorer refused", "reason": "no latency for the shape"},
    }
    search.space, search.unranked = SimpleNamespace(census={"mi": census}), []
    # The generator is the one that space probed, so it derives the probe kernel of that shape.
    truth.update({tuple(json.loads(shape)): verdict for shape, verdict in census.items()})
    del asked[:]
    search._floor = False
    references, unsearched, discarded = resolved(search)
    assert [genome.get("mi") for genome in references] == [
        None,
        [16, 16, 32, 1],
        [32, 32, 64, 1],
        [16, 16, 64, 1],
        [32, 16, 128, 1],
        [16, 16, 8, 1],
    ]
    assert references[4] == dict(synth.mi_probe_genome([32, 16, 128, 1]), mi=[32, 16, 128, 1])
    assert unsearched == {
        (16, 16, 32, 1): "no latency",
        (32, 32, 64, 1): unranked,
        (32, 16, 128, 1): "no latency for the shape",
        (16, 16, 8, 1): f"the probe kernel of the shape is refused ({said(tiles)}); another "
        "kernel of it derives",
    }
    assert discarded == {
        "[16, 16, 16, 1]": {tables: 1},
        "[32, 32, 8, 1]": {isa: 1},
        "[16, 16, 4, 1]": {"error: unknown operand": 1, pinned: 5},
    }
    # No verdict is asked for again, of the space or of the mode probe. The published type
    # is asked of every kernel all the same, in the order the shapes are named here. What a
    # search found says nothing of another type.
    order = [
        ((16, 16, 128, 1), 6),
        ((16, 16, 16, 1), 1),
        ((16, 16, 32, 1), 6),
        ((32, 32, 8, 1), 1),
        ((16, 16, 4, 1), 6),
        ((32, 32, 64, 1), 6),
        ((16, 16, 64, 1), 6),
        ((32, 16, 128, 1), 6),
        ((16, 16, 8, 1), 6),
    ]
    discovery = [request for shape, kernels in order for request in tried(shape, kernels)]
    families = [(16, 16, 128, 1), (16, 16, 32, 1), (32, 32, 64, 1), (16, 16, 64, 1)]
    families += [(32, 16, 128, 1), (16, 16, 8, 1)]
    assert asked == discovery + [r for shape in families for r in buffers(derives(shape))]
    assert len(asked) == 44 + 6 * 7 and {tuple(request["mi"]) for request in asked} == set(verdicts)
    # A refusal the space has of a shape is the search's. The published type is asked, and
    # where it derives the probe kernel the family rests on that kernel.
    census["[16, 16, 64, 1]"] = {"status": "refused", "reason": said(pinned)}
    search._floor = False
    references, unsearched, discarded = resolved(search)
    assert references[3] == dict(synth.mi_probe_genome([16, 16, 64, 1]), mi=[16, 16, 64, 1])
    assert (
        unsearched[(16, 16, 64, 1)] == f"the probe kernel of the shape is refused ({said(pinned)})"
    )
    assert len(references) == 6 and len(discarded) == 3

    # A vector library has the family of its seeds, when no matrix-instruction shape derives.
    truth.update(dict.fromkeys(verdicts, {"status": "refused", "reason": said(tables)}))
    vector = bare("mac")
    del asked[:]
    references, unsearched, discarded = resolved(vector)
    seeds = synth.seed_genomes("mac")[:24]
    family = vector.kernel_floor()["evidence"]["families"]
    # Every seed of the family is asked and derives; it starts from the first. Each shape of
    # the tables is asked once, and each buffer off on every seed.
    shapes_ = [[16, 16, 16, 1], [16, 16, 32, 1], [32, 32, 8, 1], [16, 16, 4, 1]]
    shapes_ += [shape for shape in table if shape not in shapes_]
    probes = [request for shape in shapes_ for request in tried(shape, 1)]
    assert len(shapes_) == 9 and asked == seeds + probes + buffers(seeds)
    assert references == seeds[:1] and unsearched == {}
    assert [f["instruction"] for f in family] == [None] and family[0]["tried"] == {
        "kernels": 24,
        "derived": 24,
    }
    assert discarded == {str(list(shape)): {tables: 1} for shape in verdicts}
    assert vector.notes == []
    # A matrix-instruction kernel the oracle derived before, which the assembler takes, is a
    # kernel the vector kernels do not bound, whatever the kernels named for its shape came
    # to. No floor is claimed then either.
    vector = bare("mac")
    vector.oracle.cache["earlier"] = _known([32, 32, 64, 1])[1]
    assert vector.kernel_floor() is None and vector.notes == [
        "no floor of the size domain is claimed: TensileLite derives matrix-instruction "
        "kernels the search cannot use ([32, 32, 64, 1]), and the vector kernels do not "
        "bound them"
    ]
    truth.update(verdicts)
    vector = bare("mac")
    del asked[:]
    # Records what the floor finds of each family before it declines (its reference, and why not).
    found, discover = {}, floor._family

    def discovery(probe, owner, kernels, assembles, final):
        found[owner] = discover(probe, owner, kernels, assembles, final)
        return found[owner]

    monkeypatch.setattr(floor, "_family", discovery)
    assert vector.kernel_floor() is None
    monkeypatch.setattr(floor, "_family", discover)
    # No matrix-instruction family is one the vector search could use and none is labelled.
    # Four derive, which is why no floor is claimed, and five are none.
    assert not any("unsearched" in family for family in vector.floor_families())
    none = (None, floor.UNBUILT)
    assert {owner: found[owner][0] for owner in found if found[owner][0] not in none} == {
        (): seeds[0],
        (16, 16, 32, 1): tried([16, 16, 32, 1])[0],
        (32, 32, 64, 1): tried([32, 32, 64, 1])[0],
        (16, 16, 64, 1): tried([16, 16, 64, 1])[0],
        (16, 16, 8, 1): tried([16, 16, 8, 1])[4],
    }
    assert [owner for owner in found if found[owner][0] == floor.UNBUILT] == [(32, 32, 8, 1)]
    assert {owner: found[owner][2] for owner in found if found[owner][0] in none} == {
        (16, 16, 16, 1): {tables: 1},
        (32, 32, 8, 1): {isa: 1},
        (16, 16, 4, 1): {"error: unknown operand": 1, pinned: 5},
        (16, 16, 128, 1): {tables: 1},
        (32, 16, 128, 1): {pinned: 6},
    }
    # Four shapes derive and five are none, two by the tables and one by the assembler at
    # their first kernel, two after every kernel asked.
    count = {}
    for request in asked:
        count[tuple(request.get("mi") or ())] = count.get(tuple(request.get("mi") or ()), 0) + 1
    assert count == {
        (): 24,
        (16, 16, 16, 1): 1,
        (16, 16, 32, 1): 6,
        (32, 32, 8, 1): 1,
        (16, 16, 4, 1): 6,
        (16, 16, 128, 1): 1,
        (32, 32, 64, 1): 6,
        (16, 16, 64, 1): 6,
        (32, 16, 128, 1): 6,
        (16, 16, 8, 1): 6,
    }
    assert vector.notes[0].startswith("no floor of the size domain is claimed")
    assert "[16, 16, 32, 1], [32, 32, 64, 1], [16, 16, 64, 1], [16, 16, 8, 1]" in vector.notes[0]
    vector.make_sizes()
    assert shapes.FLOOR not in vector.domain
    # A library without a floor failed nothing. It has no reason of the size domain and no
    # breach, and its row in the job says nothing of a floor.
    from kintsugi.advisor.zeroshot import driver

    assert vector.floor_breaches() == [] and vector.floor_published(SimpleNamespace()) is None
    assert not any(note.startswith("size domain:") for note in vector.notes)
    certificate = {"passes": True, "reasons": [], "floor_breaches": [], "domain": vector.domain}
    record = {"type": "any", "layout": "NN", "outcome": "built", "notes": vector.notes}
    row = driver._summary(dict(record, selection_check=certificate))
    assert row["no_kernel"] is None and "floor_failures" not in row


@needs_generator
def test_a_synthesis_names_the_kernels_each_family_is_tried_on(monkeypatch):
    """A synthesis names the families its floor asks about and decides nothing of them. Its
    own shape comes first, then every other shape of the tables. Each is tried on its probe
    kernel, on the one an MX plan assembled, then on the others the coverage probe tries. Why
    the search has no kernel of a shape is read from the verdicts it has; none is derived."""
    unranked = synth.UNRANKED
    census = {
        "[32, 32, 64, 1]": {"status": "legal"},
        "[16, 16, 64, 1]": {"status": "unranked", "reason": unranked},
        "[32, 16, 128, 1]": {"status": "refused", "reason": "['a refusal of one kernel']"},
    }
    table = [[16, 16, 128, 1], [32, 32, 64, 1], [16, 16, 64, 1], [32, 16, 128, 1]]
    monkeypatch.setattr(coverage, "fields", lambda label: {})
    monkeypatch.setattr(coverage, "mi_shapes", lambda fields: table)
    search = _bare()
    search.label, search.mx, search.instruction = "any", None, [16, 16, 128, 1]
    search.unranked = [[16, 16, 32, 1]]  # tried before the shape the search uses
    # What the mode probe made of the shapes it tried before it chose one. No verdict is
    # asked for again, of any oracle. The search's own is not touched.
    search.mode_verdicts = {
        "[16, 16, 16, 1]": {"status": "refused", "reason": "['no kernel of the types']"},
        "[16, 16, 32, 1]": {"status": "scorer refused", "reason": "no latency"},
        "[16, 16, 128, 1]": {"status": "legal"},
    }
    search._usable = search.oracle = None
    search.space = SimpleNamespace(census={"mi": census})
    families = search.floor_families()
    first = [[16, 16, 16, 1], [32, 32, 8, 1], [16, 16, 4, 1]]  # the mode probe's other shapes
    assert [family["instruction"] for family in families] == [
        [16, 16, 128, 1],
        [16, 16, 32, 1],
        *first,
        *table[1:],
    ]
    own, *others = families
    assert own == {"instruction": [16, 16, 128, 1], "kernels": synth.alternatives([16, 16, 128, 1])}
    assert own["kernels"][0] == synth.mi_probe_genome([16, 16, 128, 1])
    for family in others:
        shape = family["instruction"]
        assert family["kernels"] == [dict(g, mi=shape) for g in synth.alternatives(shape)]
        assert "foreign" not in family

    def told(families):
        return {
            tuple(family["instruction"]): (family.get("unsearched"), family.get("unsearched_probe"))
            for family in families[1:]
        }

    refused = "the probe kernel of the shape is refused ({})"
    untried = ("the search has not tried the shape", None)
    assert told(families) == {
        (16, 16, 32, 1): ("no latency", None),
        (16, 16, 16, 1): (refused.format("['no kernel of the types']"), True),
        (32, 32, 8, 1): untried,
        (16, 16, 4, 1): untried,
        (32, 32, 64, 1): (None, None),
        (16, 16, 64, 1): (unranked, None),
        (32, 16, 128, 1): (refused.format("['a refusal of one kernel']"), True),
    }
    # Before the gene space is open the mode probe's verdicts are all the search has.
    search.space = None
    assert told(search.floor_families()) == {
        (16, 16, 32, 1): ("no latency", None),
        (16, 16, 16, 1): (refused.format("['no kernel of the types']"), True),
        (32, 32, 8, 1): untried,
        (16, 16, 4, 1): untried,
        (32, 32, 64, 1): untried,
        (16, 16, 64, 1): untried,
        (32, 16, 128, 1): untried,
    }
    # An MX plan's own kernel is tried first for its shape; for another shape the standard
    # probe kernel comes first, then the plan's, then the others, seven kernels each.
    plan = dict(wt0=4, wt1=4, wg0=2, wg1=2, du=256, pgr=1, lds1=0, sk=0)
    search.mx, search.unranked = {"instruction": [16, 16, 128, 1], "probe": plan}, []
    own, other, *_ = search.floor_families()
    assert own["kernels"] == [plan, *synth.alternatives([16, 16, 128, 1])]
    assert other["instruction"] == [32, 32, 64, 1]
    rest = [dict(genome, mi=[32, 32, 64, 1]) for genome in synth.alternatives([32, 32, 64, 1])]
    assert other["kernels"] == [rest[0], dict(plan, mi=[32, 32, 64, 1]), *rest[1:]]
    assert len(own["kernels"]) == 7 and len(other["kernels"]) == 7
    assert rest[0] == dict(synth.mi_probe_genome([32, 32, 64, 1]), mi=[32, 32, 64, 1])
    # With the space open the kernels are the same. The order does not wait for it.
    search.space = SimpleNamespace(census={"mi": census})
    assert search.floor_families()[1]["kernels"] == other["kernels"]
    # A vector library has the family of its seeds, and every shape of the tables as foreign.
    # None of these is a shape its search could use, so none is labelled.
    vector = _bare(mode="mac")
    vector.label, vector.mx, vector.instruction = "any", None, None
    vector._usable = vector.oracle = None
    own, *others = vector.floor_families()
    assert own == {"instruction": None, "kernels": synth.seed_genomes("mac")[:24]}
    assert [family["instruction"] for family in others] == [
        [16, 16, 16, 1],
        [16, 16, 32, 1],
        *first[1:],
        *table,
    ]
    assert all(family["foreign"] and "unsearched" not in family for family in others)


class Published(Generator):
    """A stand-in for the oracle of a published problem type, with the assembler's verdict
    by instruction shape (``assembler`` maps a shape to why it is not assembled)."""

    problem_name = "Cijk_fake_Bias"
    assembler = {}

    def assembles(self, certificate):
        return self.assembler.get(tuple(certificate.genome.get("mi") or ()))


@needs_generator
def test_the_families_of_a_floor_are_those_the_published_type_derives(monkeypatch):
    """Which instruction shapes have a kernel is asked of the published problem type, on
    every kernel a family names. A shape whose first kernel that type refuses is a family
    when another one derives, and every kernel of it that derives counts."""
    nn = {"TransposeA": False, "TransposeB": False}
    shape = [32, 32, 64, 1]
    kernels = [dict(genome, mi=shape) for genome in synth.alternatives(shape)]
    assert [(g["wt0"], g["du"]) for g in kernels] == [
        (2, 64),
        (2, 128),
        (1, 64),
        (1, 128),
        (4, 64),
        (4, 128),
    ]

    # With the bias the 128 x 128 tile of the second shape is out of registers.
    def pressure(request, tile):
        if request.get("mi") and tile == [128, 128]:
            return "codegen: Number of defined SGPRS (117) overflowed max SGPRS (106)."

    families = [
        {"instruction": None, "kernels": [PROBE]},
        {"instruction": shape, "kernels": kernels, "unsearched": "unranked"},
    ]
    published = Published(pressure, tile1=16)
    searched = Generator(tile1=16)
    final = synth.final_refusal
    found = floor.derive(
        _search(searched, layout=nn), families, published, ONE, published.assembles, final
    )
    assert not searched.asked
    own, other = found["evidence"]["families"]
    # The family starts from the first kernel of the shape that derives, 64 x 64 at depth 64.
    assert other["instruction"] == shape and other["reference"] == kernels[2]
    assert other["unsearched"] == "unranked"
    assert other["tried"] == {
        "kernels": 6,
        "derived": 4,
        "refused": {pressure({"mi": shape}, [128, 128]): 2},
    }
    assert own["tried"] == {"kernels": 1, "derived": 1} and "discarded" not in found["evidence"]
    assert _extents(found) == [[128, 16, 16], [64, 32, 32]]
    # The size only the shallow loop of that shape loads stays in the domain.
    size = {"m": 50000000, "n": 20, "k": 100, "batch": 1}
    assert shapes.no_kernel_reason(size, found) is None
    assert floor.breaches(found, _derived(published, pressure, tile1=16)) == []
    # The search's own generator derives the 128 x 128 kernel. Asked of it, the floor is the
    # same here, and the first kernel is the reference.
    same = floor.derive(_search(Generator(tile1=16), layout=nn), families, None, ONE)
    assert same["evidence"]["families"][1]["reference"] == kernels[0]

    # A refusal of the instruction tables ends the shape at its first kernel, and so does
    # the assembler's of the instruction itself. No other kernel of the shape is asked.
    tables = Published(lambda request, tile: "Invalid MFMA configuration" * bool(request.get("mi")))
    found = floor.derive(_search(tables, layout=nn), families, None, ONE, None, final)
    assert found["evidence"]["discarded"] == {str(shape): {"Invalid MFMA configuration": 1}}
    assert len([r for r in tables.asked if r.get("mi")]) == 1
    assert [f["instruction"] for f in found["evidence"]["families"]] == [[16, 16, 128, 1]]
    unbuilt = Published(tile1=16)
    unbuilt.assembler = {tuple(shape): "invalid instruction: v_mfma_f32_32x32x64_f8f6f4"}
    found = floor.derive(_search(unbuilt, layout=nn), families, None, ONE, unbuilt.assembles, final)
    assert found["evidence"]["discarded"] == {str(shape): {unbuilt.assembler[tuple(shape)]: 1}}
    assert len([r for r in unbuilt.asked if r.get("mi")]) == 1 and _extents(found) == [
        [128, 16, 16]
    ]
    # A kernel the assembler does not take for a reason of its own is passed over for the next.
    odd = Published(tile1=16)
    odd.assembles = lambda certificate: (
        "error: unknown operand"
        if certificate.genome.get("mi") == shape and certificate.genome["wt0"] == 2
        else None
    )
    found = floor.derive(_search(odd, layout=nn), families, None, ONE, odd.assembles, final)
    other = found["evidence"]["families"][1]
    assert other["reference"] == kernels[2] and other["tried"]["derived"] == 6
    assert other["tried"]["refused"] == {"error: unknown operand": 2}
    # Who refused decides what is final. The assembler's words for a missing instruction,
    # said by the generator of one kernel, refuse that kernel. The next is asked and derives.
    # The tables' words, said by the assembler, end nothing either.
    missing = unbuilt.assembler[tuple(shape)]
    codegen = Published(
        lambda request, tile: missing * (request.get("mi") == shape and tile == [128, 128]),
        tile1=16,
    )
    found = floor.derive(_search(codegen, layout=nn), families, None, ONE, codegen.assembles, final)
    other = found["evidence"]["families"][1]
    assert other["reference"] == kernels[2] and "discarded" not in found["evidence"]
    assert other["tried"] == {"kernels": 6, "derived": 4, "refused": {missing: 2}}
    assert _extents(found) == [[128, 16, 16], [64, 32, 32]]
    worded = Published(tile1=16)
    worded.assembles = lambda certificate: (
        "Invalid MFMA configuration"
        if certificate.genome.get("mi") == shape and certificate.genome["wt0"] == 2
        else None
    )
    found = floor.derive(_search(worded, layout=nn), families, None, ONE, worded.assembles, final)
    assert found["evidence"]["families"][1]["reference"] == kernels[2]
    # A shape none of whose kernels the assembler takes is no family, and what derived of it
    # is no kernel. The assembler was asked of each. A seed that is one of those kernels asks
    # the same request, and is none either.
    never = Published(tile1=16)
    never.assembles = lambda certificate: (
        "error: unknown operand" if certificate.genome.get("mi") == shape else None
    )
    seeds = [PROBE, kernels[0]]
    found = floor.derive(_search(never, layout=nn), families, None, seeds, never.assembles, final)
    assert found["evidence"]["discarded"] == {str(shape): {"error: unknown operand": 6}}
    assert "unbuilt" not in found["evidence"] and _extents(found) == [[128, 16, 16]]
    assert found["evidence"]["seeds"]["asked"] == found["evidence"]["seeds"]["derived"] == 2
    assert never.asked.count(kernels[0]) == 1

    # When the kernels of the search's own family are refused, its first seed that derives
    # stands for it; when none derives, no floor is claimed, and a note says so.
    def narrow_only(request, tile):
        if not request.get("mi") and tile != [16, 16]:
            return "only the 16 x 16 tile derives"

    seeds = [dict(PROBE, wt0=1, wt1=1, wg0=1, wg1=1, grvw=0), dict(PROBE, grvw=0)]
    notes = []
    found = floor.derive(
        _search(Published(narrow_only, tile1=16), layout=nn), families, None, seeds, notes=notes
    )
    own = found["evidence"]["families"][0]
    assert own["reference"] == seeds[0] and not notes and "discarded" not in found["evidence"]
    assert own["tried"] == {
        "kernels": 1,
        "derived": 0,
        "refused": {"only the 16 x 16 tile derives": 1},
    }
    assert (
        floor.derive(_search(Published(narrow_only), layout=nn), families, None, ONE, notes=notes)
        is None
    )
    assert notes == [
        "no floor of the size domain is claimed: no kernel of the search's own family derives "
        "for the published problem type"
    ]
    # The seed that stands for the family is one of its own instruction, the first that
    # derives in the order of the seeds, not an earlier seed of another shape.
    mixed = [dict(PROBE, du=64, mi=shape, grvw=0), *seeds]
    found = floor.derive(
        _search(Published(narrow_only, tile1=16), layout=nn), families, None, mixed, notes=notes
    )
    assert found["evidence"]["families"][0]["reference"] == seeds[0] and len(notes) == 1
    # A narrow-read seed stands for it as well, asked as a search without a floor asks it.
    # Here no kernel of the family derives unless it reads one element of A.

    def one_element(request, tile):
        if not request.get("mi") and request.get(A) != 1:
            return "only a read of one element derives"

    narrow = [dict(PROBE, grvw=0), dict(PROBE, grvw=1), dict(PROBE, du=512, grvw=1)]
    generator = Published(one_element, tile1=16, reads={A: (8, ()), B: (8, ())})
    found = floor.derive(_search(generator, layout=nn), families, None, narrow, notes=notes)
    own = found["evidence"]["families"][0]
    assert own["reference"] == narrow[1] and len(notes) == 1
    assert own["tried"]["derived"] == 0 and found["kernels"][0][A] == 1
    assert found["evidence"]["seeds"]["narrow"] == {"asked": 2, "derived": 2}
    # A request is made once. Every read named for the seed comes to the seed's own request
    # here, which is the search's request for it, with the size gate of a narrow-read kernel.
    asked = dict(narrow[1], **{A: 1, B: 1}, AssertAnySizeLessThan=GATE)
    assert len([r for r in generator.asked if r == asked]) == 1
    # A vector library whose type has a matrix-instruction kernel claims no floor.
    foreign = [families[0], dict(families[1], foreign=True)]
    assert (
        floor.derive(_search(Published(tile1=16), layout=nn), foreign, None, ONE, notes=notes)
        is None
    )
    assert notes[1] == (
        "no floor of the size domain is claimed: TensileLite derives matrix-instruction "
        "kernels the search cannot use ([32, 32, 64, 1]), and the vector kernels do not bound them"
    )


@needs_generator
def test_a_synthesis_asks_its_floor_of_the_published_oracle(monkeypatch):
    """``kernel_floor`` with two oracles. The families a synthesis names are resolved by the
    published type's oracle and its assembler, not by the search's."""
    shape = [32, 32, 64, 1]

    def pressure(request, tile):
        if request.get("MatrixInstruction", [0])[0] == 32 and request["wt0"] * request["wg0"] == 4:
            return "codegen: Number of defined SGPRS (117) overflowed max SGPRS (106)."

    class Oracle(Published):
        """The stand-in generator behind a synthesis. It reads a matrix-instruction request
        as ``mi_params`` writes it."""

        derived = codegens = 0
        _generator = staticmethod(contextlib.nullcontext)

        def derive_many(self, requests):
            genomes = []
            for request in requests:
                mi = request["MatrixInstruction"]
                genome = dict(wt0=mi[5], wt1=mi[6], wg0=mi[7], wg1=mi[8], du=request["DepthU"])
                genome.update(pgr=request["PrefetchGlobalRead"], sk=request.get("StreamK", 0))
                genome.update(
                    {k: request[k] for k in (A, B, *floor.BUFFERS, "GlobalSplitU") if k in request}
                )
                if mi[:4] != [16, 16, 128, 1]:
                    genome["mi"] = mi[:4]
                genome["MatrixInstruction"] = mi
                genomes.append(genome)
            return super().derive_many(genomes)

    monkeypatch.setattr(coverage, "fields", lambda label: {})
    monkeypatch.setattr(coverage, "mi_shapes", lambda fields: [[16, 16, 128, 1], shape])
    search = _bare()
    search.arch, search.label, search.mx, search.notes = None, "any", None, []
    search.instruction, search.pins, search.unranked = [16, 16, 128, 1], {}, [shape]
    search.logic_type = {"TransposeA": False, "TransposeB": False}
    search.oracle = Oracle(tile1=16)  # the search's type derives every kernel of both shapes

    def not_the_searchs(certificate):
        raise AssertionError("a kernel of the published type was asked of the search's assembler")

    search.oracle.assembles = not_the_searchs
    published = Oracle(pressure, tile1=16)
    assembled = []  # the kernels the published type's assembler was asked of, in order

    def takes(certificate):
        assembled.append(certificate.genome)

    published.assembles = takes
    search.published_oracle = lambda: published
    search.resolved_type = lambda oracle: {"UseBias": oracle is published}
    # What the mode probe made of the other shape; no verdict is asked for again.
    search.mode_verdicts = {str(shape): {"status": "unranked", "reason": synth.UNRANKED}}
    search._usable = None
    search.seeds = search.placed(
        [dict(wt0=1, wt1=1, wg0=1, wg1=1, du=128, pgr=2, lds1=0, sk=0, grvw=0)]
    )
    monkeypatch.setattr(
        synth.Synthesis, "mode_shapes", lambda self: [[16, 16, 128, 1], shape], raising=True
    )
    found = search.kernel_floor()
    assert not search.oracle.asked and published.asked
    own, other = found["evidence"]["families"]
    assert other["instruction"] == shape and other["reference"]["wt0"] == 1
    assert other["reference"]["du"] == 64 and other["tried"]["derived"] == 4
    assert other["unsearched"] == synth.UNRANKED
    assert found["evidence"]["asked_of"] == "Cijk_fake_Bias"
    assert found["evidence"]["asked_type"] == {"UseBias": True}
    assert _extents(found) == [[128, 16, 16], [64, 32, 32]]
    size = {"m": 50000000, "n": 20, "k": 100, "batch": 1}
    assert shapes.no_kernel_reason(size, found) is None
    assert search.floor_published(published) is None
    assert search.floor_published(search.oracle)["differs"] == ["UseBias"]
    # The assembler asked is the published type's, of the first kernel of each family that
    # derives; the search's own is asked of none (it fails on any call here).
    asked_of = lambda genomes: [(g.get("mi"), g["wt0"], g["du"]) for g in genomes]  # noqa: E731
    assert asked_of(assembled) == [(None, 2, 128), (shape, 1, 64)]
    # A kernel that assembler does not take, for a reason that ends nothing, is passed over.
    # The next kernel of the shape that derives is asked of the same assembler.
    refusing = Oracle(pressure, tile1=16)
    del assembled[:]

    def passes_over(certificate):
        assembled.append(certificate.genome)
        first = certificate.genome.get("mi") == shape and certificate.genome["du"] == 64
        return "error: unknown operand" if first else None

    refusing.assembles = passes_over
    search.published_oracle = lambda: refusing
    search.resolved_type = lambda oracle: {"UseBias": oracle is refusing}
    search._floor = False
    found = search.kernel_floor()
    assert not search.oracle.asked and refusing.asked
    own, other = found["evidence"]["families"]
    assert other["reference"]["wt0"] == 1 and other["reference"]["du"] == 128
    registers = "codegen: Number of defined SGPRS (117) overflowed max SGPRS (106)."
    assert other["tried"] == {
        "kernels": 6,
        "derived": 4,
        "refused": {registers: 2, "error: unknown operand": 1},
    }
    assert asked_of(assembled) == [(None, 2, 128), (shape, 1, 64), (shape, 1, 128)]
    assert _extents(found) == [[128, 16, 16], [64, 32, 32]]
    assert found["evidence"]["asked_type"] == {"UseBias": True}


@needs_generator
def test_a_search_asks_the_parameters_of_its_genomes_as_before():
    """``Synthesis.add`` calls ``params(genomes, instruction)`` with those two arguments, so
    a stand-in of two arguments goes through it. The floor asks the seeds through the same
    ``requests``, which names nothing beyond them."""
    np = pytest.importorskip("numpy")
    state = object.__new__(synth.Synthesis)
    state.mode, state.instruction, state.pins, state.train = "mac", None, {}, []
    state.kernels, state.index, state.refused, state.refusals = [], {}, 0, {}
    state.lat = state.adm = state.can = state.util = np.zeros((0, 0))
    calls = []

    def params(genomes, instruction):
        calls.append(instruction)
        return [dict(genome) for genome in genomes]

    state.params = params
    state._utility = lambda new, sizes: (np.ones((len(new), 1)),) * 3
    state._launchable = lambda admitted: admitted
    state.oracle = Generator()
    assert state.add([PROBE, dict(PROBE, du=512), dict(PROBE, du=100)]) == [0, 1]
    assert calls == [None] and state.refused == 1
    assert [kernel.genome_compact["du"] for kernel in state.kernels] == [256, 512]
    genomes, requests = state.requests([PROBE])
    assert genomes == [PROBE] and requests == [PROBE] and calls == [None, None]
    assert list(inspect.signature(synth.Synthesis.requests).parameters) == ["self", "genomes"]
    assert list(inspect.signature(synth.Synthesis.narrow_reads).parameters) == ["self", "width"]


def test_narrow_read_seeds_ask_as_they_did_before_a_floor():
    search = _bare()
    a, b = synth.READ_WIDTHS
    assert search.narrow_reads(1) == {a: 1, b: 2}  # whole bytes
    # A floor of two families. The search's own reads two elements of B at least, one the
    # search cannot use reads one. The floor kernels carry the least of all families.
    other = {"instruction": [32, 32, 64, 1], "reads": {A: 1, B: 1}}
    own = {"instruction": [16, 16, 128, 1], "reads": {A: 1, B: 2}}
    mixed = _floor({B: 1}, families=[own, other])
    assert floor.least(mixed)[B] == 1
    # A floor does not change what a narrow-read genome asks, whatever its kernels read.
    for found in (_floor({A: 1, B: 4}), _floor({B: 1}), mixed, None):
        search._floor = found
        assert search.narrow_reads(1) == {a: 1, b: 2} and search.narrow_reads(8) == {a: 8, b: 8}
        assert search.narrow_reads(3) == {a: 3, b: 4}


def test_the_floor_is_asked_of_the_type_planned_for_publication(monkeypatch):
    """The published type is the search's own without post-selection patterns, or where
    shipped logic carries none of them. Else it is the search's type with the fields of the
    patterns, on the same toolchain; and the search's own again where TensileLite refuses
    that type. Two types are told apart by their resolved fields."""
    made = []

    class Planned:
        assembler, capabilities = "an assembler", "its capabilities"
        problem = SimpleNamespace(state={"DataType": "H"})

        def __init__(self, arch, ptype, toolchain=None):
            if ptype.get("Activation"):
                raise oracle.ProblemRefused("Activation needs another type")
            self.arch, self.requested_type, self.toolchain = arch, ptype, toolchain
            made.append(self)

    search = _bare()
    search.arch, search.oracle = "gfx", Planned("gfx", {"OperationType": "GEMM"})
    del made[:]
    assert search.published_oracle() is search.oracle
    fields, asked = {}, []
    monkeypatch.setattr(synth.always_on_module, "type_key", lambda state: ("key", state))

    def plan(arch, key, patterns):
        asked.append((arch, key, patterns))
        return {"fields": fields}

    monkeypatch.setattr(synth.always_on_module, "plan", plan)
    search.post_selection = ("UseBias", "Activation")
    assert search.published_oracle() is search.oracle and made == []
    assert asked == [("gfx", ("key", {"DataType": "H"}), ("UseBias", "Activation"))]
    fields["UseBias"] = {"UseBias": 1, "BiasDataTypeList": ["S"]}
    published = search.published_oracle()
    assert published is not search.oracle and made == [published]
    assert published.requested_type == {
        "OperationType": "GEMM",
        "UseBias": 1,
        "BiasDataTypeList": ["S"],
    }
    assert published.arch == "gfx" and published.toolchain == ("an assembler", "its capabilities")
    assert search.oracle.requested_type == {"OperationType": "GEMM"}
    fields["Activation"] = {"Activation": True}
    assert search.published_oracle() is search.oracle and made == [published]
    # A plan of two patterns sets the fields of both on the type, not those of the last one.
    del fields["Activation"]
    fields["UseScaleAlphaVec"] = {"UseScaleAlphaVec": 1}
    both = search.published_oracle()
    assert both is not search.oracle and made == [published, both]
    assert both.requested_type == {
        "OperationType": "GEMM",
        "UseBias": 1,
        "BiasDataTypeList": ["S"],
        "UseScaleAlphaVec": 1,
    }
    assert both.arch == "gfx" and both.toolchain == ("an assembler", "its capabilities")
    assert search.oracle.requested_type == {"OperationType": "GEMM"}
    # A third pattern TensileLite refuses leaves the search's own type, whatever came before.
    fields["Activation"] = {"Activation": True}
    assert search.published_oracle() is search.oracle and made == [published, both]
    # A field the search's own type states takes the pattern's value in the published type,
    # and keeps its own in the search's.
    del fields["Activation"], fields["UseScaleAlphaVec"]
    unbiased = _bare()
    unbiased.arch, unbiased.post_selection = "gfx", ("UseBias",)
    unbiased.oracle = Planned("gfx", {"OperationType": "GEMM", "UseBias": 0})
    biased = unbiased.published_oracle()
    assert biased is not unbiased.oracle and made[-2:] == [unbiased.oracle, biased]
    assert biased.requested_type == {
        "OperationType": "GEMM",
        "UseBias": 1,
        "BiasDataTypeList": ["S"],
    }
    assert unbiased.oracle.requested_type == {"OperationType": "GEMM", "UseBias": 0}
    # The resolved fields of the search's own type are those of its logic; another oracle's
    # are read from the logic TensileLite writes for it.
    search.logic_type = {"UseBias": 0}
    logic = lambda arch, of, kernels: [
        {"ProblemType": {"asked": (arch, of, kernels)}}
    ]  # noqa: E731
    monkeypatch.setattr(synth.oracle_module, "logic", logic)
    assert search.resolved_type(search.oracle) == {"UseBias": 0}
    assert search.resolved_type(published) == {"asked": ("gfx", published, [])}


def test_the_mode_probe_keeps_what_it_made_of_each_shape(monkeypatch):
    """Why a search has no kernel of an instruction shape is what its mode probe made of the
    shape. ``choose_mode`` keeps each verdict, and the families of a floor read them."""
    shapes_ = [[16, 16, 16, 1], [16, 16, 32, 1], [32, 32, 8, 1], [16, 16, 4, 1], [16, 16, 128, 1]]
    monkeypatch.setattr(coverage, "fields", lambda label: {})
    monkeypatch.setattr(coverage, "mi_shapes", lambda fields: [shapes_[4], [32, 32, 64, 1]])
    search = _bare(mode=None)
    search.label, search.mx, search.observed, search.arch = "any", None, {}, "gfx"
    search.params = lambda genomes, shape: [{"shape": shape}]
    # The first shape is refused, the scorer refuses the second, Origami's profile has no
    # latency of the third, and the fourth is one a search can use, so the fifth is not tried.
    refused = oracle.Certificate({}, False, ["no such instruction for the types"])
    legal = lambda shape: oracle.Certificate({}, True, [], {"shape": shape}, None, "")  # noqa: E731
    search.oracle = SimpleNamespace(
        derive=lambda request: (
            refused if request["shape"] == shapes_[0] else legal(request["shape"])
        )
    )
    answers = {
        str(shapes_[1]): {"status": "refused", "detail": "no latency"},
        str(shapes_[2]): {"status": "ok", "mi_known": False},
        str(shapes_[3]): {"status": "ok", "mi_known": True},
    }
    search.scorer = SimpleNamespace(
        probe=lambda stored, shape: answers[str(stored["shape"])],
        inputs=lambda stored, shape: {"problem": {"mi_dtype": "f16"}},
    )
    assert search.choose_mode()["matrix_instruction"] == shapes_[3]
    assert search.mode_verdicts == {
        "[16, 16, 16, 1]": {
            "status": "refused",
            "reason": "['no such instruction for the types']",
        },
        "[16, 16, 32, 1]": {"status": "scorer refused", "reason": "no latency"},
        "[32, 32, 8, 1]": {"status": "unranked", "reason": synth.UNRANKED},
        "[16, 16, 4, 1]": {"status": "legal"},
    }
    assert search.unranked == [shapes_[1], shapes_[2]]
    # The families of its floor say so, shape by shape, and ask no oracle for it.
    search.oracle = search._usable = None
    told = {
        tuple(family["instruction"]): family.get("unsearched")
        for family in search.floor_families()[1:]
    }
    assert told == {
        (16, 16, 32, 1): "no latency",
        (32, 32, 8, 1): synth.UNRANKED,
        (16, 16, 16, 1): "the probe kernel of the shape is refused "
        "(['no such instruction for the types'])",
        (16, 16, 128, 1): "the search has not tried the shape",
        (32, 32, 64, 1): "the search has not tried the shape",
    }


@needs_generator  # genes come from the generator's catalog
def test_a_vector_search_names_every_shape_of_the_tables_as_a_family(monkeypatch):
    """For a vector search beside an MX plan, every shape of the tables is a family to ask
    about, the plan's own among them. Its own family is tried on the vector seeds, which are
    genes."""
    # The tables as the test above states them.
    shapes_ = [[16, 16, 16, 1], [16, 16, 32, 1], [32, 32, 8, 1], [16, 16, 4, 1], [16, 16, 128, 1]]
    monkeypatch.setattr(coverage, "fields", lambda label: {})
    monkeypatch.setattr(coverage, "mi_shapes", lambda fields: [shapes_[4], [32, 32, 64, 1]])
    plan = dict(wt0=4, wt1=4, wg0=2, wg1=2, du=256, pgr=1, lds1=0, sk=0)
    vector = _bare(mode="mac")
    vector.label, vector.instruction = "any", None
    vector.mx = {"instruction": [16, 16, 128, 1], "probe": plan}
    families = vector.floor_families()
    assert [family["instruction"] for family in families] == [None, shapes_[4], [32, 32, 64, 1]]
    assert all(family["foreign"] for family in families[1:])


@needs_generator
def test_narrow_read_kernels_are_seeded_in_every_launch_form():
    """M or N of 1 on a launch grid above the host's limit needs a kernel that reads one
    element and is persistent. Every Stream-K mode the target takes is asked of a spread of
    the narrowest-read kernels."""
    from kintsugi.advisor.zeroshot import genes

    search = _bare()
    wide = dict(wt0=1, wt1=1, wg0=1, wg1=1, du=128, pgr=2, lds1=0, sk=0, grvw=0)
    one, two, held = dict(wide, grvw=1), dict(wide, grvw=2), dict(wide, grvw=1, wt0=2, sk=4)
    kernels = lambda genomes: [  # noqa: E731
        SimpleNamespace(genome_compact=genome, digest=str(index))
        for index, genome in enumerate(genomes)
    ]
    search.kernels = kernels((wide, one, two, held))
    space = genes.Space("mi", None, shapes=[[16, 16, 128, 1], [32, 32, 64, 1]], wavefront=64)
    space.domains["sk"] = (0, 3, 4, 5)
    search.space = space
    # The kernels that read the narrowest serve every such size. The others are left alone.
    assert search.narrow_forms() == [
        dict(held, sk=0),
        dict(one, sk=3),
        dict(held, sk=3),
        dict(one, sk=4),
        dict(one, sk=5),
        dict(held, sk=5),
    ]
    # A mode the probe of the gene space only took beside another instruction shape is asked
    # as it is and beside that shape, at the depth that keeps the instructions per loop
    # iteration (``Space.beside``). The probe's kernels were wide, these are not.
    space.companions["sk", 3] = (("mi", (32, 32, 64, 1)),)
    beside = dict(mi=[32, 32, 64, 1], du=64, sk=3)
    assert [form for form in search.narrow_forms() if form["sk"] == 3] == [
        dict(one, sk=3),
        dict(one, **beside),
        dict(held, sk=3),
        dict(held, **beside),
    ]
    assert len(search.narrow_forms()) == 8
    del space.companions["sk", 3]
    # A spread of them, not all. Each mode is asked of at most NARROW_FORMS kernels.
    many = [dict(one, du=128 + index) for index in range(3 * synth.NARROW_FORMS)]
    search.kernels = kernels(many)
    forms = search.narrow_forms()
    assert len(forms) == 3 * synth.NARROW_FORMS
    assert {form["du"] for form in forms} == {genome["du"] for genome in many[::3]}
    # A pinned or untaken mode is not searched, and a vector kernel has no narrow form.
    search.space = SimpleNamespace(inactive={"sk": "pinned"}, domains={"sk": (3,)})
    assert search.narrow_forms() == []
    search.space = None
    assert search.narrow_forms() == []
    assert _bare(mode="mac").narrow_forms() == []


def test_the_seed_family_reads_the_probe_the_domain_rests_on():
    search = _bare(_floor())
    assert not search.derives_without("BufferLoad") and not search.derives_without("BufferStore")
    search._floor = _floor({"BufferLoad": False})
    assert search.derives_without("BufferLoad") and not search.derives_without("BufferStore")
    # The least of each field over the floor kernels, for a gate that is a necessary condition.
    search._floor = _floor(
        {"MacroTile0": 16, "MacroTile1": 32}, {"MacroTile0": 32, "MacroTile1": 16}
    )
    least = search.floor_least()
    assert [least[name] for name in floor.EXTENT] == [128, 16, 16] and least[B] == 2
    # The answer is of the oracle of the published type. A kernel of the search's type
    # without stores turns the floor's flag off, which is the cautious side for a size, and
    # is no kernel of the published library.
    search._floor = _floor({"BufferStore": False}, BufferStore={"refused": {}, "without": False})
    assert floor.least(search._floor)["BufferStore"] is False
    assert not search.derives_without("BufferStore")
    search._floor = None  # no legal reference kernel, so nothing is known to derive
    assert not search.derives_without("BufferLoad") and search.floor_least() is None
    assert search.floor_breaches() == [] and search.floor_published(SimpleNamespace()) is None


def test_a_library_published_as_another_type_fails_the_certificate():
    planned = {"UseBias": 1, "UseScaleAlphaVec": 1, "Activation": True}
    found = _floor(asked_of="Cijk_Bias_SAV", asked_type=planned)
    search = _bare(found)
    search.resolved_type = lambda oracle: oracle.fields
    same = SimpleNamespace(problem_name="Cijk_Bias_SAV", fields=dict(planned))
    assert search.floor_published(same) is None
    # Another name over the same resolved fields is the same type. The names decide nothing.
    renamed = SimpleNamespace(problem_name="another_name", fields=dict(planned))
    assert search.floor_published(renamed) is None
    # TensileLite gives two modes of one pattern the same name, so the resolved fields of the
    # two types are compared, not their names. Nothing of the floor is asked again of a type
    # it was not asked of. What it leaves out is not established for the published library.
    mode = SimpleNamespace(problem_name="Cijk_Bias_SAV", fields=dict(planned, UseScaleAlphaVec=5))
    assert search.floor_published(mode) == {
        "asked_of": "Cijk_Bias_SAV",
        "published_as": "Cijk_Bias_SAV",
        "differs": ["UseScaleAlphaVec"],
        "drift": "the size domain's floor was asked of Cijk_Bias_SAV; the library is "
        "published as Cijk_Bias_SAV, which differs from it in UseScaleAlphaVec and of which "
        "nothing was asked: the sizes left out are not established for the published type",
    }
    # A pattern TensileLite refused leaves fewer fields, a field of another type another one.
    fewer = {"UseScaleAlphaVec": 1, "Activation": 1}
    other = SimpleNamespace(problem_name="Cijk_SAV", fields=fewer)
    assert search.floor_published(other) == {
        "asked_of": "Cijk_Bias_SAV",
        "published_as": "Cijk_SAV",
        "differs": ["Activation", "UseBias"],
        "drift": "the size domain's floor was asked of Cijk_Bias_SAV; the library is "
        "published as Cijk_SAV, which differs from it in Activation, UseBias and of which "
        "nothing was asked: the sizes left out are not established for the published type",
    }
    # A field only one of the two types carries tells them apart, also where it holds none.
    unset = SimpleNamespace(problem_name="Cijk_Bias_SAV", fields=dict(planned, Extra=None))
    assert search.floor_published(unset)["differs"] == ["Extra"]
    found["evidence"]["asked_type"] = dict(planned, Extra=None)
    assert search.floor_published(same)["differs"] == ["Extra"]
    assert search.floor_published(unset) is None
    # A floor that never recorded the type it was asked of is no floor of any published type.
    del found["evidence"]["asked_type"]
    assert search.floor_published(same)["differs"] == sorted(planned)
    # A breach is one of a kernel the search derived or of one written in its place.
    search._assembles = lambda certificate, oracle=None: None  # the assembler takes it
    below = SimpleNamespace(state=dict(KERNEL, DepthU=64))
    breach = (
        "a derived kernel has DepthU 64 with macro tile 16 x 32: no floor kernel asserts as "
        "little"
    )
    assert search.floor_breaches() == [] and search.floor_breaches([below]) == [breach]
    search.kernels = [below]
    assert search.floor_breaches() == [breach]


def test_every_kernel_an_oracle_derived_is_held_against_the_floor():
    """The certificate reads what the oracles kept, which is every kernel the search's oracle
    derived, scored or not, and every kernel of the oracle the floor was asked of. A kernel
    the toolchain cannot build is none."""
    found = _floor()
    search = _bare(found)
    own = [16, 16, 128, 1]
    (_, fine), (_, below) = _known(own), _known(own, DepthU=64)
    (_, vector) = _known((), DepthU=8, MacroTile0=32, MacroTile1=32)
    refused = oracle.Certificate({"MatrixInstruction": [*own, 1, 2, 2, 2, 2]}, False, ["refused"])
    search.oracle.cache.update(a=fine, b=refused)
    # Every legal answer the oracle kept, with the instruction shape it was asked for.
    assert search.derived_kernels() == [(own, fine)]
    assert search.floor_breaches() == [] and search.kernels == []
    asked = []

    def assembles(certificate, oracle=None):
        asked.append((certificate, oracle))
        return None

    search._assembles, search.notes = assembles, []
    shallow = (
        "a derived kernel has DepthU 64 with macro tile 16 x 32: no floor kernel asserts as "
        "little"
    )
    # A kernel no search scored, such as a probe of the gene space or a seed it refused for a pin.
    search.oracle.cache["c"] = below
    assert search.floor_breaches() == [shallow] and asked == [(below, search.oracle)]
    # A vector kernel of the type counts like any other.
    search.oracle.cache = {"a": fine, "d": vector}
    assert search.derived_kernels() == [(own, fine), ([], vector)]
    assert search.floor_breaches() == [
        "a derived kernel has DepthU 8 with macro tile 32 x 32: no floor kernel asserts as little"
    ]
    # One below the floor that the assembler does not take is no kernel, scored or not. A
    # note keeps every refusal.
    search._assembles = lambda certificate, oracle=None: "error: unknown operand"
    search.kernels = [vector]
    assert search.floor_breaches() == [] and search.notes == [
        "1 derived kernels below the floor of the size domain are no kernels: the assembler "
        "does not take them (error: unknown operand (1))"
    ]
    search.oracle.cache["c"] = below
    search._assembles = lambda certificate, oracle=None: f"no DepthU {certificate.state['DepthU']}"
    assert search.floor_breaches() == [] and search.notes[1:] == [
        "2 derived kernels below the floor of the size domain are no kernels: the assembler "
        "does not take them (no DepthU 64 (1); no DepthU 8 (1))"
    ]
    # What is written in place of a selected kernel is a kernel, whatever the assembler says.
    assert search.floor_breaches([below]) == [shallow]
    search._assembles, search.kernels = assembles, []
    # Only of a shape whose instruction the assembler does not have is every kernel none.
    search.oracle.cache = {"e": _known([32, 32, 8, 1], DepthU=8)[1]}
    assert len(search.floor_breaches()) == 1
    found["evidence"]["unbuilt"] = ["[32, 32, 8, 1]"]
    assert search.floor_breaches() == []
    # The oracle the floor was asked of counts beside the search's own.
    search._floor_oracle = SimpleNamespace(cache={"f": below})
    del asked[:]
    assert search.floor_breaches() == [shallow] and asked == [(below, search._floor_oracle)]
    search._floor_oracle = search.oracle
    assert search.floor_breaches() == []
    # Both at once. A kernel of the search's type that no search scored, without buffer
    # stores, is beside the shallow kernel of the published type. Each is a breach of its
    # own, and each was asked of the assembler of the oracle that derived it.
    search._floor_oracle = SimpleNamespace(cache={"f": below})
    for shape in (own, ()):  # a kernel of the search's instruction, and a vector kernel
        (_, flat) = _known(shape, BufferStore=False)
        search.oracle.cache["g"] = flat
        assert (list(shape), flat) in search.derived_kernels()
        del asked[:]
        assert search.kernels == [] and search.floor_breaches() == [
            "a derived kernel has BufferStore False, below the floor's True",
            shallow,
        ]
        assert asked == [(below, search._floor_oracle), (flat, search.oracle)]


def test_a_challenge_needs_the_same_floor_in_the_certificate_and_the_sizes(tmp_path, monkeypatch):
    """The challenge draws from the certificate's domain. One that lost its floor would
    draw sizes no kernel serves, whatever the sampled sizes recorded."""
    from kintsugi.advisor.zeroshot import challenge, driver

    from . import zeroshot_fakes as fakes

    def job(directory, record):
        fakes.install(monkeypatch, overrides={("a", "TT"): record})
        driver.build_all("gfx1201", directory, progress=lambda _: None)

    half = models.Types("H", "H", "H", "S")
    found = _floor(types=half)
    floored = shapes.domain("gfx1201", half, profile=fakes.DEVICE, floor=found)
    record = fakes.shape_record("gfx1201")
    record["sizes"].update(floored)
    record["selection_check"]["domain"] = floored
    (tmp_path / "both").mkdir()
    job(tmp_path / "both", record)
    drawn = challenge.draw(tmp_path / "both")["sizes"]
    own = [size for size in drawn if size["layout"] == "TT" and size["sample"] == challenge.FRESH]
    assert own and all(size["n"] >= 2 for size in own)
    assert all(shapes.outside_reason(size, floored) is None for size in own)
    # The floor in the sampled sizes alone, or in the certificate alone, is refused.
    for side in ("sizes", "selection_check"):
        record = fakes.shape_record("gfx1201")
        target = record["sizes"] if side == "sizes" else record["selection_check"]["domain"]
        target[shapes.FLOOR] = found
        (tmp_path / side).mkdir()
        job(tmp_path / side, record)
        with pytest.raises(challenge.ChallengeError, match="TT.*recorded synthesis sizes"):
            challenge.draw(tmp_path / side)


# --- the generator itself ---------------------------------------------------------------------

NT_CASE = "f8xfp4->f32/f32 NT none+none column/column"
NN_CASE = "f8->f32/f32 NN none+VEC32_UE8M0 column/column"


@pytest.fixture(scope="module")
def ready():
    """Skip the tests of an architecture the local ROCm compiler cannot assemble for."""
    seen = {}

    def check(arch):
        if arch not in seen:
            try:
                coverage.preflight(arch)
                seen[arch] = None
            except coverage.CoverageError as error:
                seen[arch] = str(error)
        if seen[arch]:
            pytest.skip(f"no {arch} toolchain here: {seen[arch]}")

    return check


def _asked(arch, case_id):
    """The synthesis of an MX case with its floor asked as a build asks it, with the mode
    chosen, the gene space open and the seeds placed."""
    wanted = mx.parse_id(case_id)
    plan = mx.plan(arch, wanted)
    assert plan, mx.verdict(arch, wanted)["reason"]
    search = synth.Synthesis(arch, wanted.label, wanted.layout, mx=plan, progress=lambda _m: None)
    assert search.choose_mode()["family"] == "mi"
    search.open_space()
    search.seeds = search.starting_seeds()
    return search, search.kernel_floor()


# What every floor kernel of these libraries carries beside its reads and extents.
ON = {
    "BufferLoad": True,
    "BufferStore": True,
    "AssertFree0ElementMultiple": 1,
    "AssertFree1ElementMultiple": 1,
}
# TensileLite's words for a kernel without buffer loads or stores, most frequent first.
FLAT_LOADS = [NO_FLAT_LOADS, "BufferLoad=0 does not support PrefetchGlobalRead>=2"]
FLAT_STORES = [NO_FLAT_STORES, "Persistent execution requires BufferStore"]


def _offsets(kernels):
    """The one offsets entry of ``no_kernel`` for floor kernels with both buffers on."""
    return {
        "sizes": "every floor kernel fails a 32-bit buffer offset check (the load of A or B or "
        f"the store of D); the floor kernels: {kernels}",
        "rule": "BufferLoadOffsetLimitCheck or BufferStoreOffsetLimitCheck",
        "why": f"{NO_FLAT_LOADS}; {NO_FLAT_STORES}",
        "api": "accepted",
    }


def _refusals(found, sizes):
    """``{size: the predicates every floor kernel refuses it by, or None}``."""
    return {size: shapes.no_kernel_reason(dict(zip(shapes.AXES, size)), found) for size in sizes}


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_tensilelite_has_no_kernel_for_one_4_bit_element_of_a_transposed_b(ready):
    ready("gfx950")
    search, found = _asked("gfx950", NT_CASE)
    evidence = found["evidence"]
    assert found["problem_type"] == NT
    # The complete floor has two instruction shapes, each with its shallowest loop and its
    # smallest tile. The 16 x 16 x 128 one sums 128 of K per call and the 32 x 32 x 64 one 64,
    # and TensileLite reads a 16-wide tile of A and none of the 4-bit B. A is read one
    # element at a time, B two; both buffers stay on.
    reads = {A: 1, B: 2}
    assert _strict(found["kernels"]) == _strict(
        [
            {**reads, "DepthU": 128, "MacroTile0": 16, "MacroTile1": 32, **ON},
            {**reads, "DepthU": 64, "MacroTile0": 32, "MacroTile1": 64, **ON},
        ]
    )
    families = evidence["families"]
    assert [(f["instruction"], f["DepthU"]["derived"]) for f in families] == [
        ([16, 16, 128, 1], 128),
        ([32, 32, 64, 1], 64),
    ]
    assert not any("unsearched" in family for family in families)
    assert [[step["products"] for step in f["tiles"]["steps"]] for f in families] == [
        [[1, 2]],
        [[1, 2]],
    ]
    # Every registry depth below 128 was asked of the first shape's kernels and refused.
    assert families[0]["DepthU"]["requests"] >= 126 and families[0]["DepthU"]["refused"]
    # A is 8-bit, so the narrow seeds of the first shape read one element, and the second
    # shape derives one when asked. B is 4-bit, so they read two. One element of B was asked,
    # alone and beside each of the eight widths of A, on every kernel of both shapes and on
    # every kernel the narrow seeds are placed on, and refused.
    # The second shape was tried on seven kernels, four of which derive. With its smallest
    # tile kernel that is five kernels its reads are asked on. The first has five and one.
    assert [family["tried"]["derived"] for family in families] == [5, 4]
    assert len(evidence["references"]) == 5 + 1 + 4 + 1
    assert evidence[A] == {
        "default": 8,
        "requests": 5,
        "narrower": [{"asked": 1, "requests": 5, "derived_with": {A: 1}}],
        "narrow_seeds": 1,
        "derived": 1,
    }
    assert evidence[B]["default"] == 16
    assert evidence[B]["narrow_seeds"] == evidence[B]["derived"] == 2
    one, two = evidence[B]["narrower"]
    assert one["asked"] == 1 and "derived_with" not in one
    # Every kernel of both shapes and every kernel the narrow seeds are placed on, two of
    # which the first shape was tried on anyway.
    placed = [{key: g[key] for key in g if key != "grvw"} for g in search.seeds if g["grvw"]]
    asked_on = {json.dumps(g, sort_keys=True) for g in (*placed, *evidence["references"])}
    assert len(placed) == 128 and len(asked_on) == 64 + 11 - 2
    assert one["requests"] == 9 * len(asked_on)
    assert next(iter(one["refused"])).startswith(HALF_BYTE)
    assert two == {"asked": 2, "requests": 5, "derived_with": {B: 2}}
    assert evidence[B]["requests"] == one["requests"] + two["requests"]
    # Each family's own narrowest reads are what its narrow seeds ask for.
    assert [family["reads"] for family in families] == [reads, reads]
    assert _family_reads(found) == _family_reads(found, [32, 32, 64, 1]) == reads
    # Every other shape of the tables is refused by the tables themselves.
    assert sorted(evidence["discarded"]) == sorted(
        str(shape) for shape in ([16, 16, s, 1] for s in (4, 8, 16, 32, 64))
    ) + ["[32, 16, 128, 1]"]
    for refused in evidence["discarded"].values():
        ((why, count),) = refused.items()
        assert count == 1 and coverage._TABLE_REFUSAL.search(why)
    assert evidence["asked_of"] == search.oracle.problem_name and "unclaimed" not in evidence
    # The library is built with the default epilogue. TensileLite refuses flat loads for a
    # bias and with the prefetch, and flat stores for a split and for a persistent kernel.
    for name, words in (("BufferLoad", FLAT_LOADS), ("BufferStore", FLAT_STORES)):
        assert list(evidence[name]["refused"]) == words and evidence[name]["kept_on"] == 0
        assert evidence[name]["asked_of"] == search.oracle.problem_name
    first, offsets = found["no_kernel"]
    assert first["why"].startswith(HALF_BYTE)
    assert first == {
        "sizes": "N < 2",
        "rule": "LeadingFree1SizesGreaterOrEqual 2",
        "why": first["why"],
        "api": "accepted",
    }
    assert offsets == _offsets(
        "DepthU 128 with macro tile 16 x 32; DepthU 64 with macro tile 32 x 64"
    )
    # One size that fits and the next that does not, per offset limit. The load of A is
    # M * min(DepthU, K) bytes, of the transposed B (N * min(DepthU, K) + 2) / 2 bytes, the
    # store of D M * min(MacroTile1, N) * 4 bytes; the 64-deep kernel loads the longest.
    boundary = {
        (67108863, 2, 128, 1): None,
        (67108864, 2, 128, 1): "BufferLoadOffsetLimitCheck A",
        (1, 134217727, 128, 1): None,
        (1, 134217728, 128, 1): "BufferLoadOffsetLimitCheck B",
        (33554399, 40, 1, 1): None,  # the 32-wide tile stores it, the 64-wide one does not
        (33554400, 40, 1, 1): "BufferStoreOffsetLimitCheck",
        (5, 1, 9, 153): "LeadingFree1SizesGreaterOrEqual 2",
        (5, 2, 9, 153): None,
    }
    assert _refusals(found, boundary) == boundary
    search.make_sizes()
    assert search.domain["box"]["n"][0] == 2 and search.domain["box"]["m"][0] == 1
    assert search.domain[shapes.FLOOR] == found
    size = {"m": 583, "n": 1, "k": 66, "batch": 281}
    assert shapes.outside_reason(size, search.domain) == (
        "no kernel: LeadingFree1SizesGreaterOrEqual 2"
    )
    for name in ("train", "unseen", "routing", "final_test"):
        assert min(s["n"] for s in getattr(search, name)) >= 2
    assert search.narrow_reads(1) == {A: 1, B: 2}
    assert not search.derives_without("BufferLoad") and not search.derives_without("BufferStore")


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_an_8_bit_operand_is_read_one_element_at_a_time(ready):
    ready("gfx1250")
    search, found = _asked("gfx1250", NN_CASE)
    evidence = found["evidence"]
    assert found["problem_type"] == {"TransposeA": False, "TransposeB": False}
    # The complete floor. A's leading size is free and one 8-bit element is a read, so M = 1
    # has a kernel. B is not transposed, so its read bounds no size and the floor says nothing
    # of it. One instruction shape, 128 deep, with a 16 x 32 and a 32 x 16 tile and no 16 x 16.
    assert _strict(found["kernels"]) == _strict(
        [
            {A: 1, "DepthU": 128, "MacroTile0": 16, "MacroTile1": 32, **ON},
            {A: 1, "DepthU": 128, "MacroTile0": 32, "MacroTile1": 16, **ON},
        ]
    )
    (family,) = evidence["families"]
    assert family["instruction"] == [16, 16, 128, 1] and "unsearched" not in family
    assert family["DepthU"]["derived"] == 128 and family["DepthU"]["requests"] >= 126
    assert [step["products"] for step in family["tiles"]["steps"]] == [[1, 2], [2, 1]]
    assert family["tiles"]["refused"]  # the 16 x 16 tile, at every depth asked
    assert evidence[A] == {"default": 1, "requests": 0, "narrower": [], "derived": 1}
    assert evidence[B]["derived"] == 1 and family["reads"] == {A: 1}
    assert len(evidence["discarded"]) == 8 and all(
        len(refused) == 1 and coverage._TABLE_REFUSAL.search(next(iter(refused)))
        for refused in evidence["discarded"].values()
    )
    for name, words in (("BufferLoad", FLAT_LOADS), ("BufferStore", FLAT_STORES)):
        assert list(evidence[name]["refused"]) == words and evidence[name]["kept_on"] == 0
        assert evidence[name]["asked_of"] == search.oracle.problem_name
    assert found["no_kernel"] == [
        _offsets("DepthU 128 with macro tile 16 x 32; DepthU 128 with macro tile 32 x 16")
    ]
    # One size that fits and the next that does not, per offset limit. The load of A is
    # M * min(DepthU, K) bytes, of B K * min(MacroTile1, N) bytes, the store of D
    # M * min(MacroTile1, N) * 4 bytes. With K of 256 the depth is 128 and no other.
    boundary = {
        (33554431, 1, 256, 1): None,
        (33554432, 1, 256, 1): "BufferLoadOffsetLimitCheck A",
        (1, 32, 268435455, 1): None,  # the 16-wide tile of B loads it, the 32-wide one not
        (1, 32, 268435456, 1): "BufferLoadOffsetLimitCheck B",
        (67108799, 32, 1, 1): None,
        (67108800, 32, 1, 1): "BufferStoreOffsetLimitCheck",
        (1, 1, 1, 1): None,
    }
    assert _refusals(found, boundary) == boundary
    search.make_sizes()
    assert [search.domain["box"][axis][0] for axis in shapes.AXES] == [1, 1, 1, 1]
    assert any(s["m"] == 1 for s in search.unseen)
    assert not any(name.startswith("tiny") for name in search.excluded_strata)
    # The size the search of this library left uncovered is beyond the load offset of A.
    far = {"m": 92242306, "n": 5, "k": 64, "batch": 1}
    assert shapes.outside_reason(far, search.domain) == "no kernel: BufferLoadOffsetLimitCheck A"


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_a_library_serves_every_size_of_its_floored_domain(ready, tmp_path):
    """The library of the case whose N = 1 TensileLite cannot read. Built as the MX catalog
    test builds one, it leaves no sampled size without a kernel, and every size it recorded
    is inside the domain it recorded."""
    ready("gfx950")
    wanted = mx.parse_id(NT_CASE)
    record = synth.synthesize(
        "gfx950",
        wanted.label,
        wanted.layout,
        tmp_path,
        progress=lambda _m: None,
        limits={"extra_rounds": 0},
        generations=1,
        offspring=8,
        mx=mx.plan("gfx950", wanted),
    )
    assert record["outcome"] == "built", record.get("reason")
    certificate, sizes = record["selection_check"], record["sizes"]
    assert certificate["uncovered"]["unseen"] == 0
    assert certificate["uncovered"]["train"] == certificate["uncovered"]["worst_case"] == 0
    assert certificate["final_test"]["uncovered"] == 0
    # Nor does the selected set leave a sampled size without a kernel the host can launch,
    # admit one without a score, or lose a kernel to the loader. A shortlist that covers a
    # size is no library that serves it.
    final = record["rounds"][-1]
    assert final["unseen_unserved_by_set"] == final["worst_case_unserved_by_set"] == 0
    assert certificate["final_test"]["unserved"] == 0
    # The training sample has no count of its own for a size the selected set cannot launch.
    # Such a dispatch has loss 1, so the worst dispatched training loss is below it.
    assert certificate["train_worst_loss"] < 1
    assert certificate["missing_scores"] == certificate["final_test"]["missing_scores"] == 0
    assert "withdrawn_by_loader" not in record
    assert set(sizes["splits"]) == {"train", "unseen", "routing", "final_test"}
    assert final["worst_case_searched"] > 0
    assert all(step["worst_case_sizes"] for step in record["rounds"])
    assert not [why for why in certificate["reasons"] if why.startswith("size domain")]
    assert certificate["floor_published"] is None
    found = certificate["domain"][shapes.FLOOR]
    assert sizes[shapes.FLOOR] == found and sizes["box"] == certificate["domain"]["box"]
    assert floor.least(found)[B] == 2 and sizes["box"]["n"][0] == 2
    assert certificate["floor_breaches"] == []
    assert sizes["excluded_strata"]["tiny_n = 1"] == "no kernel: LeadingFree1SizesGreaterOrEqual 2"
    recorded = json.loads(json.dumps(sizes))
    for name, rows in recorded["splits"].items():
        assert len(rows) == recorded[name] and rows, name
        for row in rows:
            assert shapes.outside_reason(dict(zip(recorded["axes"], row)), recorded) is None
    for step in record["rounds"]:
        for row in step["worst_case_sizes"]:
            assert shapes.outside_reason(dict(zip(recorded["axes"], row)), recorded) is None
    # The library holds what the domain promises, a kernel that reads two elements of B.
    assert any(kernel["searched_parameters"].get("grvw") for kernel in record["kernels"])
