# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The size domain of a library with a floor, beside the same domain without it. It refuses
what that one refuses, for the same reason, and what every floor kernel refuses, and nothing
else. A domain without a floor takes its random numbers as the reference draw does. The
challenge and the evaluation read a recorded floor as strictly as the predicates do."""

import collections
import copy
import itertools
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pytest
from kintsugi.advisor import models
from kintsugi.advisor.zeroshot import challenge, driver, evaluation, shapes

from . import zeroshot_fakes as fakes
from .test_kernel_floor import TN, A, B, _domain, _floor, _types

F8 = _types("F8", "F8")
TALL, WIDE = {"MacroTile0": 16, "MacroTile1": 32}, {"MacroTile0": 32, "MacroTile1": 16}
CHALLENGE_CAPS = {"max_mnk": 1 << 40, "max_elements": 1 << 30}
BOTH = {A: 2, B: 2}  # the least reads of both operands raised
# The resolved problem type a floor was asked of. A floor a certificate can hold says it.
ASKED = {"TransposeA": False, "TransposeB": True, "UseBias": 1}
# name: (the floor, the storage types if not the fixture's, the operand budget, the caps)
CASES = {
    "reads, 32 KiB": (lambda: _floor(), None, 32 << 10, {}),
    "reads, 32 KiB, capped": (lambda: _floor(), None, 32 << 10, {"max_elements": 10000}),
    "reads, 16 GiB": (lambda: _floor(), None, 16 << 30, {}),
    "reads, 16 GiB, capped": (lambda: _floor(), None, 16 << 30, CHALLENGE_CAPS),
    "raised, 4 KiB": (lambda: _floor({A: 4, B: 32}), None, 4096, {}),
    "raised, 16 GiB": (lambda: _floor({A: 4, B: 32}), None, 16 << 30, {}),
    "raised, 16 GiB, capped": (lambda: _floor({A: 4, B: 32}), None, 16 << 30, CHALLENGE_CAPS),
    "two families": (lambda: _floor(TALL, WIDE, problem_type=TN, types=F8), F8, 16 << 30, {}),
    "flat loads": (lambda: _floor({"BufferLoad": False}), None, 16 << 30, {}),
    "both reads, 32 KiB": (lambda: _floor(BOTH), None, 32 << 10, {}),
    "both reads, 32 KiB, capped": (lambda: _floor(BOTH), None, 32 << 10, {"max_elements": 10000}),
    "both reads, 16 GiB": (lambda: _floor(BOTH), None, 16 << 30, {}),
    "both reads, 16 GiB, capped": (lambda: _floor(BOTH), None, 16 << 30, CHALLENGE_CAPS),
}


@pytest.fixture(autouse=True)
def _own_budgets(monkeypatch):
    """Each test names its budget, which the session's recorded setting would replace."""
    monkeypatch.delenv(shapes.MEMORY_SETTING, raising=False)


def _pair(name):
    """``(plain, domain)`` of a case, its domain without and with the floor, under its caps."""
    found, types, budget, caps = CASES[name]
    plain = _domain(types=types, budget=budget)
    domain = _domain(found(), types=types, budget=budget)
    if caps:
        plain, domain = shapes.capped(plain, **caps), shapes.capped(domain, **caps)
    return plain, domain


def _lower_bound_apart(reason):
    """A reason without the lower bound its interval names, the one thing a floor changes."""
    return reason and re.sub(r"outside \[\d+, ", "outside [_, ", reason)


def _sizes(plain, domain, seed):
    """Sizes at and around every limit of the box and of the API on each axis, K = 0 among
    them; pseudo-random ones up to twice each ceiling; and what the domain without the floor
    samples, each also one step out on every axis."""
    edges = {}
    for axis in shapes.AXES:
        low, high = domain["box"][axis]
        limit = shapes.BATCH_MAX if axis == "batch" else shapes.INDEX_MAX
        values = {0, 1, low - 1, low, low + 1, high, high + 1, limit, limit + 1}
        values |= {2, high - 1} if axis == "batch" else {33, 128, high // 2, high - 1}
        edges[axis] = sorted(value for value in values if value >= 0)
    out = [dict(zip(shapes.AXES, size)) for size in itertools.product(*edges.values())]
    rng = random.Random(seed)
    for index in range(3000):
        size = {}
        for axis in shapes.AXES:
            limit = shapes.BATCH_MAX if axis == "batch" else shapes.INDEX_MAX
            top = min(2 * domain["box"][axis][1], limit + 2)
            size[axis] = round(math.exp(rng.uniform(0, math.log(top))))
        if index % 7 == 0:
            size["k"] = 0
        out.append(size)
    inside = shapes.sobol(256, seed, plain) + shapes.boundary_strata(seed, 8, plain, excluded={})
    for size in shapes.to_problems(inside):
        out.append(size)
        out += [dict(size, **{axis: size[axis] + step}) for axis in "mnk" for step in (-1, 1)]
        out.append(dict(size, k=0))  # the epilogue of each
    return out


# --- what a domain with a floor refuses -------------------------------------------------------


@pytest.mark.parametrize("name", CASES)
def test_a_floor_refuses_what_its_kernels_refuse_and_nothing_else(name):
    plain, domain = _pair(name)
    floor = domain[shapes.FLOOR]
    # The same domain without its floor is the domain built without one, ceilings and all.
    assert shapes.unfloored(domain) == plain and shapes.unfloored(plain) is plain
    assert [domain["box"][axis][1] for axis in shapes.AXES] == [
        plain["box"][axis][1] for axis in shapes.AXES
    ]
    sizes = _sizes(plain, domain, 20261229)
    kept = by_floor = 0
    for size in sizes:
        found, base = shapes.outside_reason(size, domain), shapes.outside_reason(size, plain)
        # What the domain without the floor refuses keeps its reason; what it takes is
        # inside exactly when a floor kernel takes it, and has the floor's reason if not.
        refused = shapes.no_kernel_reason(size, floor) if base is None else None
        expected = base or (refused and f"no kernel: {refused}")
        assert _lower_bound_apart(found) == _lower_bound_apart(expected), size
        assert (found is None) == (base is None and refused is None), size
        kept += found is None
        by_floor += base is None and found is not None
    # Sizes of each kind were tried, inside and refused by the floor alone.
    assert len(sizes) > 5000 and kept > 50 and by_floor > 5, (len(sizes), kept, by_floor)


def test_the_sizes_the_floor_once_cut_off_are_back():
    """Three sizes that a box projected through the floor would lose or misname."""
    plain, domain = _pair("reads, 32 KiB")
    # K = 0 beside the raised N has 32,000 bytes of D, and no load or store offset.
    epilogue = {"m": 4000, "n": 2, "k": 0, "batch": 1}
    assert plain["box"]["m"][1] == domain["box"]["m"][1] == 6553
    assert shapes.outside_reason(epilogue, plain) is None
    assert shapes.outside_reason(epilogue, domain) is None
    # Under a cap of 10,000 elements the ceiling of M is the capped domain's own, and a
    # known failing size of 8,000 elements stays a challenge size.
    plain, capped = _pair("reads, 32 KiB, capped")
    assert plain["box"]["m"][1] == capped["box"]["m"][1] == 4999
    assert capped["box"]["n"][0] == 2 and capped[shapes.FLOOR] == domain[shapes.FLOOR]
    assert shapes.outside_reason(epilogue, capped) is None
    assert shapes.outside_reason(dict(epilogue, m=5001), capped) == "m outside [1, 4999]"
    # A K the API itself rejects has the box's reason, not a kernel's.
    limits = _domain(_floor(problem_type=TN))
    beyond = {"m": 1, "n": 1, "k": shapes.INDEX_MAX + 1, "batch": 1}
    assert shapes.outside_reason(beyond, limits) == f"k outside [1, {shapes.INDEX_MAX}]"
    assert shapes.outside_reason(beyond, _domain()) == f"k outside [1, {shapes.INDEX_MAX}]"
    # Inside the box, one past the store offset of D is the generator's refusal.
    plain, domain = _pair("reads, 16 GiB")
    past = {"m": 536870400, "n": 2, "k": 1, "batch": 1}
    assert shapes.outside_reason(past, plain) is None
    assert shapes.outside_reason(past, domain) == "no kernel: BufferStoreOffsetLimitCheck"


def test_caps_that_hold_no_size_above_the_floor_are_refused():
    domain = _domain(_floor())
    with pytest.raises(ValueError, match="cannot hold a 1x1x1 GEMM"):
        shapes.capped(domain, max_elements=2)
    with pytest.raises(ValueError, match="cannot hold a 1x2x1 GEMM"):
        shapes.capped(domain, max_elements=4)
    with pytest.raises(ValueError, match="cannot hold a 1x1x1 GEMM"):
        shapes.capped(_domain(), max_elements=2)
    assert shapes.capped(_domain(), max_elements=4)["box"]["n"] == [1, 1]


@pytest.mark.parametrize("name", [name for name, case in CASES.items() if case[2] == 16 << 30])
def test_every_stratum_of_the_domain_without_the_floor_is_drawn_with_it(name):
    plain, domain = _pair(name)
    before, after = {}, {}
    old = shapes.boundary_strata(3, 8, plain, excluded=before)
    new = shapes.boundary_strata(3, 8, domain, excluded=after)
    # One case loses two strata to its floor. A batch is large above 1,024, and under the
    # challenge caps such a batch beside the raised least sizes (M of 4, N of 32) holds more
    # than 2^30 elements, with a large M (1,025 * 32,769 * 33 and more) and with a large K
    # (1,025 * 65,537 * 36 and more). Without the floor both start at M = N = 1 and fit.
    kept_out = {"large_m_batch", "large_k_batch"} if name == "raised, 16 GiB, capped" else set()
    assert {s["stratum"] for s in old} - {s["stratum"] for s in new} == kept_out
    assert {s["stratum"] for s in new} <= {s["stratum"] for s in old}
    # Besides them only tiny values below a raised least size are named, each with the
    # floor's reason.
    assert set(after) - set(before) == kept_out | {
        f"tiny_{axis} = {value}"
        for axis in "mn"
        for value in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33)
        if value < domain["box"][axis][0]
    }
    assert all(after[key].startswith("no kernel: ") for key in set(after) - set(before))
    sample = new + shapes.sobol(64, 3, domain)
    assert all(shapes.outside_reason(s, domain) is None for s in sample)
    assert all(shapes.outside_reason(s, plain) is None for s in sample)


# --- the random numbers of the prime stratum --------------------------------------------------


def _reference_prime(high, rng):
    """The prime draw of a domain without a floor, kept here apart from ``shapes._prime``. It
    takes one number of [2, high] per try. Every later draw of a split depends on how many."""
    while True:
        value = int(rng.integers(2, high + 1))
        if all(value % p for p in range(2, math.isqrt(value) + 1)):
            return value


def test_a_prime_takes_the_random_numbers_of_the_reference_draw():
    for high in (2, 3, 27, 97, 1182, 16383):
        rng, reference = np.random.default_rng(5), np.random.default_rng(5)
        drawn = [shapes._prime(high, rng) for _ in range(64)]
        assert drawn == [_reference_prime(high, reference) for _ in range(64)]
        assert rng.bit_generator.state == reference.bit_generator.state
    # A raised least size draws from its own range, and says when it holds no prime.
    rng = np.random.default_rng(5)
    assert {shapes._prime(40, rng, 32) for _ in range(16)} == {37}
    with pytest.raises(ValueError, match=r"no prime in \[32, 36\]"):
        shapes._prime(36, rng, 32)


def test_the_prime_stratum_without_a_raised_size_is_the_reference_draw(monkeypatch):
    """The sizes of the stratum and the state its generator is left in, against a replay of
    the reference draw. The budget holds no large square, so nothing else draws from it."""
    half, budget, seed, count = models.Types("H", "H", "H", "S"), 8 << 20, 3, 8
    plain = _domain(types=half, budget=budget)
    made, real = [], np.random.default_rng

    def capture(*arguments, **named):
        made.append(real(*arguments, **named))
        return made[-1]

    excluded = {}
    with monkeypatch.context() as patch:  # the first generator made is the stratum's own
        patch.setattr(shapes.np.random, "default_rng", capture)
        sample = shapes.boundary_strata(seed, count, plain, excluded=excluded)
    assert excluded["large_square"] == "packed operands exceed the memory budget"
    reference, ceiling, expected = real(seed), math.isqrt(8 * budget // 48), []
    assert ceiling == 1182
    while len(expected) < count:
        m, n, k = (_reference_prime(ceiling, reference) for _ in range(3))
        if 2 * (m * k + k * n + m * n) <= budget:  # two bytes an element, one GEMM
            expected.append((m, n, k, 1))
    primes = [shapes.key(s) for s in sample if s["stratum"] == "prime"]
    assert primes == list(dict.fromkeys(expected)) and len(primes) > count // 2
    assert made[0].bit_generator.state == reference.bit_generator.state
    # A floor that raises no least size leaves the stratum its draws.
    floored = _domain(_floor(problem_type=TN, types=half), types=half, budget=budget)
    assert floored["box"] == plain["box"] and shapes.FLOOR in floored
    again = shapes.boundary_strata(seed, count, floored, excluded={})
    assert [shapes.key(s) for s in again if s["stratum"] == "prime"] == primes


# --- a recorded floor, read strictly ----------------------------------------------------------


def test_a_challenge_takes_true_and_one_for_different_floors(tmp_path, monkeypatch):
    """``true`` is what the predicates read; a 1 in its place turns the load check off, so
    the two sides of a record that differ in it describe different domains."""
    half = models.Types("H", "H", "H", "S")
    found = _floor(types=half)
    floored = shapes.domain("gfx1201", half, profile=fakes.DEVICE, floor=found)
    record = fakes.shape_record("gfx1201")
    record["selection_check"]["domain"] = floored
    record["sizes"].update(json.loads(json.dumps(floored)))
    kernel = record["sizes"][shapes.FLOOR]["kernels"][0]
    assert kernel["BufferLoad"] is True
    kernel["BufferLoad"] = 1
    assert record["sizes"][shapes.FLOOR] == floored[shapes.FLOOR]  # equal to ``==``
    fakes.install(monkeypatch, overrides={("a", "TT"): record})
    driver.build_all("gfx1201", tmp_path, progress=lambda _: None)
    with pytest.raises(challenge.ChallengeError, match="TT.*differ in their floor"):
        challenge.draw(tmp_path)


LABEL = "f8->b8/f32"
BREACH = "size domain: a derived kernel has DepthU 64 with macro tile 16 x 32: no floor kernel"
ROWS = (
    "type\ttranspose\tm\tn\tk\tbatch\n"
    "f8->b8/f32\tNT\t70000000\t32\t1\t1\n"  # past the store offset of D, so no kernel
    "f8->b8/f32\tTN\t70000000\t32\t1\t1\n"
    "f8->b8/f32\tNN\t70000000\t32\t1\t1\n"  # a library without a floor takes it
    "f8->b8/f32\tNT\t5000000000\t8\t8\t1\n"  # M above the index limit
    "f8->b8/f32\tNT\t64\t64\t64\t1\n"  # inside
)


def _disclosed(directory, failed, edit=None, rows=ROWS, floored=None):
    """The disclosure of ``rows`` over three frozen libraries, NT and TN with a floor and NN
    without. ``failed`` is the reasons of NT's certificate, and ``edit(layout, record)``
    changes a record before it is written. ``floored`` names other layouts instead, each
    with that floor and a certificate that proves it."""
    half = models.Types("H", "H", "H", "S")
    plain = shapes.domain("test", half, profile=fakes.DEVICE)
    with_floor = shapes.floored(plain, _floor(types=half, asked_type=dict(ASKED)))
    certificates = {
        "NN": {"passes": True, "reasons": [], "floor_breaches": [], "domain": plain},
        "NT": {"passes": not failed, "reasons": failed, "floor_breaches": [], "domain": with_floor},
        "TN": {"passes": True, "reasons": [], "floor_breaches": [], "domain": with_floor},
    }
    if floored:
        certificates = {layout: dict(certificates["TN"]) for layout in floored}
    for certificate in certificates.values():
        certificate["floor_published"] = None  # both checks of the floor are on record
    library = directory / driver.slug(LABEL)
    library.mkdir(parents=True)
    for layout, certificate in certificates.items():
        record = {"sizes": certificate["domain"], "selection_check": certificate}
        if edit:
            record = json.loads(json.dumps(record))  # each floor its own copy, as on disk
            edit(layout, record)
        (library / f"record_{layout}.json").write_text(json.dumps(record))
    dataset = directory / "rows.tsv"
    dataset.write_text(rows)
    published = {(LABEL, layout): {} for layout in certificates}
    entry = {"bytes": dataset.stat().st_size, "path": str(dataset)}
    return evaluation._disclosure(entry, directory, published, [])["outside_domain"]


def test_a_row_outside_by_a_floor_that_did_not_hold_is_disclosed_as_unverified(tmp_path):
    index = f"m outside [1, {shapes.INDEX_MAX}]"
    held = _disclosed(tmp_path / "held", [])
    assert held["rows"] == 3 and "unverified" not in held
    assert held["reasons"] == {"no kernel: BufferStoreOffsetLimitCheck": 2, index: 1}
    assert held["domain_unknown"] == {"rows": 0, "libraries": []}
    # NT's certificate found its floor not to hold, so its "no kernel" is no fact. What the
    # API rejects is, and so is the same reason of TN, whose floor holds.
    failed = _disclosed(tmp_path / "failed", ["final_test: worst 0.2000 above 0.0500", BREACH])
    assert failed["reasons"] == {
        "unverified: no kernel: BufferStoreOffsetLimitCheck": 1,
        "no kernel: BufferStoreOffsetLimitCheck": 1,
        index: 1,
    }
    assert failed["unverified"] == {
        "rows": 1,
        "floors": [{"type": LABEL, "layout": "NT", "reasons": [BREACH]}],
    }
    for name in set(held) - {"reasons"}:
        assert failed[name] == held[name], name
    assert set(failed) == {*held, "unverified"}


# --- the epilogue beside a raised least size --------------------------------------------------


def _limits(monkeypatch, domain, stratum):
    """``(low, high)`` of the proposals ``boundary_strata`` makes for one stratum."""
    seen = {}

    def capture(sampler, count, low, high, domain, name, adjust=None):
        seen[name] = (list(low), list(high))
        return []

    with monkeypatch.context() as patch:
        patch.setattr(shapes, "_sample", capture)
        shapes.boundary_strata(3, 8, domain, excluded={})
    return seen.get(stratum)


def test_the_epilogue_is_proposed_up_to_what_k_of_zero_admits(monkeypatch):
    """Beside the raised N of 2, (m, 2, 1, 1) holds 9m + 1 bytes and (m, 2, 0, 1) holds 8m,
    so the epilogue ends at 4,096 of 32 KiB, past the 3,640 of the least positive size."""
    plain, domain = _pair("reads, 32 KiB")
    least = {"m": 1, "n": 2, "k": 1, "batch": 1}
    assert shapes._upper(domain, least, "m", 32768) == 3640
    ceiling = domain["box"]["n"][1]  # of N, below the 8,192 that K = 0 admits beside M = 1
    assert ceiling == plain["box"]["n"][1] < 8192
    assert _limits(monkeypatch, domain, shapes.EPILOGUE_ONLY) == (
        [1, 2, 1, 1],
        [4096, ceiling, 1, 80],
    )
    assert shapes.outside_reason({"m": 4096, "n": 2, "k": 0, "batch": 1}, domain) is None
    assert shapes.outside_reason({"m": 4097, "n": 2, "k": 0, "batch": 1}, domain)
    # Under a cap of 10,000 elements the least positive size ends at 3,332.
    capped = _pair("reads, 32 KiB, capped")[1]
    assert shapes._upper(capped, least, "m", 32768) == 3332
    assert _limits(monkeypatch, capped, shapes.EPILOGUE_ONLY)[1][0] == 4096
    # A domain without a floor has the limits of its least positive size.
    unit, high = _limits(monkeypatch, plain, shapes.EPILOGUE_ONLY)
    assert unit == [1, 1, 1, 1] and high == [6553, ceiling, 1, 80]
    assert high == [
        shapes._upper(plain, dict.fromkeys(shapes.AXES, 1), axis, top)
        for axis, top in zip(shapes.AXES, (32768, 32768, 1, 80))
    ]


def test_epilogue_draws_reach_past_the_least_positive_size():
    """Under a cap of nine elements, (m, 2, 1, 1) has 3m + 2 of them and ends at M = 2, and
    (m, 2, 0, 1) has 2m and ends at 4. Every epilogue of the domain is drawn, those of M = 3
    and 4 among them."""
    domain = shapes.capped(_domain(_floor()), max_elements=9)
    assert shapes._upper(domain, {"m": 1, "n": 2, "k": 1, "batch": 1}, "m", 32768) == 2
    excluded = {}
    sample = shapes.boundary_strata(3, 512, domain, excluded=excluded)
    epilogue = {shapes.key(s) for s in sample if s["stratum"] == shapes.EPILOGUE_ONLY}
    assert shapes.EPILOGUE_ONLY not in excluded
    assert {(3, 2, 0, 1), (4, 2, 0, 1), (3, 3, 0, 1)} <= epilogue
    assert epilogue == {
        (m, n, 0, batch)
        for m in range(1, 5)
        for n in range(2, 5)
        for batch in range(1, 4)
        if m * n * batch <= 9
    }


def test_a_domain_whose_only_sizes_are_epilogues_is_not_empty():
    """With both reads raised to 2 under five elements, (2, 2, 1, 1) needs eight and
    (2, 2, 0, 1) four. The capped domain without the floor takes the epilogue and so does
    the floor."""
    plain = shapes.capped(_domain(), max_elements=5)
    domain = shapes.capped(_domain(_floor(BOTH)), max_elements=5)
    only = {"m": 2, "n": 2, "k": 0, "batch": 1}
    assert shapes.unfloored(domain) == plain
    assert shapes.outside_reason(only, plain) is None
    assert shapes.outside_reason(only, domain) is None
    assert shapes.outside_reason(dict(only, k=1), domain) == "exceeds the max_elements cap"
    # The invariant over every size up to three on each side, K = 0 among them.
    floor = domain[shapes.FLOOR]
    inside = []
    for size in itertools.product(range(4), range(4), range(4), range(3)):
        shape = dict(zip(shapes.AXES, size))
        base = shapes.outside_reason(shape, plain)
        refused = shapes.no_kernel_reason(shape, floor) if base is None else None
        expected = base or (refused and f"no kernel: {refused}")
        found = shapes.outside_reason(shape, domain)
        assert _lower_bound_apart(found) == _lower_bound_apart(expected), size
        inside += [size] * (found is None)
    assert inside == [(2, 2, 0, 1)]
    # The strata say why they hold nothing, and the epilogue is drawn.
    excluded = {}
    sample = shapes.boundary_strata(5, 4, domain, excluded=excluded)
    assert [(shapes.key(s), s["stratum"]) for s in sample] == [((2, 2, 0, 1), shapes.EPILOGUE_ONLY)]
    assert shapes.EPILOGUE_ONLY not in excluded and {"prime", "unaligned", "long_k"} <= set(
        excluded
    )
    # Without caps too. 16 bytes hold the epilogue of the least size, 19 its K = 1.
    tiny = _domain(_floor(BOTH), budget=16)
    assert (
        shapes.outside_reason(only, tiny) is None
        and shapes.outside_reason(only, _domain(budget=16)) is None
    )
    assert (
        shapes.outside_reason(dict(only, k=1), tiny) == "packed operands exceed the memory budget"
    )
    with pytest.raises(ValueError, match="leaves no size in the domain"):
        _domain(_floor(BOTH), budget=15)


# --- the proposals of the log-uniform draw beside a raised least size -------------------------


def test_the_log_uniform_draw_proposes_what_the_raised_least_sizes_can_reach(monkeypatch):
    """A product cap of 63 beside a least N of 32 leaves (1, N, 1, 1), N from 32 to 63, which
    is 32 sizes. Proposals up to the ceilings of the box (63 on every axis) would find few."""
    domain = shapes.capped(_domain(_floor({B: 32})), max_mnk=63)
    assert [domain["box"][axis] for axis in shapes.AXES] == [[1, 63], [32, 63], [1, 63], [1, 63]]
    sample = shapes.sobol(32, 7, domain)
    assert {shapes.key(s) for s in sample} <= {(1, n, 1, 1) for n in range(32, 64)}
    assert len(sample) > 16 and all(shapes.outside_reason(s, domain) is None for s in sample)
    every = {shapes.key(s) for s in shapes.sobol(2048, 7, domain)}
    assert every == {(1, n, 1, 1) for n in range(32, 64)}
    # The limits are those of each axis beside the least sizes; the box is not narrowed.
    # The draw makes one call for every part of the batch marginal, the largest batch
    # counts first and the single GEMMs last.
    seen = {}

    def capture(sampler, count, low, high, domain, name, adjust=None):
        seen.setdefault(name, []).append((list(low), list(high)))
        return []

    monkeypatch.setattr(shapes, "_sample", capture)
    shapes.sobol(32, 7, domain)
    # Beside a least N of 32 the cap holds no batch above 1, so every draw is a single GEMM.
    assert seen["sobol"] == [([1, 32, 1, 1], [1, 63, 1, 1])]
    # Without a floor the single GEMMs are proposed over the box, as the box states it. A
    # batched part is proposed over what its least batch count leaves of the box, and its
    # batch counts over whole cells in log space (half a count beyond each end).
    plain = shapes.capped(_domain(), max_mnk=63)
    shapes.sobol(32, 7, plain, stratum="plain")
    assert seen["plain"] == [
        ([1, 1, 1, 8.5], [7, 7, 7, 63.5]),
        ([1, 1, 1, 1.5], [31, 31, 31, 8.5]),
        ([1, 1, 1, 1], [63, 63, 63, 1]),
    ]
    # At 16 GiB the proposals of M beside N of 2 end at the store offset of D, not at the
    # ceiling of the box; a size above them and inside the box is one the floor refuses.
    plain, domain = _pair("reads, 16 GiB")
    shapes.sobol(32, 7, domain, stratum="reads")
    low, high = seen["reads"][-1]
    corner = {"m": 1, "n": 2, "k": 1, "batch": 1}
    top = shapes._upper(domain, corner, "batch", domain["box"]["batch"][1])
    assert low == [1, 2, 1, 1] and high[0] == (0xFFFFF000 - 1) // 8 < domain["box"]["m"][1]
    assert high == [
        shapes._upper(domain, corner, axis, domain["box"][axis][1]) for axis in "mnk"
    ] + [1]
    for axis, limit in zip(shapes.AXES, [*high[:3], top]):
        if limit < domain["box"][axis][1]:
            assert shapes.outside_reason(dict(corner, **{axis: limit + 1}), domain)
    # The batched parts lie one after another from 2 up to where the batch count ends beside
    # the least sizes, and each ends where its axes do beside its own least batch count.
    batched = seen["reads"][:-1]
    assert [low[3] for low, _ in batched] == [131072.5, 1024.5, 64.5, 8.5, 1.5]
    assert [high[3] for _, high in batched] == [top + 0.5, 131072.5, 1024.5, 64.5, 8.5]
    for low, high in batched:
        least = dict(corner, batch=int(low[3] + 0.5))
        assert low[:3] == [1, 2, 1] and high[:3] == [
            shapes._upper(domain, least, axis, domain["box"][axis][1]) for axis in "mnk"
        ]
    # A batch above 131,072 leaves K less than a single GEMM has.
    assert batched[0][1][2] < seen["reads"][-1][1][2]


def test_a_domain_with_no_positive_size_draws_no_log_uniform_size():
    domain = shapes.capped(_domain(_floor(BOTH)), max_elements=5)
    assert shapes.outside_reason({"m": 2, "n": 2, "k": 1, "batch": 1}, domain)
    assert shapes.sobol(32, 5, domain) == []
    # The same caps on the domain without the floor leave positive sizes, which are drawn.
    plain = shapes.capped(_domain(), max_elements=5)
    assert {shapes.key(s) for s in shapes.sobol(32, 5, plain)} <= {
        (1, 1, 1, 1),
        (2, 1, 1, 1),
        (1, 2, 1, 1),
        (1, 1, 2, 1),
    }


# --- the primes beside a least size of two ----------------------------------------------------


def _primes(domain, excluded, count=32):
    sample = shapes.boundary_strata(3, count, domain, excluded=excluded)
    return [shapes.key(s) for s in sample if s["stratum"] == "prime"]


def test_a_least_size_of_two_leaves_the_primes_their_common_ceiling():
    """Two 4-bit operands, both least reads 2, 256 KiB and a product cap of 65,536. A least
    size of 2 takes no prime from a side, so the three sides range over what the memory
    holds (228) as they do without the floor, and the stratum is the one of the domain
    without it. Ranges past that ceiling (16,383 beside the least sizes) would fit the cap
    in too few proposals."""
    types = _types("F4", "F4")
    plain = shapes.capped(_domain(types=types, budget=256 << 10), max_mnk=65536)
    floored = _domain(_floor(BOTH, types=types), types=types, budget=256 << 10)
    domain = shapes.capped(floored, max_mnk=65536)
    assert [domain["box"][axis][0] for axis in shapes.AXES] == [2, 2, 1, 1]
    corner = {"m": 2, "n": 2, "k": 2, "batch": 1}
    assert shapes._upper(domain, corner, "m", 16383) == 16383
    fitting = [k for k in range(2, 229) if shapes._is_prime(k)]
    assert len(fitting) == 49 and all(
        shapes.outside_reason(dict(corner, k=k), domain) is None for k in fitting
    )
    before, after = {}, {}
    old, new = _primes(plain, before), _primes(domain, after)
    assert "prime" not in after and "prime" not in before
    # Size for size the stratum of the domain without the floor, its 32 triples, all
    # distinct. Count and ends are stated, so a draw cut short in both alike does not pass.
    assert new == old and len(new) == len(set(new)) == 32
    assert new[0] == (2, 19, 73, 1) and new[-1] == (5, 3, 19, 1)
    assert all(m * n * k <= 65536 for m, n, k, _ in new)
    assert all(shapes._is_prime(value) and value <= 228 for size in new for value in size[:3])
    assert all(shapes.outside_reason(dict(zip(shapes.AXES, size)), domain) is None for size in new)
    # Where the stratum of the domain without the floor runs out of proposals, or cannot
    # hold its least size, so does this one, by the same name and for the same reason.
    for cap in (8, 7):
        before, after = {}, {}
        assert _primes(shapes.capped(floored, max_mnk=cap), after) == []
        assert (
            _primes(shapes.capped(_domain(types=types, budget=256 << 10), max_mnk=cap), before)
            == []
        )
        assert after["prime"] == before["prime"]
    assert before["prime"] == "exceeds the max_mnk cap"


def test_a_least_size_above_two_draws_its_primes_past_the_common_ceiling():
    """With a least N of 32 beside a least M of 2 and 20,480 bytes, the common ceiling is 61. M
    and K keep it; the primes of N start at 37 and run past it, to where N ends beside M and K
    of 2."""
    domain = _domain(_floor({A: 2, B: 32}), budget=20480)
    assert [domain["box"][axis][0] for axis in shapes.AXES] == [2, 32, 1, 1]
    excluded = {}
    primes = _primes(domain, excluded)
    assert "prime" not in excluded and len(primes) > 16
    assert all(shapes._is_prime(value) for size in primes for value in size[:3])
    assert max(max(m, k) for m, n, k, _ in primes) <= 61
    assert min(n for _, n, _, _ in primes) >= 37 and max(n for _, n, _, _ in primes) > 61


def test_primes_beside_a_least_size_above_two_are_drawn_to_fit_together(monkeypatch):
    """Two 4-bit operands, both least reads 4, 256 KiB and a product cap of 65,536. M and N
    alone reach thousands and K the common ceiling of 228. Drawn apart, hardly a triple fits
    the cap. Drawn one after another, each within what the others leave, every proposal
    does, so the stratum is drawn whenever its least triple (5, 5, 2) fits."""
    types = _types("F4", "F4")
    floored = _domain(_floor({A: 4, B: 4}, types=types), types=types, budget=256 << 10)
    domain = shapes.capped(floored, max_mnk=65536)
    assert [domain["box"][axis][0] for axis in shapes.AXES] == [4, 4, 1, 1]
    proposed, real = [], shapes.outside_reason

    def judged(shape, found):
        if shape.get("stratum") == "prime":
            proposed.append((shapes.key(shape), real(shape, found)))
        return real(shape, found)

    excluded = {}
    with monkeypatch.context() as patch:
        patch.setattr(shapes, "outside_reason", judged)
        primes = _primes(domain, excluded)
    # None of the proposals is thrown away. The first 32 are the stratum.
    assert len(proposed) == 32 and not any(reason for _, reason in proposed)
    assert "prime" not in excluded and primes == list(dict.fromkeys(size for size, _ in proposed))
    assert len(primes) > 24 and all(m * n * k <= 65536 for m, n, k, _ in primes)
    assert all(shapes._is_prime(value) for size in primes for value in size[:3])
    assert min(min(m, n) for m, n, _, _ in primes) >= 5
    # M is drawn first, up to where it ends beside the least primes of N and K; K keeps the
    # common ceiling.
    assert max(m for m, _, _, _ in primes) > 228 >= max(k for _, _, k, _ in primes)
    # A cap one triple fits gives that triple; one below it names the stratum, as a stratum
    # that runs out of proposals is named without a floor.
    assert _primes(shapes.capped(floored, max_mnk=50), excluded) == [(5, 5, 2, 1)]
    excluded = {}
    assert _primes(shapes.capped(floored, max_mnk=49), excluded) == []
    assert excluded["prime"] == "prime: only 0 of 32 proposals fit the shape domain"


def test_a_box_that_starts_above_one_without_a_floor_draws_its_primes_as_it_did():
    """The conditional draw is a floor's. A domain handed a box that starts above 1, with no
    floor in it, keeps the independent ranges of its sides and their reasons."""
    domain = shapes.capped(_domain(), max_mnk=16)
    domain["box"]["n"][0] = 4
    assert shapes.FLOOR not in domain
    excluded = {}
    sample = shapes.boundary_strata(3, 4, domain, excluded=excluded)
    # N ranges over [4, 4] beside M and K of 2 (16 elements of product), which holds no prime.
    assert excluded["prime"] == "no prime in [4, 4]"
    assert not [s for s in sample if s["stratum"] == "prime"]
    # The same box of a domain with a floor (N of 4 or more) starts N at the prime 5.
    floored = shapes.capped(_domain(_floor({B: 4})), max_mnk=16)
    assert floored["box"]["n"] == domain["box"]["n"] and shapes.FLOOR in floored
    excluded = {}
    shapes.boundary_strata(3, 4, floored, excluded=excluded)
    assert excluded["prime"] == "prime: only 0 of 4 proposals fit the shape domain"


# --- a failed floor in the challenge ----------------------------------------------------------


def _challenged(directory, monkeypatch, caps=None, found=None, edit=None, **failed):
    """The challenge manifest of a frozen fixture job whose TN and TT libraries have a floor
    (N of 2 or more, or ``found``). ``failed`` holds the reasons of a layout's certificate
    and ``caps`` the challenge's own. ``edit(layout, record)`` changes a record, whose
    domain is then its own copy, before the job is built."""
    half = models.Types("H", "H", "H", "S")
    found = found or _floor(types=half, asked_type=dict(ASKED))
    floored = shapes.domain("gfx1201", half, profile=fakes.DEVICE, floor=found)
    overrides = {}
    for layout in ("TN", "TT"):
        record = fakes.shape_record("gfx1201")
        domain = copy.deepcopy(floored) if edit else floored
        record["sizes"].update(domain)
        reasons = failed.get(layout, [])
        record["selection_check"] = dict(
            domain=domain,
            passes=not reasons,
            reasons=reasons,
            floor_breaches=[],
            floor_published=None,
        )
        if edit:
            edit(layout, record)
        overrides[("a", layout)] = record
    fakes.install(monkeypatch, overrides=overrides)
    driver.build_all("gfx1201", directory, progress=lambda _: None)
    return challenge.draw(directory, **(caps or {}))["manifest"]


def _infeasible(manifest, pair):
    """``{stratum or tiny value: reason}`` of what a pair's challenge could not draw."""
    return {
        name: reason
        for entry in manifest["strata"][pair].values()
        for name, reason in entry.get("infeasible", {}).items()
    }


def test_a_challenge_marks_what_a_failed_floor_leaves_out_as_unverified(tmp_path, monkeypatch):
    """A verified freeze can hold a library whose certificate failed on its floor. What the
    challenge could not draw for want of a kernel is then no fact, and the manifest says so."""
    rule = "no kernel: LeadingFree1SizesGreaterOrEqual 2"
    drift = "size domain: the floor was asked of Cijk_Bias; the library is published as Cijk"
    held = _challenged(tmp_path / "held", monkeypatch)
    assert "unverified_floors" not in held
    assert _infeasible(held, "a TT")["tiny_n = 1"] == rule
    other = "final_test: worst 0.2000 above 0.0500"
    failed = _challenged(tmp_path / "failed", monkeypatch, TT=[other, drift])
    assert failed["unverified_floors"] == {"a TT": [drift]}
    before, after = _infeasible(held, "a TT"), _infeasible(failed, "a TT")
    assert after["tiny_n = 1"] == f"unverified: {rule}"
    # Every reason of a kernel is marked, and no other. What a cap excludes is a fact.
    assert set(after) == set(before)
    for name, reason in before.items():
        marked = f"unverified: {reason}" if reason.startswith("no kernel: ") else reason
        assert after[name] == marked, name
    assert any(not reason.startswith("no kernel: ") for reason in before.values())
    # TN's floor holds, so its report is the one of the job without a failure.
    assert failed["strata"]["a TN"] == held["strata"]["a TN"]
    assert _infeasible(failed, "a TN")["tiny_n = 1"] == rule
    # A certificate that cannot be read verifies nothing.
    assert challenge.floor_failures({"selection_check": {"reasons": [None]}}) == [
        "size domain: the selection check cannot be read (AttributeError)"
    ]
    assert challenge.floor_failures({"selection_check": {"passes": True, "reasons": []}}) == []


# --- a floor's status in the evaluation, read with its domain ---------------------------------


def test_the_disclosure_reads_a_floors_status_with_its_domain(tmp_path, monkeypatch):
    """One read of each record gives the domain and what the certificate found of its floor.
    A record that cannot be read a second time is not taken for a floor that holds."""
    reads, real = collections.Counter(), Path.read_text

    def read(self, *arguments, **named):
        reads[self.name] += 1
        if self.name == "record_NT.json" and reads[self.name] > 1:
            raise OSError("the record cannot be read a second time")
        return real(self, *arguments, **named)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", read)
        failed = _disclosed(tmp_path / "failed", [BREACH])
    records = {name: count for name, count in reads.items() if name.startswith("record_")}
    assert records == {"record_NN.json": 1, "record_NT.json": 1, "record_TN.json": 1}
    marked = "unverified: no kernel: BufferStoreOffsetLimitCheck"
    assert failed["reasons"][marked] == 1
    assert failed["unverified"]["floors"] == [{"type": LABEL, "layout": "NT", "reasons": [BREACH]}]
    # A certificate that cannot be read verifies nothing. Its floor is unverified, and says so.
    unread = _disclosed(tmp_path / "unreadable", [None])
    assert unread["reasons"][marked] == 1
    assert unread["unverified"]["floors"] == [
        {
            "type": LABEL,
            "layout": "NT",
            "reasons": ["size domain: the selection check cannot be read (AttributeError)"],
        }
    ]
    # Domains that come without what their read said of the floors leave every floor
    # unverified, NT's and TN's.
    domains = evaluation._domains
    monkeypatch.setattr(evaluation, "_domains", lambda root, pairs: dict(domains(root, pairs)))
    apart = _disclosed(tmp_path / "apart", [])
    assert apart["reasons"] == {marked: 2, f"m outside [1, {shapes.INDEX_MAX}]": 1}
    assert apart["unverified"] == {
        "rows": 2,
        "floors": [
            {"type": LABEL, "layout": layout, "reasons": [evaluation.UNREAD]}
            for layout in ("NT", "TN")
        ],
    }


def test_a_stratum_only_the_floor_keeps_out_has_the_floors_reason(tmp_path, monkeypatch):
    """Under a product cap of 12,288 beside a least N of 2, the long-K stratum starts at
    (1, 2, 8192, 1), over the cap, while (1, 1, 8192, 1) fits the domain without the floor.
    The cap does not keep the stratum out, the floor does. A failed floor then answers for
    it, unverified, like for every size it leaves out."""
    caps = {"max_mnk": 12288, "max_elements": 1 << 30}
    rule = "no kernel: LeadingFree1SizesGreaterOrEqual 2"
    plain, domain = shapes.capped(_domain(), **caps), shapes.capped(_domain(_floor()), **caps)
    start = {"m": 1, "n": 1, "k": 8192, "batch": 1}
    assert shapes.outside_reason(start, plain) is None
    assert shapes.outside_reason(dict(start, n=2), domain) == "exceeds the max_mnk cap"
    before, after = {}, {}
    old = shapes.boundary_strata(3, 4, plain, excluded=before)
    new = shapes.boundary_strata(3, 4, domain, excluded=after)
    assert "long_k" in {s["stratum"] for s in old} and "long_k" not in before
    assert "long_k" not in {s["stratum"] for s in new}
    # The floor alone keeps out the stratum and the tiny N below its least size.
    assert set(after) - set(before) == {"long_k", "tiny_n = 1"}
    assert after["long_k"] == after["tiny_n = 1"] == rule
    # A stratum the domain without the floor cannot hold either keeps the cap's reason.
    assert after["skinny_m"] == before["skinny_m"] == "exceeds the max_mnk cap"
    # In the challenge of a frozen job it is established where the floor holds, unverified
    # where its certificate found it not to.
    drift = "size domain: the floor was asked of Cijk_Bias; the library is published as Cijk"
    held = _challenged(tmp_path / "held", monkeypatch, caps=caps)
    failed = _challenged(tmp_path / "failed", monkeypatch, caps=caps, TT=[drift])
    assert _infeasible(held, "a TT")["long_k"] == rule
    assert _infeasible(failed, "a TT")["long_k"] == f"unverified: {rule}"
    assert _infeasible(failed, "a TN")["long_k"] == rule
    assert _infeasible(failed, "a TT")["skinny_m"] == "exceeds the max_mnk cap"
    assert "long_k" not in _infeasible(failed, "a NN")
    assert failed["unverified_floors"] == {"a TT": [drift]}


def test_a_cap_on_the_first_tiny_value_left_is_said_from_that_value_up(tmp_path, monkeypatch):
    """A least N of 4 under a product cap of 12,288. The tiny N of 1 to 3 fit the domain
    without the floor ((64, 3, 64, 1) is at the cap), so the floor alone leaves them out. 4,
    the first value left, is over the cap. The cap is then said of N of 4 and more, as it
    is without the floor, and not of the stratum, since of the three below it is no fact."""
    caps = {"max_mnk": 12288, "max_elements": 1 << 30}
    rule, cap = "no kernel: LeadingFree1SizesGreaterOrEqual 4", "exceeds the max_mnk cap"
    plain = shapes.capped(_domain(), **caps)
    domain = shapes.capped(_domain(_floor({B: 4})), **caps)
    assert domain["box"]["n"][0] == 4
    size = {"m": 64, "n": 1, "k": 64, "batch": 1}
    tiny = (1, 2, 3, 4)
    assert [shapes.outside_reason(dict(size, n=n), plain) for n in tiny] == [None] * 3 + [cap]
    assert [shapes.outside_reason(dict(size, n=n), domain) for n in tiny] == [rule] * 3 + [cap]

    def named(excluded, stratum="tiny_n"):
        return {name: why for name, why in excluded.items() if name.startswith(stratum)}

    def drawn(sample, stratum):
        return [shapes.key(s) for s in sample if s["stratum"] == stratum]

    before, after = {}, {}
    old = shapes.boundary_strata(3, 4, plain, excluded=before)
    new = shapes.boundary_strata(3, 4, domain, excluded=after)
    assert sorted(n for _, n, _, _ in drawn(old, "tiny_n")) == [1, 2, 3]
    assert named(before) == {"tiny_n >= 4": cap} and drawn(new, "tiny_n") == []
    assert named(after) == {
        "tiny_n = 1": rule,
        "tiny_n = 2": rule,
        "tiny_n = 3": rule,
        "tiny_n >= 4": cap,
    }
    # M has no least size above 1, so its stratum is the one of the domain without the floor.
    assert named(after, "tiny_m") == named(before, "tiny_m") == {"tiny_m >= 4": cap}
    assert drawn(new, "tiny_m") == drawn(old, "tiny_m") and len(drawn(new, "tiny_m")) == 3
    # A value below a higher least size that is over the cap says so itself; the cap on the
    # first value left starts there.
    excluded, rule8 = {}, "no kernel: LeadingFree1SizesGreaterOrEqual 8"
    shapes.boundary_strata(3, 4, shapes.capped(_domain(_floor({B: 8})), **caps), excluded=excluded)
    assert named(excluded) == {
        "tiny_n = 1": rule8,
        "tiny_n = 2": rule8,
        "tiny_n = 3": rule8,
        "tiny_n = 4": cap,
        "tiny_n = 5": cap,
        "tiny_n = 7": cap,
        "tiny_n >= 8": cap,
    }
    # With both least sizes raised, each stratum names its own tail.
    excluded = {}
    both = shapes.capped(_domain(_floor({A: 4, B: 4})), **caps)
    shapes.boundary_strata(3, 4, both, excluded=excluded)
    assert excluded["tiny_m >= 4"] == excluded["tiny_n >= 4"] == cap
    assert "tiny_m" not in excluded and "tiny_n" not in excluded
    assert excluded["tiny_m = 3"] == "no kernel: LeadingFree0SizesGreaterOrEqual 4"
    # A box that starts above 1 without a floor names the stratum itself, not its tail.
    boxed = shapes.capped(_domain(), **caps)
    boxed["box"]["n"][0] = 4
    excluded = {}
    shapes.boundary_strata(3, 4, boxed, excluded=excluded)
    assert named(excluded) == {
        "tiny_n = 1": "n outside [4, 12288]",
        "tiny_n = 2": "n outside [4, 12288]",
        "tiny_n = 3": "n outside [4, 12288]",
        "tiny_n": cap,
    }
    # In the challenge of a frozen job the cap is a fact of N of 4 and more for every
    # library; what the floor leaves out below is one only where the floor holds (TN).
    drift = "size domain: the floor was asked of Cijk_Bias; the library is published as Cijk"
    found = _floor({B: 4}, types=models.Types("H", "H", "H", "S"), asked_type=dict(ASKED))
    manifest = _challenged(tmp_path, monkeypatch, caps=caps, found=found, TT=[drift])
    assert named(_infeasible(manifest, "a NN")) == {"tiny_n >= 4": cap}
    assert named(_infeasible(manifest, "a TN")) == named(after)
    assert named(_infeasible(manifest, "a TT")) == {
        "tiny_n = 1": f"unverified: {rule}",
        "tiny_n = 2": f"unverified: {rule}",
        "tiny_n = 3": f"unverified: {rule}",
        "tiny_n >= 4": cap,
    }


def test_a_floor_whose_certificate_gives_no_verdict_is_disclosed_as_unverified(tmp_path):
    """The typed floor stays in the sizes and the certificate is gone, or holds only its
    domain. No list of failures is read, and none is no verdict."""
    marked = "unverified: no kernel: BufferStoreOffsetLimitCheck"

    def gone(layout, record):
        if layout == "NT":
            del record["selection_check"]

    def bare(layout, record):
        if layout == "NT":
            record["selection_check"] = {"domain": record["selection_check"]["domain"]}

    for name, edit in (("gone", gone), ("bare", bare)):
        found = _disclosed(tmp_path / name, [], edit=edit)
        assert found["reasons"][marked] == 1, name
        assert found["reasons"]["no kernel: BufferStoreOffsetLimitCheck"] == 1  # TN holds
        assert found["unverified"] == {
            "rows": 1,
            "floors": [{"type": LABEL, "layout": "NT", "reasons": [driver.UNVOUCHED_FLOOR]}],
        }


def test_a_sampled_floor_that_is_not_the_certificates_is_disclosed_as_unverified(tmp_path):
    """The asked type is gone from the floor of NT's sampled sizes; its certificate passes
    and holds the typed floor. The disclosure judges rows by the sampled floor, which that
    certificate does not vouch for."""

    def untyped(layout, record):
        if layout == "NT":
            del record["sizes"][shapes.FLOOR]["evidence"]["asked_type"]

    found = _disclosed(tmp_path, [], edit=untyped)
    assert found["reasons"]["unverified: no kernel: BufferStoreOffsetLimitCheck"] == 1
    assert found["reasons"]["no kernel: BufferStoreOffsetLimitCheck"] == 1  # TN holds
    assert found["unverified"] == {
        "rows": 1,
        "floors": [
            {
                "type": LABEL,
                "layout": "NT",
                "reasons": [driver.UNLIKE_FLOORS, driver.UNASKED_FLOOR],
            }
        ],
    }


# --- three records that state no failure and prove no floor ----------------------------------

DRIFT = "the size domain's floor was asked of Cijk_Bias; the library is published as Cijk"
NAMED = {"asked_of": "Cijk_Bias", "published_as": "Cijk", "differs": ["UseBias"], "drift": DRIFT}


def _drifted(layout, record, where="NT"):
    """A drift on record whose reason is gone from the certificate that failed on it."""
    if layout == where:
        record["selection_check"].update(passes=False, reasons=[], floor_published=dict(NAMED))


def _undomained(layout, record, where="NT"):
    """A certificate without its domain, beside sizes that hold the floor."""
    if layout == where:
        del record["selection_check"]["domain"]


def _untyped(layout, record, where="NT"):
    """``true`` for the type the floor was asked of, in both recorded copies."""
    if layout == where:
        for holder in (record["sizes"], record["selection_check"]["domain"]):
            holder[shapes.FLOOR]["evidence"]["asked_type"] = True


UNPROVED = {
    "a drift without its reason": (_drifted, [f"size domain: {DRIFT}"]),
    "no certified domain": (_undomained, [driver.UNLIKE_FLOORS]),
    "true for the asked type": (_untyped, [driver.UNASKED_FLOOR]),
}


@pytest.mark.parametrize("name", UNPROVED)
def test_a_floor_that_is_not_proved_is_disclosed_as_unverified(tmp_path, name):
    """Each record keeps a certificate with a verdict, both check results and typed floors
    that agree where both are there, and lists no failure of the size domain in its
    reasons. None proves its floor, so the disclosure marks NT's row, and says why."""
    edit, reasons = UNPROVED[name]
    found = _disclosed(tmp_path, [], edit=edit)
    assert found["reasons"]["unverified: no kernel: BufferStoreOffsetLimitCheck"] == 1
    assert found["reasons"]["no kernel: BufferStoreOffsetLimitCheck"] == 1  # TN holds
    assert found["unverified"] == {
        "rows": 1,
        "floors": [{"type": LABEL, "layout": "NT", "reasons": reasons}],
    }


@pytest.mark.parametrize("name", ["a drift without its reason", "true for the asked type"])
def test_a_challenge_marks_what_a_floor_that_is_not_proved_leaves_out(tmp_path, monkeypatch, name):
    """The same records in the challenge of a frozen job. What TT's floor leaves out is no
    fact, and the manifest says why; TN's, whose floor is proved, is one."""
    edit, reasons = UNPROVED[name]
    rule = "no kernel: LeadingFree1SizesGreaterOrEqual 2"
    manifest = _challenged(
        tmp_path, monkeypatch, edit=lambda layout, record: edit(layout, record, where="TT")
    )
    assert manifest["unverified_floors"] == {"a TT": reasons}
    assert _infeasible(manifest, "a TT")["tiny_n = 1"] == f"unverified: {rule}"
    assert _infeasible(manifest, "a TN")["tiny_n = 1"] == rule


def test_a_challenge_draws_nothing_for_a_certificate_without_its_domain(tmp_path, monkeypatch):
    """The challenge draws from the certificate's domain. Without it there is no library
    record to draw for, and it says so instead of taking the sampled floor for verified."""
    with pytest.raises(challenge.ChallengeError, match="a TT: incomplete or invalid recorded"):
        _challenged(
            tmp_path,
            monkeypatch,
            edit=lambda layout, record: _undomained(layout, record, where="TT"),
        )


# --- a floor's exclusion beside a library that was not read ------------------------------------

# Rows that name a type and no layout. Each matches every library of the type.
BY_TYPE = (
    "type\tm\tn\tk\tbatch\n"
    "f8->b8/f32\t64\t1\t64\t1\n"  # N below the least size of the floors, so no kernel
    "f8->b8/f32\t64\t64\t64\t1\n"  # inside
    "f8->b8/f32\t5000000000\t8\t8\t1\n"  # M above the index limit
)


@pytest.mark.parametrize("sizes", [None, []], ids=["null", "a list"])
def test_a_floors_exclusion_is_no_fact_beside_a_matching_library_that_was_not_read(tmp_path, sizes):
    """Two libraries of one type, TN and TT, each have a floor its certificate proves (N of
    2 or more). (64, 1, 64, 1) is outside both, and so it is disclosed. With TT's sizes no
    object, its record states no domain. The row is then outside TN alone, by a floor, and
    may have a kernel in TT. It is disclosed as unverified with the library that was not
    read, and counted among the rows of an unknown domain. What the limits of the API
    exclude stays as it is."""
    rule = "no kernel: LeadingFree1SizesGreaterOrEqual 2"
    index = f"m outside [1, {shapes.INDEX_MAX}]"
    both = _disclosed(tmp_path / "both", [], rows=BY_TYPE, floored=("TN", "TT"))
    assert both["rows"] == 2 and both["reasons"] == {rule: 1, index: 1}
    assert both["domain_unknown"] == {"rows": 0, "libraries": []} and "unverified" not in both

    def unread(layout, record):
        if layout == "TT":
            record["sizes"] = sizes

    found = _disclosed(tmp_path / "one", [], edit=unread, rows=BY_TYPE, floored=("TN", "TT"))
    assert found["rows"] == 2 and found["reasons"] == {f"unverified: {rule}": 1, index: 1}
    reason = evaluation.WITHOUT_DOMAIN.format(LABEL, "TT")
    assert found["unverified"] == {
        "rows": 1,
        "floors": [{"type": LABEL, "layout": "TT", "reasons": [reason]}],
    }
    # Neither the row the floor leaves out nor the row inside TN is known of TT.
    assert found["domain_unknown"] == {"rows": 2, "libraries": [f"{LABEL} TT"]}
    assert reason.startswith("size domain: ") and f"{LABEL} TT" in reason

    # With a floor that failed beside it, both libraries are named, the failed one with its
    # reasons.
    def failed(layout, record):
        unread(layout, record)
        if layout == "TN":
            record["selection_check"].update(passes=False, reasons=[BREACH])

    worse = _disclosed(tmp_path / "worse", [], edit=failed, rows=BY_TYPE, floored=("TN", "TT"))
    assert (
        worse["reasons"] == found["reasons"] and worse["domain_unknown"] == found["domain_unknown"]
    )
    assert worse["unverified"] == {
        "rows": 1,
        "floors": [
            {"type": LABEL, "layout": "TN", "reasons": [BREACH]},
            {"type": LABEL, "layout": "TT", "reasons": [reason]},
        ],
    }


# --- a least size left in sizes that lost their floor ------------------------------------------

# Rows that name their layout, N = 1 for each of the three libraries and one past the API.
LEAST = (
    "type\ttranspose\tm\tn\tk\tbatch\n"
    "f8->b8/f32\tNT\t64\t1\t64\t1\n"
    "f8->b8/f32\tTN\t64\t1\t64\t1\n"
    "f8->b8/f32\tNN\t64\t1\t64\t1\n"  # a library without a floor takes it
    "f8->b8/f32\tNT\t5000000000\t8\t8\t1\n"  # M above the index limit
)


@pytest.mark.parametrize("gone", ["no floor", "null"])
def test_a_least_size_left_in_sizes_without_their_floor_is_disclosed_as_unverified(tmp_path, gone):
    """NT's sizes lost their floor and kept, in their box, the least N of 2 it raised; the
    certificate still holds the floor. Every other reader calls that floor unverified, and
    the disclosure, which reads those sizes, says the same of a row with N = 1. It is outside
    by a least size only a floor raises, so it is marked, with the library's reasons. What
    the limits of the API exclude, and what TN's proved floor leaves out, stay facts."""

    def lost(layout, record):
        if layout == "NT" and gone == "null":
            record["sizes"][shapes.FLOOR] = None
        elif layout == "NT":
            del record["sizes"][shapes.FLOOR]

    found = _disclosed(tmp_path, [], edit=lost, rows=LEAST)
    half = models.Types("H", "H", "H", "S")
    ceiling = shapes.domain("test", half, profile=fakes.DEVICE)["box"]["n"][1]
    rule = "no kernel: LeadingFree1SizesGreaterOrEqual 2"
    assert found["reasons"] == {
        f"unverified: n outside [2, {ceiling}]": 1,
        rule: 1,
        f"m outside [1, {shapes.INDEX_MAX}]": 1,
    }
    reasons = [driver.UNLIKE_FLOORS] + ([driver.UNASKED_FLOOR] if gone == "null" else [])
    assert found["unverified"] == {
        "rows": 1,
        "floors": [{"type": LABEL, "layout": "NT", "reasons": reasons}],
    }
    assert found["rows"] == 3 and found["domain_unknown"] == {"rows": 0, "libraries": []}
