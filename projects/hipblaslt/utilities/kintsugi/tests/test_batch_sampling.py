# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The batch count as a sampling axis: its buckets, the marginal of the Sobol draws, the batch
strata and the batch part of a regime."""

import collections
import math

import numpy as np
import pytest
from kintsugi.advisor import models
from kintsugi.advisor.zeroshot import shapes, synth

BUCKETS = ("1", "2-8", "9-64", "65-1024", "above 1024")
TYPICAL = 1 << 17


def _domain(budget=16 << 30, cus=256):
    profile = {"N_CU": cus, "totalGlobalMem": budget}
    return shapes.domain("test", models.Types("H", "H", "H", "S"), profile=profile)


def _strata(domain, count=32, seed=3):
    """``(sizes by stratum, excluded)`` of the boundary strata of a domain."""
    excluded, by_name = {}, collections.defaultdict(list)
    for shape in shapes.boundary_strata(seed, count, domain, excluded=excluded):
        by_name[shape["stratum"]].append(shape)
    return by_name, excluded


def _buckets(sizes):
    counts = collections.Counter(shapes.batch_bucket(s["batch"]) for s in sizes)
    return [counts[name] for name in BUCKETS]


def _tiles(shape):
    return math.ceil(shape["m"] / 128) * math.ceil(shape["n"] / 128)


@pytest.fixture(autouse=True)
def _no_override(monkeypatch):
    monkeypatch.delenv(shapes.MEMORY_SETTING, raising=False)


# --- the buckets ------------------------------------------------------------------------------


def test_a_batch_count_has_one_of_five_buckets():
    assert shapes.BATCH_BUCKETS == BUCKETS
    edges = {
        1: "1",
        2: "2-8",
        8: "2-8",
        9: "9-64",
        64: "9-64",
        65: "65-1024",
        1024: "65-1024",
        1025: "above 1024",
        98666: "above 1024",
        shapes.BATCH_MAX: "above 1024",
    }
    for batch, name in edges.items():
        assert shapes.batch_bucket(batch) == name
    assert shapes.batch_bucket(np.int64(64)) == "9-64"
    # The buckets follow one another without a gap.
    names = [shapes.batch_bucket(batch) for batch in range(1, 3000)]
    assert names == sorted(names, key=BUCKETS.index) and set(names) == set(BUCKETS)
    for junk in (0, -3):
        with pytest.raises(ValueError, match="at least 1"):
            shapes.batch_bucket(junk)
    with pytest.raises(TypeError):
        shapes.batch_bucket(2.5)


def test_a_regime_names_the_batch_bucket_of_its_size():
    shape = {"m": 256, "n": 256, "k": 256, "bytes": 1 << 20, "cus": 256}
    for batch in (1, 2, 8, 9, 64, 65, 1024, 1025, 98666):
        name = shapes.regime(dict(shape, batch=batch), 300.0)
        assert name.split("/")[2] == shapes.batch_bucket(batch)
    # Four tiles of 128 fill 256 compute units from a batch of 64 on.
    assert shapes.regime(dict(shape, batch=63), 300.0).endswith("/9-64/starved")
    assert shapes.regime(dict(shape, batch=64), 300.0).endswith("/9-64/saturated")


# --- the marginal of the Sobol draws ----------------------------------------------------------


def test_the_marginal_has_a_single_share_a_log_uniform_middle_and_a_thin_tail():
    # The typical range holds the batch counts applications use, up to at least 2^17.
    assert shapes.BATCH_TYPICAL_MAX >= TYPICAL and shapes.BATCH_EDGES == (1, 8, 64, 1024)
    assert 0.25 <= shapes.BATCH_SINGLE_SHARE <= 0.75 and 0 < shapes.BATCH_EXTREME_SHARE <= 1 / 16
    parts = shapes.batch_parts(1, shapes.BATCH_MAX)
    assert [(low, high) for low, high, _ in parts] == [
        (1, 1),
        (2, 8),
        (9, 64),
        (65, 1024),
        (1025, shapes.BATCH_TYPICAL_MAX),
        (shapes.BATCH_TYPICAL_MAX + 1, shapes.BATCH_MAX),
    ]
    shares = [share for *_, share in parts]
    assert math.isclose(sum(shares), 1.0)
    assert shares[0] == shapes.BATCH_SINGLE_SHARE and shares[-1] == shapes.BATCH_EXTREME_SHARE
    # Log-uniform from 2 to the typical maximum: a part has the share of its whole cells.
    cells = lambda low, high: math.log((high + 0.5) / (low - 0.5))  # noqa: E731
    middle = 1.0 - shares[0] - shares[-1]
    for low, high, share in parts[1:-1]:
        expected = middle * cells(low, high) / cells(2, shapes.BATCH_TYPICAL_MAX)
        assert math.isclose(share, expected)
    assert shares[1] < shares[2] < shares[3] < shares[4]
    # An interval that ends inside the typical range has no tail, and its last part is cut.
    parts = shapes.batch_parts(1, 42)
    assert [(low, high) for low, high, _ in parts] == [(1, 1), (2, 8), (9, 42)]
    assert parts[0][2] == shapes.BATCH_SINGLE_SHARE
    assert math.isclose(parts[1][2] / parts[2][2], cells(2, 8) / cells(9, 42))
    # A part the interval does not reach leaves its share to the others.
    assert shapes.batch_parts(1, 1) == [(1, 1, 1.0)]
    assert shapes.batch_parts(3, 5) == [(3, 5, 1.0)]
    tail = shapes.batch_parts(1, 2 * shapes.BATCH_TYPICAL_MAX)[-1]
    assert tail == (shapes.BATCH_TYPICAL_MAX + 1, 2 * shapes.BATCH_TYPICAL_MAX, 1 / 32)


def test_whole_draws_follow_the_shares():
    shares = [share for *_, share in shapes.batch_parts(1, shapes.BATCH_MAX)]
    assert shapes._apportion(512, shares) == [256, 37, 43, 58, 102, 16]
    assert shapes._apportion(64, shares) == [32, 5, 5, 7, 13, 2]
    assert shapes._apportion(1, shares) == [1, 0, 0, 0, 0, 0]
    assert shapes._apportion(0, shares) == [0] * 6
    for count in range(200):
        assert sum(shapes._apportion(count, shares)) == count


def test_sobol_draws_follow_the_marginal_in_a_device_sized_domain():
    domain = _domain()
    sample = shapes.sobol(512, 7, domain)
    assert sample == shapes.sobol(512, 7, domain) and sample != shapes.sobol(512, 8, domain)
    assert len(sample) == 512 and all(shapes.outside_reason(s, domain) is None for s in sample)
    # Half the draws are a single GEMM. Before, the batch count was log-uniform up to 2^31 - 1.
    tail = [s["batch"] for s in sample if s["batch"] > shapes.BATCH_TYPICAL_MAX]
    assert _buckets(sample) == [256, 37, 43, 58, 102 + 16] and len(tail) == 16
    assert max(tail) > 1 << 20  # the tail still reaches far beyond the typical range
    # The batched middle is log-uniform: about half of it lies below sqrt(2 * 2^17) = 512.
    middle = [s["batch"] for s in sample if 1 < s["batch"] <= shapes.BATCH_TYPICAL_MAX]
    assert 0.4 < float(np.mean(np.array(middle) < 512)) < 0.6
    # The parts are spread evenly over the sample, so its first sizes follow the marginal too.
    for length in (32, 64, 128, 256):
        first = _buckets(sample[:length])
        assert abs(first[0] - length // 2) <= 1 and sum(first) == length, length
        assert min(first[1:]) >= length // 32, length
    # A batched part proposes what its batch counts can hold, so no part runs dry.
    for count in (64, 1024, 4096):
        drawn = shapes.sobol(count, 11, domain)
        shares = [share for *_, share in shapes.batch_parts(1, shapes.BATCH_MAX)]
        whole = shapes._apportion(count, shares)
        assert len(drawn) == count
        assert _buckets(drawn) == [*whole[:4], whole[4] + whole[5]]


def test_the_evaluation_draw_inherits_the_marginal():
    """The challenge draws its fresh sizes with the same sampler, inside its caps."""
    limits = shapes.capped(_domain(), max_mnk=1 << 40, max_elements=1 << 30)
    sample = shapes.sobol(64, 5, limits, stratum="challenge")
    assert _buckets(sample) == [32, 5, 5, 7, 13 + 2]
    for shape in sample:
        m, n, k, batch = shapes.key(shape)
        assert batch * m * n * k <= 1 << 40 and batch * (m * k + k * n + m * n) <= 1 << 30


def test_a_part_the_domain_cannot_fill_gives_its_draws_to_smaller_batch_counts(monkeypatch):
    domain = _domain()
    calls, real = [], shapes._sample

    def scarce(sampler, count, low, high, domain, name, adjust=None):
        calls.append((low[3], count))
        if low[3] > 64:  # as if the domain held too few sizes of a batch above 64
            raise ValueError(f"{name}: only 0 of {count} proposals fit the shape domain")
        return real(sampler, count, low, high, domain, name, adjust)

    monkeypatch.setattr(shapes, "_sample", scarce)
    sample = shapes.sobol(512, 7, domain)
    # The parts from the largest batch counts down, each with what the ones before left.
    assert calls == [
        (TYPICAL + 0.5, 16),
        (1024.5, 16 + 102),
        (64.5, 16 + 102 + 58),
        (8.5, 16 + 102 + 58 + 43),
        (1.5, 37),
        (1, 256),
    ]
    assert len(sample) == 512 and _buckets(sample) == [256, 37, 16 + 102 + 58 + 43, 0, 0]

    def empty(sampler, count, low, high, domain, name, adjust=None):
        raise ValueError(f"{name}: only 0 of {count} proposals fit the shape domain")

    # A domain that cannot fill the part of the smallest batch counts has no sample.
    monkeypatch.setattr(shapes, "_sample", empty)
    with pytest.raises(ValueError, match="only 0 of 512 proposals fit"):
        shapes.sobol(512, 7, domain)


def test_a_small_domain_cuts_the_batched_parts_and_keeps_every_draw_inside():
    # 300 elements hold a batch of at most 100, so the marginal ends in the bucket 65-1024.
    limits = shapes.capped(_domain(), max_elements=300)
    assert limits["box"]["batch"] == [1, 100]
    sample = shapes.sobol(256, 3, limits)
    assert all(shapes.outside_reason(s, limits) is None for s in sample)
    assert max(s["batch"] for s in sample) <= 100
    counts = _buckets(sample)
    assert counts[0] > 64 and min(counts[1:4]) > 0 and counts[4] == 0
    # Every batched size leaves room for its matrices: the elements of one are at most 300.
    assert all(
        s["batch"] * (s["m"] * s["k"] + s["k"] * s["n"] + s["m"] * s["n"]) <= 300 for s in sample
    )


# --- the splits of a search -------------------------------------------------------------------


def test_the_splits_hold_single_gemms_and_every_batch_bucket():
    domain = _domain()
    excluded = {}
    splits = synth.split_sizes(11, domain, excluded)
    for name in ("unseen", "routing", "final_test"):
        counts = _buckets(splits[name])
        total = sum(counts)
        assert abs(counts[0] / total - shapes.BATCH_SINGLE_SHARE) < 0.02, name
        assert min(counts[1:]) >= total // 16, name
    train = splits["train"]
    counts = _buckets(train)
    # The strata add batched sizes to the Sobol half, so about a third of train is single.
    assert 0.25 < counts[0] / len(train) < 0.5 and min(counts) >= len(train) // 10
    # Batched GEMMs of the sizes applications batch (every side at most 8,192) are no rarity.
    usual = [s for s in train if s["batch"] > 1 and max(s["m"], s["n"], s["k"]) <= 8192]
    assert len(usual) >= 200
    assert {shapes.batch_bucket(s["batch"]) for s in usual} == set(BUCKETS[1:])
    # Every batch stratum is drawn in a device-sized domain; only mixes of two large matrix
    # axes beside a large batch do not fit it.
    assert set(excluded) == {
        "large_m_n_batch",
        "large_m_k_batch",
        "large_n_k_batch",
        "large_m_n_k_batch",
    }


# --- the batch strata -------------------------------------------------------------------------


def test_every_batched_bucket_has_a_stratum_crossed_with_the_size_classes():
    by_name, excluded = _strata(_domain())
    assert list(shapes.BATCH_STRATA.values()) == list(BUCKETS[1:])
    assert list(shapes.BATCH_STRATA) == [
        "batch_2_8",
        "batch_9_64",
        "batch_65_1024",
        "batch_above_1024",
    ]
    assert set(shapes.BATCH_STRATA) < set(shapes.STRATA)
    assert not [name for name in excluded if name.startswith("batch_")]
    sides = set()
    for name, bucket in shapes.BATCH_STRATA.items():
        sizes = by_name[name]
        assert len(sizes) == 32, name
        assert {shapes.batch_bucket(s["batch"]) for s in sizes} == {bucket}
        assert max(s["batch"] for s in sizes) <= shapes.BATCH_TYPICAL_MAX
        # The six size classes share the draws in turn: 6, 6, 5, 5, 5 and 5 of 32.
        general, cube, unaligned = sizes[:6], sizes[6:12], sizes[12:17]
        tiny, skinny, long_k = sizes[17:22], sizes[22:27], sizes[27:]
        assert all(16 <= s[axis] <= 8192 for s in general for axis in "mnk")
        assert all(s["m"] == s["n"] == s["k"] >= 16 for s in cube)
        assert all(s[axis] % 2 and 65 <= s[axis] <= 8191 for s in unaligned for axis in "mnk")
        assert all(min(s["m"], s["n"]) <= 33 and max(s["m"], s["n"]) >= 64 for s in tiny)
        assert all(min(s["m"], s["n"]) <= 64 and max(s["m"], s["n"]) >= 2048 for s in skinny)
        assert all(s["k"] >= 8192 and max(s["m"], s["n"]) <= 1024 for s in long_k)
        sides |= {s["m"] < s["n"] for s in tiny + skinny}
    assert sides == {True, False}  # the short side is M in some sizes and N in others
    # With fewer draws than classes the first classes get them.
    few, _ = _strata(_domain(), count=4)
    assert all(len(few[name]) == 4 for name in shapes.BATCH_STRATA)
    assert all(s["m"] == s["n"] == s["k"] for name in shapes.BATCH_STRATA for s in few[name][1:2])


def test_a_batch_stratum_names_the_size_classes_a_domain_cannot_hold():
    # 1 MiB of FP16: at a batch of 65 the odd sizes from 65 up, the skinny sizes and the long
    # K do not fit, and above a batch of 1,024 no class does.
    by_name, excluded = _strata(_domain(budget=1 << 20))
    named = {name: why for name, why in excluded.items() if name.startswith("batch_65_1024")}
    assert set(named) == {
        "batch_65_1024 unaligned",
        "batch_65_1024 skinny",
        "batch_65_1024 long_k",
    }
    assert set(named.values()) == {"packed operands exceed the memory budget"}
    sizes = by_name["batch_65_1024"]
    assert sizes and all(65 <= s["batch"] <= 1024 for s in sizes)
    # A stratum none of whose classes fits is named itself, once, with the first reason.
    assert excluded["batch_above_1024"] == "packed operands exceed the memory budget"
    assert not [name for name in excluded if name.startswith("batch_above_1024 ")]
    assert "batch_above_1024" not in by_name


def test_power_of_two_and_prime_batch_counts_have_strata():
    by_name, excluded = _strata(_domain())
    powers = by_name["batch_power_of_two"]
    assert len(powers) == 32 and "batch_power_of_two" not in excluded
    assert all(s["batch"] & (s["batch"] - 1) == 0 and 2 <= s["batch"] <= TYPICAL for s in powers)
    assert len({s["batch"] for s in powers}) >= 10
    assert {shapes.batch_bucket(s["batch"]) for s in powers} == set(BUCKETS[1:])
    primes = by_name["batch_prime"]
    assert len(primes) == 32 and "batch_prime" not in excluded
    assert all(shapes._is_prime(s[axis]) for s in primes for axis in shapes.AXES)
    assert all(2 <= s["batch"] < TYPICAL for s in primes)
    assert {shapes.batch_bucket(s["batch"]) for s in primes} == set(BUCKETS[1:])
    assert shapes._is_prime(TYPICAL - 1)  # the largest draw of the stratum is a prime itself


@pytest.mark.parametrize("cus", [80, 256])
def test_batch_counts_just_below_at_and_above_tile_saturation(cus):
    by_name, excluded = _strata(_domain(cus=cus))
    assert not {"batch_saturation", "batch_tile_saturation"} & set(excluded)
    # One reference tile: the batch count itself fills the compute units.
    assert {s["batch"] for s in by_name["batch_saturation"]} == {cus - 1, cus, cus + 1}
    assert all(_tiles(s) == 1 for s in by_name["batch_saturation"])
    # Several tiles: the batch count at which they fill the compute units, and its neighbours.
    sizes = by_name["batch_tile_saturation"]
    assert len(sizes) == 32
    steps, tiles = set(), set()
    for shape in sizes:
        fills = math.ceil(cus / _tiles(shape))
        assert 4 <= _tiles(shape) <= cus // 2 and fills >= 2
        steps.add(shape["batch"] - fills)
        tiles.add(_tiles(shape))
        shape.update(bytes=shapes.operand_bytes(shape, _domain(cus=cus)), cus=cus)
        saturated = shapes.regime(shape, 300.0).endswith("/saturated")
        assert saturated == (shape["batch"] >= fills)
    assert steps == {-1, 0, 1} and len(tiles) >= 4


def test_single_gemm_strata_have_batched_counterparts():
    """Two strata are single GEMMs by design, and each has a batched counterpart. Any other
    stratum proposes batched sizes where the domain holds them."""
    by_name, excluded = _strata(_domain(budget=1 << 50, cus=80))
    assert not excluded and set(by_name) == set(shapes.STRATA)
    single = {name for name, sizes in by_name.items() if all(s["batch"] == 1 for s in sizes)}
    # A mix of two large matrix axes is batched only where the packed stride of that matrix
    # fits 32 bits, which few of its sizes do, whatever the memory.
    strides = {"large_m_n", "large_m_k", "large_n_k", "large_m_n_k"}
    assert {"prime", "large_square"} <= single <= {"prime", "large_square"} | strides
    batched = [s for name in strides for s in by_name[name] if s["batch"] > 1]
    assert batched and all(
        max(s["m"] * s["k"], s["k"] * s["n"], s["m"] * s["n"]) <= shapes.INDEX_MAX for s in batched
    )
    assert all(s["batch"] > 1 for s in by_name["batch_prime"] + by_name["batch_large_square"])
    squares = by_name["batch_large_square"]
    assert len(squares) == 32 and all(2 <= s["batch"] <= 64 for s in squares)
    assert all(s["m"] == s["n"] >= 2048 for s in squares)
    assert all(s["m"] // 2 <= s["k"] <= 3 * s["m"] // 2 for s in squares)
    # In a device-sized domain the large squares still have a batch of up to 64.
    device, excluded = _strata(_domain())
    assert "batch_large_square" not in excluded
    assert {shapes.batch_bucket(s["batch"]) for s in device["batch_large_square"]} == {
        "2-8",
        "9-64",
    }


def test_a_large_batch_is_one_of_the_top_bucket():
    assert shapes.LARGE_EDGE["batch"] == shapes.BATCH_EDGES[-1] == 1024
    by_name, excluded = _strata(_domain(budget=1 << 50, cus=80))
    for name, beyond in shapes.LARGE.items():
        for shape in by_name[name]:
            if "batch" in beyond:
                assert shapes.batch_bucket(shape["batch"]) == "above 1024", name
            else:
                assert shape["batch"] <= shapes.SMALL_EDGE["batch"] == 8, name
    # The stratum of a large batch alone keeps the hard limits exercised: it reaches beyond
    # the typical range, up to the limit of the API.
    batches = [s["batch"] for s in by_name["large_batch"]]
    assert max(batches) > 1 << 24 and min(batches) < shapes.BATCH_TYPICAL_MAX
    # A mix without a large batch is no longer a single GEMM only.
    assert any(s["batch"] > 1 for s in by_name["large_m"])
    assert any(s["batch"] == 1 for s in by_name["large_m"])


# --- the regimes of the statistics ------------------------------------------------------------


def _regimes(aspect, saturation="saturated", **sizes):
    """Regime names of one aspect, intensity and saturation, ``sizes`` of each bucket."""
    names = {
        "single": "1",
        "small": "2-8",
        "medium": "9-64",
        "large": "65-1024",
        "top": "above 1024",
    }
    return [
        f"{aspect}/memory/{names[bucket]}/{saturation}"
        for bucket, count in sizes.items()
        for _ in range(count)
    ]


def _groups(regimes):
    found = shapes.pooled(regimes)
    assert len(found) == len(regimes) and shapes.pooled(found) == found  # stable
    # A size keeps its aspect, intensity and saturation, and a single GEMM its whole regime.
    for before, after in zip(regimes, found):
        old, new = before.split("/"), after.split("/")
        assert old[:2] + old[3:] == new[:2] + new[3:] and new[2] in (old[2], shapes.BATCHED)
    return dict(collections.Counter(found))


def test_statistics_merge_batch_buckets_until_a_regime_has_twenty_sizes():
    assert shapes.REGIME_SIZES == 20 and shapes.BATCHED == "batched"
    merged = "tall/memory/batched/saturated"
    # 19 and 3 sizes are judged together; the bucket of 20 sizes keeps its regime.
    assert _groups(_regimes("tall", medium=20, small=19, large=3)) == {
        "tall/memory/9-64/saturated": 20,
        merged: 22,
    }
    # 5 sizes are too few and no other bucket is thin: they join the smallest other bucket.
    assert _groups(_regimes("tall", small=5, medium=30, large=40)) == {
        merged: 35,
        "tall/memory/65-1024/saturated": 40,
    }
    # 5 and 6 sizes are 11, still too few, so the next bucket joins them.
    assert _groups(_regimes("tall", small=5, medium=6, large=30)) == {merged: 41}
    assert _groups(_regimes("tall", small=15, medium=10, large=30, top=40)) == {
        merged: 25,
        "tall/memory/65-1024/saturated": 30,
        "tall/memory/above 1024/saturated": 40,
    }
    # Buckets with 20 sizes each are left alone, and so is everything when 1 size is enough.
    plenty = _regimes("tall", small=20, medium=20, large=25)
    assert _groups(plenty) == dict(collections.Counter(plenty))
    thin = _regimes("tall", small=1, medium=2, large=3)
    assert shapes.pooled(thin, least=1) == thin
    # When all the batched sizes of an aspect, intensity and saturation are too few, they are
    # one regime, as they were before the buckets. One bucket alone keeps its name.
    assert _groups(_regimes("tall", small=3, medium=4)) == {merged: 7}
    assert _groups(_regimes("wide", small=2)) == {"wide/memory/2-8/saturated": 2}
    # Aspect, intensity and saturation are never merged, and neither are single GEMMs.
    apart = _regimes("tall", small=3) + _regimes("wide", medium=4)
    apart += _regimes("tall", "starved", large=5) + _regimes("tall", single=2)
    assert _groups(apart) == dict(collections.Counter(apart))
    # A name that is no regime of a size is left as it is.
    foreign = ["r", "balanced/compute/saturated", "a/b/2-8/c/d", "tall/memory/batched/saturated"]
    assert shapes.pooled(foreign) == foreign and shapes.pooled([]) == []


def test_the_merged_regimes_of_a_device_sized_sample_are_as_thin_as_before_the_buckets():
    domain = _domain(budget=270566162432)
    splits = synth.split_sizes(11, domain)
    for name, sizes in splits.items():
        for shape in sizes:
            shape.update(bytes=shapes.operand_bytes(shape, domain), cus=256)
        fine = [shapes.regime(shape, 300.0) for shape in sizes]
        # The key before the buckets: every batched size of a class in one regime.
        old = [
            "/".join([a, b, "1" if c == "1" else "batched", d]) for a, b, c, d in map(_parts, fine)
        ]
        found = shapes.pooled(fine)
        thin = lambda names: sorted(  # noqa: E731
            count for count in collections.Counter(names).values() if count < 20
        )
        # The buckets alone leave many more regimes with too few sizes for a 95th percentile.
        assert len(thin(fine)) > len(thin(old)) + 10, name
        # Merged, the regimes below 20 sizes are exactly those of the old key.
        assert thin(found) == thin(old), name
        # Where the sample holds enough sizes, a batched regime keeps its bucket.
        kept = {r for r in found if _parts(r)[2] in BUCKETS[1:]}
        assert kept and len(set(found)) > len(set(old)), name
        if name == "train":
            assert len(kept) >= 8


def _parts(regime):
    return regime.split("/")


def test_the_statistics_and_the_refinement_use_the_merged_regimes():
    from kintsugi.advisor.zeroshot import select

    thin = _regimes("tall", small=12, large=10)
    regimes = _regimes("tall", medium=400) + thin
    # Kernel 0 is within the limits on the 400 sizes and loses 4% on the 22 thin ones.
    # Kernel 1 serves the thin ones best. Kernel 2 gains a little on each of the 400.
    E = np.array(
        [
            [0.99] * 400 + [0.96] * 22,
            [0.99] * 400 + [1.0] * 22,
            [0.993] * 400 + [0.96] * 22,
        ]
    )
    summary = select.stats(E[0], regimes)
    merged = "tall/memory/batched/saturated"
    assert set(summary["regimes"]) == {"tall/memory/9-64/saturated", merged}
    assert summary["regimes"][merged]["sizes"] == 22 and summary["all"]["sizes"] == 422
    # Its 95th percentile, 4%, is above the limit of 3%; its worst is within 5%.
    assert select.meets(summary, 0.05, 0.03) == [merged]
    weights = np.full(422, 1 / 422)
    chosen, trace = select.refine(
        E, weights, regimes, [0], worst_loss_limit=0.05, p95_loss_limit=0.03
    )
    # The sizes of the merged regime are up-weighted, so the kernel that serves them comes
    # first, although the other one gains more over all sizes.
    assert chosen[:2] == [0, 1] and trace[0]["failing_regimes"] == [merged]
    assert 22 * 0.04 < 400 * 0.003
    after = select.stats(select.coverage(E, chosen[:2]), regimes)
    assert select.meets(after, 0.05, 0.03) == []


# --- the batch buckets of the evaluation ------------------------------------------------------


def test_the_evaluation_sizes_are_counted_by_batch_bucket(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import challenge, driver

    from . import zeroshot_fakes as fakes

    fakes.install(monkeypatch, overrides={("a", "TT"): fakes.shape_record("gfx1201")})
    driver.build_all("gfx1201", tmp_path, progress=lambda _: None)
    drawn = challenge.draw(tmp_path)
    manifest, sizes = drawn["manifest"], drawn["sizes"]
    # The draw follows the batch marginal, which the protocol name states.
    assert manifest["domain"] == challenge.DOMAIN == "kintsugi.challenge/3"
    counts = manifest["batch_buckets"]
    assert list(counts) == [challenge.FRESH, challenge.KNOWN_FAILING]
    for sample, found in counts.items():
        own = [size for size in sizes if size["sample"] == sample]
        assert found == shapes.batch_buckets(own) and list(found) == list(BUCKETS)
        assert sum(found.values()) == manifest["samples"][sample]
    # Half the 64 Sobol draws of every library are single GEMMs, and every bucket has cases.
    fresh = counts[challenge.FRESH]
    assert fresh["1"] >= 32 * len(manifest["pairs"]) and min(fresh.values()) > 0
    assert challenge.draw(tmp_path)["status"] == "existing"


def test_speedups_are_grouped_by_batch_bucket():
    from kintsugi.advisor.zeroshot import evaluation

    def entries(case, sample="fresh"):
        return [
            {"id": f"timing:{case}:{side}", "case": case, "side": side, "sample": sample}
            for side in evaluation.SIDES
        ]

    cases = ("a:NN:8x8x8x1", "a:NN:16x8x8x1", "a:NN:8x8x8x4", "a:TT:8x8x8x2000", "a:NN:8x8x8x9")
    timing = [entry for case in cases for entry in entries(case)]
    timing += entries("a:NN:8x8x8x70", "known_failing")
    planned = {"steps": {"timing": timing}}
    # (zero-shot, baseline) times; the case of batch 9 is not measured
    times = {
        "a:NN:8x8x8x1": (10.0, 20.0),
        "a:NN:16x8x8x1": (10.0, 5.0),
        "a:NN:8x8x8x4": (4.0, 4.0),
        "a:TT:8x8x8x2000": (2.0, 3.0),
    }
    by_id = {
        f"timing:{case}:{side}": {"time_us": time}
        for case, pair in times.items()
        for side, time in zip(evaluation.SIDES, pair)
    }
    found = evaluation.speedup_by_batch_bucket(planned, by_id)
    assert list(found) == list(BUCKETS)
    assert found["1"] == {
        "cases": 2,
        "measured": 2,
        "min_speedup": 0.5,
        "min_geomean_speedup": 1.0,
        "max_slower_fraction": 0.5,
    }
    assert found["2-8"]["min_speedup"] == 1.0 and found["above 1024"]["min_speedup"] == 1.5
    assert found["9-64"] == {"cases": 1, "measured": 0}
    assert found["65-1024"] == {"cases": 0, "measured": 0}
    # The groups together are the fresh cases of the stored summary, which stays as it was.
    whole = evaluation.speedup(planned, by_id)
    assert sum(group["cases"] for group in found.values()) == whole["fresh"]["cases"] == 5
    assert sum(group["measured"] for group in found.values()) == whole["fresh"]["measured"] == 4
    assert "batch_buckets" not in whole
    failing = evaluation.speedup_by_batch_bucket(planned, by_id, sample="known_failing")
    assert failing["65-1024"] == {"cases": 1, "measured": 0}
    assert sum(group["cases"] for group in failing.values()) == 1
