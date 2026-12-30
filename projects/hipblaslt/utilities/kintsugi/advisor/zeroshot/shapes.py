# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The packed GEMMs a zero-shot library is chosen and tested on.

Scrambled Sobol and Halton points propose sizes in log M, N, K and batch. The same domain
limits apply to those proposals, local refinement and the post-freeze challenge. K = 0 is a
stratum of its own, because the runtime still dispatches a kernel for the epilogue.

The batch count has a marginal of its own (``batch_parts``). A single GEMM has a fixed share
of the Sobol draws, the batched draws are log-uniform over the batch counts applications
use, and a thin share reaches up to the limit of the API. ``batch_bucket`` names the bucket
of a batch count; the regimes, the batch strata and the reports use the same names.

A library's domain may carry a floor (``floor.derive``), the least the kernels TensileLite
derives for it assert of a size, as a short list of floor kernels. A size every one of them
refuses is accepted by the hipBLASLt API and served by no kernel, so it is outside the domain,
for the generator's reason.
"""

from __future__ import annotations

import collections
import copy
import itertools
import math
import operator
import os

import numpy as np

from .. import models

AXES = ("m", "n", "k", "batch")
# hipblasLtMatrixLayoutAttribute_t and problemFitsKernelArgs in rocblaslt_mat_utils.hpp.
INDEX_MAX = np.iinfo(np.uint32).max
BATCH_MAX = np.iinfo(np.int32).max
MEMORY_SETTING = "KINTSUGI_OPERAND_BUDGET_BYTES"
REFERENCE_TILE = 128
# The batch buckets, by name, and the largest batch count of each but the last. Every report,
# regime and batch stratum groups batch counts by them (``batch_bucket``).
BATCH_BUCKETS = ("1", "2-8", "9-64", "65-1024", "above 1024")
BATCH_EDGES = (1, 8, 64, 1024)
# The largest batch count of a typical batched call. The batched Sobol draws and the batch
# strata end here; a thin share of the draws (BATCH_EXTREME_SHARE) and the ``large_batch``
# strata go on to the limit of the API, so that the hard limits stay exercised.
BATCH_TYPICAL_MAX = 1 << 17
# The share of the Sobol draws that are a single GEMM, the most common call.
BATCH_SINGLE_SHARE = 0.5
BATCH_EXTREME_SHARE = 1 / 32
# The largest M, N and K the batch strata propose.
BATCH_DIMENSION_MAX = 8192
# The sizes a regime needs in a sample for its 95th percentile to differ from its largest
# value. The statistics of a sample merge batched regimes until each has as many (``pooled``).
REGIME_SIZES = 20
BATCHED = "batched"
# An axis is large above its edge. The edges separate strata and never bound the domain.
LARGE_EDGE = {"m": 32768, "n": 32768, "k": 65536, "batch": BATCH_EDGES[-1]}
# How far the axes that are not large reach in a ``large_<axes>`` stratum.
SMALL_EDGE = {"m": REFERENCE_TILE, "n": REFERENCE_TILE, "k": REFERENCE_TILE, "batch": 8}
# One stratum for every set of large axes; the other axes stay small.
LARGE = {
    "large_" + "_".join(beyond): beyond
    for count in range(1, len(AXES) + 1)
    for beyond in itertools.combinations(AXES, count)
}
# One stratum for every batched bucket, crossed with the size classes of ``boundary_strata``.
BATCH_STRATA = {
    "batch_" + name.replace("above ", "above_").replace("-", "_"): name
    for name in BATCH_BUCKETS[1:]
}
EPILOGUE_ONLY = "epilogue_only"
FLOOR = "floor"
# How ``outside_reason`` starts the reason of a size every floor kernel refuses.
NO_KERNEL = "no kernel: "
# Before such a reason where the library's certificate found the floor not to hold, in which
# case the size may have a kernel. The job's gate, the challenge and the evaluation word it
# alike.
UNVERIFIED = "unverified: "
# The operand whose global read bounds each output size, when its leading size is free.
READS = {"m": "GlobalReadVectorWidthA", "n": "GlobalReadVectorWidthB"}
STRATA = (
    "tiny_m",
    "tiny_n",
    "prime",
    "unaligned",
    "long_k",
    "short_k",
    "skinny_m",
    "skinny_n",
    "large_square",
    *LARGE,
    "batch_saturation",
    "batch_tile_saturation",
    *BATCH_STRATA,
    "batch_power_of_two",
    "batch_prime",
    "batch_large_square",
    EPILOGUE_ONLY,
)


def key(shape):
    return (shape["m"], shape["n"], shape["k"], shape["batch"])


def batch_bucket(batch):
    """The name of the batch bucket of a batch count, one of ``BATCH_BUCKETS``."""
    batch = operator.index(batch)
    if batch < 1:
        raise ValueError("a batch count is at least 1")
    for name, edge in zip(BATCH_BUCKETS, BATCH_EDGES):
        if batch <= edge:
            return name
    return BATCH_BUCKETS[-1]


def batch_buckets(shapes):
    """``{bucket: count}`` of the batch counts of sizes, with every bucket named."""
    counts = collections.Counter(batch_bucket(shape["batch"]) for shape in shapes)
    return {name: counts[name] for name in BATCH_BUCKETS}


def batch_parts(low, high):
    """The parts of the batch marginal inside ``[low, high]``, as ``(first, last, share)``.

    A single GEMM has ``BATCH_SINGLE_SHARE`` of the draws and the batch counts above
    ``BATCH_TYPICAL_MAX`` have ``BATCH_EXTREME_SHARE``. The rest is log-uniform from 2 to
    ``BATCH_TYPICAL_MAX``, as one part for every batch bucket, so each bucket has the share
    of its octaves. A part the interval does not reach is left out and the others share its
    draws in proportion.
    """
    parts, first = [], 2
    for last in (*BATCH_EDGES[1:], BATCH_TYPICAL_MAX):
        lo, hi = max(first, low), min(last, high)
        if lo <= hi:
            parts.append((lo, hi, math.log((hi + 0.5) / (lo - 0.5))))
        first = last + 1
    single = BATCH_SINGLE_SHARE if low <= 1 <= high else 0.0
    extreme = BATCH_EXTREME_SHARE if high > BATCH_TYPICAL_MAX else 0.0
    octaves = sum(width for *_, width in parts)
    typical = 1.0 - single - extreme if parts else 0.0
    parts = [(lo, hi, typical * width / octaves) for lo, hi, width in parts]
    if single:
        parts.insert(0, (1, 1, single))
    if extreme:
        parts.append((max(BATCH_TYPICAL_MAX + 1, low), high, extreme))
    total = sum(share for *_, share in parts)
    return [(lo, hi, share / total) for lo, hi, share in parts]


def _apportion(count, shares):
    """``count`` split into whole numbers by ``shares``, the largest remainders rounded up."""
    exact = [count * share for share in shares]
    whole = [int(value) for value in exact]
    order = sorted(range(len(shares)), key=lambda index: (whole[index] - exact[index], index))
    for index in order[: count - sum(whole)]:
        whole[index] += 1
    return whole


def _budget(profile):
    """``(bytes, source)`` the operands may use, from the recorded setting or else the device
    memory of the scorer's profile. Raises ValueError naming both when neither exists."""
    device = getattr(profile, "device", profile)
    capacity = device.get("totalGlobalMem")
    setting = os.environ.get(MEMORY_SETTING)
    if setting is None and capacity is None:
        raise ValueError(
            "no operand memory budget: the scorer profile reports no device memory "
            f"(totalGlobalMem); set {MEMORY_SETTING} to the bytes the operands may use"
        )
    if setting is None:
        budget, source = capacity, "Origami hardware profile (HIP totalGlobalMem)"
    else:
        if not setting.isdecimal():
            raise ValueError(f"{MEMORY_SETTING} must be a positive number of bytes")
        budget, source = int(setting), MEMORY_SETTING
        if capacity is not None and budget > capacity:
            raise ValueError(f"{MEMORY_SETTING} exceeds the device's totalGlobalMem")
    if type(budget) is not int or budget <= 0:
        raise ValueError(f"invalid operand budget from {source}")
    return budget, source


def operand_bytes(shape, domain):
    """Allocation for packed A, B and D (C aliases D), rounding each buffer up to a byte."""
    m, n, k, batch = key(shape)
    bits = domain["memory"]["element_bits"]
    return (
        (m * k * batch * bits["a"] + 7) // 8
        + (k * n * batch * bits["b"] + 7) // 8
        + (m * n * batch * bits["d"] + 7) // 8
    )


def no_kernel_reason(shape, floor):
    """The predicates by which every kernel of a floor refuses a packed problem, or None if
    one of them takes it. Each kernel of the library asserts at least as much as some floor
    kernel, so none serves a size all of them refuse."""
    types, reasons = models.Types(**floor["types"]), []
    packed = {axis: shape[axis] for axis in AXES}  # the domain is of packed sizes
    for kernel in floor["kernels"]:
        reason = models.runtime_predicates(kernel, packed, floor["problem_type"], types)
        if reason is None:
            return None
        if reason not in reasons:
            reasons.append(reason)
    return ", ".join(reasons)


def least_sizes(floor):
    """``{axis: least}`` of M and N, the smallest size the reads of a floor admit. Every
    floor kernel carries the same reads."""
    types, unit, out = models.Types(**floor["types"]), dict.fromkeys(AXES, 1), {}
    kernel = floor["kernels"][0]
    for axis, name in READS.items():
        reads = {name: kernel[name]} if name in kernel else {}
        value = 1
        while models.runtime_predicates(reads, {**unit, axis: value}, floor["problem_type"], types):
            value += 1
        out[axis] = value
    return out


def outside_reason(shape, domain):
    """Why a packed problem is outside a live or recorded domain, or None if it fits.

    A domain with a floor refuses what the same domain without it refuses (``unfloored``),
    for the same reason but for the lower bound an interval names, and what every floor
    kernel refuses (``no_kernel_reason``), and nothing else. A positive size below a lower
    bound the floor raised is one of the latter, and its reason is the floor's.
    """
    # The box is read first. Of a recorded domain that is no object it raises the TypeError
    # the readers of records take for a record without a domain.
    box = domain["box"]
    floor, below = domain.get(FLOOR), None
    for axis in AXES:
        lo, hi = box[axis]
        value = shape.get(axis)
        if axis == "k" and type(value) is int and value == 0 and EPILOGUE_ONLY in domain:
            continue
        if type(value) is not int or not lo <= value <= hi:
            if floor is None or type(value) is not int or not 0 < value < lo:
                return f"{axis} outside [{lo}, {hi}]"
            below = below or f"{axis} outside [{lo}, {hi}]"
    m, n, k, batch = key(shape)
    if batch > 1 and max(m * k, k * n, m * n) > domain["index"]["stride_max"]:
        return "packed batch stride exceeds the kernel index limit"
    if operand_bytes(shape, domain) > domain["memory"]["budget_bytes"]:
        return "packed operands exceed the memory budget"
    for name, value in (domain.get("caps") or {}).items():
        used = batch * (m * n * k if name == "max_mnk" else m * k + k * n + m * n)
        if used > value:
            return f"exceeds the {name} cap"
    if floor is not None:
        refused = no_kernel_reason(shape, floor)
        if refused:
            return NO_KERNEL + refused
    return below


def _upper(domain, minimum, axis, high):
    """Largest feasible value on one axis, holding the others at their minima."""
    lo, hi = minimum[axis], min(high, domain["box"][axis][1])
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if outside_reason({**minimum, axis: mid}, domain):
            hi = mid - 1
        else:
            lo = mid
    return lo


def domain(arch, label, *, profile=None, floor=None):
    """JSON-ready sampling limits for a coverage label or resolved storage ``models.Types``.

    Each interval is the projection onto one axis. Use ``outside_reason`` for joint limits.
    Pass the scorer's selected profile in synthesis. A request can query it by arch and label.
    ``floor`` (``floor.derive``) leaves out the sizes no kernel of the library serves.
    """
    if isinstance(label, str):
        from . import coverage

        types = models.Types.of(coverage.fields(label))
    else:
        types = label
    if profile is None:
        from . import scoring

        module, _ = scoring.native_module()
        # A scorer without device selection reports the architecture's hardware profile.
        resolve = getattr(scoring, "profile", None)
        profile = resolve(module, arch) if resolve else module.hardware_profile(arch)
    cus = getattr(profile, "hardware", profile).get("N_CU")
    if type(cus) is not int or cus <= 0:
        raise ValueError(f"invalid Origami compute-unit count for {arch}")
    budget, source = _budget(profile)
    bits = {name: int(8 * models.TYPE_BYTES[getattr(types, name)]) for name in ("a", "b", "d")}
    box = {axis: [1, BATCH_MAX if axis == "batch" else INDEX_MAX] for axis in AXES}
    result = {
        "box": box,
        "index": {
            "dimension_max": INDEX_MAX,
            "stride_max": INDEX_MAX,
            "batch_max": BATCH_MAX,
            "source": "hipblasLtMatrixLayoutAttribute_t (strides apply for batch > 1)",
        },
        "memory": {
            "budget_bytes": budget,
            "source": source,
            "element_bits": bits,
            "rule": "packed A, B and D (C = D), ceil(batch * elements * bits / 8) per buffer",
        },
        "compute_units": cus,
        "compute_units_source": "Origami hardware.N_CU",
        EPILOGUE_ONLY: {
            "k": 0,
            "rule": "K = 0 with M, N and batch inside the box: A and B are empty",
            "source": "rocblaslt_matmul argument checks: K = 0 is not a quick return; "
            "M = 0 and batch = 0 return before a kernel is selected",
        },
    }
    if outside_reason(dict.fromkeys(AXES, 1), result):
        raise ValueError("operand budget cannot hold a 1x1x1 GEMM")
    return floored(_project(result), floor)


def floored(domain, floor):
    """``domain`` without the sizes every kernel of a floor refuses, with the floor recorded
    in it.

    The narrowest read of an operand whose leading size is free raises that axis's lower
    bound, so that no draw starts below it. The ceilings stay those of the domain without
    the floor. Projected through the floor they would cut off sizes a kernel serves, such
    as K = 0 beside a raised N. The buffer offset limits are joint and stay with
    ``outside_reason``. A floor that asserts nothing leaves the domain as it is, with no key
    and the same samples.
    """
    if not floor:
        return domain
    least = least_sizes(floor)
    if max(least.values()) == 1 and not any(
        kernel.get(name) is True
        for kernel in floor["kernels"]
        for name in ("BufferLoad", "BufferStore")
    ):
        return domain
    result = copy.deepcopy(domain)
    result[FLOOR] = copy.deepcopy(floor)
    for axis, value in least.items():
        result["box"][axis][0] = value
    reason = _no_size(result)
    if reason:
        raise ValueError(f"the kernel floor leaves no size in the domain ({reason})")
    return result


def unfloored(domain):
    """``domain`` as it is without its floor, with no floor and the least sizes it raised at 1."""
    if FLOOR not in domain:
        return domain
    result = {name: value for name, value in domain.items() if name != FLOOR}
    result["box"] = {
        axis: [1 if axis in READS else low, high] for axis, (low, high) in domain["box"].items()
    }
    return result


def _corner(domain):
    """The least size on every axis."""
    return {axis: domain["box"][axis][0] for axis in AXES}


def _no_size(domain):
    """Why a domain holds no size at all, or None. Its least size may not fit while the
    epilogue of that size does (at K = 0 A and B are empty), and the domain then holds that."""
    corner = _corner(domain)
    reason = outside_reason(corner, domain)
    if reason and EPILOGUE_ONLY in domain and outside_reason({**corner, "k": 0}, domain) is None:
        return None
    return reason


def _project(domain):
    """The ceiling of each axis with the other sizes at 1, of a domain without a floor."""
    unit = dict.fromkeys(AXES, 1)
    for axis in AXES:
        domain["box"][axis][1] = _upper(domain, unit, axis, domain["box"][axis][1])
    return domain


def capped(domain, **caps):
    """``domain`` with joint caps on M*N*K*batch (``max_mnk``) and on the element count of
    A, B and D (``max_elements``), so that a sampler draws inside them. The ceilings are
    those the caps leave the domain without its floor; the floor and its least sizes stay."""
    unknown = set(caps) - {"max_mnk", "max_elements"}
    if unknown:
        raise ValueError(f"unknown caps {sorted(unknown)}")
    result = copy.deepcopy(domain)
    result["caps"] = caps
    plain = unfloored(result)
    if outside_reason(dict.fromkeys(AXES, 1), plain):
        raise ValueError("the caps cannot hold a 1x1x1 GEMM")
    for axis, (_, high) in _project(plain)["box"].items():
        result["box"][axis][1] = high
    if _no_size(result):
        corner = _corner(result)
        least = "x".join(str(corner[axis]) for axis in "mnk")
        raise ValueError(f"the caps cannot hold a {least} GEMM")
    return result


def _sample(sampler, count, low, high, domain, stratum, adjust=None):
    """Reject over-budget points instead of clamping them onto a limit."""
    if not count:
        return []
    start = np.log(low)
    span = np.log(high) - start
    block = 1 << (max(32, count) - 1).bit_length()
    out = []
    # Bound retries for tiny budgets. Keep Sobol draws in power-of-two blocks.
    for _ in range(128):
        points = sampler.random(block)
        values = np.rint(np.exp(start + points * span)).astype(np.int64).tolist()
        for axes in values:
            shape = dict(zip(AXES, axes), stratum=stratum)
            if adjust:
                adjust(shape)
            if outside_reason(shape, domain) is None:
                out.append(shape)
                if len(out) == count:
                    return dedupe(out)
    raise ValueError(f"{stratum}: only {len(out)} of {count} proposals fit the shape domain")


def sobol(count, seed, domain, stratum="sobol"):
    """Scrambled proposals over all four axes, conditioned on the joint limits.

    M, N and K are log-uniform. The batch count follows the batch marginal: each part of
    ``batch_parts`` gets its share of ``count``, and is log-uniform inside the part. The
    sizes of a part end where each axis does beside the least batch count of the part, so
    that a batched part proposes what its batch counts can hold. A part the domain holds
    too few sizes of gives its draws to the parts of smaller batch counts. The parts are
    listed in turn, each spread evenly over the sample, so that the first sizes of a sample
    follow the marginal as the whole does.

    The box of a domain with a floor keeps the ceilings of the domain without it, which
    the raised least sizes of the other axes may not reach. Its proposals end where each
    axis does beside those least sizes. Every positive size of the domain lies below, and
    one with no positive size (its epilogues are all it holds) has nothing to draw here.
    """
    from scipy.stats import qmc

    box, corner = domain["box"], _corner(domain)
    floored_ = FLOOR in domain
    if floored_ and outside_reason(corner, domain):
        return []
    sides = AXES[:3]
    top = box["batch"][1]
    if floored_:
        top = _upper(domain, corner, "batch", top)
    parts = batch_parts(corner["batch"], top)
    counts = _apportion(count, [share for *_, share in parts])
    sampler = qmc.Sobol(d=4, scramble=True, seed=seed)
    drawn, carried = [], 0
    # From the largest batch counts down, so that what a part cannot hold goes to the next.
    for (first, last, _), wanted in reversed(list(zip(parts, counts))):
        wanted += carried
        least = {**corner, "batch": first}
        if first == corner["batch"] and not floored_:
            high = [box[axis][1] for axis in sides]
        else:
            high = [_upper(domain, least, axis, box[axis][1]) for axis in sides]
        low = [corner[axis] for axis in sides]
        if first == last:
            low, high, within = [*low, first], [*high, last], None
        else:
            # Whole cells in log space, so that every batch count has the weight of its own.
            low, high = [*low, first - 0.5], [*high, last + 0.5]

            def within(shape, first=first, last=last):
                shape["batch"] = min(last, max(first, shape["batch"]))

        try:
            drawn.append(_sample(sampler, wanted, low, high, domain, stratum, within))
            carried = 0
        except ValueError:
            if first == parts[0][0]:
                raise
            carried = wanted
    # Size ``index`` of a part of ``length`` sizes stands at (index + 1/2) / length of the sample.
    placed = [
        ((index + 0.5) / len(part), place, shape)
        for place, part in enumerate(reversed(drawn))
        for index, shape in enumerate(part)
    ]
    placed.sort(key=lambda item: item[:2])
    return dedupe([shape for *_, shape in placed])


def _is_prime(value):
    return all(value % p for p in range(2, math.isqrt(value) + 1))


def _least_prime(low):
    return next(value for value in itertools.count(low) if _is_prime(value))


def _prime(high, rng, low=2):
    """A random prime in [low, high]; ValueError if a raised ``low`` leaves none."""
    if low > 2 and not any(map(_is_prime, range(low, high + 1))):
        raise ValueError(f"no prime in [{low}, {high}]")
    while True:
        value = int(rng.integers(low, high + 1))
        if _is_prime(value):
            return value


def boundary_strata(seed, per_stratum, domain, *, excluded=None):
    """Scrambled Halton strata. Report any infeasible strata at their lower bounds.

    A stratum of several parts (a batch stratum has one for every size class) names a part
    it cannot hold as ``<stratum> <part>``, and itself when it holds none of them.
    """
    from scipy.stats import qmc

    if not per_stratum:
        return []
    rng = np.random.default_rng(seed)
    out = []
    box = domain["box"]
    k = box["k"][1]
    cus = domain["compute_units"]

    def draw(name, offset, low, high, adjust=None, *, count=per_stratum, at=None, part=None):
        literal = dict(zip(AXES, low))
        named = f"{name} {part}" if part else name  # what an exclusion is recorded under
        # A corner below the least size a kernel reads moves up to it, so the stratum is kept.
        low = [max(value, box[axis][0]) for axis, value in zip(AXES, low)]
        if adjust is None and any(least > limit for least, limit in zip(low, high)):
            if excluded is not None:  # every size of the stratum is below the domain
                excluded[named] = outside_reason(literal, domain)
            return []
        minimum = dict(zip(AXES, low))
        if at and FLOOR in domain:
            # Beside a floor the stratum is judged where ``adjust`` puts its sizes (``at``,
            # K = 0 of the epilogue). The ceilings are not those of its raised least sizes,
            # so limits taken at K = 1 would stop short of sizes the stratum holds.
            minimum.update(at)
        reason = outside_reason(minimum, domain)
        if reason:
            if FLOOR in domain:
                # The stratum starts at the least sizes the floor raised. Where the corner
                # it starts at without the floor fits the domain without it, the floor alone
                # keeps the stratum out, and the reason is the floor's, not a cap's.
                origin = {**literal, **(at or {})}
                if outside_reason(origin, unfloored(domain)) is None:
                    reason = outside_reason(origin, domain) or reason
            if excluded is not None:
                excluded[named] = reason
            return []
        limits = [
            hi if axis in (at or ()) and FLOOR in domain else _upper(domain, minimum, axis, hi)
            for axis, hi in zip(AXES, high)
        ]
        sampler = qmc.Halton(d=4, scramble=True, seed=seed + offset)
        try:
            return _sample(sampler, count, low, limits, domain, name, adjust)
        except ValueError as error:
            if excluded is None:
                raise
            excluded[named] = str(error)
            return []

    def draw_parts(name, offset, parts):
        """A stratum of ``parts``, each ``(part, low, high, adjust)``, which share its draws
        in turn. A part the domain cannot hold is named with the stratum; a stratum none of
        whose parts it holds is named itself, with the reason of its first part."""
        found = []
        for place, (part, low, high, adjust) in enumerate(parts):
            count = len(range(place, per_stratum, len(parts)))
            if count:  # with fewer draws than parts, the first parts get them
                found += draw(name, offset + place, low, high, adjust, count=count, part=part)
        if not found and excluded is not None:
            reasons = [excluded.pop(f"{name} {part}", None) for part, *_ in parts]
            reasons = [reason for reason in reasons if reason]
            if reasons:
                excluded[name] = reasons[0]
        return found

    tiny = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33)
    for axis, name in enumerate(("tiny_m", "tiny_n")):
        # A value no kernel reads is named and left out; the stratum keeps its count on the
        # values that are left, each with the draws of its own place in the list.
        kept = []
        for index, value in enumerate(tiny):
            if value >= box[AXES[axis]][0]:
                kept.append((index, value))
            elif excluded is not None:
                corner = dict(zip(AXES, (64, 64, 64, 1)), **{AXES[axis]: value})
                excluded[f"{name} = {value}"] = outside_reason(corner, domain)
        # Condition the partner sizes on the actual tiny dimension before testing the budget.
        for place, (index, value) in enumerate(kept[:per_stratum]):
            low, high = [64, 64, 64, 1], [32768, 32768, 32768, cus]
            low[axis] = high[axis] = value
            count = len(range(place, per_stratum, len(kept)))
            partners = draw(name, 100 + 2 * index + axis, low, high, count=count)
            if not partners:
                # The values a floor passed over are named one by one, each with its own
                # reason. What stops the first value left says nothing of them, so it is
                # said of that value and those above it, not of the stratum.
                first = index if FLOOR in domain else place
                if first and excluded is not None and name in excluded:
                    excluded[f"{name} >= {value}"] = excluded.pop(name)
                break
            out += partners

    memory = domain["memory"]
    prime_max = min(
        16383, math.isqrt(8 * memory["budget_bytes"] // sum(memory["element_bits"].values()))
    )

    sides = ("m", "n", "k")
    floored_ = FLOOR in domain
    # Without a floor the sides range over what the memory holds, the common ceiling; a side
    # whose box starts above 1 ranges from there to where it ends beside the others' least.
    spans = {axis: (2, prime_max) for axis in sides}
    if not floored_:
        corner = {axis: max(2, box[axis][0]) for axis in sides}
        corner["batch"] = box["batch"][0]
        for axis in sides:
            if box[axis][0] > 1:
                spans[axis] = (box[axis][0], _upper(domain, corner, axis, 16383))
    # A least size of 2 that a floor raised takes no prime from a side; one above 2 does.
    raised = [axis for axis in sides if floored_ and box[axis][0] > 2]

    def primes(shape):
        if not raised:
            # No floor, or one that takes no prime from a side. These are the calls a domain without
            # a floor makes, so the stratum runs out of proposals only where that one does.
            for axis, (low, high) in spans.items():
                shape[axis] = _prime(high, rng, low)
            return
        # The common ceiling may lie below a raised least size, and ceilings the sides reach
        # one at a time they do not reach together. So the primes are drawn one after
        # another, each from its least size up to where its side ends beside the primes
        # drawn before it and the least primes of the sides still to come (at most 16383 for
        # a raised side, the common ceiling for another). Every triple then fits whenever
        # the least one does.
        size = {axis: _least_prime(max(2, box[axis][0])) for axis in sides}
        size["batch"] = shape["batch"]
        for axis in sides:
            high = _upper(domain, size, axis, 16383 if axis in raised else prime_max)
            size[axis] = shape[axis] = _prime(high, rng, max(2, box[axis][0]))

    def odd(shape):
        for axis in ("m", "n", "k"):
            shape[axis] |= 1

    def square(shape):
        side = shape["n"] = shape["m"]
        shape["k"] = side // 2
        limit = _upper(domain, shape, "k", 3 * side // 2)
        shape["k"] = int(rng.integers(side // 2, limit + 1))

    def cube(shape):
        shape["n"] = shape["k"] = shape["m"]

    def either_side():
        """M and N change places at every other proposal. No random number is taken."""
        turn = itertools.count()

        def swap(shape):
            if next(turn) % 2:
                shape["m"], shape["n"] = shape["n"], shape["m"]

        return swap

    def power_of_two(shape):
        shape["batch"] = 1 << max(1, round(math.log2(shape["batch"])))

    def least_primes(shape):
        for axis in AXES:
            shape[axis] = _least_prime(shape[axis])

    def tile_saturation():
        """The batch count at which the reference tiles of the matrix fill the compute units,
        one below it and one above it, in turn."""
        turn = itertools.count()

        def saturate(shape):
            tiles = -(-shape["m"] // REFERENCE_TILE) * -(-shape["n"] // REFERENCE_TILE)
            shape["batch"] = max(1, -(-cus // tiles) + next(turn) % 3 - 1)

        return saturate

    out += draw("prime", 0, (2, 2, 2, 1), (2, 2, 2, 1), primes)
    out += draw("unaligned", 1, (65, 65, 65, 1), (16383, 16383, 16383, cus), odd)
    out += draw("long_k", 2, (1, 1, 8192, 1), (1024, 1024, 65536, cus))
    out += draw("short_k", 3, (1024, 1024, 1, 1), (32768, 32768, 128, cus))
    out += draw("skinny_m", 4, (1, 2048, 256, 1), (64, 32768, 16384, cus))
    out += draw("skinny_n", 5, (2048, 1, 256, 1), (32768, 64, 16384, cus))
    out += draw("large_square", 6, (2048, 2048, 1024, 1), (16384, 2048, 1024, 1), square)

    t = REFERENCE_TILE
    for offset, (name, beyond) in enumerate(LARGE.items(), 7):
        low = [LARGE_EDGE[axis] + 1 if axis in beyond else 1 for axis in AXES]
        high = [box[axis][1] if axis in beyond else SMALL_EDGE[axis] for axis in AXES]
        out += draw(name, offset, low, high)
    offset = 7 + len(LARGE)
    out += draw("batch_saturation", offset, (1, 1, 1, max(1, cus - 1)), (t, t, k, cus + 1))

    # The batch strata. Their matrices stay within what a batched call usually holds.
    d = BATCH_DIMENSION_MAX
    side = t * max(2, math.isqrt(cus // 2))  # at most half the compute units in one matrix
    out += draw(
        "batch_tile_saturation", 200, (t + 1, t + 1, 16, 1), (side, side, d, 1), tile_saturation()
    )
    edges = (*BATCH_EDGES, BATCH_TYPICAL_MAX)
    for index, name in enumerate(BATCH_STRATA):
        first, last = edges[index] + 1, edges[index + 1]
        classes = (
            ("general", (16, 16, 16), (d, d, d), None),
            ("cube", (16, 16, 16), (d, d, d), cube),
            ("unaligned", (65, 65, 65), (d - 1, d - 1, d - 1), odd),
            ("tiny", (1, 64, 64), (33, d, d), either_side()),
            ("skinny", (1, 2048, 256), (64, 32768, 16384), either_side()),
            ("long_k", (1, 1, 8192), (1024, 1024, 65536), None),
        )
        parts = [
            (part, (*low, first), (*high, last), adjust) for part, low, high, adjust in classes
        ]
        out += draw_parts(name, 210 + 10 * index, parts)
    typical = (16, 16, 16, 2), (d, d, d, BATCH_TYPICAL_MAX)
    out += draw("batch_power_of_two", 250, *typical, power_of_two)
    # The batched counterparts of ``prime`` and ``large_square``, which are single GEMMs.
    # 2^17 - 1 is a prime, so the least prime at or above a draw stays a typical batch count.
    out += draw("batch_prime", 251, typical[0], (d, d, d, BATCH_TYPICAL_MAX - 1), least_primes)
    out += draw("batch_large_square", 252, (2048, 2048, 1024, 2), (16384, 2048, 1024, 64), square)
    if EPILOGUE_ONLY in domain:
        out += draw(
            EPILOGUE_ONLY,
            offset + 1,
            (1, 1, 1, 1),
            (LARGE_EDGE["m"], LARGE_EDGE["n"], 1, cus),
            lambda shape: shape.update(k=0),
            at={"k": 0},
        )
    elif excluded is not None:
        excluded[EPILOGUE_ONLY] = "the recorded domain has no K = 0"
    return dedupe(out)


def exclude(shapes, reserved):
    """``shapes`` without any size of ``reserved`` (after integer rounding)."""
    taken = {key(shape) for shape in reserved}
    return [shape for shape in shapes if key(shape) not in taken]


def refinements(base, domain):
    """One-axis neighbours, including the joint limit with the other three axes fixed."""
    for axis in AXES:
        lo, hi = domain["box"][axis]
        if axis == "k" and EPILOGUE_ONLY in domain:
            lo = 0
        hi = _upper(domain, base, axis, hi)
        value = base[axis]
        nearby = [value - 1, value + 1]
        for scale in (0.5, 0.2, 0.05):
            nearby.extend(round(value * math.exp(sign * scale)) for sign in (-1, 1))
        for candidate in nearby:
            yield {**base, axis: min(hi, max(lo, candidate)), "stratum": "worst_case_local"}


def dedupe(shapes):
    seen, out = set(), []
    for shape in shapes:
        size = key(shape)
        if size not in seen:
            seen.add(size)
            out.append(shape)
    return out


def regime(shape, ridge):
    """Aspect, arithmetic intensity, batch bucket (``batch_bucket``) and reference-tile
    saturation."""
    m, n, k, batch = key(shape)
    ratio = math.log2(m / n)
    aspect = "tall" if ratio > 2 else "wide" if ratio < -2 else "balanced"
    intensity = 2.0 * m * n * k * batch / shape["bytes"]
    level = "memory" if intensity < ridge / 4 else "compute" if intensity >= ridge else "mixed"
    tiles = math.ceil(m / REFERENCE_TILE) * math.ceil(n / REFERENCE_TILE) * batch
    saturation = "saturated" if tiles >= shape["cus"] else "starved"
    return f"{aspect}/{level}/{batch_bucket(batch)}/{saturation}"


def pooled(regimes, least=REGIME_SIZES):
    """The regimes of the sizes of one sample as its statistics group them, one name for
    every size.

    The batched regimes of one aspect, intensity and saturation differ in their batch bucket
    alone. Those with the fewest sizes in the sample are merged, the smallest first, until
    the merged regime has ``least`` sizes or holds every batched size of the three. It takes
    ``batched`` in place of a bucket. Every regime of batched sizes then has ``least`` sizes,
    unless all the batched sizes of its aspect, intensity and saturation are fewer, which
    were one regime before the buckets. A bucket with ``least`` sizes that is not needed for
    that keeps its name, and so does every regime of single GEMMs. A name that is no regime
    of ``regime`` is kept as it is.
    """
    regimes = list(regimes)
    counts = collections.Counter(regimes)
    classes = {}  # (aspect, intensity, saturation): {the regime of each batched bucket: sizes}
    for name, count in counts.items():
        parts = name.split("/")
        if len(parts) == 4 and parts[2] in BATCH_BUCKETS[1:]:
            classes.setdefault((parts[0], parts[1], parts[3]), {})[name] = count
    merged = {}
    for (aspect, level, saturation), found in classes.items():
        taken, total = [], 0
        for name in sorted(found, key=lambda name: (found[name], name)):
            if found[name] >= least and (total >= least or not taken):
                break
            taken.append(name)
            total += found[name]
        if len(taken) > 1:  # one bucket alone is no merge, and keeps its name
            merged.update(dict.fromkeys(taken, f"{aspect}/{level}/{BATCHED}/{saturation}"))
    return [merged.get(name, name) for name in regimes]


def to_problems(shapes):
    return [{axis: shape[axis] for axis in AXES} for shape in shapes]
