# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
################################################################################
"""gfx1250 StreamK + wave-separated TDM SGPR-budget regression coverage (CPU-only).

Two invariants, both asserted on fully generated kernels rather than on mocked
sub-module names:

1. **SGPR budget.** ``sgprPool.size()`` must stay within ``regCaps["MaxSgpr"]``
   (106 on gfx1250) and ``states.overflowedResources`` must be 0. When the pool
   overflows, ``checkResources`` does not fail the build -- it rewrites the kernel
   body into ``s_endpgm // overflowed resources`` wrapped in ``.if 0``, so the
   kernel launches, writes nothing, and only shows up as a numerical mismatch in
   a GPU test.

2. **WaveIdx liveness.** ``.set sgprWaveIdx, UNDEF`` precedes the unroll loop and
   no ``s[sgprWaveIdx]`` reference may appear after it. The emitter runs no
   assembler, so ``err == 0``
   says nothing about symbol liveness -- an unaccounted-for parity consumer
   emitting a symbolic read past the undefine has to be caught explicitly here.

Scoped to the wave-separated TDM path (``enableTDMA and enableTDMB and
NumWaves > 1``), since the plain TDM path legitimately reads WaveIdx once and
then undefines it in the same prologue.

Run for MX-FP8 and MX-FP4 inputs, matching the two GPU tests that regressed. Both
currently land on the same pool sizes (83 to 97 of 106); FP4 is covered because
it reaches them through a different allocation path -- different global-read widths,
LDS layout and scale-block bookkeeping -- that could drift away from FP8.

NOTE on the tight corner: PAP1/PGL1/StrategyStreamK/PGR1/SIA0 sits at 97 of 106, i.e. nine
spare SGPRs. The uniform-summation-order selector (bit 29 of
``MagicShiftItersPerTile``, which chooses between the historical global "first-E"
Stream-K K-split mapping and the per-tile extra-iters mapping) deliberately does
NOT consume one: it is tested in place with ``s_bitcmp1_b32`` at each of the three
divergence sites in ``Components/StreamK.py`` rather than held in a persistent
register. On this VGPR-cache path the ``v_readfirstlane_b32`` target is a transient
released before ``skTiles``/``skGrid`` are acquired, so it does not raise the peak
either. The assertions below deliberately pin only ``<= MaxSgpr`` and
``overflowedResources == 0``, never the exact sizes.

Only the PrefetchAcrossPersistent=0 / PrefetchGL2=0 variants are generated with the
StaggerU code; those are the ones the stagger prologue and the WrapUA hoist are
checked on.

The second half of the file measures the SGPR peak of each persistent-kernel feature
(TDMIterateMode, PrefetchGL2SAddr, LDSSegmentBRotate, TDMStoreInst, paired
LDSSegmentInterleave, a cluster, PrefetchAcrossPersistent) under DataParallel and StreamK,
alone and on the tight corner; see "Persistent-kernel SGPR budget, feature by feature".

CPU-only: no GPU required.
"""

import itertools
import os
import re

import pytest

import codegen_harness as _ch
import config_harness as _cfgh

pytestmark = pytest.mark.unit

_ARCH = "gfx1250"

_DATA_DIR = os.path.join(
    os.path.dirname(__file__), "data", "test_data", "_designed", "gfx1250"
)

# The fork axes both designed configs sweep, in variant-key order. This is the single
# source of truth: the expected variant set and the emit limit are both derived from
# it, so the count can never agree while the set silently drifts.
#
# Why pinning the set matters: the limit handed to the harness is also a truncation
# (config_harness slices the permutation list), and constructLazyForkPermutations
# walks the fork list in reverse, so the first-listed fork parameter varies fastest.
# Widening any fork list ahead of PrefetchGL2 in the YAML could fill the first N
# permutations with PrefetchGL2=0 only -- the count assertion would still pass while
# the tight corner went untested.
_FORK_AXES = (
    ("PAP", "PrefetchAcrossPersistent", (0, 1)),
    ("PGL", "PrefetchGL2", (0, 1)),
    ("Strategy", "TileProcessingStrategy", ("StreamK", "DataParallel")),
    ("PGR", "PrefetchGlobalRead", (1, 2)),
    ("SIA", "ScheduleIterAlg", (0, 4)),
)


def _variant_key(lookup):
    """Render a variant label from a per-axis value lookup."""
    return "/".join(f"{label}{lookup(param)}" for label, param, _ in _FORK_AXES)


_EXPECTED_VARIANTS = frozenset(
    "/".join(f"{label}{value}" for (label, _, _), value in zip(_FORK_AXES, combo))
    for combo in itertools.product(*(values for _, _, values in _FORK_AXES))
)

# MUST equal the true fork product, or the harness truncates and the missing
# permutations are never emitted.
_EXPECTED_KERNELS = len(_EXPECTED_VARIANTS)

# The tightest variant: 97 of 106 SGPRs. If this one is ever missing from the sweep,
# the budget assertion is running with more spare headroom than the sweep can reach.
_TIGHT_VARIANT = "PAP1/PGL1/StrategyStreamK/PGR1/SIA0"

assert _TIGHT_VARIANT in _EXPECTED_VARIANTS, (
    f"_TIGHT_VARIANT {_TIGHT_VARIANT!r} is not in the _FORK_AXES product -- it went "
    "stale when the axes changed. Fix it to name the tightest surviving variant "
    "rather than deleting this check."
)

_CONFIGS = {
    "mxf8": os.path.join(_DATA_DIR, "streamk_tdm_prefetchgl2.yaml"),
    "mxf4": os.path.join(_DATA_DIR, "streamk_tdm_prefetchgl2_f4.yaml"),
}

_UNDEF_RE = re.compile(r"^\s*\.set\s+sgprWaveIdx\s*,\s*UNDEF\s*$", re.MULTILINE)
_WAVEIDX_READ_RE = re.compile(r"s\[sgprWaveIdx\]")
_STAGGER_PARITY_READ_RE = re.compile(
    r"^\s*s_bitcmp1_b32 s\[sgprWaveIdx\].*// check wave parity", re.MULTILINE
)
_LOOP_BEGIN_RE = re.compile(r"^label_LoopBeginL:", re.MULTILINE)
_LOOP_END_RE = re.compile(r"^label_LoopEndL:", re.MULTILINE)
_SERIAL_RFL_RE = re.compile(
    r"v_readfirstlane_b32\s+\S+,\s*v\[(?:vgprSerial(?:-256)?|vgprSerial)\]"
)
_NAMED_ARGTYPE_CMP_RE = re.compile(
    r"""SCmpEQU32\s*\(\s*src0\s*=\s*sgpr\(\s*['"]ArgType['"]\s*\)"""
)
_TENSILE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)


def _emit_with_reg_state(config_path, arch, limit):
    """Emit kernels, returning per-kernel assembly *and* register-pool state.

    ``config_harness.emit_kernels_from_config`` returns only ``(base, src, err)``;
    the SGPR budget assertion needs ``sgprPool.size()`` /
    ``states.overflowedResources`` / ``regCaps["MaxSgpr"]``, which live on the
    writer. Drive the same emit path and snapshot them per kernel.
    """
    import rocisa  # noqa: F401
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.SolutionStructs.Naming import getKernelFileBase
    from tensilelite.create_library.run import (
        generateKernelObjectsFromSolutions,
        processKernelSource,
    )

    assembler, isaInfoMap = _cfgh._toolchain_for(arch)
    results = []
    with _cfgh._isolated_globals_with_isa(isaInfoMap):
        solutions = _cfgh._solutions_from_config_unguarded(
            config_path, assembler, isaInfoMap, limit_solutions=limit
        )
        kernels = generateKernelObjectsFromSolutions(solutions)
        kernels = sorted(kernels, key=lambda k: getKernelFileBase(False, k))[:limit]
        kwa = KernelWriterAssembly(assembler, DebugConfig())
        for kernel in kernels:
            ri = _ch._init_rocisa_for(kernel)
            base = _ch._prepare_kernel(kernel, False)
            res = processKernelSource(kwa, ri.getData(), ri.getOutputOptions(), False, kernel)
            src = res.src
            if isinstance(src, (bytes, bytearray)):
                src = src.decode(errors="replace")
            results.append(
                {
                    "base": base,
                    "src": _cfgh.with_symbol_names(src or ""),
                    "variant": _variant_key(lambda param: kernel[param]),
                    "waveSeparated": bool(
                        kernel["enableTDMA"] and kernel["enableTDMB"] and kernel["NumWaves"] > 1
                    ),
                    "staggerUCode": kwa.states.staggerUCode,
                    "runtimeStaggerU": bool(
                        kernel["StaggerU"] or kernel["InternalSupportParams"]["SupportCustomStaggerU"]
                    ),
                    "poolSize": kwa.sgprPool.size(),
                    "maxSgpr": kwa.states.regCaps["MaxSgpr"],
                    "overflowed": kwa.states.overflowedResources,
                }
            )
    return results


@pytest.fixture(scope="module", params=sorted(_CONFIGS))
def emitted(request):
    results = _emit_with_reg_state(_CONFIGS[request.param], _ARCH, _EXPECTED_KERNELS)
    dtype = request.param

    got = {r["variant"] for r in results}
    missing = _EXPECTED_VARIANTS - got
    unexpected = got - _EXPECTED_VARIANTS
    assert not missing and not unexpected, (
        f"{dtype}: the emitted sweep is not the expected fork product. "
        f"Missing variants: {sorted(missing)}. Unexpected variants: {sorted(unexpected)}. "
        f"{_TIGHT_VARIANT} is the tight corner -- if it is in the missing list, every "
        "assertion below is running on kernels with spare SGPR headroom and proves "
        "nothing. The emit limit is also a truncation, so widening a fork list in the "
        "YAML without updating _FORK_AXES silently drops permutations."
    )
    assert _TIGHT_VARIANT in got, f"{dtype}: tight corner {_TIGHT_VARIANT} not emitted"
    assert len(results) == _EXPECTED_KERNELS, (
        f"{dtype}: expected {_EXPECTED_KERNELS} kernels from the fork product, "
        f"got {len(results)} (duplicate variants?)"
    )
    assert all(r["waveSeparated"] for r in results), (
        f"{dtype}: config no longer selects the wave-separated TDM path: "
        f"{[(r['variant'], r['waveSeparated']) for r in results]}"
    )
    return results


def test_streamk_tdm_prefetchgl2_stays_within_sgpr_budget(emitted):
    """No variant in the fork product may exceed the gfx1250 SGPR cap."""
    over = [
        (r["variant"], r["poolSize"], r["maxSgpr"])
        for r in emitted
        if r["poolSize"] > r["maxSgpr"]
    ]
    assert not over, (
        "SGPR pool exceeded MaxSgpr for (variant, poolSize, maxSgpr): %s. "
        "checkResources replaces such kernels with s_endpgm, so they silently "
        "write nothing at runtime." % over
    )

    flagged = [(r["variant"], r["overflowed"]) for r in emitted if r["overflowed"] != 0]
    assert not flagged, f"states.overflowedResources != 0 for: {flagged}"


def test_streamk_tdm_prefetchgl2_emits_real_kernel_bodies(emitted):
    """An overflowed kernel is body-less; assert every variant kept its body."""
    for r in emitted:
        src, variant = r["src"], r["variant"]
        assert "overflowed resources" not in src, (
            f"{variant}: kernel body replaced by the resource-overflow stub"
        )
        assert re.search(r"^\s*\.if\s+0\s*$", src, re.MULTILINE) is None, (
            f"{variant}: kernel body wrapped in '.if 0' by checkResources"
        )
        m = re.search(r"\.amdhsa_next_free_sgpr\s+(\d+)", src)
        assert m is not None, f"{variant}: no .amdhsa_next_free_sgpr in emitted source"
        assert int(m.group(1)) <= r["maxSgpr"], (
            f"{variant}: .amdhsa_next_free_sgpr={m.group(1)} exceeds "
            f"MaxSgpr={r['maxSgpr']}"
        )


def test_streamk_tdm_general_batch_dereferences_inputs_before_first_load(emitted):
    """Wave-separated TDM loads A[batch]/B[batch] before the first tensor load."""
    for r in emitted:
        src, variant = r["src"], r["variant"]
        first_load = src.index("tensor_load_to_lds")
        prologue = src[:first_load]
        for tc in ("A", "B"):
            pointer_load = f"load {tc} matrix address from pointer array"
            assert pointer_load in prologue, (
                f"{variant}: TDM {tc} loads the selected matrix from the pointer array"
            )
            batch_offset_load = f"load batchOffset{tc} from kernel args"
            batch_offset_apply = f"apply batchOffset{tc} (low)"
            assert batch_offset_load in prologue
            assert batch_offset_apply in prologue
            assert prologue.index(pointer_load) < prologue.index(batch_offset_load)
            assert prologue.index(batch_offset_load) < prologue.index(batch_offset_apply)
        pointer_loads = sum(
            prologue.count(f"load {tc} matrix address from pointer array")
            for tc in ("A", "B")
        )
        suppressed_strides = prologue.count(
            "general batch uses an already-dereferenced matrix base"
        )
        assert suppressed_strides == pointer_loads, (
            f"{variant}: {suppressed_strides} suppressed batch strides for "
            f"{pointer_loads} dereferenced A/B pointers; MXSA/MXSB must retain "
            "their direct-pointer batch strides"
        )
        for tc in ("MXSA", "MXSB"):
            assert f"load {tc} matrix address from pointer array" not in prologue


def test_streamk_tdm_no_waveidx_read_after_undefine(emitted):
    """WaveIdx is released before the unroll loop and never read after UNDEF.

    Later parity uses ArgType bit 8 (or Serial remat).
    """
    for r in emitted:
        src, variant = r["src"], r["variant"]
        undef = _UNDEF_RE.search(src)
        assert undef is not None, (
            f"{variant}: sgprWaveIdx is never undefined, so it stays checked out "
            "across the whole kernel"
        )
        begin = _LOOP_BEGIN_RE.search(src)
        assert begin is not None, f"{variant}: missing label_LoopBeginL"
        assert undef.start() < begin.start(), (
            f"{variant}: sgprWaveIdx is still checked out in the unroll loop"
        )
        trailing = src[undef.end():]
        leaked = _WAVEIDX_READ_RE.findall(trailing)
        assert not leaked, (
            f"{variant}: {len(leaked)} s[sgprWaveIdx] reference(s) emitted after "
            ".set sgprWaveIdx, UNDEF -- a parity consumer missed ArgType bit 8 "
            "or the Serial remat fallback"
        )


def test_streamk_tdm_stagger_prologue_keeps_cheap_parity_read(emitted):
    """The stagger prologue must still read parity from s[sgprWaveIdx] directly.

    Guards the other direction: releasing WaveIdx before calculateStagger would
    silently downgrade the prologue to the vgpr("Serial") recompute.
    """
    for r in emitted:
        if not r["staggerUCode"]:
            continue
        src, variant = r["src"], r["variant"]
        undef = _UNDEF_RE.search(src)
        assert undef is not None, f"{variant}: sgprWaveIdx is never undefined"
        prologue = src[: undef.end()]
        assert _STAGGER_PARITY_READ_RE.search(prologue), (
            f"{variant}: no direct s[sgprWaveIdx] parity read before the release; "
            "the stagger prologue lost its fast path"
        )


def test_staggeru_code_follows_the_named_parameters(emitted):
    """The StaggerU code is generated exactly where the named parameters allow StaggerU,
    and derivation has turned the run-time StaggerU off everywhere else."""
    for r in emitted:
        variant = r["variant"]
        assert r["staggerUCode"] == variant.startswith("PAP0/PGL0/"), variant
        assert ("sgprStaggerUIter" in r["src"]) == r["staggerUCode"], variant
        assert r["staggerUCode"] or not r["runtimeStaggerU"], variant


def test_streamk_tdm_wrapua_hoisted_before_kloop(emitted):
    """A/B WrapU is selected once before the unroll loop, while WaveIdx is live.

    MX scale WrapUMXSA/WrapUMXSB stay in-loop (hoistedWrapUSel=False): those
    offsets use scale strides, so an A/B-selected WrapU would wrap the scale
    descriptor to the wrong address. Peak SGPR must stay at the 106 cap.
    """
    for r in emitted:
        src, variant = r["src"], r["variant"]
        begin = _LOOP_BEGIN_RE.search(src)
        assert begin is not None, f"{variant}: missing label_LoopBeginL"
        prologue = src[: begin.start()]
        if r["staggerUCode"]:
            assert "hoist: WrapUA = parity ? WrapUB" in prologue, (
                f"{variant}: WrapUA wave-parity select was not hoisted before the K-loop"
            )
        else:
            assert "sgprWrapUA" not in src, f"{variant}: StaggerU code emitted"
        if variant == _TIGHT_VARIANT:
            assert r["poolSize"] <= 106, (
                f"{variant}: poolSize={r['poolSize']} exceeds MaxSgpr 106"
            )
            assert r["overflowed"] == 0, (
                f"{variant}: overflowedResources={r['overflowed']}"
            )


def _unroll_loop_body(src):
    begin = _LOOP_BEGIN_RE.search(src)
    end = _LOOP_END_RE.search(src)
    assert begin is not None and end is not None and end.start() > begin.end()
    return src[begin.end() : end.start()]


def test_streamk_tdm_kloop_has_no_serial_readfirstlane(emitted):
    """WrapUA hoist + ArgType bit-8 pack: zero Serial v_readfirstlane in the K-loop.

    A/B wrap is preselected into WrapUA; MX (and remaining parity sites) use
    s_bitcmp1 ArgType, 8. Peak must stay <= 106 on the tight variant.
    """
    for r in emitted:
        src, variant = r["src"], r["variant"]
        body = _unroll_loop_body(src)
        serial_rfl = _SERIAL_RFL_RE.findall(body)
        get_tid = [
            ln for ln in body.splitlines()
            if "v_readfirstlane" in ln and "get tId" in ln
        ]
        assert not serial_rfl and not get_tid, (
            f"{variant}: in-loop Serial v_readfirstlane "
            f"(serial={serial_rfl}, get tId={get_tid})"
        )
        assert ("hoist: WrapUA = parity ? WrapUB" in src) == r["staggerUCode"], (
            f"{variant}: WrapUA hoist comment"
        )
        if r["staggerUCode"]:
            assert re.search(r"s_bitcmp1_b32 s\[sgprArgType\],\s*(?:8|0x8)\b", body), (
                f"{variant}: MX/loop parity did not use s_bitcmp1 ArgType bit 8"
            )
        if variant == _TIGHT_VARIANT:
            assert r["poolSize"] <= 106, (
                f"{variant}: poolSize={r['poolSize']} exceeds MaxSgpr 106"
            )
            assert r["overflowed"] == 0, (
                f"{variant}: overflowedResources={r['overflowed']}"
            )


def test_named_argtype_compares_go_through_mask_helper():
    """Every named SCmpEQU32 of sgpr ArgType must use cmpNamedArgTypeEq (mask 0xFF).

    Pre-pack compares of the temporary sgprArgType (kernarg decode) are excluded:
    they run before the named copy and before pack.
    """
    hits = []
    for rel in (
        os.path.join("KernelWriterAssembly.py"),
        os.path.join("Components", "StreamK.py"),
        os.path.join("Components", "GSU.py"),
        os.path.join("KernelWriter.py"),
    ):
        path = os.path.join(_TENSILE_ROOT, rel)
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        for i, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            if _NAMED_ARGTYPE_CMP_RE.search(line):
                hits.append(f"{rel}:{i}:{line.strip()}")
    assert not hits, (
        "named SCmpEQU32(sgpr(\"ArgType\"), ...) must go through cmpNamedArgTypeEq "
        "(mask 0xFF). Hits: %s" % hits
    )



# The GL2 prefetch of a StreamK work item has to start at the work item's own
# first K iteration, StreamKLocalStart unroll steps into the tile, as its TDM
# loads do. StreamK forces GlobalSplitU=0, so without this offset the prefetch
# starts at K=0 for every split of the tile. DataParallel work items always start
# at K=0 and do not allocate StreamKLocalStart.
_GL2_PREFETCH_TENSORS = ("A", "B", "MXSA", "MXSB")


def _gl2_kstart_mul_re(tc):
    return re.compile(
        r"s_mul_i32\s+s\d+,\s*s\[sgprStreamKLocalStart\],\s*s\[sgprGL2PrefetchInc%s\]" % tc
    )


def test_streamk_gl2_prefetch_starts_at_work_item_k_start(emitted):
    """Each prefetched tensor's start address adds StreamKLocalStart * GL2PrefetchInc."""
    for r in emitted:
        variant, src = r["variant"], r["src"]
        offsetExpected = "PGL1" in variant and "StrategyStreamK" in variant
        for tc in _GL2_PREFETCH_TENSORS:
            found = _gl2_kstart_mul_re(tc).search(src) is not None
            assert found == offsetExpected, (
                f"{variant}: GL2 prefetch K-start offset for {tc} "
                f"{'missing' if offsetExpected else 'unexpectedly emitted'}"
            )


################################################################################
# Persistent-kernel SGPR budget, feature by feature
################################################################################
# A persistent kernel (DataParallel or StreamK with StaticGrid work assignment) holds more
# SGPRs than the same non-persistent kernel, and several features add their own on top. A
# kernel that runs out is only found at code generation, so each feature is generated here
# under both persistent modes, on three carriers of increasing pressure, and its SGPR peak
# is measured.
#
# Every case is one fork permutation of the MX-FP8 config above with PrefetchGlobalRead=1
# and ScheduleIterAlg=0 (the tight corner's values), then the carrier's and the feature's
# parameters on top. A case has exactly one of four outcomes:
#
#   fits      the kernel generates with the feature active, sgprPool.size() <= MaxSgpr and
#             overflowedResources == 0. Its peak and headroom are recorded.
#   overflow  validation accepts the solution and code generation rejects it for SGPRs
#             (overflowedResources == 2). Listed in _BUDGET_OVERFLOWS; the peak recorded is
#             the one ForceGenerateKernel reaches, since generation otherwise stops at the
#             first allocation past the limit.
#   reject    validation refuses the combination before code generation. Listed in
#             _BUDGET_REJECTS with the rejection it must give.
#   fallback  validation accepts the solution but resolves the feature off. Listed in
#             _BUDGET_FALLBACKS. The kernel that results is not a measurement of the feature.
#
# The three tables are exact: a case that stops overflowing, stops being rejected or starts
# keeping its feature fails until it is taken out of its table, and a case that is in no
# table has to fit.
#
# The measured peaks are attached to each test as the properties sgpr_peak and
# sgpr_headroom (JUnit XML), and printed as one "SGPR budget" line per case (pytest -rA).

_BUDGET_CONFIG = _CONFIGS["mxf8"]

_BUDGET_MODES = {"streamk": "StreamK", "dp": "DataParallel"}

# What the feature is added to. "tight" is the tightest tested configuration
# (_TIGHT_VARIANT under StreamK); "gl2" is the tightest one left for the features that
# PrefetchAcrossPersistent excludes.
_BUDGET_CARRIERS = {
    "alone": {"PrefetchGL2": 0, "PrefetchAcrossPersistent": 0},
    "gl2": {"PrefetchGL2": 1, "PrefetchAcrossPersistent": 0},
    "tight": {"PrefetchGL2": 1, "PrefetchAcrossPersistent": 1},
}

# Fork parameters every case pins, before the carrier and the feature.
_BUDGET_COMMON = {"PrefetchGlobalRead": 1, "ScheduleIterAlg": 0}


def _feature(fork, active, mx=True):
    """fork: parameters the feature sets, with whatever it needs to be valid. active: the
    derived kernel state that shows the feature survived validation. mx: False drops the
    MX scales from the problem."""
    return {"fork": fork, "active": active, "mx": mx}


# TDMIterateMode is only accepted for a tensor whose LDS block is over the 1024-byte pad
# interval: DepthU 512 with a 4-wide vector on that tensor.
_ITERATE = {"DepthU": 512}
# B rotation needs MIWaveTile[1] / VectorWidthB == 2.
_BROTATE = {"LDSSegmentInterleave": 1, "LDSSegmentBRotate": 1, "VectorWidthB": 2}
# The interleave pairs each component's ping/pong buffers only on a layout that is not
# segment-aligned. The TDMIterateMode1 layout is one, so this case is that one plus the
# interleave and its swap masks (PairedTDMSwap, PairedTDMScaleSwap).
_PAIRED = dict(_ITERATE, VectorWidthA=4, TDMIterateMode=1, LDSSegmentInterleave=1)
# The config disables shadow init. Turning it back on keeps SrdD and SrdC live through
# the main loop, eight SGPRs, under the paired swap masks.
_SHADOW_INIT = {"ForceDisableShadowInit": False}

_BUDGET_FEATURES = {
    "none": _feature({}, {}),
    "TDMIterateMode1": _feature(dict(_ITERATE, VectorWidthA=4, TDMIterateMode=1), {"TDMIterateMode": 1}),
    "TDMIterateMode2": _feature(dict(_ITERATE, VectorWidthB=4, TDMIterateMode=2), {"TDMIterateMode": 2}),
    "TDMIterateMode3": _feature(
        dict(_ITERATE, VectorWidthA=4, VectorWidthB=4, TDMIterateMode=3), {"TDMIterateMode": 3}
    ),
    "PrefetchGL2SAddr": _feature(
        {"PrefetchGL2": 1, "PrefetchGL2SAddr": True}, {"PrefetchGL2": 1, "PrefetchGL2SAddr": True}
    ),
    "LDSSegmentBRotate-mx": _feature(_BROTATE, {"LDSSegmentBRotate": 1}),
    "LDSSegmentBRotate-nomx": _feature(_BROTATE, {"LDSSegmentBRotate": 1}, mx=False),
    "TDMStoreInst": _feature({"TDMStoreInst": True}, {"TDMStoreInst": True}),
    "PairedInterleave": _feature(
        _PAIRED, {"TDMIterateMode": 1, "LDSSegmentInterleave": 1, "pairedBuffers": True}
    ),
    "PairedInterleave-shadowinit": _feature(
        dict(_PAIRED, **_SHADOW_INIT),
        dict(_SHADOW_INIT, TDMIterateMode=1, LDSSegmentInterleave=1, pairedBuffers=True),
    ),
    "LDSSegmentBRotate-mx-shadowinit": _feature(
        dict(_BROTATE, **_SHADOW_INIT), dict(_SHADOW_INIT, LDSSegmentBRotate=1)
    ),
    "Cluster2x1": _feature({"ClusterDim": [2, 1]}, {"ClusterDim": [2, 1]}),
    "PrefetchAcrossPersistent": _feature(
        {"PrefetchAcrossPersistent": 1}, {"PrefetchAcrossPersistent": 1}
    ),
}

_BUDGET_CASES = [
    (mode, carrier, feature)
    for mode in _BUDGET_MODES
    for carrier in _BUDGET_CARRIERS
    for feature in _BUDGET_FEATURES
]

# (mode, carrier, feature) -> why code generation runs out of SGPRs today. No Solution rule
# refuses these: a tuning sweep drops the kernel and a library build stops on it. Quote the
# peak measured when the entry is written; the test reports the current one.
_BUDGET_OVERFLOWS = {
    ("streamk", "alone", "PairedInterleave-shadowinit"): (
        "108 of 106: runtime StaggerU is live here (StaggerUIter, four WrapU pairs and four "
        "GlobalReadIncs), TDMIterateMode 1 adds tdmAGroup2, shadow init keeps SrdD and SrdC "
        "and pairing adds the two swap masks, all defined before the grid arguments are "
        "released. The same kernel fits at 101 on the gl2 carrier, where StaggerU is off, "
        "and at 100 as DataParallel."
    ),
}

# (mode, carrier, feature) -> the rejection validation gives (a substring of it). All of
# them are features that exclude PrefetchAcrossPersistent, which the tight carrier has; the
# "gl2" carrier is their tightest measurable configuration.
_BUDGET_REJECTS = {
    ("streamk", "tight", "Cluster2x1"): "StreamK spatial clustering requires PrefetchAcrossPersistent=0",
}
for _mode in _BUDGET_MODES:
    _BUDGET_REJECTS.update({
        (_mode, "tight", "LDSSegmentBRotate-mx"): "LDSSegmentBRotate: PrefetchAcrossPersistent not supported",
        (_mode, "tight", "LDSSegmentBRotate-nomx"): "LDSSegmentBRotate: PrefetchAcrossPersistent not supported",
        (_mode, "tight", "LDSSegmentBRotate-mx-shadowinit"):
            "LDSSegmentBRotate: PrefetchAcrossPersistent not supported",
        (_mode, "tight", "TDMStoreInst"): "TDMStoreInst does not support PrefetchAcrossPersistent",
    })

# (mode, carrier, feature) -> why validation resolves the feature off. Paired LDS buffers
# keep their pairing with PrefetchAcrossPersistent, except on an MX kernel with shadow init.
_BUDGET_FALLBACKS = {
    (_mode, "tight", "PairedInterleave-shadowinit"): (
        "a PrefetchAcrossPersistent MX kernel with shadow init skips pairing "
        "(persistent_keeps_unpaired): the swap masks stay live across the tile handoff, "
        "and paired the StreamK kernel needs 107 of 106"
    )
    for _mode in _BUDGET_MODES
}


def _budget_config(mode, carrier, feature):
    """The designed MX-FP8 config narrowed to the one fork permutation of this case."""
    spec = _BUDGET_FEATURES[feature]
    config = _cfgh._load_config(_BUDGET_CONFIG)
    config["GlobalParameters"]["PrintSolutionRejectionReason"] = True
    problemType, sizeGroup = config["BenchmarkProblems"][0][:2]
    fork = {}
    for entry in sizeGroup["ForkParameters"]:
        fork.update(entry)
    if not spec["mx"]:
        for key in ("MXBlockA", "MXBlockB"):
            del problemType[key]
        for key in ("MXLoadInst", "MXScaleFormat"):
            del fork[key]
    values = dict(_BUDGET_COMMON, TileProcessingStrategy=_BUDGET_MODES[mode])
    values.update(_BUDGET_CARRIERS[carrier])
    values.update(spec["fork"])
    fork.update({key: [value] for key, value in values.items()})
    sizeGroup["ForkParameters"] = [{key: value} for key, value in fork.items()]
    return config


def _budget_active_state(kernel):
    """The derived state the features' `active` checks read."""
    state = {key: kernel[key] for spec in _BUDGET_FEATURES.values() for key in spec["active"]
             if key != "pairedBuffers"}
    state["ClusterDim"] = list(state["ClusterDim"])
    state["pairedBuffers"] = bool((kernel["LDSSegInterleaveOffsets"] or {}).get("pairedBuffers"))
    return state


def _budget_measure(mode, carrier, feature, configPath):
    """Derive and generate one case; returns its outcome and the SGPR numbers behind it."""
    import contextlib
    import io

    import rocisa  # noqa: F401
    import yaml
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import (
        generateKernelObjectsFromSolutions,
        processKernelSource,
    )

    spec = _BUDGET_FEATURES[feature]
    configPath.write_text(yaml.safe_dump(_budget_config(mode, carrier, feature)))

    def generate(kernel, **debug):
        kwa = KernelWriterAssembly(assembler, DebugConfig(**debug))
        ri = _ch._init_rocisa_for(kernel)
        _ch._prepare_kernel(kernel, False)
        res = processKernelSource(kwa, ri.getData(), ri.getOutputOptions(), False, kernel)
        src = res.src.decode(errors="replace") if isinstance(res.src, (bytes, bytearray)) else res.src
        return kwa, res, src or ""

    assembler, isaInfoMap = _cfgh._toolchain_for(_ARCH)
    log = io.StringIO()
    # One fork permutation: runBuildStages derives it inline, in this process, so a
    # rejection's reason is in `log`.
    with contextlib.redirect_stdout(log), _cfgh._isolated_globals_with_isa(isaInfoMap):
        solutions = _cfgh._solutions_from_config_unguarded(
            str(configPath), assembler, isaInfoMap, expected_fork_count=1
        )
        if not solutions:
            reasons = sorted({line.strip() for line in log.getvalue().splitlines()
                              if line.startswith("reject:")})
            return {"outcome": "reject", "reasons": reasons}

        kernels = generateKernelObjectsFromSolutions(solutions)
        assert len(kernels) == 1, [str(kernel) for kernel in kernels]
        kernel = kernels[0]
        assert kernel["TileProcessingStrategy"] == _BUDGET_MODES[mode]
        assert kernel["WorkAssignment"] == "StaticGrid"
        assert bool(kernel["ProblemType"]["MXBlockA"]) == spec["mx"]
        state = _budget_active_state(kernel)
        result = {"state": state}
        # The carrier has to survive as asked, or the case measures a different kernel.
        wanted = dict(_BUDGET_CARRIERS[carrier], **spec["fork"])
        carried = {key: state[key] for key in _BUDGET_CARRIERS[carrier]}
        assert carried == {key: wanted[key] for key in carried}, (carried, wanted)
        lost = {key: state[key] for key, value in spec["active"].items() if state[key] != value}
        if lost:
            return dict(result, outcome="fallback", lost=lost)

        kwa, res, src = generate(kernel)
        result.update(
            err=res.err,
            maxSgpr=kwa.states.regCaps["MaxSgpr"],
            overflowed=kwa.states.overflowedResources,
            reason=res.errReason,
            src=src,
        )
        if res.err == 0:
            return dict(result, outcome="fits", peak=kwa.sgprPool.size())
        # Generation stopped at the first allocation past the limit: generate the whole
        # kernel anyway to see how far past it the kernel ends up.
        forced, _, _ = generate(kernel, forceGenerateKernel=True)
        return dict(result, outcome="overflow", peak=forced.sgprPool.size())


def _budget_expected(case):
    tables = (("overflow", _BUDGET_OVERFLOWS), ("reject", _BUDGET_REJECTS),
              ("fallback", _BUDGET_FALLBACKS))
    found = [(outcome, table[case]) for outcome, table in tables if case in table]
    assert len(found) <= 1, f"{case} is in more than one expectation table: {found}"
    return found[0] if found else ("fits", None)


def test_budget_tables_name_real_cases():
    """A table entry whose case went away would otherwise sit there unnoticed."""
    known = set(_BUDGET_CASES)
    for table in (_BUDGET_OVERFLOWS, _BUDGET_REJECTS, _BUDGET_FALLBACKS):
        assert set(table) <= known, sorted(set(table) - known)
    # The tight carrier with no feature is the kernel _TIGHT_VARIANT names.
    assert _TIGHT_VARIANT == "PAP1/PGL1/StrategyStreamK/PGR1/SIA0"
    assert dict(_BUDGET_COMMON, **_BUDGET_CARRIERS["tight"]) == {
        "PrefetchGL2": 1, "PrefetchAcrossPersistent": 1, "PrefetchGlobalRead": 1,
        "ScheduleIterAlg": 0,
    }


@pytest.mark.parametrize(
    "mode,carrier,feature", _BUDGET_CASES, ids=["-".join(case) for case in _BUDGET_CASES]
)
def test_persistent_feature_sgpr_budget(mode, carrier, feature, tmp_path, record_property):
    case = (mode, carrier, feature)
    expected, why = _budget_expected(case)
    measured = _budget_measure(mode, carrier, feature, tmp_path / "case.yaml")
    outcome = measured["outcome"]
    label = "/".join(case)

    record_property("sgpr_outcome", outcome)
    if "peak" in measured:
        headroom = measured["maxSgpr"] - measured["peak"]
        record_property("sgpr_peak", measured["peak"])
        record_property("sgpr_headroom", headroom)
        print(f"SGPR budget {label}: {outcome}, peak {measured['peak']} of "
              f"{measured['maxSgpr']} (headroom {headroom})")
    else:
        detail = measured.get("reasons") or measured.get("lost")
        print(f"SGPR budget {label}: {outcome}, {detail}")

    if outcome == "reject":
        assert expected == "reject", (
            f"{label}: validation rejects this combination ({measured['reasons']}) where a "
            f"kernel was expected ({expected}). A reject is not a pass: record it in "
            "_BUDGET_REJECTS if it is intended."
        )
        assert any(why in reason for reason in measured["reasons"]), (
            f"{label}: rejected for {measured['reasons']}, not for {why!r}"
        )
        return

    if outcome == "fallback":
        assert expected == "fallback", (
            f"{label}: validation resolved the feature off ({measured['lost']}) where "
            f"{expected} was expected, so this kernel does not measure the feature. Record "
            "it in _BUDGET_FALLBACKS if it is intended."
        )
        return

    assert expected in ("fits", "overflow"), (
        f"{label}: expected {expected} ({why}) but the solution was derived with the feature "
        f"active ({outcome}, peak {measured['peak']}). Take the case out of its table."
    )

    if outcome == "overflow":
        assert measured["err"] == -2 and measured["overflowed"] == 2, (
            f"{label}: code generation failed for something other than SGPRs: "
            f"err={measured['err']}, overflowedResources={measured['overflowed']}, "
            f"{measured['reason']}"
        )
        assert "too many sgprs" in measured["reason"], measured["reason"]
        assert not measured["src"], f"{label}: a rejected kernel still produced source"
        assert expected == "overflow", (
            f"{label}: SGPR overflow, peak {measured['peak']} of {measured['maxSgpr']} "
            f"({measured['reason']}). The kernel is dropped from a tuning sweep and fails a "
            "library build. If this combination is known not to fit, record it in "
            "_BUDGET_OVERFLOWS with the reason."
        )
        return

    assert expected == "fits", (
        f"{label}: this combination now fits (peak {measured['peak']} of "
        f"{measured['maxSgpr']}) but is recorded as an expected overflow: {why}. Take it "
        "out of _BUDGET_OVERFLOWS."
    )
    assert measured["peak"] <= measured["maxSgpr"], (
        f"{label}: sgprPool.size()={measured['peak']} exceeds MaxSgpr={measured['maxSgpr']}"
    )
    assert measured["overflowed"] == 0, (
        f"{label}: overflowedResources={measured['overflowed']}"
    )
    src = measured["src"]
    assert "overflowed resources" not in src, f"{label}: body replaced by the overflow stub"
    declared = re.search(r"\.amdhsa_next_free_sgpr\s+(\d+)", src)
    assert declared is not None, f"{label}: no .amdhsa_next_free_sgpr in emitted source"
    assert int(declared.group(1)) <= measured["maxSgpr"], (
        f"{label}: .amdhsa_next_free_sgpr={declared.group(1)} exceeds "
        f"MaxSgpr={measured['maxSgpr']}"
    )
