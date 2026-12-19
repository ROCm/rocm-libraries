# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tail folding on persistent kernels: DataParallel and StreamK (gfx1250), fixed at codegen.

The host counts ceil(K/DU) iterations per tile (ContractionProblemGemm::getItersPerTile) for every persistent
kernel, and a tail-loop kernel hands the last one to its tail loop. A folding kernel runs it in the unroll loop:
DataParallel runs ItersPerTile, a StreamK work unit LocalEnd - LocalStart (clamped at 0). Each tile re-initializes
its TDM descriptors, so the K dim starts at K for a DataParallel tile and at K - StreamKLocalStart * DU for a StreamK
work unit; only the unit ending at ItersPerTile reaches the partial k-tile. Persistent kernels have GSU 0, so a
dim1 K dim (MX scale, data with K in dim1) steps one k-tile at a time. ReuseAcrossPersistent keeps its own folding.
"""

import re

import pytest

from test_tail_folding import _assemble, _check_borrow_pairs, _config, _dim1_config, _emit_one, \
  _kernel_name, _mx_config, _next_free_sgpr


pytestmark = pytest.mark.unit

SK_START = "// TailFolding: split start = start k-tile * DU, in the K dim field"
SK_CLAMP = "// TailFolding: an empty work unit runs no iteration"
TAIL = "label_TailLoopBeginL"

_POLICIES = {
    "dp": [("TileProcessingStrategy", "DataParallel"), ("WorkAssignment", "StaticGrid")],
    "sk_static": [("TileProcessingStrategy", "StreamK"), ("WorkAssignment", "StaticGrid")],
    "sk_dwq": [("TileProcessingStrategy", "StreamK"), ("WorkAssignment", "DynamicWorkQueue")],
    "sk_hybrid": [("TileProcessingStrategy", "StreamK"), ("WorkAssignment", "Hybrid")],
}


def _persistent(policy, extra=(), cluster=(1, 1), **kw):
    base = _POLICIES[policy] + [("GlobalSplitU", 0), ("PrefetchAcrossPersistent", 0), ("ClusterDim", list(cluster))]
    keys = {k for k, _ in extra}
    return _config([p for p in base if p[0] not in keys] + list(extra), **kw)


def _unfolded(monkeypatch):
    import sys
    import tensilelite.SolutionStructs.Solution  # noqa: F401  (the package re-exports the class under the same name)
    monkeypatch.setattr(sys.modules["tensilelite.SolutionStructs.Solution"], "tailFoldable", lambda state: False)


def _sk_start_lines(asm):
    return [l for l in asm.split("\n") if "StreamKLocalStart" in l and "TailFolding" in l]


def _steps(asm):
    # TDM address steps of the unroll loop and its prologue (with and without the StaggerU wrap select)
    return asm.count("// TDM increment hi (carry)") + asm.count("// TDM addr += inc (with wrap, 64-bit)")


def _shrinks(asm):
    return re.findall(r"// TailFolding: K dim -= (?!stagger)\S.* \(low half\)", asm)


def _check_sk_start(asm):
    # the unit's start k-tile comes from StreamKLocalStart, after it is computed and before the first TDM issue;
    # no GSU state is read
    starts = [m.start() for m in re.finditer(r"^s_\w+ s\d+, s\[sgprStreamKLocalStart\].*// TailFolding: ", asm, re.M)]
    assert starts
    assert re.search(r"s\[sgprStreamKLocalStart\]", asm[:starts[0]]), "StreamKLocalStart is read before it is written"
    assert starts[0] < asm.index("tensor_load_to_lds")
    assert "TailFolding: r == 0, K dim unchanged" not in asm
    assert "sgprGSU" not in "\n".join(l for l in asm.split("\n") if "TailFolding" in l)


@pytest.mark.parametrize("policy", list(_POLICIES))
def test_fold_persistent_codegen(tmp_path, policy):
    # no tail loop and no ordinary ceil count (the persistent count is ItersPerTile or LocalEnd - LocalStart);
    # a K dim shrink at every address step; StreamK takes its work unit's start k-tile and clamps the count
    asm = _emit_one(tmp_path, _persistent(policy), "tfp_%s.yaml" % policy)
    assert TAIL not in asm and "// TailFolding: loop count = ceil(K / DU)" not in asm
    assert _steps(asm) and len(_shrinks(asm)) == _steps(asm)
    _check_borrow_pairs(asm)
    if policy == "dp":
        assert SK_START not in asm and SK_CLAMP not in asm and not _sk_start_lines(asm)
    else:
        _check_sk_start(asm)
        assert SK_START in asm and asm.count(SK_CLAMP) == 1
        clamp = asm.index(SK_CLAMP)
        assert asm.rindex("// StreamK loop counter = localEnd - localStart", 0, clamp) < clamp
    _assemble(tmp_path, asm)


@pytest.mark.parametrize("policy", ["dp", "sk_static", "sk_dwq"])
def test_fold_persistent_stagger(tmp_path, policy):
    # StaggerU (no cluster): the stagger start and the wrap step shrink the K dim as for a GSU split
    asm = _emit_one(tmp_path, _persistent(policy, [("StaggerU", 32)]), "tfp_su_%s.yaml" % policy)
    assert TAIL not in asm
    for tag in ("// TailFolding: K dim -= stagger start (low half)", "// TailFolding: K dim step = (wrapIter ? WrapU : inc) << 15"):
        assert tag in asm, tag
    _check_borrow_pairs(asm)
    if policy != "dp":
        _check_sk_start(asm)
    _assemble(tmp_path, asm)


@pytest.mark.parametrize("policy", ["dp", "sk_static"])
def test_fold_persistent_cluster_gl2(tmp_path, policy):
    # cluster 2x2 (StreamK: spatial cluster workers share the K range) with a GL2 prefetch: the prefetch K index
    # is clamped from the work unit's start
    asm = _emit_one(tmp_path, _persistent(policy, [("PrefetchGL2", 1)], cluster=(2, 2)), "tfp_cl_%s.yaml" % policy)
    assert TAIL not in asm and "// TailFolding: past K?" in asm
    assert re.search(r"^s_addc_u32 (s\d+), 3, 0 +// TailFolding: GL2 threshold = PGR\+GL2 \(\+1 if K tail\)", asm, re.M)
    gl2start = re.search(r"^s_lshl_b32 s\d+, s\[sgprStreamKLocalStart\], 0x7 +// TailFolding: split start = start k-tile \* DU", asm, re.M)
    if policy == "dp":
        assert not gl2start and SK_START not in asm
    else:
        assert gl2start and "// TailFolding: last K index from the split start" in asm
        _check_sk_start(asm)
    _assemble(tmp_path, asm)


@pytest.mark.parametrize("transpose", ["NN", "TT"])
def test_fold_persistent_k_in_dim1(tmp_path, transpose):
    # K in dim1 rows: the step is one k-tile (DU rows, a constant), the work unit start StreamKLocalStart * DU rows,
    # clamped at zero; no GSU decode
    config = _dim1_config(transpose, 2, "cluster")
    fork = config["BenchmarkProblems"][0][1]["ForkParameters"]
    drop = {"GlobalSplitU", "GlobalSplitUAlgorithm", "ClusterDim", "StaggerU"}
    fork[:] = [p for p in fork if next(iter(p)) not in drop] + [{k: [v]} for k, v in
              _POLICIES["sk_static"] + [("GlobalSplitU", 0), ("PrefetchAcrossPersistent", 0), ("ClusterDim", [1, 1])]]
    asm = _emit_one(tmp_path, config, "tfp_dim1_%s.yaml" % transpose)
    assert TAIL not in asm
    tf = "\n".join(l for l in asm.split("\n") if "TailFolding" in l)
    assert "sgprGSU" not in tf
    assert re.search(r"^s_(mov_b32|sub_i32) s\d+, (s\d+, )?128 +// TailFolding: scale K dim (step|-= step)$", asm, re.M)
    assert "// TailFolding: scale K dim -= split start" in asm
    assert re.search(r"^s_lshl_b32 s\d+, s\[sgprStreamKLocalStart\], 0x7 +// TailFolding: \* DU\(128\) K rows", asm, re.M)
    _check_sk_start(asm)
    _assemble(tmp_path, asm)


_MX_F8 = [("LocalReadVectorWidth", 16), ("GlobalReadVectorWidthA", 16), ("GlobalReadVectorWidthB", 16)]


@pytest.mark.parametrize("dtype", ["F4", "F6", "F8"])
def test_fold_persistent_mx(tmp_path, dtype):
    # MX on StreamK: the scale K dim steps one k-tile of MatrixInstK groups and starts StreamKLocalStart k-tiles in
    config = _mx_config(dtype, "AB", extra=_MX_F8 if dtype == "F8" else ())
    fork = config["BenchmarkProblems"][0][1]["ForkParameters"]
    drop = {"GlobalSplitU", "GlobalSplitUAlgorithm", "ClusterDim", "StaggerU"}
    fork[:] = [p for p in fork if next(iter(p)) not in drop] + [{k: [v]} for k, v in
              _POLICIES["sk_static"] + [("GlobalSplitU", 0), ("PrefetchAcrossPersistent", 0), ("ClusterDim", [1, 1])]]
    asm = _emit_one(tmp_path, config, "tfp_mx_%s.yaml" % dtype)
    assert TAIL not in asm and "scale K dim = step result" in asm and "scale K dim = split start result" in asm
    assert "sgprGSU" not in "\n".join(l for l in asm.split("\n") if "TailFolding" in l)
    _check_sk_start(asm)
    _assemble(tmp_path, asm)


def test_fold_persistent_pap_skips_empty_unit_loads(tmp_path):
    # PrefetchAcrossPersistent: the next work unit's first PGR group is skipped when the unit runs no iteration,
    # whose K dim would be negative
    asm = _emit_one(tmp_path, _persistent("sk_static", [("PrefetchAcrossPersistent", 1), ("StaggerU", 0)]), "tfp_pap.yaml")
    assert TAIL not in asm and "PAP: skip loads past the next range's K extent" in asm
    _check_sk_start(asm)
    _check_pap_next_count(asm)
    _assemble(tmp_path, asm)


def _check_pap_next_count(asm):
    # The PAP issue reads the next work unit from its record (PapNext*) while LoopCounterL still counts the current
    # unit (never 0 there): every zero-iteration test reads the next unit's LocalEnd - LocalStart, clamped at 0
    lines = asm.split("\n")
    tests = [i for i, l in enumerate(lines)
             if l.startswith("s_cmp_eq_u32") and "// PAP: next K range has no full DepthU iteration?" in l]
    assert tests
    for i in tests:
        m = re.match(r"s_cmp_eq_u32 (s\d+), 0\s", lines[i])
        assert m, lines[i]
        count = m.group(1)
        sub = max(j for j in range(i) if lines[j].startswith(
            "s_sub_u32 %s, s[sgprPapNextStreamKLocalEnd], s[sgprPapNextStreamKLocalStart] " % count))
        assert any(lines[j].startswith("s_max_i32 %s, %s, 0 " % (count, count)) and SK_CLAMP in lines[j]
                   for j in range(sub, i))


def test_fold_persistent_halfplr_pap_empty_unit(tmp_path):
    # HalfPLR + PAP on StreamK (MX F4): the PAP block in the last unrolled trip reads the next unit's count (LoopCounterL
    # is 1 there), and the head of an empty unit, which branches past the first-PGR merge (HalfPLR has no no-load
    # loop), discards the primed state
    config = _mx_config("F4", "AB")
    fork = config["BenchmarkProblems"][0][1]["ForkParameters"]
    drop = {"GlobalSplitU", "GlobalSplitUAlgorithm", "ClusterDim", "StaggerU"}
    fork[:] = [p for p in fork if next(iter(p)) not in drop] + [{k: [v]} for k, v in
              _POLICIES["sk_static"] + [("GlobalSplitU", 0), ("PrefetchAcrossPersistent", 1), ("ClusterDim", [1, 1]),
                                        ("HalfPLR", 1), ("StaggerU", 0)]]
    asm = _emit_one(tmp_path, config, "tfp_hplr_pap.yaml")
    assert TAIL not in asm
    _check_pap_next_count(asm)
    lines = [l.split("//", 1)[0].strip() for l in asm.split("\n")]
    discard = lines.index("s_cmov_b32 s[sgprPersistentPrefetchState], 0")
    assert lines[discard - 1] == "s_cmp_eq_u32 s[sgprLoopCounterL], 0"
    merge = next(i for i, l in enumerate(lines) if re.match(r"label_SK_PrefetchPrimedMerge\w*:$", l))
    assert any(lines[i].startswith("s_cbranch_scc1 label_LoopEndL") for i in range(discard, merge))
    # The last trip cannot issue the next tile's group here (StaggerU wrap, zero-iteration guard): the block does
    block = lines[lines.index("label_HalfPlrPrefetchAcrossPersistent:"):]
    block = block[:next(i for i, l in enumerate(block) if l.startswith("label_PersistentSkipPrefetch"))]
    assert any(l.startswith("tensor_load_to_lds") for l in block)
    # Every tile divide, the PAP block's serial decode of the next unit included, reads the magic number and the
    # magic shift from different SGPRs
    raw = asm.split("\n")
    divs = [i for i, l in enumerate(raw) if l.startswith("s_mul_hi_u32") and "// s_magic mul, div alg 2" in l]
    assert divs
    for i in divs:
        magic = raw[i].split("//")[0].split(",")[2].strip()
        # The scheduler may move other work into the divide; its shift extract comes
        # before its low multiply.
        low = next(j for j in range(i + 1, len(raw))
                   if raw[j].startswith("s_mul_i32") and "// s_magic mul, div alg 2" in raw[j])
        shift = next(l for l in raw[i + 1:low] if l.startswith("s_lshr_b32") and "extract abit" in l)
        assert shift.split("//")[0].split(",")[1].strip() != magic, raw[i - 2:i + 2]
    _assemble(tmp_path, asm)


_SGPR_CASES = {
    "dp": lambda: _persistent("dp"),
    "sk_static": lambda: _persistent("sk_static"),
    "sk_dwq_stagger": lambda: _persistent("sk_dwq", [("StaggerU", 32)]),
    "sk_cluster_gl2": lambda: _persistent("sk_static", [("PrefetchGL2", 1)], cluster=(2, 2)),
}


@pytest.mark.parametrize("case", list(_SGPR_CASES))
def test_fold_persistent_sgprs_not_above_tail_loop_kernel(tmp_path, monkeypatch, case):
    # folding keeps no SGPR across the loop
    fold = _emit_one(tmp_path, _SGPR_CASES[case](), "tfp_sgpr_fold.yaml")
    assert TAIL not in fold
    _unfolded(monkeypatch)
    dev = _emit_one(tmp_path, _SGPR_CASES[case](), "tfp_sgpr_dev.yaml")
    assert TAIL in dev and "TailFolding" not in dev
    assert _kernel_name(fold) == _kernel_name(dev)
    assert _next_free_sgpr(fold) <= _next_free_sgpr(dev)


def _simulate_units(K, DU, units):
    """Model of a StreamK tile's work units [start, end) under folding: the K dim of every TDM issue."""
    ipt = max(1, -(-K // DU))
    covered = []
    for start, end in units:
        n = max(0, min(end, ipt) - start)        # LocalEnd is capped at ItersPerTile, the count clamped at 0
        kdim = K - start * DU                    # re-init: K, then the unit's start
        for t in range(n):
            assert kdim > 0, (K, DU, start, end, t)
            got = min(DU, kdim)                  # TDM zero-fills past the K dim
            assert got == (DU if start + t < ipt - 1 or K % DU == 0 else K % DU), (K, DU, start, t)
            covered += range((start + t) * DU, (start + t) * DU + got)
            kdim -= DU
    assert covered == list(range(K)) or (K == 0 and not covered), (K, DU, units)


@pytest.mark.parametrize("DU", [32, 128, 256])
def test_fold_streamk_unit_model(DU):
    # every split of a tile's ceil(K/DU) iterations into work units (empty and over-long ones included) reads
    # exactly K elements, the partial k-tile only on the unit ending at ItersPerTile
    for K in (1, DU - 1, DU, DU + 1, 2 * DU + 1, 7 * DU, 7 * DU + 3, 65537):
        ipt = max(1, -(-K // DU))
        for per in {1, 2, 3, max(1, ipt // 2), ipt, ipt + 1}:
            units = [(s, s + per) for s in range(0, ipt + per, per)]   # the last unit may start at or past ipt
            _simulate_units(K, DU, units)


_SCC_WRITE = re.compile(r"s_(cmp|cmpk|bitcmp[01])_\w+|s_(and|or|xor|andn2|orn2|nand|nor|xnor|and_not1|or_not1|add|addc|sub|subb|lshl|lshr|"
                        r"ashr|min|max|abs|bfe|not|absdiff|lshl\d_add)_[iub]\d+")
_CMP_COUNT = re.compile(r"s_cmp_(eq|lg|le|lt|ge|gt)_[ui]32 s\[sgprLoopCounterL\], (0x[0-9a-fA-F]+|\d+)$")
_CMP_OPS = {"eq": lambda a, b: a == b, "lg": lambda a, b: a != b, "le": lambda a, b: a <= b, "lt": lambda a, b: a < b,
            "ge": lambda a, b: a >= b, "gt": lambda a, b: a > b}


def _empty_unit_loads(asm):
    """TDM loads reachable with loop count 0 (an empty StreamK unit), from the count clamp up to the next unit's loop count
    or descriptor re-init. SCC is known only from compares of LoopCounterL with a constant; any other SCC writer makes
    both branch directions reachable; other conditional branches take both directions."""
    lines = [l.strip() if l.strip().endswith(SK_CLAMP) else l.split("//", 1)[0].strip() for l in asm.split("\n")]
    labels = {l[:-1]: i for i, l in enumerate(lines) if re.match(r"^label_\w+:$", l)}
    start = next(i for i, l in enumerate(lines) if l.endswith(SK_CLAMP))
    loads, seen, work = set(), set(), [(start + 1, None)]
    while work:
        i, scc = work.pop()
        while i < len(lines) and (i, scc) not in seen:
            seen.add((i, scc))
            line = lines[i]
            if line.startswith("tensor_load_to_lds"):
                loads.add(i)
            if re.match(r"s_\w+ s\[sgprLoopCounterL\],", line) and not line.startswith("s_cmp"):
                break   # the next unit's loop count
            if re.match(r"s_(mov_b32|lshl_b32) \S+, s\[sgprStreamKLocalStart\]", line):
                break   # the next unit's descriptor re-init
            if line.startswith(("s_endpgm", "s_setpc_b64")):
                break
            m = _CMP_COUNT.match(line)
            if m:
                scc = int(_CMP_OPS[m.group(1)](0, int(m.group(2), 0)))
            elif _SCC_WRITE.match(line):
                scc = None
            m = re.match(r"s_cbranch_scc([01]) (label_\w+)", line)
            if m:
                if scc is None:
                    work.append((labels[m.group(2)], scc))
                elif scc == int(m.group(1)):
                    i = labels[m.group(2)]
                    continue
                i += 1
                continue
            m = re.match(r"s_cbranch_\w+ (label_\w+)", line)
            if m:
                work.append((labels[m.group(1)], scc))
            m = re.match(r"s_branch (label_\w+)", line)
            if m:
                i = labels[m.group(1)]
                continue
            i += 1
    return sorted(loads)


_EMPTY_UNIT_CASES = {
    "sk_static": lambda: _persistent("sk_static"),
    "sk_dwq": lambda: _persistent("sk_dwq"),
    "sk_hybrid": lambda: _persistent("sk_hybrid"),
    "sk_cluster_gl2": lambda: _persistent("sk_static", [("PrefetchGL2", 1)], cluster=(2, 2)),
    "sk_pap": lambda: _persistent("sk_static", [("PrefetchAcrossPersistent", 1), ("StaggerU", 0)]),
}


@pytest.mark.parametrize("case", list(_EMPTY_UNIT_CASES))
def test_fold_empty_streamk_unit_issues_no_tdm_load(tmp_path, case):
    # An empty StreamK unit (StreamKLocalStart * DU >= K) leaves the K-contiguous K dim negative, its borrow in the next
    # field (_tailFoldApplySplitStart does not clamp). That is safe only while no TDM load runs at loop count 0 before
    # the next unit re-initializes the descriptor: walk the code from the count clamp with the count at 0.
    asm = _emit_one(tmp_path, _EMPTY_UNIT_CASES[case](), "tfp_empty_%s.yaml" % case)
    assert _empty_unit_loads(asm) == []
    # the walk does find a load the zero-iteration skip would have guarded
    unguarded = "\n".join(l for l in asm.split("\n") if "b/c numIter==0" not in l)
    assert _empty_unit_loads(unguarded)
