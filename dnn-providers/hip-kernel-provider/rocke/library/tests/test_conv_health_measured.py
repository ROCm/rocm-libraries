# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Conv kernel health, measured side: the phase classifier, the folding of a
trace by phase and the diff's verdicts, on synthetic disassembly, synthetic
trace listings and synthetic counter reports. Host only: no GPU, no
profiler, no compiler."""

import pytest

from benchmarks.common.conv_health import measured, trace
from benchmarks.common.conv_health import phases as ph


def _objdump(lines, name="k", base=0x1000):
    """llvm-objdump-style text of ``lines`` (``(mnemonic operands, size)``),
    branch operands given as a target index and turned into the encoded
    offset. Two padding ``s_nop`` follow the ``s_endpgm``."""
    addrs, a = [], base
    for _, size in lines:
        addrs.append(a)
        a += size
    out = [f"{base:016x} <{name}>:"]
    for (text, _), addr in zip(lines, addrs):
        mn, _, ops = text.partition(" ")
        if mn == "s_branch" or mn.startswith("s_cbranch"):
            imm = (addrs[int(ops)] - addr - 4) // 4
            ops = str(imm & 0xFFFF)
        out.append(f"\t{mn} {ops} // {addr:012X}: 00000000")
    for i in range(2):
        out.append(f"\ts_nop 0 // {a + 4 * i:012X}: BF800000")
    return "\n".join(out), addrs


#: A pipelined implicit-GEMM-like kernel: index i is the comment's number.
GEMM = [
    ("s_load_dwordx4 s[0:3], s[4:5], 0x0", 8),  # 0
    ("s_waitcnt lgkmcnt(0)", 4),  # 1 waits for the kernarg load
    ("v_mul_lo_u32 v1, v0, s1", 4),  # 2
    ("v_accvgpr_write_b32 a0, 0", 4),  # 3 zero-init
    ("buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen", 8),  # 4 prefetch
    ("v_add_u32_e32 v1, 64, v1", 4),  # 5 loop header: address step
    ("s_waitcnt vmcnt(0)", 4),  # 6 waits for 4 / last iteration's 7
    ("ds_write_b128 v2, v[4:7]", 8),  # 7
    ("buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen", 8),  # 8
    ("s_waitcnt vmcnt(1) lgkmcnt(0)", 4),  # 9 fence before the barrier
    ("s_barrier", 4),  # 10
    ("ds_read_b128 v[8:11], v3", 8),  # 11
    ("s_waitcnt lgkmcnt(0)", 4),  # 12
    ("v_mfma_f32_32x32x16_bf16 a[0:15], v[8:11], v[8:11], a[0:15]", 8),  # 13
    ("s_nop 7", 4),  # 14 pads the MFMA
    ("s_add_i32 s6, s6, 1", 4),  # 15
    ("s_cmp_lt_i32 s6, s7", 4),  # 16
    ("s_cbranch_scc1 5", 4),  # 17 back-edge
    ("v_accvgpr_read_b32 v12, a0", 4),  # 18 epilogue
    ("v_cvt_pk_bf16_f32 v12, v12, v13", 4),  # 19
    ("ds_write_b16 v2, v12", 8),  # 20 C-shuffle
    ("s_waitcnt lgkmcnt(0)", 4),  # 21
    ("s_barrier", 4),  # 22
    ("ds_read_b128 v[12:15], v2", 8),  # 23
    ("s_waitcnt lgkmcnt(0)", 4),  # 24
    ("buffer_store_dwordx4 v[12:15], v1, s[0:3], 0 offen", 8),  # 25
    ("s_endpgm", 4),  # 26
]

EXPECTED_GEMM = {
    0: ph.OTHER,
    1: ph.OTHER,
    2: ph.OTHER,
    3: ph.OTHER,
    4: ph.LOAD,
    5: ph.OTHER,
    6: ph.LOAD,
    7: ph.LOCAL,
    8: ph.LOAD,
    9: ph.LOCAL,
    10: ph.LOCAL,
    11: ph.LOCAL,
    12: ph.LOCAL,
    13: ph.COMPUTE,
    14: ph.COMPUTE,
    15: ph.OTHER,
    17: ph.OTHER,
    18: ph.STORE,
    19: ph.STORE,
    20: ph.STORE,
    21: ph.STORE,
    22: ph.STORE,
    23: ph.STORE,
    24: ph.STORE,
    25: ph.STORE,
    26: ph.OTHER,
}


@pytest.fixture(scope="module")
def gemm():
    text, addrs = _objdump(GEMM)
    return ph.classify(text), addrs


def test_kind_table():
    assert ph.kind_of("buffer_load_dwordx4", "v1, s[0:3], 0 offen lds") == "async load"
    assert ph.kind_of("buffer_load_dwordx4", "v1, s[0:3], 0 offen") == "global load"
    assert ph.kind_of("global_atomic_add_f32", "v[0:1], v2, off") == "atomic"
    assert ph.kind_of("ds_read_b64_tr_b16", "v[0:1], v2") == "lds read"
    assert ph.kind_of("ds_bpermute_b32", "v0, v1, v2") == "lane exchange"
    assert ph.kind_of("v_mov_b32_dpp", "v6, v26 quad_perm:[0,0,0,0]") == "lane exchange"
    assert ph.kind_of("v_wmma_f32_16x16x16_f16", "") == "matrix"
    assert ph.kind_of("v_pk_fma_f32", "") == "fma"
    assert ph.kind_of("v_add_f32_e32", "") == "float math"
    assert ph.kind_of("v_add_u32_e32", "") == "vector integer"
    assert ph.kind_of("s_cselect_b64", "") == "scalar"
    # Every kind the table names has a phase in every region.
    for kind, _, _ in ph.KINDS:
        assert set(ph.PHASES_BY_KIND[kind]) == {ph.PROLOGUE, ph.MAIN, ph.EPILOGUE}


def test_pipelined_gemm_phases(gemm):
    pm, addrs = gemm
    assert len(pm.instructions) == len(GEMM)  # padding after s_endpgm dropped
    got = {addrs.index(c.instr.addr): c.phase for c in pm.instructions}
    for i, phase in EXPECTED_GEMM.items():
        assert got[i] == phase, (i, GEMM[i][0], got[i])
    regions = [c.region for c in pm.instructions]
    assert regions[:5] == [ph.PROLOGUE] * 5
    assert set(regions[5:18]) == {ph.MAIN}
    assert set(regions[18:]) == {ph.EPILOGUE}
    assert pm.anchor == "matrix"


def test_loop_found_with_depth(gemm):
    pm, _ = gemm
    assert len(pm.loops) == 1
    lp = pm.loops[0]
    assert (lp.header, max(lp.body), lp.depth) == (5, 17, 1)
    assert [c.loop_depth for c in pm.instructions][5:18] == [1] * 13


def test_wait_resolution(gemm):
    pm, _ = gemm
    rules = [c.rule for c in pm.instructions]
    assert rules[1] == "wait for scalar load"
    assert rules[6] == "wait for global load"
    # The vmcnt(1) part of 9 is already satisfied by 6 (it waits for an older
    # load), so only the LDS write is outstanding: a sure local-memory wait.
    assert pm.instructions[9].phase == ph.LOCAL and pm.instructions[9].sure
    assert rules[14] == "nop pads the instruction before it"


def test_mixed_wait_is_unsure():
    text, _ = _objdump(
        [
            ("buffer_load_dword v1, v0, s[0:3], 0 offen", 8),
            ("ds_write_b32 v2, v3", 8),
            ("s_waitcnt vmcnt(0) lgkmcnt(0)", 4),
            ("s_barrier", 4),
            ("v_mfma_f32_16x16x32_bf16 a[0:3], v[0:1], v[0:1], a[0:3]", 8),
            ("s_endpgm", 4),
        ]
    )
    pm = ph.classify(text)
    wait = pm.instructions[2]
    assert not wait.sure and wait.phase == ph.LOCAL
    assert wait.rule.startswith("wait on several counters")
    assert pm.unsure == [wait]


def test_mixed_wait_on_an_async_load_is_the_load():
    # Memory straight to LDS: the fence before the barrier waits for memory.
    text, _ = _objdump(
        [
            ("ds_write_b32 v2, v3", 8),
            ("buffer_load_dwordx4 v25, s[16:19], 0 offen lds", 8),
            ("s_waitcnt vmcnt(0) lgkmcnt(0)", 4),
            ("s_barrier", 4),
            ("v_mfma_f32_16x16x32_bf16 a[0:3], v[0:1], v[0:1], a[0:3]", 8),
            ("s_endpgm", 4),
        ]
    )
    wait = ph.classify(text).instructions[2]
    assert wait.phase == ph.LOAD and not wait.sure


def test_wait_around_the_back_edge():
    # The wait at the loop's top waits for the load issued at its bottom in the
    # previous iteration: walking back from the wait reaches the back-edge.
    text, _ = _objdump(
        [
            ("ds_write_b32 v2, v3", 8),  # 0
            ("s_waitcnt vmcnt(0)", 4),  # 1 loop header
            ("v_mfma_f32_16x16x32_bf16 a[0:3], v[0:1], v[0:1], a[0:3]", 8),  # 2
            ("buffer_load_dword v1, v0, s[0:3], 0 offen", 8),  # 3
            ("s_cbranch_scc1 1", 4),  # 4
            ("s_endpgm", 4),  # 5
        ]
    )
    pm = ph.classify(text)
    assert pm.instructions[1].phase == ph.LOAD
    assert pm.instructions[1].rule == "wait for global load"


def test_backward_jump_to_a_shared_tail_is_not_a_loop():
    # 3 jumps back to 1, which does not dominate it (0 branches straight to
    # 3): a shared tail, not a loop.
    text, _ = _objdump(
        [
            ("s_cbranch_scc1 3", 4),  # 0
            ("v_add_u32_e32 v0, 1, v0", 4),  # 1 shared tail
            ("s_branch 4", 4),  # 2
            ("s_branch 1", 4),  # 3 backward, not a back-edge
            ("s_endpgm", 4),  # 4
        ]
    )
    assert ph.classify(text).loops == []
    # The same jump from inside the tail's own path is a loop.
    text, _ = _objdump(
        [
            ("v_add_u32_e32 v0, 1, v0", 4),  # 0
            ("v_add_u32_e32 v1, 1, v1", 4),  # 1 header
            ("s_cbranch_scc1 1", 4),  # 2 back-edge
            ("s_endpgm", 4),  # 3
        ]
    )
    (loop,) = ph.classify(text).loops
    assert sorted(loop.body) == [1, 2]


def test_scalar_family_reduction_is_store():
    # No matrix instruction: the FMAs anchor the compute; the cross-wave
    # reduction after the last FMA is part of the store.
    text, _ = _objdump(
        [
            ("buffer_load_dwordx4 v[0:3], v8, s[0:3], 0 offen", 8),
            ("s_waitcnt vmcnt(0)", 4),
            ("v_pk_fma_f32 v[4:5], v[0:1], v[2:3], v[4:5]", 8),
            ("v_pk_fma_f32 v[6:7], v[0:1], v[2:3], v[6:7]", 8),
            ("ds_write_b64 v9, v[4:5]", 8),
            ("s_waitcnt lgkmcnt(0)", 4),
            ("s_barrier", 4),
            ("ds_read_b32 v10, v9", 8),
            ("s_waitcnt lgkmcnt(0)", 4),
            ("v_add_f32_e32 v4, v10, v4", 4),
            ("global_store_dword v[12:13], v4, off", 8),
            ("s_endpgm", 4),
        ]
    )
    pm = ph.classify(text)
    assert pm.anchor == "fma"
    phases = [c.phase for c in pm.instructions]
    assert phases[:4] == [ph.LOAD, ph.LOAD, ph.COMPUTE, ph.COMPUTE]
    assert phases[4:11] == [ph.STORE] * 7


def test_counts_and_spans(gemm):
    pm, _ = gemm
    assert set(pm.counts) == set(ph.PHASES)
    assert sum(pm.counts.values()) == len(GEMM)
    assert sum(s.count for s in pm.spans) == len(GEMM)
    assert all(a.phase != b.phase for a, b in zip(pm.spans, pm.spans[1:]))
    summary = pm.summary()
    assert sum(summary["main_counts"].values()) == 13  # the loop body, 5..17
    assert summary["main_counts"][ph.COMPUTE] == 2  # the MFMA and its nop
    assert summary["shares"][ph.STORE] == pytest.approx(pm.counts[ph.STORE] / len(GEMM))


def test_listing_and_objdump_agree(gemm):
    pm, addrs = gemm
    rows = []
    for (text, _), addr in zip(GEMM, addrs):
        mn, _, ops = text.partition(" ")
        if mn == "s_branch" or mn.startswith("s_cbranch"):
            ops = str(((addrs[int(ops)] - addr - 4) // 4) & 0xFFFF)
        rows.append((addr, f"{mn} {ops}"))
    again = ph.classify_instructions(ph.parse_listing(rows))
    assert [c.phase for c in again.instructions] == [c.phase for c in pm.instructions]


# --------------------------------------------------------------------------- trace folding


def _code_rows(stalls, cycles, addrs, source=""):
    """code.json rows of GEMM: [isa, _, idx, source, codeobj, addr, hit,
    latency, stall, idle], the branch operands encoded as in the listing."""
    rows = [["; k", 0, 0, "", 1, addrs[0], 0, 0, 0, 0]]
    for i, ((text, _), addr) in enumerate(zip(GEMM, addrs)):
        mn, _, ops = text.partition(" ")
        if mn.startswith("s_cbranch"):
            ops = str(((addrs[int(ops)] - addr - 4) // 4) & 0xFFFF)
        src = f"/x/rocke/library/kernels/common/k.py:{100 + i}" if source else ""
        rows.append(
            [
                f"{mn} {ops}",
                0,
                i + 1,
                src,
                1,
                addr,
                64,
                cycles.get(i, 10),
                stalls.get(i, 0),
                0,
            ]
        )
    return rows


def test_fold_shares(gemm):
    _, addrs = gemm
    rows = _code_rows(
        {6: 600, 10: 200, 13: 100}, {6: 700, 10: 300, 13: 400}, addrs, "y"
    )
    f = trace.fold(rows)
    assert sum(f["cycle_share"].values()) == pytest.approx(1.0)
    assert sum(f["stall_split"].values()) == pytest.approx(1.0)
    total = sum(r[7] for r in rows)
    assert f["cycle_share"][ph.LOAD] == pytest.approx((700 + 10 + 10) / total)
    assert f["load_wait_share"] == pytest.approx(600 / total)
    assert f["stall_split"][ph.COMPUTE] == pytest.approx(100 / 900)
    top = f["top_sites"]
    assert [s["instruction"] for s in top] == [
        "s_waitcnt vmcnt(0)",
        "s_barrier",
        GEMM[13][0],
    ]
    assert top[0]["stall_share"] == pytest.approx(600 / 900)
    assert top[0]["kernel_line"] == "library/kernels/common/k.py:106"
    # Only shares leave the fold: nothing in it is an absolute cycle count.
    for key in ("cycle_share", "stall_share", "stall_split"):
        assert all(0.0 <= v <= 1.0 for v in f[key].values())


def test_combine_median_and_site_key_ignores_addresses(gemm):
    _, addrs = gemm
    a = trace.fold(_code_rows({6: 600}, {6: 700}, addrs, "y"))
    moved = [x + 0x100 for x in addrs]
    b = trace.fold(_code_rows({6: 300}, {6: 400}, moved, "y"))
    assert trace.site_key(a["top_sites"][0]) == trace.site_key(b["top_sites"][0])
    c = trace.combine([a, b])
    load = c["cycle_share"][ph.LOAD]
    assert load["spread"] == pytest.approx(
        abs(a["cycle_share"][ph.LOAD] - b["cycle_share"][ph.LOAD])
    )
    assert len(c["top_sites"]) == 1


# --------------------------------------------------------------------------- diff


def _counters(**diags):
    out = {}
    for name, (median, spread, n) in diags.items():
        kind = (
            "count" if name in ("wait_cycles", "lds_insts", "busy_cycles") else "rate"
        )
        out[name] = {
            "kind": kind,
            "median": median,
            "spread": spread,
            "rel_spread": spread / median if median else None,
            "n": n,
        }
    return {"diagnostics": out}


def _by_name(findings):
    return {f.name: f for f in findings}


def test_counter_rate_findings():
    base = _counters(
        lds_bank_conflict_rate=(0.00, 0.0, 5), l2_hit_rate=(0.83, 0.004, 5)
    )
    head = _counters(
        lds_bank_conflict_rate=(0.12, 0.01, 5), l2_hit_rate=(0.825, 0.004, 5)
    )
    f = _by_name(measured.diff_counters(base, head))
    assert f["bank-conflict rate up"].verdict == measured.CHANGED
    assert f["L2 hit rate down"].verdict == measured.WITHIN_NOISE
    # A spread large enough swallows the same change.
    noisy = _counters(
        lds_bank_conflict_rate=(0.12, 0.05, 5), l2_hit_rate=(0.825, 0.004, 5)
    )
    f = _by_name(measured.diff_counters(base, noisy))
    assert f["bank-conflict rate up"].verdict == measured.WITHIN_NOISE


def test_counter_count_findings_and_unknown():
    base = _counters(wait_cycles=(4.0e7, 2.0e5, 5), lds_insts=(2.0e6, 0.0, 1))
    head = _counters(wait_cycles=(5.0e7, 3.0e5, 5), lds_insts=(2.5e6, 0.0, 5))
    f = _by_name(measured.diff_counters(base, head))
    w = f["wait cycles up"]
    assert w.verdict == measured.CHANGED and w.change == pytest.approx(0.25)
    assert w.noise == pytest.approx(
        max(measured.COUNT_FLOOR, measured.NOISE_K * 3.0e5 / 5.0e7)
    )
    # One sample on a side: no spread to judge by.
    assert f["LDS instructions up"].verdict == measured.UNKNOWN


def _phases(load, compute, load_wait, sites, spread=0.005, dispatches=3):
    def share(v):
        return {"median": v, "spread": spread}

    cycle = {p: share(0.0) for p in ph.PHASES}
    cycle[ph.LOAD], cycle[ph.COMPUTE] = share(load), share(compute)
    cycle[ph.OTHER] = share(1.0 - load - compute)
    return {
        "dispatches": dispatches,
        "cycle_share": cycle,
        "stall_share": cycle,
        "load_wait_share": share(load_wait),
        "top_sites": [{"key": k, "stall_share": s} for k, s in sites],
    }


def test_phase_findings():
    base = _phases(0.30, 0.20, 0.25, [("load: s_waitcnt at k.py:1", 0.6)])
    head = _phases(
        0.45,
        0.12,
        0.40,
        [
            ("load: s_waitcnt at k.py:1", 0.5),
            ("local memory: s_barrier at k.py:9", 0.3),
        ],
    )
    f = _by_name(measured.diff_phases(base, head))
    assert f["load-wait share up"].verdict == measured.CHANGED
    assert f["compute share down"].verdict == measured.CHANGED
    assert f["store share unchanged"].verdict == measured.WITHIN_NOISE
    assert f["new stall site: local memory: s_barrier at k.py:9"].verdict == (
        measured.CHANGED
    )
    one = _phases(0.45, 0.12, 0.40, [], dispatches=1)
    assert {x.verdict for x in measured.diff_phases(base, one)} == {measured.UNKNOWN}


def test_markdown_has_ratios_not_counts():
    base = _counters(wait_cycles=(46298814.5, 1e5, 5), l2_hit_rate=(0.83, 0.004, 5))
    head = _counters(wait_cycles=(51234567.0, 1e5, 5), l2_hit_rate=(0.80, 0.004, 5))
    md = measured.format_markdown(measured.diff_counters(base, head))
    assert "46298814" not in md and "51234567" not in md
    assert "x1.107" in md and "wait cycles up" in md
    assert "**L2 hit rate down**" in md


def test_analyze_drops_the_cold_first_dispatch(gemm, tmp_path):
    import json

    _, addrs = gemm
    for n, load_cycles in ((1, 5000), (2, 700), (10, 700)):
        d = tmp_path / f"ui_output_agent_7_dispatch_{n}"
        d.mkdir()
        rows = _code_rows({6: load_cycles - 100}, {6: load_cycles}, addrs)
        (d / "code.json").write_text(json.dumps({"code": rows}))
    dirs = sorted(tmp_path.iterdir(), reverse=True)  # dispatch_2 before _10
    report = trace.analyze(dirs)
    assert report["cold_dispatches_dropped"] == 1
    assert report["dispatches"] == 2
    assert report["cycle_share"][ph.LOAD]["spread"] == pytest.approx(0.0)


def test_phase_map_is_the_count_mapping(gemm):
    pm, _ = gemm
    # The static health report reads the counts as a mapping.
    assert dict(pm) == pm.counts
    text, _ = _objdump(GEMM)
    assert dict(ph.classify(text, arch="gfx950")) == pm.counts


def test_objdump_comment_inside_operands_keeps_the_instruction():
    # llvm-objdump prints /* ... */ inside some operands (an invalid register
    # class on gfx1250); the instruction must still be parsed.
    comment = "/*Invalid register, operand has 'VS_32' register class*/"
    lines = [
        "0000000000001000 <k>:",
        f"\tv_add_u32_e32 v1, v173{comment}, v2 // 000000001000: 68020202",
        "\tv_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[16:23], v[0:7] // 001004: 0",
        "\ts_endpgm // 00000000100C: BF810000",
    ]
    text = "\n".join(lines)
    pm = ph.classify(text)
    assert [c.instr.mnemonic for c in pm.instructions] == [
        "v_add_u32_e32",
        "v_wmma_f32_16x16x32_bf16",
        "s_endpgm",
    ]
    assert pm.instructions[0].instr.operands == "v1, v173, v2"
    assert pm.instructions[1].phase == ph.COMPUTE


def test_find_decoder_takes_a_versioned_library(tmp_path, monkeypatch):
    import tempfile

    sdk = tmp_path / "sdk_lib"
    sdk.mkdir()
    (sdk / "librocprof-trace-decoder.so.0.3").write_bytes(b"\x7fELF")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(trace, "_decoder_candidates", lambda: [tmp_path / "no", sdk])
    found = trace.find_decoder()
    assert (found / trace.DECODER).is_file()
    assert found.parent == tmp_path / "tmp"
    monkeypatch.setattr(trace, "_decoder_candidates", lambda: [tmp_path / "no"])
    assert trace.find_decoder() is None


def test_find_decoder_takes_the_highest_numeric_version(tmp_path, monkeypatch):
    import tempfile

    sdk = tmp_path / "sdk_lib"
    sdk.mkdir()
    for version in ("0.9", "0.10", "0.2"):
        (sdk / f"librocprof-trace-decoder.so.{version}").write_bytes(version.encode())
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(trace, "_decoder_candidates", lambda: [sdk])
    found = trace.find_decoder()
    assert (found / trace.DECODER).resolve().read_bytes() == b"0.10"


def test_source_chain_of_a_newer_decoder(gemm):
    # Newer decoders write the inline chain, innermost first, in the Source
    # cell; the site keeps the innermost line and finds the kernel line in it.
    _, addrs = gemm
    rows = _code_rows({6: 600}, {6: 700}, addrs)
    rows[7][3] = (
        "/x/rocke/platform/python/rocke/helpers/loads.py:383 -> "
        "/x/rocke/library/kernels/common/k.py:2286 -> /x/rocke/library/l.py:9"
    )
    (site,) = trace.fold(rows)["top_sites"]
    assert site["source"] == "platform/python/rocke/helpers/loads.py:383"
    assert site["kernel_line"] == "library/kernels/common/k.py:2286"
    # The key names the emitter by file, not line (no inline frames here).
    assert trace.site_key(site) == (
        "load: s_waitcnt vmcnt(#) in platform/python/rocke/helpers/loads.py"
        " <- library/kernels/common/k.py"
    )


def test_gfx12_split_counter_waits():
    # gfx1250 waits on one counter per instruction (s_wait_loadcnt,
    # s_wait_dscnt, ...): each takes the phase of the operation it waits for,
    # like an s_waitcnt, instead of falling to "other".
    lines = [
        ("s_load_b128 s[0:3], s[4:5], 0x0", 8),  # 0
        ("s_wait_kmcnt 0x0", 4),  # 1
        ("buffer_load_b128 v[4:7], v1, s[0:3], null offen", 8),  # 2
        ("s_wait_loadcnt 0x0", 4),  # 3 loop header: waits for 2 / 5
        ("ds_store_b128 v2, v[4:7]", 8),  # 4
        ("buffer_load_b128 v[4:7], v1, s[0:3], null offen", 8),  # 5
        ("s_wait_dscnt 0x0", 4),  # 6
        ("s_barrier_signal -1", 4),  # 7
        ("s_barrier_wait -1", 4),  # 8
        ("ds_load_b128 v[8:11], v3", 8),  # 9
        ("s_wait_loadcnt_dscnt 0x100", 4),  # 10 loadcnt(1): done; dscnt(0): 9
        ("v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[8:15], v[0:7]", 8),  # 11
        ("s_add_co_i32 s6, s6, 1", 4),  # 12
        ("s_cmp_lt_i32 s6, s7", 4),  # 13
        ("s_cbranch_scc1 3", 4),  # 14 back-edge
        ("buffer_store_b128 v[0:3], v1, s[0:3], null offen", 8),  # 15
        ("s_wait_storecnt 0x0", 4),  # 16
        ("s_endpgm", 4),  # 17
    ]
    text, _ = _objdump(lines)
    pm = ph.classify(text, arch="gfx1250")
    got = {i: c.phase for i, c in enumerate(pm.instructions)}
    assert got[1] == ph.OTHER  # the kernel-argument load
    assert got[3] == ph.LOAD
    assert got[6] == ph.LOCAL
    assert got[10] == ph.LOCAL
    assert got[16] == ph.STORE
    assert ph._wait_counts("0x100", "s_wait_loadcnt_dscnt") == {
        "loadcnt": 1,
        "dscnt": 0,
    }


def test_capture_ignores_an_earlier_run_in_the_same_folder(tmp_path, monkeypatch):
    # Reusing an output folder must not fold the previous run's dispatches
    # (another instance or another build) into this one.
    import subprocess
    import types

    def dispatch(capture, n):
        d = tmp_path / capture / f"ui_output_agent_1_dispatch_{n}"
        d.mkdir(parents=True)
        (d / "code.json").write_text('{"code": []}')
        return d

    dispatch("capture-old", 1)
    dispatch("capture-old", 2)

    def fake_run(cmd, **kwargs):
        for n in (3, 4):
            dispatch("capture-new", n)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    got = trace.capture("gfx950/fwd/x/bf16/0", tmp_path, kernel_symbol="k")
    assert [d.parent.name for d in got] == ["capture-new", "capture-new"]


def test_counters_without_a_profiler_say_so(monkeypatch):
    # No rocprofv3: stop before anything runs, naming what is missing (the
    # perf harness would otherwise fail on a missing timing line).
    from benchmarks.common.conv_health import counters, launch

    monkeypatch.setattr(launch, "profiler", lambda: None)

    def verify(*args, **kwargs):
        raise AssertionError("verified without a profiler")

    monkeypatch.setattr(launch, "verify", verify)
    with pytest.raises(RuntimeError, match="rocprofv3"):
        counters.setup("gfx950/fwd/x/bf16/0")


def test_diff_says_when_the_shapes_differ(tmp_path, capsys):
    # Two instances measured without --shape run their own default shapes:
    # the diff must not read the work difference as the knob's effect.
    import json

    def report(name, shape, wait):
        d = tmp_path / name
        d.mkdir()
        r = _counters(wait_cycles=(wait, 1e3, 5))
        r["launch"] = {"shape": shape}
        (d / "counters.json").write_text(json.dumps(r))
        return str(d)

    a = report("a", {"N": 32, "C": 512}, 4.0e7)
    b = report("b", {"N": 32, "C": 1024}, 8.0e7)
    same = report("c", {"N": 32, "C": 512}, 4.1e7)
    assert measured.main(["diff", a, b]) == 0
    assert "Not comparable" in capsys.readouterr().out
    assert measured.main(["diff", a, same]) == 0
    assert "Not comparable" not in capsys.readouterr().out


def test_index_division_between_compute_loops_is_other():
    # The compiler's unsigned division (u32 -> f32, reciprocal, scale by
    # 0x4f7ffffe, f32 -> u32) is address arithmetic, not compute, even in the
    # main region.
    for text in (
        "v_cvt_f32_u32_e32 v0, s18",
        "v_mul_f32_e32 v0, 0x4f7ffffe, v0",
        "v_cvt_u32_f32_e32 v0, v0",
        "v_rcp_iflag_f32_e32 v0, v0",
    ):
        mn, _, ops = text.partition(" ")
        assert ph.kind_of(mn, ops) == "vector integer", text
    assert ph.kind_of("v_mul_f32_e32", "v0, v1, v2") == "float math"
    assert ph.kind_of("v_cvt_pk_bf16_f32", "v0, v1, v2") == "pack"


def _frames(addrs, shift=0, helper="_store_tile"):
    """Inline frames of GEMM: every instruction emitted by ``helper`` in
    helpers/loads.py, called from the kernel's ``emit_main_loop`` (k.py, at
    a line ``shift`` lines further down) through ``load``."""
    return {
        a: [
            ("", 0, "kern"),
            ("/x/rocke/library/kernels/common/k.py", 50 + shift, "emit_main_loop"),
            ("/x/rocke/library/kernels/common/k.py", 2286 + shift, "load"),
            ("/x/rocke/platform/python/rocke/helpers/loads.py", 600, helper),
        ]
        for a in addrs
    }


def _sourced_rows(stalls, addrs, shift=0):
    rows = _code_rows(stalls, {k: v + 100 for k, v in stalls.items()}, addrs)
    for r in rows[1:]:
        r[3] = (
            "/x/rocke/platform/python/rocke/helpers/loads.py:383 -> "
            f"/x/rocke/library/kernels/common/k.py:{2286 + shift}"
        )
    return rows


def test_stall_sites_survive_lines_moving(gemm):
    # Comment lines added above a hot site move its source lines (and a
    # change elsewhere moves its address): the same site, same shares, no
    # finding. The line is still shown.
    _, addrs = gemm
    stalls = {6: 600, 10: 200, 12: 150}

    def report(shift, moved=0, helper="_store_tile"):
        at = [a + moved for a in addrs]
        folds = [
            trace.fold(
                _sourced_rows(stalls, at, shift), frames=_frames(at, shift, helper)
            )
            for _ in range(3)
        ]
        return trace.combine(folds)

    base, head = report(0), report(3, moved=0x40)
    assert {s["key"] for s in base["top_sites"]} == {
        s["key"] for s in head["top_sites"]
    }
    assert head["top_sites"][0]["kernel_line"] == "library/kernels/common/k.py:2289"
    assert [
        f.name
        for f in measured.diff_phases(base, head)
        if f.verdict != (measured.WITHIN_NOISE)
    ] == []
    # Identical waits in one function are told apart by their ordinal.
    keys = {s["instruction"]: s["key"] for s in base["top_sites"]}
    assert keys["s_waitcnt lgkmcnt(0)"].endswith(" #2")
    # The same instructions emitted by another helper are other sites.
    other = report(0, helper="_load_tile")
    names = [f.name for f in measured.diff_phases(base, other)]
    assert any(n.startswith("new stall site: load: s_waitcnt") for n in names)
    assert any("(at library/kernels/common/k.py:2286)" in n for n in names)


def test_floors_and_what_diff_detects():
    # The floors were set from A/A batches well below the old ones for
    # rates and counts; the markdown says how small a change it detects.
    assert measured.RATE_FLOOR < 0.01 and measured.COUNT_FLOOR < 0.05
    base = _phases(0.30, 0.20, 0.25, [], spread=0.002)
    # A load-wait move of two points is seen (the old floor hid it), a phase
    # share move of the same size is not (two traces of one build differ
    # that much).
    head = _phases(0.32, 0.20, 0.27, [], spread=0.002)
    f = _by_name(measured.diff_phases(base, head))
    assert f["load-wait share up"].verdict == measured.CHANGED
    assert f["load share up"].verdict == measured.WITHIN_NOISE
    md = measured.format_markdown(measured.diff_phases(base, head))
    assert measured.DETECTS in md


def test_verify_holds_each_output_element_to_its_bound(monkeypatch):
    # An output off by 1% everywhere is inside the peak-relative 5e-2 the
    # launcher's check used to apply, and far outside the per-element bound
    # the per-instance check applies: a measurement of it must not start.
    from benchmarks.common.conv_health import launch
    from builders.common import conv_instances as ci

    inst = next(
        i for i in ci.instances() if i.id.startswith("gfx950/fwd/implicit_gemm/bf16/")
    )
    shape = ci.smallest_shape(inst)
    monkeypatch.setattr(ci, "compile", lambda built: built)
    for scale, passed in ((1.0, True), (1.01, False)):
        monkeypatch.setattr(
            ci,
            "run",
            lambda built, inputs, s=scale: s
            * ci.reference(built.instance, built.shape, inputs),
        )
        verdict, judged = launch.verify_here(inst, shape)
        assert (verdict.passed, judged) == (passed, "per-element bound")
    ref_scaled = ci.compare(
        1.01 * ci.reference(inst, shape, ci.make_inputs(inst, shape)),
        ci.reference(inst, shape, ci.make_inputs(inst, shape)),
        tol=launch.VERIFY_TOL,
    )
    assert ref_scaled.passed  # what the peak-relative check said


def test_the_counters_report_says_what_its_conflict_band_means():
    from benchmarks.common.conv_health import counters

    report = {
        "instance": "gfx950/fwd/x",
        "verify": {"passed": True, "shape": "s", "judged": "max", "error": 0.0},
        "launch": {"kernel_symbol": "k", "shape": {"n": 1}},
        "repeats": 3,
        **_counters(lds_bank_conflict_rate=(0.05, 0.0, 3)),
    }
    for diagnostic in report["diagnostics"].values():
        diagnostic["rel_spread"] = 0.0
    text = counters.format_report(report)
    assert "LDS bank conflicts: notable" in text
    assert "none 0, low up to 2%, notable above 2%" in text
    assert [counters.conflict_band(r) for r in (0.0, 0.02, 0.021)] == [
        "none",
        "low",
        "notable",
    ]
    # Two reports printed together say it once.
    assert "notable above" not in counters.format_report(report, scale=False)
