# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 MXFP8 subtile epilogue-load hoist characterization.

Drives ``data/_designed/gfx950/mxf8_subtile_epilogue_hoist.yaml`` through the config-driven
emit harness. A persistent subtile kernel with PGR >= 1 issues the epilogue bias,
ScaleAlphaVec and scalar ScaleA/ScaleB loads in the pre-loop prefetch shadow, and the
epilogue only consumes them. The checks are on the emitted assembly text:

  * the loads sit between ``label_SkipPreloopGR`` and ``label_LoopBeginL``, inside the
    persistent loop, and no load of those operands remains after ``label_Summation_End``;
  * the epilogue still stages bias and ScaleAlphaVec through LDS behind a vmcnt wait;
  * the hoisted VGPRs are not written between the hoist and their first consumer, and the
    tile coordinates they were addressed from do not change either;
  * controls that do not qualify keep every load in the epilogue and emit no hoist block.

CPU-only. No GPU and no hardware access; the emitted assembly is only assembled (when the
compiler is installed) to catch register and symbol errors.
"""

import functools
import os
import re
import shutil
import subprocess

import pytest

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_ARCH = "gfx950"

_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "data",
    "test_data",
    "_designed",
    "gfx950",
    "mxf8_subtile_epilogue_hoist.yaml",
)

(_ALL, _BIAS, _SAV, _SCALE_AB, _ONE_BIAS_TYPE,
 _EPILOGUE_OFF, _PGR0, _VECTOR_SCALE_AB, _MXFP4, _BF16) = range(10)

_HOISTED = (_ALL, _BIAS, _SAV, _SCALE_AB, _ONE_BIAS_TYPE)
_CONTROLS = (_EPILOGUE_OFF, _PGR0, _VECTOR_SCALE_AB, _MXFP4, _BF16)

# Which operands each group hoists: (bias, ScaleAlphaVec, scalar ScaleAB).
_EXPECTED = {
    _ALL: (True, True, True),
    _BIAS: (True, False, False),
    _SAV: (False, True, False),
    _SCALE_AB: (False, False, True),
    _ONE_BIAS_TYPE: (True, True, True),
}

# Groups that emit both a StreamK and a DataParallel kernel.
_FORKS = {_ALL: 4}

_HOIST_BLOCK = "Hoisted epilogue loads"
_BIAS_LOAD = re.compile(r"^buffer_load_\w+ v\d+, v\d+, s\[sgprSrdBias:", re.M)
_SAV_LOAD = re.compile(r"^buffer_load_\w+ v\d+, v\d+, s\[sgprSrdScaleAlphaVec:", re.M)
_HOIST_LOAD = re.compile(r"^buffer_load_(\w+) v(\d+), v\d+, s\[sgprSrdHoist:", re.M)
_SCALE_LOAD = re.compile(r"^s_load_dword s\S+, s\[[^\]]+\], 0 // load scale[AB]$", re.M)


@functools.lru_cache(maxsize=None)
def _emit(problem_index):
    """Emit one problem group. Cached: each call costs a full solution derivation."""
    return emit_kernels_from_config(
        _CONFIG, limit=8, arch=_ARCH,
        problem_index=problem_index,
        expected_fork_count=_FORKS.get(problem_index, 1),
    )


def _kernels(problem_index):
    results = _emit(problem_index)
    assert len(results) == _FORKS.get(problem_index, 1)
    for base, _, err in results:
        assert err == 0, f"kernel {base!r} failed to emit: {err}"
    return [src for _, src, _ in results]


def _cases(groups):
    return [(group, index) for group in groups for index in range(_FORKS.get(group, 1))]


def _case_ids(cases):
    return [f"g{group}k{index}" for group, index in cases]


def _asm(group, index):
    return _kernels(group)[index]


def _regions(asm):
    """Character offsets of the preloop skip label, the main loop and the epilogue."""
    skip = asm.index("label_SkipPreloopGR:")
    loop = asm.index("label_LoopBeginL:")
    end = asm.index("label_Summation_End")
    assert skip < loop < end
    return skip, loop, end


def _expand(operand):
    """Set of VGPR numbers named by one ``vN`` or ``v[a:b]`` operand."""
    match = re.fullmatch(r"v(\d+)|v\[(\d+):(\d+)\]", operand)
    if not match:
        return set()
    if match.group(1):
        return {int(match.group(1))}
    return set(range(int(match.group(2)), int(match.group(3)) + 1))


_NO_VGPR_DEST = re.compile(r"^(ds_write|ds_store|buffer_store|global_store|s_|v_cmp|v_readfirstlane)")


def _vgpr_writers(text, vgprs):
    """Lines of ``text`` whose destination operand overlaps ``vgprs``."""
    hits = []
    for line in text.splitlines():
        line = line.split("//")[0].strip()
        if not line or _NO_VGPR_DEST.match(line):
            continue
        operands = line.split(None, 1)
        if len(operands) < 2:
            continue
        if _expand(operands[1].split(",")[0].strip()) & vgprs:
            hits.append(line)
    return hits


def _sgpr_workgroup_writers(text):
    return [
        line for line in text.splitlines()
        if re.match(r"^(s_\w+|v_readfirstlane_b32) s\[sgprWorkGroup[012](\+\d)?\]", line)
    ]


@pytest.mark.parametrize("group,index", _cases(_HOISTED), ids=_case_ids(_cases(_HOISTED)))
def test_hoisted_loads_precede_the_main_loop(group, index):
    asm = _asm(group, index)
    skip, loop, end = _regions(asm)
    has_bias, has_sav, has_scale_ab = _EXPECTED[group]
    preloop, epilogue = asm[skip:loop], asm[end:]

    assert _HOIST_BLOCK in preloop
    assert _HOIST_BLOCK not in asm[:skip] and _HOIST_BLOCK not in asm[loop:]
    assert bool(_HOIST_LOAD.search(preloop)) == (has_bias or has_sav)
    assert bool(_SCALE_LOAD.search(preloop)) == has_scale_ab

    # Nothing is left to load in the epilogue.
    assert not _BIAS_LOAD.search(epilogue)
    assert not _SAV_LOAD.search(epilogue)
    assert not _SCALE_LOAD.search(epilogue)
    assert not re.search(r"wait for scaleAB load", epilogue)


@pytest.mark.parametrize("group,index", _cases(_HOISTED), ids=_case_ids(_cases(_HOISTED)))
def test_bias_type_tree_is_emitted_only_for_several_bias_types(group, index):
    asm = _asm(group, index)
    skip, loop, _ = _regions(asm)
    has_bias = _EXPECTED[group][0]
    has_tree = bool(re.search(r"^label_HoistLoad_Bias_End(_\d+)?:", asm[skip:loop], re.M))
    assert has_tree == (has_bias and group != _ONE_BIAS_TYPE)


@pytest.mark.parametrize("group,index", _cases(_HOISTED), ids=_case_ids(_cases(_HOISTED)))
def test_hoist_runs_before_the_tail_jump_on_every_path(group, index):
    """K < DepthU jumps over the main loop from the line after initC; the hoist is before it."""
    asm = _asm(group, index)
    skip, _, _ = _regions(asm)
    hoist = asm.index(_HOIST_BLOCK)
    tail_jump = asm.index("// K < DepthU: jump to tail loop", skip)
    assert skip < hoist < tail_jump


@pytest.mark.parametrize("group,index", _cases(_HOISTED), ids=_case_ids(_cases(_HOISTED)))
def test_epilogue_stages_the_hoisted_vectors_through_lds(group, index):
    asm = _asm(group, index)
    _, _, end = _regions(asm)
    has_bias, has_sav, _ = _EXPECTED[group]
    epilogue = asm[end:]

    if not (has_bias or has_sav):
        assert not re.search(r"wait for hoisted epilogue vector loads", epilogue)
        return
    wait = epilogue.index("s_waitcnt vmcnt(0)                                 // wait for hoisted epilogue vector loads")
    stores = epilogue[wait:]
    assert bool(re.search(r"ds_write_b32 v\d+, v\d+ offset:\d+\s+// store bias", stores)) == has_bias
    assert bool(re.search(r"ds_write_b32 v\d+, v\d+ offset:\d+\s+// store scaleAlpha", stores)) == has_sav


_VECTOR_CONSUMER = "wait for hoisted epilogue vector loads"
_ALPHA_CONSUMER = "Update Alpha with the hoisted scaleA/B product"


def _first_consumer(asm, group):
    """Offset of the first epilogue instruction that reads hoisted data."""
    _, _, end = _regions(asm)
    has_bias, has_sav, has_scale_ab = _EXPECTED[group]
    markers = ([_VECTOR_CONSUMER] if has_bias or has_sav else []) + ([_ALPHA_CONSUMER] if has_scale_ab else [])
    return min(asm.index(marker, end) for marker in markers)


@pytest.mark.parametrize("group,index", _cases(_HOISTED), ids=_case_ids(_cases(_HOISTED)))
def test_hoisted_registers_survive_until_consumed(group, index):
    asm = _asm(group, index)
    skip, loop, end = _regions(asm)
    has_bias, has_sav, has_scale_ab = _EXPECTED[group]
    block = asm[skip:loop]
    hoist_end = skip + block.index(".set sgprSrdHoist, UNDEF")

    if has_bias or has_sav:
        vectors = {int(m.group(2)) for m in _HOIST_LOAD.finditer(block)}
        assert len(vectors) == int(has_bias) + int(has_sav)
        consumer = asm.index(_VECTOR_CONSUMER, end)
        assert not _vgpr_writers(asm[hoist_end:consumer], vectors)
    if has_scale_ab:
        alpha = re.search(r"^v_mul_f32 v(\d+), v\1, s\[sgprHoistScaleB\]", block, re.M)
        assert alpha, "scaled alpha is not computed in the hoist block"
        consumer = asm.index(_ALPHA_CONSUMER, end)
        assert not _vgpr_writers(asm[hoist_end:consumer], {int(alpha.group(1))})


@pytest.mark.parametrize("group,index", _cases(_HOISTED), ids=_case_ids(_cases(_HOISTED)))
def test_hoist_waits_for_its_scalar_loads_before_vector_use(group, index):
    """No vector instruction or buffer load reads a kernarg or scale scalar before lgkmcnt(0)."""
    asm = _asm(group, index)
    skip, loop, _ = _regions(asm)
    pending = False
    for line in asm[skip:loop].splitlines():
        line = line.split("//")[0].strip()
        if re.match(r"^s_load_dword", line):
            pending = True
        elif re.match(r"^s_waitcnt lgkmcnt\(0\)", line):
            pending = False
        elif pending:
            assert not re.match(r"^(v_|buffer_)", line), f"{line!r} runs before the scalar loads landed"


@pytest.mark.parametrize("group,index", _cases(_HOISTED), ids=_case_ids(_cases(_HOISTED)))
def test_tile_coordinates_are_stable_between_hoist_and_epilogue(group, index):
    """The hoisted addresses use the tile's WorkGroup0/2; the epilogue would use the same ones."""
    asm = _asm(group, index)
    hoist = asm.index(_HOIST_BLOCK)
    assert asm.index("label_PersistentLoopStart") < hoist
    assert not _sgpr_workgroup_writers(asm[hoist:_first_consumer(asm, group)])


def _epilogue_kernarg_offsets(epilogue, fields):
    """Byte offset of each field in the packed and the external-struct kernarg loads of the epilogue."""
    regs = {f: int(re.search(rf"^\.set sgpr{f}, (\d+)", epilogue, re.M).group(1)) for f in fields}
    ext_label = epilogue.index("label_LoadExternalEpilogueStruct:")
    ext_end = epilogue.index("label_LoadExternalEpilogueStructEnd:")
    sections = {"packed": epilogue[:ext_label], "ext": epilogue[ext_label:ext_end]}
    result = {}
    for name, text in sections.items():
        loads = [(int(m.group(1)), int(m.group(2)) if m.group(2) else int(m.group(1)), int(m.group(3)))
                 for m in re.finditer(r"^s_load_dword\w* s\[?(\d+)(?::(\d+))?\]?, s\[sgprKernArgAddress:[^\]]+\], (\d+)", text, re.M)]
        offsets = {}
        for field, reg in regs.items():
            for first, last, off in loads:
                if first <= reg <= last:
                    offsets[field] = off + 4 * (reg - first)
        result[name] = offsets
    return result


@pytest.mark.parametrize("group,index", _cases(_HOISTED), ids=_case_ids(_cases(_HOISTED)))
def test_hoisted_kernarg_offsets_match_the_epilogue_loads(group, index):
    """Both kernarg layouts: the hoist reads each field from where the epilogue's own load would."""
    asm = _asm(group, index)
    skip, loop, end = _regions(asm)
    has_bias, has_sav, has_scale_ab = _EXPECTED[group]
    fields = (["AddressBias", "BiasType"] if has_bias else []) + (["AddressScaleAlphaVec"] if has_sav else []) \
        + (["AddressScaleA", "AddressScaleB"] if has_scale_ab else [])
    expected = _epilogue_kernarg_offsets(asm[end:], fields)

    block = asm[skip:loop]
    hoisted = {"packed": set(), "ext": set()}
    ext = False
    for line in block.splitlines():
        if re.match(r"^label_HoistLoadExternalEpilogueStruct(_\d+)?:", line):
            ext = True
        elif re.match(r"^label_HoistLoadExternalEpilogueStructEnd(_\d+)?:", line):
            ext = False
        match = re.match(r"^s_load_dwordx2 s\[sgpr\w+(?:\+\d)?:[^\]]+\], s\[sgprKernArgAddress:[^\]]+\], (\d+)", line)
        if match:
            hoisted["ext" if ext else "packed"].add(int(match.group(1)))
    for layout in ("packed", "ext"):
        assert hoisted[layout] == {expected[layout][f] for f in fields}, layout


@pytest.mark.parametrize("group,index", _cases(_HOISTED), ids=_case_ids(_cases(_HOISTED)))
def test_labels_and_hoist_symbols_are_unique(group, index):
    asm = _asm(group, index)
    labels = re.findall(r"^(label_\w+):", asm, re.M)
    assert len(labels) == len(set(labels))
    for name in re.findall(r"^\.set (sgprHoist\w+|sgprSrdHoist),\s*(?!UNDEF)", asm, re.M):
        assert re.search(rf"^\.set {name}, UNDEF", asm, re.M), f"{name} is never undefined"


@pytest.mark.parametrize("group", _CONTROLS)
def test_controls_keep_their_loads_in_the_epilogue(group):
    asm = _asm(group, 0)
    end = asm.index("label_Summation_End")
    assert _HOIST_BLOCK not in asm
    assert "sgprSrdHoist" not in asm
    assert "wait for hoisted" not in asm
    if group == _EPILOGUE_OFF:
        return
    epilogue = asm[end:]
    assert _BIAS_LOAD.search(epilogue), "bias is no longer loaded in the epilogue"
    # The vector-ScaleAB control has bias only: no ScaleAlphaVec and no scalar scale loads.
    if group != _VECTOR_SCALE_AB:
        assert _SAV_LOAD.search(epilogue)
        assert _SCALE_LOAD.search(epilogue)


@pytest.mark.skipif(shutil.which("amdclang++") is None, reason="amdclang++ not installed")
@pytest.mark.parametrize("group,index", _cases(_HOISTED + _CONTROLS), ids=_case_ids(_cases(_HOISTED + _CONTROLS)))
def test_emitted_assembly_assembles(group, index, tmp_path):
    source = tmp_path / "kernel.s"
    source.write_text(_asm(group, index))
    result = subprocess.run(
        ["amdclang++", "-x", "assembler", "-target", "amdgcn-amd-amdhsa", f"-mcpu={_ARCH}",
         "-mcode-object-version=4", "-c", "-o", str(tmp_path / "kernel.o"), str(source)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr[:2000]
