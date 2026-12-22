"""Tests for AsmBuilder, which builds Asm IR node by node for the optimization pipeline."""

import gc

import pytest
from stinkytofu import (
    AsmBuilder,
    LogicalModule,
    PipelineExtensionPoint,
    Register,
    SEndpgm,
    VAddF32,
    emit_asm,
    lower_logical_module,
    sgpr,
    vgpr,
)


def _lines(text):
    """Non-empty lines with each whitespace run made one space. emit_asm indents instructions and
    emitAssembly does not, which also moves the column trailing comments are aligned to.
    """
    return [" ".join(line.split()) for line in text.splitlines() if line.strip()]


def _built(build, options=None, target="gfx1250"):
    builder = AsmBuilder(target, "kernel", options)
    build(builder)
    return builder.finish().emitAssembly()


# The gfx1250 target names; gfx1250-strict is the toolchain name of gfx1250v0.
TARGETS = ["gfx1250", "gfx1250v0", "gfx1250-strict"]


def _skip_unbuilt(target):
    try:
        AsmBuilder(target, "kernel")
    except ValueError as error:
        if "unsupported architecture" not in str(error):
            raise
        pytest.skip(f"{target} is not built (see STINKYTOFU_ARCHS_TO_BUILD)")


# Instruction records in emit_asm's shape; the parity test builds each through both paths.
PARITY_RECORDS = [
    {"kind": "label", "name": "entry", "alignment": 16},
    {
        "kind": "instruction",
        "mnemonic": "v_add_nc_u32",
        "dst": [vgpr(44)],
        "src": [vgpr(45), vgpr(46)],
    },
    {
        "kind": "instruction",
        "mnemonic": "v_add_nc_u64",
        "dst": [vgpr(48, 2)],
        "src": [vgpr(50, 2), vgpr(52, 2)],
    },
    {
        "kind": "instruction",
        "mnemonic": "v_wmma_f32_16x16x32_bf16",
        "dst": [vgpr(64, 8)],
        "src": [vgpr(72, 8), vgpr(80, 8), vgpr(64, 8)],
        "modifiers": {"mfma": {"reuse_a": True}},
    },
    {
        "kind": "instruction",
        "mnemonic": "ds_load_b128",
        "dst": [vgpr(88, 4)],
        "src": [vgpr(4)],
        "modifiers": {"ds": {"offset": 32}},
        "comment": "tile load",
    },
    {
        "kind": "instruction",
        "form": "gfx1250::v_add_nc_u32::vop3",
        "mnemonic": "v_add_nc_u32",
        "dst": [vgpr(0)],
        "src": [vgpr(1), sgpr(2)],
    },
    {
        "kind": "instruction",
        "form": "gfx1250::v_cmp_eq_f32::vop3",
        "mnemonic": "v_cmp_eq_f32",
        "dst": [sgpr(12)],
        "src": [vgpr(13), Register(0)],
    },
    {
        "kind": "instruction",
        "mnemonic": "s_load_b32",
        "dst": [sgpr(0)],
        "src": [sgpr(2, 2), Register(0)],
        "modifiers": {"smem": {"offset": 4}},
    },
    {
        "kind": "instruction",
        "mnemonic": "s_addk_co_i32",
        "dst": [sgpr(5)],
        "src": [Register(1)],
    },
    {"kind": "instruction", "mnemonic": "s_wait_kmcnt", "src": [Register(0)]},
    {"kind": "instruction", "mnemonic": "s_cbranch_scc0", "target": "done"},
    {"kind": "comment", "text": "standalone comment"},
    {"kind": "blank"},
    {"kind": "label", "name": "done"},
    {"kind": "instruction", "mnemonic": "s_endpgm"},
]


def _build_record(builder, record):
    kind = record["kind"]
    if kind == "label":
        builder.label(record["name"], record.get("alignment", 1))
    elif kind == "comment":
        builder.comment(record["text"])
    elif kind == "blank":
        builder.blank()
    else:
        builder.instruction(
            record["mnemonic"],
            record.get("dst", []),
            record.get("src", []),
            promoted=record.get("form", "").endswith("::vop3"),
            modifiers=record.get("modifiers"),
            target=record.get("target"),
            comment=record.get("comment", ""),
        )


def _emit_record(record):
    record = dict(record)
    if record["kind"] == "instruction":
        record.setdefault("form", f"gfx1250::{record['mnemonic']}")
    return record


def _assert_parity(target, records):
    reference = emit_asm(target, 32, [_emit_record(record) for record in records])

    def build(builder):
        for record in records:
            _build_record(builder, record)

    assert _lines(_built(build, target=target)) == _lines(reference)


@pytest.mark.parametrize("target", TARGETS)
def test_builder_prints_what_emit_asm_prints(target):
    _skip_unbuilt(target)
    records = PARITY_RECORDS
    if target != "gfx1250":
        # The gfx1250v0 table has no s_addk_co_i32.
        records = [r for r in records if r.get("mnemonic") != "s_addk_co_i32"]
    _assert_parity(target, records)


@pytest.mark.parametrize("target", TARGETS)
def test_builder_takes_m0_operands_like_emit_asm(target):
    # An m0 operand turns off finish()'s register-width check, as it does emit_asm's; kept out
    # of PARITY_RECORDS so that module stays width-checked.
    _skip_unbuilt(target)
    _assert_parity(
        target,
        [
            {
                "kind": "instruction",
                "mnemonic": "s_mov_b32",
                "dst": [Register("m", 0, 1)],
                "src": [sgpr(4)],
            },
            {"kind": "instruction", "mnemonic": "s_endpgm"},
        ],
    )


def test_legalize_adds_no_printed_operand():
    def build(legalize):
        def body(builder):
            for record in PARITY_RECORDS:
                if record["kind"] != "instruction":
                    _build_record(builder, record)
                    continue
                builder.instruction(
                    record["mnemonic"],
                    record.get("dst", []),
                    record.get("src", []),
                    promoted=record.get("form", "").endswith("::vop3"),
                    modifiers=record.get("modifiers"),
                    target=record.get("target"),
                    comment=record.get("comment", ""),
                    legalize=legalize,
                )

        return _built(body)

    assert build(True) == build(False)


def test_rejects_register_offset():
    # A VGPR is named by its full number; StinkyTofu's VGPR-MSB pass derives the offset.
    biased = vgpr(44)
    biased.set_offset(-256)
    with pytest.raises(ValueError, match=r"dst\[0\] has a nonzero Register.offset"):
        AsmBuilder("gfx1250", "kernel").instruction("v_mov_b32", [biased], [vgpr(1)])


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            lambda b: b.instruction("not_an_opcode", [], []),
            r"^AsmBuilder\.instruction: unknown instruction 'not_an_opcode' for gfx1250$",
        ),
        (
            lambda b: b.instruction("s_endpgm", [], [], promoted=True),
            "no promoted encoding",
        ),
        (
            lambda b: b.instruction("v_add_nc_u32", [vgpr(0)], [vgpr(1)]),
            "expects 1 dst and 2 src operands",
        ),
        (
            lambda b: b.instruction("v_add_nc_u32", [vgpr(0)], [vgpr(1), sgpr(2)]),
            r"src\[1\] field requires a VGPR",
        ),
        (
            lambda b: b.instruction("v_add_nc_u32", [Register(3)], [vgpr(1), vgpr(2)]),
            "destination must be a physical register",
        ),
        (
            lambda b: b.instruction("v_add_nc_u32", [vgpr(0)], [vgpr(1), 2]),
            r"src\[1\] must be a Register",
        ),
        (lambda b: b.instruction("s_branch", [], []), "requires 'target'"),
        (
            lambda b: b.instruction("s_branch", [], [Register(0)], target="x"),
            "takes 'target', not src operands",
        ),
        (
            lambda b: b.instruction("s_branch", [], [], target="1bad"),
            "not a valid label name",
        ),
        (
            lambda b: b.instruction("s_endpgm", [], [], target="x"),
            "only valid for an instruction",
        ),
        (
            lambda b: b.instruction("s_endpgm", [], [], comment="two\nlines"),
            "single line",
        ),
        (
            lambda b: b.instruction("s_endpgm", [], [], modifiers=[1]),
            "'modifiers' must be a dict",
        ),
        (
            lambda b: b.instruction(
                "ds_load_b128",
                [vgpr(0, 4)],
                [vgpr(4)],
                modifiers={"ds": {"offset0": 1}},
            ),
            "offset0/offset1 require na=2",
        ),
        (
            lambda b: b.instruction("s_endpgm", [], [], modifiers={"ds": {}}),
            "modifier 'ds' is only valid on DS instructions",
        ),
        (lambda b: b.label("1bad"), "not a valid label name"),
        (lambda b: b.label("x", 3), "power of two"),
        (lambda b: b.comment("a\nb"), "single line"),
        (lambda b: b.read_write_dests("s_endpgm", True), "no promoted encoding"),
        (
            lambda b: b.read_write_dests("not_an_opcode"),
            r"^AsmBuilder\.read_write_dests: unknown instruction",
        ),
    ],
)
def test_rejected_call_raises_and_builds_nothing(call, message):
    def build(builder, failing):
        builder.label("start")
        builder.instruction("s_mov_b32", [sgpr(1)], [sgpr(2)])
        if failing:
            with pytest.raises(ValueError, match=message):
                call(builder)
        builder.instruction("s_endpgm", [], [])

    assert _built(lambda b: build(b, True)) == _built(lambda b: build(b, False))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    ("mnemonic", "replacement"),
    [
        ("ds_load_b192", "ds_load_b128 and ds_load_b64"),
        ("ds_store_b192", "ds_store_b128 and ds_store_b64"),
        ("ds_store_b256", "two ds_store_b128"),
        ("s_waitcnt", "s_wait_loadcnt, s_wait_storecnt, s_wait_dscnt or s_wait_kmcnt"),
        ("s_barrier", "s_barrier_signal -1 and s_barrier_wait -1"),
    ],
)
def test_rejects_the_forms_the_assembler_rejects(target, mnemonic, replacement):
    # The descriptor table has these, but the assembler does not take them on gfx1250.
    _skip_unbuilt(target)
    expected = f"the assembler rejects '{mnemonic}' on {target}; use {replacement}"

    def build(builder, failing):
        builder.instruction("s_mov_b32", [sgpr(1)], [sgpr(2)])
        if failing:
            with pytest.raises(ValueError) as error:
                builder.instruction(mnemonic, [], [])
            assert str(error.value) == f"AsmBuilder.instruction: {expected}"
        builder.instruction("s_endpgm", [], [])

    assert _built(lambda b: build(b, True), target=target) == _built(
        lambda b: build(b, False), target=target
    )


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    ("mnemonic", "dst", "src"),
    [
        ("v_dual_mov_b32", [vgpr(0)], [vgpr(1)]),
        ("v_dual_fmac_f32", [vgpr(0)], [vgpr(1), vgpr(2)]),
    ],
    ids=["v_dual_mov_b32", "v_dual_fmac_f32"],
)
def test_rejects_a_vopd_component_alone(target, mnemonic, dst, src):
    # A v_dual_* descriptor is one half of a VOPD or VOPD3 instruction; the assembler
    # takes it only as "X :: Y", which emit_asm prints from a dual record.
    _skip_unbuilt(target)
    expected = (
        f"AsmBuilder.instruction: the assembler rejects '{mnemonic}' alone; it is one "
        "half of a VOPD or VOPD3 instruction (emit_asm's 'dual' record)"
    )

    def build(builder, failing):
        builder.instruction("s_mov_b32", [sgpr(1)], [sgpr(2)])
        if failing:
            with pytest.raises(ValueError) as error:
                builder.instruction(mnemonic, dst, src)
            assert str(error.value) == expected
        builder.instruction("s_endpgm", [], [])

    assert _built(lambda b: build(b, True), target=target) == _built(
        lambda b: build(b, False), target=target
    )


def test_rejected_label_does_not_define_the_name():
    builder = AsmBuilder("gfx1250", "kernel")
    builder.instruction("s_branch", [], [], target="loop")
    with pytest.raises(ValueError, match="power of two"):
        builder.label("loop", 3)
    with pytest.raises(
        ValueError, match=r"undefined branch target 'loop' \(branch at node 0\)"
    ):
        builder.finish()
    builder.label("loop", 4)  # the rejected call left no duplicate behind
    builder.instruction("s_endpgm", [], [])
    assert ".align 4\nloop:" in builder.finish().emitAssembly()


def test_rejected_branch_leaves_no_target():
    builder = AsmBuilder("gfx1250", "kernel")
    with pytest.raises(ValueError, match="takes 'target'"):
        builder.instruction("s_branch", [], [Register(0)], target="nowhere")
    builder.instruction("s_endpgm", [], [])
    assert "s_endpgm" in builder.finish().emitAssembly()


def test_duplicate_label_is_rejected():
    builder = AsmBuilder("gfx1250", "kernel")
    builder.label("x")
    with pytest.raises(ValueError, match="duplicate label 'x'"):
        builder.label("x")


def test_finish_closes_the_builder_and_the_module_outlives_it():
    builder = AsmBuilder("gfx1250", "kernel")
    builder.instruction("s_endpgm", [], [])
    module = builder.finish()
    for call in (
        lambda: builder.instruction("s_endpgm", [], []),
        lambda: builder.label("x"),
        lambda: builder.comment("x"),
        builder.blank,
        builder.finish,
    ):
        with pytest.raises(ValueError, match="finish\\(\\) was already called"):
            call()
    del builder
    gc.collect()
    assert "s_endpgm" in module.emitAssembly()


def test_finish_checks_read_write_sources_only_when_legalized():
    # Without legalize the read of s5 is not added, and finish() does not ask for it.
    builder = AsmBuilder("gfx1250", "kernel")
    builder.instruction("s_addk_co_i32", [sgpr(5)], [Register(1)], legalize=False)
    builder.instruction("s_endpgm", [], [])
    assert "s_addk_co_i32 s5, 1" in _lines(builder.finish().emitAssembly())


@pytest.mark.parametrize(
    ("mnemonic", "promoted", "positions"),
    [
        ("s_addk_co_i32", False, [0]),
        ("s_bitset0_b32", False, [0]),
        ("s_bitset1_b32", False, [0]),
        ("s_cmov_b32", False, [0]),
        ("v_swap_b32", False, [0, 1]),
        ("v_add_f32", False, []),
        ("v_add_f32", True, []),
        ("v_cvt_pk_fp8_f32", False, []),  # read-write only by an instance's op_sel
    ],
)
def test_read_write_dests_reads_the_descriptor(mnemonic, promoted, positions):
    assert (
        AsmBuilder("gfx1250", "kernel").read_write_dests(mnemonic, promoted)
        == positions
    )


def _loop(builder):
    builder.instruction("s_mov_b32", [sgpr(0)], [Register(0)])
    builder.label("loop_top")
    builder.instruction("s_add_u32", [sgpr(0)], [sgpr(0), Register(1)])
    builder.comment("tail")
    builder.instruction("s_cmp_lt_u32", [], [sgpr(0), sgpr(1)])
    builder.instruction("s_cbranch_scc1", [], [], target="loop_top")
    builder.blank()
    builder.label("loop_exit")
    builder.instruction("s_endpgm", [], [])


def test_set_group_range_covers_the_loop_by_label():
    builder = AsmBuilder("gfx1250", "kernel")
    _loop(builder)
    info = builder.set_group_range("loopWithPrefetch", "loop_top", "loop_exit")
    assert info == {
        "group": "loopWithPrefetch",
        "first": "loop_top",
        "last_mnemonic": "s_cbranch_scc1",
        "nodes": 5,
        "instructions": 3,
        "labels": 1,
        "directives": 1,
    }
    inclusive = builder.set_group_range(
        "loopWithPrefetch", "loop_top", "loop_exit", end_inclusive=True
    )
    assert inclusive["last_label"] == "loop_exit" and inclusive["nodes"] == 7


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("noSuchGroup", "loop_top", "loop_exit"), "registered no group 'noSuchGroup'"),
        (
            ("loopWithPrefetch", "missing", "loop_exit"),
            "label 'missing' is not in the entry block \\(no such label was built\\)",
        ),
        (
            ("loopWithPrefetch", "loop_exit", "loop_top"),
            "end_label does not follow first_label",
        ),
        (
            ("loopWithPrefetch", "loop_top", "loop_top"),
            "the range holds no instruction besides labels",
        ),
    ],
)
def test_set_group_range_rejects_bad_ranges(args, message):
    builder = AsmBuilder("gfx1250", "kernel")
    _loop(builder)
    builder.finish()  # allowed after finish()
    with pytest.raises(ValueError, match=message):
        builder.set_group_range(*args)


def test_set_group_range_rejects_a_range_of_labels_only():
    builder = AsmBuilder("gfx1250", "kernel")
    builder.label("first")
    builder.comment("between")
    builder.blank()
    builder.label("second", 16)
    builder.label("third")
    builder.instruction("s_endpgm", [], [])
    for args, inclusive in (
        (("first", "second"), False),
        (("first", "third"), False),
        (("first", "third"), True),
        (("first", "first"), True),
    ):
        with pytest.raises(
            ValueError, match="the range holds no instruction besides labels"
        ):
            builder.set_group_range("loopWithPrefetch", *args, end_inclusive=inclusive)


@pytest.mark.parametrize("allocate", [False, True], ids=["moved", "deleted"])
def test_set_group_range_after_the_pipeline_raises(allocate):
    # The pipeline moves labels out of the entry block, and with register allocation on it
    # deletes the unreachable block after s_endpgm together with its labels.
    options = {"OptLevel": 0}
    if allocate:
        options.update(
            {
                "RegisterAllocation": 2,
                "RegisterAllocationConfig": "classes=v,allocator=greedy",
            }
        )
    builder = AsmBuilder("gfx1250", "kernel", options)
    _loop(builder)
    builder.label("dead_top")
    builder.instruction("s_add_u32", [sgpr(2)], [sgpr(2), Register(1)])
    builder.label("dead_end")
    builder.instruction("s_endpgm", [], [])
    module = builder.finish()
    module.runOptimizationPipeline()
    # Only register allocation deletes the unreachable block.
    assert ("dead_top:" in module.emitAssembly()) == (not allocate)
    for first, end in (("loop_top", "loop_exit"), ("dead_top", "dead_end")):
        with pytest.raises(
            ValueError, match="runOptimizationPipeline\\(\\) already ran"
        ):
            builder.set_group_range("loopWithPrefetch", first, end)


@pytest.mark.parametrize(
    ("arch", "options", "message"),
    [
        (
            "gfx9999",
            None,
            r"^AsmBuilder\.__init__: unsupported architecture 'gfx9999'$",
        ),
        ("gfx1250", [], "'options' must be a dict or None"),
        ("gfx1250", {"EnableESM": True}, "unknown option 'EnableESM'"),
        ("gfx1250", {1: True}, "option keys must be strings"),
        ("gfx1250", {"OptLevel": True}, "option 'OptLevel' has the wrong type"),
        ("gfx1250", {"OptLevel": "1"}, "option 'OptLevel' has the wrong type"),
        ("gfx1250", {"EnableESM2": 1}, "option 'EnableESM2' has the wrong type"),
        ("gfx1250", {"ArchName": "gfx950"}, "option 'ArchName' names 'gfx950'"),
        ("gfx1250", {"wavefrontSize": 64}, "option 'wavefrontSize' is 64"),
        (
            "gfx1250",
            {"OptimizationPipeline": 1},
            "option 'OptimizationPipeline' has the wrong type",
        ),
        (
            "gfx1250",
            {"OptimizationPipeline": "minimal"},
            (
                r"^AsmBuilder\.__init__: OptimizationPipeline: unknown value 'minimal' "
                r"\(known: '', 'fmha-minimal'\)$"
            ),
        ),
        (
            "gfx1250",
            {
                "OptimizationPipeline": "fmha-minimal",
                "OptLevel": 1,
                "RegisterAllocation": 2,
                "EnableWaitCntInsertion": True,
                "VerifyEach": True,
            },
            (
                r"refused: OptLevel is 1, must be 0; RegisterAllocation is 2, must be 0; "
                r"EnableWaitCntInsertion is set; VerifyEach is set\. Unset"
            ),
        ),
        (
            "gfx1250",
            {
                "OptimizationPipeline": "fmha-minimal",
                "RequiresVNopAfterTensorOp": True,
            },
            (
                r"^AsmBuilder\.__init__: OptimizationPipeline 'fmha-minimal' refused: "
                r"RequiresVNopAfterTensorOp is set\. Unset OptimizationPipeline to run "
                r"the full gfx1250 pipeline\.$"
            ),
        ),
    ],
)
def test_constructor_rejects_bad_arguments(arch, options, message):
    with pytest.raises(ValueError, match=message):
        AsmBuilder(arch, "kernel", options)


@pytest.mark.parametrize("target", TARGETS)
def test_constructor_accepts_matching_target_options(target):
    _skip_unbuilt(target)
    AsmBuilder(
        target,
        "kernel",
        {
            "ArchName": target,
            "wavefrontSize": 32,
            "OptLevel": 0,
        },
    )


def _straight_line_kernel(builder):
    # Nothing here for StinkyRemoveNopPass, AsmMovePropagationPass or SetMatrixReusePass
    # to change, which run in the default pipeline and not in fmha-minimal.
    builder.instruction("s_add_u32", [sgpr(30)], [sgpr(21), sgpr(24)])
    builder.instruction(
        "v_wmma_f32_16x16x32_bf16",
        [vgpr(64, 8)],
        [vgpr(72, 8), vgpr(80, 8), vgpr(64, 8)],
    )
    builder.instruction("s_endpgm", [], [])


# The options OptimizationPipeline "fmha-minimal" takes (Module.hpp). VgprMsbMode is
# pinned, so the host's comgr does not decide whether there is an s_set_vgpr_msb.
_DEFAULT_O0 = {"OptLevel": 0, "VgprMsbMode": 2}
_MINIMAL = {**_DEFAULT_O0, "OptimizationPipeline": "fmha-minimal"}


def _optimized(options, build=_straight_line_kernel):
    builder = AsmBuilder("gfx1250", "kernel", options)
    build(builder)
    module = builder.finish()
    module.runOptimizationPipeline()
    return module


def test_fmha_minimal_accepts_the_options_it_needs_and_inert_ones():
    AsmBuilder(
        "gfx1250",
        "kernel",
        {**_MINIMAL, "EnableRemarks": True, "TimePasses": True, "TileA0": 1},
    )


# The entry prologue InsertInitialUnclausedVmemPass writes in the default pipeline
# without register allocation (Gfx1250Backend.cpp). fmha-minimal does not run it.
_ENTRY_PROLOGUE = (
    "s_mov_b64 s[64:65], 0\n"
    "v_nop\n"
    "global_prefetch_b8 v0, s[64:65] th:TH_LOAD_RT scope:SCOPE_SE\n"
)


def test_fmha_minimal_writes_the_default_pipelines_straight_line_code_without_prologue():
    default = _optimized(_DEFAULT_O0)
    minimal = _optimized(_MINIMAL)
    assert default.emitAssembly() == _ENTRY_PROLOGUE + minimal.emitAssembly()
    # The prologue's s[64:65] is the default's highest SGPR; the kernel's own is s30.
    assert default.getRequiredSgprCount(0, [0, 0, 0]) == 66
    assert minimal.getRequiredSgprCount(0, [0, 0, 0]) == 31
    # AccumulateInstructionSizePass, which stores the byte total, does not run.
    assert default.getTotalInstructionBytes() == 40
    assert minimal.getTotalInstructionBytes() == -1


def _wmma_then_a_reader(builder):
    builder.instruction(
        "v_wmma_f32_16x16x32_bf16",
        [vgpr(64, 8)],
        [vgpr(72, 8), vgpr(80, 8), vgpr(64, 8)],
    )
    builder.instruction("v_add_f32", [vgpr(100)], [vgpr(64), vgpr(65)])
    builder.instruction("s_endpgm", [], [])


def test_fmha_minimal_leaves_the_coexec_gap_to_the_producer():
    # By default InsertCoexecHazardPass puts v_nop between a WMMA and a VALU that
    # reads its result. fmha-minimal does not run it, and nothing reports the gap.
    def gap(options):
        lines = _lines(_optimized(options, _wmma_then_a_reader).emitAssembly())
        wmma = next(i for i, line in enumerate(lines) if line.startswith("v_wmma"))
        return lines[wmma + 1 : lines.index("v_add_f32 v100, v64, v65")]

    assert gap(_DEFAULT_O0) == ["v_nop"] * 4
    assert gap(_MINIMAL) == []


def test_a_pass_registered_after_finish_refuses_fmha_minimal_and_changes_nothing():
    # AsmBuilder checks the options; an extension-point pass can only be added to
    # the finished module, so runOptimizationPipeline checks again.
    builder = AsmBuilder("gfx1250", "kernel", _MINIMAL)
    _straight_line_kernel(builder)
    module = builder.finish()
    module.registerPassAtExtensionPoint(PipelineExtensionPoint.EndOfPipeline, "x")
    before = module.emitAssembly()
    with pytest.raises(
        ValueError,
        match=r"^runOptimizationPipeline: OptimizationPipeline 'fmha-minimal' refused: "
        r"a pass is registered at an extension point \(this pipeline has none\)\.",
    ):
        module.runOptimizationPipeline()
    assert module.emitAssembly() == before


def test_run_optimization_pipeline_refuses_options_of_a_module_not_built_by_asm_builder():
    # lower_logical_module takes the options without AsmBuilder's check.
    logical = LogicalModule("kernel")
    logical.add(VAddF32(dest=vgpr(0), src0=vgpr(1), src1=vgpr(2)))
    logical.add(SEndpgm())
    module = lower_logical_module(
        logical, [12, 5, 0], {"OptimizationPipeline": "fmha-minimal", "OptLevel": 1}
    )
    before = module.emitAssembly()
    with pytest.raises(
        ValueError,
        match=r"^runOptimizationPipeline: OptimizationPipeline 'fmha-minimal' refused: "
        r"OptLevel is 1, must be 0\. Unset",
    ):
        module.runOptimizationPipeline()
    assert module.emitAssembly() == before
