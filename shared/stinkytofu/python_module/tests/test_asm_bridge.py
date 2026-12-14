"""Tests for the thin, batch assembly-emission bridge."""

import pytest
from stinkytofu import Register, hwreg, sgpr, vgpr
from stinkytofu import emit_asm as _raw_emit_asm


def emit_asm(target, wave_size, items):
    prepared = []
    for raw in items:
        item = dict(raw)
        if item.get("kind") == "instruction" and "form" not in item and "mnemonic" in item:
            item["form"] = f"gfx1250::{item['mnemonic']}"
        prepared.append(item)
    return _raw_emit_asm(target, wave_size, prepared)


def _emit(items):
    return emit_asm("gfx1250", 32, items)


def representative_items():
    return [
        {"kind": "label", "name": "entry", "alignment": 16},
        {"kind": "instruction", "mnemonic": "s_set_vgpr_msb", "src": [Register(65)]},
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
        },
        {
            "kind": "instruction",
            "mnemonic": "ds_load_b128",
            "dst": [vgpr(88, 4)],
            "src": [vgpr(4)],
            "modifiers": {"ds": {"offset": 32}},
        },
        {"kind": "instruction", "mnemonic": "s_cbranch_scc0", "target": "done"},
        {"kind": "comment", "text": "standalone comment"},
        {"kind": "blank"},
        # The three audited packed-custom shapes: FMA with SGPR-pair src1,
        # MUL with SGPR-pair src1, and MUL with VGPR-pair src1/op_sel_hi.
        # dst=v[0:1], src0=v[2:3], src1=s[4:5], src2=v[6:7]
        {"kind": "custom", "text": ".long 0xcc1f4400\n.long 0x9c180902"},
        # dst=v[8:9], src0=v[10:11], src1=s[12:13]
        {"kind": "custom", "text": ".long 0xcc280008\n.long 0x1800190a"},
        # dst=v[14:15], src0=v[16:17], src1=v[18:19], op_sel_hi=[0,1,1]
        {"kind": "custom", "text": ".long 0xcc28000e\n.long 0x18022510"},
        {"kind": "alignment", "bytes": 32},
        {"kind": "label", "name": "done"},
        {"kind": "instruction", "mnemonic": "s_endpgm"},
    ]


def test_emit_asm_mixes_typed_and_custom_records_in_order():
    assembly = _emit(representative_items())

    expected_fragments = [
        ".align 16\nentry:\n",
        "s_set_vgpr_msb 65",
        "v_add_nc_u32 v44, v45, v46",
        "v_add_nc_u64 v[48:49], v[50:51], v[52:53]",
        "v_wmma_f32_16x16x32_bf16 v[64:71], v[72:79], v[80:87], v[64:71]",
        "ds_load_b128 v[88:91], v4 offset:32",
        "s_cbranch_scc0 done",
        "// standalone comment\n\n",
        ".long 0xcc1f4400\n.long 0x9c180902\n",
        ".long 0xcc280008\n.long 0x1800190a\n",
        ".long 0xcc28000e\n.long 0x18022510\n",
        ".align 32\ndone:\n",
        "s_endpgm",
    ]
    positions = [assembly.index(fragment) for fragment in expected_fragments]
    assert positions == sorted(positions)


def test_emit_asm_repeated_calls_do_not_share_state():
    first = emit_asm(
        "gfx1250",
        32,
        [{"kind": "label", "name": "first"}, {"kind": "instruction", "mnemonic": "s_endpgm"}],
    )
    second = emit_asm(
        "gfx1250",
        32,
        [{"kind": "label", "name": "second"}, {"kind": "instruction", "mnemonic": "s_endpgm"}],
    )
    assert "first:" in first and "second:" not in first
    assert "second:" in second and "first:" not in second


@pytest.mark.parametrize(
    "bad_items, message",
    [
        (
            [{"kind": "instruction", "mnemonic": "not_an_opcode"}],
            "item\\[0\\].*unknown instruction",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "v_add_nc_u32",
                    "dst": [vgpr(0)],
                    "src": [vgpr(1)],
                }
            ],
            "expects 1 dst and 2 src",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "v_add_nc_u32",
                    "dst": [vgpr(0)],
                    "src": [vgpr(1), 2],
                }
            ],
            "field 'src'\\[1\\] must be a Register",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "v_add_nc_u32",
                    "dst": [Register(3)],
                    "src": [vgpr(1), vgpr(2)],
                }
            ],
            "destination must be a physical register",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "v_add_nc_u32",
                    "dst": [vgpr(0)],
                    "src": [Register("0\\ns_branch hidden"), vgpr(2)],
                }
            ],
            "string literals are only allowed",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "v_add_nc_u64",
                    "dst": [vgpr(0)],
                    "src": [vgpr(2, 2), vgpr(4, 2)],
                }
            ],
            "register width 1, expected 2",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "v_add_nc_u32",
                    "dst": [vgpr(0)],
                    "src": [vgpr(1), vgpr(2)],
                    "modifiers": {"ds": {"offset": 4}},
                }
            ],
            "modifier 'ds' is only valid",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "ds_load_b128",
                    "dst": [vgpr(0, 4)],
                    "src": [vgpr(4)],
                    "modifiers": {"ds": {"offset0": 1, "offset1": 2}},
                }
            ],
            "offset0/offset1 require na=2",
        ),
        (
            [
                {"kind": "label", "name": "duplicate"},
                {"kind": "label", "name": "duplicate"},
            ],
            "duplicate label",
        ),
        (
            [
                {"kind": "instruction", "mnemonic": "s_branch", "target": "missing"},
            ],
            "undefined branch target",
        ),
        (
            [{"kind": "label", "name": "bad_alignment", "alignment": 3}],
            "power of two",
        ),
        ([{"kind": "alignment", "bytes": 3}], "power of two"),
        ([{"kind": "comment", "text": "safe\ns_endpgm"}], "single line"),
        ([{"kind": "comment", "text": "safe\0hidden"}], "NUL bytes"),
        ([{"kind": "blank", "text": "s_endpgm"}], "unknown field 'text'"),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "v_add_nc_u32",
                    "dst": [vgpr(0)],
                    "src": [Register(), vgpr(2)],
                }
            ],
            "invalid/null Register",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "ds_load_b128",
                    "dst": [vgpr(0, 4)],
                    "src": [vgpr(4)],
                    "modifiers": {"ds": {"gds": True}},
                }
            ],
            "gds=True.*unsupported",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "v_add_f32",
                    "dst": [vgpr(0)],
                    "src": [vgpr(1), vgpr(2)],
                    "modifiers": {"vop3p": {"op_sel_hi": [0, 1, 1]}},
                }
            ],
            "vop3p.*only valid on VOP3P",
        ),
        ([{"kind": "custom", "text": "s_branch hidden"}], "custom line 1"),
    ],
)
def test_emit_asm_rejects_invalid_records(bad_items, message):
    with pytest.raises(ValueError, match=message):
        _emit(bad_items)


def test_emit_asm_recovers_after_error():
    with pytest.raises(ValueError):
        _emit([{"kind": "instruction", "mnemonic": "bad"}])

    assert "s_endpgm" in emit_asm("gfx1250", 32, [{"kind": "instruction", "mnemonic": "s_endpgm"}])


@pytest.mark.parametrize("mnemonic", ["s_delay_alu", "buffer_load_b96"])
def test_emit_asm_rejects_unverified_typed_instruction_without_abort(mnemonic):
    with pytest.raises(ValueError, match="unsupported by the T01 typed bridge allowlist"):
        _emit([{"kind": "instruction", "mnemonic": mnemonic}])

    assert "s_endpgm" in emit_asm("gfx1250", 32, [{"kind": "instruction", "mnemonic": "s_endpgm"}])


def test_emit_asm_rejects_target_and_wave_mismatch():
    with pytest.raises(ValueError, match="unsupported architecture"):
        emit_asm("gfx9999", 32, [])
    with pytest.raises(ValueError, match="does not match"):
        emit_asm("gfx1250", 64, [])


def test_emit_asm_supports_audited_negated_vfma_src0():
    source = vgpr(1)
    source.set_minus(True)
    assembly = emit_asm(
        "gfx1250",
        32,
        [
            {
                "kind": "instruction",
                "mnemonic": "v_fma_f32",
                "dst": [vgpr(0)],
                "src": [source, vgpr(2), vgpr(3)],
            }
        ],
    )
    assert "v_fma_f32 v0, -v1, v2, v3" in assembly


_ALL_TARGETS = ["gfx1250", "gfx1250v0", "gfx1250-strict"]


@pytest.mark.parametrize(
    ("mnemonic", "sources", "negated_index", "expected", "target"),
    [
        (mnemonic, sources, negated_index, expected, target)
        for mnemonic, sources, negated_index, expected in (
            ("v_add_f32", [1, 2], 0, "v_add_f32 v0, -v1, v2"),
            ("v_add_f32", [1, 2], 1, "v_add_f32 v0, v1, -v2"),
            ("v_mul_f32", [1, 2], 0, "v_mul_f32 v0, -v1, v2"),
            ("v_mul_f32", [1, 2], 1, "v_mul_f32 v0, v1, -v2"),
            ("v_max_num_f32", [1, 2], 0, "v_max_num_f32 v0, -v1, v2"),
            ("v_max_num_f32", [1, 2], 1, "v_max_num_f32 v0, v1, -v2"),
            ("v_fma_f32", [1, 2, 3], 1, "v_fma_f32 v0, v1, -v2, v3"),
            ("v_exp_f32", [1], 0, "v_exp_f32 v0, -v1"),
        )
        # v_max_num_f32 is defined for gfx1250 only.
        for target in (["gfx1250"] if mnemonic == "v_max_num_f32" else _ALL_TARGETS)
    ],
)
def test_emit_asm_supports_negated_float_sources(
    mnemonic, sources, negated_index, expected, target
):
    _skip_unbuilt(target)
    registers = [vgpr(index) for index in sources]
    registers[negated_index].set_minus(True)
    assembly = emit_asm(
        target,
        32,
        [
            {
                "kind": "instruction",
                "mnemonic": mnemonic,
                "dst": [vgpr(0)],
                "src": registers,
            }
        ],
    )
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [expected]


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_supports_negated_vfma_src2(target):
    _skip_unbuilt(target)
    negated_first = vgpr(8)
    negated_first.set_minus(True)
    negated_second = vgpr(13)
    negated_second.set_minus(True)
    assembly = emit_asm(
        target,
        32,
        [
            {
                "kind": "instruction",
                "mnemonic": "v_fma_f32",
                "dst": [vgpr(86)],
                "src": [vgpr(102), sgpr(36), negated_first],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_fma_f32",
                "dst": [vgpr(230)],
                "src": [sgpr(36), vgpr(154), negated_second],
            },
        ],
    )
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [
        "v_fma_f32 v86, v102, s36, -v8",
        "v_fma_f32 v230, s36, v154, -v13",
    ]


def test_emit_asm_supports_fmha_bwd_signed_scalar_integer_forms():
    assembly = emit_asm(
        "gfx1250",
        32,
        [
            {
                "kind": "instruction",
                "mnemonic": "s_add_i32",
                "dst": [sgpr(0)],
                "src": [sgpr(1), Register(-4)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_sub_i32",
                "dst": [sgpr(2)],
                "src": [sgpr(3), Register(5)],
            },
            {"kind": "instruction", "mnemonic": "s_cmp_eq_i32", "src": [sgpr(92), Register(0)]},
            {"kind": "instruction", "mnemonic": "s_cmp_ge_i32", "src": [sgpr(4), Register(-1)]},
            {"kind": "instruction", "mnemonic": "s_cmp_le_i32", "src": [Register(-2), sgpr(5)]},
            {
                "kind": "instruction",
                "form": "gfx1250::v_cmp_gt_i32::vop3",
                "mnemonic": "v_cmp_gt_i32",
                "dst": [sgpr(4)],
                "src": [vgpr(1), Register(3)],
            },
        ],
    )

    assert "s_add_i32 s0, s1, -4" in assembly
    assert "s_sub_i32 s2, s3, 5" in assembly
    assert "s_cmp_eq_i32 s92, 0" in assembly
    assert "s_cmp_ge_i32 s4, -1" in assembly
    assert "s_cmp_le_i32 -2, s5" in assembly
    assert "v_cmp_gt_i32_e64 s4, v1, 3" in assembly


_SCC = Register("SCC", 0, 1)


# The emitter treats every SCC source as implicit and does not print it, so an explicit SCC
# operand would emit a line with too few operands (e.g. "s_cmp_ge_i32 0" or "v_mov_b32 v0").
# Scalar fields reject it as a non-scalar register; every other field rejects SCC itself.
_EXPLICIT_SCC_CASES = [
    ("s_cmp_ge_i32", [], [_SCC, Register(0)], "field requires a scalar register"),
    ("s_cmp_eq_u32", [], [sgpr(1), _SCC], "field requires a scalar register"),
    ("s_add_i32", [sgpr(0)], [_SCC, sgpr(1)], "field requires a scalar register"),
    ("s_add_u32", [sgpr(0)], [sgpr(1), _SCC], "field requires a scalar register"),
    ("s_cselect_b32", [sgpr(0)], [_SCC, sgpr(1)], "field requires a scalar register"),
    ("s_mov_b32", [sgpr(0)], [_SCC], "field requires a scalar register"),
    ("v_mov_b32", [vgpr(0)], [_SCC], "explicit SCC operand is not supported"),
    ("v_add_nc_u32", [vgpr(0)], [_SCC, vgpr(1)], "explicit SCC operand is not supported"),
]


@pytest.mark.parametrize("mnemonic, dst, src, message", _EXPLICIT_SCC_CASES)
def test_emit_asm_rejects_explicit_scc_operand(mnemonic, dst, src, message):
    item = {"kind": "instruction", "mnemonic": mnemonic, "dst": dst, "src": src}
    with pytest.raises(ValueError, match=message):
        _emit([item])


def test_emit_asm_supports_t00_descriptor_aliases_and_scalar_vcc_forms():
    assembly = emit_asm(
        "gfx1250",
        32,
        [
            {
                "kind": "instruction",
                "mnemonic": "s_add_co_ci_u32",
                "dst": [sgpr(0)],
                "src": [sgpr(1), Register(-2147483648)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_add_co_i32",
                "dst": [sgpr(2)],
                "src": [sgpr(3), Register(69632)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_add_co_u32",
                "dst": [sgpr(4)],
                "src": [Register(69632), sgpr(5)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_sub_co_i32",
                "dst": [sgpr(6)],
                "src": [Register(0), sgpr(7)],
            },
            {"kind": "instruction", "mnemonic": "s_code_end"},
            {"kind": "instruction", "mnemonic": "s_version", "src": [Register(0x4009)]},
            {"kind": "instruction", "mnemonic": "s_wait_idle"},
            {
                "kind": "instruction",
                "mnemonic": "v_max_num_f32",
                "dst": [vgpr(0)],
                "src": [vgpr(1), vgpr(2)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_sub_nc_i32",
                "dst": [vgpr(3)],
                "src": [sgpr(8), vgpr(4)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_subrev_nc_u32",
                "dst": [vgpr(5)],
                "src": [sgpr(9), vgpr(6)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_max3_num_f32",
                "dst": [vgpr(7)],
                "src": [vgpr(8), vgpr(9), vgpr(10)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_permlanex16_b32",
                "dst": [vgpr(11)],
                "src": [vgpr(12), sgpr(10), sgpr(11)],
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
                "mnemonic": "v_cmp_le_u32",
                "dst": [Register("vcc_lo", 0, 1)],
                "src": [sgpr(13), vgpr(14)],
            },
            {
                "kind": "instruction",
                "form": "gfx1250::v_cndmask_b32::vop3",
                "mnemonic": "v_cndmask_b32",
                "dst": [vgpr(15)],
                "src": [vgpr(16), vgpr(17), sgpr(14)],
            },
        ],
    )
    for expected in (
        "s_add_co_ci_u32 s0, s1, -2147483648",
        "s_add_co_i32 s2, s3, 69632",
        "s_add_co_u32 s4, 69632, s5",
        "s_sub_co_i32 s6, 0, s7",
        "s_code_end",
        "s_version 16393",
        "s_wait_idle",
        "v_max_num_f32 v0, v1, v2",
        "v_sub_nc_i32 v3, s8, v4",
        "v_subrev_nc_u32 v5, s9, v6",
        "v_max3_num_f32 v7, v8, v9, v10",
        "v_permlanex16_b32 v11, v12, s10, s11",
        "v_cmp_eq_f32_e64 s12, v13, 0",
        "v_cmp_le_u32 vcc_lo, s13, v14",
        "v_cndmask_b32_e64 v15, v16, v17, s14",
    ):
        assert expected in assembly


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_supports_fmha_softcap_and_dropout_vector_ops(target):
    # v_tanh_f32 (attention logit softcap); v_xor_b32 and v_perm_b32 (Philox dropout RNG and its byte transpose).
    # Both gfx1250 steppings share the instruction set; gfx1250-strict is the toolchain name of gfx1250v0.
    try:
        _raw_emit_asm(target, 32, [])
    except ValueError as error:
        if "unsupported architecture" not in str(error):
            raise
        pytest.skip(f"{target} is not built (see STINKYTOFU_ARCHS_TO_BUILD)")
    assembly = emit_asm(
        target,
        32,
        [
            {"kind": "instruction", "mnemonic": "v_tanh_f32", "dst": [vgpr(1)], "src": [vgpr(2)]},
            {
                "kind": "instruction",
                "mnemonic": "v_xor_b32",
                "dst": [vgpr(3)],
                "src": [vgpr(4), vgpr(5)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_xor_b32",
                "dst": [vgpr(6)],
                "src": [sgpr(7), vgpr(8)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_perm_b32",
                "dst": [vgpr(9)],
                "src": [vgpr(10), vgpr(11), sgpr(12)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_perm_b32",
                "dst": [vgpr(13)],
                "src": [vgpr(14), vgpr(15), Register(0x09090808)],
            },
        ],
    )
    for expected in (
        "v_tanh_f32 v1, v2",
        "v_xor_b32 v3, v4, v5",
        "v_xor_b32 v6, s7, v8",
        "v_perm_b32 v9, v10, v11, s12",
        "v_perm_b32 v13, v14, v15, 151586824",  # 0x09090808
    ):
        assert expected in assembly


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_wide_scalar_arithmetic(target):
    _skip_unbuilt(target)
    assembly = emit_asm(
        target,
        32,
        [
            {
                "kind": "instruction",
                "mnemonic": "s_lshr_b64",
                "dst": [sgpr(10, 2)],
                "src": [sgpr(10, 2), Register(7)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_or_b64",
                "dst": [sgpr(8, 2)],
                "src": [sgpr(8, 2), sgpr(12, 2)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_and_b64",
                "dst": [sgpr(10, 2)],
                "src": [sgpr(4, 2), sgpr(12, 2)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_mul_u64",
                "dst": [sgpr(2, 2)],
                "src": [sgpr(8, 2), sgpr(4, 2)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_add_nc_u64",
                "dst": [sgpr(4, 2)],
                "src": [sgpr(12, 2), sgpr(4, 2)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_mul_f32",
                "dst": [sgpr(36)],
                "src": [sgpr(0), Register(0x3FB8AA3B)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_cmp_lg_u32",
                "src": [sgpr(4), Register(1)],
            },
        ],
    )
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [
        "s_lshr_b64 s[10:11], s[10:11], 7",
        "s_or_b64 s[8:9], s[8:9], s[12:13]",
        "s_and_b64 s[10:11], s[4:5], s[12:13]",
        "s_mul_u64 s[2:3], s[8:9], s[4:5]",
        "s_add_nc_u64 s[4:5], s[12:13], s[4:5]",
        "s_mul_f32 s36, s0, 1069066811",
        "s_cmp_lg_u32 s4, 1",
    ]


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_m0_and_null_sources(target):
    # The expected lines were checked against llvm-mc -mcpu=gfx1250.
    _skip_unbuilt(target)
    m0, null = Register("m", 0, 1), Register("null")
    items = [
        ("s_and_b32", None, sgpr(0), [sgpr(1), m0]),
        ("s_and_b32", None, sgpr(0), [m0, Register(1)]),
        ("s_and_b32", None, sgpr(0), [null, sgpr(2)]),
        ("s_mov_b32", None, sgpr(0), [m0]),
        ("s_cmp_lt_i32", None, None, [m0, sgpr(2)]),
        ("v_add_nc_u32", None, vgpr(0), [m0, vgpr(2)]),
        ("v_add_nc_u32", "gfx1250::v_add_nc_u32::vop3", vgpr(0), [vgpr(2), null]),
        ("v_fma_f32", None, vgpr(0), [null, vgpr(2), m0]),
    ]
    records = []
    for mnemonic, form, destination, sources in items:
        record = {"kind": "instruction", "mnemonic": mnemonic, "src": sources}
        if destination is not None:
            record["dst"] = [destination]
        if form is not None:
            record["form"] = form
        records.append(record)
    assembly = emit_asm(target, 32, records)
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [
        "s_and_b32 s0, s1, m0",
        "s_and_b32 s0, m0, 1",
        "s_and_b32 s0, null, s2",
        "s_mov_b32 s0, m0",
        "s_cmp_lt_i32 m0, s2",
        "v_add_nc_u32 v0, m0, v2",
        "v_add_nc_u32_e64 v0, v2, null",
        "v_fma_f32 v0, null, v2, m0",
    ]


def test_emit_asm_rejects_wide_m0_source():
    _skip_unbuilt("gfx1250")
    with pytest.raises(Exception, match="m0 is not valid for this operand field"):
        _emit(
            [
                {
                    "kind": "instruction",
                    "mnemonic": "s_add_nc_u64",
                    "dst": [sgpr(0, 2)],
                    "src": [sgpr(2, 2), Register("m", 0, 1)],
                }
            ]
        )


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_m0_scalar_destination(target):
    # The expected lines were checked against llvm-mc -mcpu=gfx1250.
    _skip_unbuilt(target)
    m0 = Register("m", 0, 1)
    two_sources = (
        "s_mul_i32",
        "s_and_b32",
        "s_or_b32",
        "s_lshl_b32",
        "s_lshr_b32",
        "s_ashr_i32",
        "s_min_i32",
        "s_max_i32",
        "s_mul_f32",
    )
    if target == "gfx1250":
        # s_add_co_i32 and s_sub_co_i32 are defined for gfx1250 only.
        two_sources = ("s_add_co_i32", "s_sub_co_i32") + two_sources
    records = [
        {
            "kind": "instruction",
            "mnemonic": mnemonic,
            "dst": [m0],
            "src": [sgpr(1), sgpr(2)],
        }
        for mnemonic in two_sources
    ]
    records.append({"kind": "instruction", "mnemonic": "s_mov_b32", "dst": [m0], "src": [sgpr(1)]})
    assembly = emit_asm(target, 32, records)
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [f"{mnemonic} m0, s1, s2" for mnemonic in two_sources] + ["s_mov_b32 m0, s1"]


@pytest.mark.parametrize(
    "item",
    [
        {"mnemonic": "s_and_b64", "dst": [None], "src": [sgpr(2, 2), sgpr(4, 2)]},
        {"mnemonic": "s_load_b32", "dst": [None], "src": [sgpr(2, 2), Register(0)]},
    ],
    ids=["64_bit_destination", "load_destination"],
)
def test_emit_asm_rejects_m0_destination(item):
    _skip_unbuilt("gfx1250")
    record = {"kind": "instruction", **item, "dst": [Register("m", 0, 1)]}
    with pytest.raises(Exception, match=r"dst\[0\] m0 is not valid for this operand field"):
        _emit([record])


@pytest.mark.parametrize(
    "item",
    [
        {"mnemonic": "s_and_b32", "dst": [sgpr(0)], "src": [sgpr(1), None]},
        {"mnemonic": "v_add_nc_u32", "dst": [vgpr(0)], "src": [None, vgpr(2)]},
    ],
    ids=["scalar_source", "vector_source"],
)
def test_emit_asm_rejects_negated_m0_source(item):
    # The bridge refuses a negated m0 source; llvm-mc rejects it in scalar and integer sources.
    _skip_unbuilt("gfx1250")
    m0 = Register("m", 0, 1)
    m0.set_minus(True)
    record = {
        "kind": "instruction",
        **item,
        "src": [m0 if x is None else x for x in item["src"]],
    }
    with pytest.raises(Exception, match=r"src\[\d\] m0 does not take a negate or absolute flag"):
        _emit([record])


@pytest.mark.parametrize(
    "item",
    [
        {"mnemonic": "s_and_b32", "dst": [sgpr(0)], "src": [sgpr(1), None]},
        {"mnemonic": "v_add_nc_u32", "dst": [vgpr(0)], "src": [None, vgpr(2)]},
    ],
    ids=["scalar_source", "vector_source"],
)
def test_emit_asm_rejects_absolute_m0_source(item):
    # llvm-mc rejects an absolute m0 source in scalar and integer sources.
    _skip_unbuilt("gfx1250")
    m0 = Register("m", 0, 1)
    m0.set_abs(True)
    record = {
        "kind": "instruction",
        **item,
        "src": [m0 if x is None else x for x in item["src"]],
    }
    with pytest.raises(Exception, match=r"src\[\d\] m0 does not take a negate or absolute flag"):
        _emit([record])


@pytest.mark.parametrize("special", [Register("m", 0, 1), Register("null")], ids=["m0", "null"])
@pytest.mark.parametrize(
    "item",
    [
        {
            "mnemonic": "v_permlanex16_b32",
            "dst": [vgpr(0)],
            "src": [None, sgpr(2), sgpr(3)],
        },
        {
            "mnemonic": "v_permlane16_swap_b32",
            "form": "gfx1250::v_permlane16_swap_b32::vop3",
            "dst": [vgpr(0)],
            "src": [None],
        },
    ],
    ids=["v_permlanex16_b32", "v_permlane16_swap_b32"],
)
def test_emit_asm_rejects_special_vgpr_source(item, special):
    # llvm-mc rejects m0 and null as the first source of these forms.
    _skip_unbuilt("gfx1250")
    record = {"kind": "instruction", **item, "src": [special, *item["src"][1:]]}
    with pytest.raises(
        Exception,
        match=r"src\[0\] (m0 is not valid for this operand field|string literals are only allowed)",
    ):
        _emit([record])


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_vector_or_shift_min(target):
    _skip_unbuilt(target)
    assembly = emit_asm(
        target,
        32,
        [
            {
                "kind": "instruction",
                "mnemonic": "v_or_b32",
                "dst": [vgpr(6)],
                "src": [sgpr(10), vgpr(1)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_ashrrev_i32",
                "dst": [vgpr(3)],
                "src": [Register(31), vgpr(2)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_min_i32",
                "dst": [vgpr(1)],
                "src": [sgpr(2), vgpr(3)],
            },
        ],
    )
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [
        "v_or_b32 v6, s10, v1",
        "v_ashrrev_i32 v3, 31, v2",
        "v_min_i32 v1, s2, v3",
    ]


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_vector_32_bit_compares(target):
    _skip_unbuilt(target)
    assembly = emit_asm(
        target,
        32,
        [
            {
                "kind": "instruction",
                "mnemonic": "v_cmp_ne_u32",
                "dst": [Register("vcc_lo", 0, 1)],
                "src": [vgpr(6), vgpr(2)],
            },
            {
                "kind": "instruction",
                "form": "gfx1250::v_cmp_le_i32::vop3",
                "mnemonic": "v_cmp_le_i32",
                "dst": [sgpr(12)],
                "src": [vgpr(13), Register(0)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_cmp_le_i32",
                "dst": [Register("vcc_lo", 0, 1)],
                "src": [sgpr(13), vgpr(14)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_cmp_lt_f32",
                "dst": [Register("vcc_lo", 0, 1)],
                "src": [Register(0x410A9BFF), vgpr(8)],
            },
            {
                "kind": "instruction",
                "form": "gfx1250::v_cmp_lt_f32::vop3",
                "mnemonic": "v_cmp_lt_f32",
                "dst": [sgpr(0)],
                "src": [Register(0x410A9BFF), vgpr(9)],
            },
        ],
    )
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [
        "v_cmp_ne_u32 vcc_lo, v6, v2",
        "v_cmp_le_i32_e64 s12, v13, 0",
        "v_cmp_le_i32 vcc_lo, s13, v14",
        "v_cmp_lt_f32 vcc_lo, 1091214335, v8",
        "v_cmp_lt_f32_e64 s0, 1091214335, v9",
    ]


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_64_bit_integer_compares(target):
    _skip_unbuilt(target)
    vcc = Register("vcc_lo", 0, 1)
    records = []
    for mnemonic in (
        "v_cmp_eq_u64",
        "v_cmp_ne_u64",
        "v_cmp_lt_i64",
        "v_cmp_le_i64",
        "v_cmp_gt_i64",
        "v_cmp_ge_i64",
    ):
        records.append(
            {
                "kind": "instruction",
                "mnemonic": mnemonic,
                "dst": [vcc],
                "src": [vgpr(8, 2), vgpr(10, 2)],
            }
        )
        records.append(
            {
                "kind": "instruction",
                "form": f"gfx1250::{mnemonic}::vop3",
                "mnemonic": mnemonic,
                "dst": [sgpr(4)],
                "src": [vgpr(8, 2), vgpr(10, 2)],
            }
        )
    assembly = emit_asm(target, 32, records)
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [
        "v_cmp_eq_u64 vcc_lo, v[8:9], v[10:11]",
        "v_cmp_eq_u64_e64 s4, v[8:9], v[10:11]",
        "v_cmp_ne_u64 vcc_lo, v[8:9], v[10:11]",
        "v_cmp_ne_u64_e64 s4, v[8:9], v[10:11]",
        "v_cmp_lt_i64 vcc_lo, v[8:9], v[10:11]",
        "v_cmp_lt_i64_e64 s4, v[8:9], v[10:11]",
        "v_cmp_le_i64 vcc_lo, v[8:9], v[10:11]",
        "v_cmp_le_i64_e64 s4, v[8:9], v[10:11]",
        "v_cmp_gt_i64 vcc_lo, v[8:9], v[10:11]",
        "v_cmp_gt_i64_e64 s4, v[8:9], v[10:11]",
        "v_cmp_ge_i64 vcc_lo, v[8:9], v[10:11]",
        "v_cmp_ge_i64_e64 s4, v[8:9], v[10:11]",
    ]


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_fp8_wmma_and_convert(target):
    _skip_unbuilt(target)
    assembly = emit_asm(
        target,
        32,
        [
            {
                "kind": "instruction",
                "mnemonic": "v_wmma_f32_16x16x64_fp8_fp8",
                "dst": [vgpr(78, 8)],
                "src": [vgpr(240, 8), vgpr(214, 8), vgpr(78, 8)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_wmma_f32_16x16x64_fp8_fp8",
                "dst": [vgpr(102, 8)],
                "src": [vgpr(134, 8), vgpr(54, 8), Register(0)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_cvt_scalef32_pk8_fp8_f32",
                "dst": [vgpr(30, 2)],
                "src": [vgpr(4, 8), Register(1.0)],
            },
        ],
    )
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [
        "v_wmma_f32_16x16x64_fp8_fp8 v[78:85], v[240:247], v[214:221], v[78:85]",
        "v_wmma_f32_16x16x64_fp8_fp8 v[102:109], v[134:141], v[54:61], 0",
        "v_cvt_scalef32_pk8_fp8_f32 v[30:31], v[4:11], 1.0",
    ]


def _skip_unbuilt(target):
    try:
        _raw_emit_asm(target, 32, [])
    except ValueError as error:
        if "unsupported architecture" not in str(error):
            raise
        pytest.skip(f"{target} is not built (see STINKYTOFU_ARCHS_TO_BUILD)")


def _dq_atomic(vdata, vaddr, rsrc, soffset, modifiers=None):
    item = {
        "kind": "instruction",
        "form": "gfx1250::buffer_atomic_add_f32::noret",
        "mnemonic": "buffer_atomic_add_f32",
        "src": [vdata, vaddr, rsrc, soffset],
    }
    if modifiers is not None:
        item["modifiers"] = modifiers
    return item


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_supports_fmha_dropout_philox_round_ops(target):
    # One Philox round on gfx1250 is two v_mad_co_u64_u32 (the 32x32->64 multiply with a
    # constant multiplier and a discarded carry) and two v_xor3_b32.
    _skip_unbuilt(target)
    assembly = emit_asm(
        target,
        32,
        [
            {
                "kind": "instruction",
                "mnemonic": "v_mad_co_u64_u32",
                "dst": [vgpr(0, 2), Register("null")],
                "src": [Register(0xD2511F53 - (1 << 32)), vgpr(3), Register(0)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_mad_co_u64_u32",
                "dst": [vgpr(4, 2), Register("null")],
                "src": [sgpr(2), vgpr(3), vgpr(6, 2)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_mad_co_u64_u32",
                "dst": [vgpr(8, 2), Register("vcc_lo", 0, 1)],
                "src": [vgpr(10), vgpr(11), Register(0)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_xor3_b32",
                "dst": [vgpr(12)],
                "src": [sgpr(22), vgpr(13), vgpr(14)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_xor3_b32",
                "dst": [vgpr(15)],
                "src": [vgpr(15), vgpr(16), sgpr(26)],
            },
        ],
    )
    for expected in (
        "v_mad_co_u64_u32 v[0:1], null, -766435501, v3, 0",  # 0xd2511f53
        "v_mad_co_u64_u32 v[4:5], null, s2, v3, v[6:7]",
        "v_mad_co_u64_u32 v[8:9], vcc_lo, v10, v11, 0",
        "v_xor3_b32 v12, s22, v13, v14",
        "v_xor3_b32 v15, v15, v16, s26",
    ):
        assert expected in assembly


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_supports_fmha_bwd_dq_buffer_atomic_add(target):
    # The FMHA backward kernel accumulates partial FP32 dQ tiles with a non-returning
    # buffer_atomic_add_f32 (BF16_FMHA_BWD_D128_1TG_4W_32mx1_32nx4_A32.sp3).
    _skip_unbuilt(target)
    assembly = emit_asm(
        target,
        32,
        [
            _dq_atomic(
                vgpr(12),
                vgpr(32),
                sgpr(60, 4),
                Register(0),
                {"mubuf": {"offen": True, "offset": 5632, "scope": "SCOPE_DEV"}},
            ),
            _dq_atomic(
                vgpr(13),
                vgpr(33),
                sgpr(60, 4),
                sgpr(4),
                {"mubuf": {"offen": True, "offset": 8388607}},
            ),
            _dq_atomic(
                vgpr(14), vgpr(34), sgpr(60, 4), Register("m", 0, 1), {"mubuf": {"offen": True}}
            ),
        ],
    )
    for expected in (
        "buffer_atomic_add_f32 v12, v32, s[60:63], null offen offset:5632 scope:SCOPE_DEV\n",
        "buffer_atomic_add_f32 v13, v33, s[60:63], s4 offen offset:8388607\n",
        "buffer_atomic_add_f32 v14, v34, s[60:63], m0 offen offset:0\n",
    ):
        assert expected in assembly
    assert "TH_ATOMIC_RETURN" not in assembly


_DQ_MUBUF = {"mubuf": {"offen": True, "offset": 512, "scope": "SCOPE_DEV"}}


def _mubuf(mnemonic, vdata, offset=0, soffset=None, scope=None, modifiers=...):
    # Loads write vdata; stores read it. vaddr=v1, rsrc=s[8:11] throughout.
    if modifiers is ...:
        modifiers = {"mubuf": {"offen": True, "offset": offset}}
        if scope is not None:
            modifiers["mubuf"]["scope"] = scope
    operands = [vgpr(1), sgpr(8, 4), Register(0) if soffset is None else soffset]
    item = {"kind": "instruction", "mnemonic": mnemonic}
    if mnemonic.startswith("buffer_load_"):
        item.update(dst=[vdata], src=operands)
    else:
        item.update(src=[vdata, *operands])
    if modifiers is not None:
        item["modifiers"] = modifiers
    return item


_FMHA_BWD_MUBUF_AND_VALU = [
    (
        _mubuf("buffer_load_b32", vgpr(2)),
        "buffer_load_b32 v2, v1, s[8:11], null offen offset:0",
    ),
    (
        _mubuf("buffer_load_b128", vgpr(4, 4), offset=64),
        "buffer_load_b128 v[4:7], v1, s[8:11], null offen offset:64",
    ),
    (
        _mubuf("buffer_store_b32", vgpr(2)),
        "buffer_store_b32 v2, v1, s[8:11], null offen offset:0",
    ),
    (
        _mubuf(
            "buffer_store_b64",
            vgpr(2, 2),
            offset=16,
            soffset=sgpr(4),
            scope="SCOPE_DEV",
        ),
        "buffer_store_b64 v[2:3], v1, s[8:11], s4 offen offset:16 scope:SCOPE_DEV",
    ),
    (
        _mubuf("buffer_store_b128", vgpr(4, 4), offset=8388607),
        "buffer_store_b128 v[4:7], v1, s[8:11], null offen offset:8388607",
    ),
    (
        {
            "kind": "instruction",
            "mnemonic": "v_cvt_f32_bf16",
            "dst": [vgpr(10)],
            "src": [vgpr(11)],
        },
        "v_cvt_f32_bf16 v10, v11",
    ),
    (
        {
            "kind": "instruction",
            "mnemonic": "v_cvt_f32_i32",
            "dst": [vgpr(12)],
            "src": [sgpr(3)],
        },
        "v_cvt_f32_i32 v12, s3",
    ),
    (
        {
            "kind": "instruction",
            "mnemonic": "v_max_i32",
            "dst": [vgpr(13)],
            "src": [Register(-1), vgpr(14)],
        },
        "v_max_i32 v13, -1, v14",
    ),
    (
        {
            "kind": "instruction",
            "mnemonic": "v_max_i32",
            "dst": [vgpr(15)],
            "src": [sgpr(5), vgpr(16)],
        },
        "v_max_i32 v15, s5, v16",
    ),
]


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_supports_fmha_bwd_mubuf_load_store_and_valu_forms(target):
    # FMHA backward bias / deterministic-dQ paths: per-tile fp32 dQ partials stored with
    # buffer_store_*, D/LSE/O/dO read with buffer_load_*, BF16->F32 and alibi |i - j|.
    # The expected lines were checked against llvm-mc -mcpu=gfx1250.
    _skip_unbuilt(target)
    assembly = emit_asm(target, 32, [item for item, _ in _FMHA_BWD_MUBUF_AND_VALU])
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [expected for _, expected in _FMHA_BWD_MUBUF_AND_VALU]
    # Loads and stores are not atomics: no return/temporal-hint token is printed.
    assert "th:" not in assembly


def test_emit_asm_fmha_bwd_mubuf_and_valu_forms_assemble():
    import stinkytofu

    arch = [12, 5, 0]
    if not (stinkytofu.hasComgrSupport() and stinkytofu.tryAssemble("v_mov_b32 v0, v1", arch)):
        pytest.skip("no comgr assembler with gfx1250 support")
    for _, expected in _FMHA_BWD_MUBUF_AND_VALU:
        assert stinkytofu.tryAssemble(expected, arch), expected


def _instruction(mnemonic, dst=(), src=(), modifiers=None, form=None):
    item = {
        "kind": "instruction",
        "mnemonic": mnemonic,
        "dst": list(dst),
        "src": list(src),
    }
    if form is not None:
        item["form"] = form
    if modifiers is not None:
        item["modifiers"] = modifiers
    return item


# Forms of the gfx1250 deterministic-dQ kernel (dq_split_hd64_tpl), with that kernel's operands.
# Each expected line assembles with llvm-mc -mcpu=gfx1250 to the same words as the kernel's
# own spelling (hex immediates, _e32 suffix).
_DQ_SPLIT_FORMS = [
    (
        _instruction(
            "global_load_b128",
            [vgpr(96, 4)],
            [vgpr(100), sgpr(50, 2)],
            {"global": {"offset": 32}},
        ),
        "global_load_b128 v[96:99], v100, s[50:51] offset:32",
    ),
    (
        _instruction("global_load_b32", [vgpr(8)], [vgpr(104), sgpr(66, 2)]),
        "global_load_b32 v8, v104, s[66:67]",
    ),
    (
        _instruction(
            "global_store_b128",
            [],
            [vgpr(99), vgpr(60, 4), sgpr(64, 2)],
            {"global": {"offset": 8388607}},
        ),
        "global_store_b128 v99, v[60:63], s[64:65] offset:8388607",
    ),
    (
        _instruction(
            "s_load_b96",
            [sgpr(20, 3)],
            [sgpr(0, 2), Register(0x44)],
            {"smem": {"nv": True}},
        ),
        "s_load_b96 s[20:22], s[0:1], 68 nv",
    ),
    (
        _instruction(
            "s_load_b128",
            [sgpr(16, 4)],
            [sgpr(0, 2), Register(0x20)],
            {"smem": {"nv": True}},
        ),
        "s_load_b128 s[16:19], s[0:1], 32 nv",
    ),
    (
        _instruction(
            "s_load_b256",
            [sgpr(4, 8)],
            [sgpr(0, 2), Register(0)],
            {"smem": {"nv": True}},
        ),
        "s_load_b256 s[4:11], s[0:1], 0 nv",
    ),
    (_instruction("s_not_b32", [sgpr(3)], [sgpr(3)]), "s_not_b32 s3, s3"),
    (
        _instruction("s_pack_ll_b32_b16", [sgpr(26)], [sgpr(58), Register(0)]),
        "s_pack_ll_b32_b16 s26, s58, 0",
    ),
    (_instruction("s_abs_i32", [sgpr(7)], [sgpr(12)]), "s_abs_i32 s7, s12"),
    (
        _instruction("s_add_nc_u64", [sgpr(66, 2)], [sgpr(16, 2), sgpr(26, 2)]),
        "s_add_nc_u64 s[66:67], s[16:17], s[26:27]",
    ),
    (_instruction("s_clause", [], [Register(1)]), "s_clause 1"),
    (_instruction("s_cvt_f32_u32", [sgpr(4)], [sgpr(24)]), "s_cvt_f32_u32 s4, s24"),
    (_instruction("s_cvt_u32_f32", [sgpr(4)], [sgpr(4)]), "s_cvt_u32_f32 s4, s4"),
    (
        _instruction("s_lshl4_add_u32", [sgpr(9)], [sgpr(98), sgpr(2)]),
        "s_lshl4_add_u32 s9, s98, s2",
    ),
    (
        _instruction("s_mul_f32", [sgpr(54)], [sgpr(20), Register(0x3FB8AA3B)]),
        "s_mul_f32 s54, s20, 1069066811",
    ),
    (
        _instruction("s_mul_u64", [sgpr(4, 2)], [sgpr(62, 2), sgpr(2, 2)]),
        "s_mul_u64 s[4:5], s[62:63], s[2:3]",
    ),
    (
        _instruction("v_mad_u32", [vgpr(9)], [Register(0x2800), sgpr(12), vgpr(2)]),
        "v_mad_u32 v9, 10240, s12, v2",
    ),
    (
        _instruction("v_mbcnt_lo_u32_b32", [vgpr(124)], [Register(-1), Register(0)]),
        "v_mbcnt_lo_u32_b32 v124, -1, 0",
    ),
    (
        _instruction("v_bfe_u32", [vgpr(4)], [vgpr(0), Register(3), Register(1)]),
        "v_bfe_u32 v4, v0, 3, 1",
    ),
    (
        _instruction("v_lshl_or_b32", [vgpr(27)], [vgpr(228), Register(16), vgpr(27)]),
        "v_lshl_or_b32 v27, v228, 16, v27",
    ),
    (
        _instruction("v_mad_u32_u24", [vgpr(116)], [Register(0x90), vgpr(2), vgpr(3)]),
        "v_mad_u32_u24 v116, 144, v2, v3",
    ),
    (_instruction("v_or_b32", [vgpr(99)], [vgpr(7), vgpr(4)]), "v_or_b32 v99, v7, v4"),
    (
        _instruction("v_or_b32", [vgpr(99)], [vgpr(7), sgpr(5)], form="gfx1250::v_or_b32::vop3"),
        "v_or_b32_e64 v99, v7, s5",
    ),
    (_instruction("v_s_rcp_f32", [sgpr(4)], [sgpr(4)]), "v_s_rcp_f32 s4, s4"),
    (
        _instruction(
            "v_exp_f32",
            [vgpr(0)],
            [vgpr(1)],
            {"vop3": {"clamp": True}},
            form="gfx1250::v_exp_f32::vop3",
        ),
        "v_exp_f32_e64 v0, v1 clamp",
    ),
    (
        _instruction(
            "v_exp_f32",
            [vgpr(0)],
            [vgpr(1)],
            {"vop3": {"clamp": False}},
            form="gfx1250::v_exp_f32::vop3",
        ),
        "v_exp_f32_e64 v0, v1",
    ),
    (
        _instruction(
            "tensor_load_to_lds",
            [],
            [sgpr(40, 4), sgpr(24, 8), sgpr(32, 4), sgpr(36, 4)],
            form="gfx1250::tensor_load_to_lds::four_groups",
        ),
        "tensor_load_to_lds s[40:43], s[24:31], s[32:35], s[36:39]",
    ),
    (
        _instruction("s_mul_i32", [sgpr(5)], [Register("ttmp9"), sgpr(5)]),
        "s_mul_i32 s5, ttmp9, s5",
    ),
    (
        _instruction("s_cselect_b32", [sgpr(23)], [Register("ttmp9"), sgpr(2)]),
        "s_cselect_b32 s23, ttmp9, s2",
    ),
    (
        _instruction("s_lshr_b32", [sgpr(4)], [Register("ttmp7"), Register(16)]),
        "s_lshr_b32 s4, ttmp7, 16",
    ),
    (
        _instruction(
            "v_cndmask_b32",
            [vgpr(212)],
            [Register(0), Register(0xFFFF), sgpr(19)],
            form="gfx1250::v_cndmask_b32::vop3",
        ),
        "v_cndmask_b32_e64 v212, 0, 65535, s19",
    ),
]


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_supports_dq_split_forms(target):
    _skip_unbuilt(target)
    assembly = emit_asm(target, 32, [item for item, _ in _DQ_SPLIT_FORMS])
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [expected for _, expected in _DQ_SPLIT_FORMS]


def test_emit_asm_accepts_gfx12_smem_offsets_and_aligned_tuples():
    lines = _emit(
        [
            _instruction(
                "s_load_b96",
                [sgpr(20, 3)],
                [sgpr(0, 2), Register(0)],
                {"smem": {"nv": True, "offset": (1 << 23) - 1}},
            ),
            _instruction(
                "s_load_b128",
                [sgpr(16, 4)],
                [sgpr(0, 2), Register(0)],
                {"smem": {"offset": -(1 << 23)}},
            ),
        ]
    )
    assert "s_load_b96 s[20:22], s[0:1], 0" in lines
    assert "s_load_b128 s[16:19], s[0:1], 0" in lines


def test_emit_asm_dq_split_forms_assemble():
    import stinkytofu

    arch = [12, 5, 0]
    if not (stinkytofu.hasComgrSupport() and stinkytofu.tryAssemble("v_mov_b32 v0, v1", arch)):
        pytest.skip("no comgr assembler with gfx1250 support")
    for _, expected in _DQ_SPLIT_FORMS:
        assert stinkytofu.tryAssemble(expected, arch), expected


# Forms of the gfx1250 dK/dV attention kernel (dkv_hd64_stages) that the dQ kernel does not use, with
# that kernel's operands. Each expected line assembles with llvm-mc -mcpu=gfx1250 to the same words as
# the kernel's own spelling (hex immediates, _e32 suffix).
_DKV_FORMS = [
    (
        _instruction("s_bfe_i64", [sgpr(8, 2)], [sgpr(8, 2), Register(0x200000)]),
        "s_bfe_i64 s[8:9], s[8:9], 2097152",
    ),
    (
        _instruction("s_ashr_i64", [sgpr(48, 2)], [sgpr(22, 2), Register(31)]),
        "s_ashr_i64 s[48:49], s[22:23], 31",
    ),
    (
        _instruction("s_and_b64", [sgpr(46, 2)], [sgpr(44, 2), Register(15)]),
        "s_and_b64 s[46:47], s[44:45], 15",
    ),
    (
        _instruction("s_and_b64", [sgpr(8, 2)], [sgpr(24, 2), sgpr(8, 2)]),
        "s_and_b64 s[8:9], s[24:25], s[8:9]",
    ),
    (_instruction("s_cmp_lg_u64", [], [sgpr(46, 2), Register(0)]), "s_cmp_lg_u64 s[46:47], 0"),
    (_instruction("s_cmp_lg_u32", [], [Register(0), Register(-1)]), "s_cmp_lg_u32 0, -1"),
    (_instruction("s_cmp_lg_u32", [], [sgpr(72), sgpr(2)]), "s_cmp_lg_u32 s72, s2"),
    (_instruction("s_cmp_gt_u32", [], [sgpr(53), Register(2)]), "s_cmp_gt_u32 s53, 2"),
    (
        _instruction("s_lshr_b64", [sgpr(18, 2)], [sgpr(6, 2), Register(16)]),
        "s_lshr_b64 s[18:19], s[6:7], 16",
    ),
    (_instruction("s_mulk_i32", [sgpr(25)], [Register(0x2400)]), "s_mulk_i32 s25, 9216"),
    (_instruction("s_max_u32", [sgpr(3)], [sgpr(3), sgpr(75)]), "s_max_u32 s3, s3, s75"),
    (
        _instruction("s_mul_u64", [sgpr(8, 2)], [sgpr(2, 2), Register(6)]),
        "s_mul_u64 s[8:9], s[2:3], 6",
    ),
    (
        _instruction("s_add_nc_u64", [sgpr(62, 2)], [sgpr(0, 2), Register(0x230)]),
        "s_add_nc_u64 s[62:63], s[0:1], 560",
    ),
    (
        _instruction("s_lshl2_add_u32", [sgpr(3)], [sgpr(3), Register(0)]),
        "s_lshl2_add_u32 s3, s3, 0",
    ),
    (
        _instruction("v_lshl_add_u64", [vgpr(36, 2)], [vgpr(36, 2), Register(1), vgpr(42, 2)]),
        "v_lshl_add_u64 v[36:37], v[36:37], 1, v[42:43]",
    ),
    (
        _instruction("v_lshl_add_u64", [vgpr(66, 2)], [vgpr(66, 2), Register(2), sgpr(38, 2)]),
        "v_lshl_add_u64 v[66:67], v[66:67], 2, s[38:39]",
    ),
    (
        _instruction("v_mul_u64", [vgpr(36, 2)], [sgpr(2, 2), vgpr(2, 2)]),
        "v_mul_u64 v[36:37], s[2:3], v[2:3]",
    ),
    (
        _instruction("v_add3_u32", [vgpr(4)], [sgpr(55), vgpr(67), Register(0x9000)]),
        "v_add3_u32 v4, s55, v67, 36864",
    ),
    (
        _instruction("v_add3_u32", [vgpr(198)], [sgpr(55), sgpr(26), vgpr(5)]),
        "v_add3_u32 v198, s55, s26, v5",
    ),
    (
        _instruction("v_add_lshl_u32", [vgpr(26)], [vgpr(2), sgpr(8), Register(1)]),
        "v_add_lshl_u32 v26, v2, s8, 1",
    ),
    (
        _instruction("v_ashrrev_i32", [vgpr(67)], [Register(31), vgpr(66)]),
        "v_ashrrev_i32 v67, 31, v66",
    ),
    (
        _instruction("v_lshlrev_b64", [vgpr(8, 2)], [Register(2), vgpr(8, 2)]),
        "v_lshlrev_b64 v[8:9], 2, v[8:9]",
    ),
    (
        _instruction("v_and_or_b32", [vgpr(67)], [vgpr(0), Register(7), vgpr(2)]),
        "v_and_or_b32 v67, v0, 7, v2",
    ),
    (
        _instruction(
            "v_cmp_gt_u32", [sgpr(2)], [Register(16), vgpr(66)], form="gfx1250::v_cmp_gt_u32::vop3"
        ),
        "v_cmp_gt_u32_e64 s2, 16, v66",
    ),
    (
        _instruction(
            "global_store_b16",
            [],
            [vgpr(36, 2), vgpr(5), Register("off")],
            {"global": {"offset": 32}},
        ),
        "global_store_b16 v[36:37], v5, off offset:32",
    ),
    (
        _instruction("global_store_d16_hi_b16", [], [vgpr(44, 2), vgpr(0), Register("off")]),
        "global_store_d16_hi_b16 v[44:45], v0, off",
    ),
    (
        _instruction(
            "global_store_b32",
            [],
            [vgpr(16, 2), vgpr(146), Register("off")],
            {"global": {"offset": 64}},
        ),
        "global_store_b32 v[16:17], v146, off offset:64",
    ),
    (
        # The SGPR-base form: a 32-bit vaddr offset from the SGPR pair.
        _instruction("global_store_b16", [], [vgpr(3), vgpr(1), sgpr(2, 2)]),
        "global_store_b16 v3, v1, s[2:3]",
    ),
    (
        _instruction(
            "global_store_b32", [], [vgpr(3), vgpr(1), sgpr(2, 2)], {"global": {"offset": 16}}
        ),
        "global_store_b32 v3, v1, s[2:3] offset:16",
    ),
    (
        _instruction("global_store_d16_hi_b16", [], [vgpr(3), vgpr(1), sgpr(2, 2)]),
        "global_store_d16_hi_b16 v3, v1, s[2:3]",
    ),
    (
        _instruction(
            "s_load_b512",
            [sgpr(4, 16)],
            [sgpr(0, 2), Register(0x28)],
            {"smem": {"nv": True}},
        ),
        "s_load_b512 s[4:19], s[0:1], 40 nv",
    ),
    (_instruction("s_and_saveexec_b32", [sgpr(5)], [sgpr(2)]), "s_and_saveexec_b32 s5, s2"),
    (
        _instruction(
            "s_andn2_b32",
            [Register("vcc_lo", 0, 1)],
            [Register("exec_lo", 0, 1), sgpr(5)],
        ),
        "s_andn2_b32 vcc_lo, exec_lo, s5",
    ),
    (
        _instruction(
            "s_or_b32",
            [Register("exec_lo", 0, 1)],
            [Register("exec_lo", 0, 1), sgpr(5)],
        ),
        "s_or_b32 exec_lo, exec_lo, s5",
    ),
    (
        _instruction("s_and_b32", [sgpr(0)], [sgpr(0), Register("exec_lo", 0, 1)]),
        "s_and_b32 s0, s0, exec_lo",
    ),
    (
        # An explicit EXEC source is printed; the instruction also reads EXEC implicitly.
        _instruction("s_and_saveexec_b32", [sgpr(0)], [Register("exec_lo", 0, 1)]),
        "s_and_saveexec_b32 s0, exec_lo",
    ),
]


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_supports_dkv_forms(target):
    _skip_unbuilt(target)
    assembly = emit_asm(target, 32, [item for item, _ in _DKV_FORMS])
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [expected for _, expected in _DKV_FORMS]


def test_emit_asm_dkv_forms_assemble():
    import stinkytofu

    arch = [12, 5, 0]
    if not (stinkytofu.hasComgrSupport() and stinkytofu.tryAssemble("v_mov_b32 v0, v1", arch)):
        pytest.skip("no comgr assembler with gfx1250 support")
    for _, expected in _DKV_FORMS:
        assert stinkytofu.tryAssemble(expected, arch), expected


@pytest.mark.parametrize("shift", [5, -1])
def test_emit_asm_rejects_a_v_lshl_add_u64_shift_beyond_four(shift):
    _skip_unbuilt("gfx1250")
    item = _instruction("v_lshl_add_u64", [vgpr(0, 2)], [vgpr(0, 2), Register(shift), vgpr(2, 2)])
    with pytest.raises(ValueError, match=r"shift count must be in \[0, 4\]"):
        _emit([item])


@pytest.mark.parametrize(
    "item, message",
    [
        (
            _instruction("global_store_b32", [], [vgpr(16), vgpr(146), Register("off")]),
            "register width 1, expected 2",
        ),
        (
            # With an SGPR-pair saddr the vaddr is a 32-bit offset.
            _instruction("global_store_b32", [], [vgpr(16, 2), vgpr(146), sgpr(0, 2)]),
            "src\\[0\\] has register width 2, expected 1",
        ),
        (
            _instruction("global_store_b128", [], [vgpr(16), vgpr(4, 4), Register("off")]),
            "string literals are only allowed",
        ),
        (
            _instruction(
                "global_store_b16",
                [],
                [vgpr(36, 2), vgpr(5), Register("off")],
                {"global": {"offset": 32, "scope": "SCOPE_DEV"}},
            ),
            "unknown field 'scope'",
        ),
        (
            _instruction(
                "s_load_b512", [sgpr(4, 16)], [sgpr(0, 2), Register(0)], {"smem": {"glc": True}}
            ),
            "unknown field 'glc'",
        ),
        (
            _instruction("s_load_b512", [sgpr(6, 16)], [sgpr(0, 2), Register(0)]),
            "SGPR range must start at a multiple of 4, got s6",
        ),
    ],
    ids=(
        "narrow_address",
        "sgpr_base",
        "off_on_saddr_store",
        "store_scope",
        "s_load_b512_glc",
        "s_load_b512_alignment",
    ),
)
def test_emit_asm_rejects_unsupported_dkv_store_shapes(item, message):
    _skip_unbuilt("gfx1250")
    with pytest.raises(ValueError, match=message):
        emit_asm("gfx1250", 32, [item])


_NULL = Register("null")
_VCC = Register("vcc_lo", 0, 1)

# Forms of the gfx1250 forward attention kernel (attn_fwd) that the other two kernels do not use,
# with that kernel's operands. Each expected line assembles with llvm-mc -mcpu=gfx1250 to the same
# words as the kernel's own spelling (hex immediates, 1.0 for 1065353216, _e32 suffix): the
# assembler encodes a 32-bit pattern of a float inline constant as that constant.
_FWD_FORMS = [
    (
        _instruction("v_med3_i32", [vgpr(234)], [sgpr(4), Register(0), Register(2)]),
        "v_med3_i32 v234, s4, 0, 2",
    ),
    (_instruction("v_bfrev_b32", [vgpr(3)], [Register(16)]), "v_bfrev_b32 v3, 16"),
    (_instruction("s_brev_b32", [sgpr(7)], [Register(16)]), "s_brev_b32 s7, 16"),
    (
        _instruction(
            "v_div_scale_f32", [vgpr(13), _NULL], [sgpr(100), sgpr(100), Register(0x4138AA3B)]
        ),
        "v_div_scale_f32 v13, null, s100, s100, 1094232635",
    ),
    (
        _instruction(
            "v_div_scale_f32",
            [vgpr(4), _VCC],
            [Register(0x3F800000), vgpr(5), Register(0x3F800000)],
        ),
        "v_div_scale_f32 v4, vcc_lo, 1065353216, v5, 1065353216",
    ),
    (
        _instruction("v_div_fmas_f32", [vgpr(1)], [vgpr(7), vgpr(14), vgpr(1)]),
        "v_div_fmas_f32 v1, v7, v14, v1",
    ),
    (
        # An explicit VCC source is printed; the instruction also reads VCC implicitly.
        _instruction("v_div_fmas_f32", [vgpr(5)], [vgpr(2), vgpr(3), _VCC]),
        "v_div_fmas_f32 v5, v2, v3, vcc_lo",
    ),
    (
        _instruction("v_div_fixup_f32", [vgpr(235)], [vgpr(1), sgpr(100), Register(0x4138AA3B)]),
        "v_div_fixup_f32 v235, v1, s100, 1094232635",
    ),
    (_instruction("s_setprio", [], [Register(2)]), "s_setprio 2"),
    (_instruction("v_cmp_gt_f32", [_VCC], [vgpr(42), vgpr(235)]), "v_cmp_gt_f32 vcc_lo, v42, v235"),
    (
        _instruction(
            "v_cmp_gt_f32",
            [sgpr(0)],
            [Register(0x800000), vgpr(5)],
            form="gfx1250::v_cmp_gt_f32::vop3",
        ),
        "v_cmp_gt_f32_e64 s0, 8388608, v5",
    ),
    (
        _instruction(
            "v_cmp_lt_f32", [sgpr(0)], [vgpr(235), vgpr(42)], form="gfx1250::v_cmp_lt_f32::vop3"
        ),
        "v_cmp_lt_f32_e64 s0, v235, v42",
    ),
    (
        _instruction(
            "v_cmp_ne_u32", [sgpr(0)], [vgpr(8), vgpr(10)], form="gfx1250::v_cmp_ne_u32::vop3"
        ),
        "v_cmp_ne_u32_e64 s0, v8, v10",
    ),
    (_instruction("v_subrev_f32", [vgpr(42)], [vgpr(50), vgpr(40)]), "v_subrev_f32 v42, v50, v40"),
    (
        _instruction(
            "v_subrev_co_ci_u32",
            [vgpr(8), _NULL],
            [Register(0), vgpr(8), _VCC],
            form="gfx1250::v_subrev_co_ci_u32::vop3",
        ),
        "v_subrev_co_ci_u32_e64 v8, null, 0, v8, vcc_lo",
    ),
    (
        _instruction(
            "v_subrev_co_ci_u32",
            [vgpr(0), _NULL],
            [Register(0), vgpr(0), sgpr(0)],
            form="gfx1250::v_subrev_co_ci_u32::vop3",
        ),
        "v_subrev_co_ci_u32_e64 v0, null, 0, v0, s0",
    ),
    (
        _instruction("v_xad_u32", [vgpr(48)], [vgpr(8), Register(-1), sgpr(81)]),
        "v_xad_u32 v48, v8, -1, s81",
    ),
    (_instruction("v_ldexp_f32", [vgpr(5)], [vgpr(5), vgpr(6)]), "v_ldexp_f32 v5, v5, v6"),
    (
        _instruction("v_mad_nc_i64_i32", [vgpr(6, 2)], [sgpr(82), sgpr(87), vgpr(6, 2)]),
        "v_mad_nc_i64_i32 v[6:7], s82, s87, v[6:7]",
    ),
    (
        _instruction("v_mad_nc_u64_u32", [vgpr(0, 2)], [sgpr(80), vgpr(6), vgpr(0, 2)]),
        "v_mad_nc_u64_u32 v[0:1], s80, v6, v[0:1]",
    ),
    (
        _instruction("v_cmpx_gt_i32", [Register("exec_lo", 0, 1)], [sgpr(80), vgpr(0)]),
        "v_cmpx_gt_i32 s80, v0",
    ),
    (_instruction("s_movk_i32", [sgpr(9)], [Register(0x100)]), "s_movk_i32 s9, 256"),
    (
        _instruction("s_mul_i32", [Register("vcc_hi", 0, 1)], [sgpr(68), Register(6)]),
        "s_mul_i32 vcc_hi, s68, 6",
    ),
    (
        _instruction(
            "tensor_store_from_lds",
            [],
            [sgpr(92, 4), sgpr(4, 8), sgpr(12, 4), sgpr(0, 4)],
            form="gfx1250::tensor_store_from_lds::four_groups",
        ),
        "tensor_store_from_lds s[92:95], s[4:11], s[12:15], s[0:3]",
    ),
]


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_supports_fwd_forms(target):
    _skip_unbuilt(target)
    # Only gfx1250 defines tensor_store_from_lds.
    forms = (
        _FWD_FORMS
        if target == "gfx1250"
        else [form for form in _FWD_FORMS if "tensor" not in form[1]]
    )
    assembly = emit_asm(target, 32, [item for item, _ in forms])
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [expected for _, expected in forms]


@pytest.mark.parametrize(
    "item, message",
    [
        (
            # The VOP2 form carries out to VCC; only the VOP3 form discards the carry with null.
            _instruction("v_subrev_co_ci_u32", [vgpr(8), _NULL], [Register(0), vgpr(8), _VCC]),
            "destination must be a physical register",
        ),
        (
            _instruction("v_cmpx_gt_i32", [Register("exec_hi", 0, 1)], [sgpr(80), vgpr(0)]),
            "field requires EXEC_LO in wave32",
        ),
        (
            _instruction("v_cmpx_gt_i32", [sgpr(0)], [sgpr(80), vgpr(0)]),
            "field requires EXEC",
        ),
    ],
    ids=("vop2_null_carry", "cmpx_exec_hi", "cmpx_sgpr_destination"),
)
def test_emit_asm_rejects_unsupported_fwd_shapes(item, message):
    _skip_unbuilt("gfx1250")
    with pytest.raises(ValueError, match=message):
        _emit([item])


def test_emit_asm_fwd_forms_assemble():
    import stinkytofu

    arch = [12, 5, 0]
    if not (
        stinkytofu.hasComgrSupport()
        and stinkytofu.tryAssemble("v_mov_b32 v0, v1", arch)
    ):
        pytest.skip("no comgr assembler with gfx1250 support")
    for _, expected in _FWD_FORMS:
        assert stinkytofu.tryAssemble(expected, arch), expected


def _component(mnemonic, dst, src, bitop3=None):
    component = {"mnemonic": mnemonic, "dst": list(dst), "src": list(src)}
    if bitop3 is not None:
        component["modifiers"] = {"bitop3": bitop3}
    return component


def _dual(x, y, comment=None):
    item = {"kind": "dual", "x": x, "y": y}
    if comment is not None:
        item["comment"] = comment
    return item


_VCC_LO = Register("vcc_lo", 0, 1)

# VOPD/VOPD3 pairs of the gfx1250 attention kernels (attn_fwd and dkv_hd64_stages), with their
# operands, and one v_dual_sub_nc_u32 pair they do not use. The assembler picks VOPD or VOPD3
# from the line; each of the kernels' lines assembles to the words of its code object.
_DUAL_FORMS = [
    (
        _dual(
            _component("v_dual_fma_f32", [vgpr(40)], [sgpr(100), vgpr(72), vgpr(42)]),
            _component("v_dual_fma_f32", [vgpr(41)], [sgpr(100), vgpr(73), vgpr(42)]),
        ),
        "v_dual_fma_f32 v40, s100, v72, v42 :: v_dual_fma_f32 v41, s100, v73, v42",
    ),
    (
        _dual(
            _component("v_dual_fma_f32", [vgpr(136)], [sgpr(100), vgpr(22), vgpr(42)]),
            _component("v_dual_fmac_f32", [vgpr(42)], [sgpr(100), vgpr(23)]),
        ),
        "v_dual_fma_f32 v136, s100, v22, v42 :: v_dual_fmac_f32 v42, s100, v23",
    ),
    (
        _dual(
            _component("v_dual_mov_b32", [vgpr(6)], [Register(2)]),
            _component("v_dual_mov_b32", [vgpr(5)], [sgpr(4)]),
        ),
        "v_dual_mov_b32 v6, 2 :: v_dual_mov_b32 v5, s4",
    ),
    (
        _dual(
            _component("v_dual_cndmask_b32", [vgpr(7)], [vgpr(7), vgpr(10), _VCC_LO]),
            _component("v_dual_add_nc_u32", [vgpr(8)], [Register(0x48000), vgpr(9)]),
        ),
        "v_dual_cndmask_b32 v7, v7, v10 :: v_dual_add_nc_u32 v8, 294912, v9",
    ),
    (
        _dual(
            _component("v_dual_cndmask_b32", [vgpr(42)], [Register(0), vgpr(226), _VCC_LO]),
            _component("v_dual_cndmask_b32", [vgpr(43)], [Register(0), vgpr(227), sgpr(1)]),
        ),
        "v_dual_cndmask_b32 v42, 0, v226, vcc_lo :: v_dual_cndmask_b32 v43, 0, v227, s1",
    ),
    (
        _dual(
            _component("v_dual_fmac_f32", [vgpr(1)], [vgpr(2), vgpr(14)]),
            _component("v_dual_bitop2_b32", [vgpr(4)], [Register(7), vgpr(0)], bitop3=0x40),
        ),
        "v_dual_fmac_f32 v1, v2, v14 :: v_dual_bitop2_b32 v4, 7, v0 bitop3:0x40",
    ),
    (
        _dual(
            _component("v_dual_mov_b32", [vgpr(33)], [vgpr(35)]),
            _component("v_dual_bitop2_b32", [vgpr(48)], [Register(20), vgpr(2)], bitop3=0x54),
        ),
        "v_dual_mov_b32 v33, v35 :: v_dual_bitop2_b32 v48, 20, v2 bitop3:0x54",
    ),
    (
        _dual(
            _component("v_dual_mul_f32", [vgpr(234)], [sgpr(56), vgpr(40)]),
            _component("v_dual_mul_f32", [vgpr(235)], [sgpr(56), vgpr(41)]),
        ),
        "v_dual_mul_f32 v234, s56, v40 :: v_dual_mul_f32 v235, s56, v41",
    ),
    (
        _dual(
            _component("v_dual_max_num_f32", [vgpr(54)], [vgpr(15), vgpr(15)]),
            _component("v_dual_max_num_f32", [vgpr(55)], [vgpr(14), vgpr(14)]),
        ),
        "v_dual_max_num_f32 v54, v15, v15 :: v_dual_max_num_f32 v55, v14, v14",
    ),
    (
        _dual(
            _component("v_dual_lshrrev_b32", [vgpr(2)], [Register(1), vgpr(0)]),
            _component("v_dual_bitop2_b32", [vgpr(1)], [Register(15), vgpr(0)], bitop3=0x40),
        ),
        "v_dual_lshrrev_b32 v2, 1, v0 :: v_dual_bitop2_b32 v1, 15, v0 bitop3:0x40",
    ),
    (
        _dual(
            _component("v_dual_add_f32", [vgpr(46)], [vgpr(129), vgpr(131)]),
            _component("v_dual_add_f32", [vgpr(74)], [vgpr(132), vgpr(133)]),
        ),
        "v_dual_add_f32 v46, v129, v131 :: v_dual_add_f32 v74, v132, v133",
    ),
    (
        _dual(
            _component("v_dual_sub_f32", [vgpr(5)], [vgpr(5), vgpr(12)]),
            _component("v_dual_bitop2_b32", [vgpr(17)], [Register(-8), vgpr(18)], bitop3=0x40),
        ),
        "v_dual_sub_f32 v5, v5, v12 :: v_dual_bitop2_b32 v17, -8, v18 bitop3:0x40",
    ),
    (
        _dual(
            _component("v_dual_fmac_f32", [vgpr(3)], [vgpr(2), vgpr(3)]),
            _component("v_dual_ashrrev_i32", [vgpr(2)], [Register(31), vgpr(0)]),
        ),
        "v_dual_fmac_f32 v3, v2, v3 :: v_dual_ashrrev_i32 v2, 31, v0",
    ),
    (
        _dual(
            _component("v_dual_mov_b32", [vgpr(39)], [vgpr(35)]),
            _component("v_dual_lshlrev_b32", [vgpr(34)], [Register(1), vgpr(1)]),
        ),
        "v_dual_mov_b32 v39, v35 :: v_dual_lshlrev_b32 v34, 1, v1",
    ),
    (
        _dual(
            _component("v_dual_sub_nc_u32", [vgpr(9)], [sgpr(3), vgpr(8)]),
            _component("v_dual_mov_b32", [vgpr(6)], [vgpr(5)]),
        ),
        "v_dual_sub_nc_u32 v9, s3, v8 :: v_dual_mov_b32 v6, v5",
    ),
]


@pytest.mark.parametrize("target", ["gfx1250", "gfx1250v0", "gfx1250-strict"])
def test_emit_asm_supports_vopd_pairs(target):
    _skip_unbuilt(target)
    assembly = emit_asm(target, 32, [item for item, _ in _DUAL_FORMS])
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [expected for _, expected in _DUAL_FORMS]


def test_emit_asm_vopd_pairs_assemble():
    import stinkytofu

    arch = [12, 5, 0]
    if not (
        stinkytofu.hasComgrSupport()
        and stinkytofu.tryAssemble("v_mov_b32 v0, v1", arch)
    ):
        pytest.skip("no comgr assembler with gfx1250 support")
    for _, expected in _DUAL_FORMS:
        assert stinkytofu.tryAssemble(expected, arch), expected


def test_emit_asm_vopd_pair_keeps_its_comment_and_order():
    first, _ = _DUAL_FORMS[0]
    assembly = _emit(
        [
            {"kind": "instruction", "mnemonic": "v_mov_b32", "dst": [vgpr(0)], "src": [vgpr(1)]},
            {**first, "comment": "pair"},
            {"kind": "instruction", "mnemonic": "v_mov_b32", "dst": [vgpr(2)], "src": [vgpr(3)]},
        ]
    )
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == [
        "v_mov_b32 v0, v1",
        "v_dual_fma_f32 v40, s100, v72, v42 :: v_dual_fma_f32 v41, s100, v73, v42  // pair",
        "v_mov_b32 v2, v3",
    ]


_MOV = _component("v_dual_mov_b32", [vgpr(6)], [vgpr(5)])


# A cndmask pair that is VOPD3 whatever its registers writes the VCC select out: the
# assembler takes a select-less v_dual_cndmask_b32 only in VOPD.
_VOPD3_CNDMASK_PAIRS = [
    (
        _dual(
            _component("v_dual_cndmask_b32", [vgpr(255)], [vgpr(4), vgpr(2), _VCC_LO]),
            _component("v_dual_fma_f32", [vgpr(7)], [vgpr(1), vgpr(3), vgpr(4)]),
        ),
        "v_dual_cndmask_b32 v255, v4, v2, vcc_lo :: v_dual_fma_f32 v7, v1, v3, v4",
    ),
    (
        _dual(
            _component("v_dual_cndmask_b32", [vgpr(1)], [vgpr(4), vgpr(2), _VCC_LO]),
            _component("v_dual_bitop2_b32", [vgpr(6)], [Register(7), vgpr(3)], bitop3=0x40),
        ),
        "v_dual_cndmask_b32 v1, v4, v2, vcc_lo :: v_dual_bitop2_b32 v6, 7, v3 bitop3:0x40",
    ),
    (
        _dual(
            _component("v_dual_add_nc_u32", [vgpr(1)], [sgpr(2), vgpr(4)]),
            _component("v_dual_cndmask_b32", [vgpr(6)], [vgpr(5), vgpr(7), _VCC_LO]),
        ),
        "v_dual_add_nc_u32 v1, s2, v4 :: v_dual_cndmask_b32 v6, v5, v7, vcc_lo",
    ),
    (
        # Both destinations even.
        _dual(
            _component("v_dual_cndmask_b32", [vgpr(2)], [vgpr(4), vgpr(5), _VCC_LO]),
            _component("v_dual_mov_b32", [vgpr(4)], [vgpr(6)]),
        ),
        "v_dual_cndmask_b32 v2, v4, v5, vcc_lo :: v_dual_mov_b32 v4, v6",
    ),
    (
        # VOPD: the select stays implicit.
        _dual(
            _component("v_dual_mov_b32", [vgpr(1)], [vgpr(4)]),
            _component("v_dual_cndmask_b32", [vgpr(6)], [vgpr(5), vgpr(7), _VCC_LO]),
        ),
        "v_dual_mov_b32 v1, v4 :: v_dual_cndmask_b32 v6, v5, v7",
    ),
]


def test_emit_asm_writes_the_cndmask_select_in_vopd3_pairs():
    assembly = _emit([item for item, _ in _VOPD3_CNDMASK_PAIRS])
    lines = [line.strip() for line in assembly.splitlines()]
    assert [line for line in lines if line] == [expected for _, expected in _VOPD3_CNDMASK_PAIRS]


def test_emit_asm_vopd3_cndmask_pairs_assemble():
    import stinkytofu

    arch = [12, 5, 0]
    if not (
        stinkytofu.hasComgrSupport()
        and stinkytofu.tryAssemble("v_mov_b32 v0, v1", arch)
    ):
        pytest.skip("no comgr assembler with gfx1250 support")
    for _, expected in _VOPD3_CNDMASK_PAIRS:
        assert stinkytofu.tryAssemble(expected, arch), expected


@pytest.mark.parametrize(
    "item, message",
    [
        (_dual(_component("v_mov_b32", [vgpr(6)], [vgpr(5)]), _MOV), "is not a VOPD component"),
        (
            {
                "kind": "instruction",
                "mnemonic": "v_dual_mov_b32",
                "dst": [vgpr(6)],
                "src": [vgpr(5)],
            },
            "unsupported by the T01 typed bridge allowlist",
        ),
        (
            _dual(_MOV, _component("v_dual_mul_f32", [vgpr(7)], [vgpr(1), sgpr(2)])),
            "requires a VGPR",
        ),
        (
            _dual(_MOV, _component("v_dual_mul_f32", [vgpr(7)], [vgpr(1)])),
            "expects 1 dst and 2 src",
        ),
        (
            _dual(_MOV, _component("v_dual_bitop2_b32", [vgpr(7)], [vgpr(1), vgpr(2)])),
            "requires a bitop3 truth table",
        ),
        (
            _dual(_MOV, _component("v_dual_mul_f32", [vgpr(7)], [vgpr(1), vgpr(2)], bitop3=0x40)),
            "only valid on v_dual_bitop2_b32",
        ),
        ({"kind": "dual", "x": _MOV}, "missing required field 'y'"),
        ({**_dual(_MOV, _MOV), "form": "gfx1250::vopd"}, "unknown field 'form'"),
    ],
    ids=(
        "non_component",
        "component_alone",
        "sgpr_vsrc1",
        "operand_count",
        "bitop2_without_table",
        "bitop3_elsewhere",
        "missing_y",
        "unknown_field",
    ),
)
def test_emit_asm_rejects_invalid_vopd_pairs(item, message):
    _skip_unbuilt("gfx1250")
    with pytest.raises(ValueError, match=message):
        _emit([item])


def test_emit_asm_supports_standalone_v_fmac_f32():
    assembly = _emit(
        [
            {
                "kind": "instruction",
                "mnemonic": "v_fmac_f32",
                "dst": [vgpr(14)],
                "src": [vgpr(6), vgpr(14)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_fmac_f32",
                "dst": [vgpr(131)],
                "src": [sgpr(100), vgpr(9)],
            },
        ]
    )
    lines = [line.strip() for line in assembly.splitlines() if line.strip()]
    assert lines == ["v_fmac_f32 v14, v6, v14", "v_fmac_f32 v131, s100, v9"]


_FOUR_GROUPS = [sgpr(40, 4), sgpr(24, 8), sgpr(32, 4), sgpr(36, 4)]


@pytest.mark.parametrize(
    "item, message",
    [
        (
            _instruction("tensor_load_to_lds", [], _FOUR_GROUPS),
            "takes 2 descriptor groups, got 4",
        ),
        (
            _instruction(
                "tensor_load_to_lds",
                [],
                _FOUR_GROUPS[:2],
                form="gfx1250::tensor_load_to_lds::four_groups",
            ),
            "takes 4 descriptor groups, got 2",
        ),
        (
            _instruction("tensor_store_from_lds", [], _FOUR_GROUPS),
            "takes 2 descriptor groups, got 4",
        ),
        (
            _instruction(
                "tensor_load_to_lds",
                [],
                [sgpr(40, 4), sgpr(24, 8), sgpr(32, 2), sgpr(36, 4)],
                form="gfx1250::tensor_load_to_lds::four_groups",
            ),
            "register width 2, expected 4",
        ),
        (
            _instruction("v_exp_f32", [vgpr(0)], [vgpr(1)], {"vop3": {"clamp": True}}),
            "only valid on the VOP3 form of v_exp_f32",
        ),
        (
            _instruction(
                "v_log_f32",
                [vgpr(0)],
                [vgpr(1)],
                {"vop3": {"clamp": True}},
                form="gfx1250::v_log_f32::vop3",
            ),
            "only valid on the VOP3 form of v_exp_f32",
        ),
        (
            _instruction(
                "v_exp_f32",
                [vgpr(0)],
                [vgpr(1)],
                {"vop3": {"omod": 1}},
                form="gfx1250::v_exp_f32::vop3",
            ),
            "unknown field 'omod'",
        ),
        (
            _instruction(
                "global_load_b32",
                [vgpr(8)],
                [vgpr(104), sgpr(66, 2)],
                {"global": {"offset": 8388608}},
            ),
            r"\[0, 8388607\]",
        ),
        (
            _instruction(
                "global_store_b128",
                [],
                [vgpr(99), vgpr(60, 4), sgpr(64, 2)],
                {"global": {"scope": "SCOPE_DEV"}},
            ),
            "unknown field 'scope'",
        ),
        (
            _instruction("global_load_b128", [vgpr(96, 2)], [vgpr(100), sgpr(50, 2)]),
            "register width 2, expected 4",
        ),
        (
            _instruction("global_load_b32", [vgpr(8)], [vgpr(104), vgpr(66, 2)]),
            "field requires a scalar register",
        ),
        (
            _instruction("s_load_b96", [sgpr(20, 4)], [sgpr(0, 2), Register(0)]),
            "register width 4, expected 3",
        ),
        (
            _instruction("v_s_rcp_f32", [vgpr(4)], [sgpr(4)]),
            "field requires a scalar register",
        ),
        (
            # gfx12 SMEM has no glc; the cache policy is th / scope / nv.
            _instruction(
                "s_load_b96", [sgpr(20, 3)], [sgpr(0, 2), Register(0)], {"smem": {"glc": True}}
            ),
            "unknown field 'glc'",
        ),
        (
            _instruction(
                "s_load_b128",
                [sgpr(16, 4)],
                [sgpr(0, 2), Register(0)],
                {"smem": {"offset": 1 << 23}},
            ),
            r"item\[0\]: SMEM modifier 'offset' must be in \[-8388608, 8388607\]",
        ),
        (
            _instruction(
                "s_load_b256",
                [sgpr(4, 8)],
                [sgpr(0, 2), Register(0)],
                {"smem": {"offset": -(1 << 23) - 1}},
            ),
            r"SMEM modifier 'offset' must be in \[-8388608, 8388607\]",
        ),
        (
            # LLVM's three-register SGPR tuples start at a multiple of four.
            _instruction("s_load_b96", [sgpr(21, 3)], [sgpr(0, 2), Register(0)]),
            "SGPR range must start at a multiple of 4, got s21",
        ),
        (
            _instruction("s_load_b128", [sgpr(18, 4)], [sgpr(0, 2), Register(0)]),
            "SGPR range must start at a multiple of 4, got s18",
        ),
        (
            _instruction("s_mul_i32", [sgpr(5)], [sgpr(5), Register("ttmp9")]),
            "audited TTMP",
        ),
    ],
)
def test_emit_asm_rejects_invalid_dq_split_shapes(item, message):
    with pytest.raises(ValueError, match=message):
        _emit([item])


@pytest.mark.parametrize(
    "mnemonic, vdata",
    [
        ("buffer_load_b32", vgpr(2)),
        ("buffer_load_b128", vgpr(4, 4)),
        ("buffer_store_b32", vgpr(2)),
        ("buffer_store_b64", vgpr(2, 2)),
        ("buffer_store_b128", vgpr(4, 4)),
    ],
)
@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"modifiers": None}, "MUBUF instruction '.*' requires modifier 'mubuf'"),
        ({"modifiers": {}}, "MUBUF instruction '.*' requires modifier 'mubuf'"),
        ({"modifiers": {"global": {"offset": 0}}}, "requires modifier 'mubuf'"),
        ({"modifiers": {"mubuf": {"offset": 0}}}, "'offen' must be True"),
        ({"modifiers": {"mubuf": {"offen": False}}}, "'offen' must be True"),
        ({"offset": 8388608}, r"\[0, 8388607\]"),
        ({"offset": -4}, r"\[0, 8388607\]"),
        ({"scope": "SCOPE_GPU"}, "unknown MUBUF scope"),
    ],
)
def test_emit_asm_rejects_invalid_mubuf_load_store_modifiers(mnemonic, vdata, overrides, message):
    with pytest.raises(ValueError, match=message):
        _emit([_mubuf(mnemonic, vdata, **overrides)])


@pytest.mark.parametrize(
    "item, message",
    [
        (
            {
                **_mubuf("buffer_load_b32", vgpr(2)),
                "form": "gfx1250::buffer_load_b32::noret",
            },
            "does not select instruction",
        ),
        (
            {
                **_mubuf("buffer_store_b32", vgpr(2)),
                "form": "gfx1250::buffer_store_b32::noret",
            },
            "does not select instruction",
        ),
        (
            {**_mubuf("buffer_load_b128", vgpr(4, 4)), "dst": [vgpr(4, 2)]},
            "register width 2",
        ),
        (
            {
                **_mubuf("buffer_store_b64", vgpr(2, 2)),
                "src": [vgpr(2), vgpr(1), sgpr(8, 4), Register(0)],
            },
            "register width 1",
        ),
        ({**_mubuf("buffer_store_b32", vgpr(2)), "dst": [vgpr(2)]}, "expects 0 dst"),
        (
            {
                "kind": "instruction",
                "mnemonic": "v_max_i32",
                "dst": [vgpr(0)],
                "src": [vgpr(1), vgpr(2)],
                "modifiers": _DQ_MUBUF,
            },
            "only valid on MUBUF instructions",
        ),
    ],
)
def test_emit_asm_rejects_invalid_mubuf_load_store_shapes(item, message):
    with pytest.raises(ValueError, match=message):
        _emit([item])


@pytest.mark.parametrize("form", ["gfx1250::v_cvt_f32_bf16", "gfx1250::v_cvt_f32_bf16::vop3"])
def test_emit_asm_rejects_v_cvt_f32_bf16_high_half_select(form):
    # Only the low 16 bits of the source are supported; op_sel (high half) is rejected.
    item = {
        "kind": "instruction",
        "form": form,
        "mnemonic": "v_cvt_f32_bf16",
        "dst": [vgpr(10)],
        "src": [vgpr(11)],
        "modifiers": {"vop3p": {"op_sel": [1, 0, 0]}},
    }
    with pytest.raises(ValueError, match="only valid on VOP3P instructions"):
        _emit([item])


@pytest.mark.parametrize(
    "src1, message",
    [(sgpr(2), "requires a VGPR"), (Register(5), "requires a physical register")],
    ids=["sgpr", "inline"],
)
def test_emit_asm_rejects_non_vgpr_v_max_i32_vop2_src1(src1, message):
    # The VOP2 encoding takes src1 from a VGPR only.
    item = {
        "kind": "instruction",
        "mnemonic": "v_max_i32",
        "dst": [vgpr(0)],
        "src": [vgpr(1), src1],
    }
    with pytest.raises(ValueError, match=message):
        _emit([item])


@pytest.mark.parametrize(
    "mnemonic, src",
    [("v_cvt_f32_i32", [_SCC]), ("v_max_i32", [_SCC, vgpr(1)])],
)
def test_emit_asm_rejects_explicit_scc_operand_in_new_valu_forms(mnemonic, src):
    # Same rule as test_emit_asm_rejects_explicit_scc_operand, for the VALU forms added here.
    item = {"kind": "instruction", "mnemonic": mnemonic, "dst": [vgpr(0)], "src": src}
    with pytest.raises(ValueError, match="explicit SCC operand is not supported"):
        _emit([item])


@pytest.mark.parametrize(
    "item, message",
    [
        (
            {
                "kind": "instruction",
                "mnemonic": "buffer_atomic_add_f32",
                "dst": [vgpr(0)],
                "src": [vgpr(0), vgpr(1), sgpr(0, 4), Register(0)],
            },
            "only supported in form",
        ),
        (
            {**_dq_atomic(vgpr(0), vgpr(1), sgpr(0, 4), Register(0), _DQ_MUBUF), "dst": [vgpr(0)]},
            "expects 0 dst and 4 src",
        ),
        (_dq_atomic(sgpr(0), vgpr(1), sgpr(4, 4), Register(0), _DQ_MUBUF), "requires a VGPR"),
        (_dq_atomic(vgpr(0), sgpr(1), sgpr(4, 4), Register(0), _DQ_MUBUF), "requires a VGPR"),
        (_dq_atomic(vgpr(0), vgpr(1), vgpr(4, 4), Register(0), _DQ_MUBUF), "scalar register"),
        (_dq_atomic(vgpr(0), vgpr(1), sgpr(4, 2), Register(0), _DQ_MUBUF), "register width 2"),
        (_dq_atomic(vgpr(0), vgpr(1), sgpr(4, 4), vgpr(2), _DQ_MUBUF), "soffset requires"),
        (_dq_atomic(vgpr(0), vgpr(1), sgpr(4, 4), sgpr(8, 2), _DQ_MUBUF), "soffset requires"),
        (_dq_atomic(vgpr(0), vgpr(1), sgpr(4, 4), Register(4), _DQ_MUBUF), "must be 0"),
        (
            _dq_atomic(
                vgpr(0),
                vgpr(1),
                sgpr(4, 4),
                Register(0),
                {"mubuf": {"offen": True, "offset": 8388608}},
            ),
            r"\[0, 8388607\]",
        ),
        (
            _dq_atomic(
                vgpr(0), vgpr(1), sgpr(4, 4), Register(0), {"mubuf": {"offen": True, "offset": -4}}
            ),
            r"\[0, 8388607\]",
        ),
        (
            _dq_atomic(vgpr(0), vgpr(1), sgpr(4, 4), Register(0), {"mubuf": {"offset": 0}}),
            "'offen' must be True",
        ),
        (_dq_atomic(vgpr(0), vgpr(1), sgpr(4, 4), Register(0)), "requires modifier 'mubuf'"),
        (_dq_atomic(vgpr(0), vgpr(1), sgpr(4, 4), Register(0), {}), "requires modifier 'mubuf'"),
        (
            _dq_atomic(vgpr(0), vgpr(1), sgpr(4, 4), Register(0), {"global": {"offset": 0}}),
            "requires modifier 'mubuf'",
        ),
        (
            _dq_atomic(
                vgpr(0), vgpr(1), sgpr(4, 4), Register(0), {"mubuf": {"offen": True, "glc": True}}
            ),
            "unknown",
        ),
        (
            _dq_atomic(
                vgpr(0),
                vgpr(1),
                sgpr(4, 4),
                Register(0),
                {"mubuf": {"offen": True, "scope": "SCOPE_GPU"}},
            ),
            "unknown MUBUF scope",
        ),
        (
            {
                "kind": "instruction",
                "mnemonic": "flat_load_b32",
                "dst": [vgpr(0)],
                "src": [vgpr(2, 2), Register("off")],
                "modifiers": _DQ_MUBUF,
            },
            "only valid on MUBUF instructions",
        ),
        (
            {
                "kind": "instruction",
                "mnemonic": "v_mad_co_u64_u32",
                "dst": [vgpr(0), Register("null")],
                "src": [vgpr(2), vgpr(3), Register(0)],
            },
            "register width 1, expected 2",
        ),
        (
            {
                "kind": "instruction",
                "mnemonic": "v_mad_co_u64_u32",
                "dst": [sgpr(0, 2), Register("null")],
                "src": [vgpr(2), vgpr(3), Register(0)],
            },
            "requires a VGPR",
        ),
        (
            {
                "kind": "instruction",
                "mnemonic": "v_mad_co_u64_u32",
                "dst": [Register("null"), Register("null")],
                "src": [vgpr(2), vgpr(3), Register(0)],
            },
            "physical register",
        ),
        (
            {
                "kind": "instruction",
                "mnemonic": "v_mad_co_u64_u32",
                "dst": [vgpr(0, 2), vgpr(4)],
                "src": [vgpr(2), vgpr(3), Register(0)],
            },
            "scalar register",
        ),
        (
            {
                "kind": "instruction",
                "mnemonic": "v_mad_co_u64_u32",
                "dst": [vgpr(0, 2)],
                "src": [vgpr(2), vgpr(3), Register(0)],
            },
            "expects 2 dst and 3 src",
        ),
        (
            {
                "kind": "instruction",
                "mnemonic": "v_xor_b32",
                "dst": [vgpr(0), Register("null")],
                "src": [vgpr(2), vgpr(3)],
            },
            "expects 1 dst",
        ),
        (
            {
                "kind": "instruction",
                "mnemonic": "v_xor3_b32",
                "dst": [vgpr(0)],
                "src": [vgpr(2), vgpr(3)],
            },
            "expects 1 dst and 3 src",
        ),
    ],
)
def test_emit_asm_rejects_invalid_fmha_bwd_and_dropout_shapes(item, message):
    with pytest.raises(ValueError, match=message):
        _emit([item])


@pytest.mark.parametrize("soffset", [sgpr(4), Register("m", 0, 1)], ids=["sgpr", "m0"])
@pytest.mark.parametrize("flag", ["set_minus", "set_abs"])
def test_emit_asm_rejects_flagged_buffer_soffset(soffset, flag):
    getattr(soffset, flag)(True)
    with pytest.raises(ValueError, match="soffset does not support negate/absolute flags"):
        _emit([_dq_atomic(vgpr(0), vgpr(1), sgpr(4, 4), soffset, _DQ_MUBUF)])


def test_emit_asm_uses_selected_primary_or_promoted_descriptor_fields():
    primary = _raw_emit_asm(
        "gfx1250",
        32,
        [
            {
                "kind": "instruction",
                "form": "gfx1250::v_add_nc_u32",
                "mnemonic": "v_add_nc_u32",
                "dst": [vgpr(0)],
                "src": [vgpr(1), vgpr(2)],
            }
        ],
    )
    promoted = _raw_emit_asm(
        "gfx1250",
        32,
        [
            {
                "kind": "instruction",
                "form": "gfx1250::v_add_nc_u32::vop3",
                "mnemonic": "v_add_nc_u32",
                "dst": [vgpr(0)],
                "src": [vgpr(1), sgpr(2)],
            }
        ],
    )
    assert "v_add_nc_u32 v0, v1, v2" in primary
    assert "v_add_nc_u32_e64 v0, v1, s2" in promoted


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ({"kind": "instruction", "mnemonic": "s_endpgm"}, "missing required field 'form'"),
        (
            {"kind": "instruction", "form": "gfx1250::s_endpgm::vop3", "mnemonic": "s_endpgm"},
            "does not provide",
        ),
        (
            {
                "kind": "instruction",
                "form": "gfx1250::v_add_nc_u32",
                "mnemonic": "v_add_nc_u32",
                "dst": [vgpr(0)],
                "src": [vgpr(1), sgpr(2)],
            },
            "field requires a VGPR",
        ),
        (
            {
                "kind": "instruction",
                "form": "gfx1250::v_add_f32::wrong",
                "mnemonic": "v_add_f32",
                "dst": [vgpr(0)],
                "src": [vgpr(1), vgpr(2)],
            },
            "does not select instruction",
        ),
    ],
)
def test_emit_asm_rejects_invalid_selected_forms(item, message):
    with pytest.raises(ValueError, match=message):
        _raw_emit_asm("gfx1250", 32, [item])


@pytest.mark.parametrize(
    ("mnemonic", "dst", "src", "negated_index"),
    [
        ("v_add_nc_u32", [vgpr(0)], [vgpr(1), vgpr(2)], 0),
        ("v_sub_f32", [vgpr(0)], [vgpr(1), vgpr(2)], 1),
    ],
)
def test_emit_asm_rejects_unaudited_register_negate(mnemonic, dst, src, negated_index):
    src[negated_index].set_minus(True)
    with pytest.raises(ValueError, match="negate/absolute flags are unsupported"):
        emit_asm(
            "gfx1250",
            32,
            [
                {
                    "kind": "instruction",
                    "mnemonic": mnemonic,
                    "dst": dst,
                    "src": src,
                }
            ],
        )


def test_emit_asm_rejects_absolute_vfma_src0():
    source = vgpr(1)
    source.set_abs(True)
    with pytest.raises(ValueError, match="negate/absolute flags are unsupported"):
        emit_asm(
            "gfx1250",
            32,
            [
                {
                    "kind": "instruction",
                    "mnemonic": "v_fma_f32",
                    "dst": [vgpr(0)],
                    "src": [source, vgpr(2), vgpr(3)],
                }
            ],
        )


def test_emit_asm_rejects_negated_absolute_src0():
    source = vgpr(1)
    source.set_minus(True)
    source.set_abs(True)
    with pytest.raises(ValueError, match="negate/absolute flags are unsupported"):
        emit_asm(
            "gfx1250",
            32,
            [
                {
                    "kind": "instruction",
                    "mnemonic": "v_fma_f32",
                    "dst": [vgpr(0)],
                    "src": [source, vgpr(2), vgpr(3)],
                }
            ],
        )


def test_emit_asm_supports_t04_scalar_special_hwreg_and_float_operands():
    assembly = emit_asm(
        "gfx1250",
        32,
        [
            {
                "kind": "instruction",
                "mnemonic": "s_mov_b32",
                "dst": [Register("m", 0, 1)],
                "src": [Register(0)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_mov_b32",
                "dst": [sgpr(1)],
                "src": [Register("ttmp3")],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_setreg_IMM32_b32",
                "dst": [hwreg(1, 2, 3)],
                "src": [Register(7)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_prefetch_inst",
                "src": [sgpr(2, 2), Register(0), Register("m", 0, 1), Register(31)],
            },
            {
                "kind": "instruction",
                "mnemonic": "v_add_f32",
                "dst": [vgpr(0)],
                "src": [Register(1.0), vgpr(1)],
            },
        ],
    )
    assert "s_mov_b32 m0, 0" in assembly
    assert "s_mov_b32 s1, ttmp3" in assembly
    assert "s_setreg_IMM32_b32 hwreg(1,2,3), 7" in assembly
    assert "s_prefetch_inst s[2:3], 0, m0, 31" in assembly
    assert "v_add_f32 v0, 1.0, v1" in assembly


def test_emit_asm_supports_t04_wait_and_modifier_families():
    assembly = emit_asm(
        "gfx1250",
        32,
        [
            {
                "kind": "instruction",
                "mnemonic": "s_wait_alu",
                "src": [Register(0)],
                "modifiers": {"waitalu": {"va_vdst": 0}},
            },
            {
                "kind": "instruction",
                "mnemonic": "s_waitcnt",
                "src": [Register(0)],
                "modifiers": {"swaitcnt": {"kmcnt": 0}},
            },
            {
                "kind": "instruction",
                "mnemonic": "s_wait_tensorcnt",
                "src": [Register(2)],
                "modifiers": {"swaittensorcnt": {"value": 2}},
            },
            {
                "kind": "instruction",
                "mnemonic": "ds_load_b128",
                "dst": [vgpr(4, 4)],
                "src": [vgpr(8)],
                "modifiers": {"ds": {"offset": 32}},
            },
            {
                "kind": "instruction",
                "mnemonic": "v_pk_add_f32",
                "dst": [vgpr(12, 2)],
                "src": [vgpr(14, 2), vgpr(16, 2)],
                "modifiers": {"vop3p": {"op_sel_hi": [0, 1, 1]}},
            },
            {
                "kind": "instruction",
                "mnemonic": "v_pk_mul_f32",
                "dst": [vgpr(18, 2)],
                "src": [vgpr(20, 2), vgpr(22, 2)],
            },
        ],
    )
    assert "s_wait_alu depctr_va_vdst(0)" in assembly
    assert "s_waitcnt lgkmcnt(0)" in assembly
    assert "s_wait_tensorcnt 2" in assembly
    assert "ds_load_b128 v[4:7], v8 offset:32" in assembly
    assert "v_pk_add_f32" in assembly
    assert "v_pk_mul_f32 v[18:19], v[20:21], v[22:23]" in assembly


def test_emit_asm_allows_only_audited_ds_load_b128_vgpr_boundary_crossing():
    assembly = _emit(
        [
            {
                "kind": "instruction",
                "mnemonic": "ds_load_b128",
                "dst": [vgpr(254, 4)],
                "src": [vgpr(8)],
                "modifiers": {"ds": {"offset": 32}},
            },
        ]
    )
    assert "ds_load_b128 v[254:257], v8 offset:32" in assembly

    with pytest.raises(ValueError, match="VGPR range exceeds"):
        _emit(
            [
                {
                    "kind": "instruction",
                    "mnemonic": "ds_load_b128",
                    "dst": [vgpr(1021, 4)],
                    "src": [vgpr(8)],
                },
            ]
        )

    with pytest.raises(ValueError, match="VGPR range exceeds"):
        _emit(
            [
                {
                    "kind": "instruction",
                    "mnemonic": "ds_store_b128",
                    "src": [vgpr(8), vgpr(1022, 4)],
                },
            ]
        )


def test_emit_asm_omits_synthetic_flat_scalar_address_token():
    assembly = _emit(
        [
            {
                "kind": "instruction",
                "mnemonic": "flat_load_b32",
                "dst": [vgpr(6)],
                "src": [vgpr(2, 2), Register("off")],
            },
            {
                "kind": "instruction",
                "mnemonic": "flat_store_b32",
                "src": [vgpr(4, 2), vgpr(6), Register("off")],
            },
        ]
    )
    assert "flat_load_b32 v6, v[2:3]" in assembly
    assert "flat_store_b32 v[4:5], v6" in assembly
    assert ", off" not in assembly


def test_emit_asm_supports_exact_mfma_smem_and_global_modifier_families():
    assembly = _emit(
        [
            {
                "kind": "instruction",
                "mnemonic": "v_wmma_f32_16x16x32_bf16",
                "dst": [vgpr(0, 8)],
                "src": [vgpr(8, 8), vgpr(16, 8), vgpr(0, 8)],
                "modifiers": {"mfma": {"reuse_a": True}},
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
                "mnemonic": "global_prefetch_b8",
                "src": [vgpr(24), sgpr(4, 2)],
                "modifiers": {"global": {"offset": 8}},
            },
        ]
    )
    assert "v_wmma_f32_16x16x32_bf16" in assembly
    assert "matrix_a_reuse" in assembly
    assert "s_load_b32 s0, s[2:3], 0 offset:4" in assembly
    assert "global_prefetch_b8 v24, s[4:5] offset:8" in assembly


@pytest.mark.parametrize(
    ("modifier", "message"),
    [
        ({"mfma": {}}, "modifier 'mfma' is only valid"),
        ({"smem": {}}, "modifier 'smem' is only valid"),
        ({"global": {}}, "modifier 'global' is only valid"),
        ({"swaitcnt": {}}, "modifier 'swaitcnt' is only valid"),
        ({"swaittensorcnt": {}}, "modifier 'swaittensorcnt' is only valid"),
        ({"waitalu": {}}, "modifier 'waitalu' is only valid"),
    ],
)
def test_emit_asm_rejects_modifier_on_unrelated_instruction(modifier, message):
    with pytest.raises(ValueError, match=message):
        _emit([{"kind": "instruction", "mnemonic": "s_endpgm", "modifiers": modifier}])


def test_emit_asm_accepts_selected_immediate_field_boundaries():
    assembly = _emit(
        [
            {
                "kind": "instruction",
                "mnemonic": "s_bitset0_b32",
                "dst": [sgpr(0)],
                "src": [Register(31)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_prefetch_inst",
                "src": [sgpr(2, 2), Register(-(1 << 23)), Register("m", 0, 1), Register(0)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_prefetch_inst",
                "src": [sgpr(4, 2), Register((1 << 24) - 1), Register("m", 0, 1), Register(31)],
            },
        ]
    )
    assert "s_bitset0_b32 s0, 31" in assembly
    assert "s_prefetch_inst s[2:3], -8388608, m0, 0" in assembly
    assert "s_prefetch_inst s[4:5], 16777215, m0, 31" in assembly


@pytest.mark.parametrize(
    "item",
    [
        {
            "kind": "instruction",
            "mnemonic": "s_bitset0_b32",
            "dst": [sgpr(0)],
            "src": [Register(-1)],
        },
        {
            "kind": "instruction",
            "mnemonic": "s_bitset1_b32",
            "dst": [sgpr(0)],
            "src": [Register(32)],
        },
    ],
)
def test_emit_asm_rejects_out_of_range_simm5(item):
    with pytest.raises(ValueError, match="5-bit immediate is out of range"):
        _emit([item])


@pytest.mark.parametrize("value", [-(1 << 23) - 1, 1 << 24])
def test_emit_asm_rejects_out_of_range_simm24(value):
    with pytest.raises(ValueError, match="24-bit signed/raw immediate is out of range"):
        _emit(
            [
                {
                    "kind": "instruction",
                    "mnemonic": "s_prefetch_inst",
                    "src": [sgpr(2, 2), Register(value), Register("m", 0, 1), Register(0)],
                }
            ]
        )


def test_emit_asm_supports_selected_wait_and_vnop_expansions():
    assembly = _raw_emit_asm(
        "gfx1250",
        32,
        [
            {
                "kind": "instruction",
                "form": "gfx1250::s_wait_dscnt::from_s_waitcnt",
                "mnemonic": "s_wait_dscnt",
                "src": [Register(1)],
            },
            {
                "kind": "instruction",
                "form": "gfx1250::s_wait_kmcnt::from_s_waitcnt",
                "mnemonic": "s_wait_kmcnt",
                "src": [Register(2)],
            },
            {
                "kind": "instruction",
                "form": "gfx1250::s_wait_loadcnt::from_s_waitcnt",
                "mnemonic": "s_wait_loadcnt",
                "src": [Register(3)],
            },
            {
                "kind": "instruction",
                "form": "gfx1250::s_wait_storecnt::from_s_waitcnt",
                "mnemonic": "s_wait_storecnt",
                "src": [Register(4)],
            },
            {"kind": "instruction", "form": "gfx1250::v_nop::from_repeat", "mnemonic": "v_nop"},
        ],
    )
    for expected in (
        "s_wait_dscnt 1",
        "s_wait_kmcnt 2",
        "s_wait_loadcnt 3",
        "s_wait_storecnt 4",
        "v_nop",
    ):
        assert expected in assembly


def test_emit_asm_supports_smem_literal_or_sgpr_offset():
    assembly = _emit(
        [
            {
                "kind": "instruction",
                "mnemonic": "s_load_b64",
                "dst": [sgpr(0, 2)],
                "src": [sgpr(4, 2), Register(16)],
            },
            {
                "kind": "instruction",
                "mnemonic": "s_load_b64",
                "dst": [sgpr(2, 2)],
                "src": [sgpr(4, 2), sgpr(6)],
            },
        ]
    )
    assert "s_load_b64 s[0:1], s[4:5], 16" in assembly
    assert "s_load_b64 s[2:3], s[4:5], s6" in assembly


def test_emit_asm_supports_two_source_tensor_shapes():
    assembly = emit_asm(
        "gfx1250",
        32,
        [
            {
                "kind": "instruction",
                "mnemonic": "tensor_load_to_lds",
                "src": [sgpr(0, 4), sgpr(8, 8)],
            },
            {
                "kind": "instruction",
                "mnemonic": "tensor_store_from_lds",
                "src": [sgpr(16, 4), sgpr(24, 8)],
            },
        ],
    )
    assert "tensor_load_to_lds s[0:3], s[8:15]" in assembly
    assert "tensor_store_from_lds s[16:19], s[24:31]" in assembly


@pytest.mark.parametrize(
    "items, message",
    [
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "s_mov_b32",
                    "dst": [sgpr(0)],
                    "src": [Register("ttmpx")],
                }
            ],
            "string literals are only allowed",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "s_setreg_IMM32_b32",
                    "dst": [Register(1)],
                    "src": [Register(7)],
                }
            ],
            "structured hwreg",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "s_setreg_IMM32_b32",
                    "dst": [hwreg(3)],
                    "src": [Register(7)],
                }
            ],
            "not defined",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "s_mov_b32",
                    "dst": [sgpr(0)],
                    "src": [Register("m0")],
                }
            ],
            "string literals are only allowed",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "s_and_b32",
                    "dst": [sgpr(0)],
                    "src": [Register("ttmp16"), Register(1)],
                }
            ],
            "audited TTMP",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "v_add_f32",
                    "dst": [vgpr(0)],
                    "src": [Register("ttmp3"), vgpr(1)],
                }
            ],
            "audited TTMP",
        ),
        (
            [
                {
                    "kind": "instruction",
                    "mnemonic": "s_wait_alu",
                    "src": [Register(0)],
                    "modifiers": {"waitalu": {"hold_cnt": 2}},
                }
            ],
            "hardware range",
        ),
    ],
)
def test_emit_asm_rejects_invalid_t04_special_and_modifier_shapes(items, message):
    with pytest.raises(ValueError, match=message):
        _emit(items)
