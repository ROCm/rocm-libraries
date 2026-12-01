# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Compiled-ISA regressions for bespoke conversion helpers and dead runtime staggering.

Beta-free helpers: the W buffer descriptor is wave-uniform, so W loads use an
SGPR descriptor and never sit in a readfirstlane/saveexec waterfall; allowing a
divergent descriptor again restores the waterfalls. The broadcast must
reproduce the 64-bit limit exactly (readfirstlane is int).
Every beta-kept or beta-free bespoke helper has no more W-load waterfalls than
the stock helpers of the same type/GG/PostGSU/VW role, compiled in the same run;
the stock helpers themselves have none (positive control). PostGSU1 uses the
normal SingleBuffer helper factory; PostGSU2/4/8/16 use MultipleBuffer.
Beta-kept bespoke helpers have a distinct _Bespoke token in the _Beta0 slot;
without it a mixed library deduplicates different helper bodies by name.
Runtime StaggerU emission is dropped only for BespokeNarrowing, StaggerU=0,
SupportCustomStaggerU=false (Stream-K and non-persistent GSU); bespoke kernels
failing either conjunct keep their stagger code.

The one-solution fixtures are stock gfx950 recipes with the exact sizes of a
GEMM call. No GPU is opened; this suite uses the production HIP compiler and
assembler.
"""
import re
import subprocess

import pytest
import yaml

from bespoke_codegen_common import (
    DATA, compile_helpers, compile_main, helper_source, variant, stagger_instructions,
    workspace_waterfalls,
)

pytestmark = pytest.mark.unit
# (recipe, helper family, activation, bias, bias types, scale-alpha vector)
FAMILIES = (
    ("bf16_streamk.yaml", "SB", "none", 0, [], 0),
    ("bf16_bias_streamk.yaml", "SB_BiasB", "none", 1, [7], 0),
    ("f16_streamk.yaml", "SH_SILUS_ScaleAlphaVec", "silu", 0, [], 1),
    ("f32_streamk.yaml", "SS", "none", 0, [], 0),
    ("f32_streamk.yaml", "SS_SILUS", "silu", 0, [], 0),
)
SINGLE_BUFFER_RECIPE = {"StreamK": 0, "GlobalSplitU": 2,
                        "GlobalSplitUAlgorithm": "SingleBuffer",
                        "WorkGroupMappingXCC": 1, "StoreRemapVectorWidth": 0}
WORKSPACE_LOADS = {1: 1, 2: 2, 4: 4, 8: 8, 16: 152}


@pytest.fixture(scope="module")
def helpers(tmp_path_factory):
    """Compiled helpers of (family, use_beta) from both helper factories; use_beta None is stock."""
    compiled = {}

    def get(family, use_beta):
        key = family[1], use_beta
        if key not in compiled:
            recipe, name, activation, bias, bias_types, sav = family
            out = tmp_path_factory.mktemp(f"{name}_{use_beta}")
            compiled[key] = {}
            for algorithm in ("MultipleBuffer", "SingleBuffer"):
                solution = dict(SINGLE_BUFFER_RECIPE) if algorithm == "SingleBuffer" else {}
                problem = {}
                if use_beta is not None:
                    solution["BespokeNarrowing"] = True
                    problem = {"UseBeta": use_beta, "ActivationType": activation, "UseBias": bias,
                               "BiasDataTypeList": bias_types, "UseScaleAlphaVec": sav,
                               **({"BespokeActivationType": activation} if activation != "none" else {})}
                path = variant(recipe, out / f"{algorithm}.yaml", problem=problem, solution=solution)
                with pytest.MonkeyPatch.context() as patch:
                    patch.setenv("TENSILE_DISABLE_HELPER_CACHE", "1")
                    compiled[key].update(compile_helpers(path, out / algorithm))
            if use_beta is None:
                assert not any(workspace_waterfalls(code) for code in compiled[key].values()), \
                    f"{name}: stock positive control waterfalls W loads"
        return compiled[key]

    return get


def helper_name(family, beta, gsu, vw, grouped):
    first, _, rest = family.partition("_")
    return f"Cijk_{first}{'_GG' if grouped else ''}{'_' + rest if rest else ''}{beta}_PostGSU{gsu}_VW{vw}"


@pytest.mark.parametrize("use_beta", [True, False], ids=["beta_kept", "beta_free"])
@pytest.mark.parametrize("family", FAMILIES, ids=[family[1] for family in FAMILIES])
def test_bespoke_conversion_waterfalls_do_not_exceed_general(helpers, family, use_beta):
    name = family[1]
    beta = "_Bespoke" if use_beta else "_Beta0"
    general, bespoke = helpers(family, None), helpers(family, use_beta)
    roles = [(gsu, vw, grouped) for grouped in (False, True) for gsu in WORKSPACE_LOADS for vw in (1, 2, 4)]
    assert set(bespoke) == {helper_name(name, beta, *role) for role in roles}, \
        f"{name}: compiled bespoke helper identities do not match the isolated namespace"
    first = name.partition("_")[0]
    for gsu, vw, grouped in roles:
        helper = helper_name(name, beta, gsu, vw, grouped)
        loads = WORKSPACE_LOADS[gsu]
        instructions = bespoke[helper]
        assert sum(code.startswith("buffer_load_") for _, code in instructions) == loads, \
            f"{helper}: W reduction loads lost or duplicated"
        role = re.compile(rf"^Cijk_{first}{'_GG' if grouped else ''}(?:_(?!GG_)[A-Za-z0-9]+)*"
                          rf"_PostGSU{gsu}_VW{vw}$")
        comparators = {symbol: code for symbol, code in general.items() if role.fullmatch(symbol)}
        assert comparators, f"{helper}: no compiled general helper of the same role"
        assert all(sum(code.startswith("buffer_load_") for _, code in stream) == loads
                   for stream in comparators.values()), f"{helper}: general W-load positive control changed"
        allowed = max(len(workspace_waterfalls(code)) for code in comparators.values())
        assert len(workspace_waterfalls(instructions)) <= allowed, \
            f"{helper}: bespoke W-load waterfalls exceed the general helpers' {allowed}"


@pytest.mark.parametrize("family", FAMILIES, ids=[family[1] for family in FAMILIES])
def test_beta_free_workspace_loads_have_scalar_descriptors(helpers, family):
    bespoke = helpers(family, False)
    for grouped in (False, True):
        for gsu in (2, 4, 8, 16):
            for vw in (1, 2, 4):
                name = helper_name(family[1], "_Beta0", gsu, vw, grouped)
                instructions = bespoke[name]
                workspace_loads = [code for _, code in instructions if code.startswith("buffer_load_")]
                assert len(workspace_loads) == WORKSPACE_LOADS[gsu], f"{name}: W reduction loads lost or duplicated"
                assert all(re.search(r", s\[\d+:\d+\],", code) for code in workspace_loads), \
                    f"{name}: W loads do not use an SGPR buffer descriptor"
                assert not workspace_waterfalls(instructions), f"{name}: W loads in descriptor waterfalls"


EXACT_K = {"BespokeNarrowing": True, "AssertSizeEqual": {3: 196608},
           "AssertSummationElementMultiple": 256}


def test_bespoke_host_zero_stagger_emits_no_runtime_stagger(tmp_path):
    path = variant("bf16_streamk.yaml", tmp_path / "exact_k.yaml", solution=EXACT_K)
    solution, source = compile_main(path, tmp_path / "compiled")
    assert solution["StaggerU"] == 0
    assert solution["InternalSupportParams"]["SupportCustomStaggerU"] is False
    assert solution["NoTailLoop"] is True
    assert solution["TailloopInNll"] is False
    dead = stagger_instructions(source)
    assert not dead, f"host-zero bespoke kernel emits {len(dead)} runtime stagger instructions: {dead[:3]}"


def with_custom_stagger(recipe):
    params = yaml.safe_load((DATA / recipe).read_text())["Solutions"][0]["InternalSupportParams"]
    return dict(params, SupportCustomStaggerU=True)


def test_bespoke_gsu_host_zero_stagger_emits_no_runtime_stagger(tmp_path):
    # Non-persistent GSU (MultipleBuffer) sibling of the Stream-K feature case.
    from tensilelite.ExecutionPolicy import isPersistent

    path = variant("bf16_streamk.yaml", tmp_path / "gsu_exact_k.yaml",
                   solution=dict(EXACT_K, StreamK=0, GlobalSplitU=2, WorkGroupMappingXCC=1))
    solution, source = compile_main(path, tmp_path / "compiled")
    assert solution["GlobalSplitU"] == 2 and solution["_GlobalAccumulation"] == "MultipleBuffer"
    assert not isPersistent(solution)
    assert solution["StaggerU"] == 0
    assert solution["InternalSupportParams"]["SupportCustomStaggerU"] is False
    assert solution["NoTailLoop"] is True and solution["TailloopInNll"] is False
    dead = stagger_instructions(source)
    assert not dead, f"host-zero GSU bespoke kernel emits {len(dead)} runtime stagger instructions: {dead[:3]}"


@pytest.mark.parametrize("change,custom,stagger", [
    ({"InternalSupportParams": with_custom_stagger("bf16_streamk.yaml")}, True, 0),
    ({"StaggerU": 32, "StaggerUStride": 256}, False, 32),
], ids=["host_custom_stagger", "nonzero_stagger"])
def test_bespoke_stagger_outside_the_dead_gate_is_kept(tmp_path, change, custom, stagger):
    # Preservation: runtime staggering is removed only when StaggerU == 0 and the host
    # cannot pack one; a bespoke kernel failing either conjunct keeps its stagger code.
    path = variant("bf16_streamk.yaml", tmp_path / "exact_k.yaml", solution=dict(EXACT_K, **change))
    solution, source = compile_main(path, tmp_path / "compiled")
    assert solution["StaggerU"] == stagger
    assert solution["InternalSupportParams"]["SupportCustomStaggerU"] is custom
    assert solution["NoTailLoop"] is True and solution["TailloopInNll"] is False
    kept = stagger_instructions(source)
    assert len(kept) == 50, f"bespoke kernel outside the dead-stagger gate lost its runtime stagger ({len(kept)})"


def test_beta_free_descriptor_limit_broadcast_preserves_the_value(tmp_path):
    # The emitted wave-uniform reassignment must reproduce strideWLimit exactly.
    # readfirstlane is declared int(int); model it as that identity on the host.
    from tensilelite.Toolchain.Validators import validateToolchain

    path = variant("bf16_streamk.yaml", tmp_path / "beta_free.yaml",
                   problem={"UseBeta": False, "ActivationType": "none", "UseBias": 0,
                            "BiasDataTypeList": [], "UseScaleAlphaVec": 0},
                   solution={"BespokeNarrowing": True})
    source = helper_source(path, tmp_path / "helpers")
    expressions = set(re.findall(r"^\s*strideWLimit = (.+);\s*$", source, flags=re.M))
    assert len(expressions) == 1, f"expected one beta-free limit broadcast, found {expressions}"
    program = tmp_path / "limit.cpp"
    program.write_text(
        "#include <cstdint>\n#include <cstdio>\n"
        "static int rfl(int v) { return v; }\n#define __builtin_amdgcn_readfirstlane rfl\n"
        "int main() {\n"
        "  const uint64_t cases[] = {0x7fffffffull, 0x80000000ull, 0xffffffffull,\n"
        "                            0x100000000ull, 0x8000000080000000ull, 0x123456789abcdef0ull};\n"
        "  for (uint64_t c : cases) {\n"
        "    uint64_t strideWLimit = c;\n"
        f"    strideWLimit = {expressions.pop()};\n"
        "    if (strideWLimit != c) { std::printf(\"%llx -> %llx\\n\", (unsigned long long)c,"
        " (unsigned long long)strideWLimit); return 1; }\n"
        "  }\n  return 0;\n}\n")
    binary = tmp_path / "limit"
    subprocess.run([validateToolchain("amdclang++"), "-x", "c++", "-std=c++17", "-O0",
                    str(program), "-o", str(binary)], check=True)
    run = subprocess.run([str(binary)], capture_output=True, text=True)
    assert run.returncode == 0, f"beta-free limit broadcast changes the value: {run.stdout.strip()}"
