# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import subprocess

import pytest

from geko.config_generator import config_merger as cm
from geko.config_generator import output_writer as ow
from geko.config_generator import config_sections_generator as csg
from geko.config_generator.constants import (
    HARDWARE_MAP,
    LIST_OF_MT_MAX_SIZE_DEFAULT,
    LIST_OF_MT_MAX_SIZE_SUBTILE,
    get_list_of_mt_max_size,
)
from geko.config_generator.fork_params.hw_profiles.gfx942 import optimization_param as g942
from geko.config_generator.shared_utils import ConfigEntry, ForkParameter
from geko.schemas import GemmConfig, GemmType


def _fp(name, values, active=True, comment="", metadata=None):
    return ForkParameter(name=name, values=values, active=active, comment=comment, metadata=metadata or {})


def _mk_entry(size, params, mis=None):
    return ConfigEntry(sizes=[list(size)], fork_params=params, nkernels=1, mis_per_size=mis or {tuple(size): 1})


def test_config_merger_primitives_and_trim() -> None:
    groups = _fp(
        "Groups",
        [[
            {"MatrixInstruction": _fp("MatrixInstruction", [1, 2, 3])},
            {"MatrixInstruction": _fp("MatrixInstruction", [4, 5, 6])},
        ]],
    )
    params = {"DepthU": _fp("DepthU", [16, 32]), "Groups": groups}
    assert cm._first_group_mi_count(groups) == 2
    assert cm._count_kernels_without_mi(params) == 2

    trimmed = cm._trim_mi_to_fit(params, max_kernels=2)
    assert trimmed <= 2
    assert len(params["Groups"].values[0]) == 1


def test_config_merger_group_key_and_merge_paths() -> None:
    e0 = {"A": _fp("A", [1]), "B": _fp("B", [2])}
    e1 = {"B": _fp("B", [2]), "A": _fp("A", [1])}
    assert cm._group_entry_key(e0) == cm._group_entry_key(e1)

    base = {"DepthU": _fp("DepthU", [16]), "Groups": _fp("Groups", [[e0]])}
    other = {"DepthU": _fp("DepthU", [32]), "Groups": _fp("Groups", [[e1, {"A": _fp("A", [3]), "B": _fp("B", [4])}]])}
    merged = cm._merge_two_param_dicts(base, other)
    assert merged["DepthU"].values == [16, 32]
    assert len(merged["Groups"].values[0]) == 2


def test_config_merger_freeze_nested_list() -> None:
    assert cm._freeze(1) == 1
    assert cm._freeze([1, 2]) == (1, 2)
    assert cm._freeze([[1, 1]]) == ((1, 1),)
    assert cm._freeze([[1, 1], [2, 2]]) == ((1, 1), (2, 2))


def test_config_merger_group_key_with_nested_list_values() -> None:
    # gfx1250's ClusterDim carries nested-list values (e.g. [[1, 1]]), unlike
    # flat MatrixInstruction/WorkGroup lists. _group_entry_key must hash these
    # without raising TypeError: unhashable type: 'list'.
    e0 = {"ClusterDim": _fp("ClusterDim", [[1, 1]])}
    e1 = {"ClusterDim": _fp("ClusterDim", [[1, 1]])}
    e2 = {"ClusterDim": _fp("ClusterDim", [[2, 2]])}

    assert cm._group_entry_key(e0) == cm._group_entry_key(e1)
    assert cm._group_entry_key(e0) != cm._group_entry_key(e2)


def test_config_merger_merge_groups_with_nested_list_values() -> None:
    # Reproduces the gfx1250 multi-size merge path (bbs_tn_multi_size_single_kernel):
    # merging two sizes whose Groups dimension entries carry ClusterDim's
    # nested-list values must not crash, and duplicate entries must be deduped.
    e0 = {"ClusterDim": _fp("ClusterDim", [[1, 1]])}
    e0_dup = {"ClusterDim": _fp("ClusterDim", [[1, 1]])}
    e1 = {"ClusterDim": _fp("ClusterDim", [[2, 2]])}

    base = _fp("Groups", [[e0]])
    other = _fp("Groups", [[e0_dup, e1]])

    cm._merge_groups(base, other)

    assert len(base.values[0]) == 2
    assert base.values[0][0] is e0
    assert base.values[0][1] is e1


def test_config_merger_cluster_split_and_do_merge(monkeypatch) -> None:
    p0 = {
        "DepthU": _fp("DepthU", [16]),
        "Groups": _fp("Groups", [[{"MatrixInstruction": _fp("MatrixInstruction", [1])}]]),
    }
    p1 = {
        "DepthU": _fp("DepthU", [32]),
        "Groups": _fp("Groups", [[{"MatrixInstruction": _fp("MatrixInstruction", [2])}]]),
    }
    entries = [_mk_entry((16, 16, 1, 16), p0), _mk_entry((32, 32, 1, 32), p1)]

    monkeypatch.setattr(cm, "count_kernels", lambda params: len(params.get("DepthU", _fp("x", [])).values) * len(params["Groups"].values[0]))
    out = cm.merge_sizes_in_cluster([0, 1], entries, max_kernels=1)
    assert len(out) == 2

    merged_all = cm.do_merge({0: [0], 1: [1]}, entries, max_kernels=1)
    assert len(merged_all) == 2


def test_output_writer_formatters_and_sections(tmp_path: Path) -> None:
    tw = ow.TuningConfigWriter()
    assert tw._format_scalar(True) == "true"
    assert tw._quote_if_string("x") == '"x"'
    assert tw._format_fork_values([1, "a"]) == '[1, "a"]'

    cfg = {
        "GlobalParameters": {"A": 1},
        "BenchmarkProblems": [
            [
                {"OperationType": "GEMM"},
                {
                    "InitialSolutionParameters": "",
                    "BenchmarkCommonParameters": [{"KernelLanguage": "[Assembly]"}],
                    "ForkParameters": {"DepthU": _fp("DepthU", [16]), "Groups": _fp("Groups", [[{"MatrixInstruction": _fp("MatrixInstruction", [1], comment="c")}]])},
                    "BenchmarkJoinParameters": "",
                    "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": "[ 16, 16, 1, 16 ]"}]}, {"BiasTypeArgs": "[S]"}],
                },
            ]
        ],
        "LibraryLogic": {"ScheduleName": '"gfx950"'},
        "#LibraryClient": "",
        "Backend": {"Name": "Ductile", "Config": {"soo": True, "weights": [{"group_0": "[1.0]"}]}},
    }
    out = tmp_path / "a.yaml"
    tw.write(cfg, "# hdr\n", out)
    txt = out.read_text(encoding="utf-8")
    assert "BenchmarkProblems:" in txt
    assert "ForkParameters:" in txt
    assert "weights:" in txt


@pytest.mark.parametrize(
    ("path", "word"),
    [
        (PurePosixPath("/opt/build/tensilelite-client"), "/opt/build/tensilelite-client"),
        (PurePosixPath("/tmp/with space/it's"), "'/tmp/with space/it'\"'\"'s'"),
        (PureWindowsPath("C:/build/tensilelite-client.exe"), "'C:\\build\\tensilelite-client.exe'"),
    ],
)
def test_shell_word_quotes_paths_for_bash(path, word: str) -> None:
    assert ow.shell_word(path) == word


@pytest.mark.skipif(shutil.which("bash") is None, reason="requires bash to execute generated scripts")
@pytest.mark.parametrize("name", ["plain", "with space", "it's", r"C:\build\client.exe"])
def test_shell_word_round_trips_through_bash(name: str) -> None:
    result = subprocess.run(
        ["bash", "-c", f"printf %s {ow.shell_word(name)}"],
        capture_output=True, text=True, check=True,
    )
    assert result.stdout == name


def test_output_writer_scripts_and_orchestrator(tmp_path: Path) -> None:
    run_all = tmp_path / "run_all.sh"
    ow.init_run_all_script(run_all)
    ow.append_run_all(run_all, "x.sh", "1/2")
    assert "./x.sh" in run_all.read_text(encoding="utf-8")

    cfg_log = tmp_path / "Config_X.log"
    ow.write_config_log(cfg_log, "e1", 3, {(16, 16, 1, 16): 2})
    assert "#kernels 3" in cfg_log.read_text(encoding="utf-8")

    hip = tmp_path / "hip"
    hip.mkdir()
    script = tmp_path / "e1.sh"
    client = tmp_path / "build with spaces/tensilelite/client/tensilelite-client"
    ow.write_run_script(script, "e1", hip, client_path=client)
    assert script.is_file()
    script_text = script.read_text(encoding="utf-8")
    assert f"TENSILELITE_CLIENT={ow.shell_word(client.resolve())} " in script_text
    assert "-m tensilelite run" in script_text
    assert "PYTHONPATH" not in script_text
    assert "--prebuilt-client" not in script_text

    writer = ow.EntityOutputWriter(tmp_path / "out", "HHS_NN", hip, write_shell_scripts=False)
    (tmp_path / "out").mkdir(parents=True, exist_ok=True)
    entry = _mk_entry((16, 16, 1, 16), {"DepthU": _fp("DepthU", [16]), "Groups": _fp("Groups", [[{"MatrixInstruction": _fp("MatrixInstruction", [1])}]])})
    config = {
        "GlobalParameters": {"A": 1},
        "BenchmarkProblems": [[{"OperationType": "GEMM"}, {"InitialSolutionParameters": "", "BenchmarkCommonParameters": [], "ForkParameters": entry.fork_params, "BenchmarkJoinParameters": "", "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": "[ 16, 16, 1, 16 ]"}]}]}]],
        "LibraryLogic": {"ScheduleName": '"gfx950"'},
        "Backend": {"Name": "tensile"},
    }
    writer.write_entity_files_only(entry, config, "# h\n", "e1")
    writer.append_aggregate_metadata("e1", entry, progress="1/1")
    assert (tmp_path / "out/e1.yaml").is_file()
    assert (tmp_path / "Config_HHS_NN.log").is_file()


def _section_cfg(dtype="H", epilogues=True, backend="tensile", search_space="heuristic"):
    gt = GemmType.from_tensilelite("N", "N", dtype, dtype, "S" if dtype != "D" else "D")
    return {
        "GemmProblem": GemmConfig(gt, [[16, 16, 1, 16]]),
        "ARCH": "gfx950",
        "CUs": 256,
        "XCC": 8,
        "EPILOGUES": epilogues,
        "backend": backend,
        "search_space": search_space,
        "SIZE_OPTION": 0,
    }


def test_config_sections_generator_paths(monkeypatch) -> None:
    gen = csg.ConfigSectionGenerator(_section_cfg(dtype="H", epilogues=True, backend="tensile", search_space="heuristic"))
    assert gen._is_tf32("X") is True
    assert gen._convert_type("X1") == "B"
    assert gen._calc_iters(16, 16, 1, 16) >= 5

    e = _mk_entry((16, 16, 1, 16), {"Groups": _fp("Groups", [[{"MatrixInstruction": _fp("MatrixInstruction", [1], metadata={"MT": (64, 64), "wave": (2, 2), "GSU": 1, "LSU": 1})}]])})
    cfg = gen.build_config(e, backend="tensile")
    assert "GlobalParameters" in cfg
    assert "BenchmarkProblems" in cfg

    # Ductile path with deterministic cost function inputs.
    gen_ga = csg.ConfigSectionGenerator(_section_cfg(dtype="H", epilogues=True, backend="ductile", search_space="generic"))
    cfg2 = gen_ga.build_config(e, backend="ductile", config_name="x", cms_priority=False, soo=True)
    assert cfg2["Backend"]["Name"] == "Ductile"
    assert "Config" in cfg2["Backend"]
    assert "weights" not in cfg2["Backend"]["Config"]

    # Multiple non-CMS groups should emit weights.
    e2 = _mk_entry(
        (32, 32, 1, 32),
        {
            "Groups": _fp(
                "Groups",
                [[
                    {"MatrixInstruction": _fp("MatrixInstruction", [1], metadata={"MT": (64, 64), "wave": (2, 2), "GSU": 1, "LSU": 1})},
                    {"MatrixInstruction": _fp("MatrixInstruction", [2], metadata={"MT": (128, 64), "wave": (2, 2), "GSU": 2, "LSU": 1})},
                ]],
            )
        },
    )
    cfg3 = gen_ga.build_config(e2, backend="ductile", config_name="x2", cms_priority=False, soo=True)
    assert "weights" in cfg3["Backend"]["Config"]
    assert "# Total #kernels" in gen_ga.generate_comment(10)

    # Invalid validation profile branch.
    bad = _section_cfg(dtype="H", epilogues=True, backend="ductile", search_space="generic")
    bad["DUCTILE_VALIDATION_PROFILE"] = 999
    gen_bad = csg.ConfigSectionGenerator(bad)
    with pytest.raises(ValueError, match="Invalid DUCTILE_VALIDATION_PROFILE"):
        gen_bad._build_ductile(e.fork_params, e.sizes, "x", False, False)


@pytest.mark.parametrize(
    "arch", ["gfx950", "gfx1250-strict", "gfx1250-strict_96cu", "gfx1250-strict_192cu", "gfx942_80cu"]
)
def test_build_config_tags_backend_with_the_unstripped_arch_key(arch: str) -> None:
    # LibraryLogic.ArchitectureName strips CU-partition suffixes (e.g.
    # gfx1250-strict_96cu and _192cu both emit "gfx1250-strict"), so anything
    # needing the real per-partition CU count (geko.optim's TensileLite subprocess
    # env) must read Backend.Arch instead, which must keep the full ARCH key.
    cfg = _section_cfg()
    cfg["ARCH"] = arch
    cfg["CUs"] = HARDWARE_MAP[arch]["CUs"]
    e = _mk_entry((16, 16, 1, 16), {"Groups": _fp("Groups", [[{"MatrixInstruction": _fp("MatrixInstruction", [1], metadata={"MT": (64, 64), "wave": (2, 2), "GSU": 1, "LSU": 1})}]])})
    built = csg.ConfigSectionGenerator(cfg).build_config(e, backend="tensile")
    assert built["Backend"]["Arch"] == arch



def test_gfx942_params_branches(monkeypatch) -> None:
    from geko.config_generator.fork_params import optimization_param as opt_param

    monkeypatch.setattr(opt_param, "load_tensilelite_metadata", lambda: {})
    gt = GemmType.from_tensilelite("N", "T", "H", "H", "S")
    cfg = {
        "ARCH": "gfx942",
        "CUs": 304,
        "XCC": 8,
        "WGMUnit": 8,
        "StreamK": True,
        "CMS": True,
        "GemmProblem": GemmConfig(gt, [[4096, 256, 1, 8192]]),
    }
    p = g942.GFX942Params(cfg)
    params, groups = p.generate_for_size((4096, 256, 1, 8192))
    assert "DepthU" in params
    assert "WorkGroupMapping" in params
    assert "TileProcessingStrategy" in params
    assert len(groups) >= 1

    ga = g942.GFX942GAParams(cfg)
    params_ga, groups_ga = ga.generate_for_size((256, 256, 1, 1024))
    assert "DepthU" in params_ga
    assert "GlobalReadVectorWidthA" in params_ga
    assert len(groups_ga) >= 1


# ---------------------------------------------------------------------------
# MX (Microscaling) config_sections_generator tests
# ---------------------------------------------------------------------------

def _section_cfg_mx(dtype="F4", mx=True, epilogues=True, arch="gfx950"):
    dest = "S" if dtype not in ("D",) else "D"
    gt = GemmType.from_tensilelite("T", "N", dtype, dest, "S")
    return {
        "GemmProblem": GemmConfig(gt, [[16, 16, 1, 16]], mx=mx),
        "ARCH": arch,
        "CUs": 256,
        "XCC": 8,
        "EPILOGUES": epilogues,
        "MX": mx,
        "backend": "ductile",
        "search_space": "generic",
        "SIZE_OPTION": 0,
    }


def test_mx_problem_type_emits_mxblock():
    gen = csg.ConfigSectionGenerator(_section_cfg_mx(dtype="F4", mx=True))
    pt = gen._problem_type
    assert pt.get("MXBlockA") == 32
    assert pt.get("MXBlockB") == 32


def test_mx_problem_type_emits_mxblock_gfx1250():
    gen = csg.ConfigSectionGenerator(_section_cfg_mx(dtype="F4", mx=True, arch="gfx1250"))
    pt = gen._problem_type
    assert pt.get("MXBlockA") == 32
    assert pt.get("MXBlockB") == 32


def test_mx_problem_type_raises_on_unsupported_arch():
    with pytest.raises(ValueError, match="MX is not supported on ARCH 'gfx942'"):
        csg.ConfigSectionGenerator(_section_cfg_mx(dtype="F4", mx=True, arch="gfx942"))


def test_mx_problem_type_no_mxblock_when_disabled():
    gen = csg.ConfigSectionGenerator(_section_cfg_mx(dtype="F8", mx=False))
    pt = gen._problem_type
    assert "MXBlockA" not in pt
    assert "MXBlockB" not in pt


def test_mx_global_params_emit_scale_init():
    gen = csg.ConfigSectionGenerator(_section_cfg_mx(dtype="F8", mx=True))
    gp = gen._global_params_base
    assert gp["DataInitTypeMXSA"] == 3
    assert gp["DataInitTypeMXSB"] == 3
    assert gp["MXScaleFormat"] == 1


def test_non_mx_global_params_no_scale_init():
    gen = csg.ConfigSectionGenerator(_section_cfg_mx(dtype="F8", mx=False))
    gp = gen._global_params_base
    assert "DataInitTypeMXSA" not in gp
    assert "MXScaleFormat" not in gp


def test_mx_bias_type_forced_to_s():
    gen = csg.ConfigSectionGenerator(_section_cfg_mx(dtype="F8", mx=True, epilogues=True))
    bias = gen._resolve_bias_type()
    assert bias == "[S]"


def test_i8_bias_type_is_s_for_float_compute():
    gen = csg.ConfigSectionGenerator(_section_cfg(dtype="I8"))
    assert gen._resolve_bias_type() == "[S]"


def test_i8_bias_type_is_none_for_int_compute():
    cfg = _section_cfg(dtype="I8")
    gt = GemmType.from_tensilelite("N", "N", "I8", "I8", "I")
    cfg["GemmProblem"] = GemmConfig(gt, [[16, 16, 1, 16]])
    gen = csg.ConfigSectionGenerator(cfg)
    assert gen._resolve_bias_type() is None
    assert gen._problem_type["#UseBias"] == "1"
    assert "UseBias" not in gen._problem_type


def test_i8_use_bias_enabled_for_float_compute():
    gen = csg.ConfigSectionGenerator(_section_cfg(dtype="I8"))
    assert gen._problem_type["UseBias"] == "1"
    assert "#UseBias" not in gen._problem_type


@pytest.mark.parametrize("compute", ["S", "I"])
def test_i8_problem_type_has_no_use_scale_ab(compute):
    """Int8 kernels have no UseScaleAB (unlike fp8/bf8), only a naive '8' check would add it."""
    cfg = _section_cfg(dtype="I8")
    gt = GemmType.from_tensilelite("N", "N", "I8", "I8", compute)
    cfg["GemmProblem"] = GemmConfig(gt, [[16, 16, 1, 16]])
    pt = csg.ConfigSectionGenerator(cfg)._problem_type
    assert not any(key.lstrip("#") == "UseScaleAB" for key in pt)


def test_i8_gemm_type_dtype_round_trip():
    gt = GemmType.from_tensilelite("N", "N", "I8", "I8", "I")
    assert (gt.a_type, gt.c_type, gt.compute_type) == ("i8_r", "i8_r", "i32_r")


def test_build_config_backend_carries_arch():
    gen = csg.ConfigSectionGenerator(_section_cfg(dtype="H", backend="ductile", search_space="generic"))
    e = _mk_entry((16, 16, 1, 16), {"Groups": _fp("Groups", [[{"MatrixInstruction": _fp("MatrixInstruction", [1], metadata={"MT": (64, 64), "wave": (2, 2), "GSU": 1, "LSU": 1})}]])})
    cfg = gen.build_config(e, backend="ductile", config_name="x", cms_priority=False, soo=True)
    assert cfg["Backend"]["Arch"] == "gfx950"


def test_mx_f8_problem_type_skips_use_scale_ab():
    """MX F8 should not emit UseScaleAB on gfx1250 (never sets it for MX there)."""
    gen = csg.ConfigSectionGenerator(_section_cfg_mx(dtype="F8", mx=True, arch="gfx1250"))
    pt = gen._problem_type
    assert "UseScaleAB" not in pt


def test_non_mx_f8_problem_type_has_use_scale_ab():
    """Non-MX F8 should emit UseScaleAB: Scalar."""
    gen = csg.ConfigSectionGenerator(_section_cfg_mx(dtype="F8", mx=False))
    pt = gen._problem_type
    assert "UseScaleAB" in pt or any("UseScaleAB" in k for k in pt)


# ---------------------------------------------------------------------------
# Subtile search-space tests
# ---------------------------------------------------------------------------


def test_global_params_rotating_buffer_size_subtile():
    """RotatingBufferSize must be 0 for subtile.

    Subtile's wide MT sweeps can exceed the default 1 GiB rotating buffer
    (e.g. a single BF16 (32768, 192, 1, 65536) tensor is ~4 GiB), which
    otherwise crashes the client with 'Insufficient rotating buffer size'.
    """
    gen = csg.ConfigSectionGenerator(
        _section_cfg(dtype="H", epilogues=True, backend="tensile", search_space="subtile")
    )
    assert gen._global_params_base["RotatingBufferSize"] == 0


@pytest.mark.parametrize("search_space", ["heuristic", "generic"])
def test_global_params_rotating_buffer_size_default(search_space: str):
    gen = csg.ConfigSectionGenerator(
        _section_cfg(dtype="H", epilogues=True, backend="tensile", search_space=search_space)
    )
    assert gen._global_params_base["RotatingBufferSize"] == 1024


def test_get_list_of_mt_max_size_subtile_widens_caps():
    """Subtile uses wider 512x512 MT-area caps than heuristic/generic."""
    assert get_list_of_mt_max_size("subtile") is LIST_OF_MT_MAX_SIZE_SUBTILE
    assert get_list_of_mt_max_size("heuristic") is LIST_OF_MT_MAX_SIZE_DEFAULT
    assert get_list_of_mt_max_size("generic") is LIST_OF_MT_MAX_SIZE_DEFAULT
    assert get_list_of_mt_max_size(None) is LIST_OF_MT_MAX_SIZE_DEFAULT
    for key in ("H", "B", "I8", "X", "X1", "F8", "F8N", "F8B8", "B8F8", "F4"):
        assert LIST_OF_MT_MAX_SIZE_SUBTILE[key] == 512 * 512
        assert LIST_OF_MT_MAX_SIZE_SUBTILE[key] > LIST_OF_MT_MAX_SIZE_DEFAULT[key]
