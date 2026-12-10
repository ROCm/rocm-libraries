# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Regression tests for library-aware header roots and arch-qualified package
isolation (gfx942/kda_chunkwise, gfx950/kda_chunkwise, gfx950/gdn_decode)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

TR = Path(__file__).resolve().parents[1]
if str(TR) not in sys.path:
    sys.path.insert(0, str(TR))
if str(TR / "tools") not in sys.path:
    sys.path.insert(0, str(TR / "tools"))

from tr import env as E  # noqa: E402
from tr import package as P  # noqa: E402
from tr import regen as R  # noqa: E402


def test_gdn_kda_packages_registered_with_distinct_identities():
    p942 = P.select("gfx942_kda_chunkwise")
    p950 = P.select("gfx950_kda_chunkwise")
    pdec = P.select("gfx950_gdn_decode")
    legacy = P.select("transpose")

    assert p942.header_dir == "library/cpp/include/rocke"
    assert p950.header_dir == "library/cpp/include/rocke"
    assert pdec.header_dir == "library/cpp/include/rocke"
    assert legacy.header_dir == "platform/cpp/include/rocke"

    expected_search = (
        "library/cpp/include/rocke",
        "platform/cpp/include/rocke",
    )
    assert p942.header_search_dirs == expected_search
    assert p950.header_search_dirs == expected_search
    assert pdec.header_search_dirs == expected_search
    assert legacy.header_search_dirs == ("platform/cpp/include/rocke",)

    # Identical basenames must resolve to distinct headers, C++ dirs, prefixes,
    # and artifact keys.
    assert p942.header_name("kda_chunkwise") == "instance_gfx942_kda_chunkwise.h"
    assert p950.header_name("kda_chunkwise") == "instance_gfx950_kda_chunkwise.h"
    assert pdec.header_name("gdn_decode") == "instance_gfx950_gdn_decode.h"

    assert p942.cpp_dir == "library/cpp/instances/gfx942"
    assert p950.cpp_dir == "library/cpp/instances/gfx950"
    assert pdec.cpp_dir == "library/cpp/instances/gfx950"
    assert p942.cpp_dir != p950.cpp_dir

    assert p942.c == "rocke_gfx942_kda_"
    assert p950.c == "rocke_gfx950_kda_"
    assert pdec.c == "rocke_gfx950_gdn_decode_"
    assert p942.c != p950.c

    assert p942.artifact_key("kda_chunkwise") == "gfx942_kda_chunkwise"
    assert p942.artifact_key("gfx942_kda_chunkwise") == "gfx942_kda_chunkwise"
    assert p950.artifact_key("kda_chunkwise") == "gfx950_kda_chunkwise"
    assert pdec.artifact_key("gdn_decode") == "gfx950_gdn_decode"
    assert legacy.artifact_key("transpose") == "transpose"

    # Arch-qualified packages must never fall back to bare legacy header names.
    assert p942.header_names("kda_chunkwise") == ("instance_gfx942_kda_chunkwise.h",)
    assert p950.header_names("kda_chunkwise") == ("instance_gfx950_kda_chunkwise.h",)
    assert pdec.header_names("gdn_decode") == ("instance_gfx950_gdn_decode.h",)
    assert "instance_kda_chunkwise.h" not in p942.header_names("kda_chunkwise")
    assert "instance_kda_chunkwise.h" not in p950.header_names("kda_chunkwise")
    assert "helper_rocke.instances.common.kda_chunkwise.h" not in p942.header_names(
        "kda_chunkwise"
    )

    # Reverse header-to-module mapping stays isolated per arch.
    assert p942.header_module("instance_gfx942_kda_chunkwise.h") == "kda_chunkwise"
    assert p942.header_module("instance_gfx950_kda_chunkwise.h") is None
    assert p942.header_module("instance_kda_chunkwise.h") is None
    assert p950.header_module("instance_gfx950_kda_chunkwise.h") == "kda_chunkwise"
    assert p950.header_module("instance_gfx942_kda_chunkwise.h") is None


def test_dual_kda_chunkwise_tree_header_and_target_resolution_isolated(tmp_path: Path):
    lib_inc = tmp_path / "library" / "cpp" / "include" / "rocke"
    plat_inc = tmp_path / "platform" / "cpp" / "include" / "rocke"
    lib_inc.mkdir(parents=True)
    plat_inc.mkdir(parents=True)

    # Even if an ambiguous bare header exists in platform/cpp/include/rocke,
    # neither arch package may pick it up.
    (plat_inc / "instance_kda_chunkwise.h").write_text("/* ambiguous bare */\n")

    p942 = P.select("gfx942_kda_chunkwise")
    p950 = P.select("gfx950_kda_chunkwise")

    assert R._tree_header_for_pkg(str(tmp_path), "kda_chunkwise", p942) is None
    assert R._tree_header_for_pkg(str(tmp_path), "kda_chunkwise", p950) is None

    h942 = lib_inc / "instance_gfx942_kda_chunkwise.h"
    h950 = lib_inc / "instance_gfx950_kda_chunkwise.h"
    h942.write_text("/* 942 */\n")

    assert R._tree_header_for_pkg(str(tmp_path), "kda_chunkwise", p942) == str(h942)
    assert R._tree_header_for_pkg(str(tmp_path), "kda_chunkwise", p950) is None

    # Populate gfx942's .cpp and verify existing_targets sees gfx942 as present
    # while gfx950 remains absent.
    cpp942_dir = tmp_path / "library" / "cpp" / "instances" / "gfx942"
    cpp942_dir.mkdir(parents=True)
    cpp942 = cpp942_dir / "kda_chunkwise.cpp"
    cpp942.write_text("/* 942 cpp */\n")

    present942 = R.existing_targets(
        str(tmp_path), ["kda_chunkwise"], P.support_file, pkg=p942
    )
    assert present942 == [str(cpp942), str(h942)]
    assert (
        R.existing_targets(str(tmp_path), ["kda_chunkwise"], P.support_file, pkg=p950)
        is None
    )

    h950.write_text("/* 950 */\n")
    assert R._tree_header_for_pkg(str(tmp_path), "kda_chunkwise", p950) == str(h950)
    assert R._tree_header_for_pkg(str(tmp_path), "kda_chunkwise", p942) == str(h942)


def test_dual_kda_chunkwise_facts_holes_and_headers_isolated(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("TR_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("TR_HOLES", str(tmp_path / "holes"))

    p942 = P.select("gfx942_kda_chunkwise")
    p950 = P.select("gfx950_kda_chunkwise")
    legacy = P.select("transpose")

    assert E.facts_path("kda_chunkwise", pkg=p942) == str(
        tmp_path / "data" / "facts" / "gfx942_kda_chunkwise.json"
    )
    assert E.facts_path("kda_chunkwise", pkg=p950) == str(
        tmp_path / "data" / "facts" / "gfx950_kda_chunkwise.json"
    )
    assert E.facts_path("transpose", pkg=legacy) == str(
        tmp_path / "data" / "facts" / "transpose.json"
    )

    assert E.module_holes_dir("kda_chunkwise", pkg=p942) == str(
        tmp_path / "holes" / "gfx942_kda_chunkwise"
    )
    assert E.module_holes_dir("kda_chunkwise", pkg=p950) == str(
        tmp_path / "holes" / "gfx950_kda_chunkwise"
    )
    assert E.module_holes_dir("transpose", pkg=legacy) == str(
        tmp_path / "holes" / "transpose"
    )

    assert E.abi_names_path("kda_chunkwise", pkg=p942) == str(
        tmp_path / "data" / "abi" / "gfx942_kda_chunkwise.names.json"
    )
    assert E.abi_names_path("kda_chunkwise", pkg=p950) == str(
        tmp_path / "data" / "abi" / "gfx950_kda_chunkwise.names.json"
    )

    # Headers loader scans both library/cpp/include/rocke and platform/cpp/include/rocke.
    lib_inc = tmp_path / "library" / "cpp" / "include" / "rocke"
    plat_inc = tmp_path / "platform" / "cpp" / "include" / "rocke"
    lib_inc.mkdir(parents=True)
    plat_inc.mkdir(parents=True)
    (lib_inc / "instance_gfx942_kda_chunkwise.h").write_text(
        "int rocke_gfx942_kda_probe(void);\n"
    )
    (plat_inc / "ir.h").write_text("int rocke_ir_probe(void);\n")

    hdrs = E.Headers(str(tmp_path), pkg=p942)
    assert "instance_gfx942_kda_chunkwise.h" in hdrs.paths
    assert "ir.h" in hdrs.paths
    assert "rocke_gfx942_kda_probe" in hdrs.funcs
    assert "rocke_ir_probe" in hdrs.funcs


def test_rsrc_tree_bwd_cxx_discovers_library_headers_and_ir_h_stays_platform_rooted(
    tmp_path: Path,
):
    import rsrc

    # Build minimal rocKE tree with both gfx942 and gfx950 kda_chunkwise files.
    for arch in ("gfx942", "gfx950"):
        kdir = tmp_path / "library" / "kernels" / arch
        kdir.mkdir(parents=True)
        (kdir / "kda_chunkwise.py").write_text("# stub\n")
        cdir = tmp_path / "library" / "cpp" / "instances" / arch
        cdir.mkdir(parents=True)
        (cdir / "kda_chunkwise.cpp").write_text("// stub\n")

    lib_inc = tmp_path / "library" / "cpp" / "include" / "rocke"
    plat_inc = tmp_path / "platform" / "cpp" / "include" / "rocke"
    lib_inc.mkdir(parents=True)
    plat_inc.mkdir(parents=True)
    h942 = lib_inc / "instance_gfx942_kda_chunkwise.h"
    h950 = lib_inc / "instance_gfx950_kda_chunkwise.h"
    ir_h = plat_inc / "ir.h"
    h942.write_text("/* 942 */\n")
    h950.write_text("/* 950 */\n")
    ir_h.write_text("/* platform ir.h */\n")

    p942 = P.select("gfx942_kda_chunkwise")
    p950 = P.select("gfx950_kda_chunkwise")

    t942 = rsrc.Tree(str(tmp_path), pkg=p942)
    t950 = rsrc.Tree(str(tmp_path), pkg=p950)

    assert t942.check() is None
    assert t950.check() is None

    # ir_h MUST stay explicitly rooted under platform/cpp/include/rocke.
    assert t942.ir_h == str(ir_h)
    assert t950.ir_h == str(ir_h)
    assert t942.include_dirs == (str(lib_inc), str(plat_inc))

    cxx942 = t942.bwd_cxx()
    cxx950 = t950.bwd_cxx()

    assert str(h942) in cxx942
    assert (
        str(tmp_path / "library" / "cpp" / "instances" / "gfx942" / "kda_chunkwise.cpp")
        in cxx942
    )
    assert str(h950) not in cxx942
    assert all("gfx950" not in os.path.relpath(p, tmp_path) for p in cxx942)

    assert str(h950) in cxx950
    assert (
        str(tmp_path / "library" / "cpp" / "instances" / "gfx950" / "kda_chunkwise.cpp")
        in cxx950
    )
    assert str(h942) not in cxx950
    assert all("gfx942" not in os.path.relpath(p, tmp_path) for p in cxx950)

    all_h = t942.all_headers()
    assert str(h942) in all_h
    assert str(ir_h) in all_h

    assert rsrc.module_of_cxx(str(h942), ["kda_chunkwise"], pkg=p942) == "kda_chunkwise"
    assert rsrc.module_of_cxx(str(h950), ["kda_chunkwise"], pkg=p942) is None
    assert rsrc.module_of_cxx(str(h950), ["kda_chunkwise"], pkg=p950) == "kda_chunkwise"
    assert rsrc.module_of_cxx(str(h942), ["kda_chunkwise"], pkg=p950) is None
