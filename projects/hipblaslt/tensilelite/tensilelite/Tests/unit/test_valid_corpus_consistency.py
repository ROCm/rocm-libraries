# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Hermetic unit tests for ``tensilelite.logic.valid_corpus_consistency``.

Everything here builds its own tiny corpus under ``tmp_path`` -- no dependency
on the real ``Logic/asm_full`` checkout. ``TensileLogic --check-all`` runs
``check_corpus_invariants`` against that checkout in every kernel-generating
build; these tests pin what it checks. This is new logic being pinned,
not existing behavior being characterized, so plain asserts are used rather
than snapshots.
"""

import sys
import types

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def _install_rocisa_stub(monkeypatch):
    # When the rocisa C-extension is not importable (e.g. CI lint job), install
    # a minimal fixture-scoped stub so this module does not pollute sys.modules
    # for the rest of the pytest session.
    try:  # pragma: no cover - environment-dependent
        from rocisa import rocIsa  # noqa: F401
        return
    except ImportError:  # pragma: no cover
        _rocisa_stub = types.ModuleType("rocisa")

        class _RocIsaInstanceStub:  # noqa: D401 - test helper
            @staticmethod
            def getData():
                return {}

        class _RocIsaStub:  # noqa: D401 - test helper
            @staticmethod
            def getInstance():
                return _RocIsaInstanceStub()

        _rocisa_stub.rocIsa = _RocIsaStub
        monkeypatch.setitem(sys.modules, "rocisa", _rocisa_stub)


def _stub_rocroller_family(name):
    return name.startswith("RR_GEMM_")


@pytest.fixture
def vcc(monkeypatch):
    _install_rocisa_stub(monkeypatch)
    from tensilelite.logic import valid_corpus_consistency

    # The rocRoller family is read from the bundled kernels; the stub keeps the
    # macrotile tests independent of which kernels are checked in.
    monkeypatch.setattr(
        valid_corpus_consistency, "_isRocRollerMXCapture", _stub_rocroller_family
    )
    return valid_corpus_consistency


def _all_yaml(root: Path):
    return sorted(root.rglob("*.yaml"))


# ===========================================================================
# Shared helpers
# ===========================================================================

def _write_header_yaml(path, *, schedule="schedule", gfx="gfx942", devices="Device 74a0"):
    """A minimal logic YAML: just enough header lines for read_device_names /
    load_logic_schedule_name / load_logic_gfx_arch to find what they need."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "- MinimumRequiredVersion: 4.33.0",
                f"- {schedule}",
                f"- {gfx}",
                f"- [{devices}]",
                "",
            ]
        )
    )
    return path


def _write_header_yaml_no_device_names(path, *, schedule="schedule", gfx="gfx942"):
    """A structurally valid header that simply omits the DeviceNames item --
    an unmet precondition, not a parse failure; distinct from a genuinely
    unparseable file (see test_read_device_names_returns_none_for_unparseable_content)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "- MinimumRequiredVersion: 4.33.0",
                f"- {schedule}",
                f"- {gfx}",
                "",
            ]
        )
    )
    return path


def _write_multiline_header_yaml(path, *, schedule="schedule", gfx="gfx942", device_lines=("Device 0050,", "    Device 740c")):
    """A DeviceNames header that wraps onto multiple physical lines, the way
    the real aldebaran corpus files do. A regex line-scan limited to a single
    line silently drops these; the event-based YAML parser must not."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "- MinimumRequiredVersion: 4.33.0",
        f"- {schedule}",
        f"- {gfx}",
        f"- [{device_lines[0]}",
    ]
    lines.extend(f"    {line}" for line in device_lines[1:-1])
    lines.append(f"    {device_lines[-1]}]")
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_mapping_form_header_yaml(path, *, schedule="schedule", gfx="gfx942", devices="Device 74a0"):
    """A logic YAML in the whole-file mapping dialect used by e.g. Origami
    (every header field, including ``DeviceNames``, is a top-level mapping
    key), as opposed to the positional-list-of-sequence-items form
    ``_write_header_yaml`` produces. Mirrors a real Origami file's header
    (``MinimumRequiredVersion``/``ScheduleName``/``ArchitectureName``/
    ``DeviceNames`` all as mapping keys) rather than mixing a top-level
    sequence with a top-level mapping key, which is not valid YAML. See
    #11442."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "MinimumRequiredVersion: 4.33.0",
                f"ScheduleName: {schedule}",
                f"ArchitectureName: {gfx}",
                f"DeviceNames: [{devices}]",
                "",
            ]
        )
    )
    return path


def _write_cu_variant_header_yaml(path, *, schedule="schedule", gfx="gfx942", cu_count=20, devices="Device 74a0"):
    """A CU-limited SKU's header: the positional dialect nests CUCount inside
    the same sequence item as the gfx arch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "- MinimumRequiredVersion: 4.33.0",
                f"- {schedule}",
                f"- {{Architecture: {gfx}, CUCount: {cu_count}}}",
                f"- [{devices}]",
                "",
            ]
        )
    )
    return path


def test_read_device_names_parses_header_line(tmp_path, vcc):
    f = _write_header_yaml(tmp_path / "a.yaml", devices="Device 74a0, Device 74a1")
    assert vcc.read_device_names(f) == ("74a0", "74a1")


def test_read_device_names_parses_mapping_form_header_line(tmp_path, vcc):
    # Origami and similar logic files write DeviceNames as a mapping
    # (``DeviceNames: [Device ...]``) rather than the positional list form;
    # both dialects must parse to the same result. See #11442.
    f = _write_mapping_form_header_yaml(tmp_path / "a.yaml", devices="Device 74a0, Device 74a1")
    assert vcc.read_device_names(f) == ("74a0", "74a1")


def test_read_device_names_parses_a_multiline_device_list(tmp_path, vcc):
    # The real, checked-in aldebaran corpus wraps DeviceNames onto a second
    # physical line; a single-line regex scan would silently miss these.
    f = _write_multiline_header_yaml(
        tmp_path / "a.yaml",
        device_lines=("Device 0050,", "Device 0051,", "Device 740c"),
    )
    assert vcc.read_device_names(f) == ("0050", "0051", "740c")


def test_read_device_names_returns_empty_tuple_when_field_absent(tmp_path, vcc):
    # A structurally valid header missing the DeviceNames field is a distinct,
    # comparable value (empty tuple) -- not dropped from sibling comparison
    # the way an unreadable file is.
    f = _write_header_yaml_no_device_names(tmp_path / "a.yaml")
    assert vcc.read_device_names(f) == ()


def test_read_device_names_returns_none_for_unparseable_content(tmp_path, vcc):
    f = tmp_path / "a.yaml"
    f.write_text("not a logic header at all\n")
    assert vcc.read_device_names(f) is None


def test_read_device_names_returns_none_for_missing_file(tmp_path, vcc):
    assert vcc.read_device_names(tmp_path / "does_not_exist.yaml") is None


# ===========================================================================
# _resolve_corpus_root / ancestor-root invocation
#
# ``TensileLogic``'s own ``LogicPath`` CLI argument does not, in the default
# CMake-driven build, point at the ``asm_full`` corpus root directly -- it
# defaults (via ``HIPBLASLT_LIBLOGIC_PATH``) to the whole ``library/`` tree,
# several directories above the real corpus. Every finder must still work
# when called with that higher ancestor, not just with the corpus root
# itself (which is all the other tests in this file exercise).
# ===========================================================================

def test_resolve_corpus_root_returns_input_unchanged_when_already_asm_full(tmp_path, vcc):
    asm_full = tmp_path / "asm_full"
    asm_full.mkdir()
    assert vcc._resolve_corpus_root(asm_full) == asm_full


def test_resolve_corpus_root_finds_a_nested_asm_full_directory(tmp_path, vcc):
    # Mirrors HIPBLASLT_LIBLOGIC_PATH's default: LogicPath is `library`, and
    # the real corpus is nested several directories below it.
    library = tmp_path / "library"
    asm_full = library / "src" / "amd_detail" / "rocblaslt" / "src" / "Tensile" / "Logic" / "asm_full"
    asm_full.mkdir(parents=True)
    assert vcc._resolve_corpus_root(library) == asm_full


def test_resolve_corpus_root_falls_back_to_input_when_no_asm_full_exists(tmp_path, vcc):
    # Hermetic tmp_path fixtures (as used throughout this file) build a
    # synthetic corpus directly under tmp_path, with no `asm_full` directory
    # anywhere -- resolution must be a no-op rather than raising or finding a
    # false match.
    (tmp_path / "aldebaran" / "gfx950").mkdir(parents=True)
    assert vcc._resolve_corpus_root(tmp_path) == tmp_path


def test_resolve_corpus_root_skips_a_non_directory_asm_full_match(tmp_path, vcc):
    # A stray *file* named "asm_full" (e.g. a leftover build artifact) must
    # not be mistaken for the real corpus directory -- rglob() matches it by
    # name, but the is_dir() check must reject it and keep looking, falling
    # back to the input if nothing else matches.
    (tmp_path / "aldebaran" / "asm_full").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "aldebaran" / "asm_full").write_text("n/a")
    assert vcc._resolve_corpus_root(tmp_path) == tmp_path


def test_sibling_device_names_violations_identical_via_ancestor_or_direct_corpus_root(tmp_path, vcc):
    asm_full = tmp_path / "library" / "src" / "amd_detail" / "rocblaslt" / "src" / "Tensile" / "Logic" / "asm_full"
    _write_header_yaml(
        asm_full / "aldebaran" / "gfx950" / "Equality" / "logic.yaml",
        devices="Device 75a0",
    )
    _write_header_yaml(
        asm_full / "aldebaran" / "gfx950" / "GridBased" / "logic.yaml",
        devices="Device 75a3",
    )
    direct = vcc.find_sibling_device_names_violations(_all_yaml(asm_full), asm_full)
    via_ancestor = vcc.find_sibling_device_names_violations(
        _all_yaml(asm_full), tmp_path / "library"
    )
    assert len(direct) == 1
    assert direct == via_ancestor


# ===========================================================================
# find_sibling_device_names_violations
# ===========================================================================

def test_sibling_device_names_clean_when_consistent(tmp_path, vcc):
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "Equality" / "logic.yaml",
        devices="Device 75a0",
    )
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "GridBased" / "logic.yaml",
        devices="Device 75a0",
    )
    assert vcc.find_sibling_device_names_violations(_all_yaml(tmp_path), tmp_path) == []


def test_sibling_device_names_flags_mismatched_siblings(tmp_path, vcc):
    # Same basename ("logic.yaml"), same arch tree, divergent DeviceNames --
    # exactly the shape of https://github.com/ROCm/rocm-libraries/issues/11397.
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "Equality" / "logic.yaml",
        devices="Device 75a0",
    )
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "GridBased" / "logic.yaml",
        devices="Device 75a0, Device 75a3",
    )
    violations = vcc.find_sibling_device_names_violations(_all_yaml(tmp_path), tmp_path)
    assert len(violations) == 1
    assert "logic.yaml" in violations[0]
    assert "aldebaran/gfx950" in violations[0]


def test_sibling_device_names_flags_mismatch_against_a_mapping_form_sibling(tmp_path, vcc):
    # The exact shape #11442 found and fixed: one sibling in the positional
    # list dialect, the other (e.g. an Origami file) in the mapping dialect.
    # Before the regex matched both, the mapping-form file's DeviceNames read
    # as None, so this divergence was silently skipped rather than flagged.
    _write_header_yaml(
        tmp_path / "gfx1250" / "gfx1250" / "Equality" / "logic.yaml",
        devices="Device 73f0, Device 0073, Device 75c1",
    )
    _write_mapping_form_header_yaml(
        tmp_path / "gfx1250" / "gfx1250" / "Origami" / "logic.yaml",
        devices="Device 73f0",
    )
    violations = vcc.find_sibling_device_names_violations(_all_yaml(tmp_path), tmp_path)
    assert len(violations) == 1
    assert "logic.yaml" in violations[0]


def test_sibling_device_names_flags_mismatch_against_a_multiline_sibling(tmp_path, vcc):
    # A real, present-day corpus shape: one sibling's DeviceNames wraps onto
    # a second physical line. Before load_logic_device_names() replaced the
    # 8-line single-line regex scan, this file's DeviceNames read as None and
    # the divergence went unnoticed.
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx90a" / "Equality" / "logic.yaml",
        gfx="gfx90a",
        devices="Device 0050",
    )
    _write_multiline_header_yaml(
        tmp_path / "aldebaran" / "gfx90a" / "GridBased" / "logic.yaml",
        gfx="gfx90a",
        device_lines=("Device 0050,", "Device 0051"),
    )
    violations = vcc.find_sibling_device_names_violations(_all_yaml(tmp_path), tmp_path)
    assert len(violations) == 1


def test_sibling_device_names_flags_a_missing_device_names_field_against_a_declared_sibling(tmp_path, vcc):
    # A sibling with a structurally valid header but no DeviceNames field at
    # all must not be silently dropped -- it's a distinct, comparable ()
    # value, so it diverges from a sibling that does declare device names.
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "Equality" / "logic.yaml",
        devices="Device 75a0",
    )
    _write_header_yaml_no_device_names(
        tmp_path / "aldebaran" / "gfx950" / "GridBased" / "logic.yaml",
    )
    violations = vcc.find_sibling_device_names_violations(_all_yaml(tmp_path), tmp_path)
    assert len(violations) == 1


def test_sibling_device_names_checks_a_direct_gfx_named_layout(tmp_path, vcc):
    # The real, checked-in corpus shape for e.g. gfx1201/navi31/gfx1200: the
    # top-level directory *is* the gfx arch itself (no separate codename
    # directory above it), with category directories directly beneath it.
    # A directory-depth-based walker that assumes a codename directory
    # always sits above the arch directory misses this shape entirely.
    _write_header_yaml(
        tmp_path / "gfx1201" / "Equality" / "logic.yaml",
        schedule="gfx1201", gfx="gfx1201", devices="Device 1111",
    )
    _write_header_yaml(
        tmp_path / "gfx1201" / "GridBased" / "logic.yaml",
        schedule="gfx1201", gfx="gfx1201", devices="Device 2222",
    )
    violations = vcc.find_sibling_device_names_violations(_all_yaml(tmp_path), tmp_path)
    assert len(violations) == 1
    assert "logic.yaml" in violations[0]


def test_sibling_device_names_ignores_different_basenames(tmp_path, vcc):
    # Different basenames in the same arch dir may legitimately declare
    # different DeviceNames; only same-basename siblings are compared.
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "Equality" / "a.yaml",
        devices="Device 75a0",
    )
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "Equality" / "b.yaml",
        devices="Device 75a3",
    )
    assert vcc.find_sibling_device_names_violations(_all_yaml(tmp_path), tmp_path) == []


def test_sibling_device_names_does_not_merge_different_cu_variants(tmp_path, vcc):
    # A CU-limited SKU (e.g. gfx942 @ 20 CUs) legitimately supports a
    # different device subset than the full chip -- these must not be
    # compared against each other just because they share a bare gfx arch.
    _write_header_yaml(
        tmp_path / "aquavanjaram" / "gfx942" / "Equality" / "logic.yaml",
        schedule="aquavanjaram", gfx="gfx942", devices="Device 74a0, Device 74a1",
    )
    _write_cu_variant_header_yaml(
        tmp_path / "aquavanjaram" / "gfx942_20cu" / "Equality" / "logic.yaml",
        schedule="aquavanjaram", gfx="gfx942", cu_count=20, devices="Device 74a2",
    )
    assert vcc.find_sibling_device_names_violations(_all_yaml(tmp_path), tmp_path) == []


def test_sibling_device_names_does_not_merge_chip_id_directory_variants(tmp_path, vcc):
    # The real, checked-in gfx950 corpus: a chip-ID-specific directory
    # (gfx950_id75a3) sits alongside the default gfx950 tree, and both
    # declare *identical* ScheduleName/ArchitectureName headers (the header
    # carries no chip-ID information at all -- valid_chip_id.py's placement
    # rules are what distinguish them). These must not be compared against
    # each other even though (schedule, arch, CUCount) alone would collide.
    _write_header_yaml(
        tmp_path / "gfx950" / "gfx950" / "Equality" / "logic.yaml",
        schedule="gfx950", gfx="gfx950", devices="Device 75a0",
    )
    _write_header_yaml(
        tmp_path / "gfx950" / "gfx950_id75a3" / "Equality" / "logic.yaml",
        schedule="gfx950", gfx="gfx950", devices="Device 75a2, Device 75a3",
    )
    assert vcc.find_sibling_device_names_violations(_all_yaml(tmp_path), tmp_path) == []


def test_sibling_device_names_still_flags_true_divergence_within_a_chip_id_variant(tmp_path, vcc):
    _write_header_yaml(
        tmp_path / "gfx950" / "gfx950_id75a3" / "Equality" / "logic.yaml",
        schedule="gfx950", gfx="gfx950", devices="Device 75a3",
    )
    _write_header_yaml(
        tmp_path / "gfx950" / "gfx950_id75a3" / "GridBased" / "logic.yaml",
        schedule="gfx950", gfx="gfx950", devices="Device 75a3, Device 75a2",
    )
    violations = vcc.find_sibling_device_names_violations(_all_yaml(tmp_path), tmp_path)
    assert len(violations) == 1


def test_sibling_device_names_tolerates_a_malformed_unhashable_header(tmp_path, vcc):
    # Two real, checked-in hipBLASLt files put a {Architecture, CUCount}
    # mapping in the ScheduleName slot instead of a plain codename string --
    # a pre-existing corpus data quirk unrelated to this check. It must not
    # crash the whole comparison; the malformed file becomes its own
    # singleton group (no sibling has the same malformed key) rather than
    # raising on an unhashable dict.
    malformed = tmp_path / "aquavanjaram" / "gfx942_152cu" / "GridBased" / "logic.yaml"
    malformed.parent.mkdir(parents=True, exist_ok=True)
    malformed.write_text(
        "\n".join(
            [
                "- {MinimumRequiredVersion: 5.0.0}",
                "- {Architecture: gfx942, CUCount: 152}",
                "- gfx942",
                "- [Device 0049]",
                "",
            ]
        )
    )
    _write_header_yaml(
        tmp_path / "aquavanjaram" / "gfx942_152cu" / "Equality" / "logic.yaml",
        schedule="aquavanjaram", gfx="gfx942", devices="Device 0049",
    )
    violations = vcc.find_sibling_device_names_violations(_all_yaml(tmp_path), tmp_path)
    assert violations == []


def test_sibling_device_names_flags_mismatched_cu_variant_siblings(tmp_path, vcc):
    # Two files that do share the same (schedule, arch, CUCount) tree must
    # still be compared against each other.
    _write_cu_variant_header_yaml(
        tmp_path / "aquavanjaram" / "gfx942_20cu" / "Equality" / "logic.yaml",
        schedule="aquavanjaram", gfx="gfx942", cu_count=20, devices="Device 74a2",
    )
    _write_cu_variant_header_yaml(
        tmp_path / "aquavanjaram" / "gfx942_20cu" / "GridBased" / "logic.yaml",
        schedule="aquavanjaram", gfx="gfx942", cu_count=20, devices="Device 74a3",
    )
    violations = vcc.find_sibling_device_names_violations(_all_yaml(tmp_path), tmp_path)
    assert len(violations) == 1


def test_sibling_device_names_skips_a_file_that_is_entirely_unparseable(tmp_path, vcc):
    # A same-basename sibling that read_device_names() can't parse at all
    # (e.g. a malformed or unusually-shaped header) must be skipped rather
    # than treated as an empty-tuple DeviceNames that would falsely diverge
    # from every real sibling. Distinct from
    # test_sibling_device_names_flags_a_missing_device_names_field_against_a_declared_sibling,
    # where the header itself is valid but simply omits DeviceNames.
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "Equality" / "logic.yaml",
        devices="Device 75a0",
    )
    unparseable = tmp_path / "aldebaran" / "gfx950" / "GridBased" / "logic.yaml"
    unparseable.parent.mkdir(parents=True, exist_ok=True)
    unparseable.write_text("not a logic header at all\n")
    assert vcc.find_sibling_device_names_violations(_all_yaml(tmp_path), tmp_path) == []


def test_sibling_device_names_respects_a_caller_supplied_file_subset(tmp_path, vcc):
    # This is how logic/run.py scopes the check to a requested --architecture: the
    # caller passes only the files it already selected, not a fresh
    # unfiltered walk of logic_root. A divergent pair that both live outside
    # that subset must not be reported.
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "Equality" / "logic.yaml",
        devices="Device 75a0",
    )
    divergent_sibling = _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "GridBased" / "logic.yaml",
        devices="Device 75a3",
    )
    only_one_side = [
        f for f in _all_yaml(tmp_path) if f != divergent_sibling
    ]
    assert vcc.find_sibling_device_names_violations(only_one_side, tmp_path) == []


# ===========================================================================
# find_chip_id_arch_lock_violations
#
# Not wired into check_corpus_invariants() / TensileLogic --check-all -- see
# that function's docstring. Exercised directly here, and over the whole
# architecture registry in test_PlaceholderMerge.py, as a source-policy assertion.
# ===========================================================================

def test_chip_id_arch_lock_clean_for_real_predicate(tmp_path, vcc):
    # gfx950 and gfx942 (chip-ID-aware) and gfx90a (not) all match the real,
    # unpatched supportsChipIdPredicate -- no violations.
    f1 = _write_header_yaml(tmp_path / "aldebaran" / "gfx950" / "Equality" / "a.yaml", gfx="gfx950")
    f2 = _write_header_yaml(tmp_path / "aquavanjaram" / "gfx942" / "Equality" / "a.yaml", gfx="gfx942")
    f3 = _write_header_yaml(tmp_path / "aldebaran" / "gfx90a" / "Equality" / "a.yaml", gfx="gfx90a")
    assert vcc.find_chip_id_arch_lock_violations([f1, f2, f3]) == []


def test_chip_id_arch_lock_flags_a_newly_gated_architecture(tmp_path, vcc, monkeypatch):
    # Simulate a registry edit that makes an architecture outside gfx942/gfx950
    # report chip-ID awareness without the corresponding re-audit -- the lock
    # must catch it even though no real logic file changed.
    f = _write_header_yaml(tmp_path / "codename" / "gfx1200" / "Equality" / "a.yaml", gfx="gfx1200")
    import tensilelite.Common.Architectures as arch_mod

    monkeypatch.setattr(arch_mod, "supportsChipIdPredicate", lambda gfx: gfx == "gfx1200")
    violations = vcc.find_chip_id_arch_lock_violations([f])
    assert len(violations) == 1
    assert "gfx1200" in violations[0]
    assert "expected=False" in violations[0]


@pytest.mark.parametrize("gfx", ["gfx942", "gfx950"])
def test_chip_id_arch_lock_flags_gated_arch_losing_its_gate(tmp_path, vcc, monkeypatch, gfx):
    # The lock is symmetric: a gated arch silently losing chip-ID awareness is
    # just as much a violation as another arch silently gaining it.
    f = _write_header_yaml(tmp_path / "codename" / gfx / "Equality" / "a.yaml", gfx=gfx)
    import tensilelite.Common.Architectures as arch_mod

    monkeypatch.setattr(arch_mod, "supportsChipIdPredicate", lambda gfx: False)
    violations = vcc.find_chip_id_arch_lock_violations([f])
    assert len(violations) == 1
    assert gfx in violations[0]
    assert "expected=True" in violations[0]


def test_chip_id_arch_lock_dedupes_repeated_archs(tmp_path, vcc):
    # Many files declare the same arch (e.g. every gfx950 logic file); the
    # lock is a property of the arch, so it must only be reported once even
    # though a real corpus has far more than one file per arch.
    f1 = _write_header_yaml(tmp_path / "aldebaran" / "gfx950" / "Equality" / "a.yaml", gfx="gfx950")
    f2 = _write_header_yaml(tmp_path / "aldebaran" / "gfx950" / "GridBased" / "a.yaml", gfx="gfx950")
    assert vcc.find_chip_id_arch_lock_violations([f1, f2]) == []


# ===========================================================================
# find_range_sibling_violations
# ===========================================================================

_PLAIN_BF16_TN = {
    "OperationType": "GEMM",
    "DataType": "b",
    "DestDataType": "b",
    "ComputeDataType": "s",
    "HighPrecisionAccumulate": True,
    "TransposeA": True,
    "TransposeB": False,
    "UseBeta": True,
    "Batched": True,
}

# Defaults a logic regeneration may write out explicitly without changing any value.
_EXPLICIT_DEFAULTS = {
    "UseGateResidual": False,
    "FusedA2A": "Disabled",
    "isMixMode": False,
    "MetadataLayout": 0,
    "GateResidualDataTypeList": [],
    "SetConstStrideGate": [],
}


@pytest.fixture
def problem_type_vcc(vcc):
    # The Range check fills ProblemType defaults through TensileLite itself,
    # which needs the real rocisa rather than the stub `vcc` may install.
    pytest.importorskip("rocisa.enum")
    return vcc


def _write_logic_yaml(
    path, *, problemType, libraryType, cuCount=256, devices=("Device 75a0",), perfMetric=None
):
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "MinimumRequiredVersion": "5.0.0",
        "ScheduleName": "gfx950",
        "ArchitectureName": "gfx950",
        "CUCount": cuCount,
        "DeviceNames": list(devices),
        "ProblemType": problemType,
        "Solutions": [],
    }
    # Shipped mapping-form files write PerfMetric after Solutions.
    if perfMetric is not None:
        doc["PerfMetric"] = perfMetric
    doc["LibraryType"] = libraryType
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def _range_pair(root, *, rangeType=None, equalityType=None, **equalityHeader):
    tree = root / "gfx950" / "gfx950"
    name = "gfx950_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml"
    rangeFile = _write_logic_yaml(
        tree / "Range" / name, problemType=rangeType or _PLAIN_BF16_TN, libraryType="Range"
    )
    equalityFile = _write_logic_yaml(
        tree / "Equality" / name,
        problemType=equalityType or _PLAIN_BF16_TN,
        libraryType="Equality",
        **equalityHeader,
    )
    return rangeFile, equalityFile


def test_range_sibling_with_matching_placeholder_is_clean(tmp_path, problem_type_vcc):
    files = list(_range_pair(tmp_path))
    assert problem_type_vcc.find_range_sibling_violations(files, tmp_path) == []


def test_range_sibling_ignores_a_default_perf_metric_written_out(tmp_path, problem_type_vcc):
    files = list(_range_pair(tmp_path, perfMetric="DeviceEfficiency"))
    assert problem_type_vcc.find_range_sibling_violations(files, tmp_path) == []


def test_range_sibling_ignores_defaults_written_out_explicitly(tmp_path, problem_type_vcc):
    # The Equality file spells out defaults the Range file leaves implicit;
    # nothing either file means is different.
    files = list(_range_pair(tmp_path, equalityType={**_PLAIN_BF16_TN, **_EXPLICIT_DEFAULTS}))
    assert problem_type_vcc.find_range_sibling_violations(files, tmp_path) == []


def test_range_sibling_flags_a_different_problem_type(tmp_path, problem_type_vcc):
    files = list(_range_pair(tmp_path, rangeType={**_PLAIN_BF16_TN, "UseBias": 1}))
    violations = problem_type_vcc.find_range_sibling_violations(files, tmp_path)
    assert len(violations) == 1
    assert "Range logic diverges from its Equality sibling" in violations[0]
    assert "ProblemType.UseBias" in violations[0]


@pytest.mark.parametrize(
    "header,field",
    [
        ({"cuCount": None}, "CUCount"),
        ({"devices": ("Device 75a0", "Device 75a3")}, "DeviceNames"),
        # A PerfMetric other than DeviceEfficiency is part of the placeholder name.
        ({"perfMetric": "CUEfficiency"}, "PerfMetric"),
    ],
)
def test_range_sibling_flags_a_different_header(tmp_path, problem_type_vcc, header, field):
    files = list(_range_pair(tmp_path, **header))
    violations = problem_type_vcc.find_range_sibling_violations(files, tmp_path)
    assert len(violations) == 1
    assert f"{field}:" in violations[0]


def test_range_sibling_flags_the_same_devices_in_another_order(tmp_path, problem_type_vcc):
    # MasterSolutionLibrary.hardware joins DeviceNames in file order into the
    # _ID placeholder suffix, so reordering them names a different placeholder.
    tree = tmp_path / "gfx950" / "gfx950"
    name = "gfx950_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml"
    files = [
        _write_logic_yaml(
            tree / "Range" / name,
            problemType=_PLAIN_BF16_TN,
            libraryType="Range",
            devices=("Device 75a0", "Device 75a3"),
        ),
        _write_logic_yaml(
            tree / "Equality" / name,
            problemType=_PLAIN_BF16_TN,
            libraryType="Equality",
            devices=("Device 75a3", "Device 75a0"),
        ),
    ]
    violations = problem_type_vcc.find_range_sibling_violations(files, tmp_path)
    assert len(violations) == 1
    assert "DeviceNames:" in violations[0]


def test_range_file_without_an_equality_sibling_is_not_compared(tmp_path, problem_type_vcc):
    rangeFile, _ = _range_pair(tmp_path, rangeType={**_PLAIN_BF16_TN, "UseBias": 1})
    assert problem_type_vcc.find_range_sibling_violations([rangeFile], tmp_path) == []


def test_non_range_siblings_are_not_held_to_the_placeholder_rule(tmp_path, problem_type_vcc):
    # Same-basename Equality / GridBased / Origami files diverge in the shipped
    # corpus; only Range files are held to their Equality sibling.
    tree = tmp_path / "gfx950" / "gfx950"
    name = "gfx950_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml"
    files = [
        _write_logic_yaml(tree / "Equality" / name, problemType=_PLAIN_BF16_TN, libraryType="Equality"),
        _write_logic_yaml(
            tree / "Origami" / name, problemType=_PLAIN_BF16_TN, libraryType="Origami", cuCount=None
        ),
    ]
    assert problem_type_vcc.find_range_sibling_violations(files, tmp_path) == []


def test_check_corpus_invariants_includes_the_range_sibling_check(tmp_path, problem_type_vcc):
    _range_pair(tmp_path, rangeType={**_PLAIN_BF16_TN, "UseBias": 1})
    violations = problem_type_vcc.check_corpus_invariants(tmp_path)
    assert any("Range logic diverges from its Equality sibling" in v for v in violations)


# ===========================================================================
# check_corpus_invariants
# ===========================================================================

def test_check_corpus_invariants_reports_the_sibling_finders_violations(tmp_path, vcc):
    # What check_corpus_invariants() aggregates, planted in a tmp corpus.
    # (find_chip_id_arch_lock_violations is deliberately not part of it --
    # see check_corpus_invariants()'s docstring.)
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "Equality" / "logic.yaml",
        devices="Device 75a0",
    )
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "GridBased" / "logic.yaml",
        devices="Device 75a3",
    )

    violations = vcc.check_corpus_invariants(tmp_path)
    assert any("Divergent sibling DeviceNames" in v for v in violations)


def test_check_corpus_invariants_respects_a_caller_supplied_file_subset(tmp_path, vcc):
    # Mirrors logic/run.py's usage: only the already --architecture-filtered files
    # are compared, not a fresh unfiltered walk of logic_root.
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "Equality" / "logic.yaml",
        devices="Device 75a0",
    )
    _write_header_yaml(
        tmp_path / "aldebaran" / "gfx950" / "GridBased" / "logic.yaml",
        devices="Device 75a3",
    )
    _write_header_yaml(tmp_path / "aquavanjaram" / "gfx942" / "Equality" / "a.yaml", gfx="gfx942")
    gfx942_only = [tmp_path / "aquavanjaram" / "gfx942" / "Equality" / "a.yaml"]
    assert vcc.check_corpus_invariants(tmp_path, files=gfx942_only) == []


def test_check_corpus_invariants_empty_for_a_clean_corpus(tmp_path, vcc):
    _write_header_yaml(tmp_path / "aquavanjaram" / "gfx942" / "Equality" / "a.yaml")
    _write_header_yaml(
        tmp_path / vcc.GFX1250_STRICT / "Equality" / "logic.yaml",
        schedule=vcc.GFX1250_STRICT, gfx=vcc.GFX1250_STRICT,
    )
    assert vcc.check_corpus_invariants(tmp_path) == []


def test_check_corpus_invariants_returns_empty_for_a_single_file_path(tmp_path, vcc):
    # LogicPath may be an individual .yaml file rather than a directory --
    # these checks need whole-corpus visibility, so they're inapplicable
    # rather than raising.
    f = _write_header_yaml(tmp_path / "solo.yaml")
    assert vcc.check_corpus_invariants(f) == []


def test_report_corpus_invariant_violations_writes_to_stderr(vcc, capsys):
    vcc.report_corpus_invariant_violations(["something went wrong"])
    err = capsys.readouterr().err
    assert "Error: something went wrong" in err


# ===========================================================================
# Tree identity (_arch_variant_key / _chip_id_dir_suffix)
# ===========================================================================

def test_chip_id_suffix_is_none_when_the_file_declares_no_arch(tmp_path, vcc):
    # The arch comes from the file's own header and may be missing. Without a
    # name to match, no ancestor can be recognized as either the default tree
    # or a variant of it -- and an empty name would otherwise prefix-match a
    # directory called "_id75a3", or every ancestor at once.
    p = tmp_path / "gfx950_id75a3" / "Equality" / "logic.yaml"
    assert vcc._chip_id_dir_suffix(p, "") is None
    assert vcc._chip_id_dir_suffix(p, None) is None


def test_an_unreadable_file_groups_with_others_that_are_unreadable(tmp_path, vcc):
    # The key is read from the file, which may not be readable at all: the
    # corpus is whatever the caller globbed, and a file can vanish between the
    # glob and the read. A raised OSError here would abort the whole corpus
    # check over one file, so each field falls back to None instead, leaving
    # the file in a group of its own kind rather than merged into a real tree.
    missing = tmp_path / "gone" / "logic.yaml"

    key = vcc._arch_variant_key(missing)

    assert key == vcc._arch_variant_key(tmp_path / "also_gone" / "logic.yaml")
    real = _write_header_yaml(tmp_path / "aquavanjaram" / "gfx942" / "a.yaml")
    assert key != vcc._arch_variant_key(real)


def test_an_unreadable_file_does_not_fail_the_corpus_check(tmp_path, vcc):
    # The aggregate is what callers run, so the fallback has to hold all the
    # way out: one unreadable file must not turn a clean corpus into an error.
    _write_header_yaml(tmp_path / "aquavanjaram" / "gfx942" / "Equality" / "a.yaml")

    files = _all_yaml(tmp_path) + [tmp_path / "aquavanjaram" / "gfx942" / "gone.yaml"]
    assert vcc.check_corpus_invariants(tmp_path, files=files) == []


# ===========================================================================
# rocRoller macrotile agreement
# ===========================================================================

def _write_rocroller_logic_yaml(
    path, *, name, macrotile, custom_kernel=True, tile=(32, 32, 64)
):
    """A logic file carrying one solution, enough for the macrotile check.

    The real files carry a large header and a fully derived solution state; the
    check reads only ``Solutions[*].CustomKernel`` and the solution's
    ``MacroTile0``/``MacroTile1``/``DepthU``, so that is all this writes. A
    ``tile`` of None leaves those three out.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "ScheduleName: schedule",
        "ArchitectureName: gfx950",
        "DeviceNames: [Device 75a3]",
        "Solutions:",
        "- SolutionIndex: 0",
    ]
    if tile is not None:
        lines += [
            f"  MacroTile0: {tile[0]}",
            f"  MacroTile1: {tile[1]}",
            f"  DepthU: {tile[2]}",
        ]
    if custom_kernel:
        lines += ["  CustomKernel:", f"    name: {name}"]
        if macrotile is not None:
            lines.append(f"    macrotile: {macrotile}")
    path.write_text("\n".join(lines) + "\n")
    return path


_GOOD_RR_NAME = (
    "RR_GEMM_TN_FP8_FP8_Float_Float_Float_SA_BE8M0_32_SB_BE8M0_32_WGT_32x32x64_UR_2"
)


def test_a_macrotile_matching_the_solution_tile_is_accepted(tmp_path, vcc):
    f = _write_rocroller_logic_yaml(
        tmp_path / "gfx950" / "a.yaml", name=_GOOD_RR_NAME, macrotile="[32, 32, 64]"
    )
    assert vcc.find_rocroller_macrotile_violations([f], tmp_path) == []


def test_a_macrotile_disagreeing_with_the_solution_tile_is_reported(tmp_path, vcc):
    # The defect this exists for: the predicates bounding M and K are derived
    # from macrotile, so a value that does not match the captured tile bounds
    # the kernel to the wrong sizes without failing anything else.
    f = _write_rocroller_logic_yaml(
        tmp_path / "gfx950" / "a.yaml", name=_GOOD_RR_NAME, macrotile="[64, 32, 64]"
    )
    violations = vcc.find_rocroller_macrotile_violations([f], tmp_path)

    assert len(violations) == 1
    assert "disagrees" in violations[0]
    assert "[64, 32, 64]" in violations[0] and "[32, 32, 64]" in violations[0]


@pytest.mark.parametrize("tile", [(32, 32, 128), (32, 64, 64), (16, 32, 64)])
def test_each_tile_field_is_compared(tmp_path, vcc, tile):
    f = _write_rocroller_logic_yaml(
        tmp_path / "gfx950" / "a.yaml",
        name=_GOOD_RR_NAME,
        macrotile="[32, 32, 64]",
        tile=tile,
    )
    violations = vcc.find_rocroller_macrotile_violations([f], tmp_path)

    assert len(violations) == 1
    assert "MacroTile0/MacroTile1/DepthU" in violations[0]


def test_a_solution_without_its_tile_fields_is_reported(tmp_path, vcc):
    f = _write_rocroller_logic_yaml(
        tmp_path / "gfx950" / "a.yaml",
        name=_GOOD_RR_NAME,
        macrotile="[32, 32, 64]",
        tile=None,
    )
    violations = vcc.find_rocroller_macrotile_violations([f], tmp_path)

    assert len(violations) == 1
    assert "[None, None, None]" in violations[0]


@pytest.mark.parametrize("macrotile", [None, "[]", "[32, 32]", "[32, 0, 64]", "foo"])
def test_an_unusable_macrotile_is_reported(tmp_path, vcc, macrotile):
    # Absent, wrong length, non-positive, or not a list: each would leave the
    # size predicates underived with no other signal.
    f = _write_rocroller_logic_yaml(
        tmp_path / "gfx950" / "a.yaml", name=_GOOD_RR_NAME, macrotile=macrotile
    )
    violations = vcc.find_rocroller_macrotile_violations([f], tmp_path)

    assert len(violations) == 1
    assert "expected three positive integers" in violations[0]


@pytest.mark.parametrize(
    "name",
    [
        "RR_GEMM_TN_FP8_FP8_no_tile_here",
        "RR_GEMM_TN_FP8_FP8_Float_Float_Float_SA_BE8M0_32_SB_BE8M0_32_WGT_64x64x64_UR_2",
    ],
)
def test_the_kernel_name_is_not_read_for_the_tile(tmp_path, vcc, name):
    # A name with no tile in it, or a different one, is not a violation: the
    # tile is compared against the solution's fields, never parsed out of it.
    f = _write_rocroller_logic_yaml(
        tmp_path / "gfx950" / "a.yaml", name=name, macrotile="[32, 32, 64]"
    )
    assert vcc.find_rocroller_macrotile_violations([f], tmp_path) == []


def test_other_kernel_families_are_not_checked(tmp_path, vcc):
    # Scoped to the rocRoller MX captures because only those kernels derive
    # size predicates from macrotile. An AITER or generated custom kernel has
    # no such contract.
    f = _write_rocroller_logic_yaml(
        tmp_path / "gfx950" / "a.yaml",
        name="Cijk_Alik_Bljk_F8SS_MXAE8B32_BH_UserArgs_MT64x64x256",
        macrotile=None,
    )
    assert vcc.find_rocroller_macrotile_violations([f], tmp_path) == []


def test_the_family_is_the_kernel_lookup_not_the_name(tmp_path, vcc, monkeypatch):
    monkeypatch.setattr(vcc, "_isRocRollerMXCapture", lambda name: name == "a_capture")
    captured = _write_rocroller_logic_yaml(
        tmp_path / "gfx950" / "a.yaml", name="a_capture", macrotile="[64, 32, 64]"
    )
    named_only = _write_rocroller_logic_yaml(
        tmp_path / "gfx950" / "b.yaml", name=_GOOD_RR_NAME, macrotile="[64, 32, 64]"
    )

    violations = vcc.find_rocroller_macrotile_violations([captured, named_only], tmp_path)

    assert len(violations) == 1 and "a_capture" in violations[0]


def test_a_generated_custom_kernel_is_not_checked(tmp_path, vcc):
    f = _write_rocroller_logic_yaml(
        tmp_path / "gfx950" / "a.yaml", name=_GOOD_RR_NAME, macrotile=None
    )
    f.write_text(f.read_text() + "    generated: true\n")
    assert vcc.find_rocroller_macrotile_violations([f], tmp_path) == []


_CHECKED_IN_MX_CAPTURE = (
    "RR_GEMM_TN_FP8_BF8_Float_Float_Float_SA_BE8M0_32_SB_BE8M0_32_WGT_32x32x64_UR_2"
)
_CHECKED_IN_NON_MX_CAPTURE = (
    "RRGEMM_TN_half_half_half_half_float_WGTS64x64x64_WGS128x2_WGMXCC0_LABufferToLDS_"
    "LBBufferToLDS_SD1_LSABufferToVGPR_LSBBufferToVGPR_UNROLL0x0_SwizzleScale00_"
    "SwizzleTileSize0x0X0x0_PF4x1m1_M_98fd6c3c16c08d0e"
)


def test_the_real_lookup_checks_the_mx_captures_only(tmp_path, vcc, monkeypatch):
    from tensilelite.CustomKernels import isRocRollerMXCapture

    monkeypatch.setattr(vcc, "_isRocRollerMXCapture", isRocRollerMXCapture)
    mx = _write_rocroller_logic_yaml(
        tmp_path / "gfx950" / "a.yaml", name=_CHECKED_IN_MX_CAPTURE, macrotile="[64, 32, 64]"
    )
    non_mx = _write_rocroller_logic_yaml(
        tmp_path / "gfx942" / "b.yaml",
        name=_CHECKED_IN_NON_MX_CAPTURE,
        macrotile="[64, 32, 64]",
    )

    violations = vcc.find_rocroller_macrotile_violations([mx, non_mx], tmp_path)

    assert len(violations) == 1 and _CHECKED_IN_MX_CAPTURE in violations[0]


def test_a_solution_without_a_custom_kernel_is_not_checked(tmp_path, vcc):
    f = _write_rocroller_logic_yaml(
        tmp_path / "gfx950" / "a.yaml",
        name="unused",
        macrotile=None,
        custom_kernel=False,
    )
    assert vcc.find_rocroller_macrotile_violations([f], tmp_path) == []


def test_an_unreadable_file_does_not_fail_the_macrotile_check(tmp_path, vcc):
    # Same fallback contract as the sibling-DeviceNames check: a malformed or
    # missing file is another validator's problem, not this one's.
    assert (
        vcc.find_rocroller_macrotile_violations(
            [tmp_path / "gfx950" / "gone.yaml"], tmp_path
        )
        == []
    )


def test_the_aggregate_reports_macrotile_violations(tmp_path, vcc):
    # The check has to reach callers through check_corpus_invariants, which is
    # what TensileLogic --check-all actually runs.
    asm_full = tmp_path / "asm_full"
    _write_rocroller_logic_yaml(
        asm_full / "gfx950" / "a.yaml", name=_GOOD_RR_NAME, macrotile="[64, 32, 64]"
    )

    violations = vcc.check_corpus_invariants(asm_full)

    assert any("rocRoller macrotile violation" in v for v in violations)


# The byte prefilter skips any file that names no rocRoller capture in a
# CustomKernel block, so each malformed shape below starts with a comment that
# does, to reach the parse.
_PREFILTER_BAIT = f"# CustomKernel:\n#   name: {_GOOD_RR_NAME}\n"


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(f"- {_GOOD_RR_NAME}\n", id="root-not-a-map"),
        pytest.param(f"Solutions: [{_GOOD_RR_NAME}\n", id="unparseable"),
        pytest.param(f"Solutions: {_GOOD_RR_NAME}\n", id="solutions-not-a-list"),
        pytest.param(f"Comment: {_GOOD_RR_NAME}\n", id="no-solutions"),
        pytest.param(f"Solutions:\n- {_GOOD_RR_NAME}\n", id="solution-not-a-map"),
        pytest.param(
            f"Solutions:\n- CustomKernel: {_GOOD_RR_NAME}\n", id="custom-kernel-not-a-map"
        ),
        pytest.param(
            f"Solutions:\n- CustomKernel:\n    name: [{_GOOD_RR_NAME}]\n",
            id="name-not-a-string",
        ),
    ],
)
def test_a_malformed_rocroller_logic_file_is_left_to_other_checks(tmp_path, vcc, body):
    f = tmp_path / "gfx950" / "a.yaml"
    f.parent.mkdir(parents=True)
    f.write_text(_PREFILTER_BAIT + body)

    assert vcc.find_rocroller_macrotile_violations([f], tmp_path) == []


def test_only_the_rocroller_solutions_of_a_mixed_file_are_checked(tmp_path, vcc):
    # The prefilter admits the whole file once any solution names a rocRoller
    # kernel; the others must still be skipped, not reported for lacking a
    # macrotile they were never meant to have.
    f = tmp_path / "gfx950" / "a.yaml"
    f.parent.mkdir(parents=True)
    f.write_text(
        "\n".join(
            [
                "Solutions:",
                "- MacroTile0: 64",
                "  MacroTile1: 64",
                "  DepthU: 256",
                "  CustomKernel:",
                "    name: Cijk_Alik_Bljk_F8SS_MXAE8B32_BH_UserArgs_MT64x64x256",
                "- MacroTile0: 32",
                "  MacroTile1: 32",
                "  DepthU: 64",
                "  CustomKernel:",
                f"    name: {_GOOD_RR_NAME}",
                "    macrotile: [64, 32, 64]",
            ]
        )
        + "\n"
    )

    violations = vcc.find_rocroller_macrotile_violations([f], tmp_path)

    assert len(violations) == 1
    assert _GOOD_RR_NAME in violations[0] and "Cijk_" not in violations[0]


def test_a_file_outside_the_logic_root_is_reported_by_its_full_path(tmp_path, vcc):
    f = _write_rocroller_logic_yaml(
        tmp_path / "elsewhere" / "a.yaml", name=_GOOD_RR_NAME, macrotile="[64, 32, 64]"
    )

    violations = vcc.find_rocroller_macrotile_violations([f], tmp_path / "logic")

    assert len(violations) == 1
    assert violations[0].startswith(f"rocRoller macrotile violation: {f}: ")
