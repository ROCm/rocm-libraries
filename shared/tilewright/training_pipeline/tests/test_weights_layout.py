# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The weights directories of tilewright's weights root: where a deploy
writes a subtree's models, what the checkout ships there, and how hipBLASLt
installs them."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from lib import mlrec
from lib import ship as shiplib
from lib import tilewright_index as twi
from lib import weights_layout as wl
from lib.correctness import GUARDS_SUFFIX, SIDECAR_SUFFIX

REPO = Path(__file__).resolve().parents[4]
WEIGHTS = Path("shared/tilewright/weights")
INSTALL_SCRIPT = REPO / "projects/hipblaslt/cmake/tilewright_install_models.cmake"
CHECK_SCRIPT = REPO / "projects/hipblaslt/cmake/tilewright_check_models.cmake"
BIN_SUFFIX = ".tilewright.bin"
PRIOR_SUFFIX = ".tilewright.prior"
VETO_SUFFIX = ".tilewright.veto"
SIDECARS = (SIDECAR_SUFFIX, GUARDS_SUFFIX, PRIOR_SUFFIX, VETO_SUFFIX)
# The format line that opens each sidecar the engine reads only when it binds to its model.
BOUND_SIDECARS = {PRIOR_SUFFIX: "tilewright_first_pass_prior", VETO_SUFFIX: "tilewright_cell_veto"}
# The CU-count and chip-ID parts a library build puts before the architecture.
_TAG = re.compile(r"_(?:CU[0-9]+|ID[0-9a-fA-F-]+)(?=_|$)")


@pytest.mark.parametrize(
    "subtree, rel",
    [
        ("gfx950", "gfx950/gfx950"),
        ("gfx1250", "gfx1250/gfx1250"),
        ("gfx1250-strict", "gfx1250-strict/gfx1250-strict"),
    ],
)
def test_a_subtree_ships_its_models_under_its_logic_architecture(subtree, rel):
    assert wl.rel_dir(subtree) == WEIGHTS / rel


def test_shipped_dirs_finds_every_weights_directory(tmp_path):
    root = tmp_path / wl.WEIGHTS_REL
    for rel in ("gfx950/gfx950", "gfx1250/gfx1250", "gfx942/gfx942"):
        (root / rel).mkdir(parents=True)
    (root / ".gitattributes").write_text("*.tilewright.bin binary\n")
    (root / "gfx950" / "stray.tilewright.bin").write_bytes(b"x")
    assert [p.relative_to(root) for p in wl.shipped_dirs(tmp_path)] == [
        Path("gfx1250/gfx1250"),
        Path("gfx942/gfx942"),
        Path("gfx950/gfx950"),
    ]
    assert wl.shipped_dirs(tmp_path / "nowhere") == []


def _shipped():
    dirs = wl.shipped_dirs(REPO)
    if not dirs:
        pytest.skip(f"no weights directory under {REPO / wl.WEIGHTS_REL}")
    return dirs


def _binding_problems(sidecar, model):
    """Why the prior or veto `sidecar` does not bind to the model file
    `model`: the engine reads it only when its catalog, spec hash, trained
    keys and training data are the model's (lib/ship.py `binding_lines`)."""
    lines = [ln for ln in sidecar.read_text().splitlines() if ln and not ln.startswith("#")]
    head = next(h for s, h in BOUND_SIDECARS.items() if sidecar.name.endswith(s))
    want = shiplib.binding_lines(mlrec.read_header(model.read_bytes()))
    fields = {w.split(" ", 1)[0] for w in want}
    got = [ln for ln in lines if ln.split(" ", 1)[0] in fields]
    problems = []
    if not lines or lines[0].split(" ", 1)[0] != head:
        problems.append(f"does not open with {head}")
    if got != want:
        problems.append(f"binds {got}, the model {want}")
    return problems


def test_the_shipped_directories_hold_models_only():
    """hipBLASLt copies an index's models and sidecars (the blocklists, the
    guards, the first-pass priors and the cell vetoes) to the subtree the
    directory is named for. A sidecar is named after a model of the index,
    and a prior or veto binds to that model."""
    for d in _shipped():
        rel = d.relative_to(REPO / wl.WEIGHTS_REL)
        assert rel == wl.rel_dir(rel.parts[1]).relative_to(wl.WEIGHTS_REL), d
        names = sorted(p.name for p in d.iterdir())
        assert all(p.is_file() for p in d.iterdir()), d
        assert twi.INDEX_NAME in names, d
        index = twi.parse(twi.read_text(d / twi.INDEX_NAME))
        assert index.malformed_rows == [] and index.dropped == [], d
        listed = {f for _, f, _ in index.rows}
        models = {f.split(".", 1)[0] for f in listed}
        for name in names:
            if name == twi.INDEX_NAME:
                continue
            if name.endswith(BIN_SUFFIX):
                assert name in listed, f"{d / name} is in no row of the index"
            elif name.endswith(SIDECARS):
                suffix = next(x for x in SIDECARS if name.endswith(x))
                model = name[: -len(suffix)]
                assert model in models, f"{d / name} is named after no model of the index"
                if suffix in BOUND_SIDECARS:
                    problems = _binding_problems(d / name, d / (model + BIN_SUFFIX))
                    assert not problems, f"{d / name}: {problems}"
            else:
                pytest.fail(f"{d / name} is no model, sidecar or index")
        assert listed <= set(names), d


def _without_d_type(key):
    """The fields of the library file stem `key` but the two that name the
    type of D: the one after the A and B types, and the one after `Type`."""
    fields = key.split("_")
    if "Type" not in fields[3:]:
        return tuple(fields)
    t = fields.index("Type", 3)
    return tuple(fields[:2] + fields[3 : t + 1] + fields[t + 2 :])


@pytest.mark.parametrize(
    "stem, variant",
    [
        ("BB_SB_HA_Bias_SAV_UA_Type_BS_HPA_Contraction_l_Ailk_Bljk", True),
        ("HH_SH_HA_Bias_SAV_UA_Type_HS_HPA_Contraction_l_Ailk_Bljk", False),
        ("BB_SB_HA_Bias_SAB_SAV_UA_Type_BS_HPA_Contraction_l_Ailk_Bljk", False),
        ("BB_SB_HA_Bias_SAV_UA_Type_BS_HPA_Contraction_l_Alik_Bljk", False),
    ],
)
def test_output_type_variants_differ_only_in_the_fields_of_ds_type(stem, variant):
    """Two library file stems name output-type variants of each other when
    they differ only in the type of D: not in the A and B types, the scaling
    or the layout."""

    def key(s):
        return _without_d_type(f"TensileLibrary_{s}_Cijk_Dijk_gfx950")

    family = key("BB_BB_HA_Bias_SAV_UA_Type_BB_HPA_Contraction_l_Ailk_Bljk")
    assert (key(stem) == family) is variant


def test_the_shipped_models_are_named_after_their_logic_files():
    """A model, and its blocklist and guards, are named exactly after the logic
    file (liblogic) of its library: `<arch>_Cijk_..._UserArgs`, no
    `TensileLibrary_` name and no CU-count or chip-ID tag, and the model records
    that name as its config_id. The index keys are library file stems without
    those parts. A model has one key, and one more for each output-type variant
    of its library that stage06 gave a row (`lib/library_variants.py`): those
    keys differ only in the fields that name the type of D, and such a model
    ships without a blocklist or guards, whose kernel names are its own
    library's. A prior or veto names no kernel: it binds to the model and
    serves each of the model's rows."""
    for d in _shipped():
        arch = d.name
        index = twi.parse(twi.read_text(d / twi.INDEX_NAME))
        keys_of = {}
        for key, file, _ in index.rows:
            keys_of.setdefault(file, []).append(key)
        for file, keys in keys_of.items():
            where = f"{d / twi.INDEX_NAME}: {keys} -> {file}"
            assert len(keys) == len(set(keys)), f"{where}: a key with two rows"
            if len(keys) > 1:
                assert len({_without_d_type(k) for k in keys}) == 1, where
                model = file.split(".", 1)[0]
                for suffix in (SIDECAR_SUFFIX, GUARDS_SUFFIX):
                    assert not (d / (model + suffix)).exists(), where
                for suffix in BOUND_SIDECARS:
                    if (d / (model + suffix)).exists():
                        assert not _binding_problems(d / (model + suffix), d / file), where
        for key, file, chip in index.rows:
            where = f"{d / twi.INDEX_NAME}: {key} -> {file}"
            model = file.split(".", 1)[0]
            assert file == model + BIN_SUFFIX, where
            assert re.fullmatch(rf"{arch}_Cijk_A(?:lik|ilk)_B(?:ljk|jlk)_\w+_UserArgs", model), where
            assert "TensileLibrary_" not in file and not _TAG.search(file), where
            assert key.startswith("TensileLibrary_") and key.endswith(f"_{arch}"), where
            assert not _TAG.search(key), f"{where}: a key has a CU-count or chip-ID part"
            recorded = mlrec.read_header((d / file).read_bytes())["provenance"]
            assert recorded.get("config_id") == model, where


def _install(src, library):
    """(return code, output) of hipBLASLt's install of the models of the
    weights directory `src` into the library directory `library`
    (target hipblaslt-tilewright-models)."""
    cmake = shutil.which("cmake")
    if cmake is None or not INSTALL_SCRIPT.is_file():
        pytest.skip(f"needs cmake and {INSTALL_SCRIPT}")
    proc = subprocess.run(
        [
            cmake,
            f"-DWEIGHTS_DIR={src}",
            f"-DLIBRARY_DIR={library}",
            "-P",
            str(INSTALL_SCRIPT),
        ],
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout + proc.stderr


def test_a_subtree_installs_its_models_sidecars_and_index(tmp_path):
    src = tmp_path / wl.rel_dir("gfx1250")
    src.mkdir(parents=True)
    (src / twi.INDEX_NAME).write_text(
        "# the subtree's\nA_gfx1250\ta.tilewright.bin\n"
        "A_gfx1250\ta1.tilewright.bin\tchip=0x75a0\n"
        "B_gfx1250\tb.tilewright.bin  # one row\n"
    )
    for name in (
        "a.tilewright.bin",
        "a1.tilewright.bin",
        "b.tilewright.bin",
        "a" + SIDECAR_SUFFIX,
        "b" + GUARDS_SUFFIX,
        "a" + PRIOR_SUFFIX,
        "a" + VETO_SUFFIX,
    ):
        (src / name).write_text(name)
    lib = tmp_path / "library" / "gfx1250"
    lib.mkdir(parents=True)
    for stale in ("gone" + suffix for suffix in SIDECARS):
        (lib / stale).write_text("left by an earlier build")
    (lib / "gone.tilewright.bin").write_text("kept")

    rc, out = _install(src, lib)
    assert rc == 0, out
    assert twi.read_text(lib / twi.INDEX_NAME) == twi.read_text(src / twi.INDEX_NAME)
    index = twi.parse(twi.read_text(lib / twi.INDEX_NAME))
    assert index.model_of("B_gfx1250") == "b.tilewright.bin"
    assert sorted(p.name for p in lib.iterdir()) == sorted(
        [
            "a" + SIDECAR_SUFFIX,
            "b" + GUARDS_SUFFIX,
            "a" + PRIOR_SUFFIX,
            "a" + VETO_SUFFIX,
            "a.tilewright.bin",
            "a1.tilewright.bin",
            "b.tilewright.bin",
            "gone.tilewright.bin",
            twi.INDEX_NAME,
        ]
    )
    assert (lib / "b.tilewright.bin").read_text() == "b.tilewright.bin"
    assert (lib / ("a" + VETO_SUFFIX)).read_text() == "a" + VETO_SUFFIX
    # A sidecar the directory stops shipping leaves the library directory.
    (src / ("b" + GUARDS_SUFFIX)).unlink()
    (src / ("a" + PRIOR_SUFFIX)).unlink()
    rc, out = _install(src, lib)
    assert rc == 0, out
    assert not (lib / ("b" + GUARDS_SUFFIX)).exists()
    assert not (lib / ("a" + PRIOR_SUFFIX)).exists() and (lib / ("a" + VETO_SUFFIX)).exists()


def test_the_install_needs_a_weights_directory_with_an_index(tmp_path):
    src = tmp_path / "weights"
    src.mkdir()
    lib = tmp_path / "library"
    lib.mkdir()
    rc, out = _install(src, lib)
    assert rc != 0 and "holds no tilewright_index" in " ".join(out.split()), out
    rc, out = _install(tmp_path / "nowhere", lib)
    assert rc != 0 and "must name a weights directory" in " ".join(out.split()), out


def _check(src, library):
    """(return code, output) of hipBLASLt's check that the library directory
    `library` holds the models of the weights directory `src` (target
    hipblaslt-tilewright-models, test hipblaslt.tilewright-models.<subtree>)."""
    cmake = shutil.which("cmake")
    if cmake is None or not CHECK_SCRIPT.is_file():
        pytest.skip(f"needs cmake and {CHECK_SCRIPT}")
    proc = subprocess.run(
        [
            cmake,
            f"-DWEIGHTS_DIR={src}",
            f"-DLIBRARY_DIR={library}",
            "-P",
            str(CHECK_SCRIPT),
        ],
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout + proc.stderr


def _one_model_subtree(tmp_path):
    src = tmp_path / wl.rel_dir("gfx1250")
    src.mkdir(parents=True)
    (src / twi.INDEX_NAME).write_text("A_gfx1250\ta.tilewright.bin\n")
    for name in ("a.tilewright.bin", "a" + SIDECAR_SUFFIX, "a" + PRIOR_SUFFIX, "a" + VETO_SUFFIX):
        (src / name).write_text(name)
    lib = tmp_path / "library" / "gfx1250"
    lib.mkdir(parents=True)
    return src, lib


def test_the_check_accepts_an_installed_subtree(tmp_path):
    src, lib = _one_model_subtree(tmp_path)
    rc, out = _install(src, lib)
    assert rc == 0, out
    rc, out = _check(src, lib)
    assert rc == 0, out


@pytest.mark.parametrize(
    "damage, reason",
    [
        ("missing", "(missing)"),
        ("changed", "(differs)"),
        ("stale", "(not shipped)"),
        ("missing veto", "(missing)"),
        ("changed prior", "(differs)"),
        ("stale prior", "(not shipped)"),
        ("stale veto", "(not shipped)"),
    ],
)
def test_the_check_fails_on_a_missing_changed_or_stale_file(tmp_path, damage, reason):
    src, lib = _one_model_subtree(tmp_path)
    rc, out = _install(src, lib)
    assert rc == 0, out
    if damage == "missing":
        (lib / twi.INDEX_NAME).unlink()
    elif damage == "changed":
        (lib / "a.tilewright.bin").write_text("another model")
    elif damage == "missing veto":
        (lib / ("a" + VETO_SUFFIX)).unlink()
    elif damage == "changed prior":
        (lib / ("a" + PRIOR_SUFFIX)).write_text("another prior")
    elif damage in ("stale prior", "stale veto"):
        suffix = PRIOR_SUFFIX if damage == "stale prior" else VETO_SUFFIX
        (lib / ("gone" + suffix)).write_text("left by another build")
    else:
        (lib / ("gone" + GUARDS_SUFFIX)).write_text("left by an earlier build")
    rc, out = _check(src, lib)
    assert rc != 0 and reason in out, out


def test_the_check_needs_a_weights_directory_with_an_index(tmp_path):
    src, lib = _one_model_subtree(tmp_path)
    (src / twi.INDEX_NAME).unlink()
    rc, out = _check(src, lib)
    assert rc != 0 and "holds no tilewright_index" in " ".join(out.split()), out


def test_the_check_accepts_a_subtree_that_ships_an_index_only(tmp_path):
    src = tmp_path / wl.rel_dir("gfx1250")
    src.mkdir(parents=True)
    (src / twi.INDEX_NAME).write_text("# no model yet\n")
    lib = tmp_path / "library" / "gfx1250"
    lib.mkdir(parents=True)
    rc, out = _install(src, lib)
    assert rc == 0, out
    rc, out = _check(src, lib)
    assert rc == 0, out


def test_the_shipped_subtrees_pass_the_check_once_installed(tmp_path):
    for d in _shipped():
        lib = tmp_path / d.name
        lib.mkdir()
        rc, out = _install(d, lib)
        assert rc == 0, out
        rc, out = _check(d, lib)
        assert rc == 0, out
