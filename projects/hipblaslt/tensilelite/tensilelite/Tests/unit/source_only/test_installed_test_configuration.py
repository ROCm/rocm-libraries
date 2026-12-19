# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest


pytestmark = pytest.mark.unit

_TENSILELITE_ROOT = Path(__file__).resolve().parents[4]
_REPO_ROOT = _TENSILELITE_ROOT.parents[2]


@pytest.mark.parametrize("relative_path", ["tox.ini", "test_categories.yaml"])
def test_test_commands_do_not_forward_removed_prebuilt_client_option(relative_path):
    contents = (_TENSILELITE_ROOT / relative_path).read_text(encoding="utf-8")

    assert "--prebuilt-client" not in contents


def test_conftest_does_not_expose_removed_source_client_helpers():
    contents = (
        _TENSILELITE_ROOT / "tensilelite" / "Tests" / "conftest.py"
    ).read_text(encoding="utf-8")

    assert "--no-common-build" not in contents
    assert "tensile_script_path" not in contents


def test_rocisa_only_environment_does_not_build_the_tensilelite_client():
    contents = (_TENSILELITE_ROOT / "tox.ini").read_text(encoding="utf-8")
    rocisa_environment = contents.split("[testenv:rocisa]", 1)[1].split(
        "\n[testenv:", 1
    )[0]

    assert "invoke build-client" not in rocisa_environment


def test_workflows_and_docs_do_not_use_retired_source_entrypoints():
    paths = (
        _REPO_ROOT / ".github/workflows/gfx1250_hipblaslt_tensilelite_test.yml",
        _REPO_ROOT / ".github/scripts/gfx1250_blas_tests.py",
        _TENSILELITE_ROOT / "README.md",
        _TENSILELITE_ROOT / "AGENTS.md",
        _TENSILELITE_ROOT / "AGENTS_reference.md",
        _TENSILELITE_ROOT / "tensilelite/Utilities/tensile_generator/README.md",
        _TENSILELITE_ROOT / "tests/configs/SolutionLibraries/readme",
    )

    for path in paths:
        contents = path.read_text(encoding="utf-8")
        # Migration prose names retired commands and flags to explain their
        # replacements. Only fenced command examples can instruct users to run them.
        if path == _TENSILELITE_ROOT / "README.md":
            contents = "\n".join(contents.split("```")[1::2])
        assert "tensilelite/bin/Tensile" not in contents, path
        assert "--prebuilt-client" not in contents, path

    workflow = paths[0].read_text(encoding="utf-8")
    script = paths[1].read_text(encoding="utf-8")
    # The workflow's script delegates to tox, which builds the client and then binds it.
    assert ".github/scripts/gfx1250_blas_tests.py tensilelite" in workflow
    assert '["tox", "-v", "-e", "py3"' in script
    tox = (_TENSILELITE_ROOT / "tox.ini").read_text(encoding="utf-8")
    assert tox.index("invoke build-client") < tox.index("invoke configure-client")
