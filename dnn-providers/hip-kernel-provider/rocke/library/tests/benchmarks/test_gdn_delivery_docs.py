# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from pathlib import Path


_ROCKE_ROOT = Path(__file__).resolve().parents[3]
_DOCS = (
    _ROCKE_ROOT / "library/builders/gfx950/gdn/README.md",
    _ROCKE_ROOT / "platform/dsl_docs/instances/gdn.md",
)
_REQUIRED_TEXT = (
    "export AICK2294_APPROVED_IMPLEMENTATION_REVISION=<40-hex>",
    'export GDN_ENVIRONMENT_JSON="$EVIDENCE_ROOT/environment.json"',
    "--expected-image $IMAGE_PATH",
    "--image-provenance $IMAGE_PROVENANCE_JSON",
    "--expected-hip $EXPECTED_HIP_VERSION",
    "--expected-python $EXPECTED_PYTHON_VERSION",
    "--expected-comgr $ROCKE_COMGR_LIB",
    "--expected-arch $EXPECTED_GPU_ARCH",
    "--expected-device $EXPECTED_GPU_DEVICE",
    '--expected-source-revision "$AICK2294_APPROVED_IMPLEMENTATION_REVISION"',
    '--source-root "$PWD"',
    '--offline-wheel-dir "$OFFLINE_WHEEL_DIR"',
    '--pytest-target "$PYTEST_TARGET"',
    '--output "$EVIDENCE_ROOT/environment.json"',
)
_FORBIDDEN_TEXT = (
    "AICK2294_ENVIRONMENT_JSON",
    "APPROVED_IMPLEMENTATION_REVISION",
    "/home/",
    "/opt/",
    "/scratch/",
)


def test_gdn_delivery_docs_have_neutral_fail_closed_environment_contract():
    for path in _DOCS:
        text = path.read_text()
        for required in _REQUIRED_TEXT:
            assert required in text, f"{path}: missing {required}"
        for forbidden in _FORBIDDEN_TEXT:
            if forbidden == "APPROVED_IMPLEMENTATION_REVISION":
                text = text.replace("AICK2294_APPROVED_IMPLEMENTATION_REVISION", "")
            assert forbidden not in text, f"{path}: forbidden {forbidden}"
        assert "fail closed" in text.lower()
        assert "python3 -m benchmarks.gfx950.gdn" in text
