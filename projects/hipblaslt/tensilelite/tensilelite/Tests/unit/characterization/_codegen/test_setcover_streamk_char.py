# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Set-cover emit harvest -- streamk family seeds.

Feature-config seeds selected by the dynamic emit set-cover
(work/mutcov-evidence/feature_setcover.py) as the highest-marginal shipped
``Tests/common/streamk`` and ``Tests/common/persistent`` configs for the emit
god-files. Stream-K configs combined with MX fp4/fp8, prefetch-across-persistent
(PAP), half-PLR, TDM split, and gl2 prefetch exercise scheduling and
global-write arms the ``_designed`` catalog never reaches. These are explicitly coverage-oriented smoke cases.
Each records the full fork-permutation count before sampling and the exact
emitter-status multiset for the bounded sample. They do not claim to
characterize the instruction sequence.
"""

import pytest

from config_harness import assert_config_emits

pytestmark = pytest.mark.unit

_CONFIGS = [
    ("tensilelite/Tests/common/streamk/sk_mx32f4_quick.yaml", "2e0992e2bc4e", "gfx942", 4, {-2: 1, 0: 1}),
    ("tensilelite/Tests/common/persistent/gfx1250/data_parallel/static_mxf8_halfplr_tdm_pap.yaml", "5561f832a587", "gfx1250", 4, {0: 4}),
    ("tensilelite/Tests/common/streamk/gfx950/sk_sgemm_pap.yaml", "4146780e2267", "gfx950", 192, {0: 8}),
    ("tensilelite/Tests/common/persistent/gfx1250/streamk/bgemm_tdm_split.yaml", "4750bc69b2d4", "gfx1250", 12, {0: 6}),
    ("tensilelite/Tests/common/streamk/gfx950/sk_mxf4gemm_pap.yaml", "f2f27dee45a5", "gfx950", 256, {0: 4}),
    ("tensilelite/Tests/common/persistent/gfx1250/streamk/mxf4gemm_pap_prefetchgl2.yaml", "a2a23bcc471a", "gfx1250", 32, {0: 8}),
    ("tensilelite/Tests/common/persistent/gfx1250/data_parallel/mxf4gemm_pap_prefetchgl2.yaml", "e31662a4b80a", "gfx1250", 32, {0: 8}),
    ("tensilelite/Tests/common/persistent/gfx1250/streamk/mxf8gemm_tdm_split.yaml", "fcc5bf59b1ff", "gfx1250", 4, {0: 2}),
    ("tensilelite/Tests/common/persistent/gfx1250/streamk/halfplr_f8gemm_tdm.yaml", "cbc02c6dda8a", "gfx1250", 18, {0: 8}),
    ("tensilelite/Tests/common/streamk/sk_dynamic.yaml", "57651b14bf0b", "gfx942", 20, {-2: 4, 0: 4}),
    ("tensilelite/Tests/common/streamk/sk_dynamic_work_stealing.yaml", "999f59a57a05", "gfx942", 4, {0: 4}),
    ("tensilelite/Tests/common/streamk/sk_hybrid_work_stealing.yaml", "f8b0fe059641", "gfx942", 4, {0: 4}),
]

# The path under Tests/common, not the file name: the two halves of a gfx1250 persistent
# pair share a file name in data_parallel/ and streamk/.
_IDS = [f"{c[0].split('Tests/common/', 1)[1][:-5]}-group-{c[1]}" for c in _CONFIGS]


@pytest.mark.parametrize(
    "config,problem_fingerprint,arch,expected_fork_count,expected_statuses",
    _CONFIGS,
    ids=_IDS,
)
def test_setcover_streamk_emits(
    config, problem_fingerprint, arch, expected_fork_count, expected_statuses
):
    """The selected group retains its search size and bounded emit statuses."""
    assert_config_emits(
        config,
        arch,
        limit=8,
        problem_fingerprint=problem_fingerprint,
        expected_fork_count=expected_fork_count,
        expected_statuses=expected_statuses,
    )
