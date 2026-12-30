# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from pathlib import Path

from tensilelite.Kintsugi.parameters import tunable_parameters

from ..schema import decode


def test_native_bench_fields_cover_all_tunable_parameters():
    capture = Path(__file__).parent / "fixtures" / "bench" / "probe.json"
    result = decode(capture.read_bytes())
    assert result["schema"] == "hipblaslt-bench/1"
    for parameter in tunable_parameters().values():
        field = parameter.bench_option.removeprefix("--")
        assert result["requested"][field] == [0]
        assert result["applied"][field] == 0
