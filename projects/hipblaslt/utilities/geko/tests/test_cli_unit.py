# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from geko import cli


@pytest.fixture(autouse=True)
def _default_gpu_check_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default the GPU pre-flight check to "pass" for all dispatch tests in this file.

    Keeps the many pre-existing dispatch(...) tests deterministic/fast
    without each needing to mock the new check individually. Tests that
    want to exercise the check itself override cli.device.main directly.
    """
    monkeypatch.setattr(cli.device, "main", lambda _device_count: 0)


def test_parse_cli_args_defaults_with_bench_and_workload(tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    args = cli.parse_cli_args(
        [
            "--bench",
            "--workload-log",
            str(workload),
            "--devices",
            "0,1",
        ]
    )

    assert args.bench is True
    assert args.search is False
    assert args.tune is False
    assert args.workload == str(workload)
    assert args.keep_thr == 0.0
    assert sorted(args.devices) == [0, 1]
    assert args.benchmark_duration == 0.5
    assert args.adaptive_benchmark is True


def test_parse_cli_args_no_benchmark_adaptive_and_duration(tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    args = cli.parse_cli_args(
        [
            "--search",
            "--workload-log",
            str(workload),
            "--devices",
            "0",
            "--no-benchmark-adaptive",
            "--benchmark-duration",
            "0.25",
        ]
    )
    assert args.adaptive_benchmark is False
    assert args.benchmark_duration == 0.25


def test_parse_cli_args_search_default_keep_thr(tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    args = cli.parse_cli_args(
        [
            "--search",
            "--workload-log",
            str(workload),
            "--devices",
            "0",
        ]
    )

    assert args.search is True
    assert args.keep_thr == 0.1


def test_parse_cli_args_search_space_subtile(tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    args = cli.parse_cli_args(
        [
            "--tune",
            "--workload-log",
            str(workload),
            "--devices",
            "0",
            "--arch",
            "gfx950",
            "--search-space",
            "subtile",
        ]
    )

    assert args.search_space == "subtile"


def test_parse_cli_args_custom_lib_flags(tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    args = cli.parse_cli_args(
        [
            "--bench",
            "--workload-log",
            str(workload),
            "--devices",
            "0",
            "--custom-lib-src",
            "/tmp/src_lib",
            "--custom-lib-dir",
            "/tmp/custom_build",
        ]
    )

    assert args.custom_lib_src == "/tmp/src_lib"
    assert args.custom_lib_dir == "/tmp/custom_build"


def test_parse_cli_args_requires_arch_for_tune(tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    with pytest.raises(SystemExit):
        cli.parse_cli_args(
            [
                "--tune",
                "--workload-log",
                str(workload),
                "--devices",
                "0",
            ]
        )


def test_parse_cli_args_inline_invalid_transpose(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        cli.parse_cli_args(
            [
                "--bench",
                "--inline",
                "64",
                "64",
                "1",
                "64",
                "B",
                "B",
                "S",
                "X",
                "N",
                "--devices",
                "0",
            ]
        )


def test_parse_cli_args_rejects_missing_workload_file() -> None:
    with pytest.raises(SystemExit):
        cli.parse_cli_args([
            "--bench",
            "--workload-log",
            "missing.yaml",
            "--devices",
            "0",
        ])


def test_parse_cli_args_rejects_missing_list_file() -> None:
    with pytest.raises(SystemExit):
        cli.parse_cli_args([
            "--search",
            "--list",
            "missing.yaml",
            "--devices",
            "0",
        ])


def test_parse_cli_args_inline_requires_integer_dimensions() -> None:
    with pytest.raises(SystemExit):
        cli.parse_cli_args([
            "--bench",
            "--inline",
            "x",
            "64",
            "1",
            "64",
            "B",
            "B",
            "S",
            "N",
            "T",
            "--devices",
            "0",
        ])


def test_parse_cli_args_inline_normalizes_transpose_and_retry_flag() -> None:
    args = cli.parse_cli_args([
        "--bench",
        "--inline",
        "64",
        "64",
        "1",
        "64",
        " B ",
        "B",
        " S ",
        " t ",
        " n ",
        "--devices",
        "0",
        "--no_retry",
    ])
    assert args.inline == (64, 64, 1, 64, "B", "B", "S", "T", "N", False)
    assert args.retry is False


def test_parse_cli_args_inline_mx_flag_accepted() -> None:
    args = cli.parse_cli_args([
        "--bench",
        "--inline",
        "1024", "1024", "1", "1024",
        "F8", "S", "S", "N", "T", "MX",
        "--arch", "gfx950",
        "--devices", "0",
    ])
    assert args.inline == (1024, 1024, 1, 1024, "F8", "S", "S", "N", "T", True)


def test_parse_cli_args_inline_mx_flag_requires_arch() -> None:
    with pytest.raises(SystemExit):
        cli.parse_cli_args([
            "--bench",
            "--inline",
            "1024", "1024", "1", "1024",
            "F8", "S", "S", "N", "T", "MX",
            "--devices", "0",
        ])


def test_rows_from_gemm_config_yaml_uses_yaml_arch_for_mx_scale(tmp_path: Path) -> None:
    """mx_scale must come from the ARCH resolved by load_prepared_config_from_yaml
    (which may be set only inside the --list YAML), not the raw --arch CLI value."""
    cfg = tmp_path / "cfg.yaml"
    yaml.safe_dump(
        {
            "ARCH": "gfx950",
            "TRANSA": "N",
            "TRANSB": "N",
            "DataType": "F4",
            "DestDataType": "S",
            "ComputeDataType": "S",
            "SIZE_OPTION": 0,
            "Sizes": [[32, 32, 1, 32]],
        },
        cfg.open("w"),
        sort_keys=False,
    )

    rows, _config_overrides = cli._rows_from_gemm_config_yaml(cfg, arch=None)
    assert rows[0]["scaleA"] == 1001
    assert rows[0]["scaleB"] == 1001


def test_dispatch_inline_mx_rejects_unsupported_arch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)

    args = cli.CliArgs(
        tune=False,
        bench=True,
        search=False,
        workload=None,
        gemm_config=None,
        inline=(1024, 1024, 1, 1024, "F8", "S", "S", "N", "T", True),
        arch="gfx942",
        hipblaslt=str(tmp_path),
        verbose=0,
        devices=[0],
        n_slots=1,
        keep_thr=0.0,
        backend="ductile",
        search_space=None,
        workdir=str(tmp_path / "run"),
        up_thr=1.03,
        search_profile="fast",
        benchmark_duration=0.5,
        custom_lib_src=None,
        custom_lib_dir=None,
        retry=True,
        bench_freq=False,
    )

    rc = cli.dispatch(args, anchor=str(tmp_path))
    assert rc == 1


def test_parse_cli_args_inline_invalid_tenth_arg_rejected() -> None:
    with pytest.raises(SystemExit):
        cli.parse_cli_args([
            "--bench",
            "--inline",
            "1024", "1024", "1", "1024",
            "F8", "S", "S", "N", "T", "NOTMX",
            "--devices", "0",
        ])


def test_parse_cli_args_inline_wrong_arg_count_rejected() -> None:
    with pytest.raises(SystemExit):
        cli.parse_cli_args([
            "--bench",
            "--inline",
            "1024", "1024", "1", "1024",
            "F8", "S", "S", "N",
            "--devices", "0",
        ])


def test_parse_cli_args_surfaces_device_parse_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    monkeypatch.setattr(cli, "parse_devices", lambda _s: (_ for _ in ()).throw(ValueError("bad devices")))
    with pytest.raises(SystemExit):
        cli.parse_cli_args([
            "--bench",
            "--workload-log",
            str(workload),
            "--devices",
            "bad",
        ])


def test_dispatch_bench_workflow_calls_run_bench(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    called = {}

    def _fake_resolve(*_args, **_kwargs):
        return tmp_path

    def _fake_run_bench(hip_path, log_path, run_root, **kwargs):
        called["hip"] = hip_path
        called["log"] = log_path
        called["run_root"] = run_root
        called["kwargs"] = kwargs
        return 0

    monkeypatch.setattr(cli, "resolve_hipblaslt_path", _fake_resolve)
    monkeypatch.setattr(cli, "run_bench", _fake_run_bench)

    args = cli.CliArgs(
        tune=False,
        bench=True,
        search=False,
        workload=str(workload),
        gemm_config=None,
        inline=None,
        arch=None,
        hipblaslt=str(tmp_path),
        verbose=0,
        devices=[0],
        n_slots=1,
        keep_thr=0.0,
        backend="ductile",
        search_space=None,
        workdir=str(tmp_path / "run"),
        up_thr=1.03,
        search_profile="fast",
        benchmark_duration=0.5,
        custom_lib_src=None,
        custom_lib_dir=None,
        retry=True,
        bench_freq=False,
    )

    rc = cli.dispatch(args, anchor=str(tmp_path))
    assert rc == 0
    assert called["log"] == str(workload)
    assert called["kwargs"]["devices"] == [0]


def _bench_args(tmp_path: Path, workload: Path, **overrides) -> cli.CliArgs:
    base = dict(
        tune=False,
        bench=True,
        search=False,
        workload=str(workload),
        gemm_config=None,
        inline=None,
        arch=None,
        hipblaslt=str(tmp_path),
        verbose=0,
        devices=[0],
        n_slots=1,
        keep_thr=0.0,
        backend="ductile",
        search_space=None,
        workdir=str(tmp_path / "run"),
        up_thr=1.03,
        search_profile="fast",
        benchmark_duration=0.5,
        custom_lib_src=None,
        custom_lib_dir=None,
        retry=True,
        bench_freq=False,
    )
    base.update(overrides)
    return cli.CliArgs(**base)


def test_dispatch_aborts_when_gpu_check_times_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(cli.device, "main", lambda _device_count: 1)

    def _unexpected_run_bench(*_args, **_kwargs):
        raise AssertionError("run_bench must not be called when the GPU check times out")

    monkeypatch.setattr(cli, "run_bench", _unexpected_run_bench)

    rc = cli.dispatch(_bench_args(tmp_path, workload), anchor=str(tmp_path))
    assert rc == 1


def test_dispatch_aborts_when_gpu_check_finds_insufficient_devices(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(cli.device, "main", lambda _device_count: 2)

    def _unexpected_run_bench(*_args, **_kwargs):
        raise AssertionError("run_bench must not be called when devices are insufficient")

    monkeypatch.setattr(cli, "run_bench", _unexpected_run_bench)

    rc = cli.dispatch(_bench_args(tmp_path, workload), anchor=str(tmp_path))
    assert rc == 2


def test_dispatch_skip_gpu_check_bypasses_the_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    called = {"gpu_check": False}

    def _unexpected_gpu_check(_device_count):
        called["gpu_check"] = True
        return 0

    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(cli.device, "main", _unexpected_gpu_check)
    monkeypatch.setattr(cli, "run_bench", lambda *_a, **_k: 0)

    rc = cli.dispatch(_bench_args(tmp_path, workload, skip_gpu_check=True), anchor=str(tmp_path))
    assert rc == 0
    assert called["gpu_check"] is False


def test_parse_cli_args_skip_gpu_check_defaults_false(tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    args = cli.parse_cli_args(
        ["--bench", "--workload-log", str(workload), "--devices", "0"]
    )
    assert args.skip_gpu_check is False


def test_parse_cli_args_skip_gpu_check_flag(tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    args = cli.parse_cli_args(
        ["--bench", "--workload-log", str(workload), "--devices", "0", "--skip-gpu-check"]
    )
    assert args.skip_gpu_check is True


def test_dispatch_bench_forwards_custom_lib_params(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    called = {}

    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)

    def _fake_run_bench(_hip_path, _log_path, _run_root, **kwargs):
        called["kwargs"] = kwargs
        return 0

    monkeypatch.setattr(cli, "run_bench", _fake_run_bench)

    args = cli.CliArgs(
        tune=False,
        bench=True,
        search=False,
        workload=str(workload),
        gemm_config=None,
        inline=None,
        arch=None,
        hipblaslt=str(tmp_path),
        verbose=0,
        devices=[0],
        n_slots=1,
        keep_thr=0.0,
        backend="ductile",
        search_space=None,
        workdir=str(tmp_path / "run"),
        up_thr=1.03,
        search_profile="fast",
        benchmark_duration=0.5,
        custom_lib_src="/tmp/src_lib",
        custom_lib_dir="/tmp/custom_build",
        retry=True,
        bench_freq=False,
    )

    rc = cli.dispatch(args, anchor=str(tmp_path))
    assert rc == 0
    assert called["kwargs"]["custom_lib_src"] == "/tmp/src_lib"
    assert called["kwargs"]["custom_lib_dir"] == "/tmp/custom_build"


def test_dispatch_search_uses_generated_workload_from_list(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("dummy: true\n")

    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(
        cli,
        "_rows_from_gemm_config_yaml",
        lambda _path, _arch: ([{"M": 16, "N": 16, "K": 16}], {}),
    )

    captured = {}

    def _fake_run_search(hip, workload, **kwargs):
        captured["hip"] = hip
        captured["workload"] = workload
        captured["kwargs"] = kwargs

    monkeypatch.setattr(cli, "run_search", _fake_run_search)

    args = cli.CliArgs(
        tune=False,
        bench=False,
        search=True,
        workload=None,
        gemm_config=str(cfg),
        inline=None,
        arch="gfx950",
        hipblaslt=str(tmp_path),
        verbose=0,
        devices=[0],
        n_slots=1,
        keep_thr=0.1,
        backend="ductile",
        search_space=None,
        workdir=str(tmp_path / "run"),
        up_thr=1.03,
        search_profile="fast",
        benchmark_duration=0.5,
        custom_lib_src=None,
        custom_lib_dir=None,
        retry=True,
        bench_freq=False,
    )

    rc = cli.dispatch(args, anchor=str(tmp_path))
    assert rc == 0
    generated = Path(captured["workload"])
    assert generated.is_file()
    with generated.open() as f:
        data = yaml.safe_load(f)
    assert data[0]["M"] == 16


def test_dispatch_search_forwards_custom_lib_src(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)
    captured = {}

    def _fake_run_search(_hip, _workload, **kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(cli, "run_search", _fake_run_search)

    args = cli.CliArgs(
        tune=False,
        bench=False,
        search=True,
        workload=str(workload),
        gemm_config=None,
        inline=None,
        arch=None,
        hipblaslt=str(tmp_path),
        verbose=0,
        devices=[0],
        n_slots=1,
        keep_thr=0.1,
        backend="ductile",
        search_space=None,
        workdir=str(tmp_path / "run"),
        up_thr=1.03,
        search_profile="fast",
        benchmark_duration=0.5,
        custom_lib_src="/tmp/src_lib",
        custom_lib_dir="/tmp/custom_build",
        retry=True,
        bench_freq=False,
    )

    rc = cli.dispatch(args, anchor=str(tmp_path))
    assert rc == 0
    assert captured["kwargs"]["custom_lib_src"] == "/tmp/src_lib"
    assert "benchmark_duration" not in captured["kwargs"]
    assert "adaptive_benchmark" not in captured["kwargs"]


def test_dispatch_tune_runs_configure_and_optimize(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    order: list[str] = []
    optimize_kwargs = {}
    configure_kwargs = {}

    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)

    def _fake_cfg(*_args, **_kwargs):
        order.append("configure")
        configure_kwargs.update(_kwargs)

    def _fake_opt(*_args, **_kwargs):
        order.append("optimize")
        optimize_kwargs.update(_kwargs)

    monkeypatch.setattr(cli, "run_configure", _fake_cfg)
    monkeypatch.setattr(cli, "run_optimize", _fake_opt)

    args = cli.CliArgs(
        tune=True,
        bench=False,
        search=False,
        workload=str(workload),
        gemm_config=None,
        inline=None,
        arch="gfx950",
        hipblaslt=str(tmp_path),
        verbose=0,
        devices=[0],
        n_slots=1,
        keep_thr=0.0,
        backend="ductile",
        search_space=None,
        workdir=str(tmp_path / "run"),
        up_thr=1.0,
        search_profile="fast",
        benchmark_duration=0.2,
        custom_lib_src=None,
        custom_lib_dir=None,
        retry=True,
        bench_freq=False,
        adaptive_benchmark=False,
    )

    rc = cli.dispatch(args, anchor=str(tmp_path))
    assert rc == 0
    assert order == ["configure", "optimize"]
    assert optimize_kwargs["up_thr"] == 1.0
    for kwargs in (optimize_kwargs, configure_kwargs):
        assert "benchmark_duration" not in kwargs
        assert "adaptive_benchmark" not in kwargs


def test_parse_cli_args_deploy_flag(tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")
    base = ["--workload-log", str(workload), "--devices", "0"]

    assert cli.parse_cli_args(["--search", *base]).deploy is False
    assert cli.parse_cli_args(["--search", "--deploy", *base]).deploy is True
    assert cli.parse_cli_args(["--tune", "--arch", "gfx950", "--deploy", *base]).deploy is True

    with pytest.raises(SystemExit):
        cli.parse_cli_args(["--bench", "--deploy", *base])


def _deploy_args(tmp_path: Path, *, tune: bool) -> cli.CliArgs:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")
    return cli.CliArgs(
        tune=tune,
        bench=False,
        search=not tune,
        workload=str(workload),
        gemm_config=None,
        inline=None,
        arch="gfx950",
        hipblaslt=str(tmp_path),
        verbose=1,
        devices=[3, 1],
        n_slots=1,
        keep_thr=0.1,
        backend="ductile",
        search_space=None,
        workdir=str(tmp_path / "run"),
        up_thr=1.03,
        benchmark_duration=0.5,
        custom_lib_src=None,
        custom_lib_dir=None,
        retry=True,
        bench_freq=False,
        deploy=True,
    )


@pytest.mark.parametrize("tune", [True, False])
def test_dispatch_deploys_final_libs_after_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tune: bool
) -> None:
    """--deploy checks before the run starts and deploys final_libs/ once it ends."""
    run_root = tmp_path / "run"
    order: list[str] = []
    deployed = {}

    def _run(*_args, **_kwargs):
        order.append("run")
        (run_root / "final_libs").mkdir(exist_ok=True)
        (run_root / "final_libs" / "gfx950_lib.yaml").write_text("")

    def _preflight(hip, deploy_dir):
        order.append("preflight")
        deployed["preflight"] = (hip, deploy_dir)

    def _run_deploy(hip, lib_logic, deploy_dir, **kwargs):
        order.append("deploy")
        deployed["deploy"] = (hip, lib_logic, deploy_dir, kwargs)
        return 7

    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(cli, "run_search", _run)
    monkeypatch.setattr(cli, "run_configure", lambda *_a, **_k: None)
    monkeypatch.setattr(cli, "run_optimize", _run)
    monkeypatch.setattr(cli.deploy, "preflight", _preflight)
    monkeypatch.setattr(cli, "run_deploy", _run_deploy)

    rc = cli.dispatch(_deploy_args(tmp_path, tune=tune), anchor=str(tmp_path))

    # The deployment's status is the run's.
    assert rc == 7
    assert order == ["preflight", "run", "deploy"]
    assert deployed["preflight"] == (tmp_path, run_root / "deploy")
    # Registered through the lowest of --devices.
    assert deployed["deploy"] == (
        tmp_path,
        run_root / "final_libs",
        run_root / "deploy",
        {"device": 1, "verbose": 1},
    )


def test_dispatch_deploy_fails_before_the_run_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A run that cannot deploy must not spend hours tuning first."""

    def _preflight(_hip, _deploy_dir):
        raise cli.deploy.DeployError("built without local kernel support")

    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(cli, "run_search", lambda *_a, **_k: pytest.fail("search ran"))
    monkeypatch.setattr(cli.deploy, "preflight", _preflight)

    assert cli.dispatch(_deploy_args(tmp_path, tune=False), anchor=str(tmp_path)) == 1


def test_dispatch_deploy_without_final_libs_is_not_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No kernel beat the shipped library, so the run wrote no final_libs/."""
    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(cli, "run_search", lambda *_a, **_k: None)
    monkeypatch.setattr(cli.deploy, "preflight", lambda _hip, _deploy_dir: None)
    monkeypatch.setattr(cli, "run_deploy", lambda *_a, **_k: pytest.fail("deployed"))

    assert cli.dispatch(_deploy_args(tmp_path, tune=False), anchor=str(tmp_path)) == 0


def test_dispatch_without_deploy_flag_does_not_deploy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_root = tmp_path / "run"

    def _run(*_args, **_kwargs):
        (run_root / "final_libs").mkdir()
        (run_root / "final_libs" / "gfx950_lib.yaml").write_text("")

    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(cli, "run_search", _run)
    monkeypatch.setattr(cli.deploy, "preflight", lambda *_a: pytest.fail("checked"))
    monkeypatch.setattr(cli, "run_deploy", lambda *_a, **_k: pytest.fail("deployed"))

    args = _deploy_args(tmp_path, tune=False)
    args = cli.CliArgs(**{**args.__dict__, "deploy": False})
    assert cli.dispatch(args, anchor=str(tmp_path)) == 0


def test_main_maps_non_int_system_exit_to_one(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_non_int(_argv):
        raise SystemExit("bad")

    monkeypatch.setattr(cli, "parse_cli_args", _raise_non_int)
    rc = cli.main(["--help"])
    assert rc == 1


def test_dispatch_list_loader_error_returns_one(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("dummy: true\n")

    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(cli, "_rows_from_gemm_config_yaml", lambda *_a, **_k: (_ for _ in ()).throw(ValueError("bad cfg")))

    args = cli.CliArgs(
        tune=False,
        bench=False,
        search=True,
        workload=None,
        gemm_config=str(cfg),
        inline=None,
        arch="gfx950",
        hipblaslt=str(tmp_path),
        verbose=0,
        devices=[0],
        n_slots=1,
        keep_thr=0.1,
        backend="ductile",
        search_space=None,
        workdir=str(tmp_path / "run"),
        up_thr=1.03,
        search_profile="fast",
        benchmark_duration=0.5,
        custom_lib_src=None,
        custom_lib_dir=None,
        retry=True,
        bench_freq=False,
    )

    assert cli.dispatch(args, anchor=str(tmp_path)) == 1


def test_dispatch_inline_value_error_returns_one(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(cli.GemmType, "from_tensile", lambda *_a, **_k: (_ for _ in ()).throw(ValueError("bad inline")))

    args = cli.CliArgs(
        tune=False,
        bench=True,
        search=False,
        workload=None,
        gemm_config=None,
        inline=(64, 64, 1, 64, "B", "B", "S", "N", "N", False),
        arch=None,
        hipblaslt=str(tmp_path),
        verbose=0,
        devices=[0],
        n_slots=1,
        keep_thr=0.0,
        backend="ductile",
        search_space=None,
        workdir=str(tmp_path / "run"),
        up_thr=1.03,
        search_profile="fast",
        benchmark_duration=0.5,
        custom_lib_src=None,
        custom_lib_dir=None,
        retry=True,
        bench_freq=False,
    )

    assert cli.dispatch(args, anchor=str(tmp_path)) == 1


def test_dispatch_returns_one_for_missing_workload_source(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)

    args = cli.CliArgs(
        tune=False,
        bench=True,
        search=False,
        workload=None,
        gemm_config=None,
        inline=None,
        arch=None,
        hipblaslt=str(tmp_path),
        verbose=0,
        devices=[0],
        n_slots=1,
        keep_thr=0.0,
        backend="ductile",
        search_space=None,
        workdir=str(tmp_path / "run"),
        up_thr=1.03,
        search_profile="fast",
        benchmark_duration=0.5,
        custom_lib_src=None,
        custom_lib_dir=None,
        retry=True,
        bench_freq=False,
    )

    assert cli.dispatch(args, anchor=str(tmp_path)) == 1


def test_dispatch_raises_when_mode_is_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    workload = tmp_path / "wkld.yaml"
    workload.write_text("[]\n")

    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)

    args = cli.CliArgs(
        tune=False,
        bench=False,
        search=False,
        workload=str(workload),
        gemm_config=None,
        inline=None,
        arch=None,
        hipblaslt=str(tmp_path),
        verbose=0,
        devices=[0],
        n_slots=1,
        keep_thr=0.0,
        backend="ductile",
        search_space=None,
        workdir=str(tmp_path / "run"),
        up_thr=1.03,
        search_profile="fast",
        benchmark_duration=0.5,
        custom_lib_src=None,
        custom_lib_dir=None,
        retry=True,
        bench_freq=False,
    )

    with pytest.raises(NotImplementedError, match="Expected --tune"):
        cli.dispatch(args, anchor=str(tmp_path))
