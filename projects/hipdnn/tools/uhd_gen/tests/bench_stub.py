# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Lets `uhd_gen.generate` find a bench that a test's `_run_json` stand-in replaces."""
import shutil


class _ShutilFindingAnyBench:
    """`shutil` as `uhd_gen.generate` sees it, except that `which` finds any name."""

    def __getattr__(self, name):
        return getattr(shutil, name)

    @staticmethod
    def which(name, *args, **kwargs):
        return name


def _each_through_run_json(
    command, graphs, mode, environment, log_dir, commands, *, timeout
):
    """`uhd_gen.generate._run_graph_list` answered one graph at a time by the test's
    `_run_json` stand-in, as a bench process measuring the list would answer each graph. A
    graph the stand-in fails is left unanswered, so it is measured again alone."""
    from uhd_gen import generate

    answered = {}
    for graph in graphs:
        try:
            response = generate._run_json(
                [*command, "--graph", str(graph), *mode],
                environment,
                log_dir,
                len(commands),
                commands,
                timeout=timeout,
            )
        except ValueError:
            continue
        answered[str(graph)] = {**response, "graph_path": str(graph)}
    return answered


def find_any_bench(monkeypatch) -> None:
    """Replace `uhd_gen.generate`'s `shutil` module attribute, not `shutil.which` itself,
    and route a batch's `--graph-list` through the test's `_run_json` stand-in.

    Patching `shutil.which` would also make every other lookup succeed, including the
    feature evaluator's, so a test that needs a built hipdnn_uhd_features would run (and
    fail) without one instead of the `evaluator` fixture skipping it.
    """
    monkeypatch.setattr("uhd_gen.generate.shutil", _ShutilFindingAnyBench())
    monkeypatch.setattr("uhd_gen.generate._run_graph_list", _each_through_run_json)
