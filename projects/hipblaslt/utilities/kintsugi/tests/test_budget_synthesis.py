# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Real libraries, built one at a time and side by side, are the same libraries.

The driver's own worker runs in real worker processes with the real generator, scorer,
selection, solver and build check; only discovery, the gate and the provenance, which run in
the parent, are the job fakes. This compares Kintsugi's records, not what a kernel computes.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import coverage, driver

from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_budget import job_stages
from .test_zeroshot import needs_scorer

ARCH = "gfx1201"
LABEL = "f16->f16/f32"
LAYOUTS = ("NN", "TN")
# Two builds of one library may differ in when and where they ran (the build check's last
# output lines hold a progress bar with times), in the fresh solution UIDs and in the hash of
# the file that holds them. Of the stage timing only what it measures may differ
# (``job_stages``). The stages, their rounds, their counts and the processes they started are
# compared.
VOLATILE = ("elapsed_s", "log", "file_read_audit", "logic_file")


def library(directory, layout):
    """One library's record and logic file, comparable, after checking that the record's
    kernels and the file's solutions carry the same distinct UIDs in the same order."""
    import yaml

    folder = directory / "job" / driver.slug(LABEL)
    record = json.loads((folder / f"record_{layout}.json").read_text())
    assert record["outcome"] == "built", record.get("error") or record.get("loader_check")
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    document = yaml.load(Path(record["logic_file"]).read_bytes(), Loader=loader)  # nosec B506
    in_file = [solution["SolutionUID"] for solution in document["Solutions"]]
    uids = [kernel["solution_uid"] for kernel in record["kernels"]]
    assert uids == in_file and len(set(uids)) == len(uids) == record["kernel_count"] > 0
    for solution in document["Solutions"]:
        del solution["SolutionUID"]
    for kernel in record["kernels"]:
        del kernel["solution_uid"]
    audit = record["file_read_audit"]
    assert audit["clean"] is True and audit["violations"] == 0
    times = json.loads(Path(audit["file"]).read_text())
    for name in VOLATILE:
        del record[name]
    record["timing"] = job_stages(record.pop("timing"))
    del record["loader_check"]["sha256"]
    del record["build_check"]["tail"]
    return record, document, (audit["pid"], times["started"], times["stopped"])


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_real_libraries_are_the_same_built_alone_and_side_by_side(tmp_path, monkeypatch):
    fakes.install(monkeypatch, labels=(LABEL,))
    monkeypatch.setattr(coverage, "_VARIANT_OWNERS", {})  # the fake forms stand in for the owners'
    for layout, verdict in coverage._MATRIX[ARCH][0]["layouts"].items():
        verdict["ranked_by_origami"] = True
        if layout not in LAYOUTS:
            verdict["status"] = "excluded"
    monkeypatch.setattr(driver, "ProcessPoolExecutor", ProcessPoolExecutor)
    # Two workers must fit whatever the host's CPUs, memory, descriptors and settings are.
    fakes.machine(monkeypatch)
    built = {}
    for name, workers in (("alone", 1), ("together", 2)):
        (tmp_path / name).mkdir()
        with fakes.session(tmp_path / name):
            result = driver.build_all(
                ARCH,
                tmp_path / name / "job",
                workers=workers,
                options={"generations": 1, "offspring": 8},
                progress=lambda _m: None,
                attestation=lambda: {"status": "guarded", "violations": 0},
            )
        assert result["workers"] == workers
        rows = [dict(row, elapsed_s=None, logic_file=None) for row in result["libraries"]]
        assert [(row["type"], row["layout"]) for row in rows] == [(LABEL, l) for l in LAYOUTS]
        libraries = [library(tmp_path / name, layout) for layout in LAYOUTS]
        built[name] = {
            "rows": rows,
            "gate": result["coverage"],
            "outcome": result["outcome"],
            "verdict": result["verdict"],
            "stages": job_stages(result["timing"]),
            "records": [record for record, _, _ in libraries],
            "files": [document for _, document, _ in libraries],
        }
        (first, begun, ended), (second, begun_too, ended_too) = (ran for _, _, ran in libraries)
        # Each library had a worker process of its own. Alone they ran one after the other;
        # together they ran at the same time.
        assert len({first, second, os.getpid()}) == 3
        overlapped = begun < ended_too and begun_too < ended
        assert overlapped == (workers == 2)
    for record in built["alone"]["records"]:
        # A worker count could have reached the search, the selection and its solver, the
        # certificate and the counters.
        assert record["minimum_cover"] and record["selection_check"] and record["rounds"]
        assert record["generator_derivations"] > 0 and record["origami_calls"] > 0
        stages = record["timing"]["stages"]
        rounds = [stage["round"] for stage in stages if stage["stage"] == "round"]
        assert rounds == list(range(len(record["rounds"]))) and rounds
        assert sum(stage.get("derivations", 0) for stage in stages) > 0
        assert sum(stage.get("scorer_calls", 0) for stage in stages) > 0
    assert built["together"] == built["alone"]
