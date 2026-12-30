# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU fakes for zero-shot job tests, a pool, a worker and a coverage gate. No generator."""

import contextlib
import hashlib
import json
import os
import re
import stat
from concurrent.futures import Future
from pathlib import Path

from kintsugi.advisor.zeroshot import (
    budget,
    coverage,
    driver,
    freeze,
    guard,
    names,
    oracle,
    provenance,
    scoring,
)

LAYOUTS = coverage.LAYOUTS
# The header a zero-shot library carries with the default epilogue, and one without it.
HEADER = dict(
    oracle.EPILOGUE,
    UseBeta=True,
    Batched=True,
    ComputeDataType=0,
    ActivationComputeDataType=0,
    DestDataType=4,
    BiasDataTypeList=[0, 4],
    BiasSrc="D",
)
PLAIN_HEADER = dict(
    UseBeta=True, Batched=True, ComputeDataType=0, UseBias=0, Activation=False, UseScaleAlphaVec=0
)
# Typed keys (A, B, D, compute) of the labels the tests use; any other label is fp32.
KEYS = {"f8->b8/f32": ["F8", "F8", "B8", "S"]}


@contextlib.contextmanager
def session(work_dir, denied=()):
    """An active session guard over ``work_dir``, as a library-free server runs under one."""
    active = guard.LibraryFree(
        denied_roots=[str(Path(work_dir) / "denied"), *denied], allowed_roots=[str(work_dir)]
    )
    with active:
        yield active


def server(work_dir, **options):
    """A library-free server bound to the active session guard (``session``), if any."""
    from kintsugi.mcp.server import Server

    found = Server(work_dir, library_free=True, **options)
    found.session_guard = guard.active()
    return found


def machine(monkeypatch):
    """Pin what bounds a CPU budget (``budget.detect``), whatever the host is, to 8 usable CPUs,
    plenty of memory and descriptors, and no operator or Slurm setting."""
    monkeypatch.setattr(budget, "_available", lambda: 8)
    monkeypatch.setattr(budget, "_memory_mb", lambda environ: 1 << 20)
    monkeypatch.setattr(budget, "_files", lambda: None)
    for name in (budget.LIMIT_VARIABLE, budget.WORKER_MEMORY_VARIABLE, "SLURM_JOB_ID"):
        monkeypatch.delenv(name, raising=False)


def row(label, status="served", reason="r"):
    verdict = {"status": status, "reason": reason}
    return {
        "type": label,
        "key": KEYS.get(label, ["S", "S", "S", "S"]),
        "status": status,
        "served": status == "served",
        "ranked_by_origami": True,
        "reason": reason,
        "layouts": {layout: dict(verdict) for layout in LAYOUTS},
    }


class Pool:
    worker = None

    def __init__(self, **_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def submit(self, function, *args):
        future = Future()
        future.set_result(Pool.worker(*args))
        return future


HOLE = {"m": 77, "n": 79, "k": 83, "batch": 1, "loss": 0.2}
FEEDBACK = {"m": 101, "n": 103, "k": 107, "batch": 1, "loss": 0.3}
DEVICE = {"N_CU": 80, "totalGlobalMem": 16 << 30}


def shape_record(arch):
    """The size history a synthesis worker records, with its domain, splits, probes and rounds."""
    from kintsugi.advisor import models
    from kintsugi.advisor.zeroshot import shapes

    domain = shapes.domain(arch, models.Types("H", "H", "H", "S"), profile=DEVICE)
    splits = {
        name: [[11, 13, 17, batch]]
        for batch, name in enumerate(("train", "unseen", "routing", "final_test"), 1)
    }
    return {
        "sizes": {
            **domain,
            "axes": list(shapes.AXES),
            "splits": splits,
            **{name: len(rows) for name, rows in splits.items()},
            "probes": [[11, 13, 17, 12]],
            "feedback": 2,
        },
        "selection_check": {"passes": True, "domain": domain},
        "rounds": [
            {
                "worst_case_searched": 1,
                "worst_case_sizes": [[11, 13, 17, 5]],
                "feedback_sizes": [dict(m=11, n=13, k=17, batch=5)],
            },
            # The last round both fed a hole back and left one. Only the second is a known
            # failing size.
            {
                "worst_case_searched": 2,
                "worst_case_sizes": [list(shapes.key(HOLE)), list(shapes.key(FEEDBACK))],
                "feedback_sizes": [dict(FEEDBACK)],
                "worst_sizes": [dict(HOLE), dict(FEEDBACK)],
                "uncovered_sizes": [],
            },
        ],
    }


def worker(overrides=None, pids=None, text=None):
    """A worker that writes a small logic file, its record and a clean audit, as a synthesis
    worker does; ``overrides`` per (type, layout) edit the record, ``pids`` the audit's pid.
    ``header`` and ``solutions`` in an override replace the file's ProblemType and give its
    two kernels fields beyond their UID. ``text(arch, label, layout, plan, uids)`` writes the
    logic file of a library instead (``plan`` is its MX plan, or None); files carry the library's
    tag, as ``driver._worker`` names them."""
    overrides, pids = overrides or {}, pids or {}

    def run(arch, label, layout, out_dir, deny, options):
        plan = options.get("mx")
        tag = driver._tag(layout, plan)
        audit = Path(out_dir) / "audit" / f"{driver.slug(label)}_{tag}.json"
        audit.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "clean": True,
            "violations": [],
            "denied_roots": [str(Path(out_dir).parent / "denied"), *filter(None, deny)],
            "allowed_roots": [str(out_dir)],
            "pid": pids.get((label, layout), os.getpid()),
        }
        audit.write_text(json.dumps(report))
        logic = Path(out_dir) / driver.slug(label) / f"{arch}_{tag}.yaml"
        logic.parent.mkdir(parents=True, exist_ok=True)
        uids = [uid(label, tag, i) for i in range(2)]
        changes = dict(overrides.get((label, layout), {}))
        header = json.dumps(changes.pop("header", HEADER))
        fields = changes.pop("solutions", [{}, {}])
        if text is None:
            written = f"ArchitectureName: {arch}\nProblemType: {header}\nSolutions:\n"
            written += "".join(
                f"- {json.dumps(dict(extra, SolutionUID=found))}\n"
                for found, extra in zip(uids, fields)
            )
        else:
            written = text(arch, label, layout, plan, uids)
        logic.write_text(written)
        constants = driver.search_constants()
        record = {
            "type": label,
            "layout": layout,
            "outcome": "built",
            "kernel_count": 2,
            "logic_file": str(logic),
            "loader_check": {
                "status": "accepted",
                "sha256": hashlib.sha256(written.encode()).hexdigest(),
            },
            **shape_record(arch),
            "file_read_audit": {
                "file": str(audit),
                "clean": True,
                "violations": 0,
                "pid": report["pid"],
            },
            "limits": constants.pop("limits"),
            "search": {name: options.get(name, value) for name, value in constants.items()},
        }
        record["kernels"] = [{"solution_uid": found} for found in uids]
        if plan:
            record.update(mx={"case": plan["case"]}, mx_library=not plan["base"])
        for name, value in changes.items():
            # A certificate override keeps the recorded domain unless it names one.
            merge = name == "selection_check" and isinstance(value, dict)
            record[name] = {**record[name], **value} if merge else value
        if record.get("logic_file") is None:
            logic.unlink()
        record_path = logic.parent / f"record_{tag}.json"
        record_path.write_text(json.dumps(record))
        # The sha256 of each file it wrote, for the parent only, as a real worker returns it.
        files = [audit, record_path, *([logic] if record.get("logic_file") else [])]
        written = {
            path.relative_to(out_dir).as_posix(): provenance.sha256_file(path) for path in files
        }
        return dict(record, written=written)

    return run


def rewrote(record, *paths):
    """Bring what a fake worker reports writing in step with ``paths``, which a test's own
    worker rewrote before returning ``record``."""
    for path in paths:
        name = next(name for name in record["written"] if Path(path).as_posix().endswith(name))
        record["written"][name] = provenance.sha256_file(path)


def uid(label, layout, index):
    """A SolutionUID as TensileLite writes one, as text."""
    return f"0u{label[0]}{layout}{index}"


def install(
    monkeypatch, labels=("a",), gate_passes=True, overrides=None, arch="gfx1201", pids=None
):
    """Patch the matrix, the pool and the gate for ``driver.build_all``."""
    monkeypatch.setattr(coverage, "_MATRIX", {arch: [row(label) for label in labels]})
    monkeypatch.setattr(coverage, "_VARIANTS", {arch: []})
    # The fake form rows are listed for whatever owners are registered at this point. The
    # owners an earlier test listed real rows for must not have ``variant_rows`` drop and
    # probe them.
    monkeypatch.setattr(coverage, "_VARIANT_OWNERS", {})
    monkeypatch.setattr(coverage, "_MX", {arch: {}})
    monkeypatch.setattr(driver, "ProcessPoolExecutor", Pool)
    # Through monkeypatch, so the class gets back what it had, also after a test's own worker.
    monkeypatch.setattr(Pool, "worker", worker(overrides, pids))

    def report(arch, rows=None, libraries=None, types=None, **_):
        return {
            "kind": "gate" if libraries is not None else "probe",
            "scope": "architecture" if types is None else "subset",
            "gaps": [],
            "inconclusive": [],
            "errors": [],
            "architecture_complete": gate_passes,
            "passes": gate_passes,
            "reasons": [] if gate_passes else ["gap: b NN: fake"],
            "counts": {},
            "covered": [
                [lib["type"], lib["layout"]]
                for lib in libraries or []
                if lib.get("outcome") == "built"
            ],
            "uncovered": [],
            "required": [],
        }

    monkeypatch.setattr(coverage, "report", report)
    monkeypatch.setattr(scoring, "probe_native", probe(True))
    monkeypatch.setattr(
        provenance,
        "collect",
        lambda arch, search=None, **_: complete_provenance(arch, search),
    )


SCORER_MODULE = "2" * 64


def complete_provenance(arch="gfx1201", search=None):
    ok = {"status": "ok"}
    search = search or driver.search_constants()
    return {
        "schema": provenance.SCHEMA,
        "arch": arch,
        "git": dict(ok, commit="0" * 40, dirty=False),
        "sources": dict(ok, sha256="1" * 64),
        "scorer": dict(ok, module_sha256=SCORER_MODULE, executable_sha256="4" * 64),
        "toolchain": dict(ok, sha256="3" * 64),
        "limits": dict(driver.search_constants()["limits"], overridable=False),
        "search": {k: v for k, v in search.items() if k != "limits"},
        "server": provenance.server_mode(True, ["/denied"]),
    }


def probe(available, profile=None):
    def run(executable=None, *, arch):
        return {
            "available": available,
            "module": "/fake/_origami_edit_delta.so" if available else None,
            "detail": "" if available else "no scorer",
            "device_profile": profile or {"status": "unknown", "detail": "fake"},
        }

    return run


def load(path):
    return json.loads(Path(path).read_text())


def condition_settings(**changes):
    """A fixture methodology's ``(conditions, condition_sizes)``, with one entry per condition a
    library can be planned under. In ``changes``, ``name=None`` drops an entry and a dict edits
    it."""

    def entry(arguments, **parameters):
        found = {"arguments": arguments, "source": "fixture methodology", "status": "documented"}
        return dict(found, parameters=parameters) if parameters else found

    strides = " ".join(f"--stride_{o} {{stride_{o}}}" for o in "abcd")
    conditions = {
        "beta": entry("--beta 0.5 --c_equal_d"),
        "c_differs_from_d": entry("--beta 0.5"),
        "c_equals_d": entry("--c_equal_d"),
        "bias": entry("--bias_vector --bias_type {bias_type}"),
        "activation": entry("--activation_type {activation}"),
        "padded_leading_dimensions": entry(
            "--lda {lda} --ldb {ldb} --ldc {ldc} --ldd {ldd}", padding=3
        ),
        "padded_batch_strides": entry(strides, padding=5),
        "general_batched": entry("--batch_mode 1"),
        "alpha_host_scalar": entry("--alpha 2.0"),
        "alpha_device_scalar": entry("--device_scalar_alpha"),
        "alpha_vector": entry("--scaleAlpha_vector"),
        "scale_ab_scalar": entry("--scaleA 1 --scaleB 1"),
        "scale_ab_vector": entry("--scaleA 2 --scaleB 2"),
        "scale_cd": entry("--scaleC 1 --scaleD 1"),
        "workspace": entry("--workspace {workspace_bytes}", workspace_bytes=1 << 20),
    }
    for name, change in changes.items():
        if change is None:
            del conditions[name]
        else:
            conditions[name] = dict(conditions[name], **change)
    sizes = {"value": 2, "source": "fixture methodology", "status": "documented"}
    return conditions, sizes


BASELINE_UID = "baseline-kernel"


def baseline_replay(arch, pair, shapes):
    """A replay of the baseline library's dispatch that agrees with ``BASELINE_UID`` rows."""
    return [BASELINE_UID for _ in shapes]


def rewrites(client, earlier, option):
    """Whether the bench client's source replaces the argument ``earlier`` by ``option``
    before it parses. It looks for the loop that assigns the replacement and for its call
    ahead of the parse."""
    code = " ".join(client.split())
    loop = re.search(
        r"void (\w+)\(int argc, char\* argv\[\]\) \{ static char (\w+)\[\] = \"%s\"; "
        r"for\(int i = 1; i < argc; \+\+i\) if\(!strcmp\(argv\[i\], \"%s\"\)\) \{ .*? "
        r"argv\[i\] = \2; \} \}" % (re.escape(option), re.escape(earlier)),
        code,
    )
    if not loop:
        return False
    call, parse = code.find(f" {loop[1]}(argc, argv);"), code.find("parse_command_line(argc, argv")
    return 0 <= loop.end() <= call < parse


def earlier_names(kind, document):
    """``document``, a record of ``kind`` under today's names, as a build wrote it before the
    renamings of ``names.SERVER``, with each rule undone, the last one first."""
    undone = []
    for where, key, new in reversed(names.SERVER.get(kind, ())):
        if isinstance(new, dict):
            undone.append((where, key, {today: before for before, today in new.items()}))
        else:
            undone.append((where, new, key))
    return names.translate(document, undone)


def freeze_earlier_names(job_dir):
    """Rewrite the frozen job in ``job_dir`` as such a build left it. Its audits, library
    records, job record and freeze record get the earlier names (``earlier_names``), and
    every sha256 that states the rewritten bytes is brought in step, so that its freeze still
    verifies. The files are left writable."""
    root = Path(job_dir)
    for path in [root, *root.rglob("*")]:
        path.chmod(path.stat().st_mode | stat.S_IWUSR)

    def sha(name):
        return provenance.sha256_file(root / name)

    def rewrite(name, kind, hashes=None):
        document = load(root / name)
        if hashes:
            hashes(document)
        (root / name).write_text(json.dumps(earlier_names(kind, document), indent=1) + "\n")

    def of_helpers(record):  # each helper told its library the sha256 of its own audit
        for row in (record.get("file_read_audit") or {}).get("helpers") or []:
            if row.get("audit"):
                row["audit"]["sha256"] = sha(f"audit/{Path(row['audit']['file']).name}")

    def of_written(job):
        job["written"] = {name: sha(name) for name in job["written"]}

    def of_sealed(frozen):
        frozen["job_record"]["sha256"] = sha(freeze.JOB)
        frozen["records"] = {name: sha(name) for name in frozen["records"]}
        for item in [*frozen["published"], *(frozen.get("mx_published") or [])]:
            item.update(record_sha256=sha(item["record"]), audit_sha256=sha(item["audit"]))

    sealed = sorted(load(root / freeze.RECORD)["records"])
    for name in sealed:
        if name.startswith("audit/"):
            rewrite(name, "audit")
    for name in sealed:
        if Path(name).match("*/record_*.json"):
            rewrite(name, "library", of_helpers)
    rewrite(freeze.JOB, "job", of_written)
    rewrite(freeze.RECORD, "freeze", of_sealed)
    (root / freeze.MARK).write_text(sha(freeze.RECORD) + "\n")
